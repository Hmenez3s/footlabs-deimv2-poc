from types import MethodType

import torch
from torch.nn import functional as F

from deimv2.engine.backbone.vit_tiny import apply_rope

_GLOBAL_BLOCKS = {2, 5, 8, 11}


def _partition(grid, window):
    batch, heads, height, width, depth = grid.shape
    nh, nw = height // window, width // window
    return (grid.reshape(batch, heads, nh, window, nw, window, depth)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .reshape(batch * nh * nw, heads, window * window, depth))


def _unpartition(windows, batch, height, width, window):
    _, heads, _, depth = windows.shape
    nh, nw = height // window, width // window
    return (windows.reshape(batch, nh, nw, heads, window, window, depth)
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(batch, heads, height, width, depth))


def _window_forward(attn, x, rope_sincos=None):
    batch, tokens, channels = x.shape
    height, width = attn._vitdet_grid_size
    prefix = attn._vitdet_prefix_tokens
    if tokens != prefix + height * width:
        raise ValueError(f"Expected {prefix} prefix and {height * width} spatial tokens; got {tokens}")

    spatial = x[:, prefix:]
    heads = attn.num_heads
    depth = channels // heads
    qkv = attn.qkv(spatial).reshape(batch, height * width, 3, heads, depth)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    if rope_sincos is not None:
        sin, cos = rope_sincos
        q, k = apply_rope(q, sin, cos), apply_rope(k, sin, cos)

    window = attn._vitdet_window_size
    pad_h, pad_w = -height % window, -width % window

    def windows(tensor):
        grid = tensor.reshape(batch, heads, height, width, depth)
        return _partition(F.pad(grid, (0, 0, 0, pad_w, 0, pad_h)), window)

    attention_mask = None
    if pad_h or pad_w:
        valid = x.new_ones((batch, 1, height, width, 1), dtype=torch.bool)
        padded_valid = F.pad(valid, (0, 0, 0, pad_w, 0, pad_h), value=False)
        attention_mask = _partition(padded_valid, window).transpose(-2, -1).contiguous()

    attended = F.scaled_dot_product_attention(
        windows(q), windows(k), windows(v), attn_mask=attention_mask,
        dropout_p=attn.attn_drop if attn.training else 0.0,
    )
    grid = _unpartition(attended, batch, height + pad_h, width + pad_w, window)
    patches = grid[:, :, :height, :width, :].transpose(1, 2).transpose(2, 3).reshape(batch, height * width, channels)
    patches = attn.proj_drop(attn.proj(patches))
    return torch.cat((patches.new_zeros((batch, prefix, channels)), patches), dim=1)


def apply_window_attention(vit, window_size: int, grid_size: tuple[int, int]) -> None:
    if window_size <= 0 or any(dimension <= 0 for dimension in grid_size):
        raise ValueError("window_size and grid dimensions must be positive")
    blocks = vit.get_model().blocks
    if len(blocks) != 12:
        raise ValueError(f"Expected a 12-block ViT-Tiny, got {len(blocks)} blocks")
    prefix = vit.num_tokens
    if prefix != 1 or vit.get_model().cls_token.shape[1] != prefix:
        raise ValueError("Expected the official ViT-Tiny with one CLS and no registers")
    local_attentions = [block.attn for index, block in enumerate(blocks) if index not in _GLOBAL_BLOCKS]
    if any(hasattr(attn, "_vitdet_window_size") for attn in local_attentions):
        raise ValueError("Window attention is already installed")
    for attn in local_attentions:
        attn._vitdet_grid_size = grid_size
        attn._vitdet_prefix_tokens = prefix
        attn._vitdet_window_size = window_size
        attn.forward = MethodType(_window_forward, attn)
