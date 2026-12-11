from collections import defaultdict
from math import isqrt
from types import MethodType

import torch
from torch.nn import functional as F


_GLOBAL_BLOCKS = {2, 5, 8, 11}


def _window_forward(attn, x, rope_sincos=None):
    batch, tokens, channels = x.shape
    patch_count = tokens - 1
    height = width = isqrt(patch_count)
    if height == 0 or height * width != patch_count:
        raise ValueError(f"Expected one CLS token and a square patch grid, got {tokens} tokens")

    qkv = attn.qkv(x).reshape(batch, tokens, 3, attn.num_heads, channels // attn.num_heads)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = q[:, :, 1:]
    k = k[:, :, 1:]
    v = v[:, :, 1:]

    if rope_sincos is not None:
        from deimv2.engine.backbone.vit_tiny import apply_rope

        sin, cos = rope_sincos
        sin = sin[:, :, :patch_count]
        cos = cos[:, :, :patch_count]
        q = apply_rope(q, sin, cos)
        k = apply_rope(k, sin, cos)

    window_size = attn._vitdet_window_size
    groups = defaultdict(list)
    for top in range(0, height, window_size):
        window_height = min(window_size, height - top)
        for left in range(0, width, window_size):
            window_width = min(window_size, width - left)
            indices = torch.arange(top, top + window_height, device=x.device)[:, None] * width
            indices = (indices + torch.arange(left, left + window_width, device=x.device)[None, :]).reshape(-1)
            groups[(window_height, window_width)].append(indices)

    patch_output = torch.empty_like(v)
    dropout = attn.attn_drop if attn.training else 0.0
    for indices_group in groups.values():
        indices = torch.stack(indices_group)
        group_size, window_tokens = indices.shape
        q_windows = q[:, :, indices, :].permute(0, 2, 1, 3, 4).reshape(batch * group_size, attn.num_heads, window_tokens, -1)
        k_windows = k[:, :, indices, :].permute(0, 2, 1, 3, 4).reshape(batch * group_size, attn.num_heads, window_tokens, -1)
        v_windows = v[:, :, indices, :].permute(0, 2, 1, 3, 4).reshape(batch * group_size, attn.num_heads, window_tokens, -1)
        attended = F.scaled_dot_product_attention(q_windows, k_windows, v_windows, dropout_p=dropout)
        attended = attended.reshape(batch, group_size, attn.num_heads, window_tokens, -1).permute(0, 2, 1, 3, 4)
        patch_output[:, :, indices, :] = attended

    patch_output = patch_output.transpose(1, 2).reshape(batch, patch_count, channels)
    cls_output = x.new_zeros((batch, 1, channels))
    output = torch.cat((cls_output, patch_output), dim=1)
    output = attn.proj(output)
    output = attn.proj_drop(output)
    output[:, :1] = 0
    return output


def apply_window_attention(vit, window_size: int) -> None:
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("window_size must be a positive integer")

    model = vit.get_model()
    blocks = model.blocks
    if len(blocks) != 12:
        raise ValueError(f"Expected a 12-block ViT, got {len(blocks)} blocks")

    local_attentions = [block.attn for index, block in enumerate(blocks) if index not in _GLOBAL_BLOCKS]
    if any(getattr(attn, "_vitdet_window_size", None) is not None for attn in local_attentions):
        raise ValueError("Window attention is already installed")

    for attn in local_attentions:
        attn._vitdet_window_size = window_size
        attn.forward = MethodType(_window_forward, attn)
