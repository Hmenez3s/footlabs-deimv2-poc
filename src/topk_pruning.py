from types import MethodType

import torch
import torch.nn.functional as F

from deimv2.engine.backbone.vit_tiny import apply_rope


def _spatial_scores(block, tokens, rope_sincos):
    batch, token_count, channels = tokens.shape
    heads = block.attn.num_heads
    head_dim = channels // heads
    with torch.no_grad():
        normalized = block.norm1(tokens)
        weights = block.attn.qkv.weight
        bias = block.attn.qkv.bias
        q = F.linear(normalized[:, :1], weights[:channels], None if bias is None else bias[:channels])
        k = F.linear(normalized[:, 1:], weights[channels:2 * channels],
                     None if bias is None else bias[channels:2 * channels])
        q = q.reshape(batch, 1, heads, head_dim).transpose(1, 2)
        k = k.reshape(batch, token_count - 1, heads, head_dim).transpose(1, 2)
        sin, cos = rope_sincos
        k = apply_rope(k, sin, cos)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            relevance = torch.matmul(q.float(), k.float().transpose(-2, -1))
            relevance = relevance.mean(dim=(1, 2)) / (head_dim ** 0.5)
    return relevance


def _topk_forward(self, images):
    model = self.get_model()
    batch, _, image_h, image_w = images.shape
    patch_h, patch_w = self.patch_size if isinstance(self.patch_size, tuple) else (self.patch_size, self.patch_size)
    self._topk_selection = None
    self._topk_grid = None
    if image_h % patch_h or image_w % patch_w:
        raise ValueError("Image dimensions must be divisible by the ViT patch size")
    grid_h, grid_w = image_h // patch_h, image_w // patch_w
    patch_count = grid_h * grid_w
    if patch_count == 0:
        raise ValueError("Input must contain at least one patch")
    if self._topk_k >= patch_count:
        outputs = self._topk_original_forward(images)
        self._topk_selection = torch.arange(patch_count, device=images.device).expand(batch, -1)
        self._topk_grid = (grid_h, grid_w)
        return outputs

    x = model.patch_embed(images)
    cls = model.cls_token.expand(batch, -1, -1)
    x = torch.cat((cls, x), dim=1)
    rope_sincos = model.rope_embed(H=grid_h, W=grid_w)
    selected = None
    selected_rope = None
    full_after_router = None
    outputs = []
    return_layers = set(self.return_layers)
    second_block_input = None

    for index, block in enumerate(model.blocks):
        if index < 2:
            if index == 1:
                second_block_input = x
            x = block(x, rope_sincos=rope_sincos)
            if index == 1:
                relevance = _spatial_scores(block, second_block_input, rope_sincos)
                patches = x[:, 1:]
                with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                    fp32_patches = patches.float()
                    contrast = torch.linalg.vector_norm(fp32_patches - fp32_patches.mean(1, keepdim=True), dim=-1)
                    relevance = (relevance - relevance.mean(dim=1, keepdim=True)) / (
                        relevance.var(dim=1, unbiased=False, keepdim=True).sqrt() + 1e-6
                    )
                    contrast = (contrast - contrast.mean(dim=1, keepdim=True)) / (
                        contrast.var(dim=1, unbiased=False, keepdim=True).sqrt() + 1e-6
                    )
                chosen = torch.topk(relevance + contrast, self._topk_k, dim=1).indices
                selected = chosen.sort(dim=1).values
                full_after_router = patches.clone()
                selected_rope = tuple(
                    component.expand(batch, -1, -1, -1).gather(
                        2, selected[:, None, :, None].expand(-1, 1, -1, component.shape[-1])
                    )
                    for component in rope_sincos
                )
                patch_indices = selected.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
                x = torch.cat((x[:, :1], patches.gather(1, patch_indices)), dim=1)
        else:
            x = block(x, rope_sincos=selected_rope)
            if index in return_layers:
                expanded = full_after_router.clone()
                expanded.scatter_(1, patch_indices, x[:, 1:])
                outputs.append((expanded, x[:, 0]))

    self._topk_selection = selected.detach()
    self._topk_grid = (grid_h, grid_w)
    return outputs


def install_topk_pruning(vit, k: int, router_mode: str = "zeroshot") -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    if router_mode == "learned":
        raise NotImplementedError("The learned router is reserved for Fase2")
    if router_mode != "zeroshot":
        raise ValueError(f"Unsupported router_mode: {router_mode}")
    if hasattr(vit, "_topk_original_forward"):
        raise ValueError("Top-K pruning is already installed")
    model = vit.get_model()
    if len(model.blocks) != 12 or vit.num_tokens != 1 or model.cls_token.shape[1] != 1:
        raise ValueError("Expected the official 12-block ViT-Tiny with one CLS token")
    if any(layer < 2 or layer >= len(model.blocks) for layer in vit.return_layers):
        raise ValueError("return_layers must contain block indices at or after block 2")
    vit._topk_k = k
    vit._topk_original_forward = vit.forward
    vit._topk_selection = None
    vit._topk_grid = None
    vit.forward = MethodType(_topk_forward, vit)


def get_topk_selection(vit) -> tuple[torch.Tensor, tuple[int, int]]:
    selection = getattr(vit, "_topk_selection", None)
    grid = getattr(vit, "_topk_grid", None)
    if selection is None or grid is None:
        raise RuntimeError("Top-K selection is available after a forward pass")
    return selection, grid
