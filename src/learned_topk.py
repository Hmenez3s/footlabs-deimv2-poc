from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RoutingState:
    logits: torch.Tensor
    target_mask: torch.Tensor | None
    indices: torch.Tensor
    grid: tuple[int, int]


_training_targets: ContextVar[Any] = ContextVar("learned_topk_targets", default=None)


class _LearnedTopK(nn.Module):
    def __init__(self, channels: int, k: int, stage2_k: int | None):
        super().__init__()
        self.k = k
        self.stage2_k = stage2_k
        self.router = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels // 4),
            nn.GELU(),
            nn.Linear(channels // 4, 1),
        )
        nn.init.normal_(self.router[-1].weight, std=0.01)
        nn.init.constant_(self.router[-1].bias, -2.0)
        self.comp_norm = nn.LayerNorm(channels)
        self.comp_proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.comp_proj.weight)
        nn.init.zeros_(self.comp_proj.bias)

    def compress(self, dense: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        batch, _, channels = dense.shape
        feature_map = dense.transpose(1, 2).reshape(batch, channels, *grid)
        pooled = F.adaptive_avg_pool2d(feature_map, (8, 8)).flatten(2).transpose(1, 2)
        return pooled + self.comp_proj(self.comp_norm(pooled))


def _validate_count(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def install_learned_topk(vit, k: int, stage2_k: int | None = None) -> None:
    _validate_count(k, "k")
    if stage2_k is not None:
        _validate_count(stage2_k, "stage2_k")
        if stage2_k > k:
            raise ValueError("stage2_k must not exceed k")
    if hasattr(vit, "learned_topk"):
        raise ValueError("Learned top-k routing is already installed")
    model = vit.get_model()
    if len(model.blocks) != 12 or vit.num_tokens != 1 or model.cls_token.shape[1] != 1:
        raise ValueError("Expected the official 12-block ViT-Tiny with one CLS token")
    patch_size = vit.patch_size
    if isinstance(patch_size, tuple):
        if patch_size[0] != patch_size[1]:
            raise ValueError("Expected square ViT patches")
        patch_size = patch_size[0]
    if patch_size != 16 or vit.embed_dim < 4:
        raise ValueError("Expected ViT-Tiny with patch size 16 and embedding dimension at least 4")
    if any(layer < 2 or layer >= len(model.blocks) for layer in vit.return_layers):
        raise ValueError("return_layers must contain block indices at or after block 2")
    vit.learned_topk = _LearnedTopK(vit.embed_dim, k, stage2_k).to(
        device=model.cls_token.device, dtype=model.cls_token.dtype
    )
    vit._learned_topk_selection = None
    vit._learned_topk_grid = None
    vit.forward = MethodType(_learned_topk_forward, vit)


def _target_mask(targets, grid, device):
    if targets is None:
        return None
    grid_h, grid_w = grid
    boxes = [target["boxes"].to(device=device, dtype=torch.float32).reshape(-1, 4) for target in targets]
    counts = [len(box) for box in boxes]
    longest = max(counts, default=0)
    if longest == 0:
        return torch.zeros((len(targets), grid_h * grid_w), device=device)
    padded = nn.utils.rnn.pad_sequence(boxes, batch_first=True)
    cx, cy, w, h = padded.unbind(-1)
    valid = torch.arange(longest, device=device) < torch.tensor(counts, device=device)[:, None]
    xs = torch.arange(grid_w, device=device, dtype=torch.float32) / grid_w
    ys = torch.arange(grid_h, device=device, dtype=torch.float32) / grid_h
    x_overlap = (xs < (cx + w / 2)[..., None]) & (xs + 1 / grid_w > (cx - w / 2)[..., None])
    y_overlap = (ys < (cy + h / 2)[..., None]) & (ys + 1 / grid_h > (cy - h / 2)[..., None])
    mask = ((y_overlap[..., None] & x_overlap[..., None, :]) & valid[..., None, None]).any(1)
    return F.max_pool2d(mask[:, None].float(), 3, stride=1, padding=1).flatten(1)

def _local_scores(probabilities, grid):
    return F.max_pool2d(probabilities.reshape(probabilities.shape[0], 1, *grid), 3, stride=1, padding=1).flatten(1)

def _rope_gather(rope_sincos, indices, batch):
    gathered = []
    for component in rope_sincos:
        if component.shape[0] == 1:
            component = component.expand(batch, -1, -1, -1)
        gathered.append(component.gather(
            2, indices[:, None, :, None].expand(-1, component.shape[1], -1, component.shape[-1])
        ))
    return tuple(gathered)


def _learned_topk_forward(self, images):
    model = self.get_model()
    batch, _, image_h, image_w = images.shape
    patch_size = self.patch_size[0] if isinstance(self.patch_size, tuple) else self.patch_size
    if image_h % patch_size or image_w % patch_size:
        raise ValueError("Image dimensions must be divisible by the ViT patch size")
    grid = (image_h // patch_size, image_w // patch_size)
    patch_count = grid[0] * grid[1]
    if patch_count < 1:
        raise ValueError("Input must contain at least one patch")
    topk = self.learned_topk
    targets = _training_targets.get() if self.training else None
    target_mask = _target_mask(targets, grid, images.device) if targets is not None else None
    if self.training and target_mask is None:
        target_mask = torch.zeros((batch, patch_count), device=images.device, dtype=torch.float32)

    x = model.patch_embed(images)
    x = torch.cat((model.cls_token.expand(batch, -1, -1), x), dim=1)
    rope = model.rope_embed(H=grid[0], W=grid[1])
    outputs = []
    current_indices = None
    current_rope = None
    compressed_rope = None
    return_layers = set(self.return_layers)

    for index, block in enumerate(model.blocks):
        if index < 2:
            x = block(x, rope_sincos=rope)
            if index == 1:
                dense = x[:, 1:]
                logits = topk.router(dense).squeeze(-1).float()
                probs = torch.sigmoid(logits)
                scores = torch.zeros_like(probs)
                if target_mask is not None:
                    if target_mask.shape[0] != batch:
                        raise ValueError("Target batch size must match image batch size")
                    scores = scores + target_mask.to(scores.dtype) * _training_targets_oracle_weight.get()
                selection_scores = _local_scores(probs, grid) + 0.1 * probs + scores
                selected = selection_scores.topk(min(topk.k, patch_count), dim=1).indices.sort(dim=1).values
                current_indices = selected
                current_rope = _rope_gather(rope, selected, batch)
                center_y = torch.floor((torch.arange(8, device=images.device, dtype=torch.float32) + 0.5) * grid[0] / 8).long()
                center_x = torch.floor((torch.arange(8, device=images.device, dtype=torch.float32) + 0.5) * grid[1] / 8).long()
                center_y, center_x = torch.meshgrid(center_y, center_x, indexing="ij")
                center_indices = (center_y * grid[1] + center_x).reshape(1, -1).expand(batch, -1)
                compressed_rope = _rope_gather(rope, center_indices, batch)
                current_rope = tuple(torch.cat((kept_rope, comp_rope), dim=2) for kept_rope, comp_rope in zip(current_rope, compressed_rope))
                comp = topk.compress(dense, grid)
                token_indices = selected.unsqueeze(-1).expand(-1, -1, dense.shape[-1])
                kept = dense.gather(1, token_indices)
                kept_probabilities = probs.gather(1, selected)
                gate = 1.0 + (kept_probabilities - kept_probabilities.detach())
                kept = kept * gate.unsqueeze(-1).to(dtype=kept.dtype)
                full_after_router = dense
                prefix = x[:, :1]
                x = torch.cat((prefix, kept, comp), dim=1)
                self._learned_topk_selection = selected.detach()
                self._learned_topk_grid = grid
                self._learned_topk_state = RoutingState(logits, target_mask, selected.detach(), grid)
        else:
            x = block(x, rope_sincos=current_rope)
            if index == 5 and topk.stage2_k is not None:
                refined = x[:, 1:1 + current_indices.shape[1]]
                second_logits = topk.router(refined).squeeze(-1).float()
                second_probs = torch.sigmoid(second_logits)
                spatial = second_probs.new_zeros((batch, patch_count)).scatter(1, current_indices, second_probs)
                second_scores = _local_scores(spatial, grid).gather(1, current_indices) + 0.1 * second_probs
                if target_mask is not None:
                    local_targets = target_mask.gather(1, current_indices).to(second_scores.dtype)
                    second_scores = second_scores + local_targets * _training_targets_oracle_weight.get()
                second_selected_local = second_scores.topk(
                    min(topk.stage2_k, refined.shape[1]), dim=1
                ).indices.sort(dim=1).values
                current_indices = current_indices.gather(1, second_selected_local)
                kept = refined.gather(1, second_selected_local.unsqueeze(-1).expand(-1, -1, refined.shape[-1]))
                gate = 1.0 + (second_probs.gather(1, second_selected_local) - second_probs.gather(1, second_selected_local).detach())
                kept = kept * gate.unsqueeze(-1).to(dtype=kept.dtype)
                kept_rope = _rope_gather(rope, current_indices, batch)
                current_rope = tuple(torch.cat((selected_rope, comp_rope), dim=2) for selected_rope, comp_rope in zip(kept_rope, compressed_rope))
                self._learned_topk_selection = current_indices.detach()
                self._learned_topk_state.indices = current_indices.detach()
                x = torch.cat((x[:, :1], kept, x[:, -64:]), dim=1)
            if index in return_layers:
                expanded = full_after_router.clone()
                expanded.scatter_(1, current_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]), x[:, 1:1 + current_indices.shape[1]])
                outputs.append((expanded, x[:, 0]))
    return outputs


_training_targets_oracle_weight: ContextVar[float] = ContextVar("learned_topk_oracle_weight", default=0.0)


def forward_with_routing(variant, images: torch.Tensor, targets=None, oracle_weight: float = 0.0):
    if not isinstance(oracle_weight, (int, float)) or not 0.0 <= oracle_weight <= 1.0:
        raise ValueError("oracle_weight must be between 0 and 1")
    if not variant.model.training:
        if oracle_weight != 0.0:
            raise ValueError("oracle_weight must be zero in evaluation mode")
        return variant.forward(images, None), None
    target_token = _training_targets.set(targets)
    weight_token = _training_targets_oracle_weight.set(float(oracle_weight))
    try:
        output = variant.forward(images, targets)
    finally:
        _training_targets.reset(target_token)
        _training_targets_oracle_weight.reset(weight_token)
    vit = variant.model.backbone.dinov3
    return output, getattr(vit, "_learned_topk_state", None)


def get_learned_selection(vit) -> tuple[torch.Tensor, tuple[int, int]]:
    selection = getattr(vit, "_learned_topk_selection", None)
    grid = getattr(vit, "_learned_topk_grid", None)
    if selection is None or grid is None:
        raise RuntimeError("Learned top-k selection is available after a forward pass")
    return selection, grid


def router_focal_loss(logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    targets = target_mask.to(device=logits.device, dtype=torch.float32)
    if logits.shape != targets.shape:
        raise ValueError("logits and target_mask must have the same shape")
    probabilities = logits.sigmoid()
    cross_entropy = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    alpha_t = 0.75 * targets + 0.25 * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t).pow(2.0) * cross_entropy
    positive = targets.sum()
    negative = (1.0 - targets).sum()
    positive_mean = (loss * targets).sum() / positive.clamp_min(1.0)
    negative_mean = (loss * (1.0 - targets)).sum() / negative.clamp_min(1.0)
    return positive_mean + 0.25 * negative_mean
