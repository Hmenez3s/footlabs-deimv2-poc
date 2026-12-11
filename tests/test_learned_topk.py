import torch
from torch import nn

from src.learned_topk import (
    forward_with_routing,
    get_learned_selection,
    install_learned_topk,
    router_focal_loss,
)


class SyntheticBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Linear(channels, channels)

    def forward(self, tokens, rope_sincos=None):
        if rope_sincos is not None:
            self.seen_rope = rope_sincos
            sin, cos = rope_sincos
            phase = sin.mean(dim=-1).squeeze(1).unsqueeze(-1)
            amplitude = cos.mean(dim=-1).squeeze(1).unsqueeze(-1)
            tokens = torch.cat((tokens[:, :1], tokens[:, 1:] + tokens[:, 1:] * amplitude + phase), dim=1)
        return tokens + self.proj(tokens) + 0.01 * tokens.mean(dim=1, keepdim=True)


class SyntheticTransformer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.patch_projection = nn.Conv2d(3, channels, kernel_size=16, stride=16)
        self.cls_token = nn.Parameter(torch.randn(1, 1, channels))
        self.blocks = nn.ModuleList([SyntheticBlock(channels) for _ in range(12)])

    def patch_embed(self, images):
        return self.patch_projection(images).flatten(2).transpose(1, 2)

    def rope_embed(self, H, W):
        positions = torch.arange(H * W, dtype=torch.float32, device=self.cls_token.device)
        sin = positions.sin().reshape(1, 1, -1, 1).expand(1, 1, -1, 64)
        cos = positions.cos().reshape(1, 1, -1, 1).expand(1, 1, -1, 64)
        return sin, cos


class SyntheticViT(nn.Module):
    def __init__(self, channels=192):
        super().__init__()
        self._model = SyntheticTransformer(channels)
        self.num_tokens = 1
        self.patch_size = 16
        self.embed_dim = channels
        self.return_layers = [3, 7, 11]

    def get_model(self):
        return self._model

    def forward(self, images):
        raise AssertionError("learned forward must be installed")


class SyntheticDetector(nn.Module):
    def __init__(self, vit):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.dinov3 = vit

    def forward(self, images, targets=None):
        features = self.backbone.dinov3(images)
        return sum(feature.square().mean() for feature, _ in features)


class SyntheticVariant:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def forward(self, images, targets=None):
        self.calls.append(targets)
        return self.model(images, targets)


def synthetic_variant(k=8, stage2_k=None):
    vit = SyntheticViT()
    install_learned_topk(vit, k, stage2_k)
    model = SyntheticDetector(vit)
    return SyntheticVariant(model), vit


def test_rope_trigonometric_values_are_gathered_at_exact_source_positions():
    for stage2_k, expected_count in ((None, 4), (2, 2)):
        variant, vit = synthetic_variant(k=4, stage2_k=stage2_k)
        variant.model.eval()
        variant.forward(torch.randn(2, 3, 64, 64))
        indices, grid = get_learned_selection(vit)
        assert grid == (4, 4)
        assert indices.shape == (2, expected_count)
        source_sin, source_cos = vit._model.rope_embed(H=4, W=4)
        torch.testing.assert_close(source_sin[0, 0, :, 0][indices], indices.float().sin())
        torch.testing.assert_close(source_cos[0, 0, :, 0][indices], indices.float().cos())
        first_sin, first_cos = vit._model.blocks[2].seen_rope
        candidates_sin = source_sin[0, 0, :, 0]
        candidates_cos = source_cos[0, 0, :, 0]
        ray_error = ((first_sin[:, 0, :4, 0, None] - candidates_sin).square()
                     + (first_cos[:, 0, :4, 0, None] - candidates_cos).square())
        first_indices = ray_error.argmin(dim=-1)
        torch.testing.assert_close(first_sin[:, 0, :4, 0], candidates_sin[first_indices])
        torch.testing.assert_close(first_cos[:, 0, :4, 0], candidates_cos[first_indices])
        if stage2_k is None:
            assert torch.equal(first_indices, indices)
        else:
            assert (indices[:, :, None] == first_indices[:, None, :]).any(-1).all()
        torch.testing.assert_close(first_sin.square() + first_cos.square(), torch.ones_like(first_sin))
        center_y = torch.floor((torch.arange(8, dtype=torch.float32) + 0.5) * 4 / 8).long()
        center_x = torch.floor((torch.arange(8, dtype=torch.float32) + 0.5) * 4 / 8).long()
        center_y, center_x = torch.meshgrid(center_y, center_x, indexing="ij")
        centers = (center_y * 4 + center_x).reshape(-1)
        torch.testing.assert_close(first_sin[:, 0, 4:4 + 64, 0], centers.float().sin().expand(2, -1))
        torch.testing.assert_close(first_cos[:, 0, 4:4 + 64, 0], centers.float().cos().expand(2, -1))
        if stage2_k is not None:
            final_sin, final_cos = vit._model.blocks[6].seen_rope
            torch.testing.assert_close(final_sin[:, 0, :2, 0], indices.float().sin())
            torch.testing.assert_close(final_cos[:, 0, :2, 0], indices.float().cos())


def test_top_k_is_clamped_to_spatial_grid_size():
    variant, vit = synthetic_variant(k=20)
    variant.model.eval()
    variant.forward(torch.randn(1, 3, 64, 64))
    indices, grid = get_learned_selection(vit)
    assert grid == (4, 4)
    assert torch.equal(indices, torch.arange(16).view(1, 16))

def test_eval_ignores_targets_before_backbone_and_decoder():
    variant, _ = synthetic_variant(k=4)
    variant.model.eval()
    images = torch.randn(1, 3, 64, 64)
    supplied_targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]])}]
    output, route = forward_with_routing(variant, images, supplied_targets)
    assert output.ndim == 0
    assert route is None
    assert variant.calls[-1] is None


def test_training_targets_reach_router_through_scoped_context():
    variant, _ = synthetic_variant(k=4)
    variant.model.train()
    targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]])}]
    _, route = forward_with_routing(variant, torch.randn(1, 3, 64, 64), targets, oracle_weight=1.0)
    assert variant.calls[-1] is targets
    assert route.logits.shape == (1, 16)
    assert route.target_mask.shape == (1, 16)
    assert route.target_mask.dtype == torch.float32
    assert route.target_mask.sum() > 0


def test_all_learned_router_and_compression_projection_parameters_backpropagate():
    variant, _ = synthetic_variant(k=8)
    variant.model.train()
    loss = variant.forward(torch.randn(1, 3, 64, 64))
    loss.backward()
    learned = variant.model.backbone.dinov3.learned_topk
    parameters = list(learned.router.parameters()) + list(learned.comp_proj.parameters())
    assert parameters
    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_router_focal_loss_uses_float32_and_includes_negative_only_frames():
    logits = torch.tensor([[-2.0, 1.0]], dtype=torch.float16, requires_grad=True)
    targets = torch.zeros_like(logits)
    loss = router_focal_loss(logits, targets)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
