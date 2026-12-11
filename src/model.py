from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "baseline": ROOT / "configs" / "baseline.yml",
    "level1": ROOT / "configs" / "level1.yml",
    "topk": ROOT / "configs" / "topk.yml",
}
SIZES = {640, 896, 1024, 2048}
PRECISIONS = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SPORTS_BALL_COCO_LABEL = 32
DERIVED_CHECKPOINT_KEYS = {"decoder.up", "decoder.reg_scale"}


@dataclass
class ModelVariant:
    model: torch.nn.Module
    criterion: torch.nn.Module
    postprocessor: torch.nn.Module
    name: str
    size: int
    queries: int
    precision: str
    backend: str
    checkpointing: bool

    def forward(self, images: torch.Tensor, targets: Any = None):
        with _attention_context(self.backend), torch.autocast(
            device_type=images.device.type,
            dtype=PRECISIONS[self.precision],
            enabled=self.precision != "fp32",
        ):
            return self.model(images, targets)


def _attention_context(backend: str):
    if backend == "default":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    selected = {
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
    }[backend]
    return sdpa_kernel(selected)


def _load_checkpoint(model: torch.nn.Module, weights: Path) -> None:
    from safetensors.torch import load_file

    source = load_file(str(weights), device="cpu")
    if "state_dict" in source and isinstance(source["state_dict"], dict):
        source = source["state_dict"]
    target = model.state_dict()
    expected_classes = 80
    remapped: dict[str, torch.Tensor] = {}
    ignored_buffers = {"decoder.anchors", "decoder.valid_mask"}

    for name, value in source.items():
        key = name.removeprefix("module.")
        if key in ignored_buffers:
            continue
        if key not in target:
            raise KeyError(f"Unexpected checkpoint tensor: {name}")
        if key.endswith(("enc_score_head.weight", "enc_score_head.bias")) or ".dec_score_head." in key:
            if value.shape[0] != expected_classes or target[key].shape[0] != 1:
                raise ValueError(f"Unsupported score-head shape for {name}: {tuple(value.shape)}")
            value = value[SPORTS_BALL_COCO_LABEL : SPORTS_BALL_COCO_LABEL + 1]
        elif key.endswith("denoising_class_embed.weight"):
            if value.shape[0] != expected_classes + 1 or target[key].shape[0] != 2:
                raise ValueError(f"Unsupported denoising embedding shape for {name}: {tuple(value.shape)}")
            value = torch.cat((value[SPORTS_BALL_COCO_LABEL : SPORTS_BALL_COCO_LABEL + 1], value[-1:]))
        if value.shape != target[key].shape:
            raise ValueError(f"Checkpoint shape mismatch for {name}: {tuple(value.shape)} != {tuple(target[key].shape)}")
        remapped[key] = value

    missing = set(target) - set(remapped) - ignored_buffers
    if missing != DERIVED_CHECKPOINT_KEYS:
        raise KeyError(f"Unexpected missing checkpoint tensors: {sorted(missing)}")
    model.load_state_dict(
        {**remapped, **{key: target[key] for key in ignored_buffers | DERIVED_CHECKPOINT_KEYS}},
        strict=True,
    )


def _install_checkpointing(vit: torch.nn.Module, backend: str) -> None:
    for block in vit.get_model().blocks:
        original_forward = block.forward

        def train_forward(*args, _original=original_forward, _block=block, **kwargs):
            if not _block.training or not torch.is_grad_enabled():
                return _original(*args, **kwargs)

            def run_block(*inputs):
                with _attention_context(backend):
                    return _original(*inputs, **kwargs)

            return checkpoint(run_block, *args, use_reentrant=False)

        block.forward = train_forward


def build_variant(
    variant: str,
    size: int,
    weights: Path,
    *,
    queries: int | None = None,
    precision: str | None = None,
    backend: str | None = None,
    k: int | None = None,
    router_mode: str = "zeroshot",
) -> ModelVariant:
    if variant not in CONFIGS:
        raise ValueError(f"Unknown variant: {variant}")
    if size not in SIZES:
        raise ValueError(f"size must be one of {sorted(SIZES)}")
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k <= 0):
        raise ValueError("k must be a positive integer")
    from deimv2.engine.core import YAMLConfig

    if queries is not None and queries not in {25, 300}:
        raise ValueError("queries must be 25 or 300")
    query_overrides = (
        {"DEIMTransformer": {"num_queries": queries}, "PostProcessor": {"num_top_queries": queries}}
        if queries is not None else {}
    )
    config = YAMLConfig(str(CONFIGS[variant]), eval_spatial_size=[size, size], **query_overrides)
    selected_queries = config.yaml_cfg["DEIMTransformer"]["num_queries"]
    settings = config.yaml_cfg["poc"]
    selected_precision = precision or settings["precision"]
    if selected_precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    if selected_precision == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        selected_precision = "fp16"
    selected_backend = backend or settings["backend"]
    if selected_backend not in {"default", "efficient", "flash"}:
        raise ValueError("backend must be default, efficient, or flash")

    model = config.model
    if model.decoder.learn_query_content:
        raise ValueError("Expected encoder top-k queries without a learned query embedding")
    _load_checkpoint(model, Path(weights))
    logging.getLogger(__name__).info(
        "%s: %d matching queries; %d training denoising queries",
        variant,
        selected_queries,
        model.decoder.num_denoising,
    )
    if variant == "topk":
        from src.topk_pruning import install_topk_pruning

        install_topk_pruning(model.backbone.dinov3, 512 if k is None else k, router_mode)
    checkpointing = settings["checkpointing"]
    if checkpointing:
        _install_checkpointing(model.backbone.dinov3, selected_backend)
    return ModelVariant(
        model=model,
        criterion=config.criterion,
        postprocessor=config.postprocessor,
        name=variant,
        size=size,
        queries=selected_queries,
        precision=selected_precision,
        backend=selected_backend,
        checkpointing=checkpointing,
    )
