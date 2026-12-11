from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset


@dataclass(frozen=True)
class DatasetSpec:
    train: list[Path]
    val: list[Path]
    dataset_sha256: str
    train_sha256: str
    val_sha256: str


def _path_digest(paths: Sequence[Path]) -> str:
    canonical = json.dumps(
        [path.as_posix() for path in paths], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _split_paths(value: Any, root: Path, split: str) -> list[Path]:
    declared = value if isinstance(value, list) else [value]
    if not declared:
        raise ValueError(f"Dataset split {split!r} must not be empty")
    result: list[Path] = []
    for item in declared:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Dataset split {split!r} entries must be non-empty paths")
        source = Path(item.strip())
        source = source if source.is_absolute() else root / source
        source = source.resolve()
        if source.suffix.lower() == ".txt":
            with source.open("r", encoding="utf-8-sig") as stream:
                entries = [line.strip() for line in stream if line.strip()]
            for entry in entries:
                path = Path(entry)
                result.append(Path(os.path.abspath(path if path.is_absolute() else root / path)))
        else:
            result.append(source)
    if not result:
        raise ValueError(f"Dataset split {split!r} contains no image paths")
    return result


def resolve_dataset(yaml_path: Path) -> DatasetSpec:
    yaml_path = Path(yaml_path).resolve()
    with yaml_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping")
    class_count = config.get("nc")
    if not isinstance(class_count, int) or isinstance(class_count, bool) or class_count != 1:
        raise ValueError("Dataset YAML must declare exactly one class (nc: 1)")
    if config.get("names") not in ({0: "ball"}, {"0": "ball"}, ["ball"]):
        raise ValueError("Dataset YAML must identify class 0 as ball")
    if "train" not in config or "val" not in config:
        raise ValueError("Dataset YAML must declare train and val splits")
    declared_root = config.get("path", ".")
    if not isinstance(declared_root, str):
        raise ValueError("Dataset YAML path must be a string")
    root_path = Path(declared_root)
    root = (root_path if root_path.is_absolute() else yaml_path.parent / root_path).resolve()
    train = _split_paths(config["train"], root, "train")
    val = _split_paths(config["val"], root, "val")
    if len(set(val)) != len(val):
        raise ValueError("Validation split contains duplicate normalized paths")
    overlap = set(train).intersection(val)
    if overlap:
        raise ValueError(f"Train and validation splits overlap at {len(overlap)} normalized paths")
    train_sha256 = _path_digest(train)
    val_sha256 = _path_digest(val)
    dataset_sha256 = hashlib.sha256(
        json.dumps(
            {"train": train_sha256, "val": val_sha256},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    ).hexdigest()
    return DatasetSpec(train, val, dataset_sha256, train_sha256, val_sha256)


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_indices = [index for index, part in enumerate(parts) if part.lower() == "images"]
    if image_indices:
        parts[image_indices[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def _read_labels(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Missing label file: {path}")
    boxes: list[list[float]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected class and four box values")
            if fields[0] != "0":
                raise ValueError(f"{path}:{line_number}: only class 0 is supported")
            try:
                cx, cy, width, height = (float(value) for value in fields[1:])
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid box value") from error
            if not all(math.isfinite(value) for value in (cx, cy, width, height)):
                raise ValueError(f"{path}:{line_number}: box values must be finite")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError(f"{path}:{line_number}: invalid normalized box extent")
            x0 = max(0.0, cx - width / 2)
            y0 = max(0.0, cy - height / 2)
            x1 = min(1.0, cx + width / 2)
            y1 = min(1.0, cy + height / 2)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"{path}:{line_number}: box has no positive area after clipping")
            boxes.append([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)


def _seed_for_sample(seed: int, epoch: int, index: int) -> int:
    payload = f"{seed}:{epoch}:{index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


class YoloFrames(Dataset):
    """Read YOLO images and labels; target orig_size is [height, width]."""

    def __init__(
        self,
        paths: Sequence[Path],
        size: int = 1024,
        *,
        training: bool = False,
        seed: int = 17,
        epoch: int = 0,
    ) -> None:
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError("size must be a positive integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.paths = tuple(Path(path) for path in paths)
        self.size = size
        self.training = training
        self.seed = seed
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_path = self.paths[index]
        boxes = _read_labels(_label_path(image_path))
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        orig_size = (image.height, image.width)
        if self.training and random.Random(_seed_for_sample(self.seed, self.epoch, index)).random() < 0.5:
            image = ImageOps.mirror(image)
            if boxes.numel():
                boxes[:, 0] = 1 - boxes[:, 0]
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)
        mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        std = tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
        tensor = (tensor - mean) / std
        target = {
            "boxes": boxes,
            "labels": torch.zeros((len(boxes),), dtype=torch.long),
            "length": torch.tensor(len(boxes), dtype=torch.long),
            "size": torch.tensor((self.size, self.size), dtype=torch.long),
            "orig_size": torch.tensor(orig_size, dtype=torch.long),
            "image_id": torch.tensor(index, dtype=torch.long),
        }
        return tensor, target


def collate_frames(batch: Sequence[tuple[torch.Tensor, dict[str, torch.Tensor]]]):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def epoch_loader(
    spec: DatasetSpec,
    split: str,
    *,
    size: int,
    batch_size: int,
    workers: int,
    seed: int,
    epoch: int,
    start_index: int = 0,
) -> DataLoader:
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")
    if batch_size <= 0 or workers < 0 or epoch < 0 or start_index < 0:
        raise ValueError("batch_size must be positive; workers, epoch and start_index non-negative")
    paths = spec.train if split == "train" else spec.val
    dataset = YoloFrames(paths, size=size, training=split == "train", seed=seed, epoch=epoch)
    generator = torch.Generator()
    generator.manual_seed(seed + epoch)
    indices = torch.randperm(len(dataset), generator=generator).tolist() if split == "train" else list(range(len(dataset)))
    if start_index > len(indices):
        raise ValueError("start_index exceeds the number of split entries")
    sampler = Subset(dataset, indices[start_index:])
    return DataLoader(
        sampler,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_frames,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )
