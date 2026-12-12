#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_convert, box_iou

SIZE = 1024
MASK_INDICES = (6291, 2097)
SCORE_THRESHOLDS = (0.25, 0.50)


def load_checkpoint(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError(f"{path}: expected trainer checkpoint with a model state dict")
    return state


def targets_for_batch(targets: Any, batch_size: int) -> list[dict[str, Any]]:
    if isinstance(targets, (list, tuple)) and len(targets) == batch_size:
        return list(targets)
    if isinstance(targets, dict):
        expanded = []
        for index in range(batch_size):
            sample = {}
            for key, value in targets.items():
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == batch_size:
                    sample[key] = value[index]
                elif isinstance(value, (list, tuple)) and len(value) == batch_size:
                    sample[key] = value[index]
                else:
                    sample[key] = value
            expanded.append(sample)
        return expanded
    raise TypeError("Validation loader must yield per-image target dictionaries")


def scalar_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def target_boxes(target: dict[str, Any]) -> torch.Tensor:
    length = scalar_int(target["length"])
    boxes = torch.as_tensor(target["boxes"], dtype=torch.float32).reshape(-1, 4)[:length]
    if not torch.isfinite(boxes).all():
        raise ValueError("Ground-truth boxes contain non-finite values")
    return boxes


def ground_truth_record(target: dict[str, Any]) -> tuple[int, int, int, torch.Tensor]:
    image_id = scalar_int(target["image_id"])
    size = torch.as_tensor(target["orig_size"], dtype=torch.int64).reshape(-1)
    if size.numel() != 2:
        raise ValueError("orig_size must contain [height, width]")
    height, width = map(int, size.tolist())
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid original image size: {height}x{width}")
    boxes = box_convert(target_boxes(target), "cxcywh", "xyxy").clamp(0, 1)
    boxes *= boxes.new_tensor([width, height, width, height])
    return image_id, height, width, boxes


def coco_evaluate(image_records: list[dict[str, Any]], detections: list[dict[str, Any]]) -> dict[str, float | None]:
    from faster_coco_eval import COCO, COCOeval_faster

    ground_truth = COCO()
    ground_truth.dataset = {
        "images": [{"id": record["image_id"], "height": record["height"], "width": record["width"]}
                    for record in image_records],
        "annotations": [],
        "categories": [{"id": 1, "name": "ball"}],
    }
    annotation_id = 1
    for record in image_records:
        for box in record["boxes"]:
            x0, y0, x1, y1 = box.tolist()
            ground_truth.dataset["annotations"].append({
                "id": annotation_id, "image_id": record["image_id"], "category_id": 1,
                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
            })
            annotation_id += 1
    ground_truth.createIndex()
    if detections:
        result = ground_truth.loadRes(detections)
    else:
        result = COCO()
        result.dataset = {**ground_truth.dataset, "annotations": []}
        result.createIndex()
    evaluator = COCOeval_faster(ground_truth, result, "bbox", print_function=lambda *_: None)
    evaluator.params.imgIds = [record["image_id"] for record in image_records]
    evaluator.params.catIds = [1]
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats
    return {"AP50_95": float(stats[0]), "AP50": float(stats[1])}


def greedy_counts(prediction: dict[str, torch.Tensor], truth: torch.Tensor, threshold: float) -> dict[str, int | float | None]:
    keep = prediction["scores"] >= threshold
    boxes, scores = prediction["boxes"][keep], prediction["scores"][keep]
    order = torch.argsort(scores, descending=True)
    boxes = boxes[order]
    overlap = box_iou(boxes, truth) if len(boxes) and len(truth) else boxes.new_zeros((len(boxes), len(truth)))
    used: set[int] = set()
    matched = 0
    for row in range(len(boxes)):
        candidates = [(float(overlap[row, col]), col) for col in range(len(truth))
                      if col not in used and overlap[row, col] >= 0.5]
        if candidates:
            _, col = max(candidates)
            used.add(col)
            matched += 1
    fp = len(boxes) - matched
    return {
        "tp": matched, "fp": fp, "ground_truth": len(truth), "predictions": len(boxes),
        "precision": matched / len(boxes) if len(boxes) else None,
        "recall": matched / len(truth) if len(truth) else None,
    }


def selection_mask(indices: torch.Tensor, grid: tuple[int, int], expected: int) -> torch.Tensor:
    height, width = grid
    flat = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if height <= 0 or width <= 0 or flat.numel() != expected or (flat < 0).any() or (flat >= height * width).any():
        raise ValueError(f"Invalid learned selection for K={expected}, grid={grid}")
    selected = torch.zeros(height * width, dtype=torch.bool)
    selected[flat] = True
    if int(selected.sum()) != expected:
        raise ValueError("Router selection contains duplicate patch indices")
    return selected.reshape(height, width)


def patch_intersections(grid: tuple[int, int], boxes: torch.Tensor) -> torch.Tensor:
    height, width = grid
    rows = torch.arange(height, dtype=torch.float32)[:, None]
    columns = torch.arange(width, dtype=torch.float32)[None, :]
    left, top, right, bottom = boxes.unbind(1)
    return ((columns + 1) / width > left[:, None, None]) & (columns / width < right[:, None, None]) & (
        (rows + 1) / height > top[:, None, None]) & (rows / height < bottom[:, None, None])




def draw_mask(image_path: Path, kept: torch.Tensor, gt_boxes: torch.Tensor, output: Path, label: str) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    rows, columns = kept.shape
    for row in range(rows):
        for column in range(columns):
            if not kept[row, column]:
                draw.rectangle((column * image.width / columns, row * image.height / rows,
                                (column + 1) * image.width / columns, (row + 1) * image.height / rows),
                               fill=(12, 14, 18, 170))
    image = Image.alpha_composite(image.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(image)
    scale = image.width, image.height, image.width, image.height
    for box in gt_boxes.tolist():
        coords = tuple(box[i] * scale[i] for i in range(4))
        draw.rectangle(coords, outline="#45ff61", width=3)
    draw.text((6, 6), label, fill="white", stroke_width=2, stroke_fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


def timed_forward(call, device: torch.device, inputs: torch.Tensor) -> dict[str, float | int]:
    for _ in range(20):
        with torch.inference_mode():
            call(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        wall_start = time.perf_counter()
        for _ in range(100):
            with torch.inference_mode():
                call(inputs)
        end.record()
        torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - wall_start) * 10
        event_ms = start.elapsed_time(end) / 100
        return {"iterations": 100, "cuda_event_ms_mean": event_ms, "wall_ms_mean": wall_ms,
                "allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device)}
    start = time.perf_counter()
    for _ in range(100):
        with torch.inference_mode():
            call(inputs)
    return {"iterations": 100, "wall_ms_mean": (time.perf_counter() - start) * 10,
            "allocated_bytes": None, "reserved_bytes": None}


def gpu_resident_backward_probe(variant, learned, device, microbatch):
    from src.learned_topk import forward_with_routing, router_focal_loss

    variant.model.train()
    variant.criterion.to(device).train()
    images = torch.rand((microbatch, 3, SIZE, SIZE), device=device)
    targets = [{"labels": torch.zeros(1, dtype=torch.long, device=device),
                "boxes": torch.tensor([[0.5, 0.5, 0.015, 0.02]], device=device)}
               for _ in range(microbatch)]

    def step():
        variant.model.zero_grad(set_to_none=True)
        outputs, route = (forward_with_routing(variant, images, targets, oracle_weight=0.0)
                          if learned else (variant.forward(images, targets), None))
        loss = sum(variant.criterion(outputs, targets, epoch=0, step=0, global_step=0, epoch_step=1).values())
        if route is not None:
            aux = router_focal_loss(route.logits, route.target_mask)
            weight = (0.1 * loss.detach().abs() / aux.detach().abs().clamp_min(1e-12)).clamp_max(4.0)
            loss = loss + weight * aux
        loss.backward()
        return loss.detach()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(3):
        loss = step()
    end.record()
    end.synchronize()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite GPU-resident backward probe")
    elapsed = start.elapsed_time(end) / 1000
    variant.model.zero_grad(set_to_none=True)
    variant.model.eval()
    return {"microbatch": microbatch, "warmup": 2, "iterations": 3,
            "cuda_event_images_per_second": 3 * microbatch / elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "scope": "GPU-resident synthetic tensors, forward+criterion+backward; CUDA stream span; no loader, H2D or optimizer step"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Exp A full validation and routing diagnostics")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--masks-out", type=Path, default=Path("outputs/exp_a_masks"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--gpu-name", choices=("RTX 3060", "RTX 5070 Ti"), default="RTX 3060")
    parser.add_argument("--runs", nargs="+", choices=("dense", "k1024", "k512"))
    parser.add_argument("--partial-update", type=int, help="Evaluate exactly this saved update of one unfinished run")
    parser.add_argument("--mask-index", type=int, action="append")
    args = parser.parse_args()
    if args.workers < 0 or args.batch < 1:
        parser.error("--workers must be nonnegative and --batch must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    selected_runs = args.runs or ["dense", "k1024", "k512"]
    if len(set(selected_runs)) != len(selected_runs):
        parser.error("Duplicate run names")
    if args.partial_update is not None and (len(selected_runs) != 1 or args.partial_update < 1):
        parser.error("--partial-update requires one run and a positive checkpoint update")
    mask_indices = tuple(args.mask_index) if args.mask_index is not None else MASK_INDICES

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.exp_a_data import epoch_loader, resolve_dataset
    from src.learned_topk import forward_with_routing, get_learned_selection, install_learned_topk
    from src.model import build_variant
    from src.topk_pruning import get_topk_selection

    spec = resolve_dataset(args.dataset)
    if len(set(mask_indices)) != len(mask_indices) or any(index < 0 or index >= len(spec.val) for index in mask_indices):
        parser.error("Mask indices must be unique validation-frame indices")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU to CUDA")
    gpu_name = torch.cuda.get_device_name(0)
    if args.gpu_name not in gpu_name:
        raise RuntimeError(f"Expected one visible {args.gpu_name}, found {gpu_name}")
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    limit = min(11 * 1024 ** 3 - 1, free_bytes - 512 * 1024 ** 2)
    if limit <= 0:
        raise RuntimeError("Insufficient free CUDA memory")
    torch.cuda.set_per_process_memory_fraction(limit / total_bytes, 0)
    device = torch.device("cuda")
    result: dict[str, Any] = {
        "evaluation_version": 1, "task": "stage-1-exp-a-full-eval-diagnostic", "dataset_yaml": str(args.dataset),
        "weights": str(args.weights), "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "input_size": SIZE, "device": str(device), "gpu_name": gpu_name, "torch": torch.__version__,
        "dataset": {"resolved_sha256": spec.dataset_sha256, "train_sha256": spec.train_sha256,
                    "val_sha256": spec.val_sha256, "val_frames": len(spec.val)},
        "runs": {},
    }
    mask_data: dict[int, dict[str, Any]] = {}

    for run_name in selected_runs:
        checkpoint_path = args.run_root / run_name / "last.pth"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        completion_path = checkpoint_path.parent / "result.json"
        if args.partial_update is not None and completion_path.exists():
            raise ValueError(f"Run is already complete: {run_name}")
        run_metadata_path = completion_path if args.partial_update is None else checkpoint_path.parent / "run.json"
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        checkpoint = load_checkpoint(checkpoint_path)
        identity = run_metadata["identity"]
        if (checkpoint.get("identity") != identity or identity["run"] != run_name or identity["size"] != SIZE
                or identity["dataset_resolved_sha256"] != spec.dataset_sha256
                or identity["weights_sha256"] != result["weights_sha256"]):
            raise ValueError(f"Training receipt does not match the evaluation inputs: {run_name}")
        if args.partial_update is None:
            if run_metadata["status"] != "complete":
                raise ValueError(f"Run is not complete: {run_name}")
        else:
            if checkpoint["updates_done"] != args.partial_update or not 0 <= checkpoint["epoch"] < identity["epochs"]:
                raise ValueError(f"Expected an unfinished checkpoint at update {args.partial_update}: {run_name}")
            run_metadata = {**run_metadata, "status": "partial", "updates": checkpoint["updates_done"],
                            "epochs": checkpoint["epoch"], "totals": {"images": checkpoint["totals"]["images"]}}
        k = {"dense": None, "k1024": 1024, "k512": 512}[run_name]
        variant = build_variant("level1", SIZE, args.weights, queries=25)
        vit = variant.model.backbone.dinov3
        if k is not None:
            install_learned_topk(vit, k)
        variant.model.load_state_dict(checkpoint["model"], strict=True)
        variant.model.to(device).eval()

        loader = epoch_loader(spec, "val", size=SIZE, batch_size=args.batch, workers=args.workers, seed=17,
                              epoch=0, start_index=0)
        image_records: list[dict[str, Any]] = []
        detections: list[dict[str, Any]] = []
        frame_metrics = {"0.25": {"tp": 0, "fp": 0, "ground_truth": 0, "frames": 0},
                         "0.50": {"tp": 0, "fp": 0, "ground_truth": 0, "frames": 0}}
        router_frame_hits = 0
        router_gt_kept_fraction_sum = 0.0
        router_gt_count = 0
        router_positive_frames = 0
        count = 0
        masks_requested = set(mask_indices)
        with torch.inference_mode():
            for images, batch_targets in loader:
                images = images.to(device)
                targets = targets_for_batch(batch_targets, images.shape[0])
                if k is None:
                    outputs = variant.forward(images)
                else:
                    outputs, _ = forward_with_routing(variant, images, targets=None, oracle_weight=0)
                logits = outputs["pred_logits"].float().squeeze(-1).cpu()
                boxes = box_convert(outputs["pred_boxes"].float().cpu(), "cxcywh", "xyxy").clamp(0, 1)
                if not torch.isfinite(logits).all() or not torch.isfinite(boxes).all():
                    raise ValueError("Non-finite validation output")
                scores = logits.sigmoid()
                if k is not None:
                    indices, grid = get_learned_selection(vit)
                    indices = indices.cpu()
                for offset, target in enumerate(targets):
                    image_id, height, width, gt = ground_truth_record(target)
                    if image_id != count:
                        raise ValueError(f"Validation image indices must be sequential: expected {count}, got {image_id}")
                    count += 1
                    image_records.append({"image_id": image_id, "height": height, "width": width,
                                          "boxes": gt, "negative": len(gt) == 0})
                    native_scale = boxes.new_tensor([width, height, width, height])
                    native_xyxy = boxes[offset] * native_scale
                    for box, score in zip(native_xyxy.tolist(), scores[offset].tolist()):
                        x0, y0, x1, y1 = box
                        detections.append({"image_id": image_id, "category_id": 1,
                                           "bbox": [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)],
                                           "score": score})
                    for threshold in SCORE_THRESHOLDS:
                        metric = greedy_counts({"boxes": native_xyxy, "scores": scores[offset]}, gt, threshold)
                        aggregate = frame_metrics[f"{threshold:.2f}"]
                        for key in ("tp", "fp", "ground_truth"):
                            aggregate[key] += int(metric[key])
                        aggregate["frames"] += 1
                    if image_id in masks_requested:
                        mask_data[image_id] = {"path": spec.val[image_id],
                                               "boxes": (gt / gt.new_tensor([width, height, width, height])).detach().cpu(),
                                               "orig_size": (height, width)}
                    if k is not None:
                        selection = selection_mask(indices[offset], grid, k)
                        if len(gt):
                            router_positive_frames += 1
                            normalized_gt = gt / gt.new_tensor([width, height, width, height])
                            intersections = patch_intersections(grid, normalized_gt)
                            router_frame_hits += int(bool((intersections & selection).any()))
                            fractions = (intersections & selection).flatten(1).sum(1).float() / intersections.flatten(1).sum(1).clamp_min(1)
                            router_gt_kept_fraction_sum += float(fractions.sum())
                            router_gt_count += len(gt)
                        if image_id in masks_requested:
                            route_mask = mask_data.setdefault(-image_id - 1, {})
                            route_mask[run_name] = selection
        if count != len(spec.val):
            raise ValueError(f"Expected {len(spec.val)} validation frames, got {count}")
        negative_count = sum(record["negative"] for record in image_records)
        max_boxes = max((len(record["boxes"]) for record in image_records), default=0)
        composition = {"val_frames": count, "negative_frames": negative_count, "max_boxes_per_frame": max_boxes}
        if result.setdefault("validation_composition", composition) != composition:
            raise ValueError("Validation composition changed between runs")
        for threshold, aggregate in frame_metrics.items():
            denom_preds = aggregate["tp"] + aggregate["fp"]
            aggregate["precision"] = aggregate["tp"] / denom_preds if denom_preds else None
            aggregate["recall"] = aggregate["tp"] / aggregate["ground_truth"] if aggregate["ground_truth"] else None
            aggregate["false_positives_per_frame"] = aggregate["fp"] / aggregate["frames"] if aggregate["frames"] else None
        routing = None if k is None else {
            "selection_k": k,
            "positive_frames_with_kept_gt_patch": router_frame_hits,
            "positive_frame_denominator": router_positive_frames,
            "positive_frame_fraction": router_frame_hits / router_positive_frames if router_positive_frames else None,
            "gt_fraction_kept_patch_sum": router_gt_kept_fraction_sum,
            "gt_denominator": router_gt_count,
            "mean_gt_fraction_of_intersecting_patches_kept": router_gt_kept_fraction_sum / router_gt_count if router_gt_count else None,
        }
        ap = coco_evaluate(image_records, detections)
        latency: dict[str, Any] = {}
        synthetic = torch.zeros((1, 3, SIZE, SIZE), device=device)
        forward = (lambda tensor: variant.forward(tensor)) if k is None else (
            lambda tensor: forward_with_routing(variant, tensor, targets=None, oracle_weight=0)[0])
        for batch_size in (1, 8):
            sample = synthetic.expand(batch_size, -1, -1, -1).contiguous()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            latency[f"batch_{batch_size}"] = timed_forward(forward, device, sample)
            if device.type == "cuda":
                latency[f"batch_{batch_size}"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                latency[f"batch_{batch_size}"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        compute_probe = gpu_resident_backward_probe(variant, k is not None, device, identity["microbatch_size"])
        result["runs"][run_name] = {
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "trainer_result": run_metadata, "metrics": {"COCO": ap, "thresholds": frame_metrics},
            "training_compute_probe": compute_probe,
            "router": {"k": k, "diagnostics": routing}, "latency": latency,
            "summary": {"AP50": ap["AP50"], "AP50_95": ap["AP50_95"],
                        "micro_threshold_metrics": frame_metrics, "router_diagnostics": routing},
        }
        del variant, vit, forward
        print(f"Evaluated {run_name}: {count} frames; AP50={ap['AP50']:.5f}", flush=True)

    if any(index not in mask_data for index in mask_indices):
        raise ValueError("The requested mask indices were not observed in validation")
    args.masks_out.mkdir(parents=True, exist_ok=False)
    topk_masks: dict[int, dict[str, torch.Tensor]] = {}
    mask_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run_name in selected_runs:
        if run_name == "dense":
            continue
        k = {"k1024": 1024, "k512": 512}[run_name]
        topk = build_variant("topk", SIZE, args.weights, queries=25, k=k)
        topk.model.to(mask_device).eval()
        topk_masks[run_name] = {}
        with torch.inference_mode():
            for image_id in mask_indices:
                sample = mask_data[image_id]
                with Image.open(sample["path"]) as source:
                    pixels = np.asarray(source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                input_tensor = torch.from_numpy(pixels).permute(2, 0, 1)
                mean = input_tensor.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = input_tensor.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                output_tensor = ((input_tensor - mean) / std).unsqueeze(0).to(mask_device)
                topk.forward(output_tensor)
                indices, grid = get_topk_selection(topk.model.backbone.dinov3)
                topk_masks[run_name][image_id] = selection_mask(indices[0], grid, k)
        del topk
    for image_id in mask_indices:
        sample = mask_data.get(image_id)
        if sample is None:
            raise ValueError(f"Mask frame {image_id} unavailable")
        for run_name in selected_runs:
            if run_name == "dense":
                continue
            kept = mask_data.get(-image_id - 1, {}).get(run_name)
            if kept is not None:
                k = {"k1024": 1024, "k512": 512}[run_name]
                draw_mask(sample["path"], kept, sample["boxes"],
                          args.masks_out / f"frame-{image_id}-{run_name}-learned.png", f"{run_name} learned, frame {image_id}")
                draw_mask(sample["path"], topk_masks[run_name][image_id], sample["boxes"],
                          args.masks_out / f"frame-{image_id}-{run_name}-zeroshot.png", f"topk-{k} zero-shot, frame {image_id}")
    result["mask_artifacts"] = {"directory": str(args.masks_out), "indices": list(mask_indices),
                                "box_scope": "YOLO boxes are normalized cxcywh targets converted to original-frame xyxy coordinates.",
                                "note": "Original validation images and normalized YOLO boxes are used for full-resolution mask overlays."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
