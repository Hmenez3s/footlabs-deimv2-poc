#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from itertools import islice
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def arguments():
    parser = argparse.ArgumentParser(description="Train a Stage-1 DEIMv2 router variant.")
    parser.add_argument("--run", choices=("dense", "k1024", "k512"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-update", type=int, help="Save a partial checkpoint without shortening the training schedule")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/deimv2_s_coco.safetensors")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exp_a.yml")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--microbatch-size", type=int)
    parser.add_argument("--workers", type=int, help="Override data-loader workers without changing checkpoint identity")
    parser.add_argument("--gpu-name", choices=("RTX 3060", "RTX 5070 Ti"), default="RTX 3060")
    return parser.parse_args()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_checkpoint(path, state):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def optimizer_for(variant, config):
    backbone, detector = [], []
    for name, parameter in variant.model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone if "backbone.dinov3" in name and ".learned_topk." not in name else detector).append(parameter)
    groups = []
    if detector:
        groups.append({"params": detector, "lr": config["learning_rate"], "initial_lr": config["learning_rate"]})
    if backbone:
        groups.append({"params": backbone, "lr": config["backbone_learning_rate"], "initial_lr": config["backbone_learning_rate"]})
    if not groups:
        raise RuntimeError("No trainable parameters found")
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def schedule(optimizer, update, total_updates, warmup_updates):
    if warmup_updates and update < warmup_updates:
        factor = (update + 1) / warmup_updates
    else:
        denominator = max(1, total_updates - warmup_updates)
        progress = min(1.0, max(0.0, (update - warmup_updates) / denominator))
        factor = 0.5 * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * factor


def rng_state():
    return {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def empty_epoch_account():
    return {"images": 0, "wall_seconds": 0.0, "loader_seconds": 0.0, "cuda_event_seconds": 0.0,
            "det_loss_sum": 0.0, "router_loss_sum": 0.0, "router_ratio_sum": 0.0, "router_lambda_sum": 0.0, "loss_updates": 0,
            "det_loss_last": None, "router_loss_last": None}

def summarize_epoch(epoch, account):
    updates = account["loss_updates"]
    wall = account["wall_seconds"]
    return {"epoch": epoch, "images": account["images"], "wall_seconds_including_loader": wall,
            "loader_seconds": account["loader_seconds"],
            "cuda_event_compute_seconds_excluding_loader": account["cuda_event_seconds"],
            "images_per_second_wall": account["images"] / wall if wall else 0.0,
            "Ldet_mean": account["det_loss_sum"] / updates if updates else None,
            "Ldet_last": account["det_loss_last"],
            "Lrouter_mean": account["router_loss_sum"] / updates if updates else None,
            "Lrouter_last": account["router_loss_last"],
            "mean_router_to_detection_ratio": account["router_ratio_sum"] / updates if updates else None,
            "mean_router_lambda": account["router_lambda_sum"] / updates if updates else None, "optimizer_updates": updates}

def summarize_totals(account):
    updates = account["loss_updates"]
    wall = account["wall_seconds_including_loader"]
    return {"images": account["images"], "wall_seconds_including_loader": wall,
            "loader_seconds": account["loader_seconds"],
            "cuda_event_compute_seconds_excluding_loader": account["cuda_event_compute_seconds_excluding_loader"],
            "images_per_second_wall": account["images"] / wall if wall else 0.0,
            "Ldet_mean": account["det_loss_sum"] / updates if updates else None,
            "Ldet_last": account["det_loss_last"],
            "Lrouter_mean": account["router_loss_sum"] / updates if updates else None,
            "Lrouter_last": account["router_loss_last"], "optimizer_updates": updates,
            "mean_router_to_detection_ratio": account["router_ratio_sum"] / updates if updates else None,
            "mean_router_lambda": account["router_lambda_sum"] / updates if updates else None,
            "peak_allocated_bytes": account["peak_allocated_bytes"],
            "peak_reserved_bytes": account["peak_reserved_bytes"]}

def move_targets(targets, device):
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def train_batch(variant, routing_fn, optimizer, images, targets, epoch, step, global_update,
                epoch_steps, updates_done, total_updates, config, run, device):
    sample_count = images.shape[0]
    optimizer.zero_grad(set_to_none=True)
    det_sum = torch.zeros((), device=device)
    aux_sum = torch.zeros((), device=device)
    weighted_sum = torch.zeros((), device=device)
    ratio_sum = torch.zeros((), device=device)
    lambda_sum = torch.zeros((), device=device)
    oracle_total = max(1, int(total_updates * config["oracle_fraction"]))
    oracle_weight = max(0.0, 1.0 - updates_done / oracle_total) if routing_fn is not None else 0.0
    for start in range(0, sample_count, config["microbatch_size"]):
        end = min(sample_count, start + config["microbatch_size"])
        count = end - start
        batch_images = images[start:end].to(device, non_blocking=True)
        batch_targets = move_targets(targets[start:end], device)
        if routing_fn is None:
            outputs = variant.forward(batch_images, targets=batch_targets)
            routing = None
        else:
            outputs, routing = routing_fn(variant, batch_images, targets=batch_targets, oracle_weight=oracle_weight)
        losses = variant.criterion(outputs, batch_targets, epoch=epoch, step=step,
                                   global_step=global_update, epoch_step=epoch_steps)
        det_loss = sum(losses.values())
        if routing is None:
            aux_loss = det_loss.new_zeros(())
            weight = det_loss.new_zeros(())
        else:
            from src.learned_topk import router_focal_loss
            aux_loss = router_focal_loss(routing.logits, routing.target_mask)
            weight = (0.10 * det_loss.detach().abs() / aux_loss.detach().abs().clamp_min(1e-12)).clamp_max(config["router_lambda"])
        weighted = det_loss + weight * aux_loss
        if not torch.isfinite(weighted):
            raise RuntimeError("Detection or router loss is not finite")
        (weighted * (count / sample_count)).backward()
        det_sum += det_loss.detach() * count / sample_count
        aux_sum += aux_loss.detach() * count / sample_count
        weighted_sum += weighted.detach() * count / sample_count
        ratio_sum += weight * aux_loss.detach().abs() * count / sample_count / det_loss.detach().abs().clamp_min(1e-12)
        lambda_sum += weight * count / sample_count
    if config["grad_clip"] > 0:
        torch.nn.utils.clip_grad_norm_(variant.model.parameters(), config["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return det_sum.item(), aux_sum.item(), weighted_sum.item(), ratio_sum.item(), lambda_sum.item(), oracle_weight


def main():
    args = arguments()
    if args.stop_after_update is not None and (args.resume or args.stop_after_update < 1):
        raise ValueError("--stop-after-update requires a fresh run and a positive update")
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"output must be a new run directory: {args.output}")
    if args.resume and not args.output.is_dir():
        raise FileNotFoundError("--resume requires the existing run directory")
    if not args.weights.is_file() or not args.dataset.is_file() or not args.config.is_file():
        raise FileNotFoundError("weights, dataset YAML, and config must exist")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["batch_size"] = args.batch_size or config["batch_size"]
    config["microbatch_size"] = args.microbatch_size or config["microbatch_size"]
    workers = config["workers"] if args.workers is None else args.workers
    if workers < 0:
        raise ValueError("Data-loader workers must be nonnegative")
    if config["size"] != 1024 or config["queries"] != 25:
        raise ValueError("Stage-1 runs require size 1024 and 25 queries")
    if config["batch_size"] < 1 or config["microbatch_size"] < 1:
        raise ValueError("batch sizes must be positive")
    if config["batch_size"] < config["microbatch_size"] or config["batch_size"] % config["microbatch_size"]:
        raise ValueError("effective batch size must be a positive multiple of the microbatch size")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one visible CUDA device, found {torch.cuda.device_count()}")
    device_name = torch.cuda.get_device_name(0)
    if args.gpu_name not in device_name:
        raise RuntimeError(f"Expected one visible {args.gpu_name}, found {device_name}")
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    if free_bytes < int(0.5 * 1024 ** 3):
        raise RuntimeError(f"Insufficient observed CUDA free headroom: {free_bytes} bytes")
    memory_limit_bytes = min(11 * 1024 ** 3 - 1, free_bytes - 512 * 1024 ** 2)
    if memory_limit_bytes <= 0:
        raise RuntimeError("Observed free CUDA memory cannot satisfy the 0.5 GiB headroom gate")
    torch.cuda.set_per_process_memory_fraction(min(1.0, memory_limit_bytes / total_bytes), 0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Study requires CUDA BF16 support; no FP16 fallback is allowed")

    from src.model import build_variant
    from src.exp_a_data import epoch_loader, resolve_dataset

    dataset = resolve_dataset(args.dataset)
    seed_everything(config["seed"])
    variant = build_variant("level1", 1024, args.weights, queries=25)
    strict_loaded_keys = len(variant.model.state_dict())
    routing_fn = None
    if args.run != "dense":
        from src.learned_topk import install_learned_topk, forward_with_routing
        install_learned_topk(variant.model.backbone.dinov3, 1024 if args.run == "k1024" else 512,
                             stage2_k=config["stage2_k"])
        routing_fn = forward_with_routing
    seed_everything(config["seed"])
    device = torch.device("cuda")
    variant.model.to(device)
    variant.criterion.to(device)
    optimizer = optimizer_for(variant, config)

    steps_per_epoch = math.ceil(len(dataset.train) / config["batch_size"])
    total_updates = steps_per_epoch * config["epochs"]
    if args.stop_after_update is not None and args.stop_after_update >= total_updates:
        raise ValueError("--stop-after-update must precede the final update")
    identity = {"run": args.run, "weights_sha256": digest(args.weights), "dataset_yaml_sha256": digest(args.dataset),
                "dataset_resolved_sha256": dataset.dataset_sha256,
                "config_sha256": digest(args.config), "seed": config["seed"], "batch_size": config["batch_size"],
                "microbatch_size": config["microbatch_size"], "size": config["size"], "epochs": config["epochs"]}
    if args.gpu_name != "RTX 3060":
        identity["gpu_name"] = device_name
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / "last.pth"
    start_epoch, start_index, updates_done = 0, 0, 0
    epoch_step = 0
    epoch_account = empty_epoch_account()
    epoch_summaries = []
    totals = {"images": 0, "wall_seconds_including_loader": 0.0, "loader_seconds": 0.0,
              "cuda_event_compute_seconds_excluding_loader": 0.0,
              "det_loss_sum": 0.0, "router_loss_sum": 0.0, "router_ratio_sum": 0.0, "router_lambda_sum": 0.0, "loss_updates": 0,
              "det_loss_last": None, "router_loss_last": None,
              "peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("resume identity does not match this run")
        variant.model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        updates_done = checkpoint["updates_done"]
        start_epoch, start_index = checkpoint["epoch"], checkpoint["start_index"]
        epoch_step = checkpoint["epoch_step"]
        epoch_account = checkpoint["epoch_account"]
        epoch_summaries = checkpoint["epoch_summaries"]
        totals = checkpoint["totals"]
        restore_rng(checkpoint["rng"])
    else:
        atomic_json(args.output / "run.json", {"identity": identity, "official_weights_strict_init": True,
                                               "strict_init_model_keys": strict_loaded_keys, "dataset_train_count": len(dataset.train),
                                               "dataset_val_count": len(dataset.val)})

    progress_path = args.output / "progress.json"
    for epoch in range(start_epoch, config["epochs"]):
        loader = iter(epoch_loader(dataset, "train", size=config["size"], batch_size=config["microbatch_size"], workers=workers,
                                   seed=config["seed"], epoch=epoch, start_index=start_index if epoch == start_epoch else 0))
        while True:
            fetch_started = time.perf_counter()
            group = list(islice(loader, config["batch_size"] // config["microbatch_size"]))
            loader_seconds = time.perf_counter() - fetch_started
            if not group:
                break
            images = torch.cat([row[0] for row in group])
            targets = [target for row in group for target in row[1]]
            image_count = images.shape[0]
            schedule(optimizer, updates_done, total_updates, config["warmup_updates"])
            torch.cuda.synchronize()
            event_start, event_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            event_start.record()
            metrics = train_batch(variant, routing_fn, optimizer, images, targets, epoch, epoch_step,
                                  updates_done, steps_per_epoch, updates_done, total_updates, config, args.run, device)
            event_end.record()
            event_end.synchronize()
            compute_seconds = event_start.elapsed_time(event_end) / 1000
            group_wall_seconds = time.perf_counter() - fetch_started
            if torch.cuda.max_memory_reserved(0) >= memory_limit_bytes:
                raise RuntimeError("CUDA reserved memory reached the configured allocator cap")
            updates_done += 1
            epoch_step += 1
            start_index += image_count
            epoch_account["images"] += image_count
            epoch_account["wall_seconds"] += group_wall_seconds
            epoch_account["loader_seconds"] += loader_seconds
            epoch_account["cuda_event_seconds"] += compute_seconds
            epoch_account["det_loss_sum"] += metrics[0]
            epoch_account["router_loss_sum"] += metrics[1]
            epoch_account["router_ratio_sum"] += metrics[3]
            epoch_account["router_lambda_sum"] += metrics[4]
            epoch_account["loss_updates"] += 1
            epoch_account["det_loss_last"] = metrics[0]
            epoch_account["router_loss_last"] = metrics[1]
            totals["images"] += image_count
            totals["wall_seconds_including_loader"] += group_wall_seconds
            totals["loader_seconds"] += loader_seconds
            totals["cuda_event_compute_seconds_excluding_loader"] += compute_seconds
            totals["det_loss_sum"] += metrics[0]
            totals["router_loss_sum"] += metrics[1]
            totals["router_ratio_sum"] += metrics[3]
            totals["router_lambda_sum"] += metrics[4]
            totals["loss_updates"] += 1
            totals["det_loss_last"] = metrics[0]
            totals["router_loss_last"] = metrics[1]
            totals["peak_allocated_bytes"] = max(totals["peak_allocated_bytes"], torch.cuda.max_memory_allocated(0))
            totals["peak_reserved_bytes"] = max(totals["peak_reserved_bytes"], torch.cuda.max_memory_reserved(0))
            epoch_summary = summarize_epoch(epoch, epoch_account)
            atomic_json(progress_path, {"epoch_index": epoch, "step": epoch_step, "updates_done": updates_done,
                                        "Ldet_last": metrics[0], "Lrouter_last": metrics[1],
                                        "Ldet_mean": epoch_summary["Ldet_mean"], "Lrouter_mean": epoch_summary["Lrouter_mean"],
                                        "weighted_loss": metrics[2], "router_to_detection_ratio": metrics[3],
                                        "router_lambda": metrics[4], "oracle_weight": metrics[5],
                                        "epoch": epoch_summary, "totals": summarize_totals(totals),
                                        "peak_allocated_bytes": totals["peak_allocated_bytes"],
                                        "peak_reserved_bytes": totals["peak_reserved_bytes"]})
            is_final_group = start_index >= len(dataset.train)
            checkpoint_state = {"model": variant.model.state_dict(), "optimizer": optimizer.state_dict(),
                                "updates_done": updates_done, "epoch": epoch + 1 if is_final_group else epoch,
                                "start_index": 0 if is_final_group else start_index,
                                "epoch_step": 0 if is_final_group else epoch_step,
                                "epoch_account": empty_epoch_account() if is_final_group else epoch_account,
                                "epoch_summaries": epoch_summaries + ([epoch_summary] if is_final_group else []),
                                "totals": totals, "rng": rng_state(), "identity": identity}
            stop_requested = updates_done == args.stop_after_update
            if updates_done % config["save_every_updates"] == 0 or is_final_group or stop_requested:
                atomic_checkpoint(checkpoint_path, checkpoint_state)
            if stop_requested:
                return
            if is_final_group:
                epoch_summaries.append(epoch_summary)
                break
        if start_index < len(dataset.train):
            raise RuntimeError(f"Epoch {epoch} ended after {start_index} of {len(dataset.train)} samples")
        start_index = 0
        epoch_step = 0
        epoch_account = empty_epoch_account()
        start_epoch = epoch + 1
        if not epoch_summaries or epoch_summaries[-1]["epoch"] != epoch:
            raise RuntimeError(f"Epoch {epoch} has no completed summary")
    atomic_json(args.output / "result.json", {"status": "complete", "identity": identity,
                                               "updates": updates_done, "epochs": config["epochs"],
                                               "totals": summarize_totals(totals), "progress": epoch_summaries})


if __name__ == "__main__":
    main()
