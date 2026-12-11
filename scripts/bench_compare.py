#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


VARIANTS = [
    {"variant": "baseline", "preset": "baseline", "precision": "fp32", "backend": "default", "queries": 300},
    {"variant": "level1", "preset": "level1", "precision": "bf16", "backend": "efficient", "queries": 300},
    {"variant": "level1", "preset": "level1", "precision": "bf16", "backend": "efficient", "queries": 25},
    {"variant": "level2", "preset": "level2", "precision": "bf16", "backend": "efficient", "queries": 25},
]
MEMORY_LIMIT_BYTES = 11_000_000_000
GIB = 1024 ** 3
MAX_BATCH = 128
TRAIN_REPEATS = 3
TRAIN_STEPS = 5


def arguments():
    parser = argparse.ArgumentParser(description="Compare DEIMv2 inference and train-step performance.")
    parser.add_argument("--weights", type=Path, default=Path("weights/deimv2_s_coco.safetensors"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 896, 1024])
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--train-repeats", type=int, default=TRAIN_REPEATS)
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    return parser.parse_args()


def validate_args(args):
    if not args.sizes or any(size <= 0 for size in args.sizes):
        raise ValueError("sizes must be positive integers")
    for name in ("warmup", "iterations", "train-repeats", "train-steps"):
        if getattr(args, name.replace("-", "_")) < (0 if name == "warmup" else 1):
            raise ValueError(f"--{name} is out of range")
    if not 1 <= args.max_batch <= MAX_BATCH:
        raise ValueError(f"--max-batch must be between 1 and {MAX_BATCH}")
    if args.output.exists():
        raise FileExistsError(f"output must be a new file: {args.output}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"weights file does not exist: {args.weights}")


def write_result(output, result):
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)


def memory_headroom(torch):
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    reserved_bytes = torch.cuda.memory_reserved(0)
    allocatable = min(free_bytes, max(0, MEMORY_LIMIT_BYTES - reserved_bytes))
    return {
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / GIB, 4),
        "free_bytes": free_bytes,
        "free_gib": round(free_bytes / GIB, 4),
        "reserved_bytes": reserved_bytes,
        "reserved_gib": round(reserved_bytes / GIB, 4),
        "allocatable_before_trial_bytes": allocatable,
        "allocatable_before_trial_gib": round(allocatable / GIB, 4),
    }


def set_memory_limit(torch):
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, MEMORY_LIMIT_BYTES / total_bytes), 0)


def memory_stats(torch):
    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated(0)
    reserved = torch.cuda.max_memory_reserved(0)
    return {
        "max_allocated_bytes": allocated,
        "max_allocated_gib": round(allocated / GIB, 4),
        "max_reserved_bytes": reserved,
        "max_reserved_gib": round(reserved / GIB, 4),
        "reserved_limit_bytes": MEMORY_LIMIT_BYTES,
        "reserved_limit_gib": round(MEMORY_LIMIT_BYTES / GIB, 4),
        "reserved_limit_pass": reserved < MEMORY_LIMIT_BYTES,
    }


def verify_sdpa(torch):
    backends = torch.nn.attention.SDPBackend
    kernel = torch.nn.attention.sdpa_kernel
    device = "cuda"
    verified = {}
    for dtype in (torch.bfloat16, torch.float16):
        for label, backend in (("efficient", backends.EFFICIENT_ATTENTION), ("cudnn", backends.CUDNN_ATTENTION)):
            query = torch.randn((1, 2, 8, 32), device=device, dtype=dtype, requires_grad=True)
            key = torch.randn_like(query, requires_grad=True)
            value = torch.randn_like(query, requires_grad=True)
            try:
                with kernel(backend):
                    torch.nn.functional.scaled_dot_product_attention(query, key, value).float().sum().backward()
                torch.cuda.synchronize()
            except RuntimeError as error:
                message = str(error)
                if not is_kernel_limitation(message):
                    raise
                raise UnsupportedKernelError(f"SDPA {label} {str(dtype)} kernel unavailable: {message}") from error
            verified[f"{label}_{str(dtype).replace('torch.', '')}"] = True
            del query, key, value
    return verified


class UnsupportedKernelError(RuntimeError):
    pass


def is_kernel_limitation(message):
    message = message.lower()
    return any(token in message for token in (
        "no available kernel", "no viable backend", "not supported", "unsupported", "not implemented for",
        "no efficient attention", "cudnn error", "flash attention is not supported",
    ))


def make_targets(torch, batch, size):
    return [
        {
            "labels": torch.zeros((1,), dtype=torch.long, device="cuda"),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]], dtype=torch.float32, device="cuda"),
            "normalizer": torch.tensor(1.0, dtype=torch.float32, device="cuda"),
            "orig_size": torch.tensor([size, size], dtype=torch.long, device="cuda"),
            "size": torch.tensor([size, size], dtype=torch.long, device="cuda"),
        }
        for _ in range(batch)
    ]


def run_step(torch, variant, images, targets, training):
    if training:
        variant.model.zero_grad(set_to_none=True)
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        outputs = variant.forward(images, targets=targets if training else None)
        if training:
            loss_dict = variant.criterion(outputs, targets, epoch=0, step=0, global_step=0, epoch_step=1)
            loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError("criterion returned a non-finite loss")
            loss.backward()


def trial(torch, variant, size, batch, training, warmup, iterations, repeats):
    variant.model.train(training)
    variant.criterion.train(training)
    torch.cuda.empty_cache()
    headroom = memory_headroom(torch)
    if headroom["allocatable_before_trial_bytes"] <= 0:
        return {"status": "memory_limit", "batch": batch, "size": size, "headroom": headroom}
    torch.cuda.reset_peak_memory_stats()
    images = torch.randn((batch, 3, size, size), device="cuda", dtype=torch.float32)
    targets = make_targets(torch, batch, size) if training else None
    try:
        for _ in range(warmup):
            run_step(torch, variant, images, targets, training)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            run_step(torch, variant, images, targets, training)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        stats = memory_stats(torch)
        if not stats["reserved_limit_pass"]:
            return {"status": "memory_limit", "batch": batch, "size": size, "headroom": headroom, **stats}
        return {
            "status": "ok",
            "batch": batch,
            "size": size,
            "iterations": iterations,
            "repeats": repeats,
            "latency_ms": round(elapsed * 1000 / iterations, 4),
            "fps": round(batch * iterations / elapsed, 4),
            "headroom": headroom,
            **stats,
        }
    finally:
        variant.model.zero_grad(set_to_none=True)
        del images, targets


def train_trials(torch, variant, size, max_batch, repeats, steps):
    results = {}
    tested = set()

    def measure(batch):
        if batch in tested:
            return results[batch]
        tested.add(batch)
        measurements = []
        failure = None
        for _ in range(repeats):
            try:
                measurement = trial(torch, variant, size, batch, True, 1, steps, repeats)
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                failure = {"status": "oom", "detail": str(error)}
                break
            except RuntimeError as error:
                if is_kernel_limitation(str(error)):
                    failure = {"status": "unsupported_kernel", "detail": str(error)}
                    break
                raise
            if measurement["status"] != "ok":
                failure = {"status": "memory_limit", "detail": "reserved memory limit or available device headroom exceeded", **measurement}
                break
            measurements.append(measurement)
        if failure:
            results[batch] = {"batch": batch, **failure}
        else:
            results[batch] = {
                "batch": batch,
                "status": "ok",
                "repeats": measurements,
                "latency_ms": round(sum(item["latency_ms"] for item in measurements) / repeats, 4),
                "fps": round(sum(item["fps"] for item in measurements) / repeats, 4),
                "max_allocated_bytes": max(item["max_allocated_bytes"] for item in measurements),
                "max_allocated_gib": max(item["max_allocated_gib"] for item in measurements),
                "max_reserved_bytes": max(item["max_reserved_bytes"] for item in measurements),
                "max_reserved_gib": max(item["max_reserved_gib"] for item in measurements),
                "reserved_limit_bytes": MEMORY_LIMIT_BYTES,
                "reserved_limit_gib": round(MEMORY_LIMIT_BYTES / GIB, 4),
                "reserved_limit_pass": True,
            }
        return results[batch]

    low = 0
    candidate = 1
    while candidate <= max_batch:
        result = measure(candidate)
        if result["status"] != "ok":
            high = candidate
            break
        low = candidate
        if candidate == max_batch:
            return {"trials": [results[key] for key in sorted(results)], "largest_measured_batch": low, "is_lower_bound": True}
        candidate = min(candidate * 2, max_batch)
    else:
        return {"trials": [results[key] for key in sorted(results)], "largest_measured_batch": low, "is_lower_bound": True}

    left, right = low + 1, high - 1
    while left <= right:
        middle = (left + right) // 2
        if measure(middle)["status"] == "ok":
            low = middle
            left = middle + 1
        else:
            right = middle - 1
    return {"trials": [results[key] for key in sorted(results)], "largest_measured_batch": low, "is_lower_bound": False}


def main():
    args = arguments()
    validate_args(args)
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible CUDA device, found {torch.cuda.device_count()}")
    device_name = torch.cuda.get_device_name(0)
    if "RTX 3060" not in device_name:
        raise RuntimeError(f"expected RTX 3060, found {device_name}")
    set_memory_limit(torch)
    initial_headroom = memory_headroom(torch)
    if initial_headroom["free_bytes"] < MEMORY_LIMIT_BYTES:
        raise RuntimeError(f"only {initial_headroom['free_bytes']} bytes free; {MEMORY_LIMIT_BYTES} bytes reserved-memory budget required")
    sdpa = verify_sdpa(torch)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.model import build_variant

    weights_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    result = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "weights": str(args.weights),
        "weights_sha256": weights_hash,
        "runtime": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()},
        "device": {"name": device_name, "uuid": str(torch.cuda.get_device_properties(0).uuid) if hasattr(torch.cuda.get_device_properties(0), "uuid") else None, "visible_count": 1, "initial_headroom": initial_headroom},
        "memory_limit": {"max_reserved_bytes_exclusive": MEMORY_LIMIT_BYTES, "max_reserved_gib": round(MEMORY_LIMIT_BYTES / GIB, 4), "gib_unit": "1024^3 bytes"},
        "sdpa_forward_backward_verified": sdpa,
        "inference": {"warmup": args.warmup, "iterations": args.iterations, "cases": []},
        "train_step": {"max_batch": args.max_batch, "repeats": args.train_repeats, "steps_per_repeat": args.train_steps, "description": "Synthetic one-ball batch; model/criterion forward and backward only, no optimizer update. Exponential then binary batch search; reaching max_batch yields a verified lower bound.", "cases": []},
    }
    write_result(args.output, result)
    for settings in VARIANTS:
        variant_name = settings["variant"]
        for size in args.sizes:
            variant = build_variant(variant_name, size=size, weights=args.weights, queries=settings["queries"], precision=settings["precision"], backend=settings["backend"])
            variant.model.to("cuda")
            variant.criterion.to("cuda")
            case = {"variant": variant.name, "preset": settings["preset"], "precision": variant.precision, "backend": variant.backend, "queries": variant.queries, "mode": "inference", "checkpointing": variant.checkpointing, "size": size}
            try:
                case.update(trial(torch, variant, size, 1, False, args.warmup, args.iterations, 1))
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                case.update({"status": "oom", "detail": str(error)})
            except RuntimeError as error:
                if is_kernel_limitation(str(error)):
                    case.update({"status": "unsupported_kernel", "detail": str(error)})
                else:
                    raise
            result["inference"]["cases"].append(case)
            write_result(args.output, result)
            if case["status"] == "ok":
                train = {"variant": variant.name, "preset": settings["preset"], "precision": variant.precision, "backend": variant.backend, "queries": variant.queries, "mode": "train_step", "checkpointing": variant.checkpointing, "size": size}
                try:
                    train.update(train_trials(torch, variant, size, args.max_batch, args.train_repeats, args.train_steps))
                    train["status"] = "ok" if train["largest_measured_batch"] else train["trials"][0]["status"]
                except torch.cuda.OutOfMemoryError as error:
                    torch.cuda.empty_cache()
                    train.update({"status": "oom", "detail": str(error)})
                except RuntimeError as error:
                    if is_kernel_limitation(str(error)):
                        train.update({"status": "unsupported_kernel", "detail": str(error)})
                    else:
                        raise
                result["train_step"]["cases"].append(train)
                write_result(args.output, result)
            del variant
    result["status"] = "complete"
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_result(args.output, result)


if __name__ == "__main__":
    main()
