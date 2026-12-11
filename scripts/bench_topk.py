#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MEMORY_LIMIT_BYTES = 11 * 1024 ** 3
HEADROOM_BYTES = int(0.5 * 1024 ** 3)
DEFAULT_SIZES = [896, 1024, 2048]
DEFAULT_K = [256, 512, 1024]


def arguments():
    parser = argparse.ArgumentParser(description="Benchmark dense and TopK DEIMv2 variants.")
    parser.add_argument("--mode", choices=("backbone", "full"), required=True)
    parser.add_argument("--weights", type=Path, default=Path("weights/deimv2_s_coco.safetensors"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--resume", type=Path, help="Reuse completed cases from a prior full benchmark.")
    return parser.parse_args()


def validate_args(args):
    if not args.sizes or any(size <= 0 for size in args.sizes):
        raise ValueError("--sizes must contain positive integers")
    if not args.batches or any(batch <= 0 for batch in args.batches):
        raise ValueError("--batches must contain positive integers")
    if args.warmup < 0 or args.iterations < 1 or args.max_batch < 1:
        raise ValueError("warmup must be nonnegative and iterations/max-batch positive")
    if args.resume is not None and args.mode != "full":
        raise ValueError("--resume is only supported in full mode")
    if args.output.exists():
        raise FileExistsError(f"output must be a new file: {args.output}")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)


def write_result(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def is_oom(error, torch):
    text = str(error).lower()
    return isinstance(error, torch.cuda.OutOfMemoryError) or any(
        token in text for token in ("out of memory", "cuda error: memory allocation", "cublas_status_alloc_failed")
    )


def is_kernel_limit(error):
    text = str(error).lower()
    return any(token in text for token in (
        "no available kernel", "no viable backend", "not supported", "unsupported",
        "not implemented for", "no efficient attention", "cudnn error",
    ))


def memory_snapshot(torch):
    torch.cuda.synchronize()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(0),
        "reserved_bytes": torch.cuda.memory_reserved(0),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "reserved_limit_exclusive_bytes": MEMORY_LIMIT_BYTES,
        "headroom_target_bytes": HEADROOM_BYTES,
    }


def status_for_memory(stats):
    if stats["peak_reserved_bytes"] >= MEMORY_LIMIT_BYTES:
        return "memory_limit"
    return None


def output_shapes(value):
    if hasattr(value, "shape"):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (tuple, list)):
        return [output_shapes(item) for item in value]
    if isinstance(value, dict):
        return {str(key): output_shapes(item) for key, item in value.items()}
    return type(value).__name__


def backbone_trial(torch, variant, size, batch, warmup, iterations):
    model = variant.model.backbone.dinov3
    model.eval()
    images = torch.randn((batch, 3, size, size), device="cuda", dtype=torch.float32)
    blocks = model.get_model().blocks
    if len(blocks) != 12:
        raise RuntimeError("DINOv3 backbone does not expose blocks 1 through 12")
    events = {index: [] for index in range(2, 12)}
    starts = {}
    handles = []
    token_shapes = {}

    def pre_hook(index):
        def hook(_module, inputs):
            tensor = inputs[0]
            if index == 2:
                token_shapes["block3_input"] = list(tensor.shape)
            starts[index] = torch.cuda.Event(enable_timing=True)
            starts[index].record()
        return hook

    def post_hook(index):
        def hook(_module, _inputs, _output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            events[index].append((starts.pop(index), end))
        return hook

    for index in range(2, 12):
        handles.append(blocks[index].register_forward_pre_hook(pre_hook(index)))
        handles.append(blocks[index].register_forward_hook(post_hook(index)))

    def invoke():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            return model(images)

    try:
        torch.cuda.reset_peak_memory_stats()
        for _ in range(warmup):
            invoke()
        torch.cuda.synchronize()
        for rows in events.values():
            rows.clear()
        total_start = torch.cuda.Event(enable_timing=True)
        total_end = torch.cuda.Event(enable_timing=True)
        output = None
        total_start.record()
        for _ in range(iterations):
            output = invoke()
        total_end.record()
        total_end.synchronize()
        total_ms = total_start.elapsed_time(total_end) / iterations
        block_ms = {
            str(index + 1): sum(start.elapsed_time(end) for start, end in rows) / len(rows)
            for index, rows in events.items() if rows
        }
        stats = memory_snapshot(torch)
        status = status_for_memory(stats)
        return {
            "status": status or "ok", "batch": batch, "size": size, "iterations": iterations,
            "precision": "bf16", "backend": "efficient", "gpu_stream_total_ms": total_ms,
            "gpu_stream_images_per_second": batch * 1000 / total_ms,
            "blocks_3_through_12_gpu_ms": block_ms,
            "block3_input_shape": token_shapes.get("block3_input"),
            "backbone_output_taps": output_shapes(output), "memory": stats,
            "scope_note": "The total includes dense blocks 1–2, scoring, gathers and scatter. The per-block CUDA spans exclude work outside those individual blocks; STA/encoder/decoder are not timed here.",
        }
    finally:
        for handle in handles:
            handle.remove()
        del images


def run_full_step(torch, variant, images, targets, training):
    if training:
        variant.model.zero_grad(set_to_none=True)
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        outputs = variant.forward(images, targets=targets if training else None)
        if training:
            losses = variant.criterion(outputs, targets, epoch=0, step=0, global_step=0, epoch_step=1)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError("criterion returned a non-finite loss")
            loss.backward()


def full_trial(torch, variant, size, batch, training, warmup, iterations):
    from scripts.bench_compare import make_targets

    variant.model.train(training)
    variant.criterion.train(training)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    images = torch.randn((batch, 3, size, size), device="cuda", dtype=torch.float32)
    targets = make_targets(torch, batch, size) if training else None
    try:
        for _ in range(warmup):
            run_full_step(torch, variant, images, targets, training)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        start.record()
        for _ in range(iterations):
            run_full_step(torch, variant, images, targets, training)
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end)
        wall_seconds = time.perf_counter() - wall_start
        stats = memory_snapshot(torch)
        status = status_for_memory(stats)
        return {
            "status": status or "ok", "batch": batch, "size": size, "iterations": iterations,
            "latency_ms": elapsed_ms / iterations, "images_per_second": batch * iterations * 1000 / elapsed_ms,
            "wall_latency_ms": wall_seconds * 1000 / iterations,
            "wall_images_per_second": batch * iterations / wall_seconds, "memory": stats,
            "work_description": "Full model forward, criterion, and backward; synthetic one-ball targets; no optimizer updates." if training else "Full model inference.",
        }
    finally:
        variant.model.zero_grad(set_to_none=True)
        del images, targets


def case_key(case):
    return tuple(case[field] for field in ("variant", "size", "queries", "inputsK"))

def completed_cases(source, result):
    metadata = ("mode", "inputs", "runtime", "device")
    if any(source[field] != result[field] for field in metadata):
        raise ValueError("Resume run inputs and GPU runtime must match")
    if source["memory_policy"]["max_reserved_bytes_exclusive"] != MEMORY_LIMIT_BYTES:
        raise ValueError("Resume run has a different reserved memory threshold")
    inference = {case_key(row) for row in source["cases"] if row["mode"] == "inference"}
    timed = {case_key(row) for row in source["cases"] if row["mode"] == "train_throughput"}
    keys = inference & timed
    return keys, [row for row in source["cases"] if case_key(row) in keys]

def captured_training_trial(torch, variant, size, batch, warmup, iterations):
    try:
        return full_trial(torch, variant, size, batch, True, warmup, iterations)
    except RuntimeError as error:
        if is_oom(error, torch):
            return {"status": "oom", "detail": str(error)}
        if is_kernel_limit(error):
            return {"status": "unsupported_kernel", "detail": str(error)}
        raise

def main():
    args = arguments()
    validate_args(args)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from src.model import build_variant

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the RTX 3060 to CUDA")
    device_name = torch.cuda.get_device_name(0)
    if "RTX 3060" not in device_name:
        raise RuntimeError(f"expected RTX 3060, found {device_name}")
    free_memory, total_memory = torch.cuda.mem_get_info(0)
    allocator_cap = min(MEMORY_LIMIT_BYTES - 1, free_memory - HEADROOM_BYTES)
    if allocator_cap <= 0:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(allocator_cap / total_memory, 0)
    weights_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    result = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode, "inputs": {"weights": str(args.weights), "weights_sha256": weights_hash,
        "sizes": args.sizes, "batches": args.batches, "warmup": args.warmup,
        "iterations": args.iterations, "max_batch": args.max_batch},
        "runtime": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda},
        "device": {"name": device_name, "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "memory_policy": {"max_reserved_bytes_exclusive": MEMORY_LIMIT_BYTES, "headroom_bytes": HEADROOM_BYTES,
                          "allocator_cap_bytes": allocator_cap, "initial_free_bytes": free_memory},
        "cases": [],
    }
    preserved = set()
    if args.resume is not None:
        previous = json.loads(args.resume.read_text(encoding="utf-8"))
        preserved, result["cases"] = completed_cases(previous, result)
        result["resume"] = {"source_sha256": hashlib.sha256(args.resume.read_bytes()).hexdigest(),
                            "preserved_cases": len(preserved), "original_memory_policy": previous["memory_policy"]}
    write_result(args.output, result)

    def record(case):
        result["cases"].append(case)
        write_result(args.output, result)

    if args.mode == "backbone":
        for size in args.sizes:
            for name, queries, k in [("level1", 300, None)] + [("topk", 300, value) for value in DEFAULT_K]:
                variant = build_variant(name, size=size, weights=args.weights, queries=queries, **({"k": k} if k is not None else {}))
                variant.model.to("cuda")
                for batch in args.batches:
                    case = {"variant": name, "queries": queries, "inputsK": k, "size": size, "batch": batch}
                    try:
                        case.update(backbone_trial(torch, variant, size, batch, args.warmup, args.iterations))
                    except Exception as error:
                        if is_oom(error, torch):
                            torch.cuda.empty_cache()
                            case.update({"status": "oom", "detail": str(error)})
                        elif is_kernel_limit(error):
                            case.update({"status": "unsupported_kernel", "detail": str(error)})
                        else:
                            raise
                    record(case)
                del variant
    else:
        for size in args.sizes:
            settings = [("level1", 300, None, "bf16", "efficient"), ("level1", 25, None, "bf16", "efficient")]
            settings += [("topk", query, k, "bf16", "efficient") for query in (300, 25) for k in DEFAULT_K]
            if size in (896, 1024):
                settings.append(("baseline", 300, None, "fp32", "default"))
            else:
                record({"variant": "baseline", "queries": 300, "inputsK": None, "size": size,
                        "mode": "full", "status": "skipped", "reason": "FP32 baseline is scoped to sizes 896 and 1024."})
            for name, queries, k, precision, backend in settings:
                if (name, size, queries, k) in preserved:
                    continue
                variant = build_variant(name, size=size, weights=args.weights, queries=queries, precision=precision, backend=backend, **({"k": k} if k is not None else {}))
                variant.model.to("cuda")
                variant.criterion.to("cuda")
                for batch in (1,):
                    case = {"variant": name, "queries": queries, "inputsK": k, "size": size, "batch": batch, "mode": "inference", "precision": variant.precision}
                    try:
                        case.update(full_trial(torch, variant, size, batch, False, args.warmup, args.iterations))
                    except Exception as error:
                        if is_oom(error, torch):
                            torch.cuda.empty_cache()
                            case.update({"status": "oom", "detail": str(error)})
                        elif is_kernel_limit(error):
                            case.update({"status": "unsupported_kernel", "detail": str(error)})
                        else:
                            raise
                    record(case)
                candidate = 1
                low = 0
                trials = {}
                upper = args.max_batch
                while candidate <= upper:
                    trial = captured_training_trial(torch, variant, size, candidate, 0, 1)
                    trials[candidate] = trial
                    record({"variant": name, "queries": queries, "inputsK": k, "size": size,
                            "mode": "train_batch_search", "candidate_batch": candidate, **trial})
                    if trial["status"] != "ok":
                        break
                    low = candidate
                    if candidate == upper:
                        break
                    candidate = min(candidate * 2, upper)
                high = candidate if trials[candidate]["status"] != "ok" else upper + 1
                left, right = low + 1, high - 1
                while left <= right:
                    middle = (left + right) // 2
                    trial = captured_training_trial(torch, variant, size, middle, 0, 1)
                    trials[middle] = trial
                    record({"variant": name, "queries": queries, "inputsK": k, "size": size,
                            "mode": "train_batch_search", "candidate_batch": middle, **trial})
                    if trial["status"] == "ok":
                        low, left = middle, middle + 1
                    else:
                        right = middle - 1
                identity = {"variant": name, "queries": queries, "inputsK": k, "size": size}
                terminal_trial = trials[1]
                while low:
                    terminal_trial = captured_training_trial(torch, variant, size, low, 1, 3)
                    if terminal_trial["status"] == "ok":
                        break
                    record({**identity, "mode": "train_repeat_failed", "candidate_batch": low, **terminal_trial})
                    low -= 1
                record({**identity, "mode": "train_throughput", "candidate_batch": low,
                        "is_lower_bound": low == args.max_batch, **terminal_trial})
                del variant
    result["status"] = "complete"
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_result(args.output, result)


if __name__ == "__main__":
    main()
