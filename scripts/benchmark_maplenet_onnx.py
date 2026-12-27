#!/usr/bin/env python3
"""Benchmark PyTorch vs ONNX (FP32 / FP16 / INT8) latency, throughput, and size.

Supports both local CPU (including configurable thread counts like HF Spaces 2 vCPU)
and CUDA GPU environments (PyTorch FP32 / AMP FP16 vs ORT CUDAExecutionProvider).

Example (CPU):
    PYTHONPATH=src python scripts/benchmark_maplenet_onnx.py \
        --ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
        --onnx-dir quantized/bc_best \
        --prefix bc_best_maplenet \
        --device cpu --threads 4 \
        --out-json quantized/benchmarks/cpu_bench_bc_t4.json

Example (CUDA):
    PYTHONPATH=src python scripts/benchmark_maplenet_onnx.py \
        --ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
        --onnx-dir quantized/bc_best \
        --prefix bc_best_maplenet \
        --device cuda \
        --out-json quantized/benchmarks/cuda_bench_bc.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import torch

from akafox.engines import MapleNetEngine, MapleNetOnnxEngine, load_maplenet_checkpoint
from akafox.features import ACTION_SPACE, NUM_TILES, OBS_CHANNELS


def _sync_if_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_callable(
    fn: Callable[[], Any],
    warmup: int,
    iters: int,
    device: str,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync_if_cuda(device)

    latencies_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync_if_cuda(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
    }


def _make_inputs(batch_size: int, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    obs = [
        rng.standard_normal((OBS_CHANNELS, NUM_TILES)).astype(np.float32) * 0.25
        for _ in range(batch_size)
    ]
    masks = []
    for _ in range(batch_size):
        m = np.zeros(ACTION_SPACE, dtype=bool)
        m[rng.choice(ACTION_SPACE, size=10, replace=False)] = True
        masks.append(m)
    return obs, masks


def _run_suite_for_engine(
    engine: Any,
    batch_sizes: list[int],
    device: str,
    warmup: int,
    iters_b1: int,
    iters_batch: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for bs in batch_sizes:
        obs, masks = _make_inputs(bs)
        iters = iters_b1 if bs == 1 else iters_batch
        pol_stats = _bench_callable(
            lambda: engine.predict_batch(obs, masks, return_belief=False, return_value=False),
            warmup=warmup,
            iters=iters,
            device=device,
        )
        pol_stats["samples_per_sec"] = round(bs * 1000.0 / max(pol_stats["median_ms"], 1e-6), 1)

        bel_stats = _bench_callable(
            lambda: engine.predict_batch(obs, masks, return_belief=True, return_value=False),
            warmup=warmup,
            iters=iters,
            device=device,
        )
        bel_stats["samples_per_sec"] = round(bs * 1000.0 / max(bel_stats["median_ms"], 1e-6), 1)

        results[f"b{bs}"] = {
            "policy_only": pol_stats,
            "policy_and_belief": bel_stats,
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark MapleNet PyTorch vs ONNX variants")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for both PyTorch and ORT")
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters-b1", type=int, default=40)
    ap.add_argument("--iters-batch", type=int, default=15)
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[
            "fp32",
            "fp16",
            "int8_dyn",
            "int8_dyn_keepheads",
            "int8_static",
            "int4_rtn_b128",
            "int4_rtn_b32",
            "int4_hqq_b32",
            "int4_hqq_b32_all",
        ],
    )
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    ckpt_path = Path(args.ckpt)
    onnx_dir = Path(args.onnx_dir)

    meta: dict[str, Any] = {
        "device": args.device,
        "threads": args.threads if args.device == "cpu" else None,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "ort_version": ort.__version__,
        "ort_available_providers": ort.get_available_providers(),
        "cuda_device_name": torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None,
        "batch_sizes": args.batch_sizes,
    }
    print(f"Benchmark environment: {json.dumps(meta, indent=2)}", flush=True)

    entries: dict[str, Any] = {}

    # 1. PyTorch FP32 baseline
    print(f"\n[PyTorch FP32 ({args.device})] loading {ckpt_path}...", flush=True)
    pt_model = load_maplenet_checkpoint(ckpt_path, device=args.device)
    pt_engine = MapleNetEngine(pt_model, name="pt_fp32", device=args.device, enable_amp=False)
    pt_res = _run_suite_for_engine(
        pt_engine, args.batch_sizes, args.device, args.warmup, args.iters_b1, args.iters_batch
    )
    entries["pytorch_fp32"] = {
        "size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "providers": [args.device],
        "results": pt_res,
    }

    # 2. PyTorch AMP FP16 (CUDA only)
    if args.device == "cuda":
        print("\n[PyTorch AMP FP16 (cuda)] benchmarking...", flush=True)
        pt_amp = MapleNetEngine(pt_model, name="pt_amp_fp16", device=args.device, enable_amp=True)
        entries["pytorch_amp_fp16"] = {
            "size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
            "providers": ["cuda_amp_fp16"],
            "results": _run_suite_for_engine(
                pt_amp, args.batch_sizes, args.device, args.warmup, args.iters_b1, args.iters_batch
            ),
        }
    del pt_model, pt_engine

    # 3. ONNX variants
    ort_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if args.device == "cuda"
        else ["CPUExecutionProvider"]
    )
    for var in args.variants:
        onnx_path = onnx_dir / f"{args.prefix}_{var}.onnx"
        if not onnx_path.is_file():
            print(f"\n[onnx_{var}] skipped (not found: {onnx_path})", flush=True)
            continue
        print(f"\n[onnx_{var}] loading {onnx_path}...", flush=True)
        try:
            eng = MapleNetOnnxEngine(
                onnx_path,
                name=f"onnx_{var}",
                providers=ort_providers,
                intra_op_num_threads=args.threads,
            )
            res = _run_suite_for_engine(
                eng, args.batch_sizes, args.device, args.warmup, args.iters_b1, args.iters_batch
            )
            entries[f"onnx_{var}"] = {
                "path": str(onnx_path).replace("\\", "/"),
                "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
                "providers": eng.active_providers,
                "results": res,
            }
        except Exception as exc:
            print(f"  FAILED: {exc}", flush=True)
            entries[f"onnx_{var}"] = {"error": str(exc)}

    # Print summary table
    print("\n=== SUMMARY (median latency ms / speedup vs PyTorch FP32) ===", flush=True)
    header = f"{'Model':24s} {'Size(MB)':>8s}"
    for bs in args.batch_sizes:
        header += f" | {f'b{bs} pol(ms)':>11s} {f'b{bs} spd':>7s} {f'b{bs} +bel(ms)':>12s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)

    base_res = entries["pytorch_fp32"]["results"]
    for name, info in entries.items():
        if "error" in info:
            print(f"{name:24s} ERROR: {info['error']}", flush=True)
            continue
        row = f"{name:24s} {info['size_mb']:8.2f}"
        for bs in args.batch_sizes:
            k = f"b{bs}"
            pol_ms = info["results"][k]["policy_only"]["median_ms"]
            bel_ms = info["results"][k]["policy_and_belief"]["median_ms"]
            base_ms = base_res[k]["policy_only"]["median_ms"]
            spd = base_ms / max(pol_ms, 1e-6)
            row += f" | {pol_ms:11.2f} {spd:6.2f}x {bel_ms:12.2f}"
        print(row, flush=True)

    payload = {"meta": meta, "entries": entries}
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
