#!/usr/bin/env python3
"""Run 1v3 Duplicate Arena evaluation against Mortal ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MapleNetOnnxEngine, MortalOnnxEngine, load_maplenet_checkpoint


def _default_champion_name(
    champion_ckpt: str,
    champion_maplenet_onnx: str,
    champion_onnx: str,
    challenger_name: str,
) -> str:
    if champion_ckpt:
        base = f"{Path(champion_ckpt).stem}_champ"
    elif champion_maplenet_onnx:
        base = f"{Path(champion_maplenet_onnx).stem}_champ"
    else:
        norm = champion_onnx.replace("\\", "/").lower()
        if "mortal4" in norm:
            base = "mortal_v4_s42"
        else:
            base = "mortal_v3_champ"
    return f"{base}_2" if base == challenger_name else base


def main() -> None:
    ap = argparse.ArgumentParser(description="1v3 Duplicate Arena evaluation (Mortal ONNX or MapleNet v1/v2)")
    ap.add_argument("--champion-onnx", default="assets/mortal3/mortal.onnx", help="Path to Mortal ONNX champion")
    ap.add_argument("--champion-ckpt", default="", help="Path to PyTorch MapleNet v1/v2 checkpoint for champion")
    ap.add_argument("--champion-maplenet-onnx", default="", help="Path to MapleNet ONNX model for champion")
    ap.add_argument("--champion-name", default="", help="Champion display name (auto-inferred if omitted)")
    ap.add_argument("--challenger-ckpt", default="", help="Path to PyTorch MapleNet v1/v2 checkpoint")
    ap.add_argument("--challenger-onnx", default="", help="Path to MapleNet ONNX model")
    ap.add_argument("--challenger-name", default="akafox_chal")
    ap.add_argument("--num-games", type=int, default=20, help="Multiple of 4 (rounded up)")
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--seed-key", type=int, default=20261208)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="Enable FP16 autocast on CUDA for PyTorch MapleNet engines")
    ap.add_argument("--bf16", action="store_true", help="Enable BF16 autocast on CUDA for PyTorch MapleNet engines")
    ap.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--show-progress", action="store_true")
    args = ap.parse_args()

    use_amp = bool(args.amp or args.bf16)
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16

    champ_name = args.champion_name or _default_champion_name(
        args.champion_ckpt,
        args.champion_maplenet_onnx,
        args.champion_onnx,
        args.challenger_name,
    )

    if args.champion_ckpt:
        champ_model = load_maplenet_checkpoint(Path(args.champion_ckpt), args.device)
        champ = MapleNetEngine(
            champ_model,
            name=champ_name,
            device=args.device,
            enable_amp=use_amp,
            amp_dtype=amp_dtype,
            deterministic=True,
        )
    elif args.champion_maplenet_onnx:
        champ = MapleNetOnnxEngine(
            args.champion_maplenet_onnx,
            name=champ_name,
            device=args.device,
            deterministic=True,
            intra_op_num_threads=args.threads,
        )
    else:
        champ = MortalOnnxEngine(
            args.champion_onnx,
            name=champ_name,
            intra_op_num_threads=args.threads,
        )

    if args.challenger_onnx:
        chal = MapleNetOnnxEngine(
            args.challenger_onnx,
            name=args.challenger_name,
            device=args.device,
            deterministic=True,
            intra_op_num_threads=args.threads,
        )
    elif args.challenger_ckpt:
        model = load_maplenet_checkpoint(Path(args.challenger_ckpt), args.device)
        chal = MapleNetEngine(
            model,
            name=args.challenger_name,
            device=args.device,
            enable_amp=use_amp,
            amp_dtype=amp_dtype,
            deterministic=True,
        )
    else:
        chal = MortalOnnxEngine(
            args.champion_onnx,
            name="mortal_v3_chal",
            intra_op_num_threads=args.threads,
        )

    report = run_one_vs_three(
        challenger=chal,
        champion=champ,
        num_games=args.num_games,
        seed_start=args.seed_start,
        seed_key=args.seed_key,
        log_dir=args.log_dir or None,
        disable_progress_bar=not args.show_progress,
    )
    print(report.format_summary(), flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
