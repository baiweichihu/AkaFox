#!/usr/bin/env python3
"""Run 1v3 Duplicate Arena evaluation against Mortal ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MapleNetOnnxEngine, MortalOnnxEngine, load_maplenet_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="1v3 Duplicate Arena evaluation")
    ap.add_argument("--champion-onnx", default="assets/mortal3/mortal.onnx")
    ap.add_argument("--challenger-ckpt", default="", help="Path to PyTorch checkpoint")
    ap.add_argument("--challenger-onnx", default="", help="Path to MapleNet ONNX model")
    ap.add_argument("--challenger-name", default="akafox_chal")
    ap.add_argument("--num-games", type=int, default=20, help="Multiple of 4 (rounded up)")
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--seed-key", type=int, default=20261208)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--show-progress", action="store_true")
    args = ap.parse_args()

    champ = MortalOnnxEngine(
        args.champion_onnx,
        name="mortal_v3_champ",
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
            enable_amp=args.amp,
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
