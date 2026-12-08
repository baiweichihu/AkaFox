#!/usr/bin/env python3
"""Run 1v3 Duplicate Arena evaluation against Mortal ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MortalOnnxEngine
from akafox.model import MapleNet, ModelConfig


def load_maplenet_from_checkpoint(ckpt_path: Path, device: str) -> MapleNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt["model_config"]
    cfg = ModelConfig(**cfg_dict)
    model = MapleNet(cfg)
    state_dict = ckpt.get("actor", ckpt.get("model"))
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="1v3 Duplicate Arena evaluation")
    ap.add_argument("--champion-onnx", default="assets/mortal3/mortal.onnx")
    ap.add_argument("--challenger-ckpt", default="", help="Path to PyTorch checkpoint; empty = mortal.onnx vs mortal.onnx")
    ap.add_argument("--num-games", type=int, default=20, help="Multiple of 4 (rounded up)")
    ap.add_argument("--seed-start", type=int, default=10000)
    ap.add_argument("--seed-key", type=int, default=20261208)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--show-progress", action="store_true")
    args = ap.parse_args()

    champ = MortalOnnxEngine(args.champion_onnx, name="mortal_v3_champ")
    if args.challenger_ckpt:
        model = load_maplenet_from_checkpoint(Path(args.challenger_ckpt), args.device)
        chal = MapleNetEngine(
            model,
            name="akafox_chal",
            device=args.device,
            enable_amp=args.amp,
            deterministic=True,
        )
    else:
        chal = MortalOnnxEngine(args.champion_onnx, name="mortal_v3_chal")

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
