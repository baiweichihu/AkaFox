#!/usr/bin/env python3
"""Starts the AkaFox playground server.

    python scripts/run_playground.py --port 8000
    python scripts/run_playground.py --device cuda --max-loaded 4
"""

from __future__ import annotations

import argparse

import uvicorn

from akafox.playground.registry import ModelRegistry
from akafox.playground.server import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="AkaFox interactive playground")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cpu", help="torch device for AkaFox checkpoints")
    ap.add_argument(
        "--model-root",
        action="append",
        default=None,
        help="directory to scan for models (repeatable, defaults to runs/ and assets/)",
    )
    ap.add_argument("--max-loaded", type=int, default=6, help="LRU size of the engine cache")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()

    registry = ModelRegistry(
        roots=args.model_root or ("runs", "assets"),
        device=args.device,
        max_loaded=args.max_loaded,
    )
    specs = registry.refresh()
    print(f"discovered {len(specs)} model(s):")
    for spec in specs:
        print(f"  [{spec.kind:<6}] {spec.label:<34} {spec.size_mb:6.1f} MB  {spec.model_id}")

    app = create_app(registry)
    print(f"http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
