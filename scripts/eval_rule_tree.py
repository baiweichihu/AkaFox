"""Evaluate and compare RuleTreeEngine rulesets against Mortal v3 (1v3 Duplicate Arena)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from akafox.arena import run_one_vs_three
from akafox.engines import MortalOnnxEngine
from akafox.rule_tree import (
    ATTACK_TILE_FEATURES,
    CALL_FEATURE_NAMES,
    DEFENSE_TILE_FEATURES,
    STATE_FEATURE_NAMES,
    RuleTreeEngine,
    SimpleCartTree,
)

DEFAULT_MORTAL3 = "assets/mortal3/mortal.onnx"


def count_ruleset_stats(rs: dict) -> dict:
    leaves = {}
    for k, fnames in [
        ("riichi_tree", STATE_FEATURE_NAMES),
        ("pon_tree", CALL_FEATURE_NAMES),
        ("chi_tree", CALL_FEATURE_NAMES),
        ("kan_tree", STATE_FEATURE_NAMES),
        ("fold_tree", STATE_FEATURE_NAMES),
    ]:
        if rs.get(k):
            leaves[k] = SimpleCartTree.from_dict(rs[k], fnames).count_leaves()
        else:
            leaves[k] = 0
    total_leaves = sum(leaves.values())
    n_weights = (
        len(rs.get("attack_weights", {}))
        + len(rs.get("attack_tenpai_weights", {}))
        + len(rs.get("attack_early_weights", {}))
        + len(rs.get("defense_weights", {}))
    )
    n_policy = len(rs.get("policy", {}))
    raw_bytes = len(json.dumps(rs, ensure_ascii=False).encode("utf-8"))
    return {
        "leaves_by_tree": leaves,
        "total_leaves": total_leaves,
        "linear_weights": n_weights,
        "policy_scalars": n_policy,
        "json_bytes": raw_bytes,
    }


class TimedRuleTreeEngine(RuleTreeEngine):
    """Wraps RuleTreeEngine to measure pure CPU decision latency."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.total_ms = 0.0

    def react_batch(self, obs, masks, invisible_obs):
        t0 = time.perf_counter()
        out = super().react_batch(obs, masks, invisible_obs)
        self.total_ms += (time.perf_counter() - t0) * 1000.0
        self.calls += len(obs)
        return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rulesets", nargs="+", required=True, help="One or more ruleset JSON paths.")
    p.add_argument("--champion-onnx", default=DEFAULT_MORTAL3)
    p.add_argument("--num-games", type=int, default=80)
    p.add_argument("--seed-start", type=int, default=20000)
    p.add_argument("--seed-key", type=int, default=20261208)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    champ = MortalOnnxEngine(args.champion_onnx, name="mortal_v3", intra_op_num_threads=args.threads)
    results = {}
    for rp in args.rulesets:
        rs = json.loads(Path(rp).read_text(encoding="utf-8"))
        name = rs.get("name", Path(rp).stem)
        chal = TimedRuleTreeEngine(rs, name=name)
        t0 = time.perf_counter()
        rep = run_one_vs_three(
            challenger=chal,
            champion=champ,
            num_games=args.num_games,
            seed_start=args.seed_start,
            seed_key=args.seed_key,
            disable_progress_bar=True,
        )
        dt = time.perf_counter() - t0
        d = rep.to_dict()
        d["elapsed_s"] = round(dt, 1)
        d["rule_calls"] = chal.calls
        d["avg_infer_ms"] = round(chal.total_ms / max(chal.calls, 1), 4)
        d["complexity"] = count_ruleset_stats(rs)
        results[name] = d
        print(
            f"\n=== {name} ({args.num_games}g vs Mortal v3, seed={args.seed_start}, {dt:.1f}s, "
            f"rule_infer={d['avg_infer_ms']:.3f}ms/step) ===",
            flush=True,
        )
        print(rep.format_summary(), flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
