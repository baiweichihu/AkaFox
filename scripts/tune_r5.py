"""Surgical R5 ablation built strictly on top of winning R3a (2.7250)."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

from akafox.arena import run_one_vs_three
from akafox.engines import MortalOnnxEngine
from akafox.rule_tree import RuleTreeEngine
from tune_r4 import build_r4_candidates

DATASET_PATH = Path("runs/rule_distill/dataset_v2.pkl")
OUT_DIR = Path("runs/rule_distill")
DEFAULT_MORTAL3 = "assets/mortal3/mortal.onnx"


def main() -> int:
    with DATASET_PATH.open("rb") as fh:
        data = pickle.load(fh)
    r4 = build_r4_candidates(data)
    r3a = json.loads((OUT_DIR / "rule_tree_r3a.json").read_text(encoding="utf-8"))

    # R5a: R3a + 3-stage attack (92.6% Top-1 at tenpai) + remove buggy strict_yaku_call_guard
    r5a = {
        **r3a,
        "name": "R5a_r3a_stage3_unblocked_calls",
        "attack_tenpai_weights": r4["r4a"]["attack_tenpai_weights"],
        "attack_weights": r4["r4a"]["attack_weights"],
        "attack_early_weights": r4["r4a"]["attack_early_weights"],
        "policy": {
            **r3a["policy"],
            "strict_yaku_call_guard": False,
            "open_threat_min_shanten": 2,
            "honitsu_penalty": 0.0,
            "hard_fold_shanten2": False,
        },
    }

    # R5b: R5a + balanced Pon/Chi trees (2x chi recall!) + unblocked calls
    r5b = {
        **r5a,
        "name": "R5b_bal_calls_unblocked",
        "pon_tree": r4["r4b"]["pon_tree"],
        "chi_tree": r4["r4b"]["chi_tree"],
        "policy": {
            **r5a["policy"],
            "pon_prob_thresh": 0.50,
            "chi_prob_thresh": 0.50,
        },
    }

    # R5c: R5b + hard shanten>=2 Betaori vs opp Riichi + gentle honitsu penalty + chase riichi guard
    r5c = {
        **r5b,
        "name": "R5c_bal_calls_hard_sh2_def",
        "policy": {
            **r5b["policy"],
            "hard_fold_shanten2": True,
            "chase_riichi_prob_thresh": 0.58,
            "honitsu_penalty": 0.9,
        },
    }

    cands = {"r5a": r5a, "r5b": r5b, "r5c": r5c}
    for k, rs in cands.items():
        (OUT_DIR / f"rule_tree_{k}.json").write_text(json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8")

    champ = MortalOnnxEngine(DEFAULT_MORTAL3, name="mortal_v3", intra_op_num_threads=4)
    results = {}
    for k, rs in cands.items():
        t0 = time.perf_counter()
        chal = RuleTreeEngine(rs, name=rs["name"])
        rep = run_one_vs_three(
            challenger=chal,
            champion=champ,
            num_games=40,
            seed_start=20000,
            seed_key=20261208,
            disable_progress_bar=True,
        )
        dt = time.perf_counter() - t0
        d = rep.to_dict()
        d["elapsed_s"] = round(dt, 1)
        results[k] = d
        print(f"\n=== {rs['name']} (40g vs Mortal v3, seed=20000, {dt:.1f}s) ===", flush=True)
        print(rep.format_summary(), flush=True)

    (OUT_DIR / "r5_dev_40g.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
