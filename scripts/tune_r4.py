"""Builds and evaluates R4a/R4b/R4c compact Rule Tree candidates on dev split vs Mortal v3."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from akafox.arena import run_one_vs_three
from akafox.engines import MortalOnnxEngine
from akafox.rule_tree import (
    ATTACK_TILE_FEATURES,
    CALL_FEATURE_NAMES,
    DEFENSE_TILE_FEATURES,
    PURE_DEFENSE_FEATURE_MASK,
    STATE_FEATURE_NAMES,
    RuleTreeEngine,
    SimpleCartTree,
)
from rule_distill_v2 import eval_discard_ranking, fit_pairwise_logistic, shuffled_split

DATASET_PATH = Path("runs/rule_distill/dataset_v2.pkl")
OUT_DIR = Path("runs/rule_distill")
DEFAULT_MORTAL3 = "assets/mortal3/mortal.onnx"


def fit_tree_weighted(X, y, fnames, depth, min_leaf, pos_weight: float = 1.0):
    Xtr, ytr, Xte, yte = shuffled_split(X, y, test_ratio=0.2, seed=42)
    w = np.where(ytr == 1, pos_weight, 1.0)
    t = SimpleCartTree(max_depth=depth, min_samples_leaf=min_leaf).fit(Xtr, ytr, fnames, sample_weight=w)
    pred = t.predict(Xte)
    acc = float(np.mean(pred == yte))
    tp = int(np.sum((pred == 1) & (yte == 1)))
    fp = int(np.sum((pred == 1) & (yte == 0)))
    fn = int(np.sum((pred == 0) & (yte == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return t, {"n": int(len(y)), "val_acc": round(acc, 4), "val_prec": round(prec, 4), "val_rec": round(rec, 4), "leaves": t.count_leaves()}


def build_r4_candidates(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics: dict[str, Any] = {}

    t_riichi, metrics["riichi"] = fit_tree_weighted(*data["riichi"], STATE_FEATURE_NAMES, 3, 25, 1.0)
    t_kan, metrics["kan"] = fit_tree_weighted(*data["kan"], STATE_FEATURE_NAMES, 2, 15, 1.0)
    t_pon_std, metrics["pon_std"] = fit_tree_weighted(*data["pon"], CALL_FEATURE_NAMES, 4, 35, 1.0)
    t_chi_std, metrics["chi_std"] = fit_tree_weighted(*data["chi"], CALL_FEATURE_NAMES, 4, 35, 1.0)
    t_pon_bal, metrics["pon_bal"] = fit_tree_weighted(*data["pon"], CALL_FEATURE_NAMES, 4, 35, 1.6)
    t_chi_bal, metrics["chi_bal"] = fit_tree_weighted(*data["chi"], CALL_FEATURE_NAMES, 4, 35, 2.2)

    print(f"[CALL-STD] pon={metrics['pon_std']} chi={metrics['chi_std']}", flush=True)
    print(f"[CALL-BAL] pon={metrics['pon_bal']} chi={metrics['chi_bal']}", flush=True)

    # Conflict-only fold tree
    Xf, yf = data["fold"]
    idx_sks = STATE_FEATURE_NAMES.index("has_safe_keep_shanten")
    cm = Xf[:, idx_sks] < 0.5
    t_fold, metrics["fold_conflict"] = fit_tree_weighted(Xf[cm], yf[cm], STATE_FEATURE_NAMES, 3, 30, 1.0)

    # 3-stage Attack discard weights
    rng = np.random.default_rng(42)
    b_tenpai, b_mid, b_early = [], [], []
    for X_cand, row in data["atk_discards"]:
        if float(X_cand[:, 0].max()) <= 1e-6:
            b_early.append((X_cand, row))
        elif float(X_cand[:, 6].max()) > 0.5:
            b_tenpai.append((X_cand, row))
        else:
            b_mid.append((X_cand, row))

    stage_weights = {}
    for sname, grp in [("tenpai", b_tenpai), ("mid", b_mid), ("early", b_early)]:
        idx = rng.permutation(len(grp))
        cut = int(len(grp) * 0.8)
        w = fit_pairwise_logistic([grp[i] for i in idx[:cut]], l2=10.0)
        t1, t3 = eval_discard_ranking([grp[i] for i in idx[cut:]], w)
        metrics[f"attack_{sname}"] = {"n": len(grp), "val_top1": round(t1, 4), "val_top3": round(t3, 4)}
        stage_weights[sname] = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w)}
        print(f"[ATTACK-{sname.upper():6s}] n={len(grp):5d} top1={t1:.4f} top3={t3:.4f}", flush=True)

    # Pure safety Defense weights
    def_mask_arr = np.asarray(PURE_DEFENSE_FEATURE_MASK, dtype=np.float32)
    def_masked = [(X_cand * def_mask_arr, row) for X_cand, row in data["def_discards"]]
    idx_df = rng.permutation(len(def_masked))
    cut_df = int(len(def_masked) * 0.8)
    w_def = fit_pairwise_logistic([def_masked[i] for i in idx_df[:cut_df]], l2=10.0)
    w_def[DEFENSE_TILE_FEATURES.index("ev_rel")] = 0.0
    w_def[DEFENSE_TILE_FEATURES.index("keep_shanten")] = 0.25
    w_def[DEFENSE_TILE_FEATURES.index("genbutsu_all")] = max(float(w_def[DEFENSE_TILE_FEATURES.index("genbutsu_all")]), 5.0)
    w_def[DEFENSE_TILE_FEATURES.index("genbutsu_frac")] = max(float(w_def[DEFENSE_TILE_FEATURES.index("genbutsu_frac")]), 3.0)
    def_map = {k: round(float(v), 4) for k, v in zip(DEFENSE_TILE_FEATURES, w_def)}

    base = {
        "teacher": data["teacher"],
        "riichi_tree": t_riichi.tree,
        "kan_tree": t_kan.tree,
        "fold_tree": t_fold.tree,
        "attack_tenpai_weights": stage_weights["tenpai"],
        "attack_weights": stage_weights["mid"],
        "attack_early_weights": stage_weights["early"],
        "defense_weights": def_map,
        "metrics": metrics,
    }

    r4a = {
        **base,
        "name": "R4a_stage3_open_def",
        "pon_tree": t_pon_std.tree,
        "chi_tree": t_chi_std.tree,
        "policy": {
            "riichi_prob_thresh": 0.50,
            "chase_riichi_prob_thresh": 0.62,
            "pon_prob_thresh": 0.45,
            "chi_prob_thresh": 0.35,
            "kan_prob_thresh": 0.65,
            "fold_prob_thresh": 0.50,
            "mawashi_prob_thresh": 0.28,
            "mawashi_def_blend": 0.55,
            "hard_fold_shanten2": True,
            "open_threat_melds": 2,
            "open_threat_turn": 6.5,
            "open_threat_def_blend": 0.45,
            "open_threat_min_shanten": 1,
            "honitsu_penalty": 1.2,
            "ryukyoku_min_shanten": 4,
            "allow_daiminkan": False,
            "prefer_safe_keep_shanten": True,
            "strict_yaku_call_guard": True,
        },
    }

    r4b = {
        **r4a,
        "name": "R4b_balanced_calls",
        "pon_tree": t_pon_bal.tree,
        "chi_tree": t_chi_bal.tree,
        "policy": {
            **r4a["policy"],
            "pon_prob_thresh": 0.50,
            "chi_prob_thresh": 0.50,
        },
    }

    r4c = {
        **r4b,
        "name": "R4c_bal_calls_strong_open",
        "policy": {
            **r4b["policy"],
            "fold_prob_thresh": 0.46,
            "open_threat_def_blend": 0.58,
            "honitsu_penalty": 1.8,
        },
    }

    for fn, rs in [
        ("rule_tree_r4a.json", r4a),
        ("rule_tree_r4b.json", r4b),
        ("rule_tree_r4c.json", r4c),
    ]:
        (OUT_DIR / fn).write_text(json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"r4a": r4a, "r4b": r4b, "r4c": r4c}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--seed-start", type=int, default=20000)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    with DATASET_PATH.open("rb") as fh:
        data = pickle.load(fh)
    cands = build_r4_candidates(data)

    if args.eval_games > 0:
        champ = MortalOnnxEngine(DEFAULT_MORTAL3, name="mortal_v3", intra_op_num_threads=args.threads)
        results = {}
        for k, rs in cands.items():
            t0 = time.perf_counter()
            chal = RuleTreeEngine(rs, name=rs["name"])
            rep = run_one_vs_three(
                challenger=chal,
                champion=champ,
                num_games=args.eval_games,
                seed_start=args.seed_start,
                seed_key=20261208,
                disable_progress_bar=True,
            )
            dt = time.perf_counter() - t0
            d = rep.to_dict()
            d["elapsed_s"] = round(dt, 1)
            results[k] = d
            print(f"\n=== {rs['name']} ({args.eval_games}g vs Mortal v3, seed={args.seed_start}, {dt:.1f}s) ===", flush=True)
            print(rep.format_summary(), flush=True)
        (OUT_DIR / f"r4_dev_{args.eval_games}g.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
