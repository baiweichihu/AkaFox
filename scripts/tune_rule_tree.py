"""Refits R3 compact rule-tree candidates from cached dataset_v2.pkl & ablates on dev split."""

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


def build_r3_candidates(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Builds compact R3a/R3b/R3c rule trees with clean Betaori + conflict-only fold tree."""
    metrics: dict[str, Any] = {}

    # 1. Standard compact trees (riichi, pon, chi, kan)
    trees: dict[str, Any] = {}
    for key, (X, y), fnames, depth, min_leaf in [
        ("riichi", data["riichi"], STATE_FEATURE_NAMES, 3, 25),
        ("pon", data["pon"], CALL_FEATURE_NAMES, 4, 35),
        ("chi", data["chi"], CALL_FEATURE_NAMES, 4, 35),
        ("kan", data["kan"], STATE_FEATURE_NAMES, 2, 15),
    ]:
        Xtr, ytr, Xte, yte = shuffled_split(X, y, test_ratio=0.2, seed=42)
        t = SimpleCartTree(max_depth=depth, min_samples_leaf=min_leaf).fit(Xtr, ytr, fnames)
        acc = float(np.mean(t.predict(Xte) == yte))
        metrics[key] = {"n": int(len(y)), "val_acc": round(acc, 4), "leaves": t.count_leaves()}
        trees[f"{key}_tree"] = t.tree

    # 2. Conflict-only Fold tree (ONLY states where has_safe_keep_shanten == 0 under opp riichi!)
    Xf, yf = data["fold"]
    idx_sks = STATE_FEATURE_NAMES.index("has_safe_keep_shanten")
    conflict_mask = Xf[:, idx_sks] < 0.5
    Xf_c, yf_c = Xf[conflict_mask], yf[conflict_mask]
    Xtr, ytr, Xte, yte = shuffled_split(Xf_c, yf_c, test_ratio=0.2, seed=42)
    fold_tree = SimpleCartTree(max_depth=3, min_samples_leaf=30).fit(Xtr, ytr, STATE_FEATURE_NAMES)
    acc_f = float(np.mean(fold_tree.predict(Xte) == yte))
    maj_f = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
    metrics["fold_conflict"] = {
        "n": int(len(yf_c)),
        "pos_rate": round(float(np.mean(yf_c)), 4),
        "val_acc": round(acc_f, 4),
        "maj_baseline": round(maj_f, 4),
        "leaves": fold_tree.count_leaves(),
    }
    trees["fold_tree"] = fold_tree.tree
    print(
        f"[FOLD-CONFLICT] n={len(yf_c)} fold_rate={float(np.mean(yf_c)):.3f} "
        f"val_acc={acc_f:.4f} (maj={maj_f:.4f}) leaves={fold_tree.count_leaves()}",
        flush=True,
    )

    # 3. Split Attack discards: SP-active (`ev_rel.max() > 0`) vs Early-hand (`ev_rel.max() == 0`)
    rng = np.random.default_rng(42)
    atk_sp = []
    atk_early = []
    for X_cand, row in data["atk_discards"]:
        if float(X_cand[:, 0].max()) > 1e-6:
            atk_sp.append((X_cand, row))
        else:
            atk_early.append((X_cand, row))

    idx_sp = rng.permutation(len(atk_sp))
    cut_sp = int(len(atk_sp) * 0.8)
    w_atk_sp = fit_pairwise_logistic([atk_sp[i] for i in idx_sp[:cut_sp]], l2=10.0)
    sp_t1, sp_t3 = eval_discard_ranking([atk_sp[i] for i in idx_sp[cut_sp:]], w_atk_sp)
    metrics["attack_sp"] = {"n": len(atk_sp), "val_top1": round(sp_t1, 4), "val_top3": round(sp_t3, 4)}
    print(f"[ATTACK-SP]    n={len(atk_sp):5d} val_top1={sp_t1:.4f} val_top3={sp_t3:.4f}", flush=True)

    idx_ea = rng.permutation(len(atk_early))
    cut_ea = int(len(atk_early) * 0.8)
    w_atk_ea = fit_pairwise_logistic([atk_early[i] for i in idx_ea[:cut_ea]], l2=10.0)
    ea_t1, ea_t3 = eval_discard_ranking([atk_early[i] for i in idx_ea[cut_ea:]], w_atk_ea)
    metrics["attack_early"] = {"n": len(atk_early), "val_top1": round(ea_t1, 4), "val_top3": round(ea_t3, 4)}
    print(f"[ATTACK-EARLY] n={len(atk_early):5d} val_top1={ea_t1:.4f} val_top3={ea_t3:.4f}", flush=True)

    # 4. Pure Safety Defense weights (mask out ev_rel & keep_shanten during fit so safety is NEVER overridden!)
    def_mask_arr = np.asarray(PURE_DEFENSE_FEATURE_MASK, dtype=np.float32)
    def_masked = [(X_cand * def_mask_arr, row) for X_cand, row in data["def_discards"]]
    idx_df = rng.permutation(len(def_masked))
    cut_df = int(len(def_masked) * 0.8)
    w_def_pure = fit_pairwise_logistic([def_masked[i] for i in idx_df[:cut_df]], l2=10.0)
    # Enforce clean safety monotonicity + tiny positive keep_shanten tie-breaker (+0.25)
    idx_ks = DEFENSE_TILE_FEATURES.index("keep_shanten")
    idx_ev = DEFENSE_TILE_FEATURES.index("ev_rel")
    idx_gb_all = DEFENSE_TILE_FEATURES.index("genbutsu_all")
    idx_gb_frac = DEFENSE_TILE_FEATURES.index("genbutsu_frac")
    w_def_pure[idx_ev] = 0.0
    w_def_pure[idx_ks] = 0.25
    # Guarantee genbutsu strictly dominates all non-genbutsu heuristics
    w_def_pure[idx_gb_all] = max(float(w_def_pure[idx_gb_all]), 5.0)
    w_def_pure[idx_gb_frac] = max(float(w_def_pure[idx_gb_frac]), 3.0)

    df_t1, df_t3 = eval_discard_ranking([data["def_discards"][i] for i in idx_df[cut_df:]], w_def_pure)
    metrics["defense_pure"] = {"n": len(def_masked), "val_top1": round(df_t1, 4), "val_top3": round(df_t3, 4)}
    print(f"[DEFENSE-PURE] n={len(def_masked):5d} val_top1={df_t1:.4f} val_top3={df_t3:.4f}", flush=True)

    atk_sp_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_sp)}
    atk_ea_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_ea)}
    def_pure_map = {k: round(float(v), 4) for k, v in zip(DEFENSE_TILE_FEATURES, w_def_pure)}

    print("\n[WEIGHTS] Attack SP:", json.dumps(atk_sp_map))
    print("[WEIGHTS] Defense Pure:", json.dumps(def_pure_map))

    base = {
        "teacher": data["teacher"],
        **trees,
        "attack_weights": atk_sp_map,
        "attack_early_weights": atk_ea_map,
        "defense_weights": def_pure_map,
        "metrics": metrics,
    }

    r3a = {
        **base,
        "name": "R3a_clean_betaori",
        "policy": {
            "riichi_prob_thresh": 0.50,
            "pon_prob_thresh": 0.45,
            "chi_prob_thresh": 0.35,
            "kan_prob_thresh": 0.65,
            "fold_prob_thresh": 0.50,
            "mawashi_prob_thresh": 0.28,
            "mawashi_def_blend": 0.55,
            "open_threat_melds": 2,
            "open_threat_turn": 8.0,
            "open_threat_def_blend": 0.30,
            "ryukyoku_min_shanten": 4,
            "allow_daiminkan": False,
            "prefer_safe_keep_shanten": True,
            "strict_yaku_call_guard": True,
        },
    }

    # R3b: tighter Betaori + slightly stronger safety tie-breaker during normal play
    atk_safe_map = dict(atk_sp_map)
    atk_safe_map["safety_score"] = round(atk_sp_map["safety_score"] + 0.25, 4)
    r3b = {
        **base,
        "name": "R3b_tight_def",
        "attack_weights": atk_safe_map,
        "policy": {
            **r3a["policy"],
            "fold_prob_thresh": 0.42,
            "mawashi_prob_thresh": 0.22,
            "mawashi_def_blend": 0.65,
            "open_threat_melds": 2,
            "open_threat_turn": 7.0,
            "open_threat_def_blend": 0.40,
        },
    }

    # R3c: tighter defense + more active pro-style calling (pushing Win% & Call% toward Mortal)
    r3c = {
        **base,
        "name": "R3c_tight_def_active_call",
        "attack_weights": atk_safe_map,
        "policy": {
            **r3b["policy"],
            "pon_prob_thresh": 0.35,
            "chi_prob_thresh": 0.25,
            "riichi_prob_thresh": 0.48,
        },
    }

    for fn, rs in [
        ("rule_tree_r3a.json", r3a),
        ("rule_tree_r3b.json", r3b),
        ("rule_tree_r3c.json", r3c),
    ]:
        (OUT_DIR / fn).write_text(json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"r3a": r3a, "r3b": r3b, "r3c": r3c}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-games", type=int, default=40)
    p.add_argument("--seed-start", type=int, default=20000)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    with DATASET_PATH.open("rb") as fh:
        data = pickle.load(fh)
    cands = build_r3_candidates(data)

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
        (OUT_DIR / f"r3_dev_{args.eval_games}g.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
