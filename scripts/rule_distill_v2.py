"""Rule Distillation v2: fast in-memory dataset collection + compact Rule Tree fitting.

Collects high-level decision states directly from Rust-native `OneVsThree`
(MapleNet-v0.1.0-lite vs Mortal v4 S42 + MapleNet self-play, seeds disjoint from
Mortal v3 Arena evaluation), fits compact shallow CART trees + exact Newton-Raphson
pairwise logistic discard weights, and evaluates both teacher agreement and
real 1v3 Duplicate Arena performance vs Mortal v3!

Usage:
  PYTHONPATH=src python scripts/rule_distill_v2.py --collect --distill
  PYTHONPATH=src python scripts/rule_distill_v2.py --distill --eval-dev 100
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import libriichi
import numpy as np

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetOnnxEngine, MortalOnnxEngine
from akafox.rule_tree import (
    ACTION_AGARI,
    ACTION_CHI_HIGH,
    ACTION_CHI_LOW,
    ACTION_CHI_MID,
    ACTION_KAN,
    ACTION_PASS,
    ACTION_PON,
    ACTION_RIICHI,
    ATTACK_TILE_FEATURES,
    CALL_FEATURE_NAMES,
    CHI_ACTIONS,
    DEFENSE_TILE_FEATURES,
    STATE_FEATURE_NAMES,
    RuleTreeEngine,
    SimpleCartTree,
    decode_obs_context,
)

DEFAULT_TEACHER = "assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx"
DEFAULT_MORTAL4 = "assets/mortal4/model.onnx"
DEFAULT_MORTAL3 = "assets/mortal3/mortal.onnx"
DATASET_PATH = Path("runs/rule_distill/dataset_v2.pkl")
OUT_DIR = Path("runs/rule_distill")


class RecordingEngineWrapper:
    """Wraps a teacher engine to record decoded interpretable features during OneVsThree."""

    def __init__(self, inner: Any, max_discard_samples: int = 80000) -> None:
        self.inner = inner
        self.engine_type = inner.engine_type
        self.name = f"rec_{inner.name}"
        self.is_oracle = False
        self.version = inner.version
        self.enable_quick_eval = inner.enable_quick_eval
        self.enable_rule_based_agari_guard = inner.enable_rule_based_agari_guard

        self.max_discard_samples = max_discard_samples
        self.riichi_X: list[np.ndarray] = []
        self.riichi_y: list[int] = []
        self.pon_X: list[np.ndarray] = []
        self.pon_y: list[int] = []
        self.chi_X: list[np.ndarray] = []
        self.chi_y: list[int] = []
        self.kan_X: list[np.ndarray] = []
        self.kan_y: list[int] = []
        self.fold_X: list[np.ndarray] = []
        self.fold_y: list[int] = []

        # Store (X_attack, X_defense, chosen_row, is_fold_context)
        self.atk_discards: list[tuple[np.ndarray, int]] = []
        self.def_discards: list[tuple[np.ndarray, int]] = []
        self.total_steps = 0

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ):
        actions, q_vals, mask_out, is_greedy = self.inner.react_batch(obs, masks, invisible_obs)

        for o, m, act_idx in zip(obs, masks, actions):
            m_bool = np.asarray(m, dtype=bool)
            if int(m_bool.sum()) <= 1:
                continue
            self.total_steps += 1
            o_f = np.asarray(o, dtype=np.float32)
            ctx = decode_obs_context(o_f, m_bool)
            if ctx["at_kan_select"] or m_bool[ACTION_AGARI]:
                continue

            # 1. Riichi decision
            if m_bool[ACTION_RIICHI]:
                self.riichi_X.append(ctx["state_vec"])
                self.riichi_y.append(1 if act_idx == ACTION_RIICHI else 0)

            # 2. Reaction calls (Pon / Chi vs Pass)
            if m_bool[ACTION_PASS]:
                if m_bool[ACTION_PON]:
                    self.pon_X.append(ctx["call_vec"])
                    self.pon_y.append(1 if act_idx == ACTION_PON else 0)
                if m_bool[ACTION_CHI_LOW] or m_bool[ACTION_CHI_MID] or m_bool[ACTION_CHI_HIGH]:
                    self.chi_X.append(ctx["call_vec"])
                    self.chi_y.append(1 if act_idx in CHI_ACTIONS else 0)
                continue

            # 3. Own-turn Ankan / Kakan
            if m_bool[ACTION_KAN] and ctx["legal_disc_actions"]:
                self.kan_X.append(ctx["state_vec"])
                self.kan_y.append(1 if act_idx == ACTION_KAN else 0)

            # 4. Discard & Push/Fold
            cands = ctx["legal_disc_actions"]
            if act_idx < 37 and len(cands) >= 2 and act_idx in cands:
                chosen_row = cands.index(act_idx)
                chosen_tid = act_idx if act_idx < 34 else (4, 13, 22)[act_idx - 34]
                is_gb = bool(ctx["genbutsu_all"][chosen_tid] > 0.5)
                is_ks = bool(ctx["keep_shanten"][chosen_tid] > 0.5)

                if ctx["n_opp_riichi"] >= 1:
                    # Define folding cleanly: teacher breaks shanten to play a safer tile,
                    # OR picks genbutsu when an opponent has riichi'd and safe tile exists.
                    has_any_gb = bool(ctx["state_vec"][STATE_FEATURE_NAMES.index("has_genbutsu")] > 0.5)
                    if has_any_gb:
                        # Pure fold label: chose genbutsu (or broke shanten for safety)
                        # Note: if chosen is BOTH keep_shanten AND genbutsu, still safe!
                        # Better: label 1 = "defense prioritized" (chose genbutsu OR broke shanten for safety)
                        chose_fold = 1 if (is_gb or (not is_ks and ctx["safety_score"][chosen_tid] >= 0.5)) else 0
                        self.fold_X.append(ctx["state_vec"])
                        self.fold_y.append(chose_fold)

                    # Defense discard training sample when teacher chose safety over shanten, or under riichi
                    if (not is_ks) or is_gb:
                        if len(self.def_discards) < self.max_discard_samples // 2:
                            self.def_discards.append((ctx["defense_mat"], chosen_row))
                    else:
                        if len(self.atk_discards) < self.max_discard_samples:
                            self.atk_discards.append((ctx["attack_mat"], chosen_row))
                else:
                    if len(self.atk_discards) < self.max_discard_samples:
                        self.atk_discards.append((ctx["attack_mat"], chosen_row))

        return actions, q_vals, mask_out, is_greedy


def fit_pairwise_logistic(
    groups: list[tuple[np.ndarray, int]],
    l2: float = 5.0,
    max_iter: int = 12,
    max_pairs: int = 250000,
) -> np.ndarray:
    """Exact Newton-Raphson L2-regularized pairwise logistic (Bradley-Terry) ranking."""
    rng = np.random.default_rng(42)
    diffs = []
    for X_cand, chosen_row in groups:
        pos = X_cand[chosen_row]
        for r in range(len(X_cand)):
            if r == chosen_row:
                continue
            d = pos - X_cand[r]
            if np.any(d != 0):
                diffs.append(d)
    if not diffs:
        return np.zeros(groups[0][0].shape[1], dtype=np.float32)

    D = np.asarray(diffs, dtype=np.float64)
    if len(D) > max_pairs:
        idx = rng.choice(len(D), size=max_pairs, replace=False)
        D = D[idx]

    n, d = D.shape
    w = np.zeros(d, dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)

    for _ in range(max_iter):
        z = np.clip(D @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))  # P(chosen > other)
        # Loss = sum log(1 + exp(-z)) + 0.5 * l2 * ||w||^2
        grad = -(D.T @ (1.0 - p)) + l2 * w
        weights = np.maximum(p * (1.0 - p), 1e-6)
        H = (D.T * weights) @ D + l2 * eye
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-5:
            break

    return w.astype(np.float32)


def eval_discard_ranking(groups: list[tuple[np.ndarray, int]], w: np.ndarray) -> tuple[float, float]:
    if not groups:
        return 0.0, 0.0
    top1 = 0
    top3 = 0
    for X_cand, chosen_row in groups:
        s = X_cand @ w
        order = np.argsort(-s)
        if int(order[0]) == chosen_row:
            top1 += 1
        if chosen_row in order[:3]:
            top3 += 1
    n = len(groups)
    return top1 / n, top3 / n


def shuffled_split(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    cut = int(len(y) * (1.0 - test_ratio))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[te], y[te]


def collect_dataset(
    teacher_onnx: str,
    mortal4_onnx: str,
    seeds_vs_m4: int = 40,
    seeds_self: int = 25,
    threads: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    teacher = MapleNetOnnxEngine(teacher_onnx, name="MapleNet-v0.1.0-lite", device="cpu", intra_op_num_threads=threads)
    rec = RecordingEngineWrapper(teacher, max_discard_samples=80000)

    arena = libriichi.arena.OneVsThree(disable_progress_bar=True)
    if seeds_vs_m4 > 0:
        m4 = MortalOnnxEngine(mortal4_onnx, name="mortal_v4_s42", intra_op_num_threads=threads)
        print(f"[COLLECT] Running {seeds_vs_m4 * 4} games MapleNet vs Mortal v4 (seed_start=50000) ...", flush=True)
        arena.py_vs_py(rec, m4, (50000, 20261227), seeds_vs_m4)
        print(
            f"[COLLECT] After vs Mortal v4 ({time.perf_counter()-t0:.1f}s): "
            f"riichi={len(rec.riichi_y)}, pon={len(rec.pon_y)}, chi={len(rec.chi_y)}, "
            f"kan={len(rec.kan_y)}, fold={len(rec.fold_y)}, atk_disc={len(rec.atk_discards)}, def_disc={len(rec.def_discards)}",
            flush=True,
        )

    if seeds_self > 0:
        teacher_opp = MapleNetOnnxEngine(teacher_onnx, name="MapleNet-opp", device="cpu", intra_op_num_threads=threads)
        print(f"[COLLECT] Running {seeds_self * 4} games MapleNet self-play (seed_start=60000) ...", flush=True)
        arena.py_vs_py(rec, teacher_opp, (60000, 20261227), seeds_self)
        print(
            f"[COLLECT] After self-play ({time.perf_counter()-t0:.1f}s): "
            f"riichi={len(rec.riichi_y)}, pon={len(rec.pon_y)}, chi={len(rec.chi_y)}, "
            f"kan={len(rec.kan_y)}, fold={len(rec.fold_y)}, atk_disc={len(rec.atk_discards)}, def_disc={len(rec.def_discards)}",
            flush=True,
        )

    data = {
        "teacher": teacher_onnx,
        "games_collected": (seeds_vs_m4 + seeds_self) * 4,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "riichi": (np.asarray(rec.riichi_X, dtype=np.float32), np.asarray(rec.riichi_y, dtype=np.int64)),
        "pon": (np.asarray(rec.pon_X, dtype=np.float32), np.asarray(rec.pon_y, dtype=np.int64)),
        "chi": (np.asarray(rec.chi_X, dtype=np.float32), np.asarray(rec.chi_y, dtype=np.int64)),
        "kan": (np.asarray(rec.kan_X, dtype=np.float32), np.asarray(rec.kan_y, dtype=np.int64)),
        "fold": (np.asarray(rec.fold_X, dtype=np.float32), np.asarray(rec.fold_y, dtype=np.int64)),
        "atk_discards": rec.atk_discards,
        "def_discards": rec.def_discards,
    }
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("wb") as fh:
        pickle.dump(data, fh)
    print(f"[COLLECT] Saved dataset to {DATASET_PATH}", flush=True)
    return data


def distill_rulesets(data: dict[str, Any]) -> dict[str, Any]:
    """Fits compact rule trees and pairwise logistic weights with shuffled val split."""
    metrics: dict[str, Any] = {"games_collected": data["games_collected"]}
    trees: dict[str, Any] = {}

    specs = [
        ("riichi", data["riichi"], STATE_FEATURE_NAMES, 3, 25),
        ("pon", data["pon"], CALL_FEATURE_NAMES, 4, 40),
        ("chi", data["chi"], CALL_FEATURE_NAMES, 4, 40),
        ("kan", data["kan"], STATE_FEATURE_NAMES, 2, 15),
        ("fold", data["fold"], STATE_FEATURE_NAMES, 3, 40),
    ]

    for key, (X, y), fnames, depth, min_leaf in specs:
        if len(y) < 30:
            metrics[key] = {"n": int(len(y)), "skipped": True}
            trees[f"{key}_tree"] = None
            continue
        Xtr, ytr, Xte, yte = shuffled_split(X, y, test_ratio=0.2, seed=42)
        tree = SimpleCartTree(max_depth=depth, min_samples_leaf=min_leaf).fit(Xtr, ytr, fnames)
        pred = tree.predict(Xte)
        acc = float(np.mean(pred == yte))
        pos_rate = float(np.mean(y))
        maj = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        # Precision / recall on positive class
        tp = int(np.sum((pred == 1) & (yte == 1)))
        fp = int(np.sum((pred == 1) & (yte == 0)))
        fn = int(np.sum((pred == 0) & (yte == 1)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        metrics[key] = {
            "n": int(len(y)),
            "pos_rate": round(pos_rate, 4),
            "val_acc": round(acc, 4),
            "maj_baseline": round(maj, 4),
            "val_prec": round(prec, 4),
            "val_rec": round(rec, 4),
            "leaves": tree.count_leaves(),
            "depth": depth,
        }
        trees[f"{key}_tree"] = tree.tree
        print(
            f"[TREE] {key:6s}: n={len(y):5d} pos={pos_rate:.3f} val_acc={acc:.4f} "
            f"(maj={maj:.4f}) P={prec:.3f} R={rec:.3f} leaves={tree.count_leaves()}",
            flush=True,
        )

    # Shuffled split for attack & defense discard groups
    rng = np.random.default_rng(42)

    atk_groups = list(data["atk_discards"])
    atk_idx = rng.permutation(len(atk_groups))
    atk_cut = int(len(atk_groups) * 0.8)
    atk_tr = [atk_groups[i] for i in atk_idx[:atk_cut]]
    atk_te = [atk_groups[i] for i in atk_idx[atk_cut:]]
    w_atk = fit_pairwise_logistic(atk_tr, l2=10.0)
    atk_t1, atk_t3 = eval_discard_ranking(atk_te, w_atk)
    metrics["attack_discard"] = {
        "n_states": len(atk_groups),
        "val_top1": round(atk_t1, 4),
        "val_top3": round(atk_t3, 4),
    }
    print(f"[DISCARD-ATK] n={len(atk_groups)} val_top1={atk_t1:.4f} val_top3={atk_t3:.4f}", flush=True)

    def_groups = list(data["def_discards"])
    def_idx = rng.permutation(len(def_groups))
    def_cut = int(len(def_groups) * 0.8)
    def_tr = [def_groups[i] for i in def_idx[:def_cut]]
    def_te = [def_groups[i] for i in def_idx[def_cut:]]
    w_def = fit_pairwise_logistic(def_tr, l2=10.0)
    def_t1, def_t3 = eval_discard_ranking(def_te, w_def)
    metrics["defense_discard"] = {
        "n_states": len(def_groups),
        "val_top1": round(def_t1, 4),
        "val_top3": round(def_t3, 4),
    }
    print(f"[DISCARD-DEF] n={len(def_groups)} val_top1={def_t1:.4f} val_top3={def_t3:.4f}", flush=True)

    atk_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk)}
    def_map = {k: round(float(v), 4) for k, v in zip(DEFENSE_TILE_FEATURES, w_def)}

    # Build R2 (Full Distilled Compact Rule Tree)
    r2_ruleset = {
        "name": "R2_distilled_compact",
        "teacher": data["teacher"],
        **trees,
        "attack_weights": atk_map,
        "defense_weights": def_map,
        "policy": {
            "riichi_prob_thresh": 0.50,
            "pon_prob_thresh": 0.50,
            "chi_prob_thresh": 0.50,
            "kan_prob_thresh": 0.65,
            "fold_prob_thresh": 0.55,
            "mawashi_prob_thresh": 0.30,
            "mawashi_def_blend": 0.45,
            "open_threat_melds": 3,
            "open_threat_def_blend": 0.35,
            "ryukyoku_min_shanten": 4,
            "allow_daiminkan": False,
        },
        "metrics": metrics,
    }

    # Build R0_basic (Ablation: no SP-table EV/win_prob/ukeire, basic shape + basic genbutsu)
    atk_basic_mask = {
        "ev_rel", "win_prob", "tenpai_prob", "keep_shanten", "ukeire_live", "is_max_ukeire", "uncond_tenpai"
    }
    r0_atk = {k: (0.0 if k in atk_basic_mask else v) for k, v in atk_map.items()}
    r0_ruleset = {
        **r2_ruleset,
        "name": "R0_basic_no_eff",
        "attack_weights": r0_atk,
    }

    # Build R1_efficiency_naive_def (Ablation: full SP-table offense, naive fold shanten>=2, no calls)
    r1_ruleset = {
        **r2_ruleset,
        "name": "R1_eff_naive_def",
        "pon_tree": None,
        "chi_tree": None,
        "kan_tree": None,
        "fold_tree": None,
        "riichi_tree": None,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rs in [("rule_tree_r0.json", r0_ruleset), ("rule_tree_r1.json", r1_ruleset), ("rule_tree_r2.json", r2_ruleset)]:
        (OUT_DIR / name).write_text(json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"r0": r0_ruleset, "r1": r1_ruleset, "r2": r2_ruleset, "metrics": metrics}


def eval_variant(ruleset: dict[str, Any], mortal3_onnx: str, num_games: int, seed_start: int, threads: int = 4) -> dict[str, Any]:
    champ = MortalOnnxEngine(mortal3_onnx, name="mortal_v3", intra_op_num_threads=threads)
    chal = RuleTreeEngine(ruleset, name=ruleset["name"])
    t0 = time.perf_counter()
    rep = run_one_vs_three(
        challenger=chal,
        champion=champ,
        num_games=num_games,
        seed_start=seed_start,
        seed_key=20261208,
        disable_progress_bar=True,
    )
    dt = time.perf_counter() - t0
    d = rep.to_dict()
    d["elapsed_s"] = round(dt, 1)
    print(f"\n=== {ruleset['name']} ({num_games}g vs Mortal v3, seed={seed_start}, {dt:.1f}s) ===", flush=True)
    print(rep.format_summary(), flush=True)
    return d


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true", help="Run OneVsThree data collection.")
    p.add_argument("--distill", action="store_true", help="Fit trees and discard weights.")
    p.add_argument("--eval-dev", type=int, default=0, help="Run dev ablation games vs Mortal v3.")
    p.add_argument("--seeds-m4", type=int, default=40, help="Seeds vs Mortal v4 (x4 games).")
    p.add_argument("--seeds-self", type=int, default=25, help="Self-play seeds (x4 games).")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    if args.collect or not DATASET_PATH.exists():
        data = collect_dataset(
            DEFAULT_TEACHER, DEFAULT_MORTAL4,
            seeds_vs_m4=args.seeds_m4, seeds_self=args.seeds_self, threads=args.threads,
        )
    else:
        with DATASET_PATH.open("rb") as fh:
            data = pickle.load(fh)
        print(f"[LOAD] Loaded cached dataset from {DATASET_PATH} (games={data['games_collected']})", flush=True)

    res = distill_rulesets(data) if args.distill else {
        k: json.loads((OUT_DIR / f"rule_tree_{k}.json").read_text(encoding="utf-8"))
        for k in ("r0", "r1", "r2")
    }

    if args.eval_dev > 0:
        ablation = {}
        for k in ("r0", "r1", "r2"):
            ablation[k] = eval_variant(res[k], DEFAULT_MORTAL3, args.eval_dev, seed_start=20000, threads=args.threads)
        (OUT_DIR / f"ablation_{args.eval_dev}g.json").write_text(
            json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
