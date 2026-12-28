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
from akafox.engines import (
    MapleNetEngine,
    MapleNetOnnxEngine,
    MortalOnnxEngine,
    load_maplenet_checkpoint,
)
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
    PURE_DEFENSE_FEATURE_MASK,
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


def _build_teacher_engine(teacher_path: str, name: str, threads: int = 4) -> Any:
    """Loads a MapleNet v1/v2 teacher from either `.onnx` or PyTorch `.pt` checkpoint."""
    p = Path(teacher_path)
    if p.suffix.lower() == ".pt":
        model = load_maplenet_checkpoint(p, device="cpu")
        return MapleNetEngine(model, name=name, device="cpu", deterministic=True)
    return MapleNetOnnxEngine(p, name=name, device="cpu", intra_op_num_threads=threads)


def collect_dataset(
    teacher_onnx: str,
    mortal4_onnx: str,
    seeds_vs_m4: int = 40,
    seeds_self: int = 25,
    threads: int = 4,
    dataset_path: Path | None = None,
    max_discard_samples: int = 120000,
    seed_key: int = 20261227,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ds_path = dataset_path or DATASET_PATH
    teacher_name = Path(teacher_onnx).stem
    teacher = _build_teacher_engine(teacher_onnx, name=teacher_name, threads=threads)
    rec = RecordingEngineWrapper(teacher, max_discard_samples=max_discard_samples)

    arena = libriichi.arena.OneVsThree(disable_progress_bar=True)
    if seeds_vs_m4 > 0:
        m4 = MortalOnnxEngine(mortal4_onnx, name="mortal_v4_s42", intra_op_num_threads=threads)
        print(
            f"[COLLECT] Running {seeds_vs_m4 * 4} games {teacher_name} vs Mortal v4 (seed_start=50000) ...",
            flush=True,
        )
        arena.py_vs_py(rec, m4, (50000, seed_key), seeds_vs_m4)
        print(
            f"[COLLECT] After vs Mortal v4 ({time.perf_counter()-t0:.1f}s): "
            f"riichi={len(rec.riichi_y)}, pon={len(rec.pon_y)}, chi={len(rec.chi_y)}, "
            f"kan={len(rec.kan_y)}, fold={len(rec.fold_y)}, atk_disc={len(rec.atk_discards)}, def_disc={len(rec.def_discards)}",
            flush=True,
        )

    if seeds_self > 0:
        teacher_opp = _build_teacher_engine(teacher_onnx, name=f"{teacher_name}-opp", threads=threads)
        print(
            f"[COLLECT] Running {seeds_self * 4} games {teacher_name} self-play (seed_start=60000) ...",
            flush=True,
        )
        arena.py_vs_py(rec, teacher_opp, (60000, seed_key), seeds_self)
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
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    with ds_path.open("wb") as fh:
        pickle.dump(data, fh)
    print(f"[COLLECT] Saved dataset to {ds_path}", flush=True)
    return data


def distill_rulesets(data: dict[str, Any], out_dir: Path | None = None) -> dict[str, Any]:
    """Fits compact rule trees and pairwise logistic weights with shuffled val split."""
    target_dir = out_dir or OUT_DIR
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

    target_dir.mkdir(parents=True, exist_ok=True)
    for name, rs in [("rule_tree_r0.json", r0_ruleset), ("rule_tree_r1.json", r1_ruleset), ("rule_tree_r2.json", r2_ruleset)]:
        (target_dir / name).write_text(json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"r0": r0_ruleset, "r1": r1_ruleset, "r2": r2_ruleset, "metrics": metrics}


def distill_r3_candidates(
    data: dict[str, Any],
    out_dir: Path,
    l2: float = 10.0,
) -> dict[str, dict[str, Any]]:
    """Fits clean-Betaori R3+ candidates (with conflict-only fold tree & 2/3-stage attack)."""
    metrics: dict[str, Any] = {"games_collected": int(data.get("games_collected", 0))}
    trees: dict[str, Any] = {}

    for key, fnames, depth, min_leaf in [
        ("riichi", STATE_FEATURE_NAMES, 3, 25),
        ("pon", CALL_FEATURE_NAMES, 4, 35),
        ("chi", CALL_FEATURE_NAMES, 4, 35),
        ("kan", STATE_FEATURE_NAMES, 2, 15),
    ]:
        X, y = data[key]
        Xtr, ytr, Xte, yte = shuffled_split(X, y, test_ratio=0.2, seed=42)
        t = SimpleCartTree(max_depth=depth, min_samples_leaf=min_leaf).fit(Xtr, ytr, fnames)
        pred = t.predict(Xte)
        acc = float(np.mean(pred == yte))
        pos_rate = float(np.mean(y))
        maj = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        tp = int(np.sum((pred == 1) & (yte == 1)))
        fp = int(np.sum((pred == 1) & (yte == 0)))
        fn = int(np.sum((pred == 0) & (yte == 1)))
        metrics[key] = {
            "n": int(len(y)),
            "pos_rate": round(pos_rate, 4),
            "val_acc": round(acc, 4),
            "maj_baseline": round(maj, 4),
            "val_prec": round(tp / max(tp + fp, 1), 4),
            "val_rec": round(tp / max(tp + fn, 1), 4),
            "leaves": t.count_leaves(),
            "depth": depth,
        }
        trees[f"{key}_tree"] = t.tree
        print(
            f"[R3-TREE] {key:6s}: n={len(y):5d} pos={pos_rate:.3f} val_acc={acc:.4f} "
            f"(maj={maj:.4f}) leaves={t.count_leaves()}",
            flush=True,
        )

    # Conflict-only Fold tree (ONLY states where has_safe_keep_shanten == 0 under opp riichi)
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
        "depth": 3,
    }
    trees["fold_tree"] = fold_tree.tree
    print(
        f"[R3-FOLD] conflict n={len(yf_c)} fold_rate={float(np.mean(yf_c)):.3f} "
        f"val_acc={acc_f:.4f} (maj={maj_f:.4f}) leaves={fold_tree.count_leaves()}",
        flush=True,
    )

    # Split Attack discards: SP-active vs Early-hand, plus 3-stage (Tenpai vs Mid vs Early)
    rng = np.random.default_rng(42)
    idx_ut = ATTACK_TILE_FEATURES.index("uncond_tenpai")
    atk_sp, atk_mid, atk_tenpai, atk_early = [], [], [], []
    for X_cand, row in data["atk_discards"]:
        if float(X_cand[:, 0].max()) > 1e-6:
            atk_sp.append((X_cand, row))
            if float(X_cand[:, idx_ut].max()) > 0.5:
                atk_tenpai.append((X_cand, row))
            else:
                atk_mid.append((X_cand, row))
        else:
            atk_early.append((X_cand, row))

    def _fit_split(groups: list[tuple[np.ndarray, int]], tag: str) -> tuple[np.ndarray, dict[str, Any]]:
        idx = rng.permutation(len(groups))
        cut = int(len(groups) * 0.8)
        w = fit_pairwise_logistic([groups[i] for i in idx[:cut]], l2=l2)
        t1, t3 = eval_discard_ranking([groups[i] for i in idx[cut:]], w)
        print(f"[{tag:12s}] n={len(groups):5d} val_top1={t1:.4f} val_top3={t3:.4f}", flush=True)
        return w, {"n": len(groups), "val_top1": round(t1, 4), "val_top3": round(t3, 4)}

    w_atk_sp, metrics["attack_sp"] = _fit_split(atk_sp, "ATTACK-SP")
    w_atk_mid, metrics["attack_mid"] = _fit_split(atk_mid, "ATTACK-MID")
    w_atk_tp, metrics["attack_tenpai"] = _fit_split(atk_tenpai, "ATTACK-TP")
    w_atk_ea, metrics["attack_early"] = _fit_split(atk_early, "ATTACK-EARLY")

    # Pure Safety Defense weights (mask out ev_rel & keep_shanten during fit)
    def_mask_arr = np.asarray(PURE_DEFENSE_FEATURE_MASK, dtype=np.float32)
    def_masked = [(X_cand * def_mask_arr, row) for X_cand, row in data["def_discards"]]
    idx_df = rng.permutation(len(def_masked))
    cut_df = int(len(def_masked) * 0.8)
    w_def_pure = fit_pairwise_logistic([def_masked[i] for i in idx_df[:cut_df]], l2=l2)
    idx_ks = DEFENSE_TILE_FEATURES.index("keep_shanten")
    idx_ev = DEFENSE_TILE_FEATURES.index("ev_rel")
    idx_gb_all = DEFENSE_TILE_FEATURES.index("genbutsu_all")
    idx_gb_frac = DEFENSE_TILE_FEATURES.index("genbutsu_frac")
    w_def_pure[idx_ev] = 0.0
    w_def_pure[idx_ks] = 0.25
    w_def_pure[idx_gb_all] = max(float(w_def_pure[idx_gb_all]), 5.0)
    w_def_pure[idx_gb_frac] = max(float(w_def_pure[idx_gb_frac]), 3.0)
    df_t1, df_t3 = eval_discard_ranking([data["def_discards"][i] for i in idx_df[cut_df:]], w_def_pure)
    metrics["defense_pure"] = {"n": len(def_masked), "val_top1": round(df_t1, 4), "val_top3": round(df_t3, 4)}
    print(f"[DEFENSE-PURE] n={len(def_masked):5d} val_top1={df_t1:.4f} val_top3={df_t3:.4f}", flush=True)

    atk_sp_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_sp)}
    atk_mid_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_mid)}
    atk_tp_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_tp)}
    atk_ea_map = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w_atk_ea)}
    def_pure_map = {k: round(float(v), 4) for k, v in zip(DEFENSE_TILE_FEATURES, w_def_pure)}

    print("\n[WEIGHTS] Attack SP:", json.dumps(atk_sp_map))
    print("[WEIGHTS] Defense Pure:", json.dumps(def_pure_map))

    base_2stage = {
        "teacher": data["teacher"],
        **trees,
        "attack_weights": atk_sp_map,
        "attack_early_weights": atk_ea_map,
        "defense_weights": def_pure_map,
        "metrics": metrics,
    }
    base_3stage = {
        "teacher": data["teacher"],
        **trees,
        "attack_weights": atk_mid_map,
        "attack_tenpai_weights": atk_tp_map,
        "attack_early_weights": atk_ea_map,
        "defense_weights": def_pure_map,
        "metrics": metrics,
    }

    r3a_policy = {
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
    }

    cands: dict[str, dict[str, Any]] = {
        "v2_r3a": {
            **base_2stage,
            "name": "V2_R3a_clean_betaori",
            "policy": dict(r3a_policy),
        },
        "v2_r3a_s3": {
            **base_3stage,
            "name": "V2_R3a_stage3",
            "policy": dict(r3a_policy),
        },
        "v2_r3b_def": {
            **base_2stage,
            "name": "V2_R3b_v2_defense",
            "policy": {
                **r3a_policy,
                "chase_riichi_prob_thresh": 0.58,
                "fold_prob_thresh": 0.46,
                "mawashi_prob_thresh": 0.25,
                "mawashi_def_blend": 0.58,
                "open_threat_turn": 7.0,
                "open_threat_def_blend": 0.35,
                "honitsu_penalty": 0.35,
            },
        },
        "v2_r3c_call": {
            **base_2stage,
            "name": "V2_R3c_active_call",
            "policy": {
                **r3a_policy,
                "pon_prob_thresh": 0.38,
                "chi_prob_thresh": 0.28,
                "chase_riichi_prob_thresh": 0.55,
                "open_threat_turn": 7.5,
                "open_threat_def_blend": 0.32,
                "honitsu_penalty": 0.30,
            },
        },
        "v2_r3d_s3_bal": {
            **base_3stage,
            "name": "V2_R3d_stage3_balanced",
            "policy": {
                **r3a_policy,
                "pon_prob_thresh": 0.40,
                "chi_prob_thresh": 0.30,
                "chase_riichi_prob_thresh": 0.55,
                "fold_prob_thresh": 0.48,
                "mawashi_prob_thresh": 0.26,
                "mawashi_def_blend": 0.55,
                "open_threat_turn": 7.5,
                "open_threat_def_blend": 0.32,
                "honitsu_penalty": 0.30,
            },
        },
        "v2_optimal": {
            **base_2stage,
            "kan_tree": None,
            "name": "MapleNet-v2-tree",
            "variant": "V2_R5b_balanced_mawashi",
            "policy": {
                **r3a_policy,
                "pon_prob_thresh": 0.50,
                "chase_riichi_prob_thresh": 0.58,
                "fold_prob_thresh": 0.46,
                "mawashi_prob_thresh": 0.25,
                "mawashi_def_blend": 0.50,
                "open_threat_turn": 7.0,
                "open_threat_def_blend": 0.30,
                "honitsu_penalty": 0.25,
            },
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, rs in cands.items():
        (out_dir / f"rule_tree_{k}.json").write_text(
            json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return cands


def distill_r4_candidates(
    data: dict[str, Any],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Refined MapleNet-v2 rule-tree candidates: depth-4 Riichi/Fold + well-conditioned L2."""
    metrics: dict[str, Any] = {"games_collected": int(data.get("games_collected", 0))}
    trees_d3fold: dict[str, Any] = {}
    trees_d4fold: dict[str, Any] = {}

    for key, fnames, depth, min_leaf in [
        ("riichi", STATE_FEATURE_NAMES, 4, 25),
        ("pon", CALL_FEATURE_NAMES, 4, 35),
        ("chi", CALL_FEATURE_NAMES, 4, 35),
        ("kan", STATE_FEATURE_NAMES, 2, 15),
    ]:
        X, y = data[key]
        Xtr, ytr, Xte, yte = shuffled_split(X, y, test_ratio=0.2, seed=42)
        t = SimpleCartTree(max_depth=depth, min_samples_leaf=min_leaf).fit(Xtr, ytr, fnames)
        pred = t.predict(Xte)
        acc = float(np.mean(pred == yte))
        maj = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        metrics[key] = {
            "n": int(len(y)),
            "pos_rate": round(float(np.mean(y)), 4),
            "val_acc": round(acc, 4),
            "maj_baseline": round(maj, 4),
            "leaves": t.count_leaves(),
            "depth": depth,
        }
        trees_d3fold[f"{key}_tree"] = t.tree
        trees_d4fold[f"{key}_tree"] = t.tree
        print(
            f"[R4-TREE] {key:6s}: n={len(y):5d} val_acc={acc:.4f} (maj={maj:.4f}) leaves={t.count_leaves()}",
            flush=True,
        )

    # Conflict-only Fold trees (depth 3 compact vs depth 4 expressive)
    Xf, yf = data["fold"]
    idx_sks = STATE_FEATURE_NAMES.index("has_safe_keep_shanten")
    conflict_mask = Xf[:, idx_sks] < 0.5
    Xf_c, yf_c = Xf[conflict_mask], yf[conflict_mask]
    Xtr, ytr, Xte, yte = shuffled_split(Xf_c, yf_c, test_ratio=0.2, seed=42)
    for depth, dst, mkey in [(3, trees_d3fold, "fold_conflict_d3"), (4, trees_d4fold, "fold_conflict_d4")]:
        ft = SimpleCartTree(max_depth=depth, min_samples_leaf=30).fit(Xtr, ytr, STATE_FEATURE_NAMES)
        acc_f = float(np.mean(ft.predict(Xte) == yte))
        maj_f = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        metrics[mkey] = {
            "n": int(len(yf_c)),
            "pos_rate": round(float(np.mean(yf_c)), 4),
            "val_acc": round(acc_f, 4),
            "maj_baseline": round(maj_f, 4),
            "leaves": ft.count_leaves(),
            "depth": depth,
        }
        dst["fold_tree"] = ft.tree
        print(f"[R4-FOLD] d={depth}: n={len(yf_c)} val_acc={acc_f:.4f} leaves={ft.count_leaves()}", flush=True)

    rng = np.random.default_rng(42)
    idx_ut = ATTACK_TILE_FEATURES.index("uncond_tenpai")
    atk_sp, atk_mid, atk_tenpai, atk_early = [], [], [], []
    for X_cand, row in data["atk_discards"]:
        if float(X_cand[:, 0].max()) > 1e-6:
            atk_sp.append((X_cand, row))
            if float(X_cand[:, idx_ut].max()) > 0.5:
                atk_tenpai.append((X_cand, row))
            else:
                atk_mid.append((X_cand, row))
        else:
            atk_early.append((X_cand, row))

    def _fit(groups: list[tuple[np.ndarray, int]], l2_val: float, tag: str) -> tuple[dict[str, float], dict[str, Any]]:
        idx = rng.permutation(len(groups))
        cut = int(len(groups) * 0.8)
        w = fit_pairwise_logistic([groups[i] for i in idx[:cut]], l2=l2_val)
        t1, t3 = eval_discard_ranking([groups[i] for i in idx[cut:]], w)
        print(f"[{tag:14s}] l2={l2_val:5.1f} n={len(groups):5d} top1={t1:.4f} top3={t3:.4f}", flush=True)
        wmap = {k: round(float(v), 4) for k, v in zip(ATTACK_TILE_FEATURES, w)}
        return wmap, {"n": len(groups), "l2": l2_val, "val_top1": round(t1, 4), "val_top3": round(t3, 4)}

    atk_sp_50, metrics["attack_sp_l2_50"] = _fit(atk_sp, 50.0, "ATK-SP-50")
    atk_sp_100, metrics["attack_sp_l2_100"] = _fit(atk_sp, 100.0, "ATK-SP-100")
    atk_mid_50, metrics["attack_mid_l2_50"] = _fit(atk_mid, 50.0, "ATK-MID-50")
    atk_tp_25, metrics["attack_tp_l2_25"] = _fit(atk_tenpai, 25.0, "ATK-TP-25")
    atk_ea_50, metrics["attack_early_l2_50"] = _fit(atk_early, 50.0, "ATK-EA-50")

    def_mask_arr = np.asarray(PURE_DEFENSE_FEATURE_MASK, dtype=np.float32)
    def_masked = [(X_cand * def_mask_arr, row) for X_cand, row in data["def_discards"]]
    idx_df = rng.permutation(len(def_masked))
    cut_df = int(len(def_masked) * 0.8)
    w_def = fit_pairwise_logistic([def_masked[i] for i in idx_df[:cut_df]], l2=15.0)
    w_def[DEFENSE_TILE_FEATURES.index("ev_rel")] = 0.0
    w_def[DEFENSE_TILE_FEATURES.index("keep_shanten")] = 0.25
    w_def[DEFENSE_TILE_FEATURES.index("genbutsu_all")] = max(float(w_def[DEFENSE_TILE_FEATURES.index("genbutsu_all")]), 5.0)
    w_def[DEFENSE_TILE_FEATURES.index("genbutsu_frac")] = max(float(w_def[DEFENSE_TILE_FEATURES.index("genbutsu_frac")]), 3.0)
    df_t1, df_t3 = eval_discard_ranking([data["def_discards"][i] for i in idx_df[cut_df:]], w_def)
    metrics["defense_pure"] = {"n": len(def_masked), "l2": 15.0, "val_top1": round(df_t1, 4), "val_top3": round(df_t3, 4)}
    def_map = {k: round(float(v), 4) for k, v in zip(DEFENSE_TILE_FEATURES, w_def)}
    print(f"[DEFENSE-PURE  ] l2= 15.0 n={len(def_masked):5d} top1={df_t1:.4f} top3={df_t3:.4f}", flush=True)

    r3a_base_pol = {
        "riichi_prob_thresh": 0.50,
        "pon_prob_thresh": 0.50,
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
    }

    bal_pol = {
        **r3a_base_pol,
        "chase_riichi_prob_thresh": 0.58,
        "fold_prob_thresh": 0.48,
        "mawashi_prob_thresh": 0.26,
        "mawashi_def_blend": 0.55,
        "open_threat_turn": 7.5,
        "open_threat_def_blend": 0.35,
        "honitsu_penalty": 0.35,
    }

    trees_d4_nokan = {**trees_d4fold, "kan_tree": None}

    cands: dict[str, dict[str, Any]] = {
        "v2_r4a": {
            "name": "V2_R4a_d4_balanced",
            "teacher": data["teacher"],
            **trees_d4fold,
            "attack_weights": atk_sp_50,
            "attack_early_weights": atk_ea_50,
            "defense_weights": def_map,
            "policy": dict(bal_pol),
            "metrics": metrics,
        },
        "v2_r4b": {
            "name": "V2_R4b_d4_clean_r3a",
            "teacher": data["teacher"],
            **trees_d3fold,
            "attack_weights": atk_sp_50,
            "attack_early_weights": atk_ea_50,
            "defense_weights": def_map,
            "policy": dict(r3a_base_pol),
            "metrics": metrics,
        },
        "v2_r4c": {
            "name": "V2_R4c_d4_ev_focus",
            "teacher": data["teacher"],
            **trees_d4fold,
            "attack_weights": atk_sp_100,
            "attack_early_weights": atk_ea_50,
            "defense_weights": def_map,
            "policy": {
                **bal_pol,
                "chi_prob_thresh": 0.45,
                "chase_riichi_prob_thresh": 0.60,
                "fold_prob_thresh": 0.50,
                "mawashi_prob_thresh": 0.28,
            },
            "metrics": metrics,
        },
        "v2_r4d": {
            "name": "V2_R4d_s3_d4_nokan",
            "teacher": data["teacher"],
            **trees_d4_nokan,
            "attack_weights": atk_mid_50,
            "attack_tenpai_weights": atk_tp_25,
            "attack_early_weights": atk_ea_50,
            "defense_weights": def_map,
            "policy": dict(bal_pol),
            "metrics": metrics,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, rs in cands.items():
        (out_dir / f"rule_tree_{k}.json").write_text(
            json.dumps(rs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return cands


class SafeTimedRuleTreeEngine(RuleTreeEngine):
    """RuleTreeEngine wrapper that masks illegal Q-values (-1e9) and measures CPU latency.

    Prevents libriichi's `enable_rule_based_agari_guard` from selecting an illegal action
    when overriding an All-Last 4th-place Tsumo (where unmasked 0.0 defaults pick PASS=45).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.total_ms = 0.0

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        t0 = time.perf_counter()
        actions, q_list, m_list, greedy = super().react_batch(obs, masks, invisible_obs)
        self.total_ms += (time.perf_counter() - t0) * 1000.0
        self.calls += len(obs)
        masked_q = [
            [q[i] if m[i] else -1e9 for i in range(len(q))]
            for q, m in zip(q_list, m_list)
        ]
        return actions, masked_q, m_list, greedy


def eval_variant(
    ruleset: dict[str, Any],
    mortal3_onnx: str,
    num_games: int,
    seed_start: int,
    threads: int = 4,
    seed_key: int = 20261208,
) -> dict[str, Any]:
    champ = MortalOnnxEngine(mortal3_onnx, name="mortal_v3", intra_op_num_threads=threads)
    chal = SafeTimedRuleTreeEngine(ruleset, name=ruleset["name"])
    t0 = time.perf_counter()
    rep = run_one_vs_three(
        challenger=chal,
        champion=champ,
        num_games=num_games,
        seed_start=seed_start,
        seed_key=seed_key,
        disable_progress_bar=True,
    )
    dt = time.perf_counter() - t0
    d = rep.to_dict()
    d["elapsed_s"] = round(dt, 1)
    d["rule_calls"] = chal.calls
    d["avg_infer_ms"] = round(chal.total_ms / max(chal.calls, 1), 4)
    print(
        f"\n=== {ruleset['name']} ({num_games}g vs Mortal v3, seed={seed_start}, {dt:.1f}s, "
        f"rule_infer={d['avg_infer_ms']:.3f}ms/step) ===",
        flush=True,
    )
    print(rep.format_summary(), flush=True)
    return d


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-ckpt", default=DEFAULT_TEACHER, help="Teacher .onnx or .pt checkpoint path.")
    p.add_argument("--out-dir", default=str(OUT_DIR), help="Output directory for dataset and rule trees.")
    p.add_argument("--dataset-path", default="", help="Optional explicit dataset pickle path.")
    p.add_argument("--collect", action="store_true", help="Run OneVsThree data collection.")
    p.add_argument("--distill", action="store_true", help="Fit R0/R1/R2 trees and discard weights.")
    p.add_argument("--distill-r3", action="store_true", help="Fit R3 clean-Betaori candidates.")
    p.add_argument("--distill-r4", action="store_true", help="Fit R4 MapleNet-v2 refined candidates.")
    p.add_argument("--eval-rulesets", nargs="*", default=[], help="Evaluate explicit ruleset JSON paths.")
    p.add_argument("--eval-games", type=int, default=40, help="Games for --eval-rulesets.")
    p.add_argument("--eval-seed-start", type=int, default=20000, help="Seed start for --eval-rulesets.")
    p.add_argument("--eval-out-json", default="", help="Output JSON for --eval-rulesets.")
    p.add_argument("--eval-dev", type=int, default=0, help="Run dev ablation games vs Mortal v3.")
    p.add_argument("--seeds-m4", type=int, default=40, help="Seeds vs Mortal v4 (x4 games).")
    p.add_argument("--seeds-self", type=int, default=25, help="Self-play seeds (x4 games).")
    p.add_argument("--max-discard-samples", type=int, default=120000)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    if args.eval_rulesets:
        results = {}
        for rp in args.eval_rulesets:
            rs = json.loads(Path(rp).read_text(encoding="utf-8"))
            name = rs.get("name", Path(rp).stem)
            results[name] = eval_variant(
                rs, DEFAULT_MORTAL3, args.eval_games, seed_start=args.eval_seed_start, threads=args.threads
            )
        if args.eval_out_json:
            op = Path(args.eval_out_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[SAVED] {op}", flush=True)
        return 0

    out_dir = Path(args.out_dir)
    ds_path = Path(args.dataset_path) if args.dataset_path else (out_dir / "dataset_v2.pkl")

    if args.collect or not ds_path.exists():
        data = collect_dataset(
            args.teacher_ckpt,
            DEFAULT_MORTAL4,
            seeds_vs_m4=args.seeds_m4,
            seeds_self=args.seeds_self,
            threads=args.threads,
            dataset_path=ds_path,
            max_discard_samples=args.max_discard_samples,
        )
    else:
        with ds_path.open("rb") as fh:
            data = pickle.load(fh)
        print(f"[LOAD] Loaded cached dataset from {ds_path} (games={data['games_collected']})", flush=True)

    if args.distill_r4:
        cands = distill_r4_candidates(data, out_dir=out_dir)
        if args.eval_dev > 0:
            ablation = {}
            for k, rs in cands.items():
                ablation[k] = eval_variant(rs, DEFAULT_MORTAL3, args.eval_dev, seed_start=20000, threads=args.threads)
            (out_dir / f"r4_dev_{args.eval_dev}g.json").write_text(
                json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return 0

    if args.distill_r3:
        cands = distill_r3_candidates(data, out_dir=out_dir)
        if args.eval_dev > 0:
            ablation = {}
            for k, rs in cands.items():
                ablation[k] = eval_variant(rs, DEFAULT_MORTAL3, args.eval_dev, seed_start=20000, threads=args.threads)
            (out_dir / f"r3_dev_{args.eval_dev}g.json").write_text(
                json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return 0

    res = distill_rulesets(data, out_dir=out_dir) if args.distill else {
        k: json.loads((out_dir / f"rule_tree_{k}.json").read_text(encoding="utf-8"))
        for k in ("r0", "r1", "r2")
    }

    if args.eval_dev > 0:
        ablation = {}
        for k in ("r0", "r1", "r2"):
            ablation[k] = eval_variant(res[k], DEFAULT_MORTAL3, args.eval_dev, seed_start=20000, threads=args.threads)
        (out_dir / f"ablation_{args.eval_dev}g.json").write_text(
            json.dumps(ablation, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
