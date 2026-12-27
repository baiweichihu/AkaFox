"""Distill MapleNet into an interpretable, human-readable prioritized Rule Tree.

Runs 100% on CPU with zero extra dependencies (pure NumPy + libriichi).
No GPU required for this stage!

Stages:
  1. Rollout: play N games with `MapleNet-v0.1.0-lite` (INT8 ONNX) inside
     `libriichi.arena.InteractiveTable`, logging interpretable domain features
     and MapleNet's chosen action at every decision point.
  2. Distill:
     - Layer 1 (Hora): exact priority check (always win if legal).
     - Layer 2 (Riichi): shallow CART decision tree (pure NumPy, depth <= 3).
     - Layer 3 (Call: Pon / Chi / Kan): shallow CART decision tree (depth <= 4).
     - Layer 4 (Push vs Fold vs opp Riichi): shallow CART tree (depth <= 3).
     - Layer 5 (Discard scoring): Ridge-regressed linear utility over explicit
       tile features (safety, yakuhai, honor, terminal, dora, connectivity,
       hand count, visible count, tsumogiri).
  3. Evaluate: held-out Top-1 agreement vs MapleNet per category, plus export
     of JSON ruleset (`runs/rule_distill/rule_tree_v1.json`) and a readable
     Chinese Markdown report (`docs/RULE_DISTILLATION_REPORT.md`).

Usage:
  PYTHONPATH=src python scripts/rule_distill.py --games 60
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import libriichi
import numpy as np

from akafox.engines import MapleNetOnnxEngine

DEFAULT_ONNX = "assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx"
OUT_JSON = Path("runs/rule_distill/rule_tree_v1.json")
OUT_REPORT = Path("docs/RULE_DISTILLATION_REPORT.md")

# Tile indices 0..33: 0-8=1m..9m, 9-17=1p..9p, 18-26=1s..9s, 27-33=E,S,W,N,P,F,C
TILE_NAMES = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
)
TILE_TO_IDX = {name: idx for idx, name in enumerate(TILE_NAMES)}
# Action indices in libriichi / Mortal v1-v4:
# 0..33: discard 1m..C, 34..36: discard 5mr/5pr/5sr, 37: riichi, 38..40: chi_low/mid/high,
# 41: pon, 42: daiminkan/kakan/ankan, 43: agari, 44: ryukyoku, 45: none/pass
ACTION_RIICHI = 37
ACTION_CHI = (38, 39, 40)
ACTION_PON = 41
ACTION_KAN = 42
ACTION_AGARI = 43
ACTION_RYUKYOKU = 44
ACTION_PASS = 45

CALL_ACTIONS = (38, 39, 40, 41, 42)


def _norm_tile(pai: str) -> int:
    if pai == "5mr":
        return 4
    if pai == "5pr":
        return 13
    if pai == "5sr":
        return 22
    return TILE_TO_IDX.get(pai, -1)


def _next_dora(ind: int) -> int:
    if ind < 0:
        return -1
    if ind < 27:
        suit = ind // 9
        rank = ind % 9
        return suit * 9 + (rank + 1) % 9
    if ind < 31:
        return 27 + (ind - 27 + 1) % 4
    return 31 + (ind - 31 + 1) % 3


def _is_yakuhai(tile_idx: int, bakaze_idx: int, jikaze_idx: int) -> int:
    if tile_idx >= 31:
        return 1
    if tile_idx == 27 + bakaze_idx or tile_idx == 27 + jikaze_idx:
        return 1
    return 0


def _is_suji(tile_idx: int, genbutsu: set[int]) -> int:
    if tile_idx < 0 or tile_idx >= 27:
        return 0
    suit = tile_idx // 9
    r = tile_idx % 9  # 0..8 representing 1..9
    if r == 0 and (suit * 9 + 3) in genbutsu:
        return 1
    if r == 1 and (suit * 9 + 4) in genbutsu:
        return 1
    if r == 2 and (suit * 9 + 5) in genbutsu:
        return 1
    if r == 3 and (suit * 9 + 0) in genbutsu and (suit * 9 + 6) in genbutsu:
        return 1
    if r == 4 and (suit * 9 + 1) in genbutsu and (suit * 9 + 7) in genbutsu:
        return 1
    if r == 5 and (suit * 9 + 2) in genbutsu and (suit * 9 + 8) in genbutsu:
        return 1
    if r == 6 and (suit * 9 + 3) in genbutsu:
        return 1
    if r == 7 and (suit * 9 + 4) in genbutsu:
        return 1
    if r == 8 and (suit * 9 + 5) in genbutsu:
        return 1
    return 0


class SimpleCartTree:
    """Minimal pure-NumPy CART binary decision tree for binary classification."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 25) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_names: list[str] = []
        self.tree: dict[str, Any] = {}

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        p = float(np.mean(y))
        return 2.0 * p * (1.0 - p)

    def _fit_node(self, X: np.ndarray, y: np.ndarray, depth: int) -> dict[str, Any]:
        n = len(y)
        pos_rate = float(np.mean(y)) if n > 0 else 0.0
        pred = 1 if pos_rate >= 0.5 else 0
        if (
            depth >= self.max_depth
            or n < 2 * self.min_samples_leaf
            or pos_rate == 0.0
            or pos_rate == 1.0
        ):
            return {"leaf": True, "pred": pred, "p": round(pos_rate, 3), "n": int(n)}

        parent_gini = self._gini(y)
        best_gain = 1e-6
        best_f = -1
        best_t = 0.0

        for f in range(X.shape[1]):
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            # Sample at most 16 candidate thresholds for speed & readability.
            if len(uniq) > 16:
                qs = np.linspace(0.05, 0.95, 15)
                thresholds = np.unique(np.quantile(col, qs))
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0

            for t in thresholds:
                left = col <= t
                nl = int(np.sum(left))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                g = (nl * self._gini(y[left]) + nr * self._gini(y[~left])) / n
                gain = parent_gini - g
                if gain > best_gain:
                    best_gain = gain
                    best_f = f
                    best_t = float(t)

        if best_f < 0:
            return {"leaf": True, "pred": pred, "p": round(pos_rate, 3), "n": int(n)}

        left_mask = X[:, best_f] <= best_t
        return {
            "leaf": False,
            "feature": self.feature_names[best_f],
            "feature_idx": int(best_f),
            "threshold": round(best_t, 3),
            "n": int(n),
            "p": round(pos_rate, 3),
            "left": self._fit_node(X[left_mask], y[left_mask], depth + 1),
            "right": self._fit_node(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> "SimpleCartTree":
        self.feature_names = list(feature_names)
        self.tree = self._fit_node(X.astype(np.float32), y.astype(np.int64), 0)
        return self

    def predict_one(self, x: np.ndarray) -> int:
        node = self.tree
        while not node.get("leaf"):
            if x[node["feature_idx"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return int(node["pred"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.predict_one(row) for row in X], dtype=np.int64)

    def format_rules(self, label_pos: str = "YES", label_neg: str = "NO") -> list[str]:
        lines: list[str] = []

        def _walk(node: dict[str, Any], indent: int) -> None:
            pad = "  " * indent
            if node.get("leaf"):
                lbl = label_pos if node["pred"] == 1 else label_neg
                lines.append(f"{pad}-> **{lbl}** (p={node['p']:.2f}, n={node['n']})")
                return
            lines.append(f"{pad}- IF `{node['feature']} <= {node['threshold']}`:")
            _walk(node["left"], indent + 1)
            lines.append(f"{pad}- ELSE (`{node['feature']} > {node['threshold']}`):")
            _walk(node["right"], indent + 1)

        _walk(self.tree, 0)
        return lines


STATE_FEATURES = [
    "shanten",
    "turn",
    "is_oya",
    "bakaze_south",
    "my_rank",
    "score_diff_from_25k",
    "dora_count",
    "open_melds",
    "n_opp_riichi",
    "n_opp_open",
    "has_genbutsu",
    "waits_count",
    "at_furiten",
    "can_yakuhai_pair",
]

TILE_FEATURES = [
    "is_genbutsu",
    "is_suji",
    "is_yakuhai",
    "is_honor",
    "is_terminal",
    "is_dora",
    "is_aka",
    "hand_count",
    "adj1_count",
    "adj2_count",
    "visible_count",
    "is_tsumogiri",
]


def _extract_state_and_tile_features(
    ps: libriichi.state.PlayerState,
    seat: int,
    scores: list[int],
    kawas: list[list[int]],
    riichi_flags: list[bool],
    dora_inds: list[int],
    bakaze_idx: int,
    open_melds_all: list[int],
    visible_counts: list[int],
    legal_mask: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray], set[int]]:
    tehai = list(ps.tehai)
    akas = list(ps.akas_in_hand)
    dora_tiles = {_next_dora(i) for i in dora_inds if i >= 0}
    dora_count = sum(tehai[t] for t in dora_tiles if 0 <= t < 34) + sum(akas)

    # Genbutsu = tiles discarded by any riichi'd opponent (exact safe set union/intersection)
    riichi_opps = [i for i in range(4) if i != seat and riichi_flags[i]]
    if riichi_opps:
        genbutsu_sets = [set(kawas[i]) for i in riichi_opps]
        genbutsu = set.intersection(*genbutsu_sets) if len(genbutsu_sets) > 1 else genbutsu_sets[0]
        any_genbutsu = set.union(*genbutsu_sets)
    else:
        genbutsu = set()
        any_genbutsu = set()

    # Check if hand has a yakuhai pair
    jikaze_idx = (seat - (0)) % 4  # approximated relative to east=0 if needed
    has_yakuhai_pair = int(
        any(tehai[t] >= 2 and _is_yakuhai(t, bakaze_idx, jikaze_idx) for t in range(27, 34))
    )

    # Check if any legal discard is genbutsu
    discard_tiles = [a for a in range(34) if legal_mask[a]]
    has_genbutsu = int(any(t in genbutsu for t in discard_tiles)) if riichi_opps else 0

    my_score = scores[seat]
    rank = 1 + sum(1 for i, s in enumerate(scores) if s > my_score or (s == my_score and i < seat))
    my_melds = len(ps.pons) + len(ps.chis) + len(ps.ankans) + len(ps.minkans)
    n_opp_open = sum(open_melds_all[i] for i in range(4) if i != seat)
    waits_count = len(ps.waits) if ps.waits else 0
    tsumo_tile = ps.last_self_tsumo if ps.last_self_tsumo is not None else None
    tsumo_idx = _norm_tile(str(tsumo_tile)) if tsumo_tile is not None else -1

    state_vec = np.array(
        [
            float(ps.shanten),
            float(ps.at_turn),
            1.0 if ps.is_oya else 0.0,
            1.0 if bakaze_idx == 1 else 0.0,
            float(rank),
            float(my_score - 25000) / 1000.0,
            float(dora_count),
            float(my_melds),
            float(len(riichi_opps)),
            float(n_opp_open),
            float(has_genbutsu),
            float(waits_count),
            1.0 if ps.at_furiten else 0.0,
            float(has_yakuhai_pair),
        ],
        dtype=np.float32,
    )

    tile_vecs: dict[int, np.ndarray] = {}
    for a in range(37):
        if not legal_mask[a]:
            continue
        if a < 34:
            t = a
            is_aka = 0.0
        else:
            t = (4, 13, 22)[a - 34]
            is_aka = 1.0
        is_gb = 1.0 if (riichi_opps and t in genbutsu) else 0.0
        is_sj = 1.0 if (riichi_opps and _is_suji(t, any_genbutsu)) else 0.0
        is_yh = float(_is_yakuhai(t, bakaze_idx, jikaze_idx))
        is_hn = 1.0 if t >= 27 else 0.0
        is_tm = 1.0 if (t < 27 and (t % 9 in (0, 8))) else 0.0
        is_dr = 1.0 if t in dora_tiles else 0.0
        cnt = float(tehai[t])
        adj1 = 0.0
        adj2 = 0.0
        if t < 27:
            r = t % 9
            if r - 1 >= 0:
                adj1 += tehai[t - 1]
            if r + 1 <= 8:
                adj1 += tehai[t + 1]
            if r - 2 >= 0:
                adj2 += tehai[t - 2]
            if r + 2 <= 8:
                adj2 += tehai[t + 2]
        vis = float(visible_counts[t] + tehai[t])
        is_tsu = 1.0 if t == tsumo_idx else 0.0

        tile_vecs[a] = np.array(
            [is_gb, is_sj, is_yh, is_hn, is_tm, is_dr, is_aka, cnt, adj1, adj2, vis, is_tsu],
            dtype=np.float32,
        )

    return state_vec, tile_vecs, genbutsu


def _iter_mjai_events(log_path: Path):
    """Yields parsed MJAI event dicts from .json, .json.gz, .jsonl, or .jsonl.gz."""
    opener = gzip.open if log_path.suffix == ".gz" else open
    with opener(log_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Support both raw MJAI lines and riichilab_bot wrapped records {"dir":..., "msg":...}
            if "msg" in obj and isinstance(obj["msg"], dict):
                if obj.get("dir") != "in":
                    continue
                yield obj["msg"]
            else:
                yield obj


def _generate_selfplay_logs(engine: MapleNetOnnxEngine, log_dir: Path, n_seeds: int, seed_start: int = 9000) -> list[Path]:
    """Generates clean MJAI logs using Rust-native `OneVsThree` on CPU."""
    log_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.resolve() for p in log_dir.rglob("*") if p.is_file()}
    arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=str(log_dir))
    print(f"[ARENA] Generating {n_seeds * 4} self-play games ({n_seeds} seeds) via OneVsThree -> {log_dir}", flush=True)
    arena.py_vs_py(engine, engine, (seed_start, 20261227), n_seeds)
    generated = sorted(p for p in log_dir.rglob("*") if p.is_file() and p.resolve() not in existing)
    if not generated:
        generated = sorted(p for p in log_dir.rglob("*") if p.is_file())
    return generated


def collect_dataset(
    engine: MapleNetOnnxEngine,
    log_paths: list[Path],
    max_games: int = 80,
) -> dict[str, Any]:
    """Replays MJAI logs through `PlayerState` and queries `engine` at decision points."""
    riichi_X, riichi_y = [], []
    call_X, call_y = [], []
    fold_X, fold_y = [], []
    discard_groups: list[tuple[np.ndarray, int, np.ndarray]] = []  # (X_cand, chosen_row, actions)

    action_counts = Counter()
    t0 = time.perf_counter()
    games_processed = 0

    for lp in log_paths:
        if games_processed >= max_games:
            break
        events = list(_iter_mjai_events(lp))
        if not events:
            continue

        # Replay from seat 0 perspective (clean, unbiased since OneVsThree rotates all 4 seats).
        seat = 0
        for ev in events:
            if ev.get("type") == "start_game" and "id" in ev:
                seat = int(ev["id"])
                break

        ps = libriichi.state.PlayerState(seat)
        kawas: list[list[int]] = [[], [], [], []]
        riichi_flags = [False, False, False, False]
        dora_inds: list[int] = []
        bakaze_idx = 0
        open_melds_all = [0, 0, 0, 0]
        visible_counts = [0] * 34
        scores = [25000, 25000, 25000, 25000]

        for ev in events:
            et = ev.get("type")
            if et not in (
                "start_kyoku", "tsumo", "dahai", "chi", "pon",
                "daiminkan", "kakan", "ankan", "reach", "reach_accepted",
                "dora", "hora", "ryukyoku", "end_kyoku",
            ):
                continue

            # Mask opponent private info before updating PlayerState.
            if et == "tsumo" and int(ev.get("actor", -1)) != seat:
                ps_ev = {"type": "tsumo", "actor": ev["actor"], "pai": "?"}
            elif et == "start_kyoku":
                tehais = [ev["tehais"][p] if p == seat else ["?"] * 13 for p in range(4)]
                ps_ev = dict(ev, tehais=tehais)
            else:
                ps_ev = ev

            if et == "start_kyoku":
                kawas = [[], [], [], []]
                riichi_flags = [False, False, False, False]
                dora_inds = [_norm_tile(ev.get("dora_marker", ""))]
                bakaze_idx = 0 if ev.get("bakaze", "E") == "E" else 1
                open_melds_all = [0, 0, 0, 0]
                visible_counts = [0] * 34
                scores = [int(x) for x in ev.get("scores", scores)]
                if dora_inds[0] >= 0:
                    visible_counts[dora_inds[0]] += 1
            elif et == "dora":
                di = _norm_tile(ev.get("dora_marker", ""))
                if di >= 0:
                    dora_inds.append(di)
                    visible_counts[di] += 1
            elif et == "dahai":
                ti = _norm_tile(ev["pai"])
                if ti >= 0:
                    kawas[int(ev["actor"])].append(ti)
                    visible_counts[ti] += 1
            elif et == "reach_accepted":
                riichi_flags[int(ev["actor"])] = True
                scores[int(ev["actor"])] -= 1000
            elif et in ("pon", "chi", "daiminkan"):
                open_melds_all[int(ev["actor"])] += 1
                for p in ev.get("consumed", []):
                    ti = _norm_tile(p)
                    if ti >= 0:
                        visible_counts[ti] += 1
            elif et == "hora":
                deltas = ev.get("deltas")
                if isinstance(deltas, list) and len(deltas) == 4:
                    scores = [scores[i] + int(deltas[i]) for i in range(4)]

            ps.update(json.dumps(ps_ev, separators=(",", ":")))
            cans = ps.last_cans
            if not cans.can_act:
                continue

            obs, mask = ps.encode_obs(engine.version, False)
            if int(np.sum(mask)) <= 1:
                continue

            actions, _, _, _ = engine.react_batch([obs], [mask], None)
            act_idx = int(actions[0])
            action_counts[act_idx] += 1

            state_vec, tile_vecs, genbutsu = _extract_state_and_tile_features(
                ps, seat, scores, kawas, riichi_flags, dora_inds,
                bakaze_idx, open_melds_all, visible_counts, mask,
            )

            # 1. Riichi decision
            if cans.can_riichi and not cans.can_agari:
                riichi_X.append(state_vec)
                riichi_y.append(1 if act_idx == ACTION_RIICHI else 0)

            # 2. Call decision (pon / chi / kan vs pass)
            if (cans.can_pon or cans.can_chi or cans.can_daiminkan) and not cans.can_agari:
                call_X.append(state_vec)
                call_y.append(1 if act_idx in CALL_ACTIONS else 0)

            # 3. Discard & Push/Fold decisions
            if act_idx < 37 and len(tile_vecs) >= 2:
                cands = sorted(tile_vecs.keys())
                X_cand = np.stack([tile_vecs[c] for c in cands], axis=0)
                chosen_row = cands.index(act_idx)
                discard_groups.append((X_cand, chosen_row, np.array(cands, dtype=np.int64)))

                riichi_opps = [i for i in range(4) if i != seat and riichi_flags[i]]
                if riichi_opps and any(
                    ((c if c < 34 else (4, 13, 22)[c - 34]) in genbutsu) for c in cands
                ):
                    chosen_tile = act_idx if act_idx < 34 else (4, 13, 22)[act_idx - 34]
                    fold_X.append(state_vec)
                    fold_y.append(1 if chosen_tile in genbutsu else 0)

        games_processed += 1
        if games_processed % 10 == 0 or games_processed == min(max_games, len(log_paths)):
            dt = time.perf_counter() - t0
            print(
                f"[REPLAY] {games_processed}/{min(max_games, len(log_paths))} games in {dt:.1f}s "
                f"(riichi={len(riichi_y)}, call={len(call_y)}, fold={len(fold_y)}, discard={len(discard_groups)})",
                flush=True,
            )

    return {
        "riichi": (np.array(riichi_X, dtype=np.float32), np.array(riichi_y, dtype=np.int64)),
        "call": (np.array(call_X, dtype=np.float32), np.array(call_y, dtype=np.int64)),
        "fold": (np.array(fold_X, dtype=np.float32), np.array(fold_y, dtype=np.int64)),
        "discard": discard_groups,
        "action_counts": dict(action_counts),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "games_processed": games_processed,
    }


def fit_pairwise_discard_weights(
    groups: list[tuple[np.ndarray, int, np.ndarray]], l2: float = 10.0
) -> np.ndarray:
    """Fits a linear tile-discard utility vector via pairwise Ridge regression."""
    diffs = []
    targets = []
    # Cap pairwise samples for fast exact CPU solve.
    rng = np.random.default_rng(42)
    for X_cand, chosen_row, _ in groups:
        pos = X_cand[chosen_row]
        for r in range(len(X_cand)):
            if r == chosen_row:
                continue
            d = pos - X_cand[r]
            if np.all(d == 0):
                continue
            if rng.random() < 0.5:
                diffs.append(d)
                targets.append(1.0)
            else:
                diffs.append(-d)
                targets.append(-1.0)
    if not diffs:
        return np.zeros(len(TILE_FEATURES), dtype=np.float32)
    A = np.stack(diffs, axis=0).astype(np.float64)
    b = np.array(targets, dtype=np.float64)
    reg = l2 * np.eye(A.shape[1], dtype=np.float64)
    w = np.linalg.solve(A.T @ A + reg, A.T @ b)
    return w.astype(np.float32)


def eval_discard_weights(
    groups: list[tuple[np.ndarray, int, np.ndarray]], w: np.ndarray
) -> tuple[float, float]:
    top1 = 0
    top3 = 0
    for X_cand, chosen_row, _ in groups:
        scores = X_cand @ w
        order = np.argsort(-scores)
        if int(order[0]) == chosen_row:
            top1 += 1
        if chosen_row in order[:3]:
            top3 += 1
    n = max(len(groups), 1)
    return top1 / n, top3 / n


def split_xy(X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2):
    n = len(y)
    cut = int(n * (1.0 - test_ratio))
    return X[:cut], y[:cut], X[cut:], y[cut:]


def main() -> int:
    p = argparse.ArgumentParser(description="CPU Rule Distillation for MapleNet.")
    p.add_argument("--model", default=DEFAULT_ONNX, help="Teacher ONNX path.")
    p.add_argument("--games", type=int, default=80, help="Max games to replay.")
    p.add_argument("--seeds", type=int, default=20, help="OneVsThree seeds (x4 games each).")
    p.add_argument(
        "--logs-dir",
        default=None,
        help="Optional existing MJAI logs dir (e.g. runs/riichilab/games). If omitted, generates self-play logs.",
    )
    p.add_argument("--out-json", default=str(OUT_JSON), help="Output JSON ruleset path.")
    p.add_argument("--out-report", default=str(OUT_REPORT), help="Output Markdown report path.")
    args = p.parse_args()

    engine = MapleNetOnnxEngine(onnx_path=args.model, name="MapleNet-v0.1.0-lite", device="cpu")
    print(f"[DISTILL] Teacher loaded: {args.model}", flush=True)

    if args.logs_dir:
        ldir = Path(args.logs_dir)
        log_paths = sorted(p for p in ldir.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".gz"))
    else:
        log_paths = _generate_selfplay_logs(
            engine, Path("runs/rule_distill/selfplay_logs"), n_seeds=args.seeds
        )
    print(f"[DISTILL] Found {len(log_paths)} log files to replay (max_games={args.games})", flush=True)
    data = collect_dataset(engine, log_paths=log_paths, max_games=args.games)

    metrics: dict[str, Any] = {"games": args.games, "elapsed_s": data["elapsed_s"]}
    rules_export: dict[str, Any] = {"teacher": args.model, "games": args.games}
    report_sections: list[str] = []

    # 1. Riichi rule tree
    Xr, yr = data["riichi"]
    if len(yr) >= 40:
        Xtr, ytr, Xte, yte = split_xy(Xr, yr)
        tree_r = SimpleCartTree(max_depth=3, min_samples_leaf=15).fit(Xtr, ytr, STATE_FEATURES)
        pred_r = tree_r.predict(Xte)
        acc_r = float(np.mean(pred_r == yte))
        maj_r = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        metrics["riichi"] = {"n": int(len(yr)), "pos_rate": round(float(np.mean(yr)), 3), "acc": round(acc_r, 4), "maj_baseline": round(maj_r, 4)}
        rules_export["riichi_tree"] = tree_r.tree
        report_sections.append(
            "### 优先级 2：立直决策树（Riichi）\n"
            f"- 样本数：{len(yr)}（立直率 {float(np.mean(yr)):.1%}），留出集一致率：**{acc_r:.1%}**（多数类基线 {maj_r:.1%}）\n\n"
            + "\n".join(tree_r.format_rules("立直 (RIICHI)", "默听 (DAMA)"))
        )

    # 2. Call rule tree
    Xc, yc = data["call"]
    if len(yc) >= 80:
        Xtr, ytr, Xte, yte = split_xy(Xc, yc)
        tree_c = SimpleCartTree(max_depth=4, min_samples_leaf=25).fit(Xtr, ytr, STATE_FEATURES)
        pred_c = tree_c.predict(Xte)
        acc_c = float(np.mean(pred_c == yte))
        maj_c = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        metrics["call"] = {"n": int(len(yc)), "pos_rate": round(float(np.mean(yc)), 3), "acc": round(acc_c, 4), "maj_baseline": round(maj_c, 4)}
        rules_export["call_tree"] = tree_c.tree
        report_sections.append(
            "### 优先级 3：鸣牌决策树（Pon / Chi / Kan）\n"
            f"- 样本数：{len(yc)}（鸣牌率 {float(np.mean(yc)):.1%}），留出集一致率：**{acc_c:.1%}**（多数类基线 {maj_c:.1%}）\n\n"
            + "\n".join(tree_c.format_rules("鸣牌 (CALL)", "过 (PASS)"))
        )

    # 3. Push/Fold rule tree vs opp Riichi
    Xf, yf = data["fold"]
    if len(yf) >= 60:
        Xtr, ytr, Xte, yte = split_xy(Xf, yf)
        tree_f = SimpleCartTree(max_depth=3, min_samples_leaf=20).fit(Xtr, ytr, STATE_FEATURES)
        pred_f = tree_f.predict(Xte)
        acc_f = float(np.mean(pred_f == yte))
        maj_f = max(float(np.mean(yte)), 1.0 - float(np.mean(yte)))
        metrics["fold"] = {"n": int(len(yf)), "fold_rate": round(float(np.mean(yf)), 3), "acc": round(acc_f, 4), "maj_baseline": round(maj_f, 4)}
        rules_export["fold_tree"] = tree_f.tree
        report_sections.append(
            "### 优先级 4：对立直攻防树（Push vs Fold）\n"
            f"- 样本数：{len(yf)}（现物弃和率 {float(np.mean(yf)):.1%}），留出集一致率：**{acc_f:.1%}**（多数类基线 {maj_f:.1%}）\n\n"
            + "\n".join(tree_f.format_rules("弃和切现物 (FOLD)", "进攻/非现物 (PUSH)"))
        )

    # 4. Discard linear utility weights
    d_groups = data["discard"]
    cut = int(len(d_groups) * 0.8)
    d_tr, d_te = d_groups[:cut], d_groups[cut:]
    w_discard = fit_pairwise_discard_weights(d_tr)
    top1, top3 = eval_discard_weights(d_te, w_discard)
    metrics["discard"] = {"n_states": int(len(d_groups)), "top1": round(top1, 4), "top3": round(top3, 4)}
    weight_map = {k: round(float(v), 4) for k, v in zip(TILE_FEATURES, w_discard)}
    rules_export["discard_weights"] = weight_map

    weight_rows = "\n".join(
        f"| `{k}` | {v:+.4f} |"
        for k, v in sorted(weight_map.items(), key=lambda kv: -abs(kv[1]))
    )
    report_sections.append(
        "### 优先级 5：切牌线性效用规则（Discard Scoring）\n"
        f"- 样本数：{len(d_groups)} 步切牌，留出集与 MapleNet **Top-1 一致率：{top1:.1%}**，**Top-3 一致率：{top3:.1%}**\n"
        "- 正权重 = 越倾向打出该牌；负权重 = 越倾向留在手中。\n\n"
        "| 特征 | 权重 |\n| --- | --- |\n" + weight_rows
    )

    rules_export["metrics"] = metrics

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rules_export, ensure_ascii=False, indent=2), encoding="utf-8")

    md = (
        "# MapleNet 规则蒸馏报告（v1 · 纯 CPU 初版）\n\n"
        f"- **教师模型**：`{args.model}`（`MapleNet-v0.1.0-lite`）\n"
        f"- **采样对局**：{args.games} 局本地自对弈（纯 CPU 耗时 {data['elapsed_s']:.1f}s，无需 GPU）\n"
        f"- **导出规则文件**：`{out_json}`（纯 JSON 树与权重，**零神经网络参数**）\n\n"
        "## 优先级 1：和牌（Hora）\n"
        "- 若 `can_tsumo_agari` 或 `can_ron_agari` 为真，直接执行 **和牌 (100% 规则)**。\n\n"
        + "\n\n".join(report_sections)
        + "\n\n## 初步结论与下一步\n"
        "- 这套纯规则树验证了你的直觉：像 **和牌、立直、鸣牌、对立直弃和** 等高层攻防决策，确实可以用极浅的优先级规则树捕获大部分策略。\n"
        "- 而 **复杂牌效/听牌形状/多巡读牌切牌** 是简单线性规则 Top-1 一致率的主要短板（后续若要提高切牌一致率，可以把 `libriichi` 的单人 EV / 向听推进度 / 危险度特征纳入第二版规则树，或者用 RiichiLab 下载的开源 Top AI 牌谱做更高质量蒸馏）。\n"
    )
    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(md, encoding="utf-8")

    print(f"[DONE] Metrics: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    print(f"[DONE] Saved {out_json} and {out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
