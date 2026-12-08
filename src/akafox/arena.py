"""1v3 Duplicate Arena evaluator with seed-clustered 95% CI and libriichi.stat metrics."""

from __future__ import annotations

import gzip
import math
import re
import secrets
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import libriichi
import numpy as np

from .features import TENHOU_PT

_LOG_RE = re.compile(r"^(\d+)_(\d+)_([abcd])\.json\.gz$")


@dataclass
class ArenaReport:
    challenger_name: str
    champion_name: str
    num_seeds: int
    num_games: int
    rankings: list[int]
    avg_rank: float
    avg_rank_ci95: float
    avg_pt: float
    avg_pt_ci95: float
    win_rate: float
    deal_in_rate: float
    riichi_rate: float
    call_rate: float
    tobi_rate: float
    rounds: int
    elapsed_sec: float
    games_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        return (
            f"[{self.challenger_name} vs {self.champion_name}] "
            f"{self.num_games} games ({self.num_seeds} dup-seeds) in {self.elapsed_sec:.1f}s "
            f"({self.games_per_sec:.2f} games/s)\n"
            f"  Rankings [1st,2nd,3rd,4th]: {self.rankings}\n"
            f"  Avg Rank: {self.avg_rank:.4f} ± {self.avg_rank_ci95:.4f} (95% CI)\n"
            f"  Avg Pt  : {self.avg_pt:+.2f} ± {self.avg_pt_ci95:.2f} (95% CI)\n"
            f"  Win={self.win_rate:.4f} | Deal-in={self.deal_in_rate:.4f} | "
            f"Riichi={self.riichi_rate:.4f} | Call={self.call_rate:.4f} | Tobi={self.tobi_rate:.4f}"
        )


def _compute_seed_clustered_ci(
    log_dir: Path,
    challenger_name: str,
    pt_table: tuple[float, float, float, float] = TENHOU_PT,
) -> tuple[float, float, float, float, Any]:
    """Computes Stat plus seed-clustered 95% CI across 4-game duplicate sets."""
    stat_total = libriichi.stat.Stat.from_dir(str(log_dir), player_name=challenger_name, disable_progress_bar=True)

    # Group logs by (seed, key) to get exact 4-game cluster averages
    by_seed: dict[tuple[str, str], list[Path]] = {}
    for p in log_dir.glob("*.json.gz"):
        m = _LOG_RE.match(p.name)
        if m:
            by_seed.setdefault((m.group(1), m.group(2)), []).append(p)

    seed_ranks: list[float] = []
    seed_pts: list[float] = []
    split_to_pid = {"a": 0, "b": 1, "c": 2, "d": 3}

    for _, paths in sorted(by_seed.items()):
        cluster_ranks = []
        cluster_pts = []
        for p in paths:
            m = _LOG_RE.match(p.name)
            assert m is not None
            pid = split_to_pid[m.group(3)]
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                raw = fh.read()
            st = libriichi.stat.Stat.from_log(raw, pid)
            r_counts = np.array([st.rank_1, st.rank_2, st.rank_3, st.rank_4], dtype=np.float64)
            if r_counts.sum() > 0:
                cluster_ranks.append(float((r_counts * np.array([1.0, 2.0, 3.0, 4.0])).sum()))
                cluster_pts.append(float((r_counts * np.array(pt_table)).sum()))
        if cluster_ranks:
            seed_ranks.append(float(np.mean(cluster_ranks)))
            seed_pts.append(float(np.mean(cluster_pts)))

    if len(seed_ranks) > 1:
        rank_se = float(np.std(seed_ranks, ddof=1) / math.sqrt(len(seed_ranks)))
        pt_se = float(np.std(seed_pts, ddof=1) / math.sqrt(len(seed_pts)))
        avg_rank = float(np.mean(seed_ranks))
        avg_pt = float(np.mean(seed_pts))
        rank_ci95 = 1.96 * rank_se
        pt_ci95 = 1.96 * pt_se
    else:
        r = np.array([stat_total.rank_1, stat_total.rank_2, stat_total.rank_3, stat_total.rank_4], dtype=np.float64)
        n = max(float(r.sum()), 1.0)
        avg_rank = float((r * np.array([1.0, 2.0, 3.0, 4.0])).sum() / n)
        avg_pt = float((r * np.array(pt_table)).sum() / n)
        rank_ci95 = 0.0
        pt_ci95 = 0.0

    return avg_rank, rank_ci95, avg_pt, pt_ci95, stat_total


def run_one_vs_three(
    challenger: Any,
    champion: Any,
    num_games: int = 20,
    seed_start: int = 10000,
    seed_key: int | None = None,
    log_dir: str | Path | None = None,
    disable_progress_bar: bool = True,
    keep_logs: bool = False,
) -> ArenaReport:
    """Runs 1v3 Duplicate Arena via libriichi.arena.OneVsThree.

    num_games is rounded up to a multiple of 4 (1 duplicate seed = 4 hanchans).
    """
    if challenger.name == champion.name:
        raise ValueError(f"challenger.name and champion.name must differ (both are '{challenger.name}')")

    num_seeds = max(1, (num_games + 3) // 4)
    actual_games = num_seeds * 4
    if seed_key is None:
        seed_key = secrets.randbits(64)

    cleanup_tmp = False
    if log_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="riichi_arena_"))
        log_path = tmp_dir
        cleanup_tmp = not keep_logs
    else:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        arena = libriichi.arena.OneVsThree(
            disable_progress_bar=disable_progress_bar,
            log_dir=str(log_path),
        )
        rankings = list(
            arena.py_vs_py(
                challenger=challenger,
                champion=champion,
                seed_start=(int(seed_start), int(seed_key)),
                seed_count=int(num_seeds),
            )
        )
        elapsed = time.perf_counter() - t0
        avg_rank, rank_ci95, avg_pt, pt_ci95, st = _compute_seed_clustered_ci(log_path, challenger.name)
    finally:
        if cleanup_tmp:
            shutil.rmtree(log_path, ignore_errors=True)

    rounds = max(int(st.round), 1)
    games_stat = max(int(st.game), 1)
    return ArenaReport(
        challenger_name=challenger.name,
        champion_name=champion.name,
        num_seeds=num_seeds,
        num_games=actual_games,
        rankings=[int(x) for x in rankings],
        avg_rank=avg_rank,
        avg_rank_ci95=rank_ci95,
        avg_pt=avg_pt,
        avg_pt_ci95=pt_ci95,
        win_rate=float(st.agari) / rounds,
        deal_in_rate=float(st.houjuu) / rounds,
        riichi_rate=float(st.riichi) / rounds,
        call_rate=float(st.fuuro) / rounds,
        tobi_rate=float(st.tobi) / games_stat,
        rounds=int(st.round),
        elapsed_sec=elapsed,
        games_per_sec=actual_games / max(elapsed, 1e-6),
    )
