"""Memory-mapped sharded datasets for BC/Belief pretraining and GRP training."""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from .features import (
    OBS_VERSION,
    compute_bot_rating_weight,
    compute_critical_mask,
    extract_belief_and_threat_targets,
    extract_belief_targets,
)
from .grp import encode_grp_state

CC_BY_4_0_CUTOFF_DATE: str = "2026-12-13"
_DAILY_ZIP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.zip$")


def is_riichilab_val_game(game_uuid: str, val_ratio: float) -> bool:
    """Deterministic blake2b split shared by offline extraction and streaming training."""
    if val_ratio <= 0.0:
        return False
    digest = int(hashlib.blake2b(game_uuid.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (digest / 0xFFFFFFFF) < val_ratio


def filter_cc_by_4_0_zips(raw_dir: str | Path, pattern: str = "*.zip") -> list[Path]:
    """Return sorted CC BY 4.0 RiichiLab daily ZIPs (filename date >= 2026-12-13)."""
    root = Path(raw_dir)
    kept: list[Path] = []
    rejected: list[str] = []
    for zpath in sorted(root.glob(pattern)):
        m = _DAILY_ZIP_RE.match(zpath.name)
        if not m or m.group(1) < CC_BY_4_0_CUTOFF_DATE:
            rejected.append(zpath.name)
            continue
        kept.append(zpath)
    if rejected:
        print(
            f"[COMPLIANCE WARN] Skipped {len(rejected)} non-CC-BY-4.0 or non-daily ZIP(s) "
            f"in {root} (cutoff {CC_BY_4_0_CUTOFF_DATE}): {rejected}",
            flush=True,
        )
    return kept


class ShardedDecisionDataset(Dataset):
    """Memory-mapped dataset over extracted 46-action decision shards.

    Each shard directory contains:
      - obs.npy          (N, 1012, 34) float16
      - invisible_obs.npy (N, 217, 34) float16 (optional)
      - actions.npy      (N,) int64
      - masks.npy        (N, 46) bool
      - tenpai.npy       (N, 3) float32
      - waits.npy        (N, 3, 34) float32
      - opp_progress.npy (N, 3) float32 (optional, v2)
      - opp_threat.npy   (N, 3) float32 (optional, v2)
      - weights.npy      (N,) float32 (optional, v2 bot-rating weight)
      - critical_mask.npy (N,) uint8 (optional, v2 critical flags)
      - rule_disagree.npy (N,) uint8 (optional, v2 rule-tree disagreement flag)
      - bot_ratings.npy  (N,) int16 (optional, v2)
      - meta.json
    """

    def __init__(self, shard_dirs: list[Path], load_oracle: bool = False):
        self.shard_dirs = sorted(shard_dirs)
        if not self.shard_dirs:
            raise ValueError("No shard directories provided")
        self.load_oracle = load_oracle

        self._arrays: list[dict[str, np.ndarray]] = []
        self._cum_sizes: list[int] = []
        total = 0

        for sdir in self.shard_dirs:
            meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            n = int(meta["num_samples"])
            if n == 0:
                continue
            entry = {
                "obs": np.load(sdir / "obs.npy", mmap_mode="r"),
                "actions": np.load(sdir / "actions.npy", mmap_mode="r"),
                "masks": np.load(sdir / "masks.npy", mmap_mode="r"),
                "tenpai": np.load(sdir / "tenpai.npy", mmap_mode="r"),
                "waits": np.load(sdir / "waits.npy", mmap_mode="r"),
            }
            for opt_key in (
                "opp_progress",
                "opp_threat",
                "weights",
                "critical_mask",
                "rule_disagree",
                "bot_ratings",
            ):
                opt_path = sdir / f"{opt_key}.npy"
                if opt_path.exists():
                    entry[opt_key] = np.load(opt_path, mmap_mode="r")
            if load_oracle and (sdir / "invisible_obs.npy").exists():
                entry["invisible_obs"] = np.load(sdir / "invisible_obs.npy", mmap_mode="r")
            self._arrays.append(entry)
            total += n
            self._cum_sizes.append(total)

        self.total_samples = total
        if self.total_samples == 0:
            raise ValueError("All provided shards are empty")

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_idx = bisect.bisect_right(self._cum_sizes, idx)
        prev = 0 if shard_idx == 0 else self._cum_sizes[shard_idx - 1]
        local_idx = idx - prev
        arr = self._arrays[shard_idx]

        tenpai_np = np.array(arr["tenpai"][local_idx], dtype=np.float32)
        item = {
            "obs": torch.from_numpy(np.array(arr["obs"][local_idx], dtype=np.float16)),
            "action": torch.tensor(int(arr["actions"][local_idx]), dtype=torch.long),
            "mask": torch.from_numpy(np.array(arr["masks"][local_idx], dtype=bool)),
            "tenpai": torch.from_numpy(tenpai_np),
            "waits": torch.from_numpy(np.array(arr["waits"][local_idx], dtype=np.float32)),
            "opp_progress": (
                torch.from_numpy(np.array(arr["opp_progress"][local_idx], dtype=np.float32))
                if "opp_progress" in arr
                else torch.from_numpy(tenpai_np.copy())
            ),
            "opp_threat": (
                torch.from_numpy(np.array(arr["opp_threat"][local_idx], dtype=np.float32))
                if "opp_threat" in arr
                else torch.from_numpy(tenpai_np.copy())
            ),
            "weight": torch.tensor(
                float(arr["weights"][local_idx]) if "weights" in arr else 1.0,
                dtype=torch.float32,
            ),
            "critical_mask": torch.tensor(
                int(arr["critical_mask"][local_idx]) if "critical_mask" in arr else 0,
                dtype=torch.uint8,
            ),
            "rule_disagree": torch.tensor(
                int(arr["rule_disagree"][local_idx]) if "rule_disagree" in arr else 0,
                dtype=torch.uint8,
            ),
            "has_opp_threat": torch.tensor(
                1.0 if "opp_threat" in arr else 0.0,
                dtype=torch.float32,
            ),
        }
        if self.load_oracle and "invisible_obs" in arr:
            item["invisible_obs"] = torch.from_numpy(
                np.array(arr["invisible_obs"][local_idx], dtype=np.float16)
            )
        return item


def discover_shards(data_dir: str | Path, split: str = "train") -> list[Path]:
    """Finds shard_* directories under data_dir/split."""
    root = Path(data_dir) / split
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())


class GrpDataset(Dataset):
    """Expands kyoku records (M, 7) + ranks (M, 4) into 4*M seat-relative samples."""

    def __init__(self, features_raw: np.ndarray, ranks: np.ndarray):
        # features_raw: (M, 7) -> [grand_kyoku, honba, kyotaku, s0, s1, s2, s3]
        # ranks: (M, 4) uint8 in {0, 1, 2, 3}
        m = features_raw.shape[0]
        feats_list = []
        targets_list = []
        for pid in range(4):
            enc = encode_grp_state(
                grand_kyoku=features_raw[:, 0],
                honba=features_raw[:, 1],
                kyotaku=features_raw[:, 2],
                scores=features_raw[:, 3:7],
                player_id=pid,
            )
            feats_list.append(enc)
            targets_list.append(ranks[:, pid].astype(np.int64))
        self.x = torch.from_numpy(np.concatenate(feats_list, axis=0))
        self.y = torch.from_numpy(np.concatenate(targets_list, axis=0))
        assert self.x.shape[0] == 4 * m

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class ParquetStreamingDataset(IterableDataset):
    """On-the-fly streaming dataset from Tenhou mjai parquet files via libriichi.

    Avoids multi-terabyte disk expansion when training on the full 2.12M-game dataset.
    """

    def __init__(
        self,
        parquet_files: list[Path],
        split: str = "train",
        val_ratio: float = 0.02,
        obs_version: int = OBS_VERSION,
        shuffle_buffer: int = 8192,
        skip_forced: bool = True,
        augmented: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        self.parquet_files = sorted(parquet_files)
        self.split = split
        self.val_ratio = val_ratio
        self.obs_version = obs_version
        self.shuffle_buffer = shuffle_buffer
        self.skip_forced = skip_forced
        self.augmented = augmented
        self.seed = seed

    def _is_val(self, game_id: str) -> bool:
        if self.val_ratio <= 0.0:
            return False
        digest = int(hashlib.blake2b(game_id.encode("utf-8"), digest_size=4).hexdigest(), 16)
        return (digest / 0xFFFFFFFF) < self.val_ratio

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        import libriichi
        import pyarrow.parquet as pq

        worker_info = torch.utils.data.get_worker_info()
        files = list(self.parquet_files)
        rng = random.Random(self.seed + (worker_info.id if worker_info else 0))
        rng.shuffle(files)
        if worker_info is not None:
            files = files[worker_info.id :: worker_info.num_workers]

        loader = libriichi.dataset.GameplayLoader(
            self.obs_version,
            oracle=True,
            always_include_kan_select=False,
            augmented=self.augmented,
        )
        buf: list[dict[str, torch.Tensor]] = []

        for pf_path in files:
            pf = pq.ParquetFile(pf_path)
            for batch in pf.iter_batches(batch_size=32, columns=["game_id", "events"]):
                rows = batch.to_pylist()
                for row in rows:
                    is_val = self._is_val(row["game_id"])
                    if (self.split == "val") != is_val:
                        continue
                    try:
                        gameplays = loader.load_log(row["events"])
                    except Exception:
                        continue
                    for gp in gameplays:
                        acts = np.asarray(gp.take_actions(), dtype=np.int64)
                        if acts.size == 0:
                            continue
                        masks = np.stack(gp.take_masks(), axis=0).astype(bool)
                        obs_arr = np.stack(gp.take_obs(), axis=0).astype(np.float16)
                        inv_arr = np.stack(gp.take_invisible_obs(), axis=0)
                        if self.skip_forced:
                            keep = masks.sum(axis=1) > 1
                            if not np.any(keep):
                                continue
                            acts = acts[keep]
                            masks = masks[keep]
                            obs_arr = obs_arr[keep]
                            inv_arr = inv_arr[keep]
                        tp_arr, wt_arr = extract_belief_targets(inv_arr)
                        for i in range(acts.shape[0]):
                            buf.append(
                                {
                                    "obs": torch.from_numpy(obs_arr[i]),
                                    "action": torch.tensor(int(acts[i]), dtype=torch.long),
                                    "mask": torch.from_numpy(masks[i]),
                                    "tenpai": torch.from_numpy(tp_arr[i]),
                                    "waits": torch.from_numpy(wt_arr[i]),
                                }
                            )
                            if len(buf) >= self.shuffle_buffer:
                                rng.shuffle(buf)
                                half = len(buf) // 2
                                for item in buf[:half]:
                                    yield item
                                del buf[:half]

        if buf:
            rng.shuffle(buf)
            yield from buf


def _load_riichilab_leaderboard(path: Path) -> dict[int, tuple[float, int]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("data", raw) if isinstance(raw, dict) else raw
    out: dict[int, tuple[float, int]] = {}
    for row in rows:
        bid = int(row["bot_id"])
        out[bid] = (
            float(row.get("rating", 0.0)),
            int(row.get("total_games", 0)),
        )
    return out


class RiichiLabStreamingDataset(IterableDataset):
    """On-the-fly streaming dataset from RiichiLab CC BY 4.0 daily ZIP archives.

    Reads compressed MJAI JSONL logs directly from daily YYYY-MM-DD.zip archives
    (strictly enforcing date >= 2026-12-13), avoiding multi-terabyte disk expansion
    while producing samples with the exact same schema, dtypes, filtering, weighting,
    and deterministic val-split hash as `extract_riichilab_dataset.py` and
    `ShardedDecisionDataset`.
    """

    def __init__(
        self,
        raw_dir: str | Path,
        leaderboard_path: str | Path,
        rule_tree_path: str | Path | None = None,
        split: str = "train",
        val_ratio: float = 0.03,
        min_rating: float = 1880.0,
        min_games: int = 50,
        r0: float = 1920.0,
        tau: float = 35.0,
        w_min: float = 0.25,
        w_max: float = 3.0,
        shuffle_buffer: int = 16384,
        skip_forced: bool = True,
        infinite: bool = True,
        seed: int = 0,
        obs_version: int = OBS_VERSION,
        pattern: str = "*.zip",
    ):
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")

        self.raw_dir = Path(raw_dir)
        self.leaderboard_path = Path(leaderboard_path)
        self.rule_tree_path = str(Path(rule_tree_path).resolve()) if rule_tree_path else None
        if self.rule_tree_path and not Path(self.rule_tree_path).exists():
            raise FileNotFoundError(f"Rule tree not found: {self.rule_tree_path}")

        self.split = split
        self.val_ratio = float(val_ratio)
        self.min_rating = float(min_rating)
        self.min_games = int(min_games)
        self.r0 = float(r0)
        self.tau = float(tau)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.shuffle_buffer = int(shuffle_buffer)
        self.skip_forced = bool(skip_forced)
        self.infinite = bool(infinite)
        self.seed = int(seed)
        self.obs_version = int(obs_version)

        self.zip_files = filter_cc_by_4_0_zips(self.raw_dir, pattern=pattern)
        if not self.zip_files:
            raise FileNotFoundError(
                f"No CC BY 4.0 ZIP archives (>= {CC_BY_4_0_CUTOFF_DATE}) matching {pattern!r} in {self.raw_dir}"
            )

        lb_map = _load_riichilab_leaderboard(self.leaderboard_path)

        # Build compact global game index: (zip_idx, game_uuid, ((seat_idx, weight), ...))
        game_index: list[tuple[int, str, tuple[tuple[int, float], ...]]] = []
        for zidx, zpath in enumerate(self.zip_files):
            with zipfile.ZipFile(zpath, "r") as zf:
                gm = json.loads(zf.read("games.json"))
            for g in gm.get("games", []):
                if g.get("player_count") != 4:
                    continue
                gid = str(g["game_uuid"])
                is_val = is_riichilab_val_game(gid, self.val_ratio)
                if (self.split == "val") != is_val:
                    continue

                seats: list[tuple[int, float]] = []
                for p in g.get("players", []):
                    if p.get("is_disconnected") or p.get("is_penalized"):
                        continue
                    bid = int(p["bot_id"])
                    info = lb_map.get(bid)
                    if not info:
                        continue
                    rating, total_games = info
                    w = compute_bot_rating_weight(
                        rating,
                        total_games,
                        min_rating=self.min_rating,
                        min_games=self.min_games,
                        anchor_rating=self.r0,
                        rating_temp=self.tau,
                        min_weight=self.w_min,
                        max_weight=self.w_max,
                    )
                    if w > 0.0:
                        seats.append((int(p["seat"]), w))
                if seats:
                    game_index.append((zidx, gid, tuple(seats)))

        if not game_index:
            raise ValueError(
                f"No qualifying 4P games found for split={self.split!r} in {self.raw_dir} "
                f"(min_rating={self.min_rating}, min_games={self.min_games}, val_ratio={self.val_ratio})"
            )

        self._game_index = game_index
        self.num_games = len(game_index)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        import libriichi
        from .rule_tree import RuleTreeEngine

        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        loader = libriichi.dataset.GameplayLoader(
            self.obs_version,
            oracle=True,
            always_include_kan_select=False,
        )
        rule_engine = RuleTreeEngine.from_json(self.rule_tree_path) if self.rule_tree_path else None

        worker_rng = random.Random(self.seed + 7919 * worker_id + 17)
        buf: list[dict[str, torch.Tensor]] = []
        zip_cache: dict[int, zipfile.ZipFile] = {}

        try:
            epoch = 0
            n_games = len(self._game_index)
            while True:
                order = list(range(n_games))
                epoch_rng = random.Random(self.seed + epoch * 1_000_003)
                epoch_rng.shuffle(order)
                my_indices = order[worker_id::num_workers]

                for idx in my_indices:
                    zidx, gid, seat_weights = self._game_index[idx]
                    zf = zip_cache.get(zidx)
                    if zf is None:
                        zf = zipfile.ZipFile(self.zip_files[zidx], "r")
                        zip_cache[zidx] = zf

                    try:
                        raw_jsonl = gzip.decompress(zf.read(f"logs/{gid}.jsonl.gz")).decode("utf-8")
                        gameplays = loader.load_log(raw_jsonl)
                    except Exception:
                        continue

                    seat_map = dict(seat_weights)
                    for seat_idx, gp in enumerate(gameplays):
                        w_val = seat_map.get(seat_idx)
                        if w_val is None:
                            continue
                        acts = np.asarray(gp.take_actions(), dtype=np.int64)
                        if acts.size == 0:
                            continue
                        masks = np.stack(gp.take_masks(), axis=0).astype(bool)
                        obs_arr = np.stack(gp.take_obs(), axis=0).astype(np.float16)
                        inv_arr = np.stack(gp.take_invisible_obs(), axis=0).astype(np.float16)

                        if self.skip_forced:
                            keep = masks.sum(axis=1) > 1
                            if not np.any(keep):
                                continue
                            acts = acts[keep]
                            masks = masks[keep]
                            obs_arr = obs_arr[keep]
                            inv_arr = inv_arr[keep]

                        n_seat = acts.shape[0]
                        if rule_engine is not None:
                            try:
                                rt_actions, _, _, _ = rule_engine.react_batch(
                                    [o for o in obs_arr], [m for m in masks], None
                                )
                                rule_disagree_arr = (
                                    np.asarray(rt_actions, dtype=np.int64) != acts
                                ).astype(np.uint8)
                            except Exception:
                                rule_disagree_arr = np.zeros(n_seat, dtype=np.uint8)
                        else:
                            rule_disagree_arr = np.zeros(n_seat, dtype=np.uint8)

                        tp_arr, wt_arr, prog_arr, threat_arr = extract_belief_and_threat_targets(inv_arr)
                        crit_arr = compute_critical_mask(masks, acts, tp_arr, threat_arr)

                        w_float = float(w_val)
                        for i in range(n_seat):
                            # Copy per-step slices so buffered tensors never pin full-game numpy arrays.
                            sample = {
                                "obs": torch.from_numpy(obs_arr[i].copy()),
                                "action": torch.tensor(int(acts[i]), dtype=torch.long),
                                "mask": torch.from_numpy(masks[i].copy()),
                                "tenpai": torch.from_numpy(tp_arr[i].copy()),
                                "waits": torch.from_numpy(wt_arr[i].copy()),
                                "opp_progress": torch.from_numpy(prog_arr[i].copy()),
                                "opp_threat": torch.from_numpy(threat_arr[i].copy()),
                                "weight": torch.tensor(w_float, dtype=torch.float32),
                                "critical_mask": torch.tensor(int(crit_arr[i]), dtype=torch.uint8),
                                "rule_disagree": torch.tensor(int(rule_disagree_arr[i]), dtype=torch.uint8),
                                "has_opp_threat": torch.tensor(1.0, dtype=torch.float32),
                            }
                            if self.shuffle_buffer <= 1:
                                yield sample
                            else:
                                buf.append(sample)
                                if len(buf) >= self.shuffle_buffer:
                                    pick = worker_rng.randrange(len(buf))
                                    yield buf[pick]
                                    buf[pick] = buf[-1]
                                    buf.pop()

                if not self.infinite:
                    break
                epoch += 1

            if buf:
                worker_rng.shuffle(buf)
                yield from buf
        finally:
            for zf in zip_cache.values():
                try:
                    zf.close()
                except Exception:
                    pass
