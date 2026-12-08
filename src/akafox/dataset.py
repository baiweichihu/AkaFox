"""Memory-mapped sharded datasets for BC/Belief pretraining and GRP training."""

from __future__ import annotations

import bisect
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from .features import OBS_VERSION, extract_belief_targets
from .grp import encode_grp_state


class ShardedDecisionDataset(Dataset):
    """Memory-mapped dataset over extracted 46-action decision shards.

    Each shard directory contains:
      - obs.npy          (N, 1012, 34) float16
      - invisible_obs.npy (N, 217, 34) float16 (optional)
      - actions.npy      (N,) int64
      - masks.npy        (N, 46) bool
      - tenpai.npy       (N, 3) float32
      - waits.npy        (N, 3, 34) float32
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

        item = {
            "obs": torch.from_numpy(np.array(arr["obs"][local_idx], dtype=np.float16)),
            "action": torch.tensor(int(arr["actions"][local_idx]), dtype=torch.long),
            "mask": torch.from_numpy(np.array(arr["masks"][local_idx], dtype=bool)),
            "tenpai": torch.from_numpy(np.array(arr["tenpai"][local_idx], dtype=np.float32)),
            "waits": torch.from_numpy(np.array(arr["waits"][local_idx], dtype=np.float32)),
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
