#!/usr/bin/env python3
"""Multiprocessing 46-action + Oracle + Belief + GRP extractor from Tenhou mjai parquet shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import libriichi
import numpy as np
import pyarrow.parquet as pq

from akafox.features import OBS_VERSION, extract_belief_targets

_WORKER_LOADER: libriichi.dataset.GameplayLoader | None = None


def _init_worker(version: int, oracle: bool) -> None:
    global _WORKER_LOADER
    _WORKER_LOADER = libriichi.dataset.GameplayLoader(
        version,
        oracle=oracle,
        always_include_kan_select=False,
    )


def _process_chunk(
    raw_events_list: list[str],
    skip_forced: bool,
    save_oracle: bool,
    grp_only: bool = False,
) -> dict[str, object]:
    assert _WORKER_LOADER is not None or grp_only
    obs_parts: list[np.ndarray] = []
    inv_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    tenpai_parts: list[np.ndarray] = []
    waits_parts: list[np.ndarray] = []
    grp_feat_parts: list[np.ndarray] = []
    grp_rank_parts: list[np.ndarray] = []

    ok_games = 0
    failed_games = 0

    for raw_log in raw_events_list:
        try:
            grp = libriichi.dataset.Grp.load_log(raw_log)
            gameplays = [] if grp_only else _WORKER_LOADER.load_log(raw_log)  # type: ignore[union-attr]
        except Exception:
            failed_games += 1
            continue

        ok_games += 1
        gf = np.asarray(grp.take_feature(), dtype=np.float32)
        gr = np.frombuffer(bytes(grp.take_rank_by_player()), dtype=np.uint8)
        if gf.shape[0] > 0 and gr.shape[0] == 4:
            grp_feat_parts.append(gf)
            grp_rank_parts.append(np.broadcast_to(gr[None, :], (gf.shape[0], 4)).copy())

        for gp in gameplays:
            acts = np.asarray(gp.take_actions(), dtype=np.int64)
            if acts.size == 0:
                continue
            masks = np.stack(gp.take_masks(), axis=0).astype(bool)
            obs = np.stack(gp.take_obs(), axis=0).astype(np.float16)
            inv = np.stack(gp.take_invisible_obs(), axis=0).astype(np.float16)

            if skip_forced:
                keep = masks.sum(axis=1) > 1
                if not np.any(keep):
                    continue
                acts = acts[keep]
                masks = masks[keep]
                obs = obs[keep]
                inv = inv[keep]

            tp, wt = extract_belief_targets(inv)
            obs_parts.append(obs)
            act_parts.append(acts)
            mask_parts.append(masks)
            tenpai_parts.append(tp)
            waits_parts.append(wt)
            if save_oracle:
                inv_parts.append(inv)

    if not act_parts and not grp_feat_parts:
        return {"ok": ok_games, "fail": failed_games, "n": 0}

    out: dict[str, object] = {
        "ok": ok_games,
        "fail": failed_games,
        "n": sum(a.shape[0] for a in act_parts),
        "grp_features": np.concatenate(grp_feat_parts, axis=0) if grp_feat_parts else np.zeros((0, 7), dtype=np.float32),
        "grp_ranks": np.concatenate(grp_rank_parts, axis=0) if grp_rank_parts else np.zeros((0, 4), dtype=np.uint8),
    }
    if act_parts:
        out["obs"] = np.concatenate(obs_parts, axis=0)
        out["actions"] = np.concatenate(act_parts, axis=0)
        out["masks"] = np.concatenate(mask_parts, axis=0)
        out["tenpai"] = np.concatenate(tenpai_parts, axis=0)
        out["waits"] = np.concatenate(waits_parts, axis=0)
        if save_oracle:
            out["invisible_obs"] = np.concatenate(inv_parts, axis=0)
    return out


def _flush_shard(
    out_dir: Path,
    split: str,
    shard_idx: int,
    buf: dict[str, list[np.ndarray]],
    save_oracle: bool,
) -> int:
    if not buf["actions"]:
        return 0
    sdir = out_dir / split / f"shard_{shard_idx:05d}"
    sdir.mkdir(parents=True, exist_ok=True)

    actions = np.concatenate(buf["actions"], axis=0)
    n = int(actions.shape[0])
    np.save(sdir / "obs.npy", np.concatenate(buf["obs"], axis=0))
    np.save(sdir / "actions.npy", actions)
    np.save(sdir / "masks.npy", np.concatenate(buf["masks"], axis=0))
    np.save(sdir / "tenpai.npy", np.concatenate(buf["tenpai"], axis=0))
    np.save(sdir / "waits.npy", np.concatenate(buf["waits"], axis=0))
    if save_oracle and buf["invisible_obs"]:
        np.save(sdir / "invisible_obs.npy", np.concatenate(buf["invisible_obs"], axis=0))

    hist = np.bincount(actions, minlength=46).tolist()
    meta = {
        "num_samples": n,
        "obs_version": OBS_VERSION,
        "has_oracle": save_oracle,
        "action_hist_summary": {
            "discard_0_36": sum(hist[:37]),
            "riichi_37": hist[37],
            "chi_38_40": sum(hist[38:41]),
            "pon_41": hist[41],
            "kan_42": hist[42],
            "agari_43": hist[43],
            "ryukyoku_44": hist[44],
            "pass_45": hist[45],
        },
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for k in buf:
        buf[k].clear()
    return n


def _is_val_game(game_id: str, val_ratio: float) -> bool:
    if val_ratio <= 0.0:
        return False
    digest = int(hashlib.blake2b(game_id.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (digest / 0xFFFFFFFF) < val_ratio


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract 46-action + Belief + GRP shards from parquet logs")
    ap.add_argument("--raw-dir", required=True, help="Directory containing *.parquet shards")
    ap.add_argument("--out-dir", required=True, help="Output directory for memmap shards and grp_*.npz")
    ap.add_argument("--pattern", default="*.parquet")
    ap.add_argument("--limit-games", type=int, default=0, help="Total max games across all files (0 = all)")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--shard-size", type=int, default=50000, help="Samples per shard directory")
    ap.add_argument("--chunk-games", type=int, default=32, help="Games per worker task")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--save-oracle", action="store_true", help="Save invisible_obs.npy (larger disk)")
    ap.add_argument("--keep-forced", action="store_true", help="Keep single-legal-action states")
    ap.add_argument("--grp-only", action="store_true", help="Only extract GRP kyoku records (fast, low disk)")
    ap.add_argument("--only-split", choices=["both", "train", "val"], default="both", help="Only extract specified split")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_files = sorted(raw_dir.rglob(args.pattern))
    if not parquet_files:
        raise FileNotFoundError(f"No files matching {args.pattern} in {raw_dir}")

    skip_forced = not args.keep_forced
    t0 = time.perf_counter()

    buffers: dict[str, dict[str, list[np.ndarray]]] = {
        split: {k: [] for k in ("obs", "invisible_obs", "actions", "masks", "tenpai", "waits")}
        for split in ("train", "val")
    }
    buf_counts = {"train": 0, "val": 0}
    shard_ids = {"train": 0, "val": 0}
    total_samples = {"train": 0, "val": 0}
    grp_feats: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    grp_ranks: dict[str, list[np.ndarray]] = {"train": [], "val": []}

    games_read = 0
    games_ok = 0
    games_fail = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(OBS_VERSION, True),
    ) as pool:
        futures: dict[object, str] = {}

        def drain_one(fut: object) -> None:
            nonlocal games_ok, games_fail
            split = futures.pop(fut)
            res = fut.result()
            games_ok += int(res["ok"])
            games_fail += int(res["fail"])
            gf = res.get("grp_features")
            gr = res.get("grp_ranks")
            if gf is not None and gf.shape[0] > 0:  # type: ignore[attr-defined]
                grp_feats[split].append(gf)  # type: ignore[arg-type]
                grp_ranks[split].append(gr)  # type: ignore[arg-type]

            n = int(res["n"])
            if n == 0:
                return
            for key in ("obs", "actions", "masks", "tenpai", "waits"):
                buffers[split][key].append(res[key])  # type: ignore[arg-type]
            if args.save_oracle:
                buffers[split]["invisible_obs"].append(res["invisible_obs"])  # type: ignore[arg-type]

            buf_counts[split] += n
            if buf_counts[split] >= args.shard_size:
                flushed = _flush_shard(out_dir, split, shard_ids[split], buffers[split], args.save_oracle)
                total_samples[split] += flushed
                shard_ids[split] += 1
                buf_counts[split] = 0

        for pf_path in parquet_files:
            pf = pq.ParquetFile(pf_path)
            for batch in pf.iter_batches(batch_size=256, columns=["game_id", "events"]):
                rows = batch.to_pylist()
                split_chunks: dict[str, list[str]] = {"train": [], "val": []}
                for row in rows:
                    if args.limit_games and games_read >= args.limit_games:
                        break
                    games_read += 1
                    split = "val" if _is_val_game(row["game_id"], args.val_ratio) else "train"
                    if args.only_split != "both" and split != args.only_split:
                        continue
                    split_chunks[split].append(row["events"])
                    if len(split_chunks[split]) >= args.chunk_games:
                        fut = pool.submit(_process_chunk, split_chunks[split], skip_forced, args.save_oracle, args.grp_only)
                        futures[fut] = split
                        split_chunks[split] = []

                        while len(futures) >= args.workers * 2:
                            done_fut = next(as_completed(list(futures.keys())))
                            drain_one(done_fut)

                for split in ("train", "val"):
                    if split_chunks[split]:
                        fut = pool.submit(_process_chunk, split_chunks[split], skip_forced, args.save_oracle, args.grp_only)
                        futures[fut] = split

                if args.limit_games and games_read >= args.limit_games:
                    break
            if args.limit_games and games_read >= args.limit_games:
                break

        for done_fut in as_completed(list(futures.keys())):
            drain_one(done_fut)

    for split in ("train", "val"):
        if buf_counts[split] > 0:
            flushed = _flush_shard(out_dir, split, shard_ids[split], buffers[split], args.save_oracle)
            total_samples[split] += flushed
            shard_ids[split] += 1

        if grp_feats[split]:
            np.savez_compressed(
                out_dir / f"grp_{split}.npz",
                features=np.concatenate(grp_feats[split], axis=0),
                ranks=np.concatenate(grp_ranks[split], axis=0),
            )

    elapsed = time.perf_counter() - t0
    summary = {
        "games_read": games_read,
        "games_ok": games_ok,
        "games_fail": games_fail,
        "train_samples": total_samples["train"],
        "val_samples": total_samples["val"],
        "train_shards": shard_ids["train"],
        "val_shards": shard_ids["val"],
        "elapsed_sec": round(elapsed, 2),
    }
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
