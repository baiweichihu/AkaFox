#!/usr/bin/env python3
"""Extract bot-rating-weighted MapleNet v2 shards from RiichiLab daily ZIP archives.

Features:
  - Filters strictly to 4-player games (`player_count == 4`) and clean seats
    (`not is_disconnected` and `not is_penalized`).
  - Applies smooth monotonic Bot Rating weighting per seat (only trains Policy on
    qualifying high-rating bots, while preserving full 4-seat hidden hands for
    Stage-1 Belief & Opponent-Threat ground truth).
  - Extracts all MapleNet v2 targets:
      obs, actions, masks, tenpai, waits, opp_progress, opp_threat,
      weights, critical_mask, bot_ids, bot_ratings, and optional rule_disagree.
  - Optional `--rule-tree runs/rule_distill/rule_tree_v1.json` computes exact
    rule-tree disagreement flags (`rule_disagree.npy`) on the fly so training and
    validation can focus directly on non-obvious high-leverage decisions.

Usage:
  PYTHONPATH=src python scripts/extract_riichilab_dataset.py \
      --raw-dir data/riichilab_raw \
      --leaderboard data/riichilab_raw/leaderboard_full.json \
      --out-dir data/riichilab_v2_shards \
      --rule-tree runs/rule_distill/rule_tree_v1.json \
      --min-rating 1880 --min-games 50 --workers 8
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import libriichi
import numpy as np

from akafox.dataset import CC_BY_4_0_CUTOFF_DATE, filter_cc_by_4_0_zips, is_riichilab_val_game
from akafox.features import (
    OBS_VERSION,
    compute_bot_rating_weight,
    compute_critical_mask,
    extract_belief_and_threat_targets,
)
from akafox.rule_tree import RuleTreeEngine

_WORKER_LOADER: libriichi.dataset.GameplayLoader | None = None
_WORKER_RULE_ENGINE: RuleTreeEngine | None = None


def _init_worker(version: int, rule_tree_path: str | None) -> None:
    global _WORKER_LOADER, _WORKER_RULE_ENGINE
    _WORKER_LOADER = libriichi.dataset.GameplayLoader(
        version,
        oracle=True,
        always_include_kan_select=False,
    )
    _WORKER_RULE_ENGINE = RuleTreeEngine.from_json(rule_tree_path) if rule_tree_path else None


def _process_game_chunk(
    items: list[tuple[str, dict[int, tuple[float, int, int]]]],
    skip_forced: bool,
    save_oracle: bool,
) -> dict[str, Any]:
    """Processes a chunk of `(raw_jsonl, {seat: (weight, bot_id, rating)})` items."""
    assert _WORKER_LOADER is not None
    obs_parts: list[np.ndarray] = []
    inv_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    tenpai_parts: list[np.ndarray] = []
    waits_parts: list[np.ndarray] = []
    prog_parts: list[np.ndarray] = []
    threat_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    crit_parts: list[np.ndarray] = []
    disagree_parts: list[np.ndarray] = []
    bid_parts: list[np.ndarray] = []
    rating_parts: list[np.ndarray] = []

    ok_games = 0
    fail_games = 0
    rule_align_ok = 0
    rule_align_mismatch = 0

    for raw_jsonl, seat_meta in items:
        try:
            gameplays = _WORKER_LOADER.load_log(raw_jsonl)
        except Exception:
            fail_games += 1
            continue
        ok_games += 1

        for seat_idx, gp in enumerate(gameplays):
            if seat_idx not in seat_meta:
                continue
            w_val, bot_id, rating = seat_meta[seat_idx]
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

            rule_disagree_seat: np.ndarray | None = None
            if _WORKER_RULE_ENGINE is not None:
                try:
                    rt_actions, _, _, _ = _WORKER_RULE_ENGINE.react_batch(
                        [o for o in obs], [m for m in masks], None
                    )
                    rule_disagree_seat = (np.asarray(rt_actions, dtype=np.int64) != acts).astype(np.uint8)
                    rule_align_ok += 1
                except Exception:
                    rule_align_mismatch += 1

            tp, wt, prog, threat = extract_belief_and_threat_targets(inv)
            crit = compute_critical_mask(masks, acts, tp, threat)
            n_seat = acts.shape[0]

            obs_parts.append(obs)
            act_parts.append(acts)
            mask_parts.append(masks)
            tenpai_parts.append(tp)
            waits_parts.append(wt)
            prog_parts.append(prog)
            threat_parts.append(threat)
            weight_parts.append(np.full(n_seat, w_val, dtype=np.float32))
            crit_parts.append(crit)
            bid_parts.append(np.full(n_seat, bot_id, dtype=np.int32))
            rating_parts.append(np.full(n_seat, rating, dtype=np.int16))
            if _WORKER_RULE_ENGINE is not None:
                disagree_parts.append(
                    rule_disagree_seat
                    if rule_disagree_seat is not None
                    else np.zeros(n_seat, dtype=np.uint8)
                )
            if save_oracle:
                inv_parts.append(inv)

    if not act_parts:
        return {
            "ok": ok_games,
            "fail": fail_games,
            "n": 0,
            "rule_align_ok": rule_align_ok,
            "rule_align_mismatch": rule_align_mismatch,
        }

    out: dict[str, Any] = {
        "ok": ok_games,
        "fail": fail_games,
        "n": sum(a.shape[0] for a in act_parts),
        "rule_align_ok": rule_align_ok,
        "rule_align_mismatch": rule_align_mismatch,
        "obs": np.concatenate(obs_parts, axis=0),
        "actions": np.concatenate(act_parts, axis=0),
        "masks": np.concatenate(mask_parts, axis=0),
        "tenpai": np.concatenate(tenpai_parts, axis=0),
        "waits": np.concatenate(waits_parts, axis=0),
        "opp_progress": np.concatenate(prog_parts, axis=0),
        "opp_threat": np.concatenate(threat_parts, axis=0),
        "weights": np.concatenate(weight_parts, axis=0),
        "critical_mask": np.concatenate(crit_parts, axis=0),
        "bot_ids": np.concatenate(bid_parts, axis=0),
        "bot_ratings": np.concatenate(rating_parts, axis=0),
    }
    if disagree_parts:
        out["rule_disagree"] = np.concatenate(disagree_parts, axis=0)
    if save_oracle and inv_parts:
        out["invisible_obs"] = np.concatenate(inv_parts, axis=0)
    return out


def _flush_shard(
    out_dir: Path,
    split: str,
    shard_idx: int,
    buf: dict[str, list[np.ndarray]],
    save_oracle: bool,
    has_rule_tree: bool,
) -> int:
    if not buf["actions"]:
        return 0
    sdir = out_dir / split / f"shard_{shard_idx:05d}"
    sdir.mkdir(parents=True, exist_ok=True)

    actions = np.concatenate(buf["actions"], axis=0)
    n = int(actions.shape[0])
    weights = np.concatenate(buf["weights"], axis=0)
    crit = np.concatenate(buf["critical_mask"], axis=0)
    ratings = np.concatenate(buf["bot_ratings"], axis=0)

    np.save(sdir / "obs.npy", np.concatenate(buf["obs"], axis=0))
    np.save(sdir / "actions.npy", actions)
    np.save(sdir / "masks.npy", np.concatenate(buf["masks"], axis=0))
    np.save(sdir / "tenpai.npy", np.concatenate(buf["tenpai"], axis=0))
    np.save(sdir / "waits.npy", np.concatenate(buf["waits"], axis=0))
    np.save(sdir / "opp_progress.npy", np.concatenate(buf["opp_progress"], axis=0))
    np.save(sdir / "opp_threat.npy", np.concatenate(buf["opp_threat"], axis=0))
    np.save(sdir / "weights.npy", weights)
    np.save(sdir / "critical_mask.npy", crit)
    np.save(sdir / "bot_ids.npy", np.concatenate(buf["bot_ids"], axis=0))
    np.save(sdir / "bot_ratings.npy", ratings)

    disagree_rate = None
    if has_rule_tree and buf["rule_disagree"]:
        rd = np.concatenate(buf["rule_disagree"], axis=0)
        np.save(sdir / "rule_disagree.npy", rd)
        disagree_rate = float(rd.mean())

    if save_oracle and buf["invisible_obs"]:
        np.save(sdir / "invisible_obs.npy", np.concatenate(buf["invisible_obs"], axis=0))

    hist = np.bincount(actions, minlength=46).tolist()
    meta = {
        "num_samples": n,
        "obs_version": OBS_VERSION,
        "format": "maplenet_v2_riichilab",
        "license": "CC BY 4.0 (Credit: RiichiLab / riichi.dev)",
        "has_oracle": save_oracle,
        "has_rule_disagree": has_rule_tree and disagree_rate is not None,
        "rule_disagree_rate": round(disagree_rate, 4) if disagree_rate is not None else None,
        "weight_mean": round(float(weights.mean()), 4),
        "weight_min": round(float(weights.min()), 4),
        "weight_max": round(float(weights.max()), 4),
        "rating_mean": round(float(ratings.mean()), 1),
        "critical_opp_tenpai_rate": round(float(((crit & 1) > 0).mean()), 4),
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


def _is_val_game(game_uuid: str, val_ratio: float) -> bool:
    return is_riichilab_val_game(game_uuid, val_ratio)


def _load_leaderboard_map(path: Path) -> dict[int, tuple[float, int, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("data", raw) if isinstance(raw, dict) else raw
    out: dict[int, tuple[float, int, str]] = {}
    for row in rows:
        bid = int(row["bot_id"])
        out[bid] = (
            float(row.get("rating", 0.0)),
            int(row.get("total_games", 0)),
            str(row.get("bot_name", bid)),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract weighted MapleNet v2 shards from RiichiLab ZIPs")
    ap.add_argument("--raw-dir", required=True, help="Directory containing daily YYYY-MM-DD.zip archives")
    ap.add_argument("--leaderboard", required=True, help="Path to leaderboard_full.json")
    ap.add_argument("--out-dir", required=True, help="Output shard directory")
    ap.add_argument("--pattern", default="*.zip")
    ap.add_argument("--rule-tree", default="", help="Optional rule_tree_v1.json for exact rule_disagree tagging")
    ap.add_argument("--min-rating", type=float, default=1880.0, help="Min bot rating to include seat actions")
    ap.add_argument("--min-games", type=int, default=50, help="Min leaderboard games to trust rating")
    ap.add_argument("--anchor-rating", type=float, default=1920.0, help="Rating where weight == 1.0")
    ap.add_argument("--rating-temp", type=float, default=35.0, help="Exponential temperature for rating weighting")
    ap.add_argument("--min-weight", type=float, default=0.25)
    ap.add_argument("--max-weight", type=float, default=3.0)
    ap.add_argument("--limit-games", type=int, default=0, help="Max qualifying 4P games across all ZIPs (0 = all)")
    ap.add_argument(
        "--val-only",
        action="store_true",
        help="Only extract deterministic validation split games (_is_val_game == True) into val/ shards",
    )
    ap.add_argument(
        "--limit-val-games",
        type=int,
        default=0,
        help="Optional cap on validation games (with --val-only, evenly spread across all daily ZIPs)",
    )
    ap.add_argument("--val-ratio", type=float, default=0.03)
    ap.add_argument("--shard-size", type=int, default=50000)
    ap.add_argument("--chunk-games", type=int, default=24)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--save-oracle", action="store_true")
    ap.add_argument("--keep-forced", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lb_map = _load_leaderboard_map(Path(args.leaderboard))
    zip_files = filter_cc_by_4_0_zips(raw_dir, pattern=args.pattern)
    if not zip_files:
        raise FileNotFoundError(
            f"No CC BY 4.0 ZIP archives (>= {CC_BY_4_0_CUTOFF_DATE}) matching {args.pattern} in {raw_dir}"
        )

    effective_limit = args.limit_val_games if (args.val_only and args.limit_val_games > 0) else args.limit_games

    rule_tree_path = str(Path(args.rule_tree).resolve()) if args.rule_tree else None
    has_rule_tree = rule_tree_path is not None
    if rule_tree_path and not Path(rule_tree_path).exists():
        raise FileNotFoundError(f"Rule tree not found: {rule_tree_path}")

    skip_forced = not args.keep_forced
    t0 = time.perf_counter()

    keys = (
        "obs",
        "invisible_obs",
        "actions",
        "masks",
        "tenpai",
        "waits",
        "opp_progress",
        "opp_threat",
        "weights",
        "critical_mask",
        "rule_disagree",
        "bot_ids",
        "bot_ratings",
    )
    buffers: dict[str, dict[str, list[np.ndarray]]] = {
        split: {k: [] for k in keys} for split in ("train", "val")
    }
    buf_counts = {"train": 0, "val": 0}
    shard_ids = {"train": 0, "val": 0}
    total_samples = {"train": 0, "val": 0}

    games_submitted = 0
    games_ok = 0
    games_fail = 0
    rule_align_ok = 0
    rule_align_mismatch = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(OBS_VERSION, rule_tree_path),
    ) as pool:
        futures: dict[Any, str] = {}

        def drain_one(fut: Any) -> None:
            nonlocal games_ok, games_fail, rule_align_ok, rule_align_mismatch
            split = futures.pop(fut)
            res = fut.result()
            games_ok += int(res["ok"])
            games_fail += int(res["fail"])
            rule_align_ok += int(res["rule_align_ok"])
            rule_align_mismatch += int(res["rule_align_mismatch"])
            n = int(res["n"])
            if n == 0:
                return
            for k in (
                "obs",
                "actions",
                "masks",
                "tenpai",
                "waits",
                "opp_progress",
                "opp_threat",
                "weights",
                "critical_mask",
                "bot_ids",
                "bot_ratings",
            ):
                buffers[split][k].append(res[k])
            if has_rule_tree and "rule_disagree" in res:
                buffers[split]["rule_disagree"].append(res["rule_disagree"])
            if args.save_oracle and "invisible_obs" in res:
                buffers[split]["invisible_obs"].append(res["invisible_obs"])

            buf_counts[split] += n
            if buf_counts[split] >= args.shard_size:
                flushed = _flush_shard(
                    out_dir, split, shard_ids[split], buffers[split], args.save_oracle, has_rule_tree
                )
                total_samples[split] += flushed
                shard_ids[split] += 1
                buf_counts[split] = 0

        pending_chunks: dict[str, list[tuple[str, dict[int, tuple[float, int, int]]]]] = {
            "train": [],
            "val": [],
        }

        def submit_chunk(split: str) -> None:
            chunk = pending_chunks[split]
            if not chunk:
                return
            pending_chunks[split] = []
            fut = pool.submit(_process_game_chunk, chunk, skip_forced, args.save_oracle)
            futures[fut] = split
            while len(futures) >= args.workers * 3:
                done = next(iter(futures))
                drain_one(done)

        n_zips = len(zip_files)
        for z_idx, zpath in enumerate(zip_files):
            per_zip_cap = 0
            if args.val_only and effective_limit > 0:
                remaining_budget = effective_limit - games_submitted
                if remaining_budget <= 0:
                    break
                remaining_zips = max(n_zips - z_idx, 1)
                per_zip_cap = (remaining_budget + remaining_zips - 1) // remaining_zips

            zip_submitted = 0
            with zipfile.ZipFile(zpath) as zf:
                gm = json.loads(zf.read("games.json"))
                for g in gm.get("games", []):
                    if g.get("player_count") != 4:
                        continue
                    gid = str(g["game_uuid"])
                    split = "val" if _is_val_game(gid, args.val_ratio) else "train"
                    if args.val_only and split != "val":
                        continue

                    seat_meta: dict[int, tuple[float, int, int]] = {}
                    for p in g.get("players", []):
                        if p.get("is_disconnected") or p.get("is_penalized"):
                            continue
                        bid = int(p["bot_id"])
                        info = lb_map.get(bid)
                        if not info:
                            continue
                        rating, total_games, _ = info
                        w = compute_bot_rating_weight(
                            rating,
                            total_games,
                            min_rating=args.min_rating,
                            min_games=args.min_games,
                            anchor_rating=args.anchor_rating,
                            rating_temp=args.rating_temp,
                            min_weight=args.min_weight,
                            max_weight=args.max_weight,
                        )
                        if w > 0.0:
                            seat_meta[int(p["seat"])] = (w, bid, int(round(rating)))
                    if not seat_meta:
                        continue

                    try:
                        raw_jsonl = gzip.decompress(zf.read(f"logs/{gid}.jsonl.gz")).decode("utf-8")
                    except Exception:
                        games_fail += 1
                        continue

                    pending_chunks[split].append((raw_jsonl, seat_meta))
                    games_submitted += 1
                    zip_submitted += 1

                    if len(pending_chunks[split]) >= args.chunk_games:
                        submit_chunk(split)

                    if games_submitted % 500 == 0:
                        dt = time.perf_counter() - t0
                        print(
                            f"[EXTRACT] submitted={games_submitted:,} ok={games_ok:,} fail={games_fail:,} "
                            f"train={total_samples['train']+buf_counts['train']:,} "
                            f"val={total_samples['val']+buf_counts['val']:,} ({dt:.1f}s)",
                            flush=True,
                        )

                    if per_zip_cap and zip_submitted >= per_zip_cap:
                        break
                    if effective_limit and games_submitted >= effective_limit:
                        break
            if effective_limit and games_submitted >= effective_limit:
                break

        if not args.val_only:
            submit_chunk("train")
        submit_chunk("val")
        while futures:
            drain_one(next(iter(futures)))

    splits_to_flush = ("val",) if args.val_only else ("train", "val")
    for split in splits_to_flush:
        if buf_counts[split] > 0:
            flushed = _flush_shard(
                out_dir, split, shard_ids[split], buffers[split], args.save_oracle, has_rule_tree
            )
            total_samples[split] += flushed
            shard_ids[split] += 1

    elapsed = time.perf_counter() - t0
    summary = {
        "source": "RiichiLab (riichi.dev) CC BY 4.0",
        "val_only": bool(args.val_only),
        "val_ratio": args.val_ratio,
        "zips_scanned": [p.name for p in zip_files],
        "min_rating": args.min_rating,
        "min_games": args.min_games,
        "anchor_rating": args.anchor_rating,
        "rating_temp": args.rating_temp,
        "min_weight": args.min_weight,
        "max_weight": args.max_weight,
        "rule_tree": args.rule_tree or None,
        "rule_align_ok": rule_align_ok,
        "rule_align_mismatch": rule_align_mismatch,
        "games_submitted": games_submitted,
        "games_ok": games_ok,
        "games_fail": games_fail,
        "train_samples": total_samples["train"],
        "val_samples": total_samples["val"],
        "train_shards": shard_ids["train"],
        "val_shards": shard_ids["val"],
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
