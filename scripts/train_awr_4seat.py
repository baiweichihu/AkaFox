#!/usr/bin/env python3
"""Route 6: 4-Seat Self-Play AWR (Advantage-Weighted Regression) with PretrainedOracleCritic, High-Leverage Push/Fold, and 4th-Place Avoidance."""

from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import libriichi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MortalOnnxEngine
from akafox.features import OBS_VERSION, extract_belief_targets
from akafox.grp import GlobalRewardPredictor, grp_expected_pt
from akafox.model import MapleNet, ModelConfig, count_parameters
from akafox.rl_v2 import PretrainedOracleCritic, _belief_loss, _compute_final_ranks


def _parse_pt_table(spec: str) -> tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--pt-table must have 4 floats, got {spec}")
    return (parts[0], parts[1], parts[2], parts[3])


def _parse_4seat_chunk(
    args: tuple[list[str], tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Extracts ALL 4 seats from every 4x self-play .json.gz log (4x sample efficiency!)."""
    gz_paths, pt_table = args
    loader = libriichi.dataset.GameplayLoader(
        OBS_VERSION,
        oracle=True,
        player_names=None,  # Load ALL 4 seats!
        always_include_kan_select=False,
    )
    results: list[dict[str, Any]] = []
    for p_str in gz_paths:
        with gzip.open(p_str, "rt", encoding="utf-8") as fh:
            raw_log = fh.read()
        gameplays = loader.load_log(raw_log)
        for gp in gameplays:
            pid = int(gp.take_player_id())
            grp_obj = gp.take_grp()
            grp_feat = np.asarray(grp_obj.take_feature(), dtype=np.float32)
            final_scores = list(grp_obj.take_final_scores())
            ranks = _compute_final_ranks(final_scores)
            final_rank = ranks[pid]
            final_pt = float(pt_table[final_rank])

            obs_list = gp.take_obs()
            inv_list = gp.take_invisible_obs()
            acts = gp.take_actions()
            masks_list = gp.take_masks()
            at_kyoku = gp.take_at_kyoku()
            if not acts:
                continue
            results.append(
                {
                    "pid": pid,
                    "grp_feat": grp_feat,
                    "final_scores": final_scores,
                    "final_rank": final_rank,
                    "final_pt": final_pt,
                    "obs": np.stack(obs_list, axis=0).astype(np.float16),
                    "inv": np.stack(inv_list, axis=0).astype(np.float16),
                    "masks": np.stack(masks_list, axis=0).astype(bool),
                    "actions": np.asarray(acts, dtype=np.int64),
                    "kyoku": np.frombuffer(bytes(at_kyoku), dtype=np.uint8).astype(np.int64),
                }
            )
    return results


def _selfplay_worker_loop(
    worker_id: int,
    cfg_dict: dict[str, Any],
    device_str: str,
    use_amp: bool,
    cmd_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    torch.set_num_threads(2)
    dev = torch.device(device_str)
    cfg = ModelConfig(**cfg_dict)
    model_a = MapleNet(cfg).to(dev).eval()
    model_b = MapleNet(cfg).to(dev).eval()
    res_q.put((worker_id, "ready", None))

    while True:
        task = cmd_q.get()
        if task is None:
            break
        try:
            sd = torch.load(task["actor_path"], map_location=dev, weights_only=True)
            model_a.load_state_dict(sd)
            model_b.load_state_dict(sd)
            temp = float(task["temperature"])
            eps = float(task["boltzmann_epsilon"])
            eng_a = MapleNetEngine(
                model_a, name="self_chal", version=OBS_VERSION, device=dev, enable_amp=use_amp,
                enable_quick_eval=True, enable_rule_based_agari_guard=True,
                deterministic=False, temperature=temp, boltzmann_epsilon=eps,
            )
            eng_b = MapleNetEngine(
                model_b, name="self_champ", version=OBS_VERSION, device=dev, enable_amp=use_amp,
                enable_quick_eval=True, enable_rule_based_agari_guard=True,
                deterministic=False, temperature=temp, boltzmann_epsilon=eps,
            )
            num_seeds = max(1, (int(task["n_games"]) + 3) // 4)
            arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=task["out_dir"])
            arena.py_vs_py(
                challenger=eng_a,
                champion=eng_b,
                seed_start=(int(task["seed_start"]), int(task["seed_key"])),
                seed_count=num_seeds,
            )
            res_q.put((worker_id, "ok", task["out_dir"]))
        except Exception as exc:
            import traceback
            res_q.put((worker_id, "err", f"{exc}\n{traceback.format_exc()}"))


def _save_actor_only(path: Path, actor: MapleNet, cfg: ModelConfig, meta: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"actor": actor.state_dict(), "model_config": cfg.__dict__, "meta": meta}, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Seat Self-Play AWR with PretrainedOracleCritic")
    ap.add_argument("--bc-ckpt", required=True)
    ap.add_argument("--init-actor-ckpt", default="")
    ap.add_argument("--init-critic-ckpt", default="")
    ap.add_argument("--grp-ckpt", required=True)
    ap.add_argument("--mortal4-onnx", default="assets/mortal4/model.onnx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--games-per-iter", type=int, default=192, help="192 games x 4 seats = 768 player-trajectories/iter!")
    ap.add_argument("--sim-workers", type=int, default=6)
    ap.add_argument("--parse-workers", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--actor-lr", type=float, default=6e-6)
    ap.add_argument("--critic-lr", type=float, default=5e-5)
    ap.add_argument("--awr-beta", type=float, default=0.45)
    ap.add_argument("--awr-w-min", type=float, default=0.20)
    ap.add_argument("--awr-w-max", type=float, default=3.50)
    ap.add_argument("--kl-coef", type=float, default=0.06)
    ap.add_argument("--belief-coef", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--boltzmann-epsilon", type=float, default=0.0)
    ap.add_argument("--leverage-alpha", type=float, default=1.0)
    ap.add_argument("--pt-table", default="90,45,0,-135")
    ap.add_argument("--critic-warmup-iters", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--eval-seed-start", type=int, default=50000)
    ap.add_argument("--eval-seed-key", type=int, default=20261227)
    ap.add_argument("--belief-cache", default="runs/rl_v2/belief_bench.npz")
    ap.add_argument("--seed-base", type=int, default=700000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "awr_log.jsonl"
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    pt_table = _parse_pt_table(args.pt_table)

    bc_ckpt = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**bc_ckpt["model_config"])
    bc_anchor = MapleNet(cfg).to(device).eval()
    bc_anchor.load_state_dict(bc_ckpt["actor"])
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    actor = MapleNet(cfg).to(device)
    if args.init_actor_ckpt:
        init_d = torch.load(args.init_actor_ckpt, map_location="cpu", weights_only=False)
        actor.load_state_dict(init_d["actor"])
    else:
        actor.load_state_dict(bc_ckpt["actor"])

    critic = PretrainedOracleCritic(bc_anchor).to(device)
    if args.init_critic_ckpt and Path(args.init_critic_ckpt).exists():
        c_d = torch.load(args.init_critic_ckpt, map_location="cpu", weights_only=False)
        critic.load_state_dict(c_d["critic"])
        print(f"Loaded PretrainedOracleCritic from {args.init_critic_ckpt}", flush=True)

    grp_ckpt = torch.load(args.grp_ckpt, map_location="cpu", weights_only=False)
    grp = GlobalRewardPredictor(hidden_dim=int(grp_ckpt.get("hidden_dim", 128))).to(device).eval()
    grp.load_state_dict(grp_ckpt["model"])
    for p in grp.parameters():
        p.requires_grad_(False)

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=0.01)
    fresh_params = [
        p for n, p in critic.named_parameters()
        if n.startswith(("oracle_proj.", "oracle_global.", "value_head.", "round_score_head."))
    ]
    fresh_ids = {id(p) for p in fresh_params}
    trunk_c_params = [p for p in critic.parameters() if id(p) not in fresh_ids]
    opt_critic = torch.optim.AdamW(
        [{"params": trunk_c_params, "lr": args.critic_lr * 0.2}, {"params": fresh_params, "lr": args.critic_lr}],
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_w = torch.tensor(8.0, device=device, dtype=torch.float32)

    # Spawn persistent 4-seat self-play workers + CPU parse pool
    ctx = mp.get_context("spawn")
    cmd_qs, procs = [], []
    res_q = ctx.Queue()
    for wid in range(args.sim_workers):
        cq = ctx.Queue()
        p = ctx.Process(target=_selfplay_worker_loop, args=(wid, cfg.__dict__, str(device), use_amp, cq, res_q), daemon=True)
        p.start()
        cmd_qs.append(cq)
        procs.append(p)
    for _ in range(args.sim_workers):
        wid, status, msg = res_q.get(timeout=120)
        if status != "ready":
            raise RuntimeError(f"Worker {wid} init err: {msg}")
    parse_pool = ProcessPoolExecutor(max_workers=args.parse_workers, mp_context=ctx)
    shm_base = Path("/dev/shm") if Path("/dev/shm").exists() else Path(tempfile.gettempdir())
    sync_actor_p = shm_base / f"akafox_awr_sync_{os.getpid()}.pt"

    def cleanup():
        for cq in cmd_qs:
            try:
                cq.put(None)
            except Exception:
                pass
        for p in procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
        parse_pool.shutdown(wait=False)
        try:
            sync_actor_p.unlink(missing_ok=True)
        except Exception:
            pass

    def _sigterm(signum, frame):
        cleanup()
        sys.exit(0)
    signal.signal(signal.SIGTERM, _sigterm)

    eval_champ = MortalOnnxEngine(args.mortal4_onnx, name="eval_mortal4") if Path(args.mortal4_onnx).exists() else None
    belief_cache_p = Path(args.belief_cache) if args.belief_cache and Path(args.belief_cache).exists() else None
    eval_belief_fn = None
    if belief_cache_p is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eval_belief import evaluate_checkpoint as eval_belief_fn

    best_eval_rank = 99.0
    best_eval_pt = float("-inf")
    critic_buffer: list[dict[str, torch.Tensor]] = []

    print(
        f"AWR-4Seat init: actor={count_parameters(actor):,} games/iter={args.games_per_iter} (x4={args.games_per_iter*4} player-games) "
        f"beta={args.awr_beta} kl={args.kl_coef} bel={args.belief_coef} lev={args.leverage_alpha} temp={args.temperature} pt={pt_table}",
        flush=True,
    )

    try:
        for it in range(args.iters):
            t0 = time.perf_counter()
            tmp_dir = Path(tempfile.mkdtemp(prefix="riichi_awr4_"))
            try:
                # 1. Parallel 6-worker 4x self-play simulation
                t_s0 = time.perf_counter()
                sd_cpu = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
                torch.save(sd_cpu, sync_actor_p)
                games_per_w = max(4, ((args.games_per_iter // args.sim_workers) + 3) // 4 * 4)
                seed_cursor = args.seed_base + it * 500
                for wid in range(args.sim_workers):
                    sub_dir = tmp_dir / f"w_{wid}"
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    num_seeds = max(1, (games_per_w + 3) // 4)
                    cmd_qs[wid].put(
                        {
                            "actor_path": str(sync_actor_p),
                            "n_games": games_per_w,
                            "seed_start": seed_cursor,
                            "seed_key": random.getrandbits(64),
                            "out_dir": str(sub_dir),
                            "temperature": args.temperature,
                            "boltzmann_epsilon": args.boltzmann_epsilon,
                        }
                    )
                    seed_cursor += num_seeds
                gz_files: list[str] = []
                for _ in range(args.sim_workers):
                    wid, st, payload = res_q.get(timeout=900)
                    if st != "ok":
                        raise RuntimeError(f"Sim worker {wid} failed: {payload}")
                    gz_files.extend(str(p) for p in sorted(Path(payload).glob("*.json.gz")))
                t_sim = time.perf_counter() - t_s0

                # Telemetry on self_chal seat
                tot_ag = tot_hj = tot_ri = tot_fu = tot_tb = tot_rd = tot_gm = 0
                for sub_dir in sorted(tmp_dir.glob("w_*")):
                    st_obj = libriichi.stat.Stat.from_dir(str(sub_dir), player_name="self_chal", disable_progress_bar=True)
                    tot_ag += int(st_obj.agari)
                    tot_hj += int(st_obj.houjuu)
                    tot_ri += int(st_obj.riichi)
                    tot_fu += int(st_obj.fuuro)
                    tot_tb += int(st_obj.tobi)
                    tot_rd += int(st_obj.round)
                    tot_gm += int(st_obj.game)

                # 2. Multi-process 4-seat parsing (4x player trajectories!)
                t_p0 = time.perf_counter()
                n_chunks = min(args.parse_workers, max(1, len(gz_files) // 4))
                chunks = [gz_files[i::n_chunks] for i in range(n_chunks) if gz_files[i::n_chunks]]
                trajs: list[dict[str, Any]] = []
                for cres in parse_pool.map(_parse_4seat_chunk, [(c, pt_table) for c in chunks]):
                    trajs.extend(cres)
                t_parse = time.perf_counter() - t_p0

                # 3. Batched GPU OracleCritic eval + Actor top1 prob
                t_e0 = time.perf_counter()
                obs_all = np.concatenate([g["obs"] for g in trajs], axis=0)
                inv_all = np.concatenate([g["inv"] for g in trajs], axis=0)
                masks_all = np.concatenate([g["masks"] for g in trajs], axis=0)
                acts_all = np.concatenate([g["actions"] for g in trajs], axis=0)
                for g in trajs:
                    g.pop("obs", None)
                    g.pop("inv", None)

                n_raw = len(acts_all)
                old_val_all = np.empty(n_raw, dtype=np.float32)
                top1_p_all = np.empty(n_raw, dtype=np.float32)
                actor.eval()
                critic.eval()
                with torch.inference_mode():
                    for s in range(0, n_raw, 512):
                        e = min(s + 512, n_raw)
                        ob_t = torch.from_numpy(obs_all[s:e].astype(np.float32)).to(device, non_blocking=True)
                        iv_t = torch.from_numpy(inv_all[s:e].astype(np.float32)).to(device, non_blocking=True)
                        mk_t = torch.from_numpy(masks_all[s:e]).to(device, non_blocking=True)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            val_t = critic(ob_t, iv_t)
                            a_out = actor(ob_t, mk_t, return_belief=False, return_value=False)
                        old_val_all[s:e] = val_t.float().cpu().numpy()
                        probs_t = F.softmax(a_out["logits"].float().masked_fill(~mk_t, -1e9), dim=-1)
                        top1_p_all[s:e] = probs_t.max(dim=-1).values.cpu().numpy()

                # Compute exact kyoku-level GRP returns, advantages, and high-leverage weights
                keep_idxs, mc_list, adv_list, ov_list, rsc_list, lev_list = [], [], [], [], [], []
                cursor = 0
                for g in trajs:
                    T = len(g["actions"])
                    sl = slice(cursor, cursor + T)
                    cursor += T
                    pid = g["pid"]
                    gf = g["grp_feat"]
                    n_k = gf.shape[0]
                    kyoku_arr = g["kyoku"]
                    masks_arr = g["masks"]
                    final_pt = g["final_pt"]
                    final_scores = g["final_scores"]

                    phi = grp_expected_pt(grp, gf[:, 0], gf[:, 1], gf[:, 2], gf[:, 3:7], pid, pt_table, device)
                    k_rew = np.zeros(n_k, dtype=np.float32)
                    for k in range(n_k - 1):
                        k_rew[k] = (phi[k + 1] - phi[k]) / 100.0
                    k_rew[n_k - 1] = (final_pt - phi[n_k - 1]) / 100.0

                    k_sc = np.zeros(n_k, dtype=np.float32)
                    for k in range(n_k):
                        cs = float(gf[k, 3 + pid])
                        ns = float(gf[k + 1, 3 + pid]) if k + 1 < n_k else float(final_scores[pid]) / 10000.0
                        k_sc[k] = ns - cs
                    step_rsc = k_sc[np.clip(kyoku_arr, 0, n_k - 1)]

                    step_mc = k_rew[np.clip(kyoku_arr, 0, n_k - 1)]
                    old_v = old_val_all[sl]
                    adv = step_mc - old_v

                    non_forced = masks_arr.sum(axis=1) > 1
                    if np.any(non_forced):
                        gidx = np.nonzero(non_forced)[0] + (cursor - T)
                        keep_idxs.append(gidx)
                        mc_list.append(step_mc[non_forced])
                        adv_list.append(adv[non_forced])
                        ov_list.append(old_v[non_forced])
                        rsc_list.append(step_rsc[non_forced])

                        if args.leverage_alpha > 0.0:
                            inv_sub = inv_all[gidx].astype(np.float32)
                            tp_sub, _ = extract_belief_targets(inv_sub)
                            opp_tp = (tp_sub.sum(axis=-1) > 0.5).astype(np.float32)
                            can_cr = masks_arr[non_forced, 37:45].any(axis=-1).astype(np.float32)
                            contested = (top1_p_all[gidx] < 0.72).astype(np.float32)
                            late = (gf[np.clip(kyoku_arr[non_forced], 0, n_k - 1), 0] >= 5).astype(np.float32)
                            lw = 0.4 + args.leverage_alpha * (1.0 * contested + 1.0 * opp_tp + 0.8 * can_cr + 0.6 * late)
                            lev_list.append(lw.astype(np.float32))
                        else:
                            lev_list.append(np.ones(gidx.shape[0], dtype=np.float32))

                k_idx = np.concatenate(keep_idxs, axis=0)
                obs_k = torch.from_numpy(obs_all[k_idx].copy())
                inv_k = torch.from_numpy(inv_all[k_idx].copy())
                masks_k = torch.from_numpy(masks_all[k_idx].copy())
                acts_k = torch.from_numpy(acts_all[k_idx].copy())
                n_trajs = len(trajs)
                del obs_all, inv_all, masks_all, acts_all, trajs

                mc_np = np.concatenate(mc_list, axis=0)
                adv_np = np.concatenate(adv_list, axis=0)
                ov_np = np.concatenate(ov_list, axis=0)
                rsc_np = np.concatenate(rsc_list, axis=0)
                lev_np = np.concatenate(lev_list, axis=0)

                tp_np, wt_np = extract_belief_targets(inv_k.numpy().astype(np.float32))
                tp_t = torch.from_numpy(tp_np.astype(np.float16))
                wt_t = torch.from_numpy(wt_np.astype(np.float16))

                var_mc = float(np.var(mc_np))
                ev = 1.0 - float(np.var(mc_np - ov_np)) / (var_mc + 1e-8) if var_mc > 1e-8 else 0.0
                corr = float(np.corrcoef(ov_np, mc_np)[0, 1]) if (np.std(ov_np) > 1e-7 and np.std(mc_np) > 1e-7) else 0.0

                # Strictly positive AWR weights: w_t = clip(exp(beta * A_std), w_min, w_max) * leverage
                adv_std = np.clip(adv_np / (adv_np.std() + 1e-6), -3.5, 3.5)
                awr_w = np.clip(np.exp(args.awr_beta * adv_std), args.awr_w_min, args.awr_w_max)
                tot_w = (awr_w * lev_np).astype(np.float32)
                tot_w = tot_w / max(float(tot_w.mean()), 1e-6)
                tot_w_t = torch.from_numpy(tot_w)
                mc_t = torch.from_numpy(mc_np)
                rsc_t = torch.from_numpy(rsc_np)
                t_eval = time.perf_counter() - t_e0
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            # Update rolling critic buffer (max 12k subsampled steps/iter x 2 iters <= 1.8 GB RAM)
            n_steps = int(acts_k.shape[0])
            sub_idx = torch.randperm(n_steps)[: min(n_steps, 12000)]
            critic_buffer.append(
                {
                    "obs": obs_k[sub_idx].clone(),
                    "inv": inv_k[sub_idx].clone(),
                    "mc": mc_t[sub_idx].clone(),
                    "rsc": rsc_t[sub_idx].clone(),
                }
            )
            if len(critic_buffer) > 2:
                critic_buffer.pop(0)

            # 4. Update PretrainedOracleCritic + Actor (AWR)
            t_u0 = time.perf_counter()
            critic.train()
            v_loss_sum, n_cb = 0.0, 0
            per_buf = max(args.batch_size, 40000 // len(critic_buffer))
            for buf in critic_buffer:
                bn = int(buf["mc"].shape[0])
                take = min(bn, per_buf)
                bp = torch.randperm(bn)[:take]
                for s in range(0, take, args.batch_size):
                    idx = bp[s : s + args.batch_size]
                    if idx.numel() < 2:
                        continue
                    ob = buf["obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                    iv = buf["inv"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                    mc_b = buf["mc"][idx].to(device=device, non_blocking=True)
                    rsc_b = buf["rsc"][idx].to(device=device, non_blocking=True)
                    opt_critic.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        vp, sp = critic(ob, iv, return_aux=True)
                        cl = F.smooth_l1_loss(vp.float(), mc_b, beta=0.5) + 0.25 * F.smooth_l1_loss(sp.float(), rsc_b, beta=0.5)
                    scaler.scale(cl).backward()
                    scaler.unscale_(opt_critic)
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    scaler.step(opt_critic)
                    scaler.update()
                    v_loss_sum += float(cl.item())
                    n_cb += 1

            is_warmup = it < args.critic_warmup_iters
            ce_sum = kl_sum = bel_sum = 0.0
            n_ab = 0
            if not is_warmup:
                actor.train()
                for _ in range(args.epochs):
                    perm = torch.randperm(n_steps)
                    for s in range(0, n_steps, args.batch_size):
                        idx = perm[s : s + args.batch_size]
                        if idx.numel() < 2:
                            continue
                        ob = obs_k[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                        mk = masks_k[idx].to(device=device, non_blocking=True)
                        ac = acts_k[idx].to(device=device, non_blocking=True)
                        w_b = tot_w_t[idx].to(device=device, non_blocking=True)
                        tp_b = tp_t[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                        wt_b = wt_t[idx].to(device=device, dtype=torch.float32, non_blocking=True)

                        opt_actor.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                            out = actor(ob, mk, return_belief=True, return_value=False)
                            raw_logits = out["logits"].float()
                            # Match sampling temperature in AWR CE so w=1 has ZERO artificial logit sharpening!
                            beh_logits = (raw_logits / max(args.temperature, 1e-4)).masked_fill(~mk, -1e9)
                            beh_logp = F.log_softmax(beh_logits, dim=-1)
                            ce_vec = -beh_logp.gather(1, ac.unsqueeze(1)).squeeze(1)
                            awr_loss = (ce_vec * w_b).mean()

                            logits = raw_logits.masked_fill(~mk, -1e9)
                            logp = F.log_softmax(logits, dim=-1)
                            probs = logp.exp()

                            with torch.no_grad():
                                bc_out = bc_anchor(ob, mk, return_belief=False, return_value=False)
                                bc_logp = F.log_softmax(bc_out["logits"].float().masked_fill(~mk, -1e9), dim=-1)
                                bc_probs = bc_logp.exp()
                            kl_rev = torch.where(mk, probs * (logp - bc_logp), torch.zeros_like(logp)).sum(dim=-1).mean()
                            kl_fwd = torch.where(mk, bc_probs * (bc_logp - logp), torch.zeros_like(logp)).sum(dim=-1).mean()
                            kl_sym = 0.5 * (kl_rev + kl_fwd)

                            b_loss, _, _ = _belief_loss(out, tp_b, wt_b, pos_w)
                            loss = awr_loss + args.kl_coef * kl_sym + args.belief_coef * b_loss

                        scaler.scale(loss).backward()
                        scaler.unscale_(opt_actor)
                        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                        scaler.step(opt_actor)
                        scaler.update()

                        ce_sum += float(awr_loss.item())
                        kl_sum += float(kl_rev.item())
                        bel_sum += float(b_loss.item())
                        n_ab += 1
            t_upd = time.perf_counter() - t_u0
            dt = time.perf_counter() - t0

            rd_d = max(tot_rd, 1)
            row: dict[str, Any] = {
                "iter": it + 1,
                "trajs": n_trajs,
                "steps": n_steps,
                "ev": round(ev, 4),
                "corr": round(corr, 4),
                "win_rate": tot_ag / rd_d,
                "deal_in_rate": tot_hj / rd_d,
                "riichi_rate": tot_ri / rd_d,
                "call_rate": tot_fu / rd_d,
                "awr_ce": ce_sum / max(n_ab, 1),
                "kl_bc": kl_sum / max(n_ab, 1),
                "belief_loss": bel_sum / max(n_ab, 1),
                "v_loss": v_loss_sum / max(n_cb, 1),
                "elapsed_sec": round(dt, 2),
            }
            print(
                f"[AWR-4Seat {it + 1:03d}/{args.iters}] traj={n_trajs} st={n_steps} ev={ev:+.3f}(r={corr:+.2f}) | "
                f"win={row['win_rate']*100:.1f}% di={row['deal_in_rate']*100:.1f}% rii={row['riichi_rate']*100:.1f}% call={row['call_rate']*100:.1f}% | "
                f"ce={row['awr_ce']:.3f} kl={row['kl_bc']:.4f} bel={row['belief_loss']:.3f} "
                f"({dt:.1f}s: sim={t_sim:.1f} parse={t_parse:.1f} eval={t_eval:.1f} upd={t_upd:.1f})",
                flush=True,
            )

            if eval_champ is not None and args.eval_every > 0 and ((it + 1) % args.eval_every == 0 or it + 1 == args.iters):
                eval_chal = MapleNetEngine(
                    copy.deepcopy(actor).eval(),
                    name=f"awr4_it{it + 1}",
                    version=OBS_VERSION,
                    device=device,
                    enable_amp=use_amp,
                    deterministic=True,
                )
                rep = run_one_vs_three(
                    challenger=eval_chal,
                    champion=eval_champ,
                    num_games=args.eval_games,
                    seed_start=args.eval_seed_start,
                    seed_key=args.eval_seed_key,
                )
                print("  EVAL> " + rep.format_summary().replace("\n", "\n  EVAL> "), flush=True)
                row["eval_avg_rank"] = rep.avg_rank
                row["eval_avg_pt"] = rep.avg_pt
                row["eval_deal_in_rate"] = rep.deal_in_rate
                row["eval_call_rate"] = rep.call_rate
                row["eval_tobi_rate"] = rep.tobi_rate

                ep = out_dir / f"iter_{it + 1:04d}_actor.pt"
                _save_actor_only(ep, actor, cfg, {"iter": it + 1, "eval": rep.to_dict()})
                (out_dir / f"arena_iter{it + 1:04d}_{args.eval_games}g.json").write_text(
                    json.dumps(rep.to_dict(), indent=2), encoding="utf-8"
                )
                if eval_belief_fn is not None and belief_cache_p is not None:
                    b_res = eval_belief_fn(ep, belief_cache_p, device=str(device), use_amp=use_amp)
                    row["belief_eval"] = b_res
                    print(
                        f"  BELIEF> tp_bce={b_res['tenpai_bce']:.4f} wt_bce={b_res['waits_bce']:.4f} "
                        f"wt_top1={b_res['waits_top1_hit']*100:.1f}% agree={b_res['top1_agree_vs_bc']*100:.2f}% "
                        f"kl_rev={b_res['kl_rev_vs_bc']:.4f} call_p={b_res['call_prob_model']:.3f}(bc={b_res['call_prob_bc']:.3f})",
                        flush=True,
                    )
                if rep.avg_rank < best_eval_rank or (abs(rep.avg_rank - best_eval_rank) < 1e-6 and rep.avg_pt > best_eval_pt):
                    best_eval_rank = rep.avg_rank
                    best_eval_pt = rep.avg_pt
                    _save_actor_only(out_dir / "best_actor.pt", actor, cfg, {"iter": it + 1, "eval": rep.to_dict()})
                    print(f"  *** NEW BEST at iter {it + 1}: avg_rank={best_eval_rank:.4f}, avg_pt={best_eval_pt:+.2f} ***", flush=True)

            with open(log_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

            del obs_k, inv_k, masks_k, acts_k, tp_t, wt_t, tot_w_t, mc_t, rsc_t
            gc.collect()
    finally:
        cleanup()

    print(f"AWR-4Seat finished: best_eval_rank={best_eval_rank:.4f}, best_eval_pt={best_eval_pt:+.2f}", flush=True)


if __name__ == "__main__":
    main()
