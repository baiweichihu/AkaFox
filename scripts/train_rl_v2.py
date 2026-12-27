#!/usr/bin/env python3
"""Unified RL v2 trainer for AkaFox MapleNet (Route 1: PPO v2, Route 2: Dueling Soft-Q MC-RL, Route 3: High-Leverage Push/Fold)."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any

import torch

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MortalOnnxEngine
from akafox.features import OBS_VERSION
from akafox.grp import GlobalRewardPredictor
from akafox.model import MapleNet, ModelConfig, OracleCritic, count_parameters
from akafox.rl_v2 import ParallelArenaPool, PretrainedOracleCritic, collect_rollouts_v2, mc_value_update, ppo_v2_update


def _parse_pt_table(spec: str) -> tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--pt-table must have 4 comma-separated floats, got: {spec}")
    return (parts[0], parts[1], parts[2], parts[3])


def _save_actor_only(path: Path, actor: MapleNet, cfg: ModelConfig, meta: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"actor": actor.state_dict(), "model_config": cfg.__dict__, "meta": meta}, tmp)
    tmp.replace(path)


def _save_full_ckpt(
    path: Path,
    actor: MapleNet,
    critic: OracleCritic,
    cfg: ModelConfig,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    iteration: int,
    kl_coef: float,
    best_eval_rank: float,
    best_eval_pt: float,
    pool_paths: list[str],
) -> None:
    ckpt = {
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "model_config": cfg.__dict__,
        "opt_actor": opt_actor.state_dict(),
        "opt_critic": opt_critic.state_dict(),
        "scaler": scaler.state_dict(),
        "iter": iteration,
        "kl_coef": kl_coef,
        "best_eval_rank": best_eval_rank,
        "best_eval_pt": best_eval_pt,
        "pool_paths": pool_paths,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def _allocate_games(total: int, weights: list[tuple[str, float]]) -> dict[str, int]:
    total_seeds = max(len(weights), (total + 3) // 4)
    w_sum = sum(w for _, w in weights)
    seeds_map: dict[str, int] = {}
    used = 0
    for idx, (k, w) in enumerate(weights):
        if idx == len(weights) - 1:
            s = max(1, total_seeds - used)
        else:
            s = max(1, round(total_seeds * (w / w_sum)))
            used += s
        seeds_map[k] = s * 4
    return seeds_map


def main() -> None:
    ap = argparse.ArgumentParser(description="AkaFox RL v2 (PPO v2 / Dueling Soft-Q MC-RL / High-Leverage)")
    ap.add_argument("--mode", choices=["ppo", "mc_value"], default="ppo")
    ap.add_argument("--bc-ckpt", required=True, help="Frozen BC anchor checkpoint (also default init)")
    ap.add_argument("--init-actor-ckpt", default="", help="Optional separate actor init checkpoint")
    ap.add_argument("--init-critic-ckpt", default="", help="Optional pre-warmed OracleCritic checkpoint")
    ap.add_argument("--grp-ckpt", required=True)
    ap.add_argument("--mortal4-onnx", default="assets/mortal4/model.onnx")
    ap.add_argument("--mortal3-onnx", default="assets/mortal3/mortal.onnx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--games-per-iter", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--actor-lr", type=float, default=6e-6)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--kl-coef", type=float, default=0.08)
    ap.add_argument("--kl-min", type=float, default=0.04)
    ap.add_argument("--kl-max", type=float, default=0.40)
    ap.add_argument("--kl-target", type=float, default=0.020)
    ap.add_argument("--kl-mode", choices=["reverse", "symmetric", "forward"], default="reverse")
    ap.add_argument("--belief-coef", type=float, default=0.15)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--target-approx-kl", type=float, default=0.015)
    ap.add_argument("--q-tau", type=float, default=0.12)
    ap.add_argument("--mc-blend", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--boltzmann-epsilon", type=float, default=0.05)
    ap.add_argument("--leverage-alpha", type=float, default=0.0)
    ap.add_argument("--pt-table", default="90,45,0,-135")
    ap.add_argument("--critic-warmup-iters", type=int, default=4)
    ap.add_argument("--critic-buffer-iters", type=int, default=4, help="Rolling FIFO buffer size (in iters) for critic/vhead training")
    ap.add_argument("--post-warmup-critic-scale", type=float, default=0.35, help="Multiply critic/vhead LR by this factor after warmup")
    ap.add_argument("--pretrained-critic", action="store_true", help="Initialize OracleCritic from pretrained bc_best trunk + zero-init oracle adapter")
    ap.add_argument("--pool-size", type=int, default=12)
    ap.add_argument("--pool-save-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--eval-seed-start", type=int, default=50000)
    ap.add_argument("--eval-seed-key", type=int, default=20261227)
    ap.add_argument("--belief-cache", default="")
    ap.add_argument("--parse-workers", type=int, default=24)
    ap.add_argument("--seed-base", type=int, default=100000)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "rl_log.jsonl"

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
        init_ckpt = torch.load(args.init_actor_ckpt, map_location="cpu", weights_only=False)
        actor.load_state_dict(init_ckpt["actor"])
    else:
        actor.load_state_dict(bc_ckpt["actor"])

    if args.pretrained_critic:
        critic = PretrainedOracleCritic(bc_anchor).to(device)
    else:
        critic = OracleCritic(cfg).to(device)
    if args.init_critic_ckpt and Path(args.init_critic_ckpt).exists():
        c_ckpt = torch.load(args.init_critic_ckpt, map_location="cpu", weights_only=False)
        critic.load_state_dict(c_ckpt["critic"])
        print(f"Loaded pre-warmed OracleCritic from {args.init_critic_ckpt}", flush=True)

    grp_ckpt = torch.load(args.grp_ckpt, map_location="cpu", weights_only=False)
    grp = GlobalRewardPredictor(hidden_dim=int(grp_ckpt.get("hidden_dim", 128))).to(device).eval()
    grp.load_state_dict(grp_ckpt["model"])
    for p in grp.parameters():
        p.requires_grad_(False)

    # Separate higher LR for value_head in mc_value mode so it converges fast
    if args.mode == "mc_value":
        vhead_ids = {id(p) for p in actor.value_head.parameters()}
        trunk_params = [p for p in actor.parameters() if id(p) not in vhead_ids]
        opt_actor = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": args.actor_lr},
                {"params": list(actor.value_head.parameters()), "lr": args.critic_lr},
            ],
            weight_decay=0.01,
        )
    else:
        opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=0.01)

    if args.pretrained_critic:
        # Higher LR for fresh oracle adapter + value heads, gentle LR for 150k-step pretrained trunk
        fresh_params = [
            p for n, p in critic.named_parameters()
            if n.startswith(("oracle_proj.", "oracle_global.", "value_head.", "round_score_head."))
        ]
        fresh_ids = {id(p) for p in fresh_params}
        trunk_c_params = [p for p in critic.parameters() if id(p) not in fresh_ids]
        opt_critic = torch.optim.AdamW(
            [
                {"params": trunk_c_params, "lr": args.critic_lr * 0.15},
                {"params": fresh_params, "lr": args.critic_lr},
            ],
            weight_decay=0.01,
        )
    else:
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_iter = 0
    kl_now = float(args.kl_coef)
    best_eval_rank = 99.0
    best_eval_pt = float("-inf")
    pool_paths: list[str] = []

    latest_ckpt = out_dir / "rl_latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        opt_actor.load_state_dict(ckpt["opt_actor"])
        opt_critic.load_state_dict(ckpt["opt_critic"])
        scaler.load_state_dict(ckpt["scaler"])
        start_iter = int(ckpt["iter"])
        kl_now = float(ckpt.get("kl_coef", kl_now))
        best_eval_rank = float(ckpt.get("best_eval_rank", best_eval_rank))
        best_eval_pt = float(ckpt.get("best_eval_pt", best_eval_pt))
        pool_paths = [p for p in ckpt.get("pool_paths", []) if Path(p).exists()]
        print(f"Resumed RLv2({args.mode}) iter={start_iter}, kl={kl_now:.4f}, best_rank={best_eval_rank:.4f}", flush=True)

    m4_path = args.mortal4_onnx if (args.mortal4_onnx and Path(args.mortal4_onnx).exists()) else None
    m3_path = args.mortal3_onnx if (args.mortal3_onnx and Path(args.mortal3_onnx).exists()) else None

    print(
        f"RLv2 init: mode={args.mode} actor={count_parameters(actor):,} critic={count_parameters(critic):,} "
        f"games/iter={args.games_per_iter} gamma={args.gamma} pt={pt_table} kl={kl_now}(target={args.kl_target}) "
        f"bel={args.belief_coef} lev={args.leverage_alpha} temp={args.temperature} eps={args.boltzmann_epsilon}",
        flush=True,
    )

    arena_pool = ParallelArenaPool(
        cfg=cfg,
        bc_ckpt_path=args.bc_ckpt,
        mortal4_onnx=m4_path,
        mortal3_onnx=m3_path,
        device=str(device),
        use_amp=use_amp,
        parse_workers=args.parse_workers,
    )
    eval_champ = MortalOnnxEngine(m4_path or m3_path, name="eval_mortal4") if (m4_path or m3_path) else None

    belief_cache_path = Path(args.belief_cache) if args.belief_cache and Path(args.belief_cache).exists() else None
    eval_belief_fn = None
    if belief_cache_path is not None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eval_belief import evaluate_checkpoint as eval_belief_fn

    def _sigterm_handler(signum, frame):
        print(f"Received signal {signum}, shutting down arena_pool cleanly...", flush=True)
        arena_pool.close()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    critic_buffer: list[dict[str, torch.Tensor]] = []
    lr_decayed_post_warmup = False

    try:
        for it in range(start_iter, args.iters):
            t0 = time.perf_counter()
            if (not lr_decayed_post_warmup) and it >= args.critic_warmup_iters and args.post_warmup_critic_scale < 1.0:
                for pg in opt_critic.param_groups:
                    pg["lr"] *= args.post_warmup_critic_scale
                if args.mode == "mc_value" and len(opt_actor.param_groups) > 1:
                    opt_actor.param_groups[1]["lr"] *= args.post_warmup_critic_scale
                lr_decayed_post_warmup = True
                print(f"Post-warmup critic/vhead LR scaled by {args.post_warmup_critic_scale}", flush=True)
            slots: list[tuple[str, float]] = [("self_a", 0.175), ("self_b", 0.175)]
            if m4_path is not None:
                slots.append(("mortal4", 0.25))
            if m3_path is not None:
                slots.append(("mortal3", 0.15))
            slots.append(("bc", 0.15 if pool_paths else 0.25))
            if pool_paths:
                slots.append(("hist", 0.10))
            alloc = _allocate_games(args.games_per_iter, slots)
            hist_p = random.choice(pool_paths) if pool_paths else None

            rollout, rstats = collect_rollouts_v2(
                actor=actor,
                critic=critic,
                grp=grp,
                arena_pool=arena_pool,
                alloc=alloc,
                hist_path=hist_p,
                seed_start=args.seed_base + it * 300,
                device=device,
                use_amp=use_amp,
                temperature=args.temperature,
                boltzmann_epsilon=args.boltzmann_epsilon,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                pt_table=pt_table,
                leverage_alpha=args.leverage_alpha,
            )

            if args.critic_buffer_iters > 1:
                # Subsample max 16k steps (~1.1 GB) per iter so 3-4 iter buffer uses <= 4.5 GB RAM total
                n_cur = int(rollout["mc_returns"].shape[0])
                keep_k = min(n_cur, 16000)
                sub_idx = torch.randperm(n_cur)[:keep_k]
                critic_buffer.append(
                    {
                        "obs": rollout["obs"][sub_idx].clone(),
                        "invisible_obs": rollout["invisible_obs"][sub_idx].clone(),
                        "mc_returns": rollout["mc_returns"][sub_idx].clone(),
                        "round_scores": rollout["round_scores"][sub_idx].clone(),
                    }
                )
                if len(critic_buffer) > args.critic_buffer_iters:
                    critic_buffer.pop(0)

            t_upd0 = time.perf_counter()
            is_warmup = it < args.critic_warmup_iters
            if args.mode == "ppo":
                upd = ppo_v2_update(
                    actor=actor,
                    critic=critic,
                    bc_anchor=bc_anchor,
                    opt_actor=opt_actor,
                    opt_critic=opt_critic,
                    scaler=scaler,
                    rollout=rollout,
                    device=device,
                    use_amp=use_amp,
                    batch_size=args.batch_size,
                    ppo_epochs=args.epochs,
                    clip_eps=args.clip_eps,
                    kl_coef=kl_now,
                    kl_mode=args.kl_mode,
                    belief_coef=args.belief_coef,
                    ent_coef=args.ent_coef,
                    target_approx_kl=args.target_approx_kl,
                    temperature=args.temperature,
                    critic_buffer=critic_buffer if args.critic_buffer_iters > 1 else None,
                    update_actor=not is_warmup,
                )
            else:
                # Freeze trunk during warmup so bc_best policy stays untouched while value_head converges
                for name, p in actor.named_parameters():
                    p.requires_grad_(True if (not is_warmup or name.startswith("value_head.")) else False)
                upd = mc_value_update(
                    actor=actor,
                    critic=critic,
                    bc_anchor=bc_anchor,
                    opt_actor=opt_actor,
                    opt_critic=opt_critic,
                    scaler=scaler,
                    rollout=rollout,
                    device=device,
                    use_amp=use_amp,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    q_tau=args.q_tau,
                    mc_blend=args.mc_blend,
                    kl_coef=kl_now,
                    belief_coef=args.belief_coef,
                    critic_buffer=critic_buffer if args.critic_buffer_iters > 1 else None,
                    warmup_vhead_only=is_warmup,
                )
                for p in actor.parameters():
                    p.requires_grad_(True)
            t_upd = time.perf_counter() - t_upd0

            if not is_warmup and args.kl_target > 0.0:
                cur_kl = upd["kl_bc"]
                if cur_kl > 1.35 * args.kl_target:
                    kl_now = min(args.kl_max, kl_now * 1.25)
                elif cur_kl < 0.65 * args.kl_target:
                    kl_now = max(args.kl_min, kl_now * 0.90)

            dt = time.perf_counter() - t0
            row: dict[str, Any] = {
                "iter": it + 1,
                "mode": args.mode,
                "warmup": is_warmup,
                "kl_coef": round(kl_now, 5),
                "t_upd": round(t_upd, 2),
                "elapsed_sec": round(dt, 2),
                **rstats,
                **upd,
            }

            ev_str = (
                f"vEv={rstats['vhead_ev']:+.3f}(r={rstats['vhead_corr']:+.2f})"
                if args.mode == "mc_value"
                else f"ev={rstats['explained_var']:+.3f}(r={rstats['critic_corr']:+.2f} cA={rstats['call_adv_mean']:+.3f}/pA={rstats['pass_adv_mean']:+.3f})"
            )
            print(
                f"[RLv2/{args.mode} {it + 1:03d}/{args.iters}] "
                f"g={int(rstats['games_played'])} st={int(rstats['num_steps'])} "
                f"pt={rstats['mean_ep_pt']:+.1f} rk={rstats['mean_ep_rank']:.3f} {ev_str} | "
                f"win={rstats['win_rate']*100:.1f}% di={rstats['deal_in_rate']*100:.1f}% "
                f"rii={rstats['riichi_rate']*100:.1f}% call={rstats['call_rate']*100:.1f}% | "
                f"kl={upd['kl_bc']:.4f}(c={kl_now:.3f}) bel={upd['belief_loss']:.3f} "
                f"({dt:.1f}s: sim={rstats['t_sim']:.1f} parse={rstats['t_parse']:.1f} eval={rstats['t_eval']:.1f} upd={t_upd:.1f})",
                flush=True,
            )

            if not is_warmup and args.pool_save_every > 0 and (it + 1) % args.pool_save_every == 0:
                snap_p = snap_dir / f"iter_{it + 1:04d}_actor.pt"
                _save_actor_only(snap_p, actor, cfg, {"iter": it + 1, "mode": args.mode})
                if len(pool_paths) < args.pool_size:
                    pool_paths.append(str(snap_p))
                else:
                    drop_idx = random.randint(3, len(pool_paths) - 2)
                    pool_paths[drop_idx] = str(snap_p)

            if eval_champ is not None and args.eval_every > 0 and ((it + 1) % args.eval_every == 0 or it + 1 == args.iters):
                eval_chal = MapleNetEngine(
                    copy.deepcopy(actor).eval(),
                    name=f"rlv2_{args.mode}_it{it + 1}",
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
                row["eval_rank_ci95"] = rep.avg_rank_ci95
                row["eval_avg_pt"] = rep.avg_pt
                row["eval_pt_ci95"] = rep.avg_pt_ci95
                row["eval_win_rate"] = rep.win_rate
                row["eval_deal_in_rate"] = rep.deal_in_rate
                row["eval_call_rate"] = rep.call_rate
                row["eval_tobi_rate"] = rep.tobi_rate

                eval_actor_p = out_dir / f"iter_{it + 1:04d}_actor.pt"
                _save_actor_only(eval_actor_p, actor, cfg, {"iter": it + 1, "eval": rep.to_dict()})
                (out_dir / f"arena_iter{it + 1:04d}_{args.eval_games}g.json").write_text(
                    json.dumps(rep.to_dict(), indent=2), encoding="utf-8"
                )

                if eval_belief_fn is not None and belief_cache_path is not None:
                    b_res = eval_belief_fn(eval_actor_p, belief_cache_path, device=str(device), use_amp=use_amp)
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

            if args.save_every > 0 and ((it + 1) % args.save_every == 0 or it + 1 == args.iters):
                _save_full_ckpt(
                    latest_ckpt, actor, critic, cfg, opt_actor, opt_critic, scaler,
                    it + 1, kl_now, best_eval_rank, best_eval_pt, pool_paths
                )

            # Free large rollout tensors before next iteration to keep container RAM flat
            del rollout
            gc.collect()
    finally:
        arena_pool.close()

    print(f"RLv2({args.mode}) finished: best_eval_rank={best_eval_rank:.4f}, best_eval_pt={best_eval_pt:+.2f}", flush=True)


if __name__ == "__main__":
    main()
