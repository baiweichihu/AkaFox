#!/usr/bin/env python3
"""Stage 2: Self-play PPO with Asymmetric Oracle Critic, GRP PBRS, KL anchor, and Opponent Pool."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from akafox.arena import run_one_vs_three
from akafox.engines import MapleNetEngine, MortalOnnxEngine
from akafox.features import OBS_VERSION
from akafox.grp import GlobalRewardPredictor
from akafox.model import MapleNet, ModelConfig, OracleCritic, count_parameters
from akafox.ppo import collect_selfplay_rollouts, ppo_update_epoch


def save_ppo_checkpoint(
    out_dir: Path,
    actor: MapleNet,
    critic: OracleCritic,
    cfg: ModelConfig,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    iteration: int,
    best_avg_pt: float,
    pool_paths: list[str],
    tag: str = "latest",
) -> Path:
    ckpt = {
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "model_config": cfg.__dict__,
        "opt_actor": opt_actor.state_dict(),
        "opt_critic": opt_critic.state_dict(),
        "scaler": scaler.state_dict(),
        "iter": iteration,
        "best_avg_pt": best_avg_pt,
        "pool_paths": pool_paths,
        "rng_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        ckpt["rng_cuda"] = torch.cuda.get_rng_state_all()

    if tag == "latest":
        path = out_dir / "ppo_latest.pt"
    elif tag == "best":
        path = out_dir / "ppo_best.pt"
    else:
        snap_dir = out_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        path = snap_dir / f"iter_{iteration:04d}.pt"

    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 PPO + Oracle Critic + GRP PBRS")
    ap.add_argument("--bc-ckpt", required=True, help="Path to Stage 1b BC checkpoint")
    ap.add_argument("--grp-ckpt", required=True, help="Path to Stage 1a GRP checkpoint")
    ap.add_argument("--mortal-onnx", default="assets/mortal3/mortal.onnx")
    ap.add_argument("--out-dir", default="runs/ppo_proto")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--games-per-iter", type=int, default=8, help="Multiple of 4 (split across opponents)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--actor-lr", type=float, default=1e-5)
    ap.add_argument("--critic-lr", type=float, default=5e-5)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--kl-min", type=float, default=0.01)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--critic-warmup-iters", type=int, default=1)
    ap.add_argument("--pool-size", type=int, default=6)
    ap.add_argument("--pool-save-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-games", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    # Load BC checkpoint -> Actor + frozen BC anchor
    bc_ckpt = torch.load(args.bc_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**bc_ckpt["model_config"])
    actor = MapleNet(cfg).to(device)
    actor.load_state_dict(bc_ckpt["actor"])

    bc_anchor = MapleNet(cfg).to(device).eval()
    bc_anchor.load_state_dict(bc_ckpt["actor"])
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    critic = OracleCritic(cfg).to(device)

    # Load GRP
    grp_ckpt = torch.load(args.grp_ckpt, map_location="cpu", weights_only=False)
    grp = GlobalRewardPredictor(hidden_dim=int(grp_ckpt.get("hidden_dim", 128))).to(device).eval()
    grp.load_state_dict(grp_ckpt["model"])
    for p in grp.parameters():
        p.requires_grad_(False)

    print(
        f"PPO init: actor={count_parameters(actor):,}, critic={count_parameters(critic):,}, "
        f"device={device}, amp={use_amp}",
        flush=True,
    )

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=args.actor_lr, weight_decay=0.01)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_iter = 0
    best_avg_pt = float("-inf")
    pool_paths: list[str] = []
    history: list[dict[str, float]] = []

    latest_ckpt = out_dir / "ppo_latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        opt_actor.load_state_dict(ckpt["opt_actor"])
        opt_critic.load_state_dict(ckpt["opt_critic"])
        scaler.load_state_dict(ckpt["scaler"])
        start_iter = int(ckpt["iter"])
        best_avg_pt = float(ckpt.get("best_avg_pt", float("-inf")))
        pool_paths = [p for p in ckpt.get("pool_paths", []) if Path(p).exists()]
        if "rng_cpu" in ckpt:
            torch.set_rng_state(ckpt["rng_cpu"])
        if device.type == "cuda" and "rng_cuda" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        log_file = out_dir / "ppo_log.json"
        if log_file.exists():
            history = json.loads(log_file.read_text(encoding="utf-8"))
        print(f"Resumed PPO from iter={start_iter}, pool={len(pool_paths)}, best_avg_pt={best_avg_pt:.2f}", flush=True)

    mortal_engine = (
        MortalOnnxEngine(args.mortal_onnx, name="pool_mortal")
        if args.mortal_onnx and Path(args.mortal_onnx).exists()
        else None
    )
    bc_engine = MapleNetEngine(
        bc_anchor, name="pool_bc", version=OBS_VERSION, device=device, enable_amp=use_amp, deterministic=False
    )

    def build_opponent_list(it: int) -> list[Any]:
        opps: list[Any] = [
            MapleNetEngine(
                copy.deepcopy(actor).eval(),
                name=f"pool_self_{it}",
                version=OBS_VERSION,
                device=device,
                enable_amp=use_amp,
                deterministic=False,
                temperature=args.temperature,
            )
        ]
        # Add a historical checkpoint or BC / Mortal for diversity
        if pool_paths:
            snap_path = random.choice(pool_paths)
            snap_ckpt = torch.load(snap_path, map_location="cpu", weights_only=False)
            snap_m = MapleNet(cfg).to(device).eval()
            snap_m.load_state_dict(snap_ckpt["actor"])
            opps.append(
                MapleNetEngine(
                    snap_m,
                    name=f"pool_hist_{Path(snap_path).stem}",
                    version=OBS_VERSION,
                    device=device,
                    enable_amp=use_amp,
                    deterministic=False,
                )
            )
        elif mortal_engine is not None:
            opps.append(mortal_engine)
        else:
            opps.append(bc_engine)
        return opps

    for it in range(start_iter, args.iters):
        t0 = time.perf_counter()
        opponents = build_opponent_list(it)
        games_each = max(4, ((args.games_per_iter // len(opponents)) + 3) // 4 * 4)

        rollout, roll_stats = collect_selfplay_rollouts(
            actor=actor,
            critic=critic,
            grp=grp,
            opponent_engines=opponents,
            num_games_per_opponent=games_each,
            seed_start=60000 + it * 100,
            device=device,
            use_amp=use_amp,
            temperature=args.temperature,
        )

        # Linearly anneal KL coef from kl_coef -> kl_min
        frac = float(it) / float(max(args.iters - 1, 1))
        kl_now = args.kl_coef + frac * (args.kl_min - args.kl_coef)
        update_actor = it >= args.critic_warmup_iters

        upd = ppo_update_epoch(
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
            ppo_epochs=args.ppo_epochs,
            clip_eps=args.clip_eps,
            kl_coef=kl_now,
            ent_coef=args.ent_coef,
            update_actor=update_actor,
        )

        dt = time.perf_counter() - t0
        row = {
            "iter": it + 1,
            "update_actor": float(update_actor),
            "kl_coef": kl_now,
            "elapsed_sec": round(dt, 2),
            **roll_stats,
            **upd,
        }
        print(
            f"[PPO iter {it + 1:03d}/{args.iters}] games={int(roll_stats['games_played'])} "
            f"steps={int(roll_stats['num_steps'])} ep_pt={roll_stats['mean_ep_pt']:+.1f} "
            f"v_loss={upd['value_loss']:.4f} sc_loss={upd['score_loss']:.4f} "
            f"p_loss={upd['policy_loss']:+.4f} kl_bc={upd['kl_bc']:.4f} ent={upd['entropy']:.4f} ({dt:.1f}s)",
            flush=True,
        )

        if (it + 1) % args.pool_save_every == 0:
            snap_p = save_ppo_checkpoint(
                out_dir, actor, critic, cfg, opt_actor, opt_critic, scaler, it + 1, best_avg_pt, pool_paths, tag="snap"
            )
            pool_paths.append(str(snap_p))
            if len(pool_paths) > args.pool_size:
                pool_paths = pool_paths[-args.pool_size :]

        if mortal_engine is not None and args.eval_every > 0 and ((it + 1) % args.eval_every == 0 or it + 1 == args.iters):
            eval_chal = MapleNetEngine(
                copy.deepcopy(actor).eval(),
                name=f"ppo_iter_{it + 1}",
                version=OBS_VERSION,
                device=device,
                enable_amp=use_amp,
                deterministic=True,
            )
            rep = run_one_vs_three(
                challenger=eval_chal,
                champion=mortal_engine,
                num_games=args.eval_games,
                seed_start=90000,
                seed_key=20261208,
            )
            print("  " + rep.format_summary().replace("\n", "\n  "), flush=True)
            row["arena_avg_rank"] = rep.avg_rank
            row["arena_avg_pt"] = rep.avg_pt
            if rep.avg_pt > best_avg_pt:
                best_avg_pt = rep.avg_pt
                save_ppo_checkpoint(
                    out_dir, actor, critic, cfg, opt_actor, opt_critic, scaler, it + 1, best_avg_pt, pool_paths, tag="best"
                )

        history.append(row)
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            save_ppo_checkpoint(
                out_dir, actor, critic, cfg, opt_actor, opt_critic, scaler, it + 1, best_avg_pt, pool_paths, tag="latest"
            )

    (out_dir / "ppo_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"PPO finished at iter={args.iters}, best_avg_pt={best_avg_pt:.2f}", flush=True)


if __name__ == "__main__":
    main()
