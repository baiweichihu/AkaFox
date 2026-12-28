#!/usr/bin/env python3
"""MapleNet v2 Hierarchical BC + Belief + Opponent-Threat + Stance Trainer.

Supports:
  - Per-sample Bot Rating weighting (`weights.npy` from RiichiLab shards)
  - Rule-Tree Disagreement hard-step boosting (`--rule-disagree-boost`, e.g. 2.0x)
  - Critical offense/defense boosting (`--crit-defense-boost`, e.g. 1.5x)
  - Full Stage-1 deep supervision: tenpai, waits, opp_progress, opp_threat
  - Light Stage-2 structural stance guidance (Push / Pivot / Fold)
  - Optional v1 teacher KL anchor (`--teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt`)
  - Granular validation breakdown: `val_acc_all`, `val_acc_hard` (rule-tree disagreement),
    `val_acc_routine`, `val_acc_defense`, `val_acc_disc`, `val_acc_non`.

Usage (4090 / 4090D full run):
  PYTHONPATH=src python scripts/train_bc_v2.py \
      --data-dir data/riichilab_v2_shards \
      --out-dir runs/maplenet_v2_riichilab \
      --preset default --batch-size 256 --max-steps 120000 \
      --lr 3e-4 --warmup-steps 2000 --amp --compile \
      --rule-disagree-boost 2.0 --crit-defense-boost 1.5 \
      --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt --teacher-kl 0.05
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from akafox.dataset import RiichiLabStreamingDataset, ShardedDecisionDataset, discover_shards
from akafox.engines import load_maplenet_checkpoint
from akafox.features import CRIT_HIGH_OPP_THREAT, CRIT_OPP_TENPAI
from akafox.model import count_parameters
from akafox.model_v2 import MapleNetV2, MapleNetV2Config


def _build_weak_stance_targets(
    action: torch.Tensor,
    tenpai: torch.Tensor,
    waits: torch.Tensor,
    opp_threat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constructs weak structural stance targets (0=Push, 1=Pivot, 2=Fold) & active mask.

    Only activates when at least one opponent poses real pressure (`any_tenpai` or
    `max_threat >= 0.60`), leaving routine low-threat turns completely unconstrained.
    """
    bsz = action.shape[0]
    device = action.device
    any_tenpai = (tenpai > 0.5).any(dim=-1)
    max_threat = opp_threat.max(dim=-1).values
    active = any_tenpai | (max_threat >= 0.60)

    targets = torch.full((bsz,), 1, dtype=torch.long, device=device)  # default Pivot (1)
    # Check whether discarded tile is an opponent wait (pushing directly into live wait)
    is_disc = action < 37
    tile_idx = torch.where(
        action < 34,
        action.clamp(0, 33),
        torch.where(
            action == 34,
            torch.tensor(4, device=device),
            torch.where(action == 35, torch.tensor(13, device=device), torch.tensor(22, device=device)),
        ),
    )
    any_wait_on_tile = (waits.max(dim=1).values > 0.5)  # (B, 34)
    pushed_wait = is_disc & any_wait_on_tile.gather(1, tile_idx.unsqueeze(1)).squeeze(1)

    # Clear Push: declaring riichi (37), calling (38..42), agari (43), or pushing a live wait
    is_push = (action == 37) | ((action >= 38) & (action <= 43)) | pushed_wait
    # Clear Fold: passing (45) or discarding non-wait safe tile under high threat (>=0.75) + tenpai
    is_fold = ((action == 45) | (is_disc & ~pushed_wait)) & any_tenpai & (max_threat >= 0.75)

    targets = torch.where(is_fold, torch.tensor(2, device=device), targets)
    targets = torch.where(is_push, torch.tensor(0, device=device), targets)
    return targets, active.float()


def compute_v2_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    rule_disagree_boost: float = 2.0,
    crit_defense_boost: float = 1.5,
    tenpai_coef: float = 0.25,
    waits_coef: float = 0.50,
    progress_coef: float = 0.15,
    threat_coef: float = 0.20,
    stance_coef: float = 0.05,
    teacher_logits: torch.Tensor | None = None,
    teacher_kl_coef: float = 0.0,
    teacher_temp: float = 1.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = out["logits"].float()
    action = batch["action"]
    tenpai = batch["tenpai"]
    waits = batch["waits"]
    opp_progress = batch["opp_progress"]
    opp_threat = batch["opp_threat"]
    base_weight = batch["weight"].float()
    crit_mask = batch["critical_mask"]
    rule_disagree = batch["rule_disagree"]
    has_opp_threat = batch["has_opp_threat"].float()

    # Composite per-sample policy weight: Bot Rating x Rule-Tree Disagreement x Critical Defense
    is_defense = ((crit_mask & (CRIT_OPP_TENPAI | CRIT_HIGH_OPP_THREAT)) > 0).float()
    is_rule_hard = (rule_disagree > 0).float()

    sample_w = base_weight
    if rule_disagree_boost > 1.0:
        sample_w = sample_w * (1.0 + (rule_disagree_boost - 1.0) * is_rule_hard)
    if crit_defense_boost > 1.0:
        sample_w = sample_w * (1.0 + (crit_defense_boost - 1.0) * is_defense)
    norm_w = sample_w / sample_w.mean().clamp_min(1e-6)

    ce_per_sample = F.cross_entropy(logits, action, reduction="none")
    policy_loss = (ce_per_sample * norm_w).mean()

    # Optional v1 Teacher KL anchor (regularizes rare situations without overriding elite bots)
    kl_loss = torch.tensor(0.0, device=logits.device)
    if teacher_logits is not None and teacher_kl_coef > 0.0:
        t_log_p = F.log_softmax(teacher_logits.float() / teacher_temp, dim=-1)
        s_log_p = F.log_softmax(logits / teacher_temp, dim=-1)
        kl_loss = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="batchmean") * (teacher_temp ** 2)

    # Stage-1 Deep Supervision: tenpai, waits, opp_progress, opp_threat
    tenpai_loss = F.binary_cross_entropy_with_logits(out["tenpai_logits"].float(), tenpai)

    tenpai_mask = tenpai.unsqueeze(-1)
    denom = (tenpai_mask.sum() * waits.shape[-1]).clamp_min(1.0)
    pos_w = torch.tensor(8.0, device=logits.device, dtype=torch.float32)
    waits_bce = F.binary_cross_entropy_with_logits(
        out["waits_logits"].float(), waits, pos_weight=pos_w, reduction="none"
    )
    waits_loss = (waits_bce * tenpai_mask).sum() / denom

    threat_mask = has_opp_threat.unsqueeze(-1)
    threat_denom = (threat_mask.sum() * 3.0).clamp_min(1.0)
    prog_loss = (
        F.smooth_l1_loss(out["opp_progress"].float(), opp_progress, reduction="none") * threat_mask
    ).sum() / threat_denom
    threat_loss = (
        F.binary_cross_entropy_with_logits(out["opp_threat_logits"].float(), opp_threat, reduction="none")
        * threat_mask
    ).sum() / threat_denom

    # Stage-2 Light Structural Stance Guidance
    stance_targets, stance_active = _build_weak_stance_targets(action, tenpai, waits, opp_threat)
    stance_ce = F.cross_entropy(out["stance_logits"].float(), stance_targets, reduction="none")
    stance_loss = (stance_ce * stance_active).sum() / stance_active.sum().clamp_min(1.0)

    total = (
        policy_loss
        + teacher_kl_coef * kl_loss
        + tenpai_coef * tenpai_loss
        + waits_coef * waits_loss
        + progress_coef * prog_loss
        + threat_coef * threat_loss
        + stance_coef * stance_loss
    )

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        correct = (preds == action).float()
        acc_all = float(correct.mean().item())
        is_disc = action < 37
        acc_disc = float(correct[is_disc].mean().item()) if is_disc.any() else 0.0
        is_non = ~is_disc
        acc_non = float(correct[is_non].mean().item()) if is_non.any() else 0.0
        hard_b = rule_disagree > 0
        acc_hard = float(correct[hard_b].mean().item()) if hard_b.any() else -1.0
        def_b = (crit_mask & (CRIT_OPP_TENPAI | CRIT_HIGH_OPP_THREAT)) > 0
        acc_def = float(correct[def_b].mean().item()) if def_b.any() else -1.0

    metrics = {
        "loss": float(total.item()),
        "policy_loss": float(policy_loss.item()),
        "kl_loss": float(kl_loss.item()),
        "tenpai_loss": float(tenpai_loss.item()),
        "waits_loss": float(waits_loss.item()),
        "prog_loss": float(prog_loss.item()),
        "threat_loss": float(threat_loss.item()),
        "stance_loss": float(stance_loss.item()),
        "acc_all": acc_all,
        "acc_disc": acc_disc,
        "acc_non": acc_non,
        "acc_hard": acc_hard,
        "acc_def": acc_def,
    }
    return total, metrics


@torch.inference_mode()
def evaluate_v2(
    model: MapleNetV2,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype = torch.float16,
    max_batches: int = 0,
    rule_disagree_boost: float = 2.0,
    crit_defense_boost: float = 1.5,
) -> dict[str, float]:
    model.eval()
    sums = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "tenpai_loss": 0.0,
        "waits_loss": 0.0,
        "prog_loss": 0.0,
        "threat_loss": 0.0,
        "stance_loss": 0.0,
    }
    c_all = t_all = 0
    c_disc = t_disc = 0
    c_non = t_non = 0
    c_hard = t_hard = 0
    c_rout = t_rout = 0
    c_def = t_def = 0

    for b_idx, batch in enumerate(val_loader):
        if max_batches and b_idx >= max_batches:
            break
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch_dev["obs"] = batch_dev["obs"].float()

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch_dev["obs"], batch_dev["mask"], return_belief=True, return_value=False)
            _, m = compute_v2_losses(
                out,
                batch_dev,
                rule_disagree_boost=rule_disagree_boost,
                crit_defense_boost=crit_defense_boost,
            )

        action = batch_dev["action"]
        bsz = int(action.shape[0])
        for k in sums:
            sums[k] += m[k] * bsz

        preds = out["logits"].argmax(dim=-1)
        eq = preds == action
        c_all += int(eq.sum().item())
        t_all += bsz

        is_disc = action < 37
        if is_disc.any():
            c_disc += int(eq[is_disc].sum().item())
            t_disc += int(is_disc.sum().item())
        is_non = ~is_disc
        if is_non.any():
            c_non += int(eq[is_non].sum().item())
            t_non += int(is_non.sum().item())

        hard_b = batch_dev["rule_disagree"] > 0
        if hard_b.any():
            c_hard += int(eq[hard_b].sum().item())
            t_hard += int(hard_b.sum().item())
        rout_b = ~hard_b
        if rout_b.any():
            c_rout += int(eq[rout_b].sum().item())
            t_rout += int(rout_b.sum().item())

        def_b = (batch_dev["critical_mask"] & (CRIT_OPP_TENPAI | CRIT_HIGH_OPP_THREAT)) > 0
        if def_b.any():
            c_def += int(eq[def_b].sum().item())
            t_def += int(def_b.sum().item())

    denom = max(t_all, 1)
    return {
        "val_loss": sums["loss"] / denom,
        "val_policy_loss": sums["policy_loss"] / denom,
        "val_tenpai_loss": sums["tenpai_loss"] / denom,
        "val_waits_loss": sums["waits_loss"] / denom,
        "val_prog_loss": sums["prog_loss"] / denom,
        "val_threat_loss": sums["threat_loss"] / denom,
        "val_stance_loss": sums["stance_loss"] / denom,
        "val_acc_all": c_all / denom,
        "val_acc_disc": c_disc / max(t_disc, 1),
        "val_acc_non": c_non / max(t_non, 1),
        "val_acc_hard": (c_hard / t_hard) if t_hard > 0 else 0.0,
        "val_acc_routine": (c_rout / t_rout) if t_rout > 0 else 0.0,
        "val_acc_defense": (c_def / t_def) if t_def > 0 else 0.0,
        "val_n_hard": t_hard,
        "val_n_defense": t_def,
    }


def save_v2_checkpoint(
    out_dir: Path,
    model: MapleNetV2,
    cfg: MapleNetV2Config,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    tag: str = "latest",
) -> Path:
    raw_model = getattr(model, "_orig_mod", model)
    ckpt = {
        "arch": MapleNetV2.ARCH_NAME,
        "actor": raw_model.state_dict(),
        "model_config": cfg.__dict__,
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "rng_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        ckpt["rng_cuda"] = torch.cuda.get_rng_state_all()

    if tag == "latest":
        path = out_dir / "ckpt_latest.pt"
    elif tag == "best":
        path = out_dir / "ckpt_best.pt"
        # Also write lightweight actor-only weight file for direct inference/eval
        actor_only = {
            "arch": MapleNetV2.ARCH_NAME,
            "actor": raw_model.state_dict(),
            "model_config": cfg.__dict__,
            "step": step,
            "best_val_loss": best_val_loss,
        }
        tmp_actor = out_dir / "maplenet_v2_best_actor.pt.tmp"
        torch.save(actor_only, tmp_actor)
        tmp_actor.replace(out_dir / "maplenet_v2_best_actor.pt")
    else:
        snap_dir = out_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        path = snap_dir / f"step_{step:05d}.pt"

    tmp_path = path.with_suffix(".tmp")
    torch.save(ckpt, tmp_path)
    tmp_path.replace(path)
    return path


def _extract_actor_state_dict(ckpt: object) -> dict[str, torch.Tensor]:
    """Extracts a clean actor state_dict from a v2/v1 checkpoint or raw state_dict."""
    if isinstance(ckpt, dict):
        if "actor" in ckpt and isinstance(ckpt["actor"], dict):
            sd = ckpt["actor"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
        else:
            sd = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint object type: {type(ckpt)!r}")

    if sd and all(isinstance(k, str) and k.startswith("_orig_mod.") for k in sd):
        sd = {k[len("_orig_mod.") :]: v for k, v in sd.items()}
    return sd


def load_init_weights(model: torch.nn.Module, ckpt_path: str | Path) -> dict[str, object]:
    """Warm-starts only the actor weights from a checkpoint without touching optimizer/step."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"--init-from checkpoint not found: {p}")
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    sd = _extract_actor_state_dict(ckpt)
    getattr(model, "_orig_mod", model).load_state_dict(sd, strict=True)
    meta: dict[str, object] = {"path": str(p)}
    if isinstance(ckpt, dict):
        if "step" in ckpt:
            meta["source_step"] = int(ckpt["step"])
        if "arch" in ckpt:
            meta["source_arch"] = ckpt["arch"]
        if "best_val_loss" in ckpt:
            meta["source_best_val_loss"] = float(ckpt["best_val_loss"])
    return meta


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _lr_schedule(step: int, max_steps: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(max_steps - warmup, 1)
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MapleNet v2 on weighted RiichiLab shards or streaming ZIPs")
    ap.add_argument("--data-dir", default="", help="Shards root containing train/ and val/ (offline mode)")
    ap.add_argument("--riichilab-raw-dir", default="", help="RiichiLab daily ZIP dir for streaming training")
    ap.add_argument("--leaderboard", default="", help="Path to leaderboard_full.json (required in streaming mode)")
    ap.add_argument("--rule-tree", default="", help="Optional rule_tree JSON path for streaming rule_disagree")
    ap.add_argument("--val-data-dir", default="", help="Validation shards root (dir with val/ or direct shard_* dirs)")
    ap.add_argument("--min-rating", type=float, default=1880.0, help="Min bot rating in streaming mode")
    ap.add_argument("--min-games", type=int, default=50, help="Min leaderboard games in streaming mode")
    ap.add_argument("--val-ratio", type=float, default=0.03, help="Deterministic val split ratio in streaming mode")
    ap.add_argument("--shuffle-buffer", type=int, default=16384, help="Per-worker shuffle buffer in streaming mode")
    ap.add_argument("--seed", type=int, default=0, help="Base seed for streaming shuffle (offset by step on --resume)")
    ap.add_argument("--out-dir", default="runs/maplenet_v2")
    ap.add_argument("--preset", choices=["default", "small", "tiny"], default="default")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--rule-disagree-boost", type=float, default=2.0, help="Multiplier for rule-tree disagreement steps")
    ap.add_argument("--crit-defense-boost", type=float, default=1.5, help="Multiplier for opponent-tenpai/high-threat steps")
    ap.add_argument("--teacher-ckpt", default="", help="Optional v1/v2 teacher checkpoint for KL anchoring")
    ap.add_argument("--teacher-kl", type=float, default=0.0, help="KL weight toward teacher logits")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-max-batches", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--snapshot-every", type=int, default=0, help="Save snapshots/step_XXXXX.pt every N steps (0=off)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast with GradScaler disabled")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--init-from",
        default="",
        help="Warm-start actor weights from a checkpoint (fresh optimizer/step; ignored if --resume hits ckpt_latest.pt)",
    )
    args = ap.parse_args()

    streaming_mode = bool(args.riichilab_raw_dir)
    if not streaming_mode and not args.data_dir:
        ap.error("Either --data-dir or --riichilab-raw-dir must be specified.")
    if streaming_mode and not args.leaderboard:
        ap.error("--leaderboard is required when --riichilab-raw-dir is set.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    use_amp = bool((args.amp or args.bf16) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)
    pin_mem = device.type == "cuda"

    cfg = MapleNetV2Config.from_preset(args.preset)
    model = MapleNetV2(cfg).to(device)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)  # type: ignore[assignment]

    teacher = None
    if args.teacher_ckpt and args.teacher_kl > 0.0:
        teacher = load_maplenet_checkpoint(args.teacher_ckpt, device=device)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[TEACHER] Loaded KL anchor {args.teacher_ckpt} (kl={args.teacher_kl})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    step = 0
    best_val_loss = float("inf")
    log_rows: list[dict[str, float]] = []

    latest_path = out_dir / "ckpt_latest.pt"
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        getattr(model, "_orig_mod", model).load_state_dict(ckpt["actor"])
        opt.load_state_dict(ckpt["optimizer"])
        if use_scaler and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        if "rng_cpu" in ckpt:
            torch.set_rng_state(ckpt["rng_cpu"])
        if device.type == "cuda" and "rng_cuda" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        log_file = out_dir / "train_log.json"
        if log_file.exists():
            log_rows = json.loads(log_file.read_text(encoding="utf-8"))
        print(f"[RESUME] Resumed from step={step}, best_val_loss={best_val_loss:.4f}", flush=True)
        if args.init_from:
            print(f"[RESUME] Ignoring --init-from={args.init_from} because ckpt_latest.pt was resumed.", flush=True)
    elif args.init_from:
        init_meta = load_init_weights(model, args.init_from)
        src_step = init_meta.get("source_step", "?")
        src_val = init_meta.get("source_best_val_loss", "?")
        print(
            f"[INIT-FROM] Warm-started actor weights from {args.init_from} "
            f"(source_step={src_step}, source_best_val_loss={src_val}; fresh optimizer/step=0)",
            flush=True,
        )

    loader_kw: dict[str, object] = {
        "pin_memory": pin_mem,
        "persistent_workers": (args.num_workers > 0),
    }
    if args.num_workers > 0:
        loader_kw["prefetch_factor"] = 4

    stream_seed = args.seed + step
    if streaming_mode:
        train_ds: ShardedDecisionDataset | RiichiLabStreamingDataset = RiichiLabStreamingDataset(
            raw_dir=args.riichilab_raw_dir,
            leaderboard_path=args.leaderboard,
            rule_tree_path=args.rule_tree or None,
            split="train",
            val_ratio=args.val_ratio,
            min_rating=args.min_rating,
            min_games=args.min_games,
            shuffle_buffer=args.shuffle_buffer,
            skip_forced=True,
            infinite=True,
            seed=stream_seed,
        )
    else:
        train_shards = discover_shards(args.data_dir, "train")
        train_ds = ShardedDecisionDataset(train_shards, load_oracle=False)

    if isinstance(train_ds, IterableDataset):
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=True,
            **loader_kw,  # type: ignore[arg-type]
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=len(train_ds) >= args.batch_size,
            **loader_kw,  # type: ignore[arg-type]
        )

    val_root = args.val_data_dir or args.data_dir
    val_shards = discover_shards(val_root, "val") if val_root else []
    if not val_shards and args.val_data_dir:
        val_dir_path = Path(args.val_data_dir)
        if val_dir_path.is_dir():
            val_shards = sorted(
                p for p in val_dir_path.iterdir() if p.is_dir() and (p / "meta.json").exists()
            )
    val_workers = min(args.num_workers, 2)
    val_loader = (
        DataLoader(
            ShardedDecisionDataset(val_shards, load_oracle=False),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=pin_mem,
            persistent_workers=(val_workers > 0),
        )
        if val_shards
        else None
    )

    if isinstance(train_ds, RiichiLabStreamingDataset):
        data_desc = (
            f"mode=streaming zips={len(train_ds.zip_files)} games={train_ds.num_games:,} "
            f"seed={stream_seed} buf={args.shuffle_buffer}"
        )
    else:
        data_desc = f"mode=shards train_samples={len(train_ds):,}"
    amp_desc = f"{'bf16' if use_bf16 else ('fp16' if use_amp else 'off')}"
    print(
        f"MapleNetV2 preset={args.preset} params={count_parameters(model):,} "
        f"{data_desc} val_shards={len(val_shards)} "
        f"rule_boost={args.rule_disagree_boost}x def_boost={args.crit_defense_boost}x "
        f"device={device} amp={amp_desc} scaler={use_scaler}",
        flush=True,
    )

    train_iter = iter(train_loader)
    t_start = time.perf_counter()
    model.train()

    while step < args.max_steps:
        lr_now = _lr_schedule(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_metrics: dict[str, float] = {}

        for _ in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            batch_dev["obs"] = batch_dev["obs"].float()

            t_logits = None
            if teacher is not None:
                with torch.inference_mode(), torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    t_logits = teacher(batch_dev["obs"], batch_dev["mask"], return_belief=False, return_value=False)[
                        "logits"
                    ]

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch_dev["obs"], batch_dev["mask"], return_belief=True, return_value=False)
                loss, m = compute_v2_losses(
                    out,
                    batch_dev,
                    rule_disagree_boost=args.rule_disagree_boost,
                    crit_defense_boost=args.crit_defense_boost,
                    teacher_logits=t_logits,
                    teacher_kl_coef=args.teacher_kl,
                )
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            step_metrics = m

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            dt = time.perf_counter() - t_start
            row = {"step": step, "lr": lr_now, "elapsed_s": round(dt, 2), **step_metrics}
            log_rows.append(row)
            print(
                f"step={step:6d}/{args.max_steps} lr={lr_now:.2e} "
                f"loss={m['loss']:.4f} pol={m['policy_loss']:.4f} "
                f"tp={m['tenpai_loss']:.4f} wt={m['waits_loss']:.4f} "
                f"thr={m['threat_loss']:.4f} st={m['stance_loss']:.4f} "
                f"acc={m['acc_all']:.3f} hard={m['acc_hard']:.3f} def={m['acc_def']:.3f}",
                flush=True,
            )

        if val_loader is not None and (step % args.eval_every == 0 or step == args.max_steps):
            val_m = evaluate_v2(
                model,
                val_loader,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_batches=args.eval_max_batches,
                rule_disagree_boost=args.rule_disagree_boost,
                crit_defense_boost=args.crit_defense_boost,
            )
            model.train()
            print(
                f"[VAL step={step}] loss={val_m['val_loss']:.4f} pol={val_m['val_policy_loss']:.4f} "
                f"acc={val_m['val_acc_all']:.4f} hard={val_m['val_acc_hard']:.4f} (n={val_m['val_n_hard']}) "
                f"routine={val_m['val_acc_routine']:.4f} def={val_m['val_acc_defense']:.4f} "
                f"tp={val_m['val_tenpai_loss']:.4f} wt={val_m['val_waits_loss']:.4f} thr={val_m['val_threat_loss']:.4f}",
                flush=True,
            )
            log_rows.append({"step": step, "split": 1.0, **val_m})
            if val_m["val_policy_loss"] < best_val_loss:
                best_val_loss = val_m["val_policy_loss"]
                save_v2_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="best")

        if args.snapshot_every > 0 and step % args.snapshot_every == 0:
            save_v2_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="snapshot")

        if step % args.save_every == 0 or step == args.max_steps:
            save_v2_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="latest")
            _write_json_atomic(out_dir / "train_log.json", log_rows)

    print(f"[DONE] MapleNetV2 training finished at step={step}, best_val_policy_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
