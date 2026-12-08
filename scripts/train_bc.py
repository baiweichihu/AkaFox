#!/usr/bin/env python3
"""Stage 1b: BC + Belief multi-task pretraining for MapleNet."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from akafox.dataset import ParquetStreamingDataset, ShardedDecisionDataset, discover_shards
from akafox.model import MapleNet, ModelConfig, count_parameters


def compute_losses(
    out: dict[str, torch.Tensor],
    action: torch.Tensor,
    tenpai: torch.Tensor,
    waits: torch.Tensor,
    tenpai_coef: float = 0.2,
    waits_coef: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = out["logits"].float()
    policy_loss = F.cross_entropy(logits, action)

    tenpai_logits = out["tenpai_logits"].float()
    tenpai_loss = F.binary_cross_entropy_with_logits(tenpai_logits, tenpai)

    waits_logits = out["waits_logits"].float()
    tenpai_mask = tenpai.unsqueeze(-1)
    denom = (tenpai_mask.sum() * waits.shape[-1]).clamp_min(1.0)
    pos_w = torch.tensor(8.0, device=logits.device, dtype=torch.float32)
    waits_bce = F.binary_cross_entropy_with_logits(
        waits_logits, waits, pos_weight=pos_w, reduction="none"
    )
    waits_loss = (waits_bce * tenpai_mask).sum() / denom

    total = policy_loss + tenpai_coef * tenpai_loss + waits_coef * waits_loss
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        acc_all = float((preds == action).float().mean().item())
        is_disc = action < 37
        acc_disc = float((preds[is_disc] == action[is_disc]).float().mean().item()) if is_disc.any() else 0.0
        is_non_disc = ~is_disc
        acc_non = float((preds[is_non_disc] == action[is_non_disc]).float().mean().item()) if is_non_disc.any() else 0.0

    metrics = {
        "loss": float(total.item()),
        "policy_loss": float(policy_loss.item()),
        "tenpai_loss": float(tenpai_loss.item()),
        "waits_loss": float(waits_loss.item()),
        "acc_all": acc_all,
        "acc_disc": acc_disc,
        "acc_non": acc_non,
    }
    return total, metrics


@torch.inference_mode()
def evaluate_bc(
    model: MapleNet,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
) -> dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "policy_loss": 0.0, "tenpai_loss": 0.0, "waits_loss": 0.0}
    correct_all, total_all = 0, 0
    correct_disc, total_disc = 0, 0
    correct_non, total_non = 0, 0

    for b_idx, batch in enumerate(val_loader):
        if max_batches and b_idx >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True).float()
        action = batch["action"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        tenpai = batch["tenpai"].to(device, non_blocking=True)
        waits = batch["waits"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(obs, mask, return_belief=True, return_value=False)
            _, m = compute_losses(out, action, tenpai, waits)

        bsz = int(action.shape[0])
        for k in sums:
            sums[k] += m[k] * bsz
        preds = out["logits"].argmax(dim=-1)
        correct_all += int((preds == action).sum().item())
        total_all += bsz
        is_disc = action < 37
        if is_disc.any():
            correct_disc += int((preds[is_disc] == action[is_disc]).sum().item())
            total_disc += int(is_disc.sum().item())
        is_non = ~is_disc
        if is_non.any():
            correct_non += int((preds[is_non] == action[is_non]).sum().item())
            total_non += int(is_non.sum().item())

    denom = max(total_all, 1)
    return {
        "val_loss": sums["loss"] / denom,
        "val_policy_loss": sums["policy_loss"] / denom,
        "val_tenpai_loss": sums["tenpai_loss"] / denom,
        "val_waits_loss": sums["waits_loss"] / denom,
        "val_acc_all": correct_all / denom,
        "val_acc_disc": correct_disc / max(total_disc, 1),
        "val_acc_non": correct_non / max(total_non, 1),
    }


def save_checkpoint(
    out_dir: Path,
    model: MapleNet,
    cfg: ModelConfig,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    tag: str = "latest",
) -> Path:
    raw_model = getattr(model, "_orig_mod", model)
    ckpt = {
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
    else:
        snap_dir = out_dir / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        path = snap_dir / f"step_{step}.pt"

    tmp_path = path.with_suffix(".tmp")
    torch.save(ckpt, tmp_path)
    tmp_path.replace(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1b BC + Belief pretraining")
    ap.add_argument("--data-dir", default="", help="Memmap shards directory (train/ and val/)")
    ap.add_argument("--parquet-dir", default="", help="Optional raw parquet directory for streaming full dataset")
    ap.add_argument("--val-data-dir", default="", help="Optional memmap val directory when streaming parquet")
    ap.add_argument("--out-dir", default="runs/bc_proto")
    ap.add_argument("--preset", choices=["default", "small", "tiny"], default="default")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on CUDA")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on MapleNet")
    ap.add_argument("--augmented", action="store_true", help="Seat/color augmentation in parquet streaming mode")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    pin_mem = device.type == "cuda"
    loader_kw = {"pin_memory": pin_mem}
    if args.num_workers > 0:
        loader_kw["prefetch_factor"] = 4

    if args.parquet_dir:
        pfiles = sorted(Path(args.parquet_dir).rglob("*.parquet"))
        train_ds = ParquetStreamingDataset(pfiles, split="train", shuffle_buffer=4096, augmented=args.augmented)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, **loader_kw)
    elif args.data_dir:
        train_shards = discover_shards(args.data_dir, "train")
        train_ds = ShardedDecisionDataset(train_shards, load_oracle=False)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=True,
            **loader_kw,
        )
    else:
        raise ValueError("Must provide either --data-dir or --parquet-dir")

    val_root = args.val_data_dir or args.data_dir
    val_shards = discover_shards(val_root, "val") if val_root else []
    if val_shards:
        val_ds = ShardedDecisionDataset(val_shards, load_oracle=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    elif args.parquet_dir:
        pfiles = sorted(Path(args.parquet_dir).rglob("*.parquet"))
        val_ds_stream = ParquetStreamingDataset(pfiles, split="val", shuffle_buffer=1024)
        val_loader = DataLoader(val_ds_stream, batch_size=args.batch_size, num_workers=0)
    else:
        val_loader = None

    cfg = ModelConfig.from_preset(args.preset)
    model = MapleNet(cfg).to(device)
    if args.compile and device.type == "cuda":
        model = torch.compile(model)  # type: ignore[assignment]
    print(
        f"MapleNet preset={args.preset} params={count_parameters(model):,} device={device} amp={use_amp} compile={args.compile}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    best_val_loss = float("inf")
    log_rows: list[dict[str, float]] = []

    latest_path = out_dir / "ckpt_latest.pt"
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        getattr(model, "_orig_mod", model).load_state_dict(ckpt["actor"])
        opt.load_state_dict(ckpt["optimizer"])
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
        print(f"Resumed BC training from step={step}, best_val_loss={best_val_loss:.4f}", flush=True)

    def get_lr(s: int) -> float:
        if s < args.warmup_steps:
            return args.lr * float(s + 1) / float(max(args.warmup_steps, 1))
        progress = min(1.0, float(s - args.warmup_steps) / float(max(args.max_steps - args.warmup_steps, 1)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    data_iter = iter(train_loader)
    t0 = time.perf_counter()
    running = {"loss": 0.0, "policy_loss": 0.0, "tenpai_loss": 0.0, "waits_loss": 0.0, "acc_all": 0.0}
    running_n = 0

    while step < args.max_steps:
        model.train()
        lr_now = get_lr(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            obs = batch["obs"].to(device, non_blocking=True).float().float()
            action = batch["action"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            tenpai = batch["tenpai"].to(device, non_blocking=True)
            waits = batch["waits"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(obs, mask, return_belief=True, return_value=False)
                loss, m = compute_losses(out, action, tenpai, waits)
                loss_scaled = loss / args.grad_accum

            scaler.scale(loss_scaled).backward()
            for k in running:
                running[k] += m[k]
            running_n += 1

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % args.log_every == 0 or step == args.max_steps:
            dt = time.perf_counter() - t0
            avg = {k: running[k] / max(running_n, 1) for k in running}
            print(
                f"step={step:05d}/{args.max_steps} lr={lr_now:.2e} "
                f"loss={avg['loss']:.4f} pol={avg['policy_loss']:.4f} "
                f"tp={avg['tenpai_loss']:.4f} wt={avg['waits_loss']:.4f} "
                f"acc={avg['acc_all']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            log_rows.append({"step": step, **avg})
            running = {k: 0.0 for k in running}
            running_n = 0

        if val_loader is not None and (step % args.eval_every == 0 or step == args.max_steps):
            val_m = evaluate_bc(model, val_loader, device, use_amp, max_batches=50)
            print(
                f"  [VAL step={step}] loss={val_m['val_loss']:.4f} pol={val_m['val_policy_loss']:.4f} "
                f"acc_all={val_m['val_acc_all']:.4f} disc={val_m['val_acc_disc']:.4f} non={val_m['val_acc_non']:.4f}",
                flush=True,
            )
            log_rows.append({"step": step, **val_m})
            if val_m["val_loss"] < best_val_loss:
                best_val_loss = val_m["val_loss"]
                save_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="best")

        if step % args.save_every == 0 or step == args.max_steps:
            save_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="latest")
            if step % args.save_every == 0:
                save_checkpoint(out_dir, model, cfg, opt, scaler, step, best_val_loss, tag="snapshot")

    (out_dir / "train_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    print(f"BC training finished at step={step}, best_val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
