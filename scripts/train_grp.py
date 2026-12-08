#!/usr/bin/env python3
"""Train Global Reward Predictor (GRP) on extracted kyoku records."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from akafox.dataset import GrpDataset
from akafox.grp import GlobalRewardPredictor, grp_expected_pt


def evaluate_grp(model: GlobalRewardPredictor, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            total_loss += float(loss.item())
            total_correct += int((logits.argmax(dim=-1) == y).sum().item())
            total_n += int(y.shape[0])
    return total_loss / max(total_n, 1), total_correct / max(total_n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Global Reward Predictor (GRP)")
    ap.add_argument("--data-dir", required=True, help="Directory with grp_train.npz and grp_val.npz")
    ap.add_argument("--out", default="runs/grp/grp.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_npz = np.load(data_dir / "grp_train.npz")
    val_npz = np.load(data_dir / "grp_val.npz") if (data_dir / "grp_val.npz").exists() else train_npz

    train_ds = GrpDataset(train_npz["features"], train_npz["ranks"])
    val_ds = GrpDataset(val_npz["features"], val_npz["ranks"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    model = GlobalRewardPredictor(hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    if args.resume and out_path.exists():
        ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"Resumed GRP from epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    t0 = time.perf_counter()
    for ep in range(start_epoch, args.epochs):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * y.shape[0]
            tr_n += int(y.shape[0])

        tr_loss /= max(tr_n, 1)
        val_loss, val_acc = evaluate_grp(model, val_loader, device)
        history.append({"epoch": ep + 1, "train_loss": tr_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(
            f"Epoch {ep + 1:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "hidden_dim": args.hidden_dim,
                    "epoch": ep + 1,
                    "best_val_loss": best_val_loss,
                    "history": history,
                },
                out_path,
            )

    # Sanity check predictions on canonical situations
    best_ckpt = torch.load(out_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.eval()
    probe_scores = np.array(
        [
            [25000, 25000, 25000, 25000],  # E1 even
            [45000, 25000, 18000, 12000],  # S4 strong 1st
            [12000, 25000, 28000, 35000],  # S4 4th
        ],
        dtype=np.float32,
    )
    probe_gk = np.array([0, 7, 7], dtype=np.int64)
    pts = grp_expected_pt(model, probe_gk, [0, 0, 0], [0, 0, 0], probe_scores, player_id=0, device=device)
    print(f"Sanity expected pt (E1 even / S4 1st / S4 4th): {[round(float(v), 2) for v in pts]}")
    (out_path.parent / "grp_metrics.json").write_text(
        json.dumps(
            {
                "best_val_loss": best_val_loss,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "sanity_pts": [float(v) for v in pts],
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
