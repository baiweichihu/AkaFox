#!/usr/bin/env python3
"""Structured pruning sensitivity diagnostics & Teacher-Student KL/Belief distillation for MapleNet.

Produces 100% standard `MapleNet(ModelConfig(...))` checkpoints that drop directly into
`load_maplenet_checkpoint`, `export_maplenet_onnx.py`, `eval_arena.py`, and Playground.

Modes:
  1. Sensitivity analysis (CPU-friendly, 0 GPU hours):
     PYTHONPATH=src python scripts/prune_and_distill.py \
         --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
         --data-dir data/smoke_shards \
         --analyze-only \
         --out-dir quantized/pruning_analysis

  2. Structured pruning + KL/Belief distillation (4090 GPU streaming parquet):
     PYTHONPATH=src python scripts/prune_and_distill.py \
         --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
         --parquet-dir data/raw_full \
         --val-data-dir data/val_fixed \
         --target-layers 6 --target-dff 768 \
         --batch-size 1024 --max-steps 35000 \
         --lr 2e-4 --min-lr 1e-5 --warmup-steps 1000 \
         --num-workers 8 --device cuda --amp --compile --augmented --resume \
         --out-dir quantized/distill_6L_768
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from akafox.dataset import (
    ParquetStreamingDataset,
    RiichiLabStreamingDataset,
    ShardedDecisionDataset,
    discover_shards,
)
from akafox.engines import load_maplenet_checkpoint
from akafox.features import CRIT_HIGH_OPP_THREAT, CRIT_OPP_TENPAI
from akafox.model import MapleNet, ModelConfig, count_parameters
from akafox.model_v2 import MapleNetV2, MapleNetV2Config


def _masked_kl_div_per_sample(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-sample KL(softmax(teacher/T) || softmax(student/T)) over legal actions, shape (B,)."""
    t = max(float(temperature), 1e-4)
    s_scaled = (student_logits.float() / t).masked_fill(~mask.bool(), -1e9)
    t_scaled = (teacher_logits.float() / t).masked_fill(~mask.bool(), -1e9)
    log_p_s = F.log_softmax(s_scaled, dim=-1)
    log_p_t = F.log_softmax(t_scaled, dim=-1)
    p_t = log_p_t.exp()
    kl = torch.where(mask.bool(), p_t * (log_p_t - log_p_s), torch.zeros_like(p_t)).sum(dim=-1)
    return (t * t) * kl


def _masked_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Mean KL(softmax(teacher/T) || softmax(student/T)) over legal actions."""
    return _masked_kl_div_per_sample(student_logits, teacher_logits, mask, temperature=temperature).mean()


def _unmasked_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """KL(softmax(teacher/T) || softmax(student/T)) over an unmasked categorical head (e.g. stance)."""
    t = max(float(temperature), 1e-4)
    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.float() / t, dim=-1)
    p_t = log_p_t.exp()
    kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (t * t)
    if sample_weights is not None:
        return (kl * sample_weights).mean()
    return kl.mean()


def _compute_sample_weights(
    batch: dict[str, torch.Tensor],
    rule_disagree_boost: float,
    crit_defense_boost: float,
    device: torch.device,
) -> torch.Tensor | None:
    """Computes normalized per-sample distillation weights when v2 metadata is present."""
    has_meta = (
        "weight" in batch
        or ("rule_disagree" in batch and rule_disagree_boost > 1.0)
        or ("critical_mask" in batch and crit_defense_boost > 1.0)
    )
    if not has_meta:
        return None
    bsz = int(batch["action"].shape[0])
    sample_w = (
        batch["weight"].to(device, non_blocking=True).float()
        if "weight" in batch
        else torch.ones(bsz, device=device, dtype=torch.float32)
    )
    if "rule_disagree" in batch and rule_disagree_boost > 1.0:
        is_hard = (batch["rule_disagree"].to(device, non_blocking=True) > 0).float()
        sample_w = sample_w * (1.0 + (rule_disagree_boost - 1.0) * is_hard)
    if "critical_mask" in batch and crit_defense_boost > 1.0:
        crit_mask = batch["critical_mask"].to(device, non_blocking=True)
        is_def = ((crit_mask & (CRIT_OPP_TENPAI | CRIT_HIGH_OPP_THREAT)) > 0).float()
        sample_w = sample_w * (1.0 + (crit_defense_boost - 1.0) * is_def)
    return sample_w / sample_w.mean().clamp_min(1e-6)


def _write_json_atomic(path: Path, payload: object) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _sample_validation_tensors(
    data_dir: Path, max_samples: int = 512, seed: int = 202
) -> dict[str, torch.Tensor]:
    shards = discover_shards(data_dir, "val")
    if not shards:
        shards = discover_shards(data_dir, "train")
    if not shards:
        raise ValueError(f"No shards found in {data_dir}/val or {data_dir}/train")
    ds = ShardedDecisionDataset(shards, load_oracle=False)
    n = min(max_samples, len(ds))
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(ds), size=n, replace=False)) if n < len(ds) else np.arange(n)
    obs, mask, action, tenpai, waits = [], [], [], [], []
    for idx in indices:
        item = ds[int(idx)]
        obs.append(item["obs"].float())
        mask.append(item["mask"].bool())
        action.append(item["action"].long())
        tenpai.append(item["tenpai"].float())
        waits.append(item["waits"].float())
    return {
        "obs": torch.stack(obs, dim=0),
        "mask": torch.stack(mask, dim=0),
        "action": torch.stack(action, dim=0),
        "tenpai": torch.stack(tenpai, dim=0),
        "waits": torch.stack(waits, dim=0),
    }


@torch.inference_mode()
def compute_ffn_neuron_importance(
    model: MapleNet,
    obs: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> list[torch.Tensor]:
    """Computes per-layer FFN neuron importance: E[|GELU(ffn.0(norm2(x)))|] * ||W_out[:, j]||_2."""
    model.eval()
    n_layers = len(model.blocks)
    d_ff = model.cfg.d_ff
    act_sums = [torch.zeros(d_ff, dtype=torch.float64, device=device) for _ in range(n_layers)]
    total_tokens = 0

    hooks = []
    for layer_idx, blk in enumerate(model.blocks):
        def _make_hook(idx: int):
            def _hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                act_sums[idx] += out.detach().abs().to(torch.float64).sum(dim=(0, 1))
            return _hook
        # blk.ffn = [Linear(0), GELU(1), Dropout(2), Linear(3), Dropout(4)]
        hooks.append(blk.ffn[1].register_forward_hook(_make_hook(layer_idx)))

    try:
        for start in range(0, obs.shape[0], batch_size):
            x = obs[start : start + batch_size].to(device)
            _ = model.encode(x)
            total_tokens += x.shape[0] * 35
    finally:
        for h in hooks:
            h.remove()

    scores: list[torch.Tensor] = []
    for layer_idx, blk in enumerate(model.blocks):
        mean_act = (act_sums[layer_idx] / max(total_tokens, 1)).float()
        w_out = blk.ffn[3].weight.detach().float()  # (d_model, d_ff)
        col_norm = torch.linalg.norm(w_out, ord=2, dim=0)
        scores.append((mean_act * col_norm).cpu())
    return scores


@torch.inference_mode()
def evaluate_vs_teacher_tensors(
    student: MapleNet,
    teacher_out: dict[str, torch.Tensor],
    val_tensors: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, float]:
    student.eval()
    obs = val_tensors["obs"]
    mask = val_tensors["mask"]
    gt_tp = val_tensors["tenpai"]
    gt_wt = val_tensors["waits"]

    s_pol, s_tp, s_wt, s_val = [], [], [], []
    for start in range(0, obs.shape[0], batch_size):
        xb = obs[start : start + batch_size].to(device)
        mb = mask[start : start + batch_size].to(device)
        out = student(xb, mb, return_belief=True, return_value=True)
        s_pol.append(out["logits"].float().cpu())
        s_tp.append(out["tenpai_logits"].float().cpu())
        s_wt.append(out["waits_logits"].float().cpu())
        s_val.append(out["value"].float().cpu())

    pol = torch.cat(s_pol, dim=0)
    tp = torch.cat(s_tp, dim=0)
    wt = torch.cat(s_wt, dim=0)
    val = torch.cat(s_val, dim=0)

    kl = float(_masked_kl_div(pol, teacher_out["logits"], mask, temperature=1.0).item())
    t_top1 = teacher_out["logits"].argmax(dim=-1)
    s_top1 = pol.argmax(dim=-1)
    top1_agree = float((t_top1 == s_top1).float().mean().item())

    tp_mae = float((torch.sigmoid(tp) - torch.sigmoid(teacher_out["tenpai_logits"])).abs().mean().item())
    wt_mae = float((torch.sigmoid(wt) - torch.sigmoid(teacher_out["waits_logits"])).abs().mean().item())
    val_mae = float((val - teacher_out["value"]).abs().mean().item())

    tp_gt_bce = float(F.binary_cross_entropy_with_logits(tp, gt_tp).item())
    tp_mask = gt_tp > 0.5
    wt_gt_bce = (
        float(F.binary_cross_entropy_with_logits(wt, gt_wt, reduction="none")[tp_mask].mean().item())
        if tp_mask.any()
        else 0.0
    )
    return {
        "policy_kl": round(kl, 6),
        "policy_top1_agree": round(top1_agree, 5),
        "tenpai_prob_mae": round(tp_mae, 6),
        "waits_prob_mae": round(wt_mae, 6),
        "value_mae": round(val_mae, 6),
        "tenpai_gt_bce": round(tp_gt_bce, 6),
        "waits_gt_bce": round(wt_gt_bce, 6),
    }


@torch.inference_mode()
def compute_layer_drop_sensitivity(
    teacher: MapleNet,
    teacher_out: dict[str, torch.Tensor],
    val_tensors: dict[str, torch.Tensor],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Leave-one-out block drop sensitivity for each Transformer layer."""
    n_layers = len(teacher.blocks)
    results: list[dict[str, Any]] = []
    for drop_idx in range(n_layers):
        keep = [i for i in range(n_layers) if i != drop_idx]
        pruned = build_pruned_student(
            teacher,
            keep_layers=keep,
            target_dff=teacher.cfg.d_ff,
            ffn_scores=None,
        ).to(device)
        m = evaluate_vs_teacher_tensors(pruned, teacher_out, val_tensors, device)
        results.append({"dropped_layer": drop_idx, **m})
        print(
            f"  Drop layer {drop_idx:2d}: KL={m['policy_kl']:.4f} "
            f"top1={m['policy_top1_agree']*100:5.2f}% "
            f"tp_mae={m['tenpai_prob_mae']:.4f} wt_mae={m['waits_prob_mae']:.4f}",
            flush=True,
        )
    return results


def build_pruned_student(
    teacher: MapleNet,
    keep_layers: list[int],
    target_dff: int,
    ffn_scores: list[torch.Tensor] | None = None,
) -> MapleNet:
    """Constructs a standard `MapleNet` with pruned depth and FFN width initialized from `teacher`."""
    keep_sorted = sorted(int(i) for i in keep_layers)
    new_cfg = copy.deepcopy(teacher.cfg)
    new_cfg.n_layers = len(keep_sorted)
    new_cfg.d_ff = int(target_dff)
    student = MapleNet(new_cfg)

    t_sd = teacher.state_dict()
    s_sd = student.state_dict()

    # Copy all non-block parameters directly (stem, final_norm, heads, opp_queries)
    for key, val in t_sd.items():
        if not key.startswith("blocks."):
            s_sd[key] = val.clone()

    # Copy retained Transformer blocks with optional structured FFN channel slicing
    for new_i, old_i in enumerate(keep_sorted):
        old_prefix = f"blocks.{old_i}."
        new_prefix = f"blocks.{new_i}."

        if target_dff < teacher.cfg.d_ff:
            if ffn_scores is not None:
                score = ffn_scores[old_i]
            else:
                # Fallback: L2 norm of FFN output columns
                w_out = t_sd[f"{old_prefix}ffn.3.weight"].float()
                score = torch.linalg.norm(w_out, ord=2, dim=0)
            top_idx = torch.topk(score, k=target_dff, largest=True).indices.sort().values
        else:
            top_idx = None

        for key, val in t_sd.items():
            if not key.startswith(old_prefix):
                continue
            suffix = key[len(old_prefix) :]
            dst_key = new_prefix + suffix
            if top_idx is not None and suffix == "ffn.0.weight":
                s_sd[dst_key] = val[top_idx, :].clone()
            elif top_idx is not None and suffix == "ffn.0.bias":
                s_sd[dst_key] = val[top_idx].clone()
            elif top_idx is not None and suffix == "ffn.3.weight":
                s_sd[dst_key] = val[:, top_idx].clone()
            else:
                s_sd[dst_key] = val.clone()

    student.load_state_dict(s_sd)
    return student


def _total_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def select_layers_by_sensitivity(
    layer_sens: list[dict[str, Any]], target_layers: int
) -> list[int]:
    """Keeps the `target_layers` layers with highest joint Policy + Belief drop impact."""
    n_total = len(layer_sens)
    if target_layers >= n_total:
        return list(range(n_total))

    def _joint_score(r: dict[str, Any]) -> float:
        return (
            float(r["policy_kl"])
            + 1.5 * float(r["tenpai_prob_mae"])
            + 1.5 * float(r["waits_prob_mae"])
        )

    ranked = sorted(layer_sens, key=_joint_score, reverse=True)
    return sorted(int(r["dropped_layer"]) for r in ranked[:target_layers])


def run_sensitivity_analysis(
    teacher: MapleNet,
    val_tensors: dict[str, torch.Tensor],
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher = teacher.to(device).eval()

    with torch.inference_mode():
        t_pol, t_tp, t_wt, t_val = [], [], [], []
        for start in range(0, val_tensors["obs"].shape[0], 64):
            xb = val_tensors["obs"][start : start + 64].to(device)
            mb = val_tensors["mask"][start : start + 64].to(device)
            o = teacher(xb, mb, return_belief=True, return_value=True)
            t_pol.append(o["logits"].float().cpu())
            t_tp.append(o["tenpai_logits"].float().cpu())
            t_wt.append(o["waits_logits"].float().cpu())
            t_val.append(o["value"].float().cpu())
        teacher_out = {
            "logits": torch.cat(t_pol, dim=0),
            "tenpai_logits": torch.cat(t_tp, dim=0),
            "waits_logits": torch.cat(t_wt, dim=0),
            "value": torch.cat(t_val, dim=0),
        }

    print(f"[1/3] Computing FFN neuron importance on {val_tensors['obs'].shape[0]} samples...", flush=True)
    ffn_scores = compute_ffn_neuron_importance(teacher, val_tensors["obs"], device)

    print("[2/3] Running leave-one-out Transformer layer drop sensitivity (10 layers)...", flush=True)
    layer_sens = compute_layer_drop_sensitivity(teacher, teacher_out, val_tensors, device)

    print("[3/3] Evaluating one-shot FFN width & combined pruning curves (no fine-tuning)...", flush=True)
    all_layers = list(range(len(teacher.blocks)))
    ffn_curve: list[dict[str, Any]] = []
    for d_ff in (1382, 1228, 1024, 768):
        stu = build_pruned_student(teacher, all_layers, target_dff=d_ff, ffn_scores=ffn_scores).to(device)
        m = evaluate_vs_teacher_tensors(stu, teacher_out, val_tensors, device)
        params = count_parameters(stu)
        row = {
            "n_layers": len(all_layers),
            "d_ff": d_ff,
            "params": params,
            "est_int8_mb": round((params * 1.05) / 1e6 + 3.0, 2),
            **m,
        }
        ffn_curve.append(row)
        print(
            f"  10L x d_ff={d_ff:4d} ({params/1e6:5.2f}M, ~{row['est_int8_mb']:4.1f}MB INT8): "
            f"KL={m['policy_kl']:.4f} top1={m['policy_top1_agree']*100:5.2f}% tp_mae={m['tenpai_prob_mae']:.4f}",
            flush=True,
        )

    combined: list[dict[str, Any]] = []
    for n_l, d_ff in ((8, 1024), (6, 768)):
        keep = select_layers_by_sensitivity(layer_sens, n_l)
        stu = build_pruned_student(teacher, keep, target_dff=d_ff, ffn_scores=ffn_scores).to(device)
        m = evaluate_vs_teacher_tensors(stu, teacher_out, val_tensors, device)
        params = count_parameters(stu)
        row = {
            "n_layers": n_l,
            "keep_layers": keep,
            "d_ff": d_ff,
            "params": params,
            "est_int8_mb": round((params * 1.05) / 1e6 + 3.0, 2),
            "est_int4_mb": round((params * 0.55) / 1e6 + 3.5, 2),
            **m,
        }
        combined.append(row)
        print(
            f"  {n_l}L (keep={keep}) x d_ff={d_ff:4d} ({params/1e6:5.2f}M, ~{row['est_int8_mb']:4.1f}MB INT8 / ~{row['est_int4_mb']:4.1f}MB INT4): "
            f"one-shot KL={m['policy_kl']:.4f} top1={m['policy_top1_agree']*100:5.2f}%",
            flush=True,
        )

    report = {
        "teacher_params": _total_params(teacher),
        "val_samples": int(val_tensors["obs"].shape[0]),
        "layer_drop_sensitivity": layer_sens,
        "recommended_keep_8L": select_layers_by_sensitivity(layer_sens, 8),
        "recommended_keep_6L": select_layers_by_sensitivity(layer_sens, 6),
        "oneshot_ffn_curve": ffn_curve,
        "oneshot_combined_candidates": combined,
    }
    report_path = out_dir / "pruning_sensitivity.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved pruning sensitivity report to {report_path}", flush=True)
    return report


def compute_distill_losses(
    student_out: dict[str, torch.Tensor],
    teacher_out: dict[str, torch.Tensor],
    action: torch.Tensor,
    mask: torch.Tensor,
    tenpai: torch.Tensor,
    waits: torch.Tensor,
    temperature: float = 1.5,
    gt_ce_coef: float = 0.25,
    tenpai_coef: float = 0.30,
    waits_coef: float = 0.60,
    value_coef: float = 0.10,
    sample_weights: torch.Tensor | None = None,
    opp_progress: torch.Tensor | None = None,
    opp_threat: torch.Tensor | None = None,
    has_opp_threat: torch.Tensor | None = None,
    progress_coef: float = 0.0,
    threat_coef: float = 0.0,
    stance_coef: float = 0.0,
    stance_temperature: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    s_logits = student_out["logits"].float()
    t_logits = teacher_out["logits"].float()

    pol_kl_vec = _masked_kl_div_per_sample(s_logits, t_logits, mask, temperature=temperature)
    pol_ce_vec = F.cross_entropy(s_logits, action, reduction="none")
    if sample_weights is not None:
        pol_kl = (pol_kl_vec * sample_weights).mean()
        pol_ce = (pol_ce_vec * sample_weights).mean()
    else:
        pol_kl = pol_kl_vec.mean()
        pol_ce = pol_ce_vec.mean()

    # Tenpai belief: teacher soft target + ground-truth BCE
    s_tp = student_out["tenpai_logits"].float()
    t_tp_prob = torch.sigmoid(teacher_out["tenpai_logits"].float())
    tp_soft = F.binary_cross_entropy_with_logits(s_tp, t_tp_prob)
    tp_gt = F.binary_cross_entropy_with_logits(s_tp, tenpai)
    tp_loss = 0.7 * tp_soft + 0.3 * tp_gt

    # Waits belief: teacher soft target (weighted on all tiles, upweighted when tenpai) + GT masked BCE
    s_wt = student_out["waits_logits"].float()
    t_wt_prob = torch.sigmoid(teacher_out["waits_logits"].float())
    wt_soft = F.binary_cross_entropy_with_logits(s_wt, t_wt_prob)
    tenpai_mask = tenpai.unsqueeze(-1)
    denom = (tenpai_mask.sum() * waits.shape[-1]).clamp_min(1.0)
    pos_w = torch.tensor(8.0, device=s_logits.device, dtype=torch.float32)
    wt_gt_elem = F.binary_cross_entropy_with_logits(s_wt, waits, pos_weight=pos_w, reduction="none")
    wt_gt = (wt_gt_elem * tenpai_mask).sum() / denom
    wt_loss = 0.6 * wt_soft + 0.4 * wt_gt

    # Local value head distillation (optional; skipped when value_coef == 0)
    if value_coef > 0.0 and "value" in student_out and "value" in teacher_out:
        val_loss = F.smooth_l1_loss(student_out["value"].float(), teacher_out["value"].float())
    else:
        val_loss = torch.tensor(0.0, device=s_logits.device)

    # MapleNetV2 Stage-1 opp_progress & opp_threat deep supervision (teacher soft + GT)
    prog_loss = torch.tensor(0.0, device=s_logits.device)
    if progress_coef > 0.0 and "opp_progress" in student_out:
        s_prog = student_out["opp_progress"].float()
        has_soft_prog = "opp_progress" in teacher_out
        has_gt_prog = (
            opp_progress is not None
            and has_opp_threat is not None
            and bool((has_opp_threat > 0.0).any())
        )
        prog_soft = (
            F.smooth_l1_loss(s_prog, teacher_out["opp_progress"].float())
            if has_soft_prog
            else torch.tensor(0.0, device=s_logits.device)
        )
        if has_gt_prog:
            t_mask = has_opp_threat.unsqueeze(-1)  # type: ignore[union-attr]
            t_denom = (t_mask.sum() * 3.0).clamp_min(1.0)
            prog_gt = (F.smooth_l1_loss(s_prog, opp_progress, reduction="none") * t_mask).sum() / t_denom  # type: ignore[arg-type]
        else:
            prog_gt = torch.tensor(0.0, device=s_logits.device)
        if has_soft_prog and has_gt_prog:
            prog_loss = 0.5 * prog_soft + 0.5 * prog_gt
        elif has_soft_prog:
            prog_loss = prog_soft
        elif has_gt_prog:
            prog_loss = prog_gt

    threat_loss = torch.tensor(0.0, device=s_logits.device)
    if threat_coef > 0.0 and "opp_threat_logits" in student_out:
        s_thr = student_out["opp_threat_logits"].float()
        has_soft_thr = "opp_threat_logits" in teacher_out
        has_gt_thr = (
            opp_threat is not None
            and has_opp_threat is not None
            and bool((has_opp_threat > 0.0).any())
        )
        thr_soft = (
            F.binary_cross_entropy_with_logits(s_thr, torch.sigmoid(teacher_out["opp_threat_logits"].float()))
            if has_soft_thr
            else torch.tensor(0.0, device=s_logits.device)
        )
        if has_gt_thr:
            t_mask = has_opp_threat.unsqueeze(-1)  # type: ignore[union-attr]
            t_denom = (t_mask.sum() * 3.0).clamp_min(1.0)
            thr_gt = (
                F.binary_cross_entropy_with_logits(s_thr, opp_threat, reduction="none") * t_mask  # type: ignore[arg-type]
            ).sum() / t_denom
        else:
            thr_gt = torch.tensor(0.0, device=s_logits.device)
        if has_soft_thr and has_gt_thr:
            threat_loss = 0.5 * thr_soft + 0.5 * thr_gt
        elif has_soft_thr:
            threat_loss = thr_soft
        elif has_gt_thr:
            threat_loss = thr_gt

    # MapleNetV2 Stage-2 stance soft distillation (KL aligning student -> teacher stance_logits)
    stance_loss = torch.tensor(0.0, device=s_logits.device)
    if stance_coef > 0.0 and "stance_logits" in student_out and "stance_logits" in teacher_out:
        stance_loss = _unmasked_kl_div(
            student_out["stance_logits"],
            teacher_out["stance_logits"],
            temperature=stance_temperature,
            sample_weights=sample_weights,
        )

    total = (
        pol_kl
        + gt_ce_coef * pol_ce
        + tenpai_coef * tp_loss
        + waits_coef * wt_loss
        + value_coef * val_loss
        + progress_coef * prog_loss
        + threat_coef * threat_loss
        + stance_coef * stance_loss
    )
    with torch.no_grad():
        top1_agree = float((s_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).float().mean().item())
        acc_gt = float((s_logits.argmax(dim=-1) == action).float().mean().item())

    metrics = {
        "loss": float(total.item()),
        "pol_kl": float(pol_kl.item()),
        "pol_ce": float(pol_ce.item()),
        "tp_loss": float(tp_loss.item()),
        "wt_loss": float(wt_loss.item()),
        "val_loss": float(val_loss.item()),
        "prog_loss": float(prog_loss.item()),
        "threat_loss": float(threat_loss.item()),
        "stance_loss": float(stance_loss.item()),
        "top1_agree": top1_agree,
        "acc_gt": acc_gt,
    }
    return total, metrics


@torch.inference_mode()
def evaluate_distill(
    student: MapleNet | MapleNetV2,
    teacher: MapleNet | MapleNetV2,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 32,
    amp_dtype: torch.dtype = torch.float16,
) -> dict[str, float]:
    student.eval()
    teacher.eval()
    sums = {
        "val_pol_kl": 0.0,
        "val_top1_agree": 0.0,
        "val_acc_gt": 0.0,
        "val_tp_mae": 0.0,
        "val_wt_mae": 0.0,
        "val_tp_gt_bce": 0.0,
        "val_wt_gt_bce": 0.0,
        "val_thr_mae": 0.0,
        "val_stance_kl": 0.0,
    }
    total_n = 0
    total_wt_tp = 0
    has_v2_metrics = False

    for b_idx, batch in enumerate(val_loader):
        if max_batches and b_idx >= max_batches:
            break
        obs = batch["obs"].to(device, non_blocking=True).float()
        action = batch["action"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        tenpai = batch["tenpai"].to(device, non_blocking=True)
        waits = batch["waits"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            t_out = teacher(obs, mask, return_belief=True, return_value=True)
            s_out = student(obs, mask, return_belief=True, return_value=True)

        bsz = int(obs.shape[0])
        kl = float(_masked_kl_div(s_out["logits"], t_out["logits"], mask, temperature=1.0).item())
        agree = float((s_out["logits"].argmax(dim=-1) == t_out["logits"].argmax(dim=-1)).float().mean().item())
        acc = float((s_out["logits"].argmax(dim=-1) == action).float().mean().item())
        tp_mae = float(
            (torch.sigmoid(s_out["tenpai_logits"].float()) - torch.sigmoid(t_out["tenpai_logits"].float()))
            .abs()
            .mean()
            .item()
        )
        wt_mae = float(
            (torch.sigmoid(s_out["waits_logits"].float()) - torch.sigmoid(t_out["waits_logits"].float()))
            .abs()
            .mean()
            .item()
        )
        tp_bce = float(F.binary_cross_entropy_with_logits(s_out["tenpai_logits"].float(), tenpai).item())

        sums["val_pol_kl"] += kl * bsz
        sums["val_top1_agree"] += agree * bsz
        sums["val_acc_gt"] += acc * bsz
        sums["val_tp_mae"] += tp_mae * bsz
        sums["val_wt_mae"] += wt_mae * bsz
        sums["val_tp_gt_bce"] += tp_bce * bsz
        total_n += bsz

        if "opp_threat" in s_out and "opp_threat" in t_out:
            has_v2_metrics = True
            thr_mae = float((s_out["opp_threat"].float() - t_out["opp_threat"].float()).abs().mean().item())
            sums["val_thr_mae"] += thr_mae * bsz
        if "stance_logits" in s_out and "stance_logits" in t_out:
            has_v2_metrics = True
            st_kl = float(_unmasked_kl_div(s_out["stance_logits"], t_out["stance_logits"], temperature=1.0).item())
            sums["val_stance_kl"] += st_kl * bsz

        tp_mask = tenpai > 0.5
        if tp_mask.any():
            wt_bce_sum = float(
                F.binary_cross_entropy_with_logits(
                    s_out["waits_logits"].float(), waits, reduction="none"
                )[tp_mask].sum().item()
            )
            sums["val_wt_gt_bce"] += wt_bce_sum
            total_wt_tp += int(tp_mask.sum().item()) * waits.shape[-1]

    denom = max(total_n, 1)
    out_metrics = {
        "val_pol_kl": sums["val_pol_kl"] / denom,
        "val_top1_agree": sums["val_top1_agree"] / denom,
        "val_acc_gt": sums["val_acc_gt"] / denom,
        "val_tp_mae": sums["val_tp_mae"] / denom,
        "val_wt_mae": sums["val_wt_mae"] / denom,
        "val_tp_gt_bce": sums["val_tp_gt_bce"] / denom,
        "val_wt_gt_bce": sums["val_wt_gt_bce"] / max(total_wt_tp, 1),
    }
    if has_v2_metrics:
        out_metrics["val_thr_mae"] = sums["val_thr_mae"] / denom
        out_metrics["val_stance_kl"] = sums["val_stance_kl"] / denom
    return out_metrics


def save_distill_checkpoint(
    out_dir: Path,
    student: MapleNet | MapleNetV2,
    cfg: ModelConfig | MapleNetV2Config,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_kl: float,
    tag: str = "latest",
) -> Path:
    raw_model = getattr(student, "_orig_mod", student)
    arch = MapleNetV2.ARCH_NAME if isinstance(raw_model, MapleNetV2) else "maplenet_v1"
    cfg_dict = asdict(cfg)

    ckpt: dict[str, Any] = {
        "arch": arch,
        "actor": raw_model.state_dict(),
        "model_config": cfg_dict,
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val_kl": best_val_kl,
        "rng_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        ckpt["rng_cuda"] = torch.cuda.get_rng_state_all()

    if tag == "best":
        # Save clean actor-only checkpoint compatible with load_maplenet_checkpoint & export_maplenet_onnx
        actor_path = out_dir / "best_student_actor.pt"
        tmp_actor = actor_path.with_suffix(".tmp")
        torch.save(
            {
                "arch": arch,
                "actor": raw_model.state_dict(),
                "model_config": cfg_dict,
                "step": step,
                "best_val_kl": best_val_kl,
            },
            tmp_actor,
        )
        tmp_actor.replace(actor_path)

        # Also save full resumable best checkpoint atomically
        best_ckpt_path = out_dir / "ckpt_best.pt"
        tmp_best = best_ckpt_path.with_suffix(".tmp")
        torch.save(ckpt, tmp_best)
        tmp_best.replace(best_ckpt_path)
        return actor_path

    path = out_dir / "ckpt_latest.pt"
    tmp_path = path.with_suffix(".tmp")
    torch.save(ckpt, tmp_path)
    tmp_path.replace(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="MapleNet (v1 & v2) structured pruning & KL/Belief distillation")
    ap.add_argument("--teacher-ckpt", required=True, help="Path to full MapleNet (v1 or v2) teacher checkpoint")
    ap.add_argument("--data-dir", default="", help="Memmap shards directory (train/ and val/)")
    ap.add_argument("--parquet-dir", default="", help="Raw parquet directory for streaming training")
    ap.add_argument("--riichilab-raw-dir", default="", help="RiichiLab CC BY 4.0 daily ZIP dir for streaming distillation")
    ap.add_argument("--leaderboard", default="", help="Path to leaderboard_full.json (required with --riichilab-raw-dir)")
    ap.add_argument("--rule-tree", default="", help="Optional rule_tree JSON path for streaming rule_disagree tagging")
    ap.add_argument("--val-data-dir", default="", help="Fixed validation shards directory")
    ap.add_argument("--min-rating", type=float, default=1880.0, help="Min bot rating in RiichiLab streaming mode")
    ap.add_argument("--min-games", type=int, default=50, help="Min leaderboard games in RiichiLab streaming mode")
    ap.add_argument("--val-ratio", type=float, default=0.03, help="Deterministic val split ratio in RiichiLab streaming mode")
    ap.add_argument("--zip-pattern", default="*.zip", help="Glob pattern for RiichiLab daily ZIPs")
    ap.add_argument("--seed", type=int, default=0, help="Base seed for streaming shuffle (offset by step on --resume)")
    ap.add_argument("--out-dir", required=True)

    # Pruning / architecture flags
    ap.add_argument(
        "--student-arch",
        choices=["auto", "maplenet", "maplenet_v2"],
        default="auto",
        help="Student architecture ('auto' follows teacher: MapleNet or MapleNetV2)",
    )
    ap.add_argument(
        "--student-preset",
        choices=["small", "tiny", "default"],
        default="small",
        help="MapleNetV2 student preset when --student-arch resolves to maplenet_v2 (default: small, 4+1+1 d=256 ~6.9M)",
    )
    ap.add_argument("--analyze-only", action="store_true", help="Run layer & FFN sensitivity diagnostics only (v1)")
    ap.add_argument("--analyze-samples", type=int, default=512)
    ap.add_argument("--target-dmodel", type=int, default=0, help="Override d_model (e.g. 256 for <10MB student; 0 = keep preset/teacher)")
    ap.add_argument("--target-heads", type=int, default=0, help="Override n_heads (0 = keep preset/teacher)")
    ap.add_argument("--target-layers", type=int, default=8, help="Retained Transformer layers for v1 student (e.g. 8 or 6)")
    ap.add_argument("--target-dff", type=int, default=1024, help="Retained FFN hidden dim for v1 student (e.g. 1024 or 768)")
    ap.add_argument("--keep-layers", nargs="*", type=int, default=None, help="Explicit layer indices to keep (v1)")

    # Distillation hyperparameters
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Policy KD softmax temperature (default: 2.0 for MapleNetV2, 1.5 for MapleNet v1)",
    )
    ap.add_argument("--gt-ce-coef", type=float, default=0.25)
    ap.add_argument("--tenpai-coef", type=float, default=0.30)
    ap.add_argument("--waits-coef", type=float, default=0.60)
    ap.add_argument(
        "--value-coef",
        type=float,
        default=None,
        help="Value head distillation coef (default: 0.0 for MapleNetV2 BC teachers, 0.10 for v1)",
    )
    ap.add_argument("--progress-coef", type=float, default=0.15, help="Stage-1 opp_progress loss coef (MapleNetV2)")
    ap.add_argument("--threat-coef", type=float, default=0.20, help="Stage-1 opp_threat loss coef (MapleNetV2)")
    ap.add_argument("--stance-coef", type=float, default=0.20, help="Stage-2 stance soft KL coef (MapleNetV2)")
    ap.add_argument("--rule-disagree-boost", type=float, default=2.0, help="Multiplier for rule-tree disagreement steps")
    ap.add_argument("--crit-defense-boost", type=float, default=1.5, help="Multiplier for critical opponent-tenpai/high-threat steps")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-max-batches", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=2048)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast with GradScaler disabled")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--augmented", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    use_amp = bool((args.amp or args.bf16) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)

    print(f"Loading teacher checkpoint: {args.teacher_ckpt}", flush=True)
    teacher = load_maplenet_checkpoint(args.teacher_ckpt, device=device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_is_v2 = isinstance(teacher, MapleNetV2)
    teacher_arch = MapleNetV2.ARCH_NAME if teacher_is_v2 else "maplenet_v1"

    student_arch = (
        MapleNetV2.ARCH_NAME if teacher_is_v2 else "maplenet"
    ) if args.student_arch == "auto" else args.student_arch
    student_is_v2 = student_arch == "maplenet_v2"

    temperature = float(args.temperature) if args.temperature is not None else (2.0 if student_is_v2 else 1.5)
    value_coef = float(args.value_coef) if args.value_coef is not None else (0.0 if student_is_v2 else 0.10)
    progress_coef = float(args.progress_coef) if student_is_v2 else 0.0
    threat_coef = float(args.threat_coef) if student_is_v2 else 0.0
    stance_coef = float(args.stance_coef) if student_is_v2 else 0.0

    val_root_str = args.val_data_dir or args.data_dir
    val_root = Path(val_root_str) if val_root_str else Path("")
    if args.analyze_only:
        if teacher_is_v2:
            raise ValueError(
                "--analyze-only structured layer/FFN sensitivity diagnostics currently apply to MapleNet v1; "
                "for MapleNetV2 distillation use --student-arch maplenet_v2 --student-preset small."
            )
        val_tensors = _sample_validation_tensors(val_root, max_samples=args.analyze_samples, seed=202)
        run_sensitivity_analysis(teacher, val_tensors, device, out_dir)
        return

    # Initialize student (check --resume first so stream_seed advances cleanly with resumed step)
    latest_path = out_dir / "ckpt_latest.pt"
    resume_ckpt: dict[str, Any] | None = None
    step = 0
    best_val_kl = float("inf")
    log_rows: list[dict[str, Any]] = []
    keep_layers_used: list[int] = []

    if args.resume and latest_path.exists():
        resume_ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        ckpt_arch = resume_ckpt.get("arch", "maplenet_v1")
        ckpt_cfg = resume_ckpt["model_config"]
        ckpt_is_v2 = ckpt_arch == MapleNetV2.ARCH_NAME or "stage1_layers" in ckpt_cfg
        student_is_v2 = ckpt_is_v2
        if ckpt_is_v2:
            student_cfg: ModelConfig | MapleNetV2Config = MapleNetV2Config(**ckpt_cfg)
            student: MapleNet | MapleNetV2 = MapleNetV2(student_cfg).to(device)
            student_arch = MapleNetV2.ARCH_NAME
            desc = (
                f"MapleNetV2 d={student_cfg.d_model}, heads={student_cfg.n_heads}, "
                f"layers={student_cfg.stage1_layers}+{student_cfg.stage2_layers}+{student_cfg.stage3_layers}, "
                f"d_ff={student_cfg.d_ff}"
            )
        else:
            student_cfg = ModelConfig(**ckpt_cfg)
            student = MapleNet(student_cfg).to(device)
            student_arch = "maplenet"
            keep_layers_used = list(range(student_cfg.n_layers))
            desc = f"MapleNet d={student_cfg.d_model}, {student_cfg.n_layers}L x d_ff={student_cfg.d_ff}"
        student.load_state_dict(resume_ckpt["actor"])
        step = int(resume_ckpt["step"])
        best_val_kl = float(resume_ckpt.get("best_val_kl", float("inf")))
        print(f"Loaded student structure from resume checkpoint ({desc})", flush=True)
    elif student_is_v2:
        student_cfg = MapleNetV2Config.from_preset(args.student_preset)
        if args.target_dmodel > 0:
            student_cfg.d_model = int(args.target_dmodel)
        if args.target_heads > 0:
            student_cfg.n_heads = int(args.target_heads)
        student = MapleNetV2(student_cfg).to(device)
        print(
            f"Initialized MapleNetV2 student (preset={args.student_preset}): "
            f"d={student_cfg.d_model}, heads={student_cfg.n_heads}, "
            f"layers={student_cfg.stage1_layers}+{student_cfg.stage2_layers}+{student_cfg.stage3_layers}, "
            f"d_ff={student_cfg.d_ff}",
            flush=True,
        )
    elif teacher_is_v2:
        student_cfg = ModelConfig(
            obs_channels=teacher.cfg.obs_channels,
            d_model=int(args.target_dmodel) if args.target_dmodel > 0 else 256,
            n_heads=int(args.target_heads) if args.target_heads > 0 else 8,
            n_layers=int(args.target_layers),
            d_ff=int(args.target_dff),
        )
        student = MapleNet(student_cfg).to(device)
        print(
            f"Initialized MapleNet v1 scratch student from v2 teacher: d={student_cfg.d_model}, "
            f"heads={student_cfg.n_heads}, {student_cfg.n_layers}L x d_ff={student_cfg.d_ff}",
            flush=True,
        )
    elif args.target_dmodel > 0 and args.target_dmodel != teacher.cfg.d_model:
        student_cfg = copy.deepcopy(teacher.cfg)
        student_cfg.d_model = int(args.target_dmodel)
        if args.target_heads > 0:
            student_cfg.n_heads = int(args.target_heads)
        student_cfg.n_layers = int(args.target_layers)
        student_cfg.d_ff = int(args.target_dff)
        student = MapleNet(student_cfg).to(device)
        print(
            f"Initialized compact scratch student for KD: d={student_cfg.d_model}, "
            f"heads={student_cfg.n_heads}, {student_cfg.n_layers}L x d_ff={student_cfg.d_ff}",
            flush=True,
        )
    else:
        assert isinstance(teacher, MapleNet)
        calib_tensors = _sample_validation_tensors(val_root, max_samples=min(args.analyze_samples, 512), seed=202)
        ffn_scores = compute_ffn_neuron_importance(teacher, calib_tensors["obs"], device)
        if args.keep_layers:
            keep_layers_used = sorted(int(i) for i in args.keep_layers)
        elif args.target_layers < len(teacher.blocks):
            with torch.inference_mode():
                t_pol, t_tp, t_wt, t_val = [], [], [], []
                for start in range(0, calib_tensors["obs"].shape[0], 64):
                    xb = calib_tensors["obs"][start : start + 64].to(device)
                    mb = calib_tensors["mask"][start : start + 64].to(device)
                    o = teacher(xb, mb, return_belief=True, return_value=True)
                    t_pol.append(o["logits"].float().cpu())
                    t_tp.append(o["tenpai_logits"].float().cpu())
                    t_wt.append(o["waits_logits"].float().cpu())
                    t_val.append(o["value"].float().cpu())
                t_out = {
                    "logits": torch.cat(t_pol, dim=0),
                    "tenpai_logits": torch.cat(t_tp, dim=0),
                    "waits_logits": torch.cat(t_wt, dim=0),
                    "value": torch.cat(t_val, dim=0),
                }
            layer_sens = compute_layer_drop_sensitivity(teacher, t_out, calib_tensors, device)
            keep_layers_used = select_layers_by_sensitivity(layer_sens, args.target_layers)
        else:
            keep_layers_used = list(range(len(teacher.blocks)))

        student = build_pruned_student(
            teacher,
            keep_layers=keep_layers_used,
            target_dff=args.target_dff,
            ffn_scores=ffn_scores,
        ).to(device)
        student_cfg = student.cfg

    # Build data loaders
    pin_mem = device.type == "cuda"
    loader_kw: dict[str, Any] = {
        "pin_memory": pin_mem,
        "persistent_workers": (args.num_workers > 0),
    }
    if args.num_workers > 0:
        loader_kw["prefetch_factor"] = max(1, int(args.prefetch_factor))

    stream_seed = args.seed + step
    if args.riichilab_raw_dir:
        if not args.leaderboard:
            ap.error("--leaderboard is required when --riichilab-raw-dir is set.")
        train_ds: Any = RiichiLabStreamingDataset(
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
            pattern=args.zip_pattern,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=True,
            **loader_kw,
        )
        data_desc = (
            f"riichilab_streaming zips={len(train_ds.zip_files)} games={train_ds.num_games:,} "
            f"seed={stream_seed} buf={args.shuffle_buffer}"
        )
    elif args.parquet_dir:
        pfiles = sorted(Path(args.parquet_dir).rglob("*.parquet"))
        train_ds = ParquetStreamingDataset(
            pfiles, split="train", shuffle_buffer=args.shuffle_buffer, augmented=args.augmented
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, num_workers=args.num_workers, **loader_kw
        )
        data_desc = f"parquet_streaming files={len(pfiles)}"
    elif args.data_dir:
        train_shards = discover_shards(args.data_dir, "train")
        train_ds = ShardedDecisionDataset(train_shards, load_oracle=False)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=len(train_ds) >= args.batch_size,
            **loader_kw,
        )
        data_desc = f"shards samples={len(train_ds):,}"
    else:
        raise ValueError("Must provide one of --riichilab-raw-dir, --parquet-dir, or --data-dir")

    val_shards = discover_shards(val_root, "val") if val_root_str else []
    if not val_shards and args.val_data_dir:
        val_dir_path = Path(args.val_data_dir)
        if val_dir_path.is_dir():
            val_shards = sorted(
                p for p in val_dir_path.iterdir() if p.is_dir() and (p / "meta.json").exists()
            )
    val_bs = min(args.batch_size, 256)
    if val_shards:
        val_ds = ShardedDecisionDataset(val_shards, load_oracle=False)
        val_loader: DataLoader | None = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=0)
    elif args.riichilab_raw_dir:
        val_stream_ds = RiichiLabStreamingDataset(
            raw_dir=args.riichilab_raw_dir,
            leaderboard_path=args.leaderboard,
            rule_tree_path=args.rule_tree or None,
            split="val",
            val_ratio=args.val_ratio,
            min_rating=args.min_rating,
            min_games=args.min_games,
            shuffle_buffer=min(args.shuffle_buffer, 1024),
            skip_forced=True,
            infinite=False,
            seed=args.seed,
            pattern=args.zip_pattern,
        )
        val_loader = DataLoader(val_stream_ds, batch_size=val_bs, num_workers=0)
    elif args.parquet_dir:
        pfiles = sorted(Path(args.parquet_dir).rglob("*.parquet"))
        val_loader = DataLoader(
            ParquetStreamingDataset(pfiles, split="val", shuffle_buffer=1024),
            batch_size=val_bs,
            num_workers=0,
        )
    else:
        val_loader = None

    amp_desc = "bf16" if use_bf16 else ("fp16" if use_amp else "off")
    if isinstance(student_cfg, MapleNetV2Config):
        arch_desc = (
            f"MapleNetV2 d={student_cfg.d_model}, "
            f"{student_cfg.stage1_layers}+{student_cfg.stage2_layers}+{student_cfg.stage3_layers}L x d_ff={student_cfg.d_ff}"
        )
    else:
        arch_desc = (
            f"MapleNet d={student_cfg.d_model}, {student_cfg.n_layers}L (keep={keep_layers_used}) x d_ff={student_cfg.d_ff}"
        )
    print(
        f"Distill setup: teacher={teacher_arch} ({_total_params(teacher):,}) -> student={arch_desc} "
        f"| params={_total_params(student):,} ({_total_params(student)/_total_params(teacher)*100:.1f}% of teacher) "
        f"| data=({data_desc}) | T={temperature} | device={device} amp={amp_desc} compile={args.compile}",
        flush=True,
    )

    if args.compile and device.type == "cuda":
        student = torch.compile(student)  # type: ignore[assignment]
        teacher = torch.compile(teacher)  # type: ignore[assignment]

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if resume_ckpt is not None:
        opt.load_state_dict(resume_ckpt["optimizer"])
        if use_scaler and resume_ckpt.get("scaler"):
            scaler.load_state_dict(resume_ckpt["scaler"])
        if "rng_cpu" in resume_ckpt:
            torch.set_rng_state(resume_ckpt["rng_cpu"])
        if device.type == "cuda" and "rng_cuda" in resume_ckpt:
            torch.cuda.set_rng_state_all(resume_ckpt["rng_cuda"])
        log_file = out_dir / "distill_log.json"
        if log_file.exists():
            log_rows = json.loads(log_file.read_text(encoding="utf-8"))
        print(f"Resumed distillation from step={step}, best_val_kl={best_val_kl:.5f}", flush=True)

    def get_lr(s: int) -> float:
        if s < args.warmup_steps:
            return args.lr * float(s + 1) / float(max(args.warmup_steps, 1))
        progress = min(1.0, float(s - args.warmup_steps) / float(max(args.max_steps - args.warmup_steps, 1)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    data_iter = iter(train_loader)
    t0 = time.perf_counter()
    running_keys = (
        "loss",
        "pol_kl",
        "pol_ce",
        "tp_loss",
        "wt_loss",
        "prog_loss",
        "threat_loss",
        "stance_loss",
        "top1_agree",
        "acc_gt",
    )
    running = {k: 0.0 for k in running_keys}
    running_n = 0

    while step < args.max_steps:
        student.train()
        teacher.eval()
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

            obs = batch["obs"].to(device, non_blocking=True).float()
            action = batch["action"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            tenpai = batch["tenpai"].to(device, non_blocking=True)
            waits = batch["waits"].to(device, non_blocking=True)
            opp_progress = batch["opp_progress"].to(device, non_blocking=True) if "opp_progress" in batch else None
            opp_threat = batch["opp_threat"].to(device, non_blocking=True) if "opp_threat" in batch else None
            has_opp_threat = (
                batch["has_opp_threat"].to(device, non_blocking=True).float()
                if "has_opp_threat" in batch
                else None
            )
            sample_weights = (
                _compute_sample_weights(batch, args.rule_disagree_boost, args.crit_defense_boost, device)
                if student_is_v2 or args.riichilab_raw_dir
                else None
            )

            need_val = value_coef > 0.0
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                with torch.no_grad():
                    t_out = teacher(obs, mask, return_belief=True, return_value=need_val)
                s_out = student(obs, mask, return_belief=True, return_value=need_val)
                loss, m = compute_distill_losses(
                    s_out,
                    t_out,
                    action,
                    mask,
                    tenpai,
                    waits,
                    temperature=temperature,
                    gt_ce_coef=args.gt_ce_coef,
                    tenpai_coef=args.tenpai_coef,
                    waits_coef=args.waits_coef,
                    value_coef=value_coef,
                    sample_weights=sample_weights,
                    opp_progress=opp_progress,
                    opp_threat=opp_threat,
                    has_opp_threat=has_opp_threat,
                    progress_coef=progress_coef,
                    threat_coef=threat_coef,
                    stance_coef=stance_coef,
                    stance_temperature=temperature,
                )
                loss_scaled = loss / args.grad_accum

            scaler.scale(loss_scaled).backward()
            for k in running:
                running[k] += m[k]
            running_n += 1

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % args.log_every == 0 or step == args.max_steps:
            dt = time.perf_counter() - t0
            avg = {k: running[k] / max(running_n, 1) for k in running}
            extra_v2 = (
                f" thr={avg['threat_loss']:.4f} st={avg['stance_loss']:.4f}"
                if student_is_v2
                else ""
            )
            print(
                f"step={step:05d}/{args.max_steps} lr={lr_now:.2e} "
                f"loss={avg['loss']:.4f} kl={avg['pol_kl']:.4f} agree={avg['top1_agree']*100:5.2f}% "
                f"tp={avg['tp_loss']:.4f} wt={avg['wt_loss']:.4f}{extra_v2} ({dt:.1f}s)",
                flush=True,
            )
            log_rows.append({"step": step, **avg})
            running = {k: 0.0 for k in running_keys}
            running_n = 0

        if val_loader is not None and (step % args.eval_every == 0 or step == args.max_steps):
            val_m = evaluate_distill(
                student,
                teacher,
                val_loader,
                device,
                use_amp,
                max_batches=args.eval_max_batches,
                amp_dtype=amp_dtype,
            )
            extra_val = (
                f" thr_mae={val_m['val_thr_mae']:.5f} st_kl={val_m['val_stance_kl']:.5f}"
                if "val_thr_mae" in val_m
                else ""
            )
            print(
                f"  [VAL step={step}] kl={val_m['val_pol_kl']:.5f} agree={val_m['val_top1_agree']*100:5.2f}% "
                f"acc_gt={val_m['val_acc_gt']*100:5.2f}% tp_mae={val_m['val_tp_mae']:.5f} "
                f"wt_mae={val_m['val_wt_mae']:.5f} tp_bce={val_m['val_tp_gt_bce']:.4f}{extra_val}",
                flush=True,
            )
            log_rows.append({"step": step, **val_m})
            if val_m["val_pol_kl"] < best_val_kl:
                best_val_kl = val_m["val_pol_kl"]
                save_distill_checkpoint(out_dir, student, student_cfg, opt, scaler, step, best_val_kl, tag="best")

        if step % args.save_every == 0 or step == args.max_steps:
            save_distill_checkpoint(out_dir, student, student_cfg, opt, scaler, step, best_val_kl, tag="latest")
            _write_json_atomic(out_dir / "distill_log.json", log_rows)

    _write_json_atomic(out_dir / "distill_log.json", log_rows)
    print(f"Distillation finished at step={step}, best_val_kl={best_val_kl:.5f}", flush=True)


if __name__ == "__main__":
    main()
