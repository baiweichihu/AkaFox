#!/usr/bin/env python3
"""Fast deterministic Belief Head + Policy Drift benchmark over fixed oracle gameplays."""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import libriichi
import numpy as np
import torch
import torch.nn.functional as F

from akafox.engines import MapleNetEngine, MortalOnnxEngine, load_maplenet_checkpoint
from akafox.features import OBS_VERSION, extract_belief_targets


def build_cache(
    bc_ckpt: Path,
    opp_onnx: Path,
    cache_path: Path,
    num_games: int = 40,
    seed_start: int = 80000,
    seed_key: int = 20261227,
    device: str = "cuda",
    use_amp: bool = True,
) -> None:
    dev = torch.device(device)
    model = load_maplenet_checkpoint(bc_ckpt, dev)
    chal = MapleNetEngine(model, name="bc_probe", version=OBS_VERSION, device=dev, enable_amp=use_amp, deterministic=True)
    champ = MortalOnnxEngine(opp_onnx, name="opp_probe")

    tmp_dir = Path(tempfile.mkdtemp(prefix="belief_cache_"))
    loader = libriichi.dataset.GameplayLoader(
        OBS_VERSION, oracle=True, player_names=["bc_probe"], always_include_kan_select=False
    )
    all_obs, all_masks, all_tenpai, all_waits = [], [], [], []
    try:
        num_seeds = max(1, (num_games + 3) // 4)
        arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=str(tmp_dir))
        arena.py_vs_py(challenger=chal, champion=champ, seed_start=(seed_start, seed_key), seed_count=num_seeds)
        for gz_path in sorted(tmp_dir.glob("*.json.gz")):
            with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                gps = loader.load_log(fh.read())
            if not gps:
                continue
            gp = gps[0]
            obs_list = gp.take_obs()
            inv_list = gp.take_invisible_obs()
            masks_list = gp.take_masks()
            if not obs_list:
                continue
            obs_arr = np.stack(obs_list, axis=0).astype(np.float16)
            inv_arr = np.stack(inv_list, axis=0).astype(np.float32)
            masks_arr = np.stack(masks_list, axis=0).astype(bool)
            non_forced = masks_arr.sum(axis=1) > 1
            if not np.any(non_forced):
                continue
            tp, wt = extract_belief_targets(inv_arr[non_forced])
            all_obs.append(obs_arr[non_forced])
            all_masks.append(masks_arr[non_forced])
            all_tenpai.append(tp.astype(np.float16))
            all_waits.append(wt.astype(np.float16))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    obs_cat = np.concatenate(all_obs, axis=0)
    masks_cat = np.concatenate(all_masks, axis=0)
    tenpai_cat = np.concatenate(all_tenpai, axis=0)
    waits_cat = np.concatenate(all_waits, axis=0)

    # Precompute BC logits for fast KL / agreement tracking
    bc_logits_list = []
    with torch.inference_mode():
        for i in range(0, len(obs_cat), 256):
            ob = torch.from_numpy(obs_cat[i : i + 256].astype(np.float32)).to(dev)
            mk = torch.from_numpy(masks_cat[i : i + 256]).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp and dev.type == "cuda"):
                out = model(ob, mk, return_belief=False, return_value=False)
            bc_logits_list.append(out["logits"].float().cpu().numpy().astype(np.float16))
    bc_logits = np.concatenate(bc_logits_list, axis=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        obs=obs_cat,
        masks=masks_cat,
        tenpai=tenpai_cat,
        waits=waits_cat,
        bc_logits=bc_logits,
    )
    print(f"Saved belief benchmark cache: {cache_path} ({len(obs_cat)} steps)", flush=True)


@torch.inference_mode()
def evaluate_checkpoint(
    ckpt_path: Path,
    cache_path: Path,
    device: str = "cuda",
    use_amp: bool = True,
    batch_size: int = 256,
) -> dict[str, float]:
    data = np.load(cache_path)
    obs_all = data["obs"]
    masks_all = data["masks"]
    tenpai_all = data["tenpai"].astype(np.float32)
    waits_all = data["waits"].astype(np.float32)
    bc_logits_all = data["bc_logits"].astype(np.float32)

    dev = torch.device(device)
    model = load_maplenet_checkpoint(ckpt_path, dev)

    n = len(obs_all)
    tp_bce_sum = 0.0
    tp_correct = 0
    tp_total = 0
    wt_bce_sum = 0.0
    wt_denom = 0.0
    wt_top1_hits = 0
    wt_tenpai_count = 0
    kl_rev_sum = 0.0
    kl_fwd_sum = 0.0
    agree_top1 = 0
    call_prob_model_sum = 0.0
    call_prob_bc_sum = 0.0
    call_opp_count = 0

    pos_w = torch.tensor(8.0, device=dev, dtype=torch.float32)

    for i in range(0, n, batch_size):
        ob = torch.from_numpy(obs_all[i : i + batch_size].astype(np.float32)).to(dev)
        mk = torch.from_numpy(masks_all[i : i + batch_size]).to(dev)
        tp = torch.from_numpy(tenpai_all[i : i + batch_size]).to(dev)
        wt = torch.from_numpy(waits_all[i : i + batch_size]).to(dev)
        bc_l = torch.from_numpy(bc_logits_all[i : i + batch_size]).to(dev).masked_fill(~mk, -1e9)

        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp and dev.type == "cuda"):
            out = model(ob, mk, return_belief=True, return_value=False)

        logits = out["logits"].float().masked_fill(~mk, -1e9)
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        bc_logp = F.log_softmax(bc_l, dim=-1)
        bc_probs = bc_logp.exp()

        kl_rev = torch.where(mk, probs * (logp - bc_logp), torch.zeros_like(logp)).sum(dim=-1)
        kl_fwd = torch.where(mk, bc_probs * (bc_logp - logp), torch.zeros_like(logp)).sum(dim=-1)
        kl_rev_sum += float(kl_rev.sum().item())
        kl_fwd_sum += float(kl_fwd.sum().item())
        agree_top1 += int((logits.argmax(dim=-1) == bc_l.argmax(dim=-1)).sum().item())

        # Track calling probability when chi/pon/kan (actions 38..42) is legal vs pass (45)
        can_call = mk[:, 38:43].any(dim=-1) & mk[:, 45]
        if can_call.any():
            call_prob_model_sum += float(probs[can_call, 38:43].sum(dim=-1).sum().item())
            call_prob_bc_sum += float(bc_probs[can_call, 38:43].sum(dim=-1).sum().item())
            call_opp_count += int(can_call.sum().item())

        tp_logits = out["tenpai_logits"].float()
        tp_bce_sum += float(F.binary_cross_entropy_with_logits(tp_logits, tp, reduction="sum").item())
        tp_correct += int(((tp_logits > 0.0).float() == tp).sum().item())
        tp_total += int(tp.numel())

        wt_logits = out["waits_logits"].float()
        tp_mask = tp.unsqueeze(-1)
        wt_bce = F.binary_cross_entropy_with_logits(wt_logits, wt, pos_weight=pos_w, reduction="none")
        wt_bce_sum += float((wt_bce * tp_mask).sum().item())
        wt_denom += float((tp_mask.sum() * wt.shape[-1]).item())

        tp_bool = tp > 0.5
        if tp_bool.any():
            pred_tile = wt_logits[tp_bool].argmax(dim=-1)
            gt_wt = wt[tp_bool]
            hits = gt_wt.gather(1, pred_tile.unsqueeze(1)).squeeze(1) > 0.5
            wt_top1_hits += int(hits.sum().item())
            wt_tenpai_count += int(tp_bool.sum().item())

    return {
        "num_steps": float(n),
        "tenpai_bce": tp_bce_sum / max(tp_total, 1),
        "tenpai_acc": tp_correct / max(tp_total, 1),
        "waits_bce": wt_bce_sum / max(wt_denom, 1.0),
        "waits_top1_hit": wt_top1_hits / max(wt_tenpai_count, 1),
        "kl_rev_vs_bc": kl_rev_sum / max(n, 1),
        "kl_fwd_vs_bc": kl_fwd_sum / max(n, 1),
        "top1_agree_vs_bc": agree_top1 / max(n, 1),
        "call_prob_model": call_prob_model_sum / max(call_opp_count, 1),
        "call_prob_bc": call_prob_bc_sum / max(call_opp_count, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/rl_v2/belief_bench.npz")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--bc-ckpt", default="runs/bc_maplenet_full_4090/bc_best_actor.pt")
    ap.add_argument("--opp-onnx", default="assets/mortal4/model.onnx")
    ap.add_argument("--num-games", type=int, default=40)
    ap.add_argument("--eval-ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    cache_p = Path(args.cache)
    if args.build_cache or not cache_p.exists():
        build_cache(
            bc_ckpt=Path(args.bc_ckpt),
            opp_onnx=Path(args.opp_onnx),
            cache_path=cache_p,
            num_games=args.num_games,
            device=args.device,
            use_amp=args.amp,
        )
    if args.eval_ckpt:
        res = evaluate_checkpoint(Path(args.eval_ckpt), cache_p, device=args.device, use_amp=args.amp)
        print(json.dumps(res, indent=2), flush=True)
        if args.out_json:
            op = Path(args.out_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
