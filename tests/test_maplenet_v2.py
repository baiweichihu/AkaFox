"""Unit and integration tests for MapleNet v2 architecture, features, weighting, and rule-tree tagging."""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import torch

from akafox.dataset import (
    CC_BY_4_0_CUTOFF_DATE,
    RiichiLabStreamingDataset,
    filter_cc_by_4_0_zips,
    is_riichilab_val_game,
)
from akafox.engines import MapleNetEngine, load_maplenet_checkpoint
from akafox.features import (
    OBS_CHANNELS,
    ORACLE_OBS_CHANNELS,
    compute_bot_rating_weight,
    compute_critical_mask,
    extract_belief_and_threat_targets,
)
from akafox.model import count_parameters
from akafox.model_v2 import MapleNetV2, MapleNetV2Config


def test_maplenet_v2_forward_backward_and_presets() -> None:
    for preset in ("tiny", "small", "default"):
        cfg = MapleNetV2Config.from_preset(preset)
        model = MapleNetV2(cfg)
        n_params = count_parameters(model)
        if preset == "default":
            assert 18_000_000 < n_params < 26_000_000, f"Unexpected default param count: {n_params}"
        elif preset == "small":
            assert 5_000_000 < n_params < 8_500_000, f"Unexpected small param count: {n_params}"

    cfg = MapleNetV2Config.from_preset("tiny")
    model = MapleNetV2(cfg)
    obs = torch.randn(4, OBS_CHANNELS, 34)
    masks = torch.zeros(4, 46, dtype=torch.bool)
    masks[:, [0, 5, 13, 37, 45]] = True

    out = model(obs, masks, return_belief=True, return_value=True)
    assert out["logits"].shape == (4, 46)
    assert out["tenpai_logits"].shape == (4, 3)
    assert out["waits_logits"].shape == (4, 3, 34)
    assert out["opp_progress"].shape == (4, 3)
    assert out["opp_threat"].shape == (4, 3)
    assert out["stance_logits"].shape == (4, 3)
    assert out["stance_probs"].shape == (4, 3)
    assert out["value"].shape == (4,)

    # Masked-out actions must be suppressed to -1e9
    assert float(out["logits"][0, 1].item()) <= -1e8
    assert torch.allclose(out["stance_probs"].sum(dim=-1), torch.ones(4), atol=1e-5)
    assert (out["opp_progress"] >= 0.0).all() and (out["opp_progress"] <= 1.0).all()
    assert (out["opp_threat"] >= 0.0).all() and (out["opp_threat"] <= 1.0).all()

    # Verify gradients reach Stage 1 belief injection AND Stage 2 stance head from policy loss
    loss = out["logits"][:, 0].mean() + out["value"].mean()
    loss.backward()
    assert model.belief_tile_gate.grad is not None and float(model.belief_tile_gate.grad.abs()) > 0.0
    assert model.stance_gate.grad is not None and float(model.stance_gate.grad.abs()) > 0.0


def test_maplenet_v2_checkpoint_and_engine_compat() -> None:
    cfg = MapleNetV2Config.from_preset("tiny")
    model = MapleNetV2(cfg).eval()
    obs_np = np.random.randn(2, OBS_CHANNELS, 34).astype(np.float32)
    masks_np = np.zeros((2, 46), dtype=bool)
    masks_np[:, [2, 10, 45]] = True

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "v2_actor.pt"
        torch.save(
            {"arch": MapleNetV2.ARCH_NAME, "actor": model.state_dict(), "model_config": cfg.__dict__},
            ckpt_path,
        )
        loaded = load_maplenet_checkpoint(ckpt_path, device="cpu")
        assert isinstance(loaded, MapleNetV2)

        engine = MapleNetEngine(loaded, name="maplenet_v2_test", device="cpu")
        actions, q_vals, ret_masks, greedy = engine.react_batch(
            [obs_np[0], obs_np[1]], [masks_np[0], masks_np[1]], None
        )
        assert len(actions) == 2
        assert all(a in (2, 10, 45) for a in actions)
        assert all(greedy)

        pred = engine.predict_batch([obs_np[0]], [masks_np[0]], return_belief=True, return_value=True)
        assert pred["logits"].shape == (1, 46)
        assert pred["tenpai_logits"].shape == (1, 3)
        assert pred["waits_logits"].shape == (1, 3, 34)
        assert pred["opp_progress"].shape == (1, 3)
        assert pred["opp_threat"].shape == (1, 3)
        assert pred["stance_probs"].shape == (1, 3)
        assert pred["value"].shape == (1,)


def test_bot_rating_weight_and_threat_targets() -> None:
    assert compute_bot_rating_weight(1850, 500) == 0.0
    assert compute_bot_rating_weight(1980, 10) == 0.0
    w_1880 = compute_bot_rating_weight(1880, 100)
    w_1920 = compute_bot_rating_weight(1920, 100)
    w_1960 = compute_bot_rating_weight(1960, 100)
    assert 0.25 <= w_1880 < w_1920 < w_1960 <= 3.0
    assert abs(w_1920 - 1.0) < 1e-6

    inv = np.zeros((2, ORACLE_OBS_CHANNELS, 34), dtype=np.float32)
    # Sample 0, opp 0: tenpai (row 7 = 1, row 14 = 0.0), 2 akas (rows 4,5 = 1), 2 waits (row 15 tiles 0,3)
    inv[0, 4, :] = 1.0
    inv[0, 5, :] = 1.0
    inv[0, 7, :] = 1.0
    inv[0, 14, :] = 0.0
    inv[0, 15, [0, 3]] = 1.0
    # Sample 0, opp 1: 3-shanten (row 17+14 = 0.5)
    inv[0, 17 + 14, :] = 0.5
    # Sample 1, all opps 6-shanten
    inv[1, 14, :] = 1.0
    inv[1, 17 + 14, :] = 1.0
    inv[1, 34 + 14, :] = 1.0

    tp, wt, prog, thr = extract_belief_and_threat_targets(inv)
    assert tp[0, 0] == 1.0 and tp[0, 1] == 0.0
    assert wt[0, 0, 0] == 1.0 and wt[0, 0, 3] == 1.0 and wt[0, 0].sum() == 2.0
    assert abs(prog[0, 0] - 1.0) < 1e-5 and abs(prog[0, 1] - 0.5) < 1e-5 and abs(prog[1, 0]) < 1e-5
    assert thr[0, 0] > 0.80 and thr[0, 1] < 0.30 and thr[1, 0] == 0.0

    masks = np.zeros((2, 46), dtype=bool)
    masks[:, [0, 1]] = True
    masks[0, 37] = True
    actions = np.array([37, 0], dtype=np.int64)
    crit = compute_critical_mask(masks, actions, tp, thr)
    assert int(crit[0]) == (1 | 2 | 4 | 8)
    assert int(crit[1]) == 0


def _load_script_module(rel_path: str, mod_name: str):
    root = Path(__file__).resolve().parents[1]
    script_path = root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cc_by_4_0_cutoff_filters() -> None:
    fetch_mod = _load_script_module("scripts/fetch_riichilab_logs.py", "fetch_riichilab_logs_test")
    assert fetch_mod.CC_BY_4_0_CUTOFF_DATE == "2026-12-13"
    assert CC_BY_4_0_CUTOFF_DATE == "2026-12-13"

    raw_entries = [
        {"date": "2026-12-11", "path": "a.zip"},
        {"date": "2026-12-12", "path": "b.zip"},
        {"date": "2026-12-13", "path": "c.zip"},
        {"date": "2026-12-26", "path": "d.zip"},
        {"date": "bad-date", "path": "e.zip"},
    ]
    kept = fetch_mod.filter_cc_by_4_0_entries(raw_entries)
    assert [e["date"] for e in kept] == ["2026-12-13", "2026-12-26"]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name in ("2026-12-12.zip", "2026-12-13.zip", "2026-12-26.zip", "misc.zip"):
            (root / name).write_bytes(b"")
        kept_zips = filter_cc_by_4_0_zips(root)
        assert [p.name for p in kept_zips] == ["2026-12-13.zip", "2026-12-26.zip"]


def test_riichilab_streaming_dataset_schema_and_zero_leakage() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "riichilab_raw"
    sample_zip = raw_dir / "2026-12-26.zip"
    lb_path = raw_dir / "leaderboard_full.json"
    if not (sample_zip.exists() and lb_path.exists()):
        return

    extract_mod = _load_script_module("scripts/extract_riichilab_dataset.py", "extract_riichilab_dataset_test")
    rule_tree_path = root / "runs" / "rule_distill" / "rule_tree_optimal.json"
    rt_arg = rule_tree_path if rule_tree_path.exists() else None

    train_ds = RiichiLabStreamingDataset(
        raw_dir=raw_dir,
        leaderboard_path=lb_path,
        rule_tree_path=rt_arg,
        split="train",
        val_ratio=0.05,
        shuffle_buffer=64,
        infinite=False,
        seed=42,
        pattern="2026-12-26.zip",
    )
    val_ds = RiichiLabStreamingDataset(
        raw_dir=raw_dir,
        leaderboard_path=lb_path,
        rule_tree_path=rt_arg,
        split="val",
        val_ratio=0.05,
        shuffle_buffer=64,
        infinite=False,
        seed=42,
        pattern="2026-12-26.zip",
    )

    train_uuids = {gid for _, gid, _ in train_ds._game_index}
    val_uuids = {gid for _, gid, _ in val_ds._game_index}
    assert len(train_uuids) > 0 and len(val_uuids) > 0
    assert train_uuids.isdisjoint(val_uuids), "Train/val split leaked overlapping game_uuids!"
    for gid in list(val_uuids)[:50]:
        assert is_riichilab_val_game(gid, 0.05) is True
        assert extract_mod._is_val_game(gid, 0.05) is True
    for gid in list(train_uuids)[:50]:
        assert is_riichilab_val_game(gid, 0.05) is False
        assert extract_mod._is_val_game(gid, 0.05) is False

    expected_keys = {
        "obs",
        "action",
        "mask",
        "tenpai",
        "waits",
        "opp_progress",
        "opp_threat",
        "weight",
        "critical_mask",
        "rule_disagree",
        "has_opp_threat",
    }
    it = iter(train_ds)
    disagree_vals: list[int] = []
    for _ in range(32):
        sample = next(it)
        assert set(sample.keys()) == expected_keys
        assert sample["obs"].dtype == torch.float16 and sample["obs"].shape == (OBS_CHANNELS, 34)
        assert sample["action"].dtype == torch.int64 and sample["action"].shape == ()
        assert sample["mask"].dtype == torch.bool and sample["mask"].shape == (46,)
        assert bool(sample["mask"][int(sample["action"].item())].item()) is True
        assert sample["tenpai"].dtype == torch.float32 and sample["tenpai"].shape == (3,)
        assert sample["waits"].dtype == torch.float32 and sample["waits"].shape == (3, 34)
        assert sample["opp_progress"].dtype == torch.float32 and sample["opp_progress"].shape == (3,)
        assert sample["opp_threat"].dtype == torch.float32 and sample["opp_threat"].shape == (3,)
        assert sample["weight"].dtype == torch.float32 and sample["weight"].shape == ()
        assert 0.25 <= float(sample["weight"].item()) <= 3.0
        assert sample["critical_mask"].dtype == torch.uint8 and sample["critical_mask"].shape == ()
        assert sample["rule_disagree"].dtype == torch.uint8 and sample["rule_disagree"].shape == ()
        rd_val = int(sample["rule_disagree"].item())
        assert rd_val in (0, 1)
        disagree_vals.append(rd_val)
        assert sample["has_opp_threat"].dtype == torch.float32 and float(sample["has_opp_threat"].item()) == 1.0

    if rt_arg is not None:
        # With an active rule tree over 32 samples, rule_disagree should be valid binary flags
        assert all(v in (0, 1) for v in disagree_vals)


def test_train_bc_v2_load_init_weights() -> None:
    train_mod = _load_script_module("scripts/train_bc_v2.py", "train_bc_v2_test")
    cfg = MapleNetV2Config.from_preset("tiny")
    src = MapleNetV2(cfg)
    with torch.no_grad():
        src.belief_tile_gate.fill_(0.77)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Format 1: actor dict checkpoint
        actor_ckpt = root / "actor_ckpt.pt"
        torch.save(
            {
                "arch": MapleNetV2.ARCH_NAME,
                "actor": src.state_dict(),
                "model_config": cfg.__dict__,
                "step": 92000,
                "best_val_loss": 0.5124,
            },
            actor_ckpt,
        )
        dst1 = MapleNetV2(cfg)
        meta1 = train_mod.load_init_weights(dst1, actor_ckpt)
        assert meta1["source_step"] == 92000
        assert abs(float(dst1.belief_tile_gate.item()) - 0.77) < 1e-6

        # Format 2: raw state_dict
        raw_ckpt = root / "raw_sd.pt"
        torch.save(src.state_dict(), raw_ckpt)
        dst2 = MapleNetV2(cfg)
        train_mod.load_init_weights(dst2, raw_ckpt)
        assert abs(float(dst2.belief_tile_gate.item()) - 0.77) < 1e-6


if __name__ == "__main__":
    test_maplenet_v2_forward_backward_and_presets()
    test_maplenet_v2_checkpoint_and_engine_compat()
    test_bot_rating_weight_and_threat_targets()
    test_cc_by_4_0_cutoff_filters()
    test_riichilab_streaming_dataset_schema_and_zero_leakage()
    test_train_bc_v2_load_init_weights()
    print("ALL_MAPLENET_V2_TESTS_PASSED")
