"""End-to-end real-data verification checks for AkaFox / MapleNet."""

from __future__ import annotations

import json
from pathlib import Path

import libriichi
import numpy as np
import torch

from akafox.dataset import ShardedDecisionDataset, discover_shards
from akafox.features import ACTION_SPACE, OBS_CHANNELS, ORACLE_OBS_CHANNELS, extract_belief_targets
from akafox.grp import GlobalRewardPredictor, encode_grp_state, grp_expected_pt
from akafox.model import MapleNet, OracleCritic, build_actor_critic


def test_real_shard_and_model_forward_backward() -> None:
    shards = discover_shards("data/smoke_shards", "val")
    assert shards, "Expected extracted validation shard in data/smoke_shards/val"
    ds = ShardedDecisionDataset(shards, load_oracle=True)
    sample = ds[0]
    assert sample["obs"].shape == (OBS_CHANNELS, 34)
    assert sample["invisible_obs"].shape == (ORACLE_OBS_CHANNELS, 34)
    assert sample["mask"].shape == (ACTION_SPACE,)

    actor, critic, _ = build_actor_critic("tiny")
    obs = sample["obs"].unsqueeze(0).float()
    inv = sample["invisible_obs"].unsqueeze(0).float()
    mask = sample["mask"].unsqueeze(0)
    out = actor(obs, mask, return_belief=True, return_value=True)
    assert out["logits"].shape == (1, ACTION_SPACE)
    assert out["tenpai_logits"].shape == (1, 3)
    assert out["waits_logits"].shape == (1, 3, 34)
    assert out["value"].shape == (1,)

    v_pt, v_sc = critic(obs, inv, return_aux=True)
    assert v_pt.shape == (1,) and v_sc.shape == (1,)
    (out["logits"].sum() + v_pt.sum() + v_sc.sum()).backward()


def test_grp_symmetry_and_checkpoint() -> None:
    ckpt_path = Path("runs/grp/grp.pt")
    assert ckpt_path.exists(), "Expected trained GRP checkpoint at runs/grp/grp.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    grp = GlobalRewardPredictor(hidden_dim=int(ckpt.get("hidden_dim", 128))).eval()
    grp.load_state_dict(ckpt["model"])

    scores = np.array([[45000, 25000, 18000, 12000]], dtype=np.float32)
    pt0 = grp_expected_pt(grp, [7], [0], [0], scores, player_id=0)[0]
    pt3 = grp_expected_pt(grp, [7], [0], [0], scores, player_id=3)[0]
    assert pt0 > pt3, f"Expected S4 1st place pt ({pt0}) > 4th place pt ({pt3})"


def test_libriichi_obs_and_belief_consistency() -> None:
    assert libriichi.consts.obs_shape(4) == (OBS_CHANNELS, 34)
    assert libriichi.consts.oracle_obs_shape(4) == (ORACLE_OBS_CHANNELS, 34)
    ps = libriichi.state.PlayerState(0)
    obs, mask = ps.encode_obs(4, False)
    assert obs.shape == (OBS_CHANNELS, 34)
    assert mask.shape == (ACTION_SPACE,)
    tp, wt = extract_belief_targets(np.zeros((2, ORACLE_OBS_CHANNELS, 34), dtype=np.float32))
    assert tp.shape == (2, 3) and wt.shape == (2, 3, 34)


if __name__ == "__main__":
    test_real_shard_and_model_forward_backward()
    test_grp_symmetry_and_checkpoint()
    test_libriichi_obs_and_belief_consistency()
    print("ALL_SMOKE_TESTS_PASSED")
