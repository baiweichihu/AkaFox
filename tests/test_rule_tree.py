"""Unit tests for the pure-NumPy interpretable RuleTreeEngine."""

from __future__ import annotations

import json
from pathlib import Path

import libriichi
import numpy as np

from akafox.rule_tree import (
    ACTION_AGARI,
    ACTION_PASS,
    ACTION_RIICHI,
    ATTACK_TILE_FEATURES,
    DEFENSE_TILE_FEATURES,
    RuleTreeEngine,
    SimpleCartTree,
    decode_obs_context,
)


def _sample_obs_mask():
    t = libriichi.arena.InteractiveTable(
        seed=(1234, 9), aka_dora=True, negative_points_continue=False, length=2
    )
    req = json.loads(t.poll())
    ps = libriichi.state.PlayerState(0)
    for ev in req["events"]:
        if ev["type"] == "start_kyoku":
            ev = dict(ev, tehais=[ev["tehais"][0], ["?"] * 13, ["?"] * 13, ["?"] * 13])
        ps.update(json.dumps(ev))
    return ps, ps.encode_obs(4, False)


def test_decode_obs_context_matches_player_state():
    ps, (obs, mask) = _sample_obs_mask()
    ctx = decode_obs_context(obs, mask)
    assert np.allclose(ctx["tehai"], list(ps.tehai))
    assert ctx["shanten"] == min(ps.shanten, 6)
    assert ctx["attack_mat"].shape[1] == len(ATTACK_TILE_FEATURES)
    assert ctx["defense_mat"].shape[1] == len(DEFENSE_TILE_FEATURES)
    assert len(ctx["legal_disc_actions"]) == int(mask[:37].sum())


def test_rule_tree_priorities_and_red5_guard():
    rs = {
        "name": "test_minimal",
        "attack_weights": {"ev_rel": 1.0, "keep_shanten": 1.0},
        "defense_weights": {"genbutsu_all": 5.0},
        "policy": {"riichi_prob_thresh": 0.5},
    }
    eng = RuleTreeEngine(rs, name="test_rt")
    _, (obs, mask) = _sample_obs_mask()

    # 1. Agari always takes Priority 1
    m_agari = mask.copy()
    m_agari[ACTION_AGARI] = True
    acts, _, _, _ = eng.react_batch([obs], [m_agari], None)
    assert acts[0] == ACTION_AGARI

    # 2. Never discard red 5m (34) when plain 5m (4) is also legal
    m_red = np.zeros(46, dtype=bool)
    m_red[4] = True
    m_red[34] = True
    acts, _, _, _ = eng.react_batch([obs], [m_red], None)
    assert acts[0] == 4

    # 3. Single legal action returns immediately
    m_pass = np.zeros(46, dtype=bool)
    m_pass[ACTION_PASS] = True
    acts, _, _, _ = eng.react_batch([obs], [m_pass], None)
    assert acts[0] == ACTION_PASS


def test_simple_cart_tree_fit_and_serialize():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)).astype(np.float32)
    y = (X[:, 0] > 0.0).astype(np.int64)
    tree = SimpleCartTree(max_depth=2, min_samples_leaf=10).fit(X, y, ["f0", "f1", "f2"])
    acc = float(np.mean(tree.predict(X) == y))
    assert acc > 0.95
    reloaded = SimpleCartTree.from_dict(json.loads(json.dumps(tree.tree)), ["f0", "f1", "f2"])
    assert np.array_equal(tree.predict(X), reloaded.predict(X))


def test_optimal_ruleset_loads_and_acts():
    opt_path = Path("runs/rule_distill/rule_tree_optimal.json")
    if not opt_path.exists():
        return
    eng = RuleTreeEngine.from_json(opt_path, name="optimal_test")
    _, (obs, mask) = _sample_obs_mask()
    acts, q, m, g = eng.react_batch([obs], [mask], None)
    assert len(acts) == 1
    assert mask[acts[0]]
    assert g == [True]


if __name__ == "__main__":
    test_decode_obs_context_matches_player_state()
    test_rule_tree_priorities_and_red5_guard()
    test_simple_cart_tree_fit_and_serialize()
    test_optimal_ruleset_loads_and_acts()
    print("ALL RULE TREE UNIT TESTS PASSED!")
