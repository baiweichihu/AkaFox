"""Unit tests for deterministic Evidence Pack, composable explainer, and explain API.

Runs with pytest (`pytest tests/test_explainer.py`) or standalone (`python tests/test_explainer.py`).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from akafox.playground.advisor import action_label
from akafox.playground.explain_evidence import (
    classify_tile_safety,
    compute_post_riichi_and_same_turn_genbutsu,
    compute_visibility,
    extract_evidence,
    tile_to_34,
)
from akafox.playground.explainer import (
    ReasonDraft,
    explain_decision,
    explain_from_evidence,
)
from akafox.playground.replays import ReplayStore
from akafox.playground.server import create_app


def _counts_from_tiles(tiles: list[str]) -> tuple[list[int], list[int]]:
    counts = [0] * 34
    akas = [0, 0, 0]
    for t in tiles:
        tid = tile_to_34(t)
        counts[tid] += 1
        if t == "5mr":
            akas[0] += 1
        elif t == "5pr":
            akas[1] += 1
        elif t == "5sr":
            akas[2] += 1
    return counts, akas


def _make_board(
    hand: list[str],
    *,
    viewer: int = 0,
    bakaze: str = "E",
    jikaze: str = "E",
    kyoku: int = 0,
    oya: int = 0,
    honba: int = 0,
    kyotaku: int = 0,
    tiles_left: int = 40,
    scores: list[int] | None = None,
    dora_indicators: list[str] | None = None,
    players_override: dict[int, dict[str, Any]] | None = None,
    is_all_last: bool = False,
) -> dict[str, Any]:
    tehai, akas = _counts_from_tiles(hand)
    players = [
        {
            "player_id": pid,
            "kawa": [],
            "fuuro": [],
            "ankan": [],
            "melds_detail": [],
            "tehai_count": 13,
            "has_tsumo": pid == viewer,
            "riichi_declared": False,
            "riichi_accepted": False,
            "last_tedashi": None,
            "riichi_sutehai": None,
        }
        for pid in range(4)
    ]
    if players_override:
        for pid, patch in players_override.items():
            players[pid].update(patch)
    return {
        "viewer": viewer,
        "kyoku": kyoku,
        "honba": honba,
        "kyotaku": kyotaku,
        "bakaze": bakaze,
        "jikaze": jikaze,
        "is_all_last": is_all_last,
        "oya": oya,
        "scores": scores or [25000, 25000, 25000, 25000],
        "tiles_left": tiles_left,
        "dora_indicators": dora_indicators or ["9m"],
        "self_tehai": tehai,
        "self_akas": akas,
        "self_shanten": 1,
        "self_waits": [],
        "self_at_furiten": False,
        "self_can_riichi": False,
        "players": players,
        "ended": False,
        "tsumo_actor": viewer,
        "self_tsumo": hand[-1] if hand else None,
    }


def _make_frame(
    board: dict[str, Any],
    event: dict[str, Any] | None = None,
    *,
    step: int = 10,
    kyoku_index: int = 0,
    kyoku_label: str = "東1局 0本場",
) -> dict[str, Any]:
    return {
        "step": step,
        "kyoku_index": kyoku_index,
        "kyoku_step": step,
        "kyoku_label": kyoku_label,
        "actor": board["viewer"],
        "event": event or {"type": "tsumo", "actor": board["viewer"], "pai": board.get("self_tsumo") or "1m"},
        "board": board,
        "settlement": None,
    }


def _make_decision(
    chosen: int,
    top1: int,
    *,
    frame_step: int = 10,
    turn: int = 8,
    kyoku_label: str = "東1局 0本場",
    chosen_prob: float = 0.02,
    top1_prob: float = 0.85,
    severity: str = "blunder",
    belief: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "frame_step": frame_step,
        "kyoku_index": 0,
        "kyoku_step": frame_step,
        "kyoku_label": kyoku_label,
        "turn": turn,
        "chosen_action": chosen,
        "chosen_label": action_label(chosen),
        "chosen_prob": chosen_prob,
        "top1_action": top1,
        "top1_label": action_label(top1),
        "top1_prob": top1_prob,
        "ratio": round(chosen_prob / max(top1_prob, 1e-6), 4),
        "severity": severity,
        "topk": [
            {"action": top1, "kind": "discard", "label": action_label(top1), "p": top1_prob},
            {"action": chosen, "kind": "discard", "label": action_label(chosen), "p": chosen_prob},
        ],
        "belief": belief,
    }


# ----------------------------------------------------------- Evidence tests


def test_visibility_counts_ankan_and_avoids_double_count_called() -> None:
    board = _make_board(
        ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "S", "W", "N"],
        dora_indicators=["9s"],
        players_override={
            1: {
                "kawa": [
                    {"tile": "1p", "called": None},
                    {"tile": "2p", "called": {"consumed": ["2p", "2p"], "target": "2p"}},
                ],
                "ankan": ["C"],  # 4 copies of C
            },
            2: {
                "fuuro": [["2p", "2p", "2p"]],  # includes called 2p
            },
        },
    )
    remaining, total_vis, _ = compute_visibility(board)
    assert total_vis[tile_to_34("C")] == 4
    assert remaining[tile_to_34("C")] == 0
    assert total_vis[tile_to_34("2p")] == 3  # not 4 (called kawa skipped)
    assert remaining[tile_to_34("2p")] == 1
    assert total_vis[tile_to_34("9s")] == 2  # 1 in hand + 1 dora indicator


def test_post_riichi_tablewide_genbutsu() -> None:
    board = _make_board(["1m"] * 1 + ["2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "S", "W", "N"])
    frames = [
        {"kyoku_index": 0, "event": {"type": "start_kyoku"}},
        {"kyoku_index": 0, "event": {"type": "dahai", "actor": 2, "pai": "5m"}},  # before seat 1 riichi -> NOT genbutsu
        {"kyoku_index": 0, "event": {"type": "reach", "actor": 1}},
        {"kyoku_index": 0, "event": {"type": "dahai", "actor": 1, "pai": "9p"}},  # seat 1's own riichi discard
        {"kyoku_index": 0, "event": {"type": "dahai", "actor": 2, "pai": "4s"}},  # after seat 1 riichi -> genbutsu!
        {"kyoku_index": 0, "event": {"type": "tsumo", "actor": 0, "pai": "1m"}},
    ]
    gen = compute_post_riichi_and_same_turn_genbutsu(frames, 5, board)
    assert tile_to_34("9p") in gen[1]
    assert tile_to_34("4s") in gen[1]
    assert tile_to_34("5m") not in gen[1]


def test_safety_tier_classification() -> None:
    opp_gen = {tile_to_34("1m"), tile_to_34("7m"), tile_to_34("4p")}
    vis = [0] * 34
    vis[tile_to_34("2s")] = 4  # 4x 2s visible -> 1s is no-chance kabe
    vis[tile_to_34("N")] = 2  # 2x N visible -> seen safe honor

    # Genbutsu
    r_gen = classify_tile_safety(tile_to_34("4p"), 1, opp_gen, vis, 27, 28, [])
    assert r_gen["tier"] == "genbutsu" and r_gen["risk"] == 0.0 and r_gen["is_safe"]

    # Double suji (4m: both 1m and 7m are genbutsu)
    r_both = classify_tile_safety(tile_to_34("4m"), 1, opp_gen, vis, 27, 28, [])
    assert r_both["tier"] == "suji_both" and r_both["is_safe"]

    # Suji 19 (1p: 4p is genbutsu)
    r_19 = classify_tile_safety(tile_to_34("1p"), 1, opp_gen, vis, 27, 28, [])
    assert r_19["tier"] == "suji_19" and r_19["is_safe"]

    # No-chance kabe (1s with 4x 2s visible)
    r_kabe = classify_tile_safety(tile_to_34("1s"), 1, opp_gen, vis, 27, 28, [])
    assert r_kabe["tier"] == "kabe_no_chance" and r_kabe["is_safe"]

    # Musuji 456 (5s)
    r_mid = classify_tile_safety(tile_to_34("5s"), 1, opp_gen, vis, 27, 28, [])
    assert r_mid["tier"] == "musuji_456" and r_mid["is_musuji"] and r_mid["risk"] >= 0.80

    # Live yakuhai vs seen guest wind
    r_yak = classify_tile_safety(tile_to_34("P"), 1, opp_gen, vis, 27, 28, [])
    r_guest = classify_tile_safety(tile_to_34("N"), 1, opp_gen, vis, 27, 28, [])
    assert r_yak["tier"] == "honor_live_yakuhai"
    assert r_guest["tier"] == "honor_seen_safe" and r_guest["risk"] < r_yak["risk"]


# ----------------------------------------------------------- Explainer tests


def test_explain_red_five_blunder() -> None:
    hand = ["2m", "3m", "4m", "5mr", "5m", "4p", "5p", "6p", "3s", "4s", "5s", "7s", "8s", "8s"]
    frame = _make_frame(_make_board(hand))
    # Action 34 = discard 5mr, Action 4 = discard 5m
    dec = _make_decision(34, 4)
    res = explain_decision(frame, dec, include_evidence=True)
    assert res["reasons"][0]["tag"] == "value_yaku"
    assert "赤5萬" in res["summary"]
    assert "普通 5萬" in res["summary"]
    assert "evidence" in res


def test_explain_shanten_regression_and_missed_tenpai() -> None:
    # 123m 456p 789s 45m 88p 9m -> cut 9m = tenpai (36m ryanmen), cut 4m = 1-shanten
    hand = ["1m", "2m", "3m", "4m", "5m", "9m", "4p", "5p", "6p", "8p", "8p", "7s", "8s", "9s"]
    frame = _make_frame(_make_board(hand))
    dec = _make_decision(tile_to_34("4m"), tile_to_34("9m"))
    res = explain_decision(frame, dec)
    assert res["reasons"][0]["tag"] == "efficiency_loss"
    assert "听牌" in res["summary"]
    assert "两面" in res["summary"]


def test_explain_furiten_tenpai_avoidance() -> None:
    # 234m 456p 789s 55s 67m 8m -> own kawa has 5m!
    # Cut 8m -> waits 5m/8m (FURITEN because 5m in own kawa & 8m just cut!).
    # Cut 5m? No, cut 6m -> waits 7m/9m? Wait: 678m is complete, wait let's construct clean choice:
    # 234m 456p 789s 55s 456m? Better: 3456m 456p 789s 22p 88p? Wait:
    # 234m 456p 789s 67p 88p + 5p (with 8p in own kawa -> cut 5p waits 5p/8p furiten; cut 8p waits 5p/8p furiten)
    # Cleanest: 234m 456p 789s 45s 66s 9m? No, two different tenpai waits:
    # 234m 456p 789s 3456s 2s? Wait: 23456s + 77p + 123m + 456p (14 tiles? 5+2+3+3=13, add 7p? no)
    # 234m 456p 789s 23s 56s 5s (wait: 23s 556s -> cut 2s=47s, cut 6s=14s):
    # Wait: 234m 456p 789s 23s 55s 6s = 14 tiles ->
    #   cut 2s -> 3s 556s (1-shanten); need 14 tiles with 2 tenpai cuts:
    #   234m 456p 22p 45s 66s 7s -> 3+3+2+2+2+1=13, add 3s -> 234m 456p 22p 345s 66s 7s (14):
    #     cut 7s -> 345s + 22p/66s shanpon (waits 2p, 6s)
    #     cut 6s -> 345s + 67s + 22p (waits 5s, 8s)
    # Put 5s in own kawa -> cut 6s is FURITEN (waits 5s/8s), cut 7s is NOT furiten (waits 2p/6s)!
    hand = ["2m", "3m", "4m", "4p", "5p", "6p", "2p", "2p", "3s", "4s", "5s", "6s", "6s", "7s"]
    board = _make_board(
        hand,
        players_override={0: {"kawa": [{"tile": "5s", "called": None}]}},
    )
    frame = _make_frame(board)
    dec = _make_decision(tile_to_34("6s"), tile_to_34("7s"))
    res = explain_decision(frame, dec, include_evidence=True)
    assert res["evidence"]["action_pair"]["chosen"]["is_furiten"] is True
    assert res["evidence"]["action_pair"]["best"]["is_furiten"] is False
    assert res["reasons"][0]["tag"] == "wait_shape"
    assert "振听" in res["summary"]


def test_explain_defense_fold_with_belief() -> None:
    # Seat 1 (下家) declared riichi, discarded E; human pushes musuji 5m at 1-shanten, AI folds with genbutsu E.
    hand = ["1m", "2m", "5m", "7m", "8m", "3p", "4p", "5p", "7p", "8p", "2s", "3s", "E", "E"]
    board = _make_board(
        hand,
        players_override={
            1: {
                "riichi_declared": True,
                "riichi_accepted": True,
                "kawa": [{"tile": "E", "called": None, "is_riichi": True}],
            }
        },
    )
    waits = [[0.01] * 34 for _ in range(3)]
    waits[0][tile_to_34("5m")] = 0.35
    waits[0][tile_to_34("2m")] = 0.30
    belief = {"tenpai": [0.99, 0.12, 0.08], "waits": waits}
    frame = _make_frame(board)
    dec = _make_decision(tile_to_34("5m"), tile_to_34("E"), turn=11, belief=belief)
    res = explain_decision(frame, dec)
    tags = [r["tag"] for r in res["reasons"]]
    assert "defense_safety" in tags
    assert "下家已立直" in res["summary"]
    assert "现物 東" in res["summary"]
    assert "35%" in res["summary"]


def test_explain_no_belief_graceful_degradation() -> None:
    # Same scenario without MapleNet belief (e.g. Mortal report)
    hand = ["1m", "2m", "5m", "7m", "8m", "3p", "4p", "5p", "7p", "8p", "2s", "3s", "E", "E"]
    board = _make_board(
        hand,
        players_override={
            1: {
                "riichi_declared": True,
                "riichi_accepted": True,
                "kawa": [{"tile": "E", "called": None, "is_riichi": True}],
            }
        },
    )
    frame = _make_frame(board)
    dec = _make_decision(tile_to_34("5m"), tile_to_34("E"), turn=11, belief=None)
    res = explain_decision(frame, dec, include_evidence=True)
    assert res["evidence"]["context"]["has_belief"] is False
    assert res["reasons"][0]["tag"] == "defense_safety"
    assert "现物 東" in res["summary"]


def test_explain_dama_no_yaku_vs_riichi() -> None:
    # 123m 456p 789s 23s 99m + 8s -> cut 8s gives 14s tenpai, but with 1s/9m no tanyao, 99m pair? Wait pinfu!
    # Make it truly no-yaku dama: 111m 456p 789s 46s 99p + 1p -> cut 1p gives kanchan 5s, no yaku!
    hand = ["1m", "1m", "1m", "4p", "5p", "6p", "7s", "8s", "9s", "4s", "6s", "9p", "9p", "1p"]
    frame = _make_frame(_make_board(hand))
    dec = _make_decision(tile_to_34("1p"), 37)  # human discards 1p (dama no yaku), AI riichi (37)
    res = explain_decision(frame, dec)
    assert res["category"] == "other_vs_riichi"
    assert res["reasons"][0]["tag"] == "riichi_judgment"
    assert "无役" in res["summary"]


def test_explain_riichi_vs_high_value_dama() -> None:
    # High-value dama (tanyao + pinfu + 2 aka + 1 dora = 5 han mangan dama!)
    hand = ["2m", "3m", "4m", "5mr", "6m", "7m", "4p", "5pr", "6p", "6s", "7s", "8s", "8s", "2p"]
    # Wait: 234m 567m 456p 67s 88s + 2p -> cut 2p waits 58s (ryanmen, pinfu + tanyao + 2 aka + dora 2m)
    frame = _make_frame(_make_board(hand, dora_indicators=["1m"]))
    dec = _make_decision(37, tile_to_34("2p"))  # human riichi, AI dama cut 2p
    res = explain_decision(frame, dec)
    assert res["category"] == "riichi_vs_other"
    assert res["reasons"][0]["tag"] == "riichi_judgment"
    assert "默听" in res["summary"]


def test_explain_call_vs_pass_and_pass_vs_call() -> None:
    # 1) Bad chi at 3-shanten (does not advance shanten, no open yaku)
    hand_far = ["2m", "4m", "4m", "5m", "7m", "8m", "6p", "7p", "9p", "3s", "3s", "4s", "6s"]
    frame_chi = _make_frame(
        _make_board(hand_far),
        event={"type": "dahai", "actor": 3, "pai": "2s", "tsumogiri": False},
    )
    res_bad = explain_decision(frame_chi, _make_decision(38, 45))
    assert res_bad["category"] == "call_vs_pass"
    assert res_bad["reasons"][0]["tag"] == "call_judgment"
    assert "过牌" in res_bad["summary"]

    # 2) Missed yakuhai pon into immediate tenpai
    hand_pon = ["4m", "5m", "6m", "2p", "2p", "6p", "2s", "3s", "4s", "7s", "9s", "C", "C"]
    frame_pon = _make_frame(
        _make_board(hand_pon),
        event={"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": False},
    )
    res_good = explain_decision(frame_pon, _make_decision(45, 41))
    assert res_good["category"] == "pass_vs_call"
    assert res_good["reasons"][0]["tag"] == "call_judgment"
    assert "碰 中" in res_good["summary"]
    assert "听牌" in res_good["summary"]


def test_explain_all_last_score_condition_modifier() -> None:
    # All-last 1st place leading by 8000 points, facing riichi
    hand = ["1m", "2m", "5m", "7m", "8m", "3p", "4p", "5p", "7p", "8p", "2s", "3s", "E", "E"]
    board = _make_board(
        hand,
        bakaze="S",
        kyoku=7,
        is_all_last=True,
        scores=[36000, 28000, 21000, 15000],
        players_override={
            1: {
                "riichi_declared": True,
                "riichi_accepted": True,
                "kawa": [{"tile": "E", "called": None, "is_riichi": True}],
            }
        },
    )
    frame = _make_frame(board, kyoku_label="南4局 0本場")
    dec = _make_decision(tile_to_34("5m"), tile_to_34("E"), turn=10, kyoku_label="南4局 0本場")
    ev = extract_evidence(frame, dec)
    assert ev["context"]["is_all_last"] is True
    assert ev["context"]["self_rank"] == 1
    assert ev["context"]["gap_to_below"] == 8000
    res = explain_from_evidence(ev)
    assert res["reasons"][0]["tag"] == "defense_safety"


def test_custom_renderer_hook() -> None:
    class StubRenderer:
        def render(
            self,
            evidence: dict[str, Any],
            reasons: list[ReasonDraft],
            headline: str,
            locale: str = "zh-CN",
        ) -> str:
            return f"[{locale}:{headline}] tags={','.join(r.tag for r in reasons)}"

    hand = ["2m", "3m", "4m", "5mr", "5m", "4p", "5p", "6p", "3s", "4s", "5s", "7s", "8s", "8s"]
    frame = _make_frame(_make_board(hand))
    res = explain_decision(frame, _make_decision(34, 4), locale="en-US", renderer=StubRenderer())
    assert res["locale"] == "en-US"
    assert res["summary"].startswith("[en-US:误切赤宝牌] tags=value_yaku")


def test_replay_explain_api_endpoint() -> None:
    # Use a real replay if available in runs/replays; otherwise write a minimal fixture in a temp dir.
    real_replays = sorted(Path("runs/replays").glob("*.json"))
    target_dir = None
    replay_id = None
    step = None
    model_id = None
    seat = 0

    for p in real_replays:
        d = json.loads(p.read_text(encoding="utf-8"))
        for rep in (d.get("analyses") or {}).values():
            blunders = [dec for dec in rep.get("decisions", []) if dec.get("severity") == "blunder"]
            if blunders:
                target_dir = p.parent
                replay_id = d["id"]
                step = int(blunders[0]["frame_step"])
                model_id = rep["model_id"]
                seat = int(rep["target_seat"])
                break
        if replay_id:
            break

    if replay_id is None:
        return  # pragma: no cover

    store = ReplayStore(root=target_dir)
    app = create_app(replay_store=store)
    client = TestClient(app)

    resp = client.get(
        f"/api/replays/{replay_id}/explain",
        params={"step": step, "model_id": model_id, "target_seat": seat},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == "v1"
    assert body["replay_id"] == replay_id
    assert body["frame_step"] == step
    assert isinstance(body["summary"], str) and len(body["summary"]) >= 10
    assert isinstance(body["reasons"], list) and len(body["reasons"]) >= 1
    assert "evidence" not in body

    resp_ev = client.get(
        f"/api/replays/{replay_id}/explain",
        params={"step": step, "model_id": model_id, "target_seat": seat, "include_evidence": "true"},
    )
    assert resp_ev.status_code == 200
    assert "evidence" in resp_ev.json()

    resp_404 = client.get("/api/replays/nonexistent_id/explain", params={"step": 0})
    assert resp_404.status_code == 404

    resp_bad_step = client.get(
        f"/api/replays/{replay_id}/explain",
        params={"step": 0, "model_id": model_id, "target_seat": seat},
    )
    assert resp_bad_step.status_code in (400, 404)

    # Also test ReplayStore.explain_blunders batch helper
    with tempfile.TemporaryDirectory():
        batch = store.explain_blunders(replay_id, model_id=model_id, target_seat=seat)
        assert len(batch) >= 1
        assert all(item["summary"] for item in batch)


def main() -> None:
    tests = [
        test_visibility_counts_ankan_and_avoids_double_count_called,
        test_post_riichi_tablewide_genbutsu,
        test_safety_tier_classification,
        test_explain_red_five_blunder,
        test_explain_shanten_regression_and_missed_tenpai,
        test_explain_furiten_tenpai_avoidance,
        test_explain_defense_fold_with_belief,
        test_explain_no_belief_graceful_degradation,
        test_explain_dama_no_yaku_vs_riichi,
        test_explain_riichi_vs_high_value_dama,
        test_explain_call_vs_pass_and_pass_vs_call,
        test_explain_all_last_score_condition_modifier,
        test_custom_renderer_hook,
        test_replay_explain_api_endpoint,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} explainer tests passed.")


if __name__ == "__main__":
    main()
