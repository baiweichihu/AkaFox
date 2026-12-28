"""Phase 2 checks: registry discovery, advisor output, session state machine, HTTP API.

Runs without pytest (`python tests/test_playground.py`) like the other test modules.
"""

from __future__ import annotations

import json
from pathlib import Path

from akafox.playground.advisor import ACTION_SPACE, Advisor, consensus
from akafox.playground.calculator import (
    CalculatorError,
    calculate_score,
    calculate_tenpai,
    parse_tiles,
)
from akafox.playground.registry import DEFAULT_AKAFOX_ALLOWLIST, HEURISTIC_MODEL_ID, ModelRegistry
from akafox.playground.session import GameSession, SeatConfig, SessionError, SPEEDS
from akafox.playground.settlement import analyze_kyoku

BC_CKPT = "runs/bc_maplenet_full_4090/bc_best_actor.pt"
MAPLENET_V2_ONNX = "assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx"
MAPLENET_V2_PT = "runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt"
MORTAL_ONNX = "assets/mortal3/mortal.onnx"


def _registry() -> ModelRegistry:
    return ModelRegistry(roots=("runs", "assets"), max_loaded=4)


def _pick_action(actions: list[dict]) -> dict:
    """Prefers discarding, then passing, so the human never calls by accident."""
    for kind in ("discard", "agari", "pass"):
        for action in actions:
            if action["kind"] == kind:
                return action
    return actions[0]


def _tsumogiri_seats() -> list[SeatConfig]:
    return [SeatConfig(kind="tsumogiri") for _ in range(4)]


def _assert_settlement_balance(settlement: dict) -> None:
    """Checks that pairwise transfers + pot - riichi deposits explain every seat."""
    assert "transfers" in settlement
    assert "riichi_deposits" in settlement
    assert "pot_collected" in settlement
    transfers = settlement["transfers"]
    deposits = settlement["riichi_deposits"]
    pot = settlement["pot_collected"]
    assert len(deposits) == 4 and all(deposit in (0, 1000) for deposit in deposits)
    for transfer in transfers:
        assert set(transfer) == {"from", "to", "amount", "kind"}
        assert 0 <= transfer["from"] < 4 and 0 <= transfer["to"] < 4
        assert transfer["from"] != transfer["to"]
        assert transfer["amount"] > 0
        assert transfer["kind"] in ("ron", "tsumo", "noten", "nagashi")
    if pot is not None:
        assert set(pot) == {"actor", "amount"}
        assert 0 <= pot["actor"] < 4 and pot["amount"] > 0
    for seat in range(4):
        incoming = sum(t["amount"] for t in transfers if t["to"] == seat)
        outgoing = sum(t["amount"] for t in transfers if t["from"] == seat)
        pot_gain = pot["amount"] if pot is not None and pot["actor"] == seat else 0
        expected = incoming - outgoing + pot_gain - deposits[seat]
        actual = settlement["scores_after"][seat] - settlement["scores_before"][seat]
        assert actual == expected, (seat, actual, expected, settlement)


def test_registry_discovers_and_skips_non_actors() -> None:
    registry = _registry()
    specs = registry.specs()
    ids = [spec.model_id for spec in specs]

    assert any(i.endswith("bc_best_actor.pt") for i in ids), "the BC checkpoint should be discovered"
    assert any(i.endswith(".onnx") for i in ids), "the Mortal baseline should be discovered"
    assert not any(i.endswith("grp.pt") for i in ids), "grp.pt is not a policy"

    akafox_specs = [s for s in specs if s.kind == "akafox"]
    akafox_pt = [s for s in akafox_specs if not s.model_id.lower().endswith(".onnx")]
    assert len(akafox_pt) <= len(DEFAULT_AKAFOX_ALLOWLIST), "only flagship AkaFox .pt checkpoints are shown"
    assert all(
        any(s.model_id.endswith(suffix) for suffix in DEFAULT_AKAFOX_ALLOWLIST)
        for s in akafox_pt
    ), f"unexpected non-flagship AkaFox .pt: {[s.model_id for s in akafox_pt]}"

    if Path(MAPLENET_V2_ONNX).exists():
        assert MAPLENET_V2_ONNX in ids, "MapleNet v2 small INT8 ONNX should be discovered"
        assert akafox_specs[0].model_id == MAPLENET_V2_ONNX, (
            f"MapleNet v2 small INT8 should be first AkaFox default, got {akafox_specs[0].model_id}"
        )
        v2_onnx_spec = registry.resolve(MAPLENET_V2_ONNX)
        assert v2_onnx_spec.kind == "akafox" and v2_onnx_spec.obs_version == 4
    if Path(MAPLENET_V2_PT).exists():
        assert MAPLENET_V2_PT in ids, "MapleNet v2 full FP32 checkpoint should be discovered"

    onnx = next(spec for spec in specs if spec.kind == "mortal")
    assert registry.obs_version(onnx) in (1, 2, 3, 4)

    # The LRU must actually bound the cache and respect pins.
    registry.pin(BC_CKPT)
    registry.load(BC_CKPT)
    registry.load(MORTAL_ONNX)
    if Path(MAPLENET_V2_ONNX).exists():
        registry.load(MAPLENET_V2_ONNX)
    assert len(registry.loaded_ids()) <= 4
    registry.unpin(BC_CKPT)


def test_model_categorization() -> None:
    """ONNX policies are classified accurately while flagship filtering stays intact."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = (
            "runs/bc_maplenet_full_4090/bc_best_actor.pt",
            "runs/proto/iter_0001_actor.pt",
            "assets/mortal3/mortal.onnx",
            "assets/mortal4/model.onnx",
            "assets/custom/my_policy.onnx",
            "assets/akafox/model.onnx",
            "assets/mortal3/grp.onnx",
            "assets/mortal3/tenpai.onnx",
            "assets/mortal3/model_meta.json",
        )
        for rel in files:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith(".json"):
                path.write_text('{"kind": "mortal"}', encoding="utf-8")
            else:
                path.write_bytes(b"stub")

        registry = ModelRegistry(roots=(root / "runs", root / "assets"), max_loaded=4)
        specs = registry.specs()
        assert {spec.kind for spec in specs} == {"akafox", "heuristic", "mortal", "other"}

        heuristic = next(spec for spec in specs if spec.kind == "heuristic")
        assert heuristic.model_id == HEURISTIC_MODEL_ID
        assert heuristic.obs_version == 4

        mortals = {spec.label: spec for spec in specs if spec.kind == "mortal"}
        assert set(mortals) == {"Mortal v3", "Mortal v4"}, mortals
        assert mortals["Mortal v3"].obs_version == 3
        assert mortals["Mortal v4"].obs_version == 4
        assert all(spec.model_id.endswith(".onnx") for spec in mortals.values())

        others = [spec for spec in specs if spec.kind == "other"]
        assert len(others) == 1 and others[0].label == "my_policy"
        assert others[0].obs_version in (1, 2, 3, 4)

        akafox_labels = {spec.label for spec in specs if spec.kind == "akafox"}
        assert "bc_maplenet_full_4090/bc_best" in akafox_labels
        assert "proto/iter_0001" not in akafox_labels, "non-flagship AkaFox .pt stays hidden"
        assert "akafox/model" in akafox_labels, "ONNX exports named akafox remain visible"

        ids = {spec.model_id for spec in specs}
        assert not any(i.endswith(("grp.onnx", "tenpai.onnx")) for i in ids)

        # Resolving an arbitrary ONNX path outside the roots uses the same classifier.
        resolved = registry.resolve(str(root / "assets/custom/my_policy.onnx"))
        assert resolved.kind == "other" and resolved.label == "my_policy"


def test_fetch_open_models_list() -> None:
    """The fetch script lists curated public models with complete metadata."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "fetch_open_models.py"
    json_result = subprocess.run(
        [sys.executable, str(script), "--list", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert json_result.returncode == 0, json_result.stderr
    catalog = json.loads(json_result.stdout)
    ids = {entry["id"] for entry in catalog}
    assert {"mortal3", "mortal4"} <= ids
    for entry in catalog:
        assert entry["kind"] in ("mortal", "other")
        assert entry["obs_version"] in (1, 2, 3, 4)
        assert entry["source"].startswith("https://")
        assert entry["license"]
        assert entry["size_mb"] > 0
        assert entry["sha256"] == "" or len(entry["sha256"]) == 64

    list_result = subprocess.run(
        [sys.executable, str(script), "--list"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert list_result.returncode == 0, list_result.stderr
    for needle in ("mortal3", "mortal4", "obs_version", "license", "sha256"):
        assert needle in list_result.stdout

    # Unknown ids are rejected before any network access.
    bad_result = subprocess.run(
        [sys.executable, str(script), "--download", "does-not-exist"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert bad_result.returncode != 0


def test_advisor_policy_and_belief() -> None:
    registry = _registry()
    advisor = Advisor(registry)
    session = GameSession(
        "advisor-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(1001, 7),
        length=4,
        advisor_models=[BC_CKPT, MORTAL_ONNX],
    )
    assert session.human_to_act, "oya should be asked to discard first"

    payload = session.advisor_payload()
    assert payload is not None and payload["available"], payload
    models = payload["models"]
    assert [m["model_id"] for m in models] == [BC_CKPT, MORTAL_ONNX]

    for model in models:
        mask = model["mask"]
        assert len(model["probs"]) == ACTION_SPACE and len(mask) == ACTION_SPACE
        assert mask[model["argmax"]], "argmax must be a legal action"
        total = sum(p for p, legal in zip(model["probs"], mask, strict=True) if legal)
        assert abs(total - 1.0) < 1e-3, f"{model['label']} probabilities sum to {total}"
        assert model["topk"] and model["topk"][0]["action"] == model["argmax"]

    akafox = next(m for m in models if m["is_akafox"])
    belief = akafox["belief"]
    assert belief is not None
    assert len(belief["tenpai"]) == 3
    assert len(belief["waits"]) == 3 and len(belief["waits"][0]) == 34
    assert all(0.0 <= p <= 1.0 for p in belief["tenpai"])
    assert akafox["stance"] is None, "MapleNet-v1 must gracefully omit stance"
    assert "threat" not in belief and "progress" not in belief

    summary = payload["consensus"]
    assert summary is not None and summary["agreement"] > 0
    assert sum(1 for a in summary["divergent"]) <= 5

    # Verify MapleNet v2 lightweight INT8 ONNX works end-to-end with policy + belief
    # and gracefully leaves v2-only auxiliary heads empty on the 4-output export.
    if Path(MAPLENET_V2_ONNX).exists():
        v2_evals = advisor.evaluate(session.table, 0, [MAPLENET_V2_ONNX])
        assert len(v2_evals) == 1
        v2_ev = v2_evals[0]
        assert v2_ev.is_akafox and v2_ev.mask[v2_ev.argmax]
        v2_total = sum(p for p, legal in zip(v2_ev.probs, v2_ev.mask, strict=True) if legal)
        assert abs(v2_total - 1.0) < 1e-3, f"MapleNet v2 ONNX probabilities sum to {v2_total}"
        assert v2_ev.belief is not None
        assert len(v2_ev.belief["tenpai"]) == 3
        assert len(v2_ev.belief["waits"]) == 3 and len(v2_ev.belief["waits"][0]) == 34
        assert v2_ev.stance is None
        assert "threat" not in v2_ev.belief and "progress" not in v2_ev.belief


def test_advisor_maplenet_v2_stance_and_threat() -> None:
    """MapleNet-v2 full .pt exposes normalized stance & 3-opponent threat/progress; 4-output ONNX stays null."""
    registry = _registry()
    if Path(MAPLENET_V2_PT).exists():
        session = GameSession(
            "advisor-v2-pt",
            [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
            registry,
            human_seat=0,
            seed=(2026, 42),
            length=4,
            advisor_models=[MAPLENET_V2_PT],
        )
        assert session.human_to_act
        payload = session.advisor_payload()
        assert payload is not None and payload["available"], payload
        model = payload["models"][0]
        assert model["is_akafox"] and model["mask"][model["argmax"]]

        stance = model["stance"]
        assert stance is not None, "MapleNet-v2 .pt should expose stance"
        assert payload["stance"] == stance
        assert set(stance) == {"push", "pivot", "fold", "dominant"}
        assert stance["dominant"] in ("push", "pivot", "fold")
        for key in ("push", "pivot", "fold"):
            assert 0.0 <= stance[key] <= 1.0, (key, stance)
        stance_sum = stance["push"] + stance["pivot"] + stance["fold"]
        assert abs(stance_sum - 1.0) < 1e-3, f"stance probs must sum to ~1, got {stance_sum}"
        assert stance[stance["dominant"]] == max(stance["push"], stance["pivot"], stance["fold"])

        belief = model["belief"]
        assert belief is not None
        assert len(belief["tenpai"]) == 3
        assert len(belief["waits"]) == 3 and len(belief["waits"][0]) == 34
        assert "threat" in belief and len(belief["threat"]) == 3
        assert "progress" in belief and len(belief["progress"]) == 3
        assert all(0.0 <= v <= 1.0 for v in belief["threat"])
        assert all(0.0 <= v <= 1.0 for v in belief["progress"])

        # Live belief refresh between turns preserves v2 threat/progress and stance.
        legal = session.legal_actions()
        assert legal and legal["actions"]
        session.submit_human({"action": _pick_action(legal["actions"])["action"]})
        assert not session.human_to_act
        assert session.refresh_belief() is True
        live = session.advisor_payload()
        assert live is not None and live["available"] is False
        assert live.get("belief") is not None
        assert len(live["belief"]["threat"]) == 3 and len(live["belief"]["progress"]) == 3
        assert live.get("stance") is not None
        live_sum = live["stance"]["push"] + live["stance"]["pivot"] + live["stance"]["fold"]
        assert abs(live_sum - 1.0) < 1e-3

    if Path(MAPLENET_V2_ONNX).exists():
        onnx_session = GameSession(
            "advisor-v2-onnx",
            [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
            registry,
            human_seat=0,
            seed=(2026, 42),
            length=4,
            advisor_models=[MAPLENET_V2_ONNX],
        )
        onnx_payload = onnx_session.advisor_payload()
        assert onnx_payload is not None and onnx_payload["available"], onnx_payload
        assert onnx_payload["stance"] is None
        onnx_model = onnx_payload["models"][0]
        assert onnx_model["stance"] is None
        assert onnx_model["belief"] is not None
        assert "threat" not in onnx_model["belief"]
        assert "progress" not in onnx_model["belief"]


def test_consensus_detects_disagreement() -> None:
    registry = _registry()
    advisor = Advisor(registry)
    session = GameSession(
        "consensus-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(1002, 7),
        length=4,
        advisor_models=[BC_CKPT, MORTAL_ONNX],
    )
    evals = advisor.evaluate(session.table, 0, [BC_CKPT, MORTAL_ONNX])
    summary = consensus(evals, evals[0].mask)
    assert summary["top_action"] in range(ACTION_SPACE)
    assert 0.0 < summary["agreement"] <= 1.0


def test_human_play_undo_redo_and_isolation() -> None:
    registry = _registry()
    session = GameSession(
        "play-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(4242, 99),
        length=4,
        speed="instant",
    )

    # Engine-level public snapshots must never carry hidden keys; client_state()
    # keeps `god_view=False` while attaching `board.hidden` for zero-latency UI toggling.
    raw_public = json.loads(session.table.snapshot(reveal_hidden=False, viewer=0))
    assert "hidden" not in raw_public
    assert all("tehai" not in player for player in raw_public["players"])
    assert "yama" not in raw_public

    public = session.client_state()
    assert public["god_view"] is False
    assert "advisor_models" in public and public["advisor_models"] == []
    # The viewer holds 14 tiles while deciding about their own draw.
    board = public["board"]
    assert board["tsumo_actor"] == board["viewer"]
    assert board.get("self_tsumo"), "the drawn tile must be exposed to the viewer"
    assert sum(board["self_tehai"]) == 14
    assert all("tehai" not in player for player in public["board"]["players"])
    assert "yama" not in public["board"]

    # Closed tile counts are public knowledge, so standing hands can be drawn
    # for the other three seats without leaking which tiles they hold.
    counts = [player["tehai_count"] for player in board["players"]]
    assert counts[board["viewer"]] == 14 and counts.count(13) == 3, counts
    assert board["players"][board["viewer"]]["has_tsumo"] is True
    assert sum(counts) - 1 == 4 * 13

    # Meld metadata is derived from the event stream and always present.
    assert all("melds_detail" in player for player in board["players"])

    # God view exposes the wall, and the wall length must match tiles_left.
    session.configure(god_view=True)
    god = session.client_state()
    hidden = god["board"]["hidden"]
    assert len(hidden["yama"]) == god["board"]["tiles_left"]
    assert all(len(player["waits"]) <= 34 for player in hidden["players"])
    assert sum(sum(player["tehai"]) for player in hidden["players"]) == 4 * 13 + 1

    # Play a full tonpuu; the "human" discards (or passes) on every decision.
    turns = 0
    while turns < 2000:
        if session.pending_settlement is not None:
            session.acknowledge_settlement()
            turns += 1
            continue
        if session.ended:
            break
        if session.human_to_act:
            legal = session.legal_actions()
            assert legal and legal["actions"]
            session.submit_human({"action": _pick_action(legal["actions"])["action"]})
        else:
            assert session.step_ai()
        turns += 1

    assert session.ended, "the tonpuu should finish"
    assert session.result["scores"] and len(session.result["scores"]) == 4
    assert len(session.records) > 50
    final_scores = session.result["scores"]

    # Every recorded call must resolve to a usable meld description.
    for player in session.client_state()["board"]["players"]:
        for meld in player["melds_detail"]:
            assert meld["type"] in ("chi", "pon", "daiminkan", "kakan", "ankan")
            assert meld["tiles"] and len(meld["tiles"]) in (3, 4)
            if meld["type"] in ("chi", "pon", "daiminkan"):
                assert meld["called"] and meld["from_rel"] in (1, 2, 3)

    # Undo goes back to the previous human decision, redo restores it exactly.
    target = session.undo()
    after_undo = session.client_state()
    assert after_undo["step"] == target
    assert after_undo["status"] == "waiting_human"

    session.redo()
    assert session.client_state()["step"] == target + 1

    # Draining the redo stack must land on exactly the same final scores, which
    # proves that replaying recorded decisions is deterministic.
    while session.redo_records:
        session.redo()
    if session.pending_settlement is not None:
        session.acknowledge_settlement()
    assert session.ended and session.result["scores"] == final_scores

    # Rewinding to the start is always possible and stays isolated.
    session.rewind(0)
    assert session.client_state()["step"] == 0
    assert session.client_state()["status"] == "waiting_human"
    session.configure(god_view=False)
    assert session.client_state()["god_view"] is False
    assert "hidden" not in json.loads(session.table.snapshot(reveal_hidden=False, viewer=0))

    # Nothing to undo at the very beginning.
    try:
        session.undo()
    except SessionError:
        pass
    else:  # pragma: no cover
        raise AssertionError("undo at the start of the game should fail")


def test_spectator_advisor_follows_the_acting_seat() -> None:
    """With no human seat the advisor explains whoever is deciding right now."""
    registry = _registry()
    session = GameSession(
        "spectator-test",
        [SeatConfig(kind="model", model_id=BC_CKPT), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=None,
        seed=(2026, 12),
        length=4,
        advisor_models=[BC_CKPT],
    )
    assert session.viewer == 0 and session.actors
    payload = session.advisor_payload()
    assert payload is not None and payload["available"], payload
    assert payload["player_id"] == session.actors[0]
    assert payload["models"][0]["belief"] is not None


def test_submit_rejects_illegal_requests() -> None:
    registry = _registry()
    session = GameSession(
        "illegal-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(5, 5),
        length=4,
    )
    for payload in ({"action": 99}, {}):
        try:
            session.submit_human(payload)
        except SessionError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"payload {payload} should be rejected")


def test_settlement_pauses_and_acknowledges() -> None:
    """A finished kyoku exposes a result card until the client acknowledges it."""
    registry = _registry()
    session = GameSession(
        "settlement-test",
        _tsumogiri_seats(),
        registry,
        human_seat=None,
        seed=(31337, 7),
        length=4,
        speed="instant",
    )
    seen = 0
    turns = 0
    while turns < 3000:
        if session.pending_settlement is None:
            if session.ended:
                break
            assert session.step_ai()
            turns += 1
            continue
        state = session.client_state()
        settlement = state["settlement"]
        assert state["status"] == "settlement"
        assert state["human_turn"] is None
        assert settlement and settlement["id"]
        assert len(settlement["scores_before"]) == 4
        assert len(settlement["scores_after"]) == 4
        _assert_settlement_balance(settlement)
        if settlement["kind"] == "hora":
            assert all(t["kind"] in ("ron", "tsumo") for t in settlement["transfers"])
        else:
            assert all(t["kind"] in ("noten", "nagashi") for t in settlement["transfers"])
        # The table stays on the finished kyoku until the card is acknowledged.
        expected_board_kyoku = (settlement["kyoku"] - 1) + (
            4 if settlement["bakaze"] == "S" else 0
        )
        assert state["board"]["kyoku"] == expected_board_kyoku
        assert any(
            item for player in state["board"]["players"] for item in player["kawa"]
        ), "the ended kyoku's discards must still be on the table"
        if settlement["kind"] == "hora":
            assert settlement["wins"]
            assert all(win["actor"] in range(4) for win in settlement["wins"])
        else:
            assert settlement["ryukyoku_deltas"] is not None
        seen += 1
        assert session.acknowledge_settlement() is True
        assert session.pending_settlement is None
        after = session.client_state()
        assert after["settlement"] is None
        if not after["board"]["ended"]:
            # The next kyoku has only just started; no discard happened yet.
            assert not any(
                item for player in after["board"]["players"] for item in player["kawa"]
            )
    assert session.ended and seen >= 1
    final = session.client_state()["final_result"]
    assert final is not None
    assert [entry["rank"] for entry in final["ranking"]] == [1, 2, 3, 4]
    assert final["scores"] == session.result["scores"]
    assert final["ranking"][0]["score"] >= final["ranking"][-1]["score"]
    assert session.acknowledge_settlement() is False


def test_settlement_transfer_breakdown() -> None:
    """Pairwise transfers and pot accounting cover ron, tsumo and ryukyoku."""
    base = {
        "type": "start_kyoku",
        "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m"] * 13 for _ in range(4)],
    }

    ron = analyze_kyoku(
        [
            dict(base),
            {"type": "reach", "actor": 1},
            {"type": "reach_accepted", "actor": 1},
            {"type": "dahai", "actor": 1, "pai": "1m"},
            {"type": "hora", "actor": 0, "target": 1, "deltas": [9000, -8000, 0, 0]},
        ]
    )
    _assert_settlement_balance(ron)
    assert ron["transfers"] == [{"from": 1, "to": 0, "amount": 8000, "kind": "ron"}]
    assert ron["riichi_deposits"] == [0, 1000, 0, 0]
    assert ron["pot_collected"] == {"actor": 0, "amount": 1000}

    tsumo = analyze_kyoku(
        [
            dict(base),
            {"type": "tsumo", "actor": 2, "pai": "1m"},
            {"type": "hora", "actor": 2, "target": 2, "deltas": [-2000, -2000, 6000, -2000]},
        ]
    )
    _assert_settlement_balance(tsumo)
    assert sorted(
        (t["from"], t["to"], t["amount"], t["kind"]) for t in tsumo["transfers"]
    ) == [(0, 2, 2000, "tsumo"), (1, 2, 2000, "tsumo"), (3, 2, 2000, "tsumo")]
    assert tsumo["pot_collected"] is None

    noten = analyze_kyoku(
        [
            dict(base),
            {"type": "ryukyoku", "deltas": [-3000, 1000, 1000, 1000]},
        ]
    )
    _assert_settlement_balance(noten)
    assert sorted(
        (t["from"], t["to"], t["amount"], t["kind"]) for t in noten["transfers"]
    ) == [(0, 1, 1000, "noten"), (0, 2, 1000, "noten"), (0, 3, 1000, "noten")]
    assert noten["pot_collected"] is None

    nagashi = analyze_kyoku(
        [
            dict(base),
            {"type": "ryukyoku", "deltas": [-8000, 4000, 4000, 0]},
        ]
    )
    _assert_settlement_balance(nagashi)
    assert sorted(
        (t["from"], t["to"], t["amount"], t["kind"]) for t in nagashi["transfers"]
    ) == [(0, 1, 4000, "nagashi"), (0, 2, 4000, "nagashi")]


def test_heuristic_model_and_riichi_submission() -> None:
    registry = _registry()
    heuristic = next(spec for spec in registry.specs() if spec.model_id == HEURISTIC_MODEL_ID)
    assert heuristic.kind == "heuristic" and heuristic.label == "牌效启发式"

    # A full table of heuristic seats can play without errors.
    auto = GameSession(
        "heuristic-auto",
        [SeatConfig(kind="model", model_id=heuristic.model_id) for _ in range(4)],
        registry,
        human_seat=None,
        seed=(31337, 7),
        length=4,
        speed="instant",
        advisor_models=[heuristic.model_id],
    )
    for _ in range(30):
        if auto.pending_settlement is not None or auto.ended:
            break
        assert auto.step_ai()
    assert len(auto.records) >= 10
    payload = auto.advisor_payload()
    if payload and payload.get("available"):
        model = payload["models"][0]
        assert model["kind"] == "heuristic"
        legal_total = sum(
            p for p, legal in zip(model["probs"], model["mask"], strict=True) if legal
        )
        assert abs(legal_total - 1.0) < 1e-3

    # Riichi is a two-part selection: the client sends reach + chosen discard
    # together, the pair records both steps, and undo skips the intermediate
    # discard point back to before the declaration.
    session = GameSession(
        "heuristic-riichi",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(4242, 99),
        length=4,
        speed="instant",
        advisor_models=[heuristic.model_id],
    )
    engine = registry.load(heuristic.model_id)
    found = False
    for _ in range(600):
        if session.pending_settlement is not None:
            session.acknowledge_settlement()
            continue
        if session.ended:
            break
        if session.human_to_act:
            legal = session.legal_actions()
            assert legal
            if legal["riichi_discards"]:
                advisor_payload = session.advisor_payload()
                assert advisor_payload and advisor_payload["available"]
                assert advisor_payload["models"][0]["kind"] == "heuristic"
                valid = [
                    action
                    for action in legal["actions"]
                    if action["action"] in legal["riichi_discards"]
                ]
                assert valid, "at least one discard must keep tenpai"
                tile = valid[0]["mjai"]["pai"]
                before = len(session.records)
                session.submit_human({"action": 37, "discard": tile})
                state = session.client_state()
                assert state["step"] == before + 2
                assert session.table.player_state(0).self_riichi_declared
                assert any(event.get("type") == "reach" for event in session.events_log[before])
                assert any(event.get("type") == "reach" and event.get("actor") == 0 for event in state["last_events"])
                assert session.undo() == before
                found = True
                break
            action = session.table.action_to_mjai(0, engine.choose_action(session.table, 0))
            session.submit_human({"mjai": action})
        else:
            assert session.step_ai()
    assert found, "seed should reach a riichi-capable hand"


def test_rules_are_configurable() -> None:
    registry = _registry()
    seats = [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]]
    default = GameSession(
        "rules-default", seats, registry, human_seat=0, seed=(7, 7), length=4
    )
    state = default.client_state()
    assert state["rule_set"] == "tenhou"
    assert state["rule_set_label"] == "天凤原生规则"
    assert state["rules"] == {
        "starting_points": 25000,
        "aka_dora": True,
        "negative_points_continue": False,
    }
    assert default.table.negative_points_continue is False
    assert default.table.aka_dora is True
    assert default.table.scores == [25000, 25000, 25000, 25000]

    custom = GameSession(
        "rules-custom",
        seats,
        registry,
        human_seat=0,
        seed=(7, 7),
        length=4,
        rule_set="tenhou",
        rules={"negative_points_continue": True},
    )
    custom_state = custom.client_state()
    assert custom_state["rule_set"] == "tenhou"
    assert custom_state["rule_set_label"] == "天凤原生规则"
    assert custom_state["rules"] == {
        "starting_points": 25000,
        "aka_dora": True,
        "negative_points_continue": True,
    }
    assert custom.table.negative_points_continue is True
    assert custom.table.aka_dora is True
    assert custom.table.scores == [25000, 25000, 25000, 25000]

    for kwargs in (
        {"rules": {"nope": True}},
        {"rules": {"negative_points_continue": "yes"}},
        {"rules": {"aka_dora": False}},
        {"rules": {"starting_points": 30000}},
        {"rule_set": "mahjong_soul"},
        {"rule_set": "custom"},
        {"rule_set": "nope"},
    ):
        try:
            GameSession(
                "rules-bad", seats, registry, human_seat=0, seed=(7, 7), length=4, **kwargs
            )
        except SessionError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"invalid rules must be rejected: {kwargs}")


def test_reaction_priority_cancels_human_chi() -> None:
    """A higher-priority pon cancels a pending chi decision instead of prompting."""
    registry = _registry()
    session = GameSession(
        "priority-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(5555, 8),
        length=4,
        speed="instant",
    )
    target_step = 74
    pon_seat = 1
    original_decide = session._decide

    def scripted(pid: int) -> str:
        if pid == pon_seat and len(session.records) == target_step:
            cans = session.table.player_state(pid).last_cans
            if cans.can_pon:
                return session.table.action_to_mjai(pid, 41)
        return original_decide(pid)

    session._decide = scripted  # type: ignore[method-assign]
    for _ in range(150):
        if len(session.records) >= target_step:
            break
        if session.human_to_act:
            legal = session.legal_actions()
            assert legal and legal["actions"]
            action = next(
                (a for a in legal["actions"] if a["kind"] == "discard"),
                next((a for a in legal["actions"] if a["kind"] == "pass"), legal["actions"][0]),
            )
            session.submit_human({"action": action["action"]})
        else:
            assert session.step_ai()

    assert len(session.records) == target_step
    assert session.table.player_state(0).last_cans.can_chi
    assert session.table.player_state(pon_seat).last_cans.can_pon
    # The AI pon is decided first, so the human is never asked to chi.
    assert session.human_to_act is False
    assert session.status == "acting"
    assert session.legal_actions() is None
    assert session.step_ai()
    events = session.result["events"]
    assert any(e.get("type") == "pon" and e.get("actor") == pon_seat for e in events), events
    assert not any(e.get("type") == "chi" and e.get("actor") == 0 for e in events), events
    assert 0 not in session.records[-1]


def test_pause_halts_autoplay() -> None:
    """Pausing a session stops AI advancement until it is resumed."""
    import asyncio
    import time

    from fastapi.testclient import TestClient

    from akafox.playground.server import (
        CreateSessionIn,
        SeatIn,
        SessionManager,
        create_app,
    )

    registry = _registry()
    session = GameSession(
        "pause-state-test",
        _tsumogiri_seats(),
        registry,
        human_seat=None,
        seed=(31337, 7),
        length=4,
        speed="instant",
    )
    assert session.client_state()["paused"] is False
    session.configure(paused=True)
    assert session.client_state()["paused"] is True
    session.configure(paused=False)
    assert session.client_state()["paused"] is False

    # Instant autoplay must not advance at all while created paused.
    async def _instant_pause() -> None:
        manager = SessionManager(registry, Advisor(registry))
        body = CreateSessionIn(
            seats=[SeatIn(kind="tsumogiri") for _ in range(4)],
            human_seat=None,
            seed=31337,
            seed_key=7,
            length=4,
            speed="instant",
        )
        created = manager.create(body)
        created.configure(paused=True)
        manager.start(created)
        try:
            await asyncio.sleep(0.05)
            assert len(created.records) == 0, "paused session must not step"
            created.configure(paused=False)
            created.wake()
            await asyncio.sleep(0.2)
            assert len(created.records) > 0, "resumed session must advance"
        finally:
            manager.close(created.id)

    asyncio.run(_instant_pause())

    # PATCH settings toggles pause over HTTP and halts/resumes the loop.
    app = create_app(registry)
    with TestClient(app) as client:
        created = client.post(
            "/api/sessions",
            json={
                "seats": [{"kind": "tsumogiri"} for _ in range(4)],
                "human_seat": None,
                "seed": 31337,
                "seed_key": 7,
                "length": 4,
                "speed": "normal",
            },
        )
        assert created.status_code == 200, created.text
        session_id = created.json()["session_id"]
        assert created.json()["paused"] is False

        paused = client.patch(f"/api/sessions/{session_id}/settings", json={"paused": True})
        assert paused.status_code == 200 and paused.json()["paused"] is True
        before = paused.json()["step"]
        time.sleep(0.9)
        state = client.get(f"/api/sessions/{session_id}").json()
        assert state["paused"] is True and state["step"] == before

        resumed = client.patch(f"/api/sessions/{session_id}/settings", json={"paused": False})
        assert resumed.status_code == 200 and resumed.json()["paused"] is False
        time.sleep(0.9)
        state = client.get(f"/api/sessions/{session_id}").json()
        assert state["step"] > before, "unpausing must let the AI advance again"
        assert client.delete(f"/api/sessions/{session_id}").status_code == 200


def test_http_api() -> None:
    from fastapi.testclient import TestClient

    from akafox.playground.server import create_app

    app = create_app(_registry())
    with TestClient(app) as client:
        config = client.get("/api/config").json()
        assert config["models"] and "instant" in config["speeds"]
        assert {entry["id"] for entry in config["rule_sets"]} == {"tenhou"}
        assert config["default_rule_set"] == "tenhou"
        assert [field["key"] for field in config["rule_fields"]] == ["negative_points_continue"]
        assert config["enforced_rules"] == ["negative_points_continue"]

        created = client.post(
            "/api/sessions",
            json={
                "seats": [{"kind": "human"}, *({"kind": "tsumogiri"} for _ in range(3))],
                "human_seat": 0,
                "seed": 777,
                "seed_key": 1,
                "length": 4,
                "speed": "instant",
            },
        )
        assert created.status_code == 200, created.text
        state = created.json()
        session_id = state["session_id"]
        assert state["status"] in ("waiting_human", "acting", "ended")

        legal = state["human_turn"]
        assert legal and legal["actions"], "the human should be offered actions"
        acted = client.post(
            f"/api/sessions/{session_id}/action", json={"action": _pick_action(legal["actions"])["action"]}
        )
        assert acted.status_code == 200, acted.text

        patched = client.patch(f"/api/sessions/{session_id}/settings", json={"god_view": True})
        assert patched.status_code == 200 and patched.json()["god_view"] is True
        assert "hidden" in patched.json()["board"]

        timeline = client.get(f"/api/sessions/{session_id}/timeline").json()
        assert timeline["cursor"] >= 1 and timeline["records"]

        log = client.get(f"/api/sessions/{session_id}/log").json()
        assert log["seed"] == [777, 1]
        assert log["events"] and log["events"][0]["type"] == "start_kyoku"

        assert client.get("/api/sessions/nope").status_code == 404
        assert client.delete(f"/api/sessions/{session_id}").status_code == 200

        custom = client.post(
            "/api/sessions",
            json={
                "seats": [{"kind": "human"}, *({"kind": "tsumogiri"} for _ in range(3))],
                "human_seat": 0,
                "seed": 777,
                "length": 4,
                "speed": "instant",
                "rule_set": "tenhou",
                "rules": {"negative_points_continue": True},
            },
        )
        assert custom.status_code == 200, custom.text
        custom_state = custom.json()
        assert custom_state["rule_set"] == "tenhou"
        assert custom_state["rule_set_label"] == "天凤原生规则"
        assert custom_state["rules"] == {
            "starting_points": 25000,
            "aka_dora": True,
            "negative_points_continue": True,
        }
        assert client.delete(f"/api/sessions/{custom_state['session_id']}").status_code == 200

        for payload in (
            {"rule_set": "mahjong_soul"},
            {"rules": {"aka_dora": False}},
            {"rules": {"negative_points_continue": "yes"}},
        ):
            bad = client.post(
                "/api/sessions",
                json={
                    "seats": [{"kind": "tsumogiri"} for _ in range(4)],
                    "human_seat": None,
                    "seed": 777,
                    "length": 4,
                    "speed": "instant",
                    **payload,
                },
            )
            assert bad.status_code == 400, (payload, bad.text)


def test_replays_and_ai_analysis() -> None:
    import tempfile
    from fastapi.testclient import TestClient
    from akafox.playground.replays import ReplayError, ReplayStore
    from akafox.playground.server import create_app

    registry = _registry()
    with tempfile.TemporaryDirectory() as tmp:
        store = ReplayStore(root=tmp)

        # 1. Incomplete session must NOT be saved.
        abandoned = GameSession(
            "abandoned-game",
            _tsumogiri_seats(),
            registry,
            human_seat=None,
            seed=(9001, 3),
            length=4,
            speed="instant",
        )
        abandoned.step_ai()
        assert store.save_from_session(abandoned) is None
        assert store.list_replays() == []

        # 2. Complete a full tonpuu game and save once.
        finished = GameSession(
            "finished-game",
            _tsumogiri_seats(),
            registry,
            human_seat=0,
            seed=(31337, 7),
            length=4,
            speed="instant",
        )
        for _ in range(3000):
            if finished.pending_settlement is not None:
                finished.acknowledge_settlement()
                if finished.ended:
                    break
                continue
            if finished.ended:
                break
            if finished.human_to_act:
                legal = finished.legal_actions()
                assert legal and legal["actions"]
                finished.submit_human({"action": _pick_action(legal["actions"])["action"]})
            else:
                finished.step_ai()
        assert finished.ended and finished.pending_settlement is None

        saved = store.save_from_session(finished)
        assert saved is not None and saved["source"] == "playground"
        assert store.save_from_session(finished) is None, "must not save twice"
        assert len(store.list_replays()) == 1

        # 3. Frames & settlement reconstruction (per-kyoku step & last_tsumo tracking)
        detail = store.get_detail(saved["id"])
        assert detail["total_steps"] > 10 and detail["kyokus"]
        sum_steps = sum(k["step_count"] for k in detail["kyokus"])
        assert sum_steps == detail["total_steps"]
        first_k = detail["kyokus"][0]
        frame0 = store.get_frame(saved["id"], first_k["start_step"], viewer=1)
        assert frame0["kyoku_step"] == 0 and frame0["kyoku_total_steps"] == first_k["step_count"]
        saw_tsumo_with_tile = False
        saw_dahai_cleared = False
        for s_idx in range(first_k["start_step"], min(first_k["end_step"] + 1, detail["total_steps"])):
            fr = store.get_frame(saved["id"], s_idx, viewer=1)
            assert fr["kyoku_step"] == s_idx - first_k["start_step"]
            ev_kind = fr["event"].get("type")
            ev_actor = fr["actor"]
            hidden_players = fr["board"]["hidden"]["players"]
            if ev_kind == "tsumo" and isinstance(ev_actor, int):
                assert hidden_players[ev_actor]["last_tsumo"] == fr["event"]["pai"]
                saw_tsumo_with_tile = True
            elif ev_kind == "dahai" and isinstance(ev_actor, int):
                assert hidden_players[ev_actor]["last_tsumo"] is None
                saw_dahai_cleared = True
        assert saw_tsumo_with_tile and saw_dahai_cleared

        last_frame = store.get_frame(saved["id"], detail["total_steps"] - 1, viewer=1)
        assert last_frame["board"]["viewer"] == 1
        assert last_frame["settlement"] is not None
        assert "hidden" in last_frame["board"]
        assert detail["final_result"] is not None
        assert [r["rank"] for r in detail["final_result"]["ranking"]] == [1, 2, 3, 4]

        # 4. AI rating analysis (heuristic + AkaFox belief if checkpoint available)
        report = store.analyze_replay(saved["id"], HEURISTIC_MODEL_ID, 0, registry)
        assert report["total_decisions"] > 0
        assert 0.0 <= report["rating"] <= 100.0
        assert report["grade"] in ("S", "A", "B", "C", "D", "F")
        assert len(report["kyoku_ratings"]) == len(detail["kyokus"])
        assert all(kr["grade"] in ("S", "A", "B", "C", "D", "F") for kr in report["kyoku_ratings"])
        from akafox.playground.replay_analysis import grade_for_rating
        from akafox.playground.replays import _grade_for_rating
        assert _grade_for_rating is grade_for_rating
        assert (grade_for_rating(95), grade_for_rating(85), grade_for_rating(75), grade_for_rating(65), grade_for_rating(55), grade_for_rating(40)) == ("S", "A", "B", "C", "D", "F")
        assert 0.0 <= report["match_rate"] <= 1.0
        assert all("kyoku_step" in d for d in report["decisions"])
        km = report["key_moments"]
        assert all(m["severity"] == "blunder" for m in km)
        assert [m["frame_step"] for m in km] == sorted(m["frame_step"] for m in km)
        if Path(BC_CKPT).exists():
            aka_report = store.analyze_replay(saved["id"], BC_CKPT, 0, registry)
            assert aka_report["total_decisions"] == report["total_decisions"]
            assert any(d["belief"] is not None for d in aka_report["decisions"])

        # 5. Import validation rejects incomplete logs, accepts complete ones
        raw_events = store.get_replay(saved["id"])["events"]
        truncated = raw_events[:-1]
        for bad_raw in ("", "not json", json.dumps(truncated)):
            try:
                store.validate_import(bad_raw)
            except ReplayError:
                pass
            else:  # pragma: no cover
                raise AssertionError(f"invalid import must be rejected: {bad_raw[:30]}")

        app = create_app(registry, replay_store=store)
        with TestClient(app) as client:
            listed = client.get("/api/replays").json()["replays"]
            assert len(listed) == 1

            bad_resp = client.post("/api/replays/validate", json={"raw": json.dumps(truncated)})
            assert bad_resp.status_code == 400

            val_resp = client.post("/api/replays/validate", json={"raw": json.dumps(raw_events)})
            assert val_resp.status_code == 200 and val_resp.json()["valid"] is True

            imp_resp = client.post(
                "/api/replays/import",
                json={
                    "raw": json.dumps(raw_events),
                    "title": "测试导入牌谱",
                    "notes": "验证完整导入流程",
                    "seat_names": ["甲", "乙", "丙", "丁"],
                    "length": 4,
                    "human_seat": 2,
                },
            )
            assert imp_resp.status_code == 200, imp_resp.text
            imp_id = imp_resp.json()["replay"]["id"]
            assert imp_resp.json()["replay"]["title"] == "测试导入牌谱"

            got_detail = client.get(f"/api/replays/{imp_id}")
            assert got_detail.status_code == 200 and got_detail.json()["total_steps"] > 10

            got_frame = client.get(f"/api/replays/{imp_id}/frame?step=1&viewer=2")
            assert got_frame.status_code == 200

            # Imported replays must NOT be counted in local Playground human stats.
            stats_resp = client.get("/api/stats/human")
            assert stats_resp.status_code == 200, stats_resp.text
            stats_json = stats_resp.json()
            assert stats_json["games"] == 0
            assert stats_json["rating"] is None
            assert set(
                (
                    "win_rate",
                    "ron_rate",
                    "tsumo_rate",
                    "deal_in_rate",
                    "call_rate",
                    "riichi_rate",
                    "dama_rate",
                    "rank_counts",
                    "rank_rates",
                    "avg_rank",
                )
            ).issubset(stats_json.keys())
            assert got_frame.status_code == 200 and got_frame.json()["board"]["viewer"] == 2

            got_ana = client.post(
                f"/api/replays/{imp_id}/analyze",
                json={"model_id": HEURISTIC_MODEL_ID, "target_seat": 2},
            )
            assert got_ana.status_code == 200 and got_ana.json()["total_decisions"] > 0

            del_resp = client.delete(f"/api/replays/{imp_id}")
            assert del_resp.status_code == 200
            assert client.get(f"/api/replays/{imp_id}").status_code == 404


def test_calculator_score_and_tenpai() -> None:
    from fastapi.testclient import TestClient

    from akafox.playground.server import create_app

    # ------------------------------------------------------------ parse_tiles
    assert parse_tiles("123m456p789s1122z") == [
        "1m", "2m", "3m",
        "4p", "5p", "6p",
        "7s", "8s", "9s",
        "E", "E", "S", "S",
    ]
    assert parse_tiles("123m0p456s") == [
        "1m", "2m", "3m", "5pr", "4s", "5s", "6s",
    ]
    assert parse_tiles("1m 2m,3m") == ["1m", "2m", "3m"]
    assert parse_tiles(["1m", "5mr", "E"]) == ["1m", "5mr", "E"]
    for bad in ("8z", "1x", "11111m", "0m0m"):
        try:
            parse_tiles(bad)
        except CalculatorError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"invalid tiles must be rejected: {bad}")

    # -------------------------------------------------------- tenpai (13 张)
    tenpai13 = calculate_tenpai("123m456p789s1122z")
    assert tenpai13["mode"] == "13"
    assert tenpai13["tile_count"] == 13
    assert tenpai13["shanten"] == 0 and tenpai13["is_tenpai"] is True
    assert tenpai13["is_agari"] is False
    assert tenpai13["shanten_label"] == "听牌"
    assert tenpai13["discards"] == []
    assert tenpai13["ukeire"] == [
        {"tile": "E", "remaining": 2},
        {"tile": "S", "remaining": 2},
    ]
    assert tenpai13["ukeire_total"] == 4
    assert tenpai13["standing_tiles"] == parse_tiles("123m456p789s1122z")

    # Visible tiles reduce the remaining count.
    with_visible = calculate_tenpai(
        "123m456p789s1122z", visible=["E"]
    )
    assert with_visible["ukeire"] == [
        {"tile": "E", "remaining": 1},
        {"tile": "S", "remaining": 2},
    ]
    assert with_visible["ukeire_total"] == 3

    # Open melds count as 3 effective tiles; ankan also counts as 3 in shanten
    # while its fourth copy still counts toward the physical tile limit.
    with_chi = calculate_tenpai(
        "456p789s1122z", melds=[{"type": "chi", "tiles": "123m"}]
    )
    assert with_chi["mode"] == "13" and with_chi["tile_count"] == 13
    assert with_chi["shanten"] == 0
    assert with_chi["melds"] == [
        {"type": "chi", "tiles": ["1m", "2m", "3m"]}
    ]
    assert with_chi["ukeire_total"] == 4

    with_ankan = calculate_tenpai(
        "456p789s1122z",
        melds=[{"type": "ankan", "tiles": ["1m", "1m", "1m", "1m"]}],
    )
    assert with_ankan["mode"] == "13" and with_ankan["tile_count"] == 13
    assert with_ankan["shanten"] == 0
    assert with_ankan["ukeire_total"] == 4

    # -------------------------------------------------------- tenpai (14 张：只返回最优解)
    tenpai14 = calculate_tenpai("123m456p789s11223z")
    assert tenpai14["mode"] == "14"
    assert tenpai14["tile_count"] == 14
    assert tenpai14["is_tenpai"] is True
    assert tenpai14["is_agari"] is False
    assert tenpai14["ukeire"] == [] and tenpai14["ukeire_total"] == 0
    assert len(tenpai14["discards"]) == 1
    best = tenpai14["discards"][0]
    assert best["discard"] == "W"
    assert best["shanten"] == 0 and best["shanten_label"] == "听牌"
    assert best["ukeire_total"] == 4
    assert best["ukeire"] == [
        {"tile": "E", "remaining": 2},
        {"tile": "S", "remaining": 2},
    ]

    # Tied optimal discards (cutting E or S both leave tanki wait on the other with 3 tiles left).
    tied14 = calculate_tenpai("123m456p789s111m12z")
    assert len(tied14["discards"]) == 2
    assert {d["discard"] for d in tied14["discards"]} == {"E", "S"}

    # Meld tiles must NEVER leak into standing-hand shanten / waits (repro from 4x 567s + 4s P).
    four_chi = calculate_tenpai(
        "4s5z",
        melds=[
            {"type": "chi", "tiles": "067s"},
            {"type": "chi", "tiles": "567s"},
            {"type": "chi", "tiles": "567s"},
            {"type": "chi", "tiles": "567s"},
        ],
    )
    assert len(four_chi["discards"]) == 2
    by_cut = {d["discard"]: [u["tile"] for u in d["ukeire"]] for d in four_chi["discards"]}
    assert by_cut == {"4s": ["P"], "P": ["4s"]}

    # Option B: return ALL discards reaching min_after_shanten (e.g. cutting C waits 2s/5s [6 left], cutting 2s waits C [4 left]).
    multi_tenpai = calculate_tenpai("123m456p789s2234s7z")
    assert [d["discard"] for d in multi_tenpai["discards"]] == ["C", "2s"]
    assert all(d["shanten"] == 0 for d in multi_tenpai["discards"])

    # Already-winning 14-tile hand must stop without computing何切 discards.
    agari14 = calculate_tenpai("123m456p789s11122z")
    assert agari14["mode"] == "14"
    assert agari14["is_agari"] is True
    assert agari14["shanten"] == -1
    assert agari14["shanten_label"] == "已和牌"
    assert agari14["discards"] == []

    # -------------------------------------------------------------- 校验错误
    for kwargs in (
        {"tiles": "123m"},
        {"tiles": "456p789s1122z", "melds": [{"type": "chi", "tiles": "124m"}]},
        {"tiles": "456p789s1122z", "melds": [{"type": "pon", "tiles": "11m"}]},
        {"tiles": "456p789s1122z", "melds": [{"type": "nope", "tiles": "111m"}]},
    ):
        try:
            calculate_tenpai(**kwargs)
        except CalculatorError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"invalid tenpai input must fail: {kwargs}")

    # ------------------------------------------------------------------ score
    ron = calculate_score(
        "123m456m789m123p5s",
        "5s",
        player_wind="S",
        round_wind="E",
    )
    assert ron["valid"] is True and ron["error"] is None
    assert ron["han"] == 2 and ron["fu"] == 40
    assert ron["is_dealer"] is False and ron["is_tsumo"] is False
    assert [y["name"] for y in ron["yaku"]] == ["一气通贯"]
    assert ron["yaku"][0]["han"] == 2
    assert ron["points"]["main"] == 2600
    assert ron["points"]["total"] == 2600
    assert ron["win_tile"] == "5s"
    assert ron["closed"] == parse_tiles("123m456m789m123p5s")
    assert "一气通贯" in ron["summary"]

    # tiles_include_win removes the winning copy from the standing hand.
    ron_included = calculate_score(
        "123m456m789m123p55s",
        "5s",
        tiles_include_win=True,
        player_wind="S",
        round_wind="E",
    )
    assert ron_included["valid"] is True
    assert ron_included["closed"] == parse_tiles("123m456m789m123p5s")
    assert ron_included["points"]["total"] == 2600

    # Riichi + dora + ura dora + honba + kyoutaku.
    riichi = calculate_score(
        "123m456m789m123p5s",
        "5s",
        dora_indicators=["4m"],
        ura_indicators=["9p"],
        is_riichi=True,
        player_wind="S",
        round_wind="E",
        honba=1,
        kyotaku=1,
    )
    assert riichi["valid"] is True
    assert riichi["han"] == 5
    yaku_names = [y["name"] for y in riichi["yaku"]]
    assert "立直" in yaku_names
    assert "一气通贯" in yaku_names
    assert "宝牌" in yaku_names
    assert "里宝牌" in yaku_names
    assert riichi["yaku_level"] == "mangan"
    assert riichi["level_cn"] == "满贯"
    assert riichi["points"] == {
        "main": 8000,
        "additional": 0,
        "main_bonus": 300,
        "additional_bonus": 0,
        "kyoutaku_bonus": 1000,
        "total": 9300,
    }

    # Open hand with a yakuhai pon uses han_open values.
    open_hand = calculate_score(
        "234m345p678s5m",
        "5m",
        melds=[{"type": "pon", "tiles": ["E", "E", "E"]}],
        player_wind="S",
        round_wind="E",
    )
    assert open_hand["valid"] is True
    assert open_hand["han"] == 1 and open_hand["fu"] == 30
    assert [y["name"] for y in open_hand["yaku"]] == ["场风 东"]
    assert open_hand["points"]["total"] == 1000
    assert open_hand["melds"] == [
        {"type": "pon", "tiles": ["E", "E", "E"]}
    ]

    # Valid request that simply has no yaku.
    no_yaku = calculate_score(
        "456p789s234s5m",
        "5m",
        melds=[{"type": "chi", "tiles": "123m"}],
        player_wind="S",
        round_wind="E",
    )
    assert no_yaku["valid"] is False
    assert no_yaku["error"] == "无役（不能和牌）"
    assert no_yaku["summary"] == no_yaku["error"]
    assert no_yaku["points"] is None and no_yaku["yaku"] == []

    # Valid request whose tiles do not form a winning hand.
    not_winning = calculate_score(
        "123m456p789s1122z",
        "5m",
        player_wind="S",
        round_wind="E",
    )
    assert not_winning["valid"] is False
    assert not_winning["error"] == "手牌未和牌"

    for kwargs in (
        {
            "tiles": "234m345p678s5m",
            "win_tile": "5m",
            "melds": [{"type": "pon", "tiles": ["E", "E", "E"]}],
            "is_riichi": True,
        },
        {
            "tiles": "123m456m789m123p5s",
            "win_tile": "4s",
            "tiles_include_win": True,
        },
        {
            "tiles": "123m456m789m123p5s",
            "win_tile": "5s",
            "player_wind": "X",
        },
        {
            "tiles": "123m456m789m123p5s",
            "win_tile": "5s",
            "dora_indicators": ["5s", "5s", "5s"],
        },
    ):
        try:
            calculate_score(**kwargs)
        except CalculatorError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"invalid score input must fail: {kwargs}")

    # ----------------------------------------------------------- HTTP 端点
    app = create_app(_registry())
    with TestClient(app) as client:
        tenpai_resp = client.post(
            "/api/tools/tenpai",
            json={"tiles": "123m456p789s1122z"},
        )
        assert tenpai_resp.status_code == 200, tenpai_resp.text
        tenpai_json = tenpai_resp.json()
        assert tenpai_json["mode"] == "13"
        assert tenpai_json["is_tenpai"] is True
        assert tenpai_json["ukeire_total"] == 4

        bad_tenpai = client.post("/api/tools/tenpai", json={"tiles": "123m"})
        assert bad_tenpai.status_code == 400

        score_resp = client.post(
            "/api/tools/score",
            json={
                "tiles": "123m456m789m123p5s",
                "win_tile": "5s",
                "player_wind": "S",
                "round_wind": "E",
            },
        )
        assert score_resp.status_code == 200, score_resp.text
        score_json = score_resp.json()
        assert score_json["valid"] is True
        assert score_json["han"] == 2 and score_json["fu"] == 40
        assert score_json["points"]["total"] == 2600
        assert [y["name"] for y in score_json["yaku"]] == ["一气通贯"]

        invalid_score = client.post(
            "/api/tools/score",
            json={
                "tiles": "234m345p678s5m",
                "win_tile": "5m",
                "melds": [{"type": "pon", "tiles": ["E", "E", "E"]}],
                "is_riichi": True,
            },
        )
        assert invalid_score.status_code == 400

        no_yaku_resp = client.post(
            "/api/tools/score",
            json={
                "tiles": "456p789s234s5m",
                "win_tile": "5m",
                "melds": [{"type": "chi", "tiles": "123m"}],
                "player_wind": "S",
                "round_wind": "E",
            },
        )
        assert no_yaku_resp.status_code == 200, no_yaku_resp.text
        assert no_yaku_resp.json()["valid"] is False


def test_kawa_called_and_ryukyoku_reveal() -> None:
    # 1. Exhaustive draw settlement must record tenpai hands, and kyuushu must record caller hand.
    exhaust = analyze_kyoku(
        [
            {
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "1m",
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "E", "E", "S", "S"],
                    ["1m", "3m", "7m", "2p", "5p", "9p", "1s", "4s", "8s", "W", "N", "P", "F"],
                    ["1m", "3m", "7m", "2p", "5p", "9p", "1s", "4s", "8s", "W", "N", "P", "F"],
                    ["1m", "3m", "7m", "2p", "5p", "9p", "1s", "4s", "8s", "W", "N", "P", "F"],
                ],
            },
            {"type": "ryukyoku", "deltas": [3000, -1000, -1000, -1000]},
            {"type": "end_kyoku"},
        ]
    )
    assert exhaust["kind"] == "ryukyoku"
    assert [h["player_id"] for h in exhaust["ryukyoku_hands"]] == [0]
    assert exhaust["ryukyoku_hands"][0]["reason"] == "tenpai"

    kyuushu = analyze_kyoku(
        [
            {
                "type": "start_kyoku",
                "bakaze": "E",
                "kyoku": 1,
                "honba": 0,
                "kyotaku": 0,
                "oya": 0,
                "dora_marker": "1m",
                "scores": [25000, 25000, 25000, 25000],
                "tehais": [
                    ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "2m"],
                    ["?"] * 13,
                    ["?"] * 13,
                    ["?"] * 13,
                ],
            },
            {"type": "tsumo", "actor": 0, "pai": "C"},
            {"type": "ryukyoku", "actor": 0, "reason": "kyuushu", "deltas": [0, 0, 0, 0]},
            {"type": "end_kyoku"},
        ]
    )
    assert [h["player_id"] for h in kyuushu["ryukyoku_hands"]] == [0]
    assert kyuushu["ryukyoku_hands"][0]["reason"] == "kyuushu"
    assert len(kyuushu["ryukyoku_hands"][0]["closed"]) == 14

    # 2. Live session must mark called=True ONLY on the target discarder's river tile, NOT caller's discard.
    registry = _registry()
    seats = [
        SeatConfig(kind="model", model_id=HEURISTIC_MODEL_ID),
        SeatConfig(kind="model", model_id=HEURISTIC_MODEL_ID),
        SeatConfig(kind="model", model_id=HEURISTIC_MODEL_ID),
        SeatConfig(kind="model", model_id=HEURISTIC_MODEL_ID),
    ]
    checked = False
    for s_seed in ((101, 1), (202, 2), (303, 3)):
        session = GameSession("kawa-bug-test", seats, registry, human_seat=None, seed=s_seed, length=4, speed="instant")
        for _ in range(400):
            if session.ended or session.pending_settlement:
                break
            session.step_ai()
            batch = session.events_log[-1] if session.events_log else []
            if any(ev.get("type") in ("chi", "pon") for ev in batch):
                call_ev = next(ev for ev in batch if ev.get("type") in ("chi", "pon"))
                caller = int(call_ev["actor"])
                target = int(call_ev["target"])
                # Step once more so caller discards after calling
                if not session.ended and not session.pending_settlement:
                    session.step_ai()
                    st = session.client_state()
                    caller_kawa = [k for k in st["board"]["players"][caller]["kawa"] if k is not None]
                    target_kawa = [k for k in st["board"]["players"][target]["kawa"] if k is not None]
                    assert caller_kawa and caller_kawa[-1]["called"] is None, "caller's own post-call discard must NOT be marked called!"
                    assert any(k["called"] is not None for k in target_kawa), "target discarder's called tile MUST be marked called!"
                    checked = True
                    break
        if checked:
            break
    assert checked, "expected at least one chi/pon during kawa test"

    # 3. Live GameSession exhaustive draw reveals tenpai hands even when god_view=False.
    ex_session = GameSession(
        "ex-reveal",
        [SeatConfig("model", HEURISTIC_MODEL_ID)] + [SeatConfig("tsumogiri") for _ in range(3)],
        registry,
        human_seat=None,
        seed=(0, 0),
        length=4,
        god_view=False,
    )
    while ex_session.pending_settlement is None and not ex_session.ended:
        assert ex_session.step_ai()
    ex_state = ex_session.client_state()
    assert ex_state["settlement"]["kind"] == "ryukyoku"
    ex_pids = {entry["player_id"] for entry in ex_state["settlement"]["ryukyoku_hands"]}
    assert ex_pids == {0}
    assert {p["player_id"] for p in ex_state["board"].get("revealed") or []} == ex_pids

    # 4. Live GameSession kyuushu draw reveals the declaring player's hand even when god_view=False.
    ky_session = GameSession(
        "ky-reveal",
        [SeatConfig("human")] + [SeatConfig("tsumogiri") for _ in range(3)],
        registry,
        human_seat=0,
        seed=(227, 0),
        length=4,
        god_view=False,
    )
    legal_ky = ky_session.legal_actions()
    assert legal_ky and any(a["action"] == 44 for a in legal_ky["actions"])
    ky_session.submit_human({"action": 44})
    ky_state = ky_session.client_state()
    assert ky_state["settlement"]["ryukyoku_reason"] == "kyuushu"
    assert [e["player_id"] for e in ky_state["settlement"]["ryukyoku_hands"]] == [0]
    assert [p["player_id"] for p in ky_state["board"].get("revealed") or []] == [0]

    # 5. Live GameSession hora settlement reveals winner's hand pre-acknowledge even when god_view=False.
    win_session = GameSession(
        "hora-reveal",
        [SeatConfig("model", HEURISTIC_MODEL_ID)] + [SeatConfig("tsumogiri") for _ in range(3)],
        registry,
        human_seat=None,
        seed=(1, 0),
        length=4,
        god_view=False,
    )
    while win_session.pending_settlement is None and not win_session.ended:
        assert win_session.step_ai()
    assert win_session.pending_settlement and win_session.pending_settlement["kind"] == "hora"
    win_state = win_session.client_state()
    win_actors = {w["actor"] for w in win_state["settlement"]["wins"]}
    assert {p["player_id"] for p in win_state["board"].get("revealed") or []} == win_actors

    # 6. Aka / non-aka chi variant expansion in legal_actions.
    aka_session = GameSession(
        "aka-chi",
        [SeatConfig("human")] + [SeatConfig("tsumogiri") for _ in range(3)],
        registry,
        human_seat=0,
        seed=(1, 0),
        length=4,
    )
    ps_mock = aka_session._table.player_state(0)
    # Construct a deterministic PlayerState-backed session state via replay/table injection isn't needed;
    # test the PlayerState check directly alongside GameSession's expansion logic using a synthetic proxy.
    class _ChiTableProxy:
        def __init__(self, ps_obj):
            self._ps = ps_obj
        def player_state(self, _pid):
            return self._ps
        def action_to_mjai(self, pid, idx, _kan=None):
            return json.dumps({"type": "chi", "actor": pid, "target": 3, "pai": "4m", "consumed": ["5mr", "6m"]})
    import libriichi
    ps_chi = libriichi.state.PlayerState(0)
    ps_chi.update(json.dumps({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0,
        "kyotaku": 0, "oya": 0, "scores": [25000] * 4,
        "tehais": [["4m", "5mr", "5m", "6m", "1p", "2p", "3p", "1s", "2s", "3s", "9s", "E", "S"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    }))
    ps_chi.update(json.dumps({"type": "tsumo", "actor": 3, "pai": "?"}))
    ps_chi.update(json.dumps({"type": "dahai", "actor": 3, "pai": "4m", "tsumogiri": False}))
    aka_session._table = _ChiTableProxy(ps_chi)
    aka_session.result = {"status": "continue", "actors": [0]}
    aka_session._clear_decision_cache()
    chi_legal = aka_session.legal_actions()
    assert chi_legal is not None
    chi_consumed = [a["mjai"]["consumed"] for a in chi_legal["actions"] if a["kind"] == "chi_low"]
    assert ["5mr", "6m"] in chi_consumed and ["5m", "6m"] in chi_consumed, f"got {chi_consumed}"
    assert ps_chi.validate_reaction(json.dumps({"type": "chi", "actor": 0, "target": 3, "pai": "4m", "consumed": ["5m", "6m"]})) is None


if __name__ == "__main__":
    test_registry_discovers_and_skips_non_actors()
    print("registry ok")
    test_model_categorization()
    print("model categorization ok")
    test_fetch_open_models_list()
    print("open models catalog ok")
    test_advisor_policy_and_belief()
    print("advisor ok")
    test_advisor_maplenet_v2_stance_and_threat()
    print("advisor v2 stance/threat ok")
    test_consensus_detects_disagreement()
    print("consensus ok")
    test_human_play_undo_redo_and_isolation()
    print("session ok")
    test_spectator_advisor_follows_the_acting_seat()
    print("spectator ok")
    test_submit_rejects_illegal_requests()
    print("validation ok")
    test_settlement_pauses_and_acknowledges()
    print("settlement ok")
    test_settlement_transfer_breakdown()
    print("transfers ok")
    test_heuristic_model_and_riichi_submission()
    print("heuristic ok")
    test_rules_are_configurable()
    print("rules ok")
    test_reaction_priority_cancels_human_chi()
    print("priority ok")
    test_pause_halts_autoplay()
    print("pause ok")
    test_replays_and_ai_analysis()
    print("replays ok")
    test_http_api()
    print("http ok")
    test_calculator_score_and_tenpai()
    print("calculator ok")
    test_kawa_called_and_ryukyoku_reveal()
    print("kawa & ryukyoku ok")
    print("PLAYGROUND_TESTS_PASSED")
