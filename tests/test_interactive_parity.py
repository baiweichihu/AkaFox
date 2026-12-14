"""Verifies that `InteractiveTable` replays an arena game event for event.

`arena.OneVsThree` drives the same `BoardState` with Rust-side agents, so running
the identical policy on the identical seed through both code paths must produce
byte-identical mjai logs. This pins down both the rules state machine and the
46-dim action -> mjai decoding shared with the arena.
"""

from __future__ import annotations

import gzip
import json
import tempfile
from pathlib import Path

import libriichi

from akafox.engines import MapleNetEngine, MortalOnnxEngine, load_maplenet_checkpoint

TILE_NAMES: tuple[str, ...] = tuple(
    [f"{n}{suit}" for suit in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
)


def _decide(table: libriichi.arena.InteractiveTable, engine, player_id: int) -> str:
    """Same decision procedure as `libriichi`'s `MortalBatchAgent`."""
    state = table.player_state(player_id)
    cans = state.last_cans

    kan_tile = None
    if (cans.can_ankan or cans.can_kakan) and (
        len(state.ankan_candidates()) + len(state.kakan_candidates()) > 1
    ):
        kan_obs, kan_mask = state.encode_obs(engine.version, True)
        kan_actions = engine.react_batch([kan_obs], [kan_mask], None)[0]
        kan_tile = TILE_NAMES[kan_actions[0]]

    obs, mask = state.encode_obs(engine.version, False)
    actions = engine.react_batch([obs], [mask], None)[0]
    return table.action_to_mjai(player_id, actions[0], kan_tile)


def _replay(engine, seed: tuple[int, int], length: int = 8) -> tuple[list[dict], dict]:
    table = libriichi.arena.InteractiveTable(length=length, seed=seed)
    result = json.loads(table.poll())
    while result["status"] == "acting":
        reactions = {pid: _decide(table, engine, pid) for pid in result["actors"]}
        result = json.loads(table.step(reactions))
    return json.loads(table.export_mjai_log()), result


def _arena_log(engine, seed: tuple[int, int]) -> list[dict]:
    with tempfile.TemporaryDirectory() as log_dir:
        libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=log_dir).py_vs_py(
            engine, engine, seed, 1
        )
        path = Path(log_dir) / f"{seed[0]}_{seed[1]}_a.json.gz"
        lines = gzip.decompress(path.read_bytes()).decode().splitlines()

    events = [json.loads(line) for line in lines]
    # `start_game`/`end_game` delimit the game but are not part of the kyoku log
    # that `InteractiveTable` exports; `meta` carries per-agent evaluation stats.
    events = [event for event in events if event["type"] not in ("start_game", "end_game")]
    for event in events:
        event.pop("meta", None)
    return events


def _assert_parity(engine, seed: tuple[int, int]) -> None:
    expected = _arena_log(engine, seed)
    actual, result = _replay(engine, seed)

    assert result["status"] == "ended"
    assert len(actual) == len(expected), (
        f"event count differs: interactive={len(actual)} arena={len(expected)}"
    )
    for i, (want, got) in enumerate(zip(expected, actual, strict=True)):
        assert want == got, f"event #{i} differs: expected {want}, got {got}"


def test_parity_with_arena_mortal() -> None:
    onnx = Path("assets/mortal3/mortal.onnx")
    if not onnx.exists():
        print("skipped: assets/mortal3/mortal.onnx is required")
        return
    _assert_parity(MortalOnnxEngine(str(onnx), name="mortal_v3"), (1234, 20261208))


def test_parity_with_arena_bc() -> None:
    ckpt = Path("runs/bc_maplenet_full_4090/bc_best_actor.pt")
    if not ckpt.exists():
        print("skipped: the BC checkpoint is required")
        return
    engine = MapleNetEngine(load_maplenet_checkpoint(ckpt), name="akafox_bc", deterministic=True)
    # This seed ends early with a tobi, which also exercises the end-of-game path.
    _assert_parity(engine, (777, 20261208))


if __name__ == "__main__":
    test_parity_with_arena_mortal()
    test_parity_with_arena_bc()
    print("PARITY_TESTS_PASSED")
