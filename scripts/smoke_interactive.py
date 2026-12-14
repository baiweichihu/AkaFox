#!/usr/bin/env python3
"""Drives a complete hanchan through `libriichi.arena.InteractiveTable`.

Default seats: AkaFox BC, AkaFox PPO iter100, Mortal v3, Tsumogiri.

At every decision point the script verifies:
  * the public snapshot never contains hidden information;
  * `len(hidden.yama) == tiles_left`;
  * the god-view snapshot is tile-complete (136 tiles, plus one extra count per
    called meld because the called tile stays in the discarder's river).

Usage:
    python scripts/smoke_interactive.py --seed 20261213
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import libriichi

from akafox.engines import MapleNetEngine, MortalOnnxEngine, load_maplenet_checkpoint

TILE_NAMES: tuple[str, ...] = tuple(
    [f"{n}{suit}" for suit in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
)
NUM_TILES = 136
CALL_TYPES = ("chi", "pon", "daiminkan")


class TsumogiriSeat:
    """Always discards the tile it just drew; never calls, never wins."""

    name = "tsumogiri"

    def react(self, table: libriichi.arena.InteractiveTable, player_id: int) -> str:
        state = table.player_state(player_id)
        if not state.last_cans.can_discard:
            return json.dumps({"type": "none"})
        pai = state.last_self_tsumo()
        if pai is None:
            tehai = state.tehai
            pai = TILE_NAMES[next(i for i, c in enumerate(tehai) if c > 0)]
        return json.dumps({"type": "dahai", "actor": player_id, "pai": pai, "tsumogiri": True})


class EngineSeat:
    """Decides with a libriichi-compatible `react_batch` engine."""

    def __init__(self, engine, name: str | None = None):
        self.engine = engine
        self.name = name or getattr(engine, "name", "engine")

    def react(self, table: libriichi.arena.InteractiveTable, player_id: int) -> str:
        state = table.player_state(player_id)
        cans = state.last_cans

        kan_tile = None
        need_kan_select = (cans.can_ankan or cans.can_kakan) and (
            len(state.ankan_candidates()) + len(state.kakan_candidates()) > 1
        )
        if need_kan_select:
            kan_obs, kan_mask = state.encode_obs(self.engine.version, True)
            kan_actions = self.engine.react_batch([kan_obs], [kan_mask], None)[0]
            kan_tile = TILE_NAMES[kan_actions[0]]

        obs, mask = state.encode_obs(self.engine.version, False)
        actions = self.engine.react_batch([obs], [mask], None)[0]
        return table.action_to_mjai(player_id, actions[0], kan_tile)


def check_public_isolated(table: libriichi.arena.InteractiveTable) -> None:
    snap = json.loads(table.snapshot(reveal_hidden=False, viewer=0))
    assert "hidden" not in snap, "public snapshot leaked the hidden block"
    for player in snap["players"]:
        assert "tehai" not in player, "public snapshot leaked a hand"
    assert "yama" not in snap, "public snapshot leaked the wall"


def check_god_view(
    table: libriichi.arena.InteractiveTable, called_melds: int, label: str
) -> None:
    snap = json.loads(table.snapshot(reveal_hidden=True, viewer=0))
    hidden = snap["hidden"]

    assert len(hidden["yama"]) == snap["tiles_left"], (
        f"[{label}] wall length {len(hidden['yama'])} != tiles_left {snap['tiles_left']}"
    )

    total = sum(sum(player["tehai"]) for player in hidden["players"])
    total += sum(sum(4 for _ in player["ankan"]) for player in snap["players"])
    for player in snap["players"]:
        total += sum(1 for tile in player["kawa"] if tile is not None)
        total += sum(len(meld) for meld in player["fuuro"])
    total += len(hidden["yama"])
    total += len(hidden["rinshan"])
    total += len(hidden["dora_indicators_remaining"])
    total += len(hidden["ura_indicators"])
    total += len(snap["dora_indicators"])

    expected = NUM_TILES + called_melds
    assert total == expected, f"[{label}] tile count {total} != {expected}"


def main() -> None:
    ap = argparse.ArgumentParser(description="InteractiveTable full hanchan smoke test")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--seed-key", type=int, default=20261208)
    ap.add_argument("--length", type=int, default=8, help="8 = hanchan, 4 = tonpuu")
    ap.add_argument("--bc-ckpt", default="runs/bc_maplenet_full_4090/bc_best_actor.pt")
    ap.add_argument("--ppo-ckpt", default="runs/ppo_akafox_full_4090/iter_0100_actor.pt")
    ap.add_argument("--mortal-onnx", default="assets/mortal3/mortal.onnx")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    seats: list[TsumogiriSeat | EngineSeat] = []
    if Path(args.bc_ckpt).exists():
        bc = MapleNetEngine(
            load_maplenet_checkpoint(args.bc_ckpt, args.device),
            name="akafox_bc",
            device=args.device,
            deterministic=True,
        )
        seats.append(EngineSeat(bc, "akafox_bc"))
    else:
        print(f"! missing {args.bc_ckpt}, falling back to tsumogiri", flush=True)
        seats.append(TsumogiriSeat())
    ppo = MapleNetEngine(
        load_maplenet_checkpoint(args.ppo_ckpt, args.device),
        name="akafox_ppo100",
        device=args.device,
        deterministic=True,
    )
    seats.append(EngineSeat(ppo, "akafox_ppo100"))
    seats.append(EngineSeat(MortalOnnxEngine(args.mortal_onnx, name="mortal_v3"), "mortal_v3"))
    seats.append(TsumogiriSeat())

    table = libriichi.arena.InteractiveTable(
        length=args.length, seed=(args.seed, args.seed_key)
    )
    print(f"seats: {', '.join(s.name for s in seats)}", flush=True)

    called_melds = 0
    steps = 0
    kyoku = 0
    started = time.perf_counter()

    def consume(events: list[dict]) -> None:
        nonlocal called_melds, kyoku
        for event in events:
            event_type = event.get("type")
            if event_type == "start_kyoku":
                kyoku += 1
                called_melds = 0
                print(
                    f"-- kyoku {kyoku}: {event['bakaze']}{event['kyoku']} "
                    f"honba={event['honba']} kyotaku={event['kyotaku']} "
                    f"scores={event['scores']}",
                    flush=True,
                )
            elif event_type in CALL_TYPES:
                called_melds += 1

    result = json.loads(table.poll())
    consume(result["events"])

    check_public_isolated(table)
    check_god_view(table, called_melds, "start")

    while result["status"] == "acting":
        reactions = {pid: seats[pid].react(table, pid) for pid in result["actors"]}
        result = json.loads(table.step(reactions))
        steps += 1
        if steps > 20000:
            raise SystemExit("step limit exceeded, the table seems stuck")

        consume(result["events"])
        check_god_view(table, called_melds, f"step {steps}")

    elapsed = time.perf_counter() - started
    scores = result.get("scores")
    print(f"game over in {steps} decision points, {elapsed:.1f}s ({elapsed / max(steps, 1) * 1000:.1f} ms/step)")
    print(f"seed={(args.seed, args.seed_key)} final scores={scores}")

    log = json.loads(table.export_mjai_log())
    assert log and log[0]["type"] == "start_kyoku", "mjai log should start with start_kyoku"
    print(f"mjai log events: {len(log)}")
    print("SMOKE_OK")


if __name__ == "__main__":
    sys.exit(main())
