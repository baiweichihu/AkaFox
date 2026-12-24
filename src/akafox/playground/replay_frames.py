"""Step-by-step Board snapshot and kyoku index reconstruction from MJAI logs."""

from __future__ import annotations

import json
from typing import Any

import libriichi

from . import settlement as settlement_mod
from .calculator import score_opening_hand
from .replay_import import FRAME_EVENTS, WINDS_ASCII, board_kyoku_0based, dora_next, round_label


def build_replay_frames(
    events: list[dict[str, Any]],
    viewer: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstructs step-by-step Board snapshots and round index from MJAI events."""
    frames: list[dict[str, Any]] = []
    kyokus: list[dict[str, Any]] = []

    has_all_hands = True
    for ev in events:
        if ev.get("type") == "start_kyoku":
            for hand in ev.get("tehais") or []:
                if any(str(t) == "?" for t in hand):
                    has_all_hands = False
                    break

    states: list[Any] = [None, None, None, None]
    bakaze = "E"
    kyoku_1 = 1
    honba = 0
    kyotaku = 0
    oya = 0
    scores = [25000, 25000, 25000, 25000]
    dora_indicators: list[str] = []
    tiles_left = 70
    tsumo_actor = 0
    last_tsumo: list[str | None] = [None, None, None, None]
    kawas: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    fuuros: list[list[list[str]]] = [[] for _ in range(4)]
    ankans: list[list[str]] = [[] for _ in range(4)]
    melds_detail: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    riichi_declared = [False] * 4
    riichi_accepted = [False] * 4
    last_tedashi: list[str | None] = [None] * 4
    riichi_sutehai: list[str | None] = [None] * 4
    tehai_counts = [13, 13, 13, 13]
    has_tsumo = [False, False, False, False]
    pending_riichi_discard = [False] * 4
    last_discarder: int | None = None
    cur_kyoku_events: list[dict[str, Any]] = []
    cur_kyoku_idx = -1
    cur_start_step = 0
    ryukyoku_revealed_pids: set[int] = set()
    prev_kind: str | None = None
    last_tsumo_actor: int | None = None
    cur_opening_scores: list[float | None] = [None, None, None, None]

    def _update_states(ev_json: str) -> None:
        for pid in range(4):
            if has_all_hands or pid == viewer:
                try:
                    states[pid].update(ev_json)
                except Exception:
                    pass

    def _snapshot(ended_round: bool, settlement: dict[str, Any] | None, ev: dict[str, Any]) -> dict[str, Any]:
        viewer_ps = states[viewer]
        dora_set = {dora_next(d).rstrip("r") for d in dora_indicators}

        players_view: list[dict[str, Any]] = []
        for pid in range(4):
            kawa_copy = []
            for item in kawas[pid]:
                it = dict(item)
                it["is_dora"] = str(it["tile"]).rstrip("r") in dora_set
                kawa_copy.append(it)
            players_view.append(
                {
                    "player_id": pid,
                    "kawa": kawa_copy,
                    "fuuro": [list(m) for m in fuuros[pid]],
                    "ankan": list(ankans[pid]),
                    "melds_detail": [dict(m, tiles=list(m["tiles"])) for m in melds_detail[pid]],
                    "tehai_count": tehai_counts[pid],
                    "has_tsumo": has_tsumo[pid],
                    "riichi_declared": riichi_declared[pid],
                    "riichi_accepted": riichi_accepted[pid],
                    "last_tedashi": last_tedashi[pid],
                    "riichi_sutehai": riichi_sutehai[pid],
                }
            )

        if viewer_ps is not None:
            self_tehai = [int(x) for x in viewer_ps.tehai]
            self_akas = [int(x) for x in viewer_ps.akas_in_hand]
            self_shanten = int(viewer_ps.shanten)
            self_waits = [i for i, w in enumerate(viewer_ps.waits) if w]
            self_furiten = bool(viewer_ps.at_furiten)
            self_can_riichi = bool(viewer_ps.can_w_riichi)
            self_tsumo = viewer_ps.last_self_tsumo()
        else:
            self_tehai = [0] * 34
            self_akas = [0, 0, 0]
            self_shanten = 8
            self_waits = []
            self_furiten = False
            self_can_riichi = False
            self_tsumo = last_tsumo[viewer]

        board: dict[str, Any] = {
            "viewer": viewer,
            "kyoku": board_kyoku_0based(bakaze, kyoku_1),
            "honba": honba,
            "kyotaku": kyotaku,
            "bakaze": bakaze,
            "jikaze": WINDS_ASCII[(viewer - oya) % 4],
            "is_all_last": bakaze == "S" and kyoku_1 == 4,
            "oya": oya,
            "scores": list(scores),
            "tiles_left": tiles_left,
            "dora_indicators": list(dora_indicators),
            "self_tehai": self_tehai,
            "self_akas": self_akas,
            "self_shanten": self_shanten,
            "self_waits": self_waits,
            "self_at_furiten": self_furiten,
            "self_can_riichi": self_can_riichi,
            "players": players_view,
            "ended": ended_round,
            "tsumo_actor": tsumo_actor,
            "self_tsumo": self_tsumo if has_tsumo[viewer] else None,
        }

        if has_all_hands and all(s is not None for s in states):
            all_hidden_players = [
                {
                    "player_id": pid,
                    "tehai": [int(x) for x in states[pid].tehai],
                    "akas": [int(x) for x in states[pid].akas_in_hand],
                    "shanten": int(states[pid].shanten),
                    "waits": [i for i, w in enumerate(states[pid].waits) if w],
                    "at_furiten": bool(states[pid].at_furiten),
                    "last_tsumo": last_tsumo[pid] if has_tsumo[pid] else None,
                }
                for pid in range(4)
            ]
            board["hidden"] = {
                "players": all_hidden_players,
                "yama": [],
                "rinshan": [],
                "dora_indicators_remaining": [],
                "ura_indicators": [],
                "haipai": [],
            }
            if ryukyoku_revealed_pids:
                board["revealed"] = [
                    dict(p) for p in all_hidden_players if p["player_id"] in ryukyoku_revealed_pids
                ]

        actor = ev.get("actor")
        return {
            "step": len(frames),
            "kyoku_index": cur_kyoku_idx,
            "kyoku_step": len(frames) - cur_start_step,
            "kyoku_label": round_label(bakaze, kyoku_1, honba),
            "actor": int(actor) if isinstance(actor, int) else None,
            "event": ev,
            "board": board,
            "settlement": settlement,
        }

    for ev in events:
        kind = ev.get("type")
        ev_json = json.dumps(ev)

        if kind == "start_kyoku":
            cur_kyoku_idx += 1
            cur_start_step = len(frames)
            cur_kyoku_events = [ev]
            bakaze = str(ev.get("bakaze", "E"))
            kyoku_1 = int(ev.get("kyoku", 1))
            honba = int(ev.get("honba", 0))
            kyotaku = int(ev.get("kyotaku", 0))
            oya = int(ev.get("oya", 0))
            scores = [int(v) for v in ev.get("scores") or [25000] * 4]
            dora_indicators = [str(ev["dora_marker"])] if ev.get("dora_marker") else []
            raw_tehais = ev.get("tehais") or []
            dora_marker = dora_indicators[0] if dora_indicators else None
            cur_opening_scores = [
                score_opening_hand(
                    raw_tehais[pid],
                    dora_indicator=dora_marker,
                    bakaze=bakaze,
                    jikaze=WINDS_ASCII[(pid - oya) % 4],
                )
                if pid < len(raw_tehais)
                else None
                for pid in range(4)
            ]
            tiles_left = 70
            tsumo_actor = oya
            last_tsumo = [None, None, None, None]
            kawas = [[] for _ in range(4)]
            fuuros = [[] for _ in range(4)]
            ankans = [[] for _ in range(4)]
            melds_detail = [[] for _ in range(4)]
            riichi_declared = [False] * 4
            riichi_accepted = [False] * 4
            last_tedashi = [None] * 4
            riichi_sutehai = [None] * 4
            tehai_counts = [13, 13, 13, 13]
            has_tsumo = [False, False, False, False]
            pending_riichi_discard = [False] * 4
            last_discarder = None
            ryukyoku_revealed_pids = set()
            prev_kind = "start_kyoku"
            last_tsumo_actor = None
            for pid in range(4):
                if has_all_hands or pid == viewer:
                    states[pid] = libriichi.state.PlayerState(pid)
                    states[pid].update(ev_json)
            frames.append(_snapshot(False, None, ev))
            continue

        if cur_kyoku_idx < 0:
            continue

        cur_kyoku_events.append(ev)
        _update_states(ev_json)

        settlement_payload: dict[str, Any] | None = None
        ended_round = False

        if kind == "tsumo":
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            tiles_left = max(0, tiles_left - 1)
            tsumo_actor = actor
            last_tsumo_actor = actor
            last_tsumo[actor] = pai
            tehai_counts[actor] += 1
            has_tsumo = [p == actor for p in range(4)]
        elif kind == "dahai":
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            is_tedashi = not bool(ev.get("tsumogiri", False))
            is_riichi = pending_riichi_discard[actor]
            pending_riichi_discard[actor] = False
            kawas[actor].append(
                {
                    "tile": pai,
                    "is_tedashi": is_tedashi,
                    "is_riichi": is_riichi,
                    "is_dora": False,
                    "called": None,
                    "kan": None,
                }
            )
            if is_tedashi:
                last_tedashi[actor] = pai
            if is_riichi:
                riichi_sutehai[actor] = pai
            tehai_counts[actor] = max(0, tehai_counts[actor] - 1)
            has_tsumo[actor] = False
            last_tsumo[actor] = None
            last_discarder = actor
        elif kind in ("chi", "pon", "daiminkan"):
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            consumed = [str(t) for t in ev.get("consumed") or []]
            target = ev.get("target")
            target_id = int(target) if isinstance(target, int) else last_discarder
            if target_id is not None and kawas[target_id]:
                kawas[target_id][-1]["called"] = {"consumed": consumed, "target": pai}
            tiles = consumed + [pai]
            fuuros[actor].append(tiles)
            from_rel = (target_id - actor) % 4 if target_id is not None else None
            melds_detail[actor].append(
                {"type": kind, "tiles": tiles, "called": pai, "from_rel": from_rel}
            )
            tehai_counts[actor] = max(0, tehai_counts[actor] - len(consumed))
            has_tsumo = [False, False, False, False]
            last_tsumo = [None, None, None, None]
            tsumo_actor = actor
        elif kind == "ankan":
            actor = int(ev["actor"])
            consumed = [str(t) for t in ev.get("consumed") or []]
            base_tile = (consumed[0] if consumed else str(ev.get("pai", ""))).rstrip("r")
            ankans[actor].append(base_tile)
            melds_detail[actor].append(
                {"type": "ankan", "tiles": consumed or [base_tile] * 4, "called": base_tile, "from_rel": None}
            )
            tehai_counts[actor] = max(0, tehai_counts[actor] - 4)
            has_tsumo[actor] = False
            last_tsumo[actor] = None
        elif kind == "kakan":
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            consumed = [str(t) for t in ev.get("consumed") or []]
            base = pai.rstrip("r")
            for fset in fuuros[actor]:
                if fset and fset[0].rstrip("r") == base:
                    fset.append(pai)
                    break
            upgraded = False
            for m_entry in melds_detail[actor]:
                if m_entry["type"] == "pon" and m_entry["tiles"] and m_entry["tiles"][0].rstrip("r") == base:
                    m_entry["type"] = "kakan"
                    m_entry["tiles"] = list(m_entry["tiles"]) + [pai]
                    upgraded = True
                    break
            if not upgraded:
                melds_detail[actor].append(
                    {"type": "kakan", "tiles": consumed + [pai], "called": pai, "from_rel": None}
                )
            tehai_counts[actor] = max(0, tehai_counts[actor] - 1)
            has_tsumo[actor] = False
            last_tsumo[actor] = None
        elif kind == "reach":
            actor = int(ev["actor"])
            riichi_declared[actor] = True
            pending_riichi_discard[actor] = True
        elif kind == "reach_accepted":
            actor = int(ev["actor"])
            riichi_accepted[actor] = True
            scores[actor] -= 1000
            kyotaku += 1
        elif kind == "dora":
            marker = ev.get("dora_marker")
            if marker:
                dora_indicators.append(str(marker))
        elif kind in ("hora", "ryukyoku"):
            deltas = ev.get("deltas")
            if isinstance(deltas, list) and len(deltas) == 4:
                for p in range(4):
                    scores[p] += int(deltas[p])
            if kind == "hora":
                if isinstance(ev.get("actor"), int):
                    ryukyoku_revealed_pids.add(int(ev["actor"]))
            elif kind == "ryukyoku":
                if isinstance(ev.get("actor"), int):
                    ryukyoku_revealed_pids = {int(ev["actor"])}
                elif (
                    prev_kind == "tsumo"
                    and last_tsumo_actor is not None
                    and all(not fuuros[p] and not ankans[p] for p in range(4))
                    and not any(riichi_accepted)
                    and all(int(d) == 0 for d in (deltas or [0, 0, 0, 0]))
                ):
                    ryukyoku_revealed_pids = {last_tsumo_actor}
                else:
                    ryukyoku_revealed_pids = {
                        pid
                        for pid in range(4)
                        if states[pid] is not None and int(states[pid].shanten) == 0
                    }
        elif kind == "end_kyoku":
            ended_round = True
            try:
                settlement_payload = settlement_mod.analyze_kyoku(cur_kyoku_events)
                settlement_payload["id"] = f"replay:{cur_kyoku_idx}"
            except Exception:
                settlement_payload = None
            if settlement_payload is not None and not ryukyoku_revealed_pids:
                if settlement_payload.get("kind") == "ryukyoku":
                    ryukyoku_revealed_pids = {
                        int(entry["player_id"])
                        for entry in settlement_payload.get("ryukyoku_hands") or []
                        if isinstance(entry.get("player_id"), int)
                    }
                elif settlement_payload.get("kind") == "hora":
                    ryukyoku_revealed_pids = {
                        int(win["actor"])
                        for win in settlement_payload.get("wins") or []
                        if isinstance(win.get("actor"), int)
                    }
            kyokus.append(
                {
                    "index": cur_kyoku_idx,
                    "label": round_label(bakaze, kyoku_1, honba),
                    "start_step": cur_start_step,
                    "end_step": len(frames),
                    "step_count": len(frames) - cur_start_step + 1,
                    "scores": list(scores),
                    "opening_hand_scores": list(cur_opening_scores),
                }
            )

        if kind in FRAME_EVENTS:
            frames.append(_snapshot(ended_round, settlement_payload, ev))
        if kind != "dora":
            prev_kind = kind

    return frames, kyokus
