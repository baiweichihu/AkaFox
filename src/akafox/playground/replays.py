"""Replay storage, MJAI import validation, frame reconstruction, and AI review scoring."""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

import libriichi
import numpy as np
import torch

from ..features import OBS_VERSION
from . import settlement as settlement_mod
from .advisor import (
    ACTION_SPACE,
    AKA_TILE_NAMES,
    TILE_NAMES,
    _softmax,
    action_kind,
    action_label,
)

_TILE_34: dict[str, int] = {name: idx for idx, name in enumerate(TILE_NAMES)}
_TILE_34.update({"5mr": 4, "5pr": 13, "5sr": 22})
_AKA_MAP: dict[str, int] = {"5mr": 34, "5pr": 35, "5sr": 36}
_AKA_SUIT: dict[str, int] = {"5mr": 0, "5pr": 1, "5sr": 2}
_WINDS_ASCII = ("E", "S", "W", "N")
_WINDS_CN = ("東", "南", "西", "北")
_FRAME_EVENTS = frozenset(
    {
        "start_kyoku",
        "tsumo",
        "dahai",
        "chi",
        "pon",
        "daiminkan",
        "ankan",
        "kakan",
        "reach",
        "reach_accepted",
        "dora",
        "hora",
        "ryukyoku",
        "end_kyoku",
    }
)


class ReplayError(RuntimeError):
    """Raised when a replay cannot be loaded, validated, or analyzed."""


def _compute_ranks(scores: list[int]) -> list[int]:
    order = sorted(range(4), key=lambda pid: (-int(scores[pid]), pid))
    ranks = [1, 2, 3, 4]
    for rank, pid in enumerate(order, start=1):
        ranks[pid] = rank
    return ranks


def _round_label(bakaze: str, kyoku_1based: int, honba: int) -> str:
    wind = "南" if bakaze == "S" else "西" if bakaze == "W" else "東"
    return f"{wind}{((kyoku_1based - 1) % 4) + 1}局 {honba}本場"


def _board_kyoku_0based(bakaze: str, kyoku_1based: int) -> int:
    offset = 4 if bakaze == "S" else 8 if bakaze == "W" else 0
    return offset + ((kyoku_1based - 1) % 4)


def _tile_sort_key(tile: str) -> tuple[int, int]:
    base = tile.rstrip("r")
    return (_TILE_34.get(base, 99), 0 if tile.endswith("r") else 1)


def _chi_action_index(pai: str, consumed: list[str]) -> int:
    triple = sorted([pai, *consumed], key=_tile_sort_key)
    try:
        pos = next(i for i, t in enumerate(triple) if t == pai)
    except StopIteration:
        return 38
    return 38 + min(2, pos)


def _map_mjai_to_action(event: dict[str, Any], mask: list[bool]) -> int | None:
    kind = event.get("type")
    if kind == "dahai":
        pai = str(event.get("pai", ""))
        aka_idx = _AKA_MAP.get(pai)
        if aka_idx is not None and mask[aka_idx]:
            return aka_idx
        base_idx = _TILE_34.get(pai)
        if base_idx is not None and mask[base_idx]:
            return base_idx
        return None
    if kind == "reach":
        return 37 if mask[37] else None
    if kind == "chi":
        pai = str(event.get("pai", ""))
        consumed = [str(t) for t in event.get("consumed") or []]
        idx = _chi_action_index(pai, consumed)
        return idx if mask[idx] else None
    if kind == "pon":
        return 41 if mask[41] else None
    if kind in ("daiminkan", "ankan", "kakan"):
        return 42 if mask[42] else None
    if kind == "hora":
        return 43 if mask[43] else None
    if kind == "ryukyoku":
        return 44 if mask[44] else None
    if kind == "none":
        return 45 if mask[45] else None
    return None


def _parse_raw_events(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        raise ReplayError("导入内容为空")
    events: Any
    if text.startswith("["):
        try:
            events = json.loads(text)
        except ValueError as exc:
            raise ReplayError(f"JSON 格式错误：{exc}") from exc
        if not isinstance(events, list):
            raise ReplayError("牌谱 JSON 顶层必须是事件数组")
    else:
        events = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except ValueError as exc:
                raise ReplayError(f"第 {lineno} 行 JSONL 解析失败：{exc}") from exc
            events.append(item)
    if not events:
        raise ReplayError("牌谱不包含任何事件")
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict) or not isinstance(ev.get("type"), str):
            raise ReplayError(f"第 {idx + 1} 条事件格式无效（缺少字符串 type）")
    return events


def validate_mjai_events(raw_text: str) -> dict[str, Any]:
    """Validates MJAI completeness and engine rules, returning preview + normalized events."""
    events = _parse_raw_events(raw_text)

    in_kyoku = False
    round_has_terminal = False
    seen_end_game = False
    kyoku_count = 0
    has_south = False
    has_all_hands = True
    seat_names = ["东家", "南家", "西家", "北家"]
    end_game_scores: list[int] | None = None
    last_start: dict[str, Any] | None = None
    last_kyoku_events: list[dict[str, Any]] = []
    cur_kyoku_events: list[dict[str, Any]] = []

    ps: Any = None
    for idx, ev in enumerate(events):
        kind = ev["type"]
        if seen_end_game:
            raise ReplayError("end_game 之后存在多余事件，牌谱格式异常")

        if kind == "start_game":
            if in_kyoku:
                raise ReplayError("start_game 不能出现在未结束的小局内部")
            names = ev.get("names")
            if isinstance(names, list) and len(names) == 4 and all(isinstance(n, str) for n in names):
                seat_names = [n.strip() or f"P{i}" for i, n in enumerate(names)]
            continue

        if kind == "end_game":
            if in_kyoku:
                raise ReplayError("牌谱不完整：最后小局未正常结束就出现了 end_game")
            scores = ev.get("scores")
            if isinstance(scores, list) and len(scores) == 4:
                end_game_scores = [int(s) for s in scores]
            seen_end_game = True
            continue

        if kind == "start_kyoku":
            if in_kyoku:
                raise ReplayError(f"第 {kyoku_count} 小局缺少 end_kyoku 就开始了下一局")
            tehais = ev.get("tehais")
            scores = ev.get("scores")
            if not isinstance(tehais, list) or len(tehais) != 4:
                raise ReplayError(f"第 {kyoku_count + 1} 小局缺少 4 家配牌 tehais")
            if not isinstance(scores, list) or len(scores) != 4:
                raise ReplayError(f"第 {kyoku_count + 1} 小局缺少 4 家初始分数 scores")
            for hand in tehais:
                if not isinstance(hand, list) or len(hand) != 13:
                    raise ReplayError(f"第 {kyoku_count + 1} 小局配牌张数不为 13")
                if any(str(t) == "?" for t in hand):
                    has_all_hands = False
            kyoku_count += 1
            in_kyoku = True
            round_has_terminal = False
            last_start = ev
            cur_kyoku_events = [ev]
            if ev.get("bakaze") in ("S", "W"):
                has_south = True
            ps = libriichi.state.PlayerState(0)
            try:
                ps.update(json.dumps(ev))
            except Exception as exc:
                raise ReplayError(f"牌谱校验失败（第 {kyoku_count} 小局开局）：{exc}") from exc
            continue

        if not in_kyoku or ps is None:
            raise ReplayError(f"事件 {kind}（第 {idx + 1} 条）出现在 start_kyoku 之外")

        cur_kyoku_events.append(ev)
        if kind in ("hora", "ryukyoku"):
            round_has_terminal = True
        try:
            ps.update(json.dumps(ev))
        except Exception as exc:
            raise ReplayError(f"牌谱校验失败（第 {kyoku_count} 小局 {kind}）：{exc}") from exc

        if kind == "end_kyoku":
            if not round_has_terminal:
                raise ReplayError(f"第 {kyoku_count} 小局缺少和了或流局结算事件")
            in_kyoku = False
            last_kyoku_events = list(cur_kyoku_events)

    if kyoku_count == 0:
        raise ReplayError("牌谱中未找到任何小局（缺少 start_kyoku）")
    if in_kyoku:
        raise ReplayError(f"牌谱不完整：第 {kyoku_count} 小局缺少 end_kyoku，可能对局尚未结束")

    if end_game_scores is not None:
        final_scores = end_game_scores
    elif last_kyoku_events:
        settled = settlement_mod.analyze_kyoku(last_kyoku_events)
        final_scores = [int(v) for v in settled["scores_after"]]
    elif last_start is not None:
        final_scores = [int(v) for v in last_start["scores"]]
    else:
        final_scores = [25000, 25000, 25000, 25000]

    ranks = _compute_ranks(final_scores)
    length = 8 if (has_south or kyoku_count > 4) else 4
    date_tag = datetime.now().strftime("%Y-%m-%d %H:%M")
    return {
        "valid": True,
        "preview": {
            "kyoku_count": kyoku_count,
            "has_all_hands": has_all_hands,
            "scores": final_scores,
            "ranks": ranks,
            "length": length,
            "seat_names": seat_names,
            "default_title": f"导入牌谱 · {date_tag}",
        },
        "events": events,
    }


def _dora_next(indicator: str) -> str:
    base = indicator.rstrip("r")
    if base in ("E", "S", "W", "N"):
        order = ("E", "S", "W", "N")
        return order[(order.index(base) + 1) % 4]
    if base in ("P", "F", "C"):
        order = ("P", "F", "C")
        return order[(order.index(base) + 1) % 3]
    num = int(base[0])
    suit = base[1]
    return f"{1 if num == 9 else num + 1}{suit}"


def _build_replay_frames(events: list[dict[str, Any]], viewer: int = 0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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
    # Per-round mutable state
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

    def _update_states(ev_json: str) -> None:
        for pid in range(4):
            if has_all_hands or pid == viewer:
                try:
                    states[pid].update(ev_json)
                except Exception:
                    pass

    def _snapshot(ended_round: bool, settlement: dict[str, Any] | None, ev: dict[str, Any]) -> dict[str, Any]:
        viewer_ps = states[viewer]
        dora_set = {_dora_next(d).rstrip("r") for d in dora_indicators}

        players_view: list[dict[str, Any]] = []
        for pid in range(4):
            # Mark is_dora accurately with current dora indicators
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
            "kyoku": _board_kyoku_0based(bakaze, kyoku_1),
            "honba": honba,
            "kyotaku": kyotaku,
            "bakaze": bakaze,
            "jikaze": _WINDS_ASCII[(viewer - oya) % 4],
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
            "kyoku_label": _round_label(bakaze, kyoku_1, honba),
            "actor": int(actor) if isinstance(actor, int) else None,
            "event": ev,
            "board": board,
            "settlement": settlement,
        }

    for idx, ev in enumerate(events):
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
                    "label": _round_label(bakaze, kyoku_1, honba),
                    "start_step": cur_start_step,
                    "end_step": len(frames),
                    "step_count": len(frames) - cur_start_step + 1,
                    "scores": list(scores),
                }
            )

        if kind in _FRAME_EVENTS:
            frames.append(_snapshot(ended_round, settlement_payload, ev))
        if kind != "dora":
            prev_kind = kind

    return frames, kyokus


class _ReplayTableProxy:
    """Minimal table proxy allowing `HeuristicEngine.evaluate(table, pid)` inside replay analysis."""

    def __init__(self, ps: Any, snapshot_dict: dict[str, Any]) -> None:
        self._ps = ps
        self._snap_json = json.dumps(snapshot_dict)

    def player_state(self, player_id: int) -> Any:
        return self._ps

    def snapshot(self, reveal_hidden: bool = False, viewer: int = 0) -> str:
        return self._snap_json


def _eval_batch(engine: Any, spec: Any, items: list[tuple[np.ndarray, np.ndarray, Any]]) -> list[tuple[np.ndarray, dict[str, Any] | None]]:
    if not items:
        return []
    results: list[tuple[np.ndarray, dict[str, Any] | None]] = []

    if spec.kind == "heuristic":
        for _, _, proxy in items:
            probs, _ = engine.evaluate(proxy, proxy._ps.player_id)
            results.append((np.asarray(probs, dtype=np.float32), None))
        return results

    batch_size = 64
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        obs_list = [np.asarray(o, dtype=np.float32) for o, _, _ in chunk]
        mask_list = [np.asarray(m, dtype=bool) for _, m, _ in chunk]

        if spec.is_akafox:
            device = getattr(engine, "device", torch.device("cpu"))
            obs_t = torch.from_numpy(np.stack(obs_list, axis=0)).to(device)
            mask_t = torch.from_numpy(np.stack(mask_list, axis=0)).to(device)
            with torch.inference_mode():
                out = engine.model(obs_t, mask_t, return_belief=True, return_value=False)
                logits_np = out["logits"].float().cpu().numpy()
                tenpai_np = torch.sigmoid(out["tenpai_logits"].float()).cpu().numpy()
                waits_np = torch.sigmoid(out["waits_logits"].float()).cpu().numpy()
            for idx in range(len(chunk)):
                probs = _softmax(logits_np[idx])
                belief = {
                    "tenpai": [round(float(p), 4) for p in tenpai_np[idx]],
                    "waits": [[round(float(p), 4) for p in row] for row in waits_np[idx]],
                }
                results.append((probs, belief))
        else:
            _, q_values, _, _ = engine.react_batch(obs_list, mask_list, None)
            q_arr = np.asarray(q_values, dtype=np.float32)
            for idx in range(len(chunk)):
                results.append((_softmax(q_arr[idx]), None))
    return results


def _grade_for_rating(rating: float) -> str:
    if rating >= 90.0:
        return "S"
    if rating >= 80.0:
        return "A"
    if rating >= 70.0:
        return "B"
    if rating >= 60.0:
        return "C"
    if rating >= 50.0:
        return "D"
    return "F"


def _build_kyoku_ratings(
    decisions: list[dict[str, Any]],
    kyokus: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    by_kyoku: dict[int, list[dict[str, Any]]] = {}
    for dec in decisions:
        k_idx = int(dec.get("kyoku_index", 0))
        by_kyoku.setdefault(k_idx, []).append(dec)

    entries_meta: list[dict[str, Any]] = []
    if kyokus:
        for k in kyokus:
            entries_meta.append(
                {
                    "index": int(k["index"]),
                    "label": str(k["label"]),
                    "start_step": int(k["start_step"]),
                }
            )
    else:
        for k_idx in sorted(by_kyoku):
            first = by_kyoku[k_idx][0]
            entries_meta.append(
                {
                    "index": k_idx,
                    "label": str(first.get("kyoku_label") or f"第{k_idx + 1}局"),
                    "start_step": int(first.get("frame_step", 0)),
                }
            )

    ratings: list[dict[str, Any]] = []
    for meta in entries_meta:
        k_idx = meta["index"]
        k_decs = by_kyoku.get(k_idx, [])
        total = len(k_decs)
        match_c = sum(1 for d in k_decs if d.get("severity") == "match")
        blunder_c = sum(1 for d in k_decs if d.get("severity") == "blunder")
        questionable_c = sum(1 for d in k_decs if d.get("severity") == "questionable")
        if total > 0:
            ratios = [min(1.0, max(0.0, float(d.get("ratio", 0.0)))) for d in k_decs]
            k_rating = round(100.0 * sum(r ** 0.5 for r in ratios) / total, 1)
            k_match_rate = round(match_c / total, 4)
        else:
            k_rating = 100.0
            k_match_rate = 1.0
        ratings.append(
            {
                "kyoku_index": k_idx,
                "kyoku_label": meta["label"],
                "start_step": meta["start_step"],
                "total_decisions": total,
                "match_count": match_c,
                "match_rate": k_match_rate,
                "blunder_count": blunder_c,
                "questionable_count": questionable_c,
                "rating": k_rating,
                "grade": _grade_for_rating(k_rating),
            }
        )
    return ratings


class ReplayStore:
    """Manages saved replays on disk and cached frame/analysis results."""

    def __init__(self, root: str | Path = "runs/replays", max_cached_frames: int = 8) -> None:
        self.root = Path(root)
        self.max_cached_frames = max_cached_frames
        self._frame_cache: OrderedDict[tuple[str, int], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = OrderedDict()

    def _path(self, replay_id: str) -> Path:
        safe = "".join(ch for ch in replay_id if ch.isalnum() or ch in ("_", "-"))
        if safe != replay_id or not safe:
            raise ReplayError("无效的牌谱 ID")
        return self.root / f"{safe}.json"

    def _read_raw(self, replay_id: str) -> dict[str, Any]:
        path = self._path(replay_id)
        if not path.exists():
            raise ReplayError(f"找不到牌谱：{replay_id}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ReplayError(f"读取牌谱失败：{exc}") from exc

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(data["id"])
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        analyses = data.get("analyses") or {}
        analyses_summary = {
            key: {
                "model_id": rep["model_id"],
                "model_label": rep["model_label"],
                "target_seat": rep["target_seat"],
                "rating": rep["rating"],
                "grade": _grade_for_rating(float(rep.get("rating", 0.0))),
                "match_rate": rep["match_rate"],
                "blunder_count": rep["blunder_count"],
                "questionable_count": rep["questionable_count"],
                "total_decisions": rep["total_decisions"],
            }
            for key, rep in analyses.items()
        }
        return {
            "id": data["id"],
            "title": data["title"],
            "notes": data.get("notes", ""),
            "source": data.get("source", "playground"),
            "created_at": data["created_at"],
            "length": int(data.get("length", 8)),
            "rule_set_label": data.get("rule_set_label", "天凤原生规则"),
            "seed": data.get("seed"),
            "seats": data["seats"],
            "human_seat": data.get("human_seat"),
            "scores": data["scores"],
            "ranks": data["ranks"],
            "kyoku_count": int(data.get("kyoku_count", 1)),
            "has_all_hands": bool(data.get("has_all_hands", True)),
            "favorite": bool(data.get("favorite", False)),
            "analyses_summary": analyses_summary,
        }

    def list_replays(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        items: list[dict[str, Any]] = []
        for path in self.root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(self._summary(data))
            except Exception:
                continue
        items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return items

    def human_stats(self) -> dict[str, Any]:
        """Aggregates stats strictly over completed local Playground games' human seats."""
        games = 0
        kyokus = 0
        rank_counts = [0, 0, 0, 0]
        rank_sum = 0
        win_count = 0
        ron_count = 0
        tsumo_count = 0
        deal_in_count = 0
        open_meld_count = 0
        riichi_count = 0
        dama_win_count = 0
        analyzed_replays = 0
        analyzed_decisions = 0
        weighted_rating_sum = 0.0
        recent_games: list[dict[str, Any]] = []
        best_win: dict[str, Any] | None = None

        def _win_tier(points: int, is_dealer: bool) -> str | None:
            # Standard Riichi limit-hand thresholds (excluding honba/riichi sticks roughly).
            base = points / (1.5 if is_dealer else 1.0)
            if base >= 32000:
                return "役满"
            if base >= 24000:
                return "三倍满"
            if base >= 16000:
                return "倍满"
            if base >= 12000:
                return "跳满"
            if base >= 8000:
                return "满贯"
            return None

        if self.root.exists():
            replay_paths = sorted(self.root.glob("*.json"))
            for path in replay_paths:
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if data.get("source", "playground") != "playground":
                    continue
                seats = data.get("seats") or []
                human_seats = [
                    int(s["player_id"])
                    for s in seats
                    if isinstance(s, dict)
                    and s.get("kind") == "human"
                    and isinstance(s.get("player_id"), int)
                    and 0 <= int(s["player_id"]) < 4
                ]
                if not human_seats:
                    continue
                pid = human_seats[0]
                ranks = data.get("ranks") or []
                scores = data.get("scores") or []
                game_rank: int | None = None
                if len(ranks) == 4:
                    r = int(ranks[pid])
                    if 1 <= r <= 4:
                        rank_counts[r - 1] += 1
                        rank_sum += r
                        game_rank = r
                games += 1
                created_at = str(data.get("created_at", ""))
                game_title = str(data.get("title", ""))
                if game_rank is not None:
                    recent_games.append({
                        "rank": game_rank,
                        "score": int(scores[pid]) if len(scores) == 4 else 0,
                        "title": game_title,
                        "created_at": created_at,
                    })

                # Parse events per kyoku for this human seat.
                events = data.get("events") or []
                in_kyoku = False
                k_open = False
                k_riichi = False
                k_oya = 0
                k_bakaze = "E"
                k_kyoku = 1
                k_hand: list[str] = []
                k_melds: list[dict[str, Any]] = []
                k_last_tsumo: str | None = None
                k_last_dahai: str | None = None
                for ev in events:
                    kind = ev.get("type")
                    if kind == "start_kyoku":
                        in_kyoku = True
                        k_open = False
                        k_riichi = False
                        k_oya = int(ev.get("oya", 0))
                        k_bakaze = str(ev.get("bakaze", "E"))
                        k_kyoku = int(ev.get("kyoku", 1))
                        tehais = ev.get("tehais") or []
                        k_hand = list(tehais[pid]) if isinstance(tehais, list) and pid < len(tehais) else []
                        k_melds = []
                        k_last_tsumo = None
                        k_last_dahai = None
                        kyokus += 1
                        continue
                    if not in_kyoku:
                        continue
                    actor = ev.get("actor")
                    if kind == "tsumo" and actor == pid:
                        pai = ev.get("pai")
                        if isinstance(pai, str) and pai != "?":
                            k_hand.append(pai)
                            k_last_tsumo = pai
                    elif kind == "dahai":
                        pai = ev.get("pai")
                        if isinstance(pai, str):
                            k_last_dahai = pai
                            if actor == pid and pai in k_hand:
                                k_hand.remove(pai)
                    elif kind in ("chi", "pon", "daiminkan") and actor == pid:
                        k_open = True
                        consumed = list(ev.get("consumed") or [])
                        pai = str(ev.get("pai") or "")
                        for c in consumed:
                            if c in k_hand:
                                k_hand.remove(c)
                        target_who = ev.get("target")
                        m_type = "minkan" if kind == "daiminkan" else kind
                        tiles = sorted(consumed + ([pai] if pai else [])) if kind != "chi" else ([pai] + consumed if pai else consumed)
                        k_melds.append({
                            "type": m_type,
                            "tiles": tiles,
                            "called_tile": pai or None,
                            "from_who": int(target_who) if isinstance(target_who, int) else None,
                        })
                    elif kind == "ankan" and actor == pid:
                        consumed = list(ev.get("consumed") or [])
                        for c in consumed:
                            if c in k_hand:
                                k_hand.remove(c)
                        k_melds.append({
                            "type": "ankan",
                            "tiles": consumed,
                            "called_tile": None,
                            "from_who": None,
                        })
                    elif kind == "kakan" and actor == pid:
                        k_open = True
                        pai = str(ev.get("pai") or "")
                        if pai in k_hand:
                            k_hand.remove(pai)
                        base = pai[:-1] if pai.endswith("r") else pai
                        for m in k_melds:
                            if m.get("type") == "pon":
                                m_base = (m.get("tiles") or [""])[0]
                                m_base = m_base[:-1] if m_base.endswith("r") else m_base
                                if m_base == base:
                                    m["type"] = "kakan"
                                    m["tiles"] = list(m.get("tiles") or []) + [pai]
                                    break
                    elif kind == "reach_accepted" and actor == pid:
                        k_riichi = True
                    elif kind == "hora":
                        target = ev.get("target")
                        if actor == pid:
                            win_count += 1
                            is_tsumo = target == pid
                            if is_tsumo:
                                tsumo_count += 1
                            else:
                                ron_count += 1
                            if not k_open and not k_riichi:
                                dama_win_count += 1
                            deltas = ev.get("deltas") or []
                            if isinstance(deltas, list) and len(deltas) == 4:
                                pts = int(deltas[pid])
                                if best_win is None or pts > best_win["points"]:
                                    is_dealer = pid == k_oya
                                    win_tile = k_last_tsumo if is_tsumo else k_last_dahai
                                    closed = list(k_hand)
                                    if is_tsumo and win_tile and win_tile in closed:
                                        closed.remove(win_tile)
                                    # Keep red fives grouped with 5 in standard tile order.
                                    _suit_ord = {"m": 0, "p": 1, "s": 2, "E": 3, "S": 4, "W": 5, "N": 6, "P": 7, "F": 8, "C": 9}
                                    def _tkey(t: str) -> tuple[int, int, int]:
                                        if t in _suit_ord:
                                            return (_suit_ord[t], 0, 0)
                                        if len(t) >= 2 and t[0].isdigit():
                                            return (_suit_ord.get(t[1], 99), int(t[0]), 0 if t.endswith("r") else 1)
                                        return (99, 0, 0)
                                    closed.sort(key=_tkey)
                                    best_win = {
                                        "replay_id": str(data.get("id") or path.stem),
                                        "points": pts,
                                        "is_tsumo": is_tsumo,
                                        "is_dealer": is_dealer,
                                        "tier": _win_tier(pts, is_dealer),
                                        "bakaze": k_bakaze,
                                        "kyoku": k_kyoku,
                                        "title": game_title,
                                        "created_at": created_at,
                                        "hand": closed,
                                        "win_tile": win_tile,
                                        "melds": [dict(m, tiles=list(m["tiles"])) for m in k_melds],
                                    }
                        elif target == pid and target != actor:
                            deal_in_count += 1
                    elif kind == "end_kyoku":
                        if k_open:
                            open_meld_count += 1
                        if k_riichi:
                            riichi_count += 1
                        in_kyoku = False

                # Weighted average over already-analyzed reports for this human seat.
                analyses = data.get("analyses") or {}
                matching = [
                    rep
                    for rep in analyses.values()
                    if isinstance(rep, dict)
                    and int(rep.get("target_seat", -1)) == pid
                    and int(rep.get("total_decisions", 0)) > 0
                ]
                if matching:
                    # Pick the latest / largest report if multiple examiner models exist.
                    rep = matching[-1]
                    dec_n = int(rep["total_decisions"])
                    analyzed_replays += 1
                    analyzed_decisions += dec_n
                    weighted_rating_sum += float(rep.get("rating", 0.0)) * dec_n

        recent_games.sort(key=lambda g: g["created_at"])
        recent_ranks = recent_games[-10:]

        def _rate(num: int, den: int) -> float:
            return round(num / den, 4) if den > 0 else 0.0

        rating = round(weighted_rating_sum / analyzed_decisions, 1) if analyzed_decisions > 0 else None
        grade = _grade_for_rating(rating) if rating is not None else None
        return {
            "games": games,
            "kyokus": kyokus,
            "rank_counts": rank_counts,
            "rank_rates": [_rate(c, games) for c in rank_counts],
            "avg_rank": round(rank_sum / games, 2) if games > 0 else None,
            "win_count": win_count,
            "win_rate": _rate(win_count, kyokus),
            "ron_count": ron_count,
            "ron_rate": _rate(ron_count, kyokus),
            "tsumo_count": tsumo_count,
            "tsumo_rate": _rate(tsumo_count, kyokus),
            "deal_in_count": deal_in_count,
            "deal_in_rate": _rate(deal_in_count, kyokus),
            "open_meld_count": open_meld_count,
            "call_rate": _rate(open_meld_count, kyokus),
            "riichi_count": riichi_count,
            "riichi_rate": _rate(riichi_count, kyokus),
            "dama_win_count": dama_win_count,
            "dama_rate": _rate(dama_win_count, win_count),
            "rating": rating,
            "grade": grade,
            "analyzed_replays": analyzed_replays,
            "analyzed_decisions": analyzed_decisions,
            "recent_ranks": recent_ranks,
            "best_win": best_win,
        }

    def get_replay(self, replay_id: str) -> dict[str, Any]:
        return self._read_raw(replay_id)

    def update_replay_meta(
        self,
        replay_id: str,
        *,
        title: str | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any]:
        data = self._read_raw(replay_id)
        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ReplayError("名称不能为空")
            data["title"] = cleaned[:80]
        if favorite is not None:
            data["favorite"] = bool(favorite)
        self._write_raw(data)
        return self._summary(data)

    def delete_replay(self, replay_id: str) -> None:
        path = self._path(replay_id)
        if not path.exists():
            raise ReplayError(f"找不到牌谱：{replay_id}")
        path.unlink()
        for key in [k for k in self._frame_cache if k[0] == replay_id]:
            self._frame_cache.pop(key, None)

    def save_from_session(self, session: Any, partial: bool = False) -> dict[str, Any] | None:
        """Saves a completed Playground match, or completed full kyokus when exiting mid-game."""
        if getattr(session, "_replay_saved", False):
            return None
        if not partial and (not session.ended or session.pending_settlement is not None):
            return None

        events = json.loads(session.table.export_mjai_log())
        if partial and not session.ended:
            last_end = -1
            for idx, ev in enumerate(events):
                if ev.get("type") == "end_kyoku":
                    last_end = idx
            if last_end < 0:
                return None
            events = events[: last_end + 1]
            # Append a synthetic end_game event so replay loaders treat the truncated log cleanly.
            if not events or events[-1].get("type") != "end_game":
                events.append({"type": "end_game"})

        kyoku_count = sum(1 for ev in events if ev.get("type") == "start_kyoku")
        if kyoku_count <= 0:
            return None

        final = session.final_result() or {}
        raw_scores = final.get("scores")
        if raw_scores is None:
            if session.pending_settlement and isinstance(session.pending_settlement.get("scores_after"), list):
                raw_scores = session.pending_settlement["scores_after"]
            else:
                raw_scores = session.table.scores
        scores = [int(s) for s in raw_scores]
        ranks = _compute_ranks(scores)
        viewer = session.viewer
        now = datetime.now()
        replay_id = f"rep_{uuid.uuid4().hex[:12]}"
        record = {
            "id": replay_id,
            "title": replay_id,
            "notes": "中途退出（保留已完结小局）" if (partial and not session.ended) else "",
            "source": "playground",
            "created_at": now.isoformat(timespec="seconds"),
            "length": int(session.length),
            "rule_set_label": final.get("rule_set_label", "天凤原生规则"),
            "seed": list(session.seed) if session.seed else None,
            "seats": [seat.to_dict(i) for i, seat in enumerate(session.seats)],
            "human_seat": session.human_seat,
            "scores": scores,
            "ranks": ranks,
            "kyoku_count": kyoku_count,
            "has_all_hands": True,
            "events": events,
            "analyses": {},
        }
        self._write_raw(record)
        session._replay_saved = True
        return self._summary(record)

    def validate_import(self, raw_text: str) -> dict[str, Any]:
        return validate_mjai_events(raw_text)

    def save_import(
        self,
        raw_text: str,
        title: str,
        notes: str = "",
        seat_names: list[str] | None = None,
        length: int | None = None,
        human_seat: int | None = 0,
    ) -> dict[str, Any]:
        validated = validate_mjai_events(raw_text)
        preview = validated["preview"]
        names = seat_names if seat_names and len(seat_names) == 4 else preview["seat_names"]
        seats = [
            {
                "player_id": i,
                "kind": "human" if human_seat == i else "model",
                "model_id": None,
                "label": str(names[i]).strip() or f"P{i}",
            }
            for i in range(4)
        ]
        replay_id = f"rep_{uuid.uuid4().hex[:12]}"
        record = {
            "id": replay_id,
            "title": title.strip() or preview["default_title"],
            "notes": notes.strip(),
            "source": "imported",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "length": int(length if length in (4, 8) else preview["length"]),
            "rule_set_label": "天凤原生规则",
            "seed": None,
            "seats": seats,
            "human_seat": human_seat,
            "scores": preview["scores"],
            "ranks": preview["ranks"],
            "kyoku_count": preview["kyoku_count"],
            "has_all_hands": preview["has_all_hands"],
            "events": validated["events"],
            "analyses": {},
        }
        self._write_raw(record)
        return self._summary(record)

    def _get_frames(self, replay_id: str, viewer: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        data = self._read_raw(replay_id)
        key = (replay_id, viewer)
        cached = self._frame_cache.get(key)
        if cached is not None:
            self._frame_cache.move_to_end(key)
            return data, cached[0], cached[1]
        frames, kyokus = _build_replay_frames(data["events"], viewer=viewer)
        self._frame_cache[key] = (frames, kyokus)
        while len(self._frame_cache) > self.max_cached_frames:
            self._frame_cache.popitem(last=False)
        return data, frames, kyokus

    @staticmethod
    def _normalize_report(
        report: dict[str, Any],
        frames: list[dict[str, Any]],
        kyokus: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        decisions = report.get("decisions") or []
        for dec in decisions:
            if "kyoku_step" not in dec:
                f_step = int(dec.get("frame_step", 0))
                if 0 <= f_step < len(frames):
                    dec["kyoku_step"] = int(frames[f_step].get("kyoku_step", f_step))
                else:
                    dec["kyoku_step"] = f_step
        report["grade"] = _grade_for_rating(float(report.get("rating", 0.0)))
        report["kyoku_ratings"] = _build_kyoku_ratings(decisions, kyokus)
        report["key_moments"] = sorted(
            (d for d in decisions if d.get("severity") == "blunder"),
            key=lambda d: int(d.get("frame_step", 0)),
        )
        return report

    def get_detail(self, replay_id: str) -> dict[str, Any]:
        data, frames, kyokus = self._get_frames(replay_id, 0)
        summary = self._summary(data)
        summary["kyokus"] = kyokus
        summary["total_steps"] = len(frames)
        raw_analyses = data.get("analyses") or {}
        summary["analyses"] = {
            k: self._normalize_report(dict(v), frames, kyokus) for k, v in raw_analyses.items()
        }
        scores = [int(s) for s in data.get("scores") or [25000] * 4]
        start_pts = 25000
        seats = data.get("seats") or [{"player_id": i, "label": f"P{i}"} for i in range(4)]
        order = sorted(range(4), key=lambda pid: (-scores[pid], pid))
        summary["final_result"] = {
            "rule_set": "tenhou",
            "rule_set_label": data.get("rule_set_label", "天凤原生规则"),
            "length": int(data.get("length", 8)),
            "starting_points": start_pts,
            "scores": scores,
            "ranking": [
                {
                    "rank": rank,
                    "player_id": pid,
                    "label": (seats[pid].get("label") if pid < len(seats) else None) or f"P{pid}",
                    "score": scores[pid],
                    "delta": scores[pid] - start_pts,
                }
                for rank, pid in enumerate(order, start=1)
            ],
        }
        return summary

    def get_frame(self, replay_id: str, step: int = 0, viewer: int = 0) -> dict[str, Any]:
        if not 0 <= viewer < 4:
            raise ReplayError("viewer 必须在 0..3 之间")
        _, frames, kyokus = self._get_frames(replay_id, viewer)
        if not frames:
            raise ReplayError("牌谱没有可回放的局面帧")
        idx = max(0, min(int(step), len(frames) - 1))
        frame = dict(frames[idx])
        frame["total_steps"] = len(frames)
        k_idx = frame.get("kyoku_index", 0)
        frame["kyoku_total_steps"] = (
            kyokus[k_idx]["step_count"] if 0 <= k_idx < len(kyokus) else len(frames)
        )
        return frame

    def analyze_replay(
        self,
        replay_id: str,
        model_id: str,
        target_seat: int,
        registry: Any,
        force: bool = False,
    ) -> dict[str, Any]:
        if not 0 <= target_seat < 4:
            raise ReplayError("target_seat 必须在 0..3 之间")
        data, frames, kyokus = self._get_frames(replay_id, target_seat)
        key = f"{model_id}:{target_seat}"
        analyses = data.setdefault("analyses", {})
        if not force and key in analyses:
            return self._normalize_report(dict(analyses[key]), frames, kyokus)

        try:
            spec = registry.resolve(model_id)
            engine = registry.load(model_id)
        except Exception as exc:
            raise ReplayError(f"无法加载考官模型 {model_id}：{exc}") from exc

        obs_ver = OBS_VERSION if spec.kind == "heuristic" else registry.obs_version(spec)
        events = data["events"]

        # Map each raw event index to its corresponding frame index (or previous frame index).
        event_to_frame: list[int] = [0] * len(events)
        f_idx = -1
        for e_idx, ev in enumerate(events):
            if ev.get("type") in _FRAME_EVENTS and f_idx + 1 < len(frames):
                f_idx += 1
            event_to_frame[e_idx] = max(0, f_idx)

        samples: list[dict[str, Any]] = []
        eval_inputs: list[tuple[np.ndarray, np.ndarray, Any]] = []
        ps: Any = None
        kyoku_idx = -1
        kyoku_label = ""
        turn_count = 0

        for idx, ev in enumerate(events):
            kind = ev.get("type")
            if kind == "start_kyoku":
                kyoku_idx += 1
                kyoku_label = _round_label(
                    str(ev.get("bakaze", "E")),
                    int(ev.get("kyoku", 1)),
                    int(ev.get("honba", 0)),
                )
                turn_count = 0
                ps = libriichi.state.PlayerState(target_seat)
                ps.update(json.dumps(ev))
                continue
            if ps is None or kind in ("start_game", "end_game"):
                continue

            ps.update(json.dumps(ev))
            if kind == "tsumo" and ev.get("actor") == target_seat:
                turn_count += 1

            if ps.last_cans.can_act:
                obs, raw_mask = ps.encode_obs(obs_ver, False)
                mask = [bool(m) for m in raw_mask]
                if sum(1 for m in mask if m) <= 1:
                    continue

                # Determine the action actually taken by target_seat in subsequent events.
                chosen_action: int | None = None
                for look_idx in range(idx + 1, len(events)):
                    nxt = events[look_idx]
                    nkind = nxt.get("type")
                    if nkind in ("end_kyoku", "start_kyoku"):
                        break
                    if nxt.get("actor") == target_seat:
                        if nkind in ("dahai", "reach", "chi", "pon", "daiminkan", "ankan", "kakan", "hora", "ryukyoku"):
                            chosen_action = _map_mjai_to_action(nxt, mask)
                            break
                    elif nkind in ("tsumo", "chi", "pon", "daiminkan", "hora", "ryukyoku"):
                        # Response window passed without target_seat acting.
                        chosen_action = 45 if mask[45] else None
                        break

                if chosen_action is None or not mask[chosen_action]:
                    continue

                f_step = event_to_frame[idx]
                proxy = _ReplayTableProxy(ps, frames[f_step]["board"]) if spec.kind == "heuristic" else None
                eval_inputs.append((np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=bool), proxy))
                samples.append(
                    {
                        "frame_step": f_step,
                        "kyoku_index": kyoku_idx,
                        "kyoku_label": kyoku_label,
                        "turn": turn_count,
                        "chosen_action": int(chosen_action),
                        "chosen_label": action_label(int(chosen_action)),
                        "mask": mask,
                    }
                )

        evaluated = _eval_batch(engine, spec, eval_inputs)
        decisions: list[dict[str, Any]] = []
        match_count = 0
        blunder_count = 0
        questionable_count = 0
        ratios: list[float] = []

        for meta, (probs_np, belief) in zip(samples, evaluated, strict=True):
            mask_arr = np.asarray(meta["mask"], dtype=bool)
            legal = np.where(mask_arr)[0]
            top1_action = int(legal[int(np.argmax(probs_np[legal]))]) if legal.size else 0
            top1_prob = float(probs_np[top1_action])
            chosen = meta["chosen_action"]
            chosen_prob = float(probs_np[chosen])
            ratio = chosen_prob / max(top1_prob, 1e-6)
            ratios.append(min(1.0, ratio))

            if chosen == top1_action:
                severity = "match"
                match_count += 1
            elif ratio >= 0.35 or chosen_prob >= 0.15:
                severity = "good"
            elif chosen_prob < 0.05 and top1_prob >= 0.35:
                severity = "blunder"
                blunder_count += 1
            else:
                severity = "questionable"
                questionable_count += 1

            order = legal[np.argsort(probs_np[legal])[::-1]][:5]
            topk = [
                {
                    "action": int(a),
                    "kind": action_kind(int(a)),
                    "label": action_label(int(a)),
                    "p": round(float(probs_np[a]), 4),
                }
                for a in order
            ]
            decisions.append(
                {
                    "frame_step": meta["frame_step"],
                    "kyoku_index": meta["kyoku_index"],
                    "kyoku_step": frames[meta["frame_step"]]["kyoku_step"],
                    "kyoku_label": meta["kyoku_label"],
                    "turn": meta["turn"],
                    "chosen_action": chosen,
                    "chosen_label": meta["chosen_label"],
                    "chosen_prob": round(chosen_prob, 4),
                    "top1_action": top1_action,
                    "top1_label": action_label(top1_action),
                    "top1_prob": round(top1_prob, 4),
                    "ratio": round(ratio, 4),
                    "severity": severity,
                    "topk": topk,
                    "belief": belief,
                }
            )

        total = len(decisions)
        match_rate = round(match_count / total, 4) if total else 1.0
        rating = round(100.0 * sum(r ** 0.5 for r in ratios) / total, 1) if total else 100.0
        grade = _grade_for_rating(rating)
        kyoku_ratings = _build_kyoku_ratings(decisions, kyokus)
        key_moments = sorted(
            (d for d in decisions if d["severity"] == "blunder"),
            key=lambda d: d["frame_step"],
        )

        report = {
            "model_id": model_id,
            "model_label": spec.label,
            "target_seat": int(target_seat),
            "total_decisions": total,
            "match_count": match_count,
            "match_rate": match_rate,
            "blunder_count": blunder_count,
            "questionable_count": questionable_count,
            "rating": rating,
            "grade": grade,
            "kyoku_ratings": kyoku_ratings,
            "decisions": decisions,
            "key_moments": key_moments,
        }
        analyses[key] = report
        self._write_raw(data)
        return report
