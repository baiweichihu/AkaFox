"""MJAI replay parsing, validation, and shared tile/round helpers."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import libriichi

from . import settlement as settlement_mod
from .advisor import TILE_NAMES

TILE_34: dict[str, int] = {name: idx for idx, name in enumerate(TILE_NAMES)}
TILE_34.update({"5mr": 4, "5pr": 13, "5sr": 22})
AKA_MAP: dict[str, int] = {"5mr": 34, "5pr": 35, "5sr": 36}
WINDS_ASCII = ("E", "S", "W", "N")
FRAME_EVENTS = frozenset(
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


def compute_ranks(scores: list[int]) -> list[int]:
    order = sorted(range(4), key=lambda pid: (-int(scores[pid]), pid))
    ranks = [1, 2, 3, 4]
    for rank, pid in enumerate(order, start=1):
        ranks[pid] = rank
    return ranks


def round_label(bakaze: str, kyoku_1based: int, honba: int) -> str:
    wind = "南" if bakaze == "S" else "西" if bakaze == "W" else "東"
    return f"{wind}{((kyoku_1based - 1) % 4) + 1}局 {honba}本場"


def board_kyoku_0based(bakaze: str, kyoku_1based: int) -> int:
    offset = 4 if bakaze == "S" else 8 if bakaze == "W" else 0
    return offset + ((kyoku_1based - 1) % 4)


def tile_sort_key(tile: str) -> tuple[int, int]:
    base = tile.rstrip("r")
    return (TILE_34.get(base, 99), 0 if tile.endswith("r") else 1)


def chi_action_index(pai: str, consumed: list[str]) -> int:
    triple = sorted([pai, *consumed], key=tile_sort_key)
    try:
        pos = next(i for i, t in enumerate(triple) if t == pai)
    except StopIteration:
        return 38
    return 38 + min(2, pos)


def map_mjai_to_action(event: dict[str, Any], mask: list[bool]) -> int | None:
    kind = event.get("type")
    if kind == "dahai":
        pai = str(event.get("pai", ""))
        aka_idx = AKA_MAP.get(pai)
        if aka_idx is not None and mask[aka_idx]:
            return aka_idx
        base_idx = TILE_34.get(pai)
        if base_idx is not None and mask[base_idx]:
            return base_idx
        return None
    if kind == "reach":
        return 37 if mask[37] else None
    if kind == "chi":
        pai = str(event.get("pai", ""))
        consumed = [str(t) for t in event.get("consumed") or []]
        idx = chi_action_index(pai, consumed)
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


def dora_next(indicator: str) -> str:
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


def parse_raw_events(raw_text: str) -> list[dict[str, Any]]:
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
    events = parse_raw_events(raw_text)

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

    ranks = compute_ranks(final_scores)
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
