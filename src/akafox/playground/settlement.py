"""Scoring and result description for one finished kyoku.

The engine only emits raw mjai events (`hora`, `ryukyoku`, `deltas`); it does
not say which yaku were present, how many han/fu the hand is worth, or what
the winning shape looks like. This module replays the event stream of a single
kyoku, rebuilds every winner's hand and melds, and asks the `mahjong` library
for the yaku breakdown using Tenhou rules (open tanyao, aka dora, no double
yakuman, kazoe yakuman capped at single yakuman).

The engine's `deltas` remain the source of truth for score changes; the yaku
breakdown is supplementary display data and never raises into the game loop.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from mahjong.constants import EAST
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld
from mahjong.shanten import Shanten

log = logging.getLogger("akafox.playground.settlement")

_SUIT_BASE = {"m": 0, "p": 1, "s": 2}
_HONOR_34 = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
_WIND_34 = {"E": 27, "S": 28, "W": 29, "N": 30}
_RED_TILES = frozenset({"5mr", "5pr", "5sr"})
_FIVE_TYPES = frozenset({4, 13, 22})

#: Chinese names keyed by the `mahjong` library's stable yaku ids.
YAKU_CN: dict[int, str] = {
    0: "门前清自摸和",
    1: "立直",
    2: "开立直",
    3: "一发",
    4: "抢杠",
    5: "岭上开花",
    6: "海底摸月",
    7: "河底捞鱼",
    8: "两立直",
    9: "两开立直",
    10: "流局满贯",
    11: "人和",
    12: "平和",
    13: "断幺九",
    14: "一杯口",
    15: "役牌 白",
    16: "役牌 发",
    17: "役牌 中",
    18: "自风 东",
    19: "自风 南",
    20: "自风 西",
    21: "自风 北",
    22: "场风 东",
    23: "场风 南",
    24: "场风 西",
    25: "场风 北",
    26: "三色同顺",
    27: "一气通贯",
    28: "混全带幺九",
    29: "混老头",
    30: "对对和",
    31: "三暗刻",
    32: "三杠子",
    33: "三色同刻",
    34: "七对子",
    35: "小三元",
    36: "混一色",
    37: "纯全带幺九",
    38: "二杯口",
    39: "清一色",
    100: "国士无双",
    101: "九莲宝灯",
    102: "四暗刻",
    103: "大三元",
    104: "小四喜",
    105: "绿一色",
    106: "四杠子",
    107: "字一色",
    108: "清老头",
    109: "大车轮",
    110: "大七星",
    111: "大四喜",
    112: "国士无双十三面",
    113: "四暗刻单骑",
    114: "纯正九莲宝灯",
    115: "天和",
    116: "地和",
    117: "人和",
    118: "诈和",
    119: "八连庄",
    120: "宝牌",
    121: "赤宝牌",
    122: "里宝牌",
}

LEVEL_CN: dict[str, str] = {
    "": "",
    "mangan": "满贯",
    "haneman": "跳满",
    "baiman": "倍满",
    "sanbaiman": "三倍满",
    "yakuman": "役满",
    "kazoe yakuman": "累计役满",
    "2x yakuman": "两倍役满",
    "3x yakuman": "三倍役满",
    "4x yakuman": "四倍役满",
    "5x yakuman": "五倍役满",
    "6x yakuman": "六倍役满",
    "kiriage mangan": "切上满贯",
    "nagashi mangan": "流局满贯",
    "kazoe sanbaiman": "累计三倍满",
}

#: Chinese labels for `mahjong` library's `fu_details` reason keys.
FU_REASON_CN: dict[str, str] = {
    "base": "底符",
    "penchan": "边张",
    "kanchan": "嵌张",
    "valued_pair": "役牌雀头",
    "double_valued_pair": "连风雀头",
    "pair_wait": "单骑",
    "tsumo": "自摸",
    "hand_without_fu": "副露平和形",
    "closed_pon": "中张暗刻",
    "open_pon": "中张明刻",
    "closed_terminal_pon": "幺九暗刻",
    "open_terminal_pon": "幺九明刻",
    "closed_kan": "中张暗杠",
    "open_kan": "中张明杠",
    "closed_terminal_kan": "幺九暗杠",
    "open_terminal_kan": "幺九明杠",
    "menzen_ron": "门清荣和",
}

_RULES = OptionalRules(
    has_open_tanyao=True,
    has_aka_dora=True,
    has_double_yakuman=False,
    kiriage=False,
)

_CALCULATOR = HandCalculator()


def _tile34(tile: str) -> int:
    tile = str(tile)
    if tile in _HONOR_34:
        return _HONOR_34[tile]
    return _SUIT_BASE[tile[1]] * 9 + (int(tile[0]) - 1)


def _indicator_136(tile: str) -> int:
    return _tile34(tile) * 4


def _allocate_136(tile_groups: Iterable[list[str]]) -> list[list[int]]:
    """Maps tile strings to unique 136-format ids, keeping red fives on copy 0.

    In the `mahjong` library a red five is specifically copy 0 of its type
    (ids 16/52/88); every other tile of the same type must use another copy or
    it would be counted as an aka dora as well.
    """
    used = [0] * 34
    allocated: list[list[int]] = []
    for group in tile_groups:
        ids: list[int] = []
        for raw in group:
            tile = str(raw)
            base = _tile34(tile)
            if tile in _RED_TILES:
                ids.append(base * 4)
                continue
            start = 1 if base in _FIVE_TYPES else 0
            copy = max(start, used[base])
            if copy > 3:
                copy = start
            used[base] = copy + 1
            ids.append(base * 4 + copy)
        allocated.append(ids)
    return allocated


def _take_tile(hand: list[str], tile: str) -> None:
    try:
        hand.remove(tile)
    except ValueError:
        # Tolerate an unexpected tile string instead of aborting the whole
        # settlement; the resulting hand may still score, and deltas stay exact.
        base = tile.rstrip("r")
        for index, candidate in enumerate(hand):
            if candidate.rstrip("r") == base:
                hand.pop(index)
                return


def _empty_kyoku_state(events: list[dict[str, Any]]) -> dict[str, Any]:
    start = next((event for event in events if event.get("type") == "start_kyoku"), None)
    if start is None:
        return {}
    tehais = start.get("tehais") or [[], [], [], []]
    return {
        "start": start,
        "hands": [[str(tile) for tile in hand] for hand in tehais],
        "melds": [[] for _ in range(4)],
        "riichi_declared": [False] * 4,
        "riichi": [False] * 4,
        "double_riichi": [False] * 4,
        "ippatsu": [False] * 4,
        "can_w_riichi": [True] * 4,
        "rinshan": [False] * 4,
        "last_dahai": None,
        "last_tsumo": [None] * 4,
        "kakan_pending": None,
        "draw_count": 0,
        "riichi_accepted_count": 0,
        "dora_indicators": [str(start.get("dora_marker"))] if start.get("dora_marker") else [],
    }


def _clear_ippatsu(state: dict[str, Any]) -> None:
    state["ippatsu"] = [False] * 4


def _build_win(
    state: dict[str, Any],
    event: dict[str, Any],
    *,
    is_chankan: bool,
    win_tile: str,
) -> dict[str, Any]:
    actor = int(event["actor"])
    target = int(event["target"])
    is_tsumo = actor == target
    start = state["start"]
    oya = int(start.get("oya", 0))
    is_dealer = actor == oya
    closed = list(state["hands"][actor])
    if not is_tsumo:
        closed.append(win_tile)

    melds: list[dict[str, Any]] = [
        {
            "type": meld["type"],
            "tiles": list(meld["tiles"]),
            "called": meld["called"],
            "from_rel": meld["from_rel"],
        }
        for meld in state["melds"][actor]
    ]

    result: dict[str, Any] = {
        "actor": actor,
        "target": target,
        "is_tsumo": is_tsumo,
        "is_dealer": is_dealer,
        "win_tile": win_tile,
        "closed": closed,
        "melds": melds,
        "deltas": [int(value) for value in event.get("deltas") or [0, 0, 0, 0]],
        "dora_indicators": list(state["dora_indicators"]),
        "ura_indicators": [str(tile) for tile in event.get("ura_markers") or []],
        "riichi": bool(state["riichi"][actor]),
        "double_riichi": bool(state["double_riichi"][actor]),
        "yaku": [],
        "fu_details": [],
        "han": None,
        "fu": None,
        "yaku_level": "",
        "level_cn": "",
        "points": None,
        "error": None,
    }

    try:
        groups = [closed] + [meld["tiles"] for meld in melds]
        allocated = _allocate_136(groups)
        closed_ids = allocated[0]
        meld_id_lists = allocated[1:]

        mahjong_melds: list[Meld] = []
        for meld, ids in zip(melds, meld_id_lists, strict=True):
            kind = meld["type"]
            if kind == "ankan":
                mahjong_melds.append(
                    Meld(meld_type=Meld.KAN, tiles=ids, opened=False, who=actor)
                )
                continue
            called_text = meld["called"]
            called_id = None
            if called_text is not None:
                for tile_text, tile_id in zip(meld["tiles"], ids, strict=True):
                    if tile_text == called_text:
                        called_id = tile_id
                        break
                if called_id is None:
                    called_id = ids[-1]
            from_rel = meld.get("from_rel")
            from_who = (actor - int(from_rel)) % 4 if from_rel is not None else None
            if kind == "chi":
                meld_type = Meld.CHI
            elif kind == "pon":
                meld_type = Meld.PON
            elif kind == "shouminkan":
                meld_type = Meld.SHOUMINKAN
            else:
                meld_type = Meld.KAN
            mahjong_melds.append(
                Meld(
                    meld_type=meld_type,
                    tiles=ids,
                    opened=True,
                    called_tile=called_id,
                    who=actor,
                    from_who=from_who,
                )
            )

        hand_closed = not any(meld["type"] != "ankan" for meld in melds)
        riichi = state["riichi"][actor]
        double_riichi = state["double_riichi"][actor]
        ippatsu = state["ippatsu"][actor]
        rinshan = is_tsumo and state["rinshan"][actor]
        haitei = is_tsumo and state["draw_count"] >= 70 and not rinshan
        houtei = (not is_tsumo) and state["draw_count"] >= 70 and not is_chankan
        first_turn = state["can_w_riichi"][actor]
        is_tenhou = is_tsumo and first_turn and actor == oya
        is_chiihou = is_tsumo and first_turn and actor != oya

        config = HandConfig(
            is_tsumo=is_tsumo,
            is_riichi=riichi and not double_riichi,
            is_daburu_riichi=riichi and double_riichi,
            is_ippatsu=bool(riichi and ippatsu),
            is_rinshan=rinshan,
            is_chankan=is_chankan,
            is_haitei=haitei,
            is_houtei=houtei,
            is_tenhou=is_tenhou,
            is_chiihou=is_chiihou,
            player_wind=EAST + ((actor - oya) % 4),
            round_wind=_WIND_34.get(str(start.get("bakaze", "E")), EAST),
            options=_RULES,
        )

        dora_ids = [_indicator_136(tile) for tile in state["dora_indicators"]]
        ura_ids = (
            [_indicator_136(tile) for tile in event.get("ura_markers") or []]
            if riichi
            else []
        )
        # The calculator wants the full 136-format collection including meld
        # tiles, and the winning tile must appear in it.
        all_ids = closed_ids + [tile_id for ids in meld_id_lists for tile_id in ids]
        response = _CALCULATOR.estimate_hand_value(
            all_ids,
            closed_ids[-1],
            melds=mahjong_melds,
            dora_indicators=dora_ids,
            config=config,
            ura_dora_indicators=ura_ids,
        )
        if response.error:
            result["error"] = str(response.error)
            return result

        yaku_items: list[dict[str, Any]] = []
        for yaku in response.yaku or []:
            han_value = yaku.han_closed if hand_closed else yaku.han_open
            yaku_items.append(
                {"name": YAKU_CN.get(yaku.yaku_id, yaku.name), "han": int(han_value)}
            )
        result["yaku"] = yaku_items
        fu_items: list[dict[str, Any]] = []
        for entry in response.fu_details or []:
            if not isinstance(entry, dict):
                continue
            reason = str(entry.get("reason") or "")
            fu_val = int(entry.get("fu") or 0)
            if fu_val <= 0:
                continue
            fu_items.append({"name": FU_REASON_CN.get(reason, reason), "fu": fu_val})
        fu_items.sort(key=lambda item: item["fu"], reverse=True)
        result["fu_details"] = fu_items
        result["han"] = int(response.han or 0)
        result["fu"] = int(response.fu or 0)
        cost = response.cost
        if cost is not None:
            result["yaku_level"] = str(cost.get("yaku_level") or "")
            result["level_cn"] = LEVEL_CN.get(result["yaku_level"], result["yaku_level"])
            result["points"] = {
                "main": int(cost.get("main", 0)),
                "additional": int(cost.get("additional", 0)),
                "total": int(cost.get("total", 0)),
            }
    except Exception as exc:  # scoring is best-effort and must never break play
        log.exception("settlement scoring failed")
        result["error"] = str(exc)
    return result


def analyze_kyoku(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Builds the settlement payload for one kyoku from its mjai events.

    `events` must start at `start_kyoku` and end at (or before) `end_kyoku`.
    """
    state = _empty_kyoku_state(events)
    if not state:
        raise ValueError("event slice does not contain start_kyoku")

    start = state["start"]
    wins: list[dict[str, Any]] = []
    ryukyoku_deltas: list[int] | None = None
    ryukyoku_actor: int | None = None
    ryukyoku_reason: str = ""
    prev_kind: str | None = None
    prev_tsumo_actor: int | None = None

    for event in events:
        kind = event.get("type")
        if kind == "start_kyoku":
            prev_kind = "start_kyoku"
            continue
        if kind == "end_kyoku":
            break
        if kind == "tsumo":
            actor = int(event["actor"])
            pai = str(event["pai"])
            state["hands"][actor].append(pai)
            state["last_tsumo"][actor] = pai
            state["draw_count"] += 1
            state["kakan_pending"] = None
            prev_kind = "tsumo"
            prev_tsumo_actor = actor
            continue
        if kind == "dahai":
            actor = int(event["actor"])
            pai = str(event["pai"])
            _take_tile(state["hands"][actor], pai)
            state["last_dahai"] = (actor, pai)
            state["can_w_riichi"][actor] = False
            state["ippatsu"][actor] = False
            state["rinshan"][actor] = False
            state["kakan_pending"] = None
            prev_kind = "dahai"
            continue
        if kind in ("chi", "pon", "daiminkan"):
            actor = int(event["actor"])
            target = int(event["target"])
            pai = str(event["pai"])
            consumed = [str(tile) for tile in event.get("consumed") or []]
            for tile in consumed:
                _take_tile(state["hands"][actor], tile)
            state["melds"][actor].append(
                {
                    "type": kind,
                    "tiles": consumed + [pai],
                    "called": pai,
                    "from_rel": (target - actor) % 4,
                }
            )
            state["can_w_riichi"] = [False] * 4
            _clear_ippatsu(state)
            state["kakan_pending"] = None
            if kind == "daiminkan":
                state["rinshan"][actor] = True
            prev_kind = str(kind)
            continue
        if kind == "kakan":
            actor = int(event["actor"])
            pai = str(event["pai"])
            consumed = [str(tile) for tile in event.get("consumed") or []]
            _take_tile(state["hands"][actor], pai)
            base = _tile34(pai)
            for meld in state["melds"][actor]:
                if meld["type"] == "pon" and meld["tiles"] and _tile34(meld["tiles"][0]) == base:
                    meld["type"] = "shouminkan"
                    meld["tiles"] = list(consumed) + [pai]
                    break
            else:
                state["melds"][actor].append(
                    {
                        "type": "shouminkan",
                        "tiles": consumed + [pai],
                        "called": consumed[0] if consumed else pai,
                        "from_rel": None,
                    }
                )
            state["can_w_riichi"] = [False] * 4
            _clear_ippatsu(state)
            state["rinshan"][actor] = True
            state["kakan_pending"] = (actor, pai)
            prev_kind = "kakan"
            continue
        if kind == "ankan":
            actor = int(event["actor"])
            consumed = [str(tile) for tile in event.get("consumed") or []]
            for tile in consumed:
                _take_tile(state["hands"][actor], tile)
            state["melds"][actor].append(
                {"type": "ankan", "tiles": consumed, "called": None, "from_rel": None}
            )
            state["can_w_riichi"] = [False] * 4
            _clear_ippatsu(state)
            state["rinshan"][actor] = True
            state["kakan_pending"] = None
            prev_kind = "ankan"
            continue
        if kind == "dora":
            marker = event.get("dora_marker")
            if marker:
                state["dora_indicators"].append(str(marker))
            state["kakan_pending"] = None
            continue
        if kind == "reach":
            actor = int(event["actor"])
            state["riichi_declared"][actor] = True
            if state["can_w_riichi"][actor]:
                state["double_riichi"][actor] = True
            state["kakan_pending"] = None
            prev_kind = "reach"
            continue
        if kind == "reach_accepted":
            actor = int(event["actor"])
            state["riichi"][actor] = True
            state["ippatsu"][actor] = True
            state["riichi_accepted_count"] += 1
            continue
        if kind == "ryukyoku":
            deltas = event.get("deltas")
            ryukyoku_deltas = [int(value) for value in deltas] if deltas else [0, 0, 0, 0]
            ryukyoku_reason = str(event.get("reason") or "")
            if isinstance(event.get("actor"), int):
                ryukyoku_actor = int(event["actor"])
            elif (
                prev_kind == "tsumo"
                and prev_tsumo_actor is not None
                and not any(state["melds"])
                and not any(state["riichi"])
                and all(d == 0 for d in ryukyoku_deltas)
            ):
                # libriichi omits `actor`/`reason` on kyuushu ryukyoku events; it is
                # uniquely identified by happening directly after an unmelded tsumo.
                ryukyoku_actor = prev_tsumo_actor
                if not ryukyoku_reason:
                    ryukyoku_reason = "kyuushu"
            prev_kind = "ryukyoku"
            continue
        if kind == "hora":
            actor = int(event["actor"])
            target = int(event["target"])
            is_tsumo = actor == target
            chankan = False
            if is_tsumo:
                win_tile = state["last_tsumo"][actor]
            elif state["kakan_pending"] is not None and state["kakan_pending"][0] != actor:
                win_tile = state["kakan_pending"][1]
                chankan = True
            else:
                win_tile = state["last_dahai"][1] if state["last_dahai"] else None
            if win_tile is None:
                # Fallback: reconstruct from hand if the winning tile is unknown.
                win_tile = state["hands"][actor][-1] if state["hands"][actor] else "1m"
            wins.append(_build_win(state, event, is_chankan=chankan, win_tile=str(win_tile)))
            continue

    deltas = [0, 0, 0, 0]
    if wins:
        for win in wins:
            for index, value in enumerate(win["deltas"]):
                deltas[index] += value
    elif ryukyoku_deltas is not None:
        deltas = list(ryukyoku_deltas)

    scores_before = [int(value) for value in start.get("scores") or [0, 0, 0, 0]]
    # Riichi sticks are deducted from the declarer's score when the declaration
    # is accepted; those 1000-point deposits are not part of the `hora` /
    # `ryukyoku` deltas.
    riichi_deposits = [1000 if state["riichi"][i] else 0 for i in range(4)]
    scores_after = [
        scores_before[i] + deltas[i] - riichi_deposits[i]
        for i in range(4)
    ]

    transfers: list[dict[str, Any]] = []
    pot_collected: dict[str, int] | None = None
    if wins:
        for win in wins:
            actor = int(win["actor"])
            target = int(win["target"])
            wd = [int(value) for value in win.get("deltas") or [0, 0, 0, 0]]
            if not win["is_tsumo"]:
                paid = -int(wd[target])
                if paid > 0:
                    transfers.append(
                        {"from": target, "to": actor, "amount": paid, "kind": "ron"}
                    )
                pot = int(wd[actor]) - paid
            else:
                paid_total = 0
                for pid in range(4):
                    if pid != actor and int(wd[pid]) < 0:
                        amt = -int(wd[pid])
                        paid_total += amt
                        transfers.append(
                            {"from": pid, "to": actor, "amount": amt, "kind": "tsumo"}
                        )
                pot = int(wd[actor]) - paid_total
            if pot > 0:
                if pot_collected is not None and pot_collected["actor"] == actor:
                    pot_collected["amount"] += pot
                else:
                    pot_collected = {"actor": actor, "amount": pot}
    elif ryukyoku_deltas is not None:
        payers = [[pid, -ryukyoku_deltas[pid]] for pid in range(4) if ryukyoku_deltas[pid] < 0]
        receivers = [
            [pid, ryukyoku_deltas[pid]] for pid in range(4) if ryukyoku_deltas[pid] > 0
        ]
        kind = "noten" if max(ryukyoku_deltas) <= 3000 else "nagashi"
        payer_index = 0
        receiver_index = 0
        while payer_index < len(payers) and receiver_index < len(receivers):
            payer_pid, payer_remaining = payers[payer_index]
            receiver_pid, receiver_remaining = receivers[receiver_index]
            amt = min(payer_remaining, receiver_remaining)
            if amt > 0:
                transfers.append(
                    {
                        "from": payer_pid,
                        "to": receiver_pid,
                        "amount": amt,
                        "kind": kind,
                    }
                )
            payers[payer_index][1] -= amt
            receivers[receiver_index][1] -= amt
            if payers[payer_index][1] == 0:
                payer_index += 1
            if receivers[receiver_index][1] == 0:
                receiver_index += 1

    ryukyoku_hands: list[dict[str, Any]] = []
    if not wins and ryukyoku_deltas is not None:
        if ryukyoku_actor is not None and 0 <= ryukyoku_actor < 4:
            actor_hand = list(state["hands"][ryukyoku_actor])
            if actor_hand and "?" not in actor_hand:
                ryukyoku_hands.append(
                    {
                        "player_id": ryukyoku_actor,
                        "reason": "kyuushu",
                        "closed": actor_hand,
                        "melds": [dict(m, tiles=list(m["tiles"])) for m in state["melds"][ryukyoku_actor]],
                        "last_tsumo": state["last_tsumo"][ryukyoku_actor],
                    }
                )
        else:
            shanten_calc = Shanten()
            for pid in range(4):
                closed = list(state["hands"][pid])
                if not closed or "?" in closed:
                    continue
                counts34 = [0] * 34
                for tile in closed:
                    counts34[_tile34(tile)] += 1
                has_melds = bool(state["melds"][pid])
                try:
                    sh = shanten_calc.calculate_shanten(
                        counts34, use_chiitoitsu=not has_melds, use_kokushi=not has_melds
                    )
                except Exception:
                    sh = 8
                if sh == 0:
                    ryukyoku_hands.append(
                        {
                            "player_id": pid,
                            "reason": "tenpai",
                            "closed": closed,
                            "melds": [dict(m, tiles=list(m["tiles"])) for m in state["melds"][pid]],
                        }
                    )

    return {
        "kind": "hora" if wins else "ryukyoku",
        "kyoku": int(start.get("kyoku", 1)),
        "honba": int(start.get("honba", 0)),
        "kyotaku": int(start.get("kyotaku", 0)),
        "bakaze": str(start.get("bakaze", "E")),
        "oya": int(start.get("oya", 0)),
        "scores_before": scores_before,
        "scores_after": scores_after,
        "deltas": deltas,
        "transfers": transfers,
        "riichi_deposits": riichi_deposits,
        "pot_collected": pot_collected,
        "wins": wins,
        "ryukyoku_deltas": ryukyoku_deltas,
        "ryukyoku_reason": ryukyoku_reason or ("kyuushu" if ryukyoku_actor is not None else "exhaustive"),
        "ryukyoku_hands": ryukyoku_hands,
    }


def last_kyoku_events(events: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Returns the event slice of the most recently finished kyoku, if any."""
    end = None
    for index in range(len(events) - 1, -1, -1):
        if events[index].get("type") == "end_kyoku":
            end = index
            break
    if end is None:
        return None
    start = None
    for index in range(end - 1, -1, -1):
        if events[index].get("type") == "start_kyoku":
            start = index
            break
    if start is None:
        return None
    return events[start : end + 1]
