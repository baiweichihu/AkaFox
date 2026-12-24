"""Deterministic mahjong Evidence Pack extractor for play commentary.

Given a replay (or live) decision point — board snapshot, triggering event,
AI decision report, and optional round frame history — computes a pure,
hallucination-free structured fact dictionary covering:

1. Context & rank/score conditions (round, wind, honba, kyotaku, turn, gaps).
2. Tile efficiency & shape comparison (exact shanten, ukeire, good/bad waits,
   1-shanten good-shape ukeire, furiten check).
3. Value & yaku analysis (dora/aka retention, exact tenpai han via calculator,
   pre-tenpai yaku potential such as tanyao / yakuhai / pinfu / flush / chiitoi).
4. Defense & opponent threat profiling (riichi, open melds, visible dora,
   MapleNet Belief tenpai & entropy-filtered waits, exact post-riichi genbutsu,
   suji, kabe, and tile safety tiers).
5. Full action-type coverage (discard vs discard, riichi vs dama/fold,
   chi/pon/kan vs pass, ankan/kakan vs discard, chi choice).
"""

from __future__ import annotations

import math
from typing import Any

from mahjong.shanten import Shanten

from .advisor import AKA_TILE_NAMES, TILE_NAMES, action_kind, action_label
from .calculator import calculate_score
from .replay_import import TILE_34, compute_ranks, dora_next

_SHANTEN_CALC = Shanten()
_LN_34 = math.log(34)

_SUIT_CN = {"m": "萬", "p": "筒", "s": "索"}
_HONOR_CN = {"E": "東", "S": "南", "W": "西", "N": "北", "P": "白", "F": "發", "C": "中"}
_WIND_TO_TID = {"E": 27, "S": 28, "W": 29, "N": 30}
_REL_CN = ("下家", "对家", "上家")
_RED_ACTION_TID = {34: 4, 35: 13, 36: 22}
_RED_SUIT_IDX = {4: 0, 13: 1, 22: 2}
_TERMINALS_AND_HONORS = frozenset({0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33})

_SAFETY_TIER_CN: dict[str, str] = {
    "genbutsu": "现物",
    "suji_both": "两筋",
    "kabe_no_chance": "绝张壁",
    "suji_19": "老头筋",
    "honor_seen_safe": "熟张字牌",
    "suji_28": "28筋",
    "suji_37": "37筋",
    "honor_seen_1": "一见字牌",
    "kabe_one_chance": "一枚壁",
    "honor_live_guest": "生张客风",
    "suji_half": "片筋",
    "musuji_19": "无筋老头",
    "honor_live_yakuhai": "生张役牌",
    "musuji_28": "无筋28",
    "musuji_37": "无筋37",
    "musuji_456": "无筋中张",
}

_WAIT_SHAPE_CN: dict[str, str] = {
    "ryanmen": "两面",
    "multi": "多面",
    "complex": "复合好形",
    "shanpon": "双碰",
    "kanchan": "坎张",
    "penchan": "边张",
    "tanki": "单骑",
    "chiitoi_tanki": "七对单骑",
    "kokushi": "国士",
    "none": "无听",
}


# ----------------------------------------------------------------- tile helpers


def tile_to_34(tile: str) -> int:
    s = str(tile)
    if s in TILE_34:
        return TILE_34[s]
    return TILE_34[s.rstrip("r")]


def tile_id_to_cn(tid: int, is_aka: bool = False) -> str:
    if is_aka and tid in _RED_SUIT_IDX:
        return f"赤5{_SUIT_CN['mps'[_RED_SUIT_IDX[tid]]]}"
    name = TILE_NAMES[tid]
    if len(name) == 1:
        return _HONOR_CN[name]
    return f"{name[0]}{_SUIT_CN[name[1]]}"


def tile_str_to_cn(tile: str) -> str:
    s = str(tile)
    if s in AKA_TILE_NAMES:
        return tile_id_to_cn(tile_to_34(s), is_aka=True)
    return tile_id_to_cn(tile_to_34(s), is_aka=False)


def action_to_tid(action: int) -> int | None:
    if 0 <= action <= 33:
        return action
    return _RED_ACTION_TID.get(action)


def is_discard_action(action: int) -> bool:
    return 0 <= action <= 36


def is_chi_action(action: int) -> bool:
    return 38 <= action <= 40


def is_call_action(action: int) -> bool:
    return 38 <= action <= 42


def _shanten_exact(counts: list[int], meld_count: int) -> int:
    use_special = meld_count == 0
    return int(
        _SHANTEN_CALC.calculate_shanten(
            counts,
            use_chiitoitsu=use_special,
            use_kokushi=use_special,
        )
    )


def _shanten_regular(counts: list[int]) -> int:
    return int(_SHANTEN_CALC.calculate_shanten_for_regular_hand(counts))


def _shanten_chiitoi(counts: list[int]) -> int:
    return int(_SHANTEN_CALC.calculate_shanten_for_chiitoitsu_hand(counts))


# ------------------------------------------------------------- board visibility


def compute_visibility(
    board: dict[str, Any],
) -> tuple[list[int], list[int], list[int]]:
    """Returns `(remaining, total_visible, public_visible)` 34-tile count arrays."""
    public_vis = [0] * 34
    for player in board.get("players") or []:
        for item in player.get("kawa") or []:
            if not isinstance(item, dict):
                continue
            # Discarded tile that was called is also present in caller's fuuro.
            if item.get("called") is not None:
                continue
            tile = item.get("tile")
            if isinstance(tile, str):
                public_vis[tile_to_34(tile)] += 1
        for meld in player.get("fuuro") or []:
            for tile in meld or []:
                public_vis[tile_to_34(str(tile))] += 1
        for base_tile in player.get("ankan") or []:
            public_vis[tile_to_34(str(base_tile))] += 4
    for ind in board.get("dora_indicators") or []:
        public_vis[tile_to_34(str(ind))] += 1

    self_tehai = [int(x) for x in board.get("self_tehai") or [0] * 34]
    total_vis = [min(4, public_vis[i] + self_tehai[i]) for i in range(34)]
    remaining = [max(0, 4 - total_vis[i]) for i in range(34)]
    return remaining, total_vis, public_vis


def compute_post_riichi_and_same_turn_genbutsu(
    frames: list[dict[str, Any]] | None,
    frame_step: int | None,
    board: dict[str, Any],
) -> dict[int, set[int]]:
    """Computes exact genbutsu tile-id sets for every seat `0..3`.

    Includes:
    - All tiles ever discarded by seat `pid` (including tiles called by others).
    - If `frames` is provided: all tiles discarded by ANY player after `pid`
      declared riichi, plus same-turn discards since `pid`'s last discard.
    """
    genbutsu: dict[int, set[int]] = {pid: set() for pid in range(4)}
    players = board.get("players") or []
    for pid, p in enumerate(players):
        for item in p.get("kawa") or []:
            tile = item.get("tile") if isinstance(item, dict) else None
            if isinstance(tile, str):
                genbutsu[pid].add(tile_to_34(tile))

    if not frames or frame_step is None or not (0 <= frame_step < len(frames)):
        return genbutsu

    cur_kyoku = frames[frame_step].get("kyoku_index")
    start = frame_step
    while start > 0 and frames[start - 1].get("kyoku_index") == cur_kyoku:
        start -= 1

    riichi_on = [False, False, False, False]
    since_last_discard: list[set[int]] = [set() for _ in range(4)]

    for idx in range(start, frame_step + 1):
        ev = frames[idx].get("event") or {}
        kind = ev.get("type")
        actor = ev.get("actor")
        if kind == "reach" and isinstance(actor, int) and 0 <= actor < 4:
            riichi_on[actor] = True
        elif kind == "dahai" and isinstance(actor, int) and 0 <= actor < 4:
            pai = ev.get("pai")
            if isinstance(pai, str):
                tid = tile_to_34(pai)
                genbutsu[actor].add(tid)
                since_last_discard[actor].clear()
                for opp in range(4):
                    if opp == actor:
                        continue
                    since_last_discard[opp].add(tid)
                    if riichi_on[opp]:
                        genbutsu[opp].add(tid)

    for pid in range(4):
        genbutsu[pid].update(since_last_discard[pid])
    return genbutsu


# ----------------------------------------------------------- opponent & safety


def _belief_confidence(waits: list[float]) -> tuple[float, str]:
    total = sum(w for w in waits if w > 0.0)
    if total <= 1e-6:
        return 0.0, "low"
    entropy = 0.0
    for w in waits:
        if w > 0.0:
            p = w / total
            entropy -= p * math.log(p)
    score = max(0.0, min(1.0, 1.0 - entropy / _LN_34))
    level = "high" if score >= 0.55 else "mid" if score >= 0.30 else "low"
    return round(score, 3), level


def _count_visible_dora_in_player_melds(
    player: dict[str, Any], dora_tids: list[int]
) -> int:
    count = 0
    for meld in player.get("fuuro") or []:
        for tile in meld or []:
            s = str(tile)
            tid = tile_to_34(s)
            count += dora_tids.count(tid)
            if s in AKA_TILE_NAMES:
                count += 1
    for base_tile in player.get("ankan") or []:
        tid = tile_to_34(str(base_tile))
        count += 4 * dora_tids.count(tid)
    return count


def _opp_seat_wind_tid(opp_pid: int, oya: int) -> int:
    return 27 + ((opp_pid - oya) % 4)


def classify_tile_safety(
    tid: int,
    opp_pid: int,
    opp_genbutsu: set[int],
    total_visible: list[int],
    bakaze_tid: int,
    opp_wind_tid: int,
    dora_tids: list[int],
    is_aka: bool = False,
    belief_wait_prob: float | None = None,
) -> dict[str, Any]:
    """Classifies the safety tier and numeric risk (0..1) of discarding `tid` to `opp_pid`."""
    if tid in opp_genbutsu:
        return {
            "tier": "genbutsu",
            "tier_cn": _SAFETY_TIER_CN["genbutsu"],
            "risk": 0.0,
            "is_safe": True,
            "is_musuji": False,
            "belief_wait_prob": round(belief_wait_prob, 4) if belief_wait_prob is not None else None,
        }

    # Honor tiles (27..33)
    if tid >= 27:
        seen = total_visible[tid]
        is_yakuhai = tid >= 31 or tid == bakaze_tid or tid == opp_wind_tid
        if seen >= 3:
            tier, risk = "honor_seen_safe", 0.08
        elif seen == 2:
            tier, risk = "honor_seen_safe", 0.16 if not is_yakuhai else 0.22
        elif seen == 1:
            tier, risk = "honor_seen_1", 0.24 if not is_yakuhai else 0.34
        else:
            tier = "honor_live_yakuhai" if is_yakuhai else "honor_live_guest"
            risk = 0.58 if is_yakuhai else 0.42
        if tid in dora_tids:
            risk = min(0.95, risk + 0.08)
        return {
            "tier": tier,
            "tier_cn": _SAFETY_TIER_CN[tier],
            "risk": round(risk, 3),
            "is_safe": risk <= 0.22,
            "is_musuji": False,
            "belief_wait_prob": round(belief_wait_prob, 4) if belief_wait_prob is not None else None,
        }

    # Suited tiles (0..26)
    suit_base = (tid // 9) * 9
    num = (tid % 9) + 1  # 1..9

    # Check suji
    low_suji = (num >= 4) and ((tid - 3) in opp_genbutsu)
    high_suji = (num <= 6) and ((tid + 3) in opp_genbutsu)

    # Check kabe (no-chance: 4 visible; one-chance: 3 visible)
    no_chance = False
    one_chance = False
    if num == 1:
        b = total_visible[suit_base + 1]
        no_chance = b >= 4
        one_chance = b == 3
    elif num == 9:
        b = total_visible[suit_base + 7]
        no_chance = b >= 4
        one_chance = b == 3
    elif num == 2:
        b = total_visible[suit_base + 2]
        no_chance = b >= 4
        one_chance = b == 3
    elif num == 8:
        b = total_visible[suit_base + 6]
        no_chance = b >= 4
        one_chance = b == 3
    elif num == 3:
        b = total_visible[suit_base + 3]
        no_chance = b >= 4
        one_chance = b == 3
    elif num == 7:
        b = total_visible[suit_base + 5]
        no_chance = b >= 4
        one_chance = b == 3

    is_musuji = False
    if num in (4, 5, 6):
        if low_suji and high_suji:
            tier, risk = "suji_both", 0.14
        elif low_suji or high_suji:
            tier, risk = "suji_half", 0.48
            is_musuji = True
        else:
            tier, risk = "musuji_456", 0.85
            is_musuji = True
    elif num in (1, 9):
        if low_suji or high_suji:
            tier, risk = "suji_19", 0.16
        elif no_chance:
            tier, risk = "kabe_no_chance", 0.15
        elif one_chance:
            tier, risk = "kabe_one_chance", 0.30
        else:
            tier, risk = "musuji_19", 0.48
            is_musuji = True
    elif num in (2, 8):
        if low_suji or high_suji:
            tier, risk = "suji_28", 0.24
        elif no_chance:
            tier, risk = "kabe_no_chance", 0.16
        elif one_chance:
            tier, risk = "kabe_one_chance", 0.34
        else:
            tier, risk = "musuji_28", 0.64
            is_musuji = True
    else:  # 3, 7
        if low_suji or high_suji:
            tier, risk = "suji_37", 0.28
        elif no_chance:
            tier, risk = "kabe_no_chance", 0.18
        elif one_chance:
            tier, risk = "kabe_one_chance", 0.38
        else:
            tier, risk = "musuji_37", 0.74
            is_musuji = True

    if tid in dora_tids or is_aka:
        risk = min(0.96, risk + 0.08)

    return {
        "tier": tier,
        "tier_cn": _SAFETY_TIER_CN[tier],
        "risk": round(risk, 3),
        "is_safe": risk <= 0.25,
        "is_musuji": is_musuji,
        "belief_wait_prob": round(belief_wait_prob, 4) if belief_wait_prob is not None else None,
    }


def extract_threats(
    board: dict[str, Any],
    turn: int,
    dora_tids: list[int],
    genbutsu_map: dict[int, set[int]],
    belief: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    viewer = int(board["viewer"])
    oya = int(board["oya"])
    players = board.get("players") or []
    tenpai_arr = (belief or {}).get("tenpai") or []
    waits_arr = (belief or {}).get("waits") or []

    threats: list[dict[str, Any]] = []
    for idx in range(3):
        opp_pid = (viewer + idx + 1) % 4
        p = players[opp_pid] if opp_pid < len(players) else {}
        riichi = bool(p.get("riichi_accepted") or p.get("riichi_declared"))
        open_melds = len(p.get("fuuro") or [])
        ankan_count = len(p.get("ankan") or [])
        vis_dora = _count_visible_dora_in_player_melds(p, dora_tids)
        b_tenpai = float(tenpai_arr[idx]) if idx < len(tenpai_arr) else None
        raw_waits = [float(x) for x in waits_arr[idx]] if idx < len(waits_arr) else []
        b_conf, b_conf_level = _belief_confidence(raw_waits) if raw_waits else (0.0, "low")

        if riichi:
            danger_level = "high"
            threat_reason = "riichi"
        elif b_tenpai is not None and b_tenpai >= 0.65:
            danger_level = "high"
            threat_reason = "high_tenpai_belief"
        elif (open_melds >= 3 and turn >= 6) or (open_melds >= 2 and vis_dora >= 2 and turn >= 7):
            danger_level = "high"
            threat_reason = "open_fast"
        elif (b_tenpai is not None and b_tenpai >= 0.35) or (open_melds >= 2 and turn >= 5) or (
            open_melds >= 1 and vis_dora >= 2 and turn >= 8
        ):
            danger_level = "mid"
            threat_reason = "open_pressure" if open_melds >= 1 else "mid_tenpai_belief"
        else:
            danger_level = "low"
            threat_reason = "none"

        top_waits: list[dict[str, Any]] = []
        opp_gen = genbutsu_map.get(opp_pid, set())
        if raw_waits and b_conf >= 0.30 and (riichi or (b_tenpai is not None and b_tenpai >= 0.45)):
            candidates = [
                (tid, prob)
                for tid, prob in enumerate(raw_waits)
                if prob >= 0.15 and tid not in opp_gen
            ]
            candidates.sort(key=lambda item: -item[1])
            for tid, prob in candidates[:3]:
                top_waits.append(
                    {
                        "tid": tid,
                        "tile": TILE_NAMES[tid],
                        "tile_cn": tile_id_to_cn(tid),
                        "prob": round(prob, 4),
                    }
                )

        threats.append(
            {
                "seat": opp_pid,
                "rel": _REL_CN[idx],
                "rel_idx": idx,
                "is_oya": opp_pid == oya,
                "riichi": riichi,
                "open_melds": open_melds,
                "ankan_count": ankan_count,
                "visible_dora": vis_dora,
                "belief_tenpai": round(b_tenpai, 4) if b_tenpai is not None else None,
                "belief_confidence": b_conf,
                "belief_confidence_level": b_conf_level,
                "danger_level": danger_level,
                "threat_reason": threat_reason,
                "top_waits": top_waits,
                "_raw_waits": raw_waits,
            }
        )
    return threats


def evaluate_safety_across_threats(
    tid: int,
    is_aka: bool,
    threats: list[dict[str, Any]],
    genbutsu_map: dict[int, set[int]],
    total_visible: list[int],
    bakaze_tid: int,
    oya: int,
    dora_tids: list[int],
) -> dict[str, Any]:
    """Evaluates discarding `(tid, is_aka)` against active threatening opponents."""
    active = [t for t in threats if t["danger_level"] in ("high", "mid")]
    if not active:
        return {
            "has_threat": False,
            "worst_opp_seat": None,
            "worst_opp_rel": None,
            "worst_opp_riichi": False,
            "worst_opp_tenpai": None,
            "worst_tier": "none",
            "worst_tier_cn": "无威胁",
            "worst_risk": 0.0,
            "worst_belief_wait_prob": None,
            "is_safe_to_all": True,
            "is_musuji_to_threat": False,
            "per_threat": [],
        }

    per_threat: list[dict[str, Any]] = []
    worst_entry: dict[str, Any] | None = None
    worst_score = -1.0

    for t in active:
        opp_pid = t["seat"]
        raw_waits = t.get("_raw_waits") or []
        b_wait = (
            raw_waits[tid]
            if (raw_waits and tid < len(raw_waits) and t["belief_confidence"] >= 0.30)
            else None
        )
        res = classify_tile_safety(
            tid=tid,
            opp_pid=opp_pid,
            opp_genbutsu=genbutsu_map.get(opp_pid, set()),
            total_visible=total_visible,
            bakaze_tid=bakaze_tid,
            opp_wind_tid=_opp_seat_wind_tid(opp_pid, oya),
            dora_tids=dora_tids,
            is_aka=is_aka,
            belief_wait_prob=b_wait,
        )
        # Weight risk by threat severity (high > mid, dealer slightly higher)
        threat_mult = 1.0 if t["danger_level"] == "high" else 0.72
        if t["is_oya"]:
            threat_mult *= 1.08
        eff_risk = res["risk"] * threat_mult
        if b_wait is not None and b_wait >= 0.20 and res["tier"] != "genbutsu":
            eff_risk = max(eff_risk, min(0.98, 0.55 + b_wait * 0.6))
        entry = {
            "seat": opp_pid,
            "rel": t["rel"],
            "riichi": t["riichi"],
            "danger_level": t["danger_level"],
            "belief_tenpai": t["belief_tenpai"],
            "effective_risk": round(eff_risk, 3),
            **res,
        }
        per_threat.append(entry)
        if eff_risk > worst_score:
            worst_score = eff_risk
            worst_entry = entry

    assert worst_entry is not None
    return {
        "has_threat": True,
        "worst_opp_seat": worst_entry["seat"],
        "worst_opp_rel": worst_entry["rel"],
        "worst_opp_riichi": worst_entry["riichi"],
        "worst_opp_tenpai": worst_entry["belief_tenpai"],
        "worst_tier": worst_entry["tier"],
        "worst_tier_cn": worst_entry["tier_cn"],
        "worst_risk": worst_entry["effective_risk"],
        "worst_belief_wait_prob": worst_entry["belief_wait_prob"],
        "is_safe_to_all": all(e["is_safe"] for e in per_threat),
        "is_musuji_to_threat": any(
            e["is_musuji"] and e["danger_level"] == "high" for e in per_threat
        ),
        "per_threat": per_threat,
    }


# ------------------------------------------------------- hand efficiency & yaku


def _self_melds_for_calculator(player: dict[str, Any]) -> list[dict[str, Any]]:
    """Converts board player's `melds_detail` (or `fuuro`/`ankan`) into `calculator.py` format."""
    details = player.get("melds_detail")
    if isinstance(details, list) and details:
        out: list[dict[str, Any]] = []
        for m in details:
            kind = str(m.get("type", ""))
            tiles = [str(t) for t in m.get("tiles") or []]
            if kind in ("daiminkan", "kakan"):
                out.append({"type": "minkan", "tiles": tiles})
            elif kind in ("chi", "pon", "ankan"):
                out.append({"type": kind, "tiles": tiles})
        return out

    out = []
    for f in player.get("fuuro") or []:
        tiles = [str(t) for t in f]
        if len(tiles) == 4:
            out.append({"type": "minkan", "tiles": tiles})
        elif len(tiles) == 3:
            bases = {t.rstrip("r") for t in tiles}
            out.append({"type": "pon" if len(bases) == 1 else "chi", "tiles": tiles})
    for base in player.get("ankan") or []:
        b = str(base).rstrip("r")
        out.append({"type": "ankan", "tiles": [b, b, b, b]})
    return out


def _standing_to_tile_strings(counts: list[int], akas: list[int]) -> list[str]:
    tiles: list[str] = []
    aka_left = [int(a) for a in akas]
    for tid, cnt in enumerate(counts):
        for _ in range(cnt):
            s_idx = _RED_SUIT_IDX.get(tid)
            if s_idx is not None and aka_left[s_idx] > 0:
                tiles.append(AKA_TILE_NAMES[s_idx])
                aka_left[s_idx] -= 1
            else:
                tiles.append(TILE_NAMES[tid])
    return tiles


def _classify_wait_shape(
    counts: list[int],
    all_waits: list[int],
    meld_count: int,
) -> tuple[str, bool]:
    """Classifies wait shape for a 0-shanten hand; returns `(shape_key, is_good_shape)`."""
    if not all_waits:
        return "none", False

    if meld_count == 0:
        reg = _shanten_regular(counts)
        chi = _shanten_chiitoi(counts)
        if chi == 0 and reg > 0:
            return "chiitoi_tanki", False
        if reg > 0 and chi > 0:
            return "kokushi", False

    n = len(all_waits)
    if n >= 3:
        return "multi", True

    if n == 2:
        w1, w2 = sorted(all_waits)
        if w1 < 27 and w2 < 27 and (w1 // 9) == (w2 // 9) and (w2 - w1) == 3:
            return "ryanmen", True
        if counts[w1] >= 2 and counts[w2] >= 2:
            return "shanpon", False
        return "complex", True

    # Single wait (n == 1)
    w = all_waits[0]
    if w >= 27:
        return "tanki", False
    # Test if removing w after adding w forms a pair (tanki) vs sequence (kanchan/penchan)
    # If counts[w] == 1, adding w gives a pair; check if remaining tiles form valid sets.
    num = (w % 9) + 1
    suit_base = (w // 9) * 9
    if num == 3 and counts[suit_base] > 0 and counts[suit_base + 1] > 0:
        # Could be 12 waiting on 3 (penchan)
        test = list(counts)
        test[suit_base] -= 1
        test[suit_base + 1] -= 1
        if _shanten_regular(test) == -1 or _is_all_sets_plus_pair(test):
            return "penchan", False
    if num == 7 and counts[suit_base + 7] > 0 and counts[suit_base + 8] > 0:
        test = list(counts)
        test[suit_base + 7] -= 1
        test[suit_base + 8] -= 1
        if _is_all_sets_plus_pair(test):
            return "penchan", False
    if 2 <= num <= 8 and counts[w - 1] > 0 and counts[w + 1] > 0:
        test = list(counts)
        test[w - 1] -= 1
        test[w + 1] -= 1
        if _is_all_sets_plus_pair(test):
            return "kanchan", False
    return "tanki", False


def _is_all_sets_plus_pair(counts: list[int]) -> bool:
    """Checks if `counts` (3k+2 tiles) decomposes cleanly into k sets + 1 pair."""
    total = sum(counts)
    if total % 3 != 2:
        return False
    for pair_tid in range(34):
        if counts[pair_tid] >= 2:
            rem = list(counts)
            rem[pair_tid] -= 2
            if _can_decompose_sets(rem):
                return True
    return False


def _can_decompose_sets(counts: list[int]) -> bool:
    rem = list(counts)
    # Honors must be triplets
    for tid in range(27, 34):
        if rem[tid] % 3 != 0:
            return False
    # Suited greedy from low to high
    for suit in range(3):
        base = suit * 9
        for i in range(9):
            c = rem[base + i]
            if c == 0:
                continue
            rem_mod = c % 3
            if rem_mod > 0:
                if i > 6 or rem[base + i + 1] < rem_mod or rem[base + i + 2] < rem_mod:
                    return False
                rem[base + i + 1] -= rem_mod
                rem[base + i + 2] -= rem_mod
    return True


def _ukeire_for_hand(
    counts: list[int],
    shanten: int,
    meld_count: int,
    meld_tile_counts: list[int],
    remaining: list[int],
) -> tuple[list[dict[str, Any]], int, list[int]]:
    """Returns `(ukeire_list, ukeire_total, all_improving_tids)`."""
    ukeire: list[dict[str, Any]] = []
    all_tids: list[int] = []
    total = 0
    for tid in range(34):
        if counts[tid] + meld_tile_counts[tid] >= 4:
            continue
        cand = list(counts)
        cand[tid] += 1
        if _shanten_exact(cand, meld_count) < shanten:
            all_tids.append(tid)
            rem = remaining[tid]
            if rem > 0:
                ukeire.append({"tid": tid, "tile": TILE_NAMES[tid], "tile_cn": tile_id_to_cn(tid), "remaining": rem})
                total += rem
    return ukeire, total, all_tids


def _good_tenpai_ukeire_1shanten(
    counts: list[int],
    meld_count: int,
    meld_tile_counts: list[int],
    remaining: list[int],
    improving_tids: list[int],
) -> int:
    """For a 1-shanten hand, counts live draws that reach a good-wait (ryanmen/multi) tenpai."""
    good_total = 0
    for draw_tid in improving_tids:
        rem = remaining[draw_tid]
        if rem <= 0:
            continue
        after_draw = list(counts)
        after_draw[draw_tid] += 1
        # Check if any discard from after_draw gives a good-shape tenpai
        found_good = False
        for disc_tid in range(34):
            if after_draw[disc_tid] <= 0 or disc_tid == draw_tid:
                continue
            after_disc = list(after_draw)
            after_disc[disc_tid] -= 1
            if _shanten_exact(after_disc, meld_count) != 0:
                continue
            waits: list[int] = []
            for w in range(34):
                if after_disc[w] + meld_tile_counts[w] >= 4:
                    continue
                after_disc[w] += 1
                if _shanten_exact(after_disc, meld_count) == -1:
                    waits.append(w)
                after_disc[w] -= 1
            _, is_good = _classify_wait_shape(after_disc, waits, meld_count)
            if is_good:
                found_good = True
                break
        if found_good:
            good_total += rem
    return good_total


def _detect_yaku_potential(
    counts: list[int],
    melds: list[dict[str, Any]],
    is_menzen: bool,
    bakaze_tid: int,
    jikaze_tid: int,
    shanten: int,
) -> dict[str, Any]:
    """Deterministic pre-tenpai yaku potential flags."""
    meld_tids: list[int] = [tile_to_34(t) for m in melds for t in m["tiles"]]
    meld_has_yaochuu = any(tid in _TERMINALS_AND_HONORS for tid in meld_tids)
    standing_yaochuu = sum(counts[tid] for tid in _TERMINALS_AND_HONORS)
    yakuhai_tids = {31, 32, 33, bakaze_tid, jikaze_tid}

    # Yakuhai already confirmed in melds or standing triplet, or pair in hand
    has_yakuhai_meld = False
    for m in melds:
        if m["type"] in ("pon", "minkan", "ankan"):
            tid0 = tile_to_34(m["tiles"][0])
            if tid0 in yakuhai_tids:
                has_yakuhai_meld = True
    has_yakuhai_triplet = any(counts[t] >= 3 for t in yakuhai_tids)
    has_yakuhai_pair = any(counts[t] == 2 for t in yakuhai_tids)
    yakuhai_confirmed = has_yakuhai_meld or has_yakuhai_triplet

    # Tanyao
    tanyao_confirmed = (not meld_has_yaochuu) and standing_yaochuu == 0
    tanyao_possible = (not meld_has_yaochuu) and standing_yaochuu <= 2

    # Flush (Honitsu / Chinitsu)
    suit_counts = [0, 0, 0]
    honor_count = sum(counts[27:34])
    for s in range(3):
        suit_counts[s] = sum(counts[s * 9 : (s + 1) * 9])
    for tid in meld_tids:
        if tid >= 27:
            honor_count += 1
        else:
            suit_counts[tid // 9] += 1
    total_tiles = sum(suit_counts) + honor_count
    max_suit = max(suit_counts)
    chinitsu_possible = max_suit >= total_tiles - 2 and total_tiles >= 10
    honitsu_possible = (max_suit + honor_count) >= total_tiles - 2 and max_suit >= 7 and honor_count >= 2

    # Pinfu (menzen only, no triplets of yakuhai, low honor count)
    pinfu_possible = (
        is_menzen
        and shanten <= 2
        and not has_yakuhai_triplet
        and not has_yakuhai_pair
        and sum(1 for t in range(34) if counts[t] >= 3) == 0
    )

    # Chiitoi
    chiitoi_possible = False
    if is_menzen and not melds:
        chi = _shanten_chiitoi(counts)
        reg = _shanten_regular(counts)
        chiitoi_possible = chi <= 1 and chi <= reg

    # Open yaku certainty (crucial for evaluating chi/pon calls)
    open_yaku_ready = yakuhai_confirmed or tanyao_confirmed or (
        (honitsu_possible or chinitsu_possible) and shanten <= 1
    )
    open_yaku_path = open_yaku_ready or has_yakuhai_pair or tanyao_possible or honitsu_possible or chinitsu_possible

    tags: list[str] = []
    if yakuhai_confirmed:
        tags.append("yakuhai")
    elif has_yakuhai_pair:
        tags.append("yakuhai_pair")
    if tanyao_confirmed:
        tags.append("tanyao")
    elif tanyao_possible:
        tags.append("tanyao_possible")
    if pinfu_possible:
        tags.append("pinfu")
    if chinitsu_possible:
        tags.append("chinitsu")
    elif honitsu_possible:
        tags.append("honitsu")
    if chiitoi_possible:
        tags.append("chiitoi")

    return {
        "tags": tags,
        "tanyao_confirmed": tanyao_confirmed,
        "tanyao_possible": tanyao_possible,
        "yakuhai_confirmed": yakuhai_confirmed,
        "yakuhai_pair": has_yakuhai_pair,
        "pinfu_possible": pinfu_possible,
        "honitsu_possible": honitsu_possible,
        "chinitsu_possible": chinitsu_possible,
        "chiitoi_possible": chiitoi_possible,
        "open_yaku_ready": open_yaku_ready,
        "open_yaku_path": open_yaku_path,
    }


def _evaluate_tenpai_scoring(
    counts: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    dora_indicators: list[str],
    all_waits: list[int],
    is_menzen: bool,
    bakaze: str,
    jikaze: str,
    honba: int,
    kyotaku: int,
) -> dict[str, Any]:
    """Computes exact dama & riichi han/yaku across waits using `calculator.calculate_score`."""
    standing_tiles = _standing_to_tile_strings(counts, akas)
    dama_hans: list[int] = []
    riichi_hans: list[int] = []
    dama_yaku_set: set[str] = set()
    riichi_yaku_set: set[str] = set()
    dama_no_yaku_waits = 0

    for w in all_waits:
        win_str = TILE_NAMES[w]
        try:
            res_dama = calculate_score(
                standing_tiles,
                win_str,
                melds=melds,
                dora_indicators=dora_indicators,
                is_tsumo=False,
                is_riichi=False,
                player_wind=jikaze,
                round_wind=bakaze,
                honba=honba,
                kyotaku=kyotaku,
            )
            if res_dama.get("valid"):
                dama_hans.append(int(res_dama["han"]))
                for y in res_dama.get("yaku") or []:
                    name = str(y.get("name", ""))
                    if name and not name.startswith("宝牌") and not name.startswith("赤宝牌"):
                        dama_yaku_set.add(name)
            else:
                dama_no_yaku_waits += 1
        except Exception:
            pass

        if is_menzen:
            try:
                res_r = calculate_score(
                    standing_tiles,
                    win_str,
                    melds=melds,
                    dora_indicators=dora_indicators,
                    is_tsumo=False,
                    is_riichi=True,
                    player_wind=jikaze,
                    round_wind=bakaze,
                    honba=honba,
                    kyotaku=kyotaku,
                )
                if res_r.get("valid"):
                    riichi_hans.append(int(res_r["han"]))
                    for y in res_r.get("yaku") or []:
                        name = str(y.get("name", ""))
                        if name and not name.startswith("宝牌") and not name.startswith("赤宝牌") and name != "立直":
                            riichi_yaku_set.add(name)
            except Exception:
                pass

    return {
        "dama_has_yaku": len(dama_hans) > 0,
        "dama_all_waits_yaku": len(dama_hans) == len(all_waits) and len(all_waits) > 0,
        "dama_min_han": min(dama_hans) if dama_hans else 0,
        "dama_max_han": max(dama_hans) if dama_hans else 0,
        "dama_yaku": sorted(dama_yaku_set),
        "riichi_min_han": min(riichi_hans) if riichi_hans else 0,
        "riichi_max_han": max(riichi_hans) if riichi_hans else 0,
        "riichi_yaku": sorted(riichi_yaku_set),
    }


def _count_hand_dora(
    counts: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    dora_tids: list[int],
) -> int:
    total = sum(int(a) for a in akas)
    for tid, cnt in enumerate(counts):
        if cnt > 0:
            total += cnt * dora_tids.count(tid)
    for m in melds:
        for t in m["tiles"]:
            s = str(t)
            total += dora_tids.count(tile_to_34(s))
            if s in AKA_TILE_NAMES:
                total += 1
    return total


def evaluate_discard_option(
    action: int,
    tehai: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    meld_tile_counts: list[int],
    remaining: list[int],
    total_visible: list[int],
    self_kawa_tids: set[int],
    dora_indicators: list[str],
    dora_tids: list[int],
    threats: list[dict[str, Any]],
    genbutsu_map: dict[int, set[int]],
    bakaze: str,
    jikaze: str,
    oya: int,
    honba: int,
    kyotaku: int,
    prob: float,
) -> dict[str, Any]:
    """Evaluates a single discard candidate (`0..36`) deterministically."""
    tid = action_to_tid(action)
    assert tid is not None
    is_aka = 34 <= action <= 36
    meld_count = len(melds)
    is_menzen = all(m["type"] == "ankan" for m in melds)

    after = list(tehai)
    if after[tid] > 0:
        after[tid] -= 1
    after_akas = list(akas)
    if is_aka:
        s_idx = _RED_SUIT_IDX[tid]
        after_akas[s_idx] = max(0, after_akas[s_idx] - 1)
    elif tid in _RED_SUIT_IDX:
        # If player holds only red 5 (count == 1 before discard) and discards normal action index,
        # keep akas consistent with tile count.
        s_idx = _RED_SUIT_IDX[tid]
        if after[tid] < after_akas[s_idx]:
            after_akas[s_idx] = after[tid]

    shanten = _shanten_exact(after, meld_count)
    ukeire, ukeire_total, all_improving = _ukeire_for_hand(
        after, shanten, meld_count, meld_tile_counts, remaining
    )

    wait_shape = "none"
    is_good_wait = False
    is_furiten = False
    tenpai_score: dict[str, Any] | None = None
    good_tenpai_ukeire: int | None = None

    if shanten == 0:
        wait_shape, is_good_wait = _classify_wait_shape(after, all_improving, meld_count)
        is_furiten = any((w in self_kawa_tids or w == tid) for w in all_improving)
        if is_furiten or ukeire_total < 4:
            if wait_shape in ("ryanmen", "multi", "complex") and ukeire_total <= 2:
                is_good_wait = False
        tenpai_score = _evaluate_tenpai_scoring(
            after,
            after_akas,
            melds,
            dora_indicators,
            all_improving,
            is_menzen,
            bakaze,
            jikaze,
            honba,
            kyotaku,
        )
    elif shanten == 1:
        good_tenpai_ukeire = _good_tenpai_ukeire_1shanten(
            after, meld_count, meld_tile_counts, remaining, all_improving
        )

    bakaze_tid = _WIND_TO_TID.get(bakaze, 27)
    jikaze_tid = _WIND_TO_TID.get(jikaze, 27)
    yaku_pot = _detect_yaku_potential(after, melds, is_menzen, bakaze_tid, jikaze_tid, shanten)
    dora_dropped = dora_tids.count(tid) + (1 if is_aka else 0)
    dora_kept = _count_hand_dora(after, after_akas, melds, dora_tids)
    is_yakuhai_tile = tid in {31, 32, 33, bakaze_tid, jikaze_tid}
    is_double_wind = tid == bakaze_tid and tid == jikaze_tid
    tile_public_seen = max(0, total_visible[tid] - tehai[tid])
    triplet_broken = tehai[tid] >= 3

    safety = evaluate_safety_across_threats(
        tid=tid,
        is_aka=is_aka,
        threats=threats,
        genbutsu_map=genbutsu_map,
        total_visible=total_visible,
        bakaze_tid=bakaze_tid,
        oya=oya,
        dora_tids=dora_tids,
    )

    return {
        "action": action,
        "kind": action_kind(action),
        "label": action_label(action),
        "prob": round(float(prob), 4),
        "tid": tid,
        "tile": AKA_TILE_NAMES[action - 34] if is_aka else TILE_NAMES[tid],
        "tile_cn": tile_id_to_cn(tid, is_aka=is_aka),
        "is_aka": is_aka,
        "is_yakuhai_tile": is_yakuhai_tile,
        "is_double_wind": is_double_wind,
        "tile_public_seen": tile_public_seen,
        "triplet_broken": triplet_broken,
        "shanten": shanten,
        "ukeire_total": ukeire_total,
        "ukeire_kinds": len(all_improving),
        "ukeire_tiles": ukeire[:8],
        "good_tenpai_ukeire": good_tenpai_ukeire,
        "wait_shape": wait_shape,
        "wait_shape_cn": _WAIT_SHAPE_CN.get(wait_shape, wait_shape),
        "is_good_wait": is_good_wait,
        "is_furiten": is_furiten,
        "dora_dropped": dora_dropped,
        "dora_kept": dora_kept,
        "tenpai_score": tenpai_score,
        "yaku_potential": yaku_pot,
        "safety": safety,
    }


def _evaluate_best_riichi_discard(
    tehai: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    meld_tile_counts: list[int],
    remaining: list[int],
    total_visible: list[int],
    self_kawa_tids: set[int],
    dora_indicators: list[str],
    dora_tids: list[int],
    threats: list[dict[str, Any]],
    genbutsu_map: dict[int, set[int]],
    bakaze: str,
    jikaze: str,
    oya: int,
    honba: int,
    kyotaku: int,
    preferred_action: int | None = None,
) -> dict[str, Any] | None:
    """Finds the best tenpai-preserving discard for a riichi action (`action == 37`)."""
    candidates: list[dict[str, Any]] = []
    for tid in range(34):
        if tehai[tid] <= 0:
            continue
        # Prefer discarding normal 5 over red 5 if both exist
        s_idx = _RED_SUIT_IDX.get(tid)
        if s_idx is not None and akas[s_idx] > 0 and tehai[tid] == akas[s_idx]:
            act = 34 + s_idx
        else:
            act = tid
        after = list(tehai)
        after[tid] -= 1
        if _shanten_exact(after, len(melds)) == 0:
            ev = evaluate_discard_option(
                action=act,
                tehai=tehai,
                akas=akas,
                melds=melds,
                meld_tile_counts=meld_tile_counts,
                remaining=remaining,
                total_visible=total_visible,
                self_kawa_tids=self_kawa_tids,
                dora_indicators=dora_indicators,
                dora_tids=dora_tids,
                threats=threats,
                genbutsu_map=genbutsu_map,
                bakaze=bakaze,
                jikaze=jikaze,
                oya=oya,
                honba=honba,
                kyotaku=kyotaku,
                prob=0.0,
            )
            candidates.append(ev)

    if not candidates:
        return None
    if preferred_action is not None:
        for c in candidates:
            if c["action"] == preferred_action:
                return c
    # Rank by: non-furiten, good wait, ukeire_total, dora_kept, lower risk
    candidates.sort(
        key=lambda c: (
            not c["is_furiten"],
            c["is_good_wait"],
            c["ukeire_total"],
            c["dora_kept"],
            -c["safety"]["worst_risk"],
        ),
        reverse=True,
    )
    return candidates[0]


def _evaluate_call_option(
    action: int,
    called_tile: str,
    tehai: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    meld_tile_counts: list[int],
    remaining: list[int],
    total_visible: list[int],
    self_kawa_tids: set[int],
    dora_indicators: list[str],
    dora_tids: list[int],
    threats: list[dict[str, Any]],
    genbutsu_map: dict[int, set[int]],
    bakaze: str,
    jikaze: str,
    oya: int,
    honba: int,
    kyotaku: int,
    prob: float,
) -> dict[str, Any]:
    """Evaluates chi / pon / daiminkan on `called_tile`."""
    called_tid = tile_to_34(called_tile)
    called_is_aka = called_tile in AKA_TILE_NAMES
    kind = action_kind(action)

    consumed_tids: list[int] = []
    meld_type = "chi"
    if action == 38:  # chi_low: called is lowest
        consumed_tids = [called_tid + 1, called_tid + 2]
    elif action == 39:  # chi_mid
        consumed_tids = [called_tid - 1, called_tid + 1]
    elif action == 40:  # chi_high
        consumed_tids = [called_tid - 2, called_tid - 1]
    elif action == 41:  # pon
        consumed_tids = [called_tid, called_tid]
        meld_type = "pon"
    elif action == 42:  # daiminkan
        consumed_tids = [called_tid, called_tid, called_tid]
        meld_type = "minkan"

    after_tehai = list(tehai)
    after_akas = list(akas)
    consumed_strs: list[str] = []
    valid = True
    for ct in consumed_tids:
        if not (0 <= ct < 34) or after_tehai[ct] <= 0:
            valid = False
            break
        after_tehai[ct] -= 1
        s_idx = _RED_SUIT_IDX.get(ct)
        if s_idx is not None and after_akas[s_idx] > 0 and after_tehai[ct] < after_akas[s_idx]:
            after_akas[s_idx] -= 1
            consumed_strs.append(AKA_TILE_NAMES[s_idx])
        else:
            consumed_strs.append(TILE_NAMES[ct])

    if not valid:
        return {
            "action": action,
            "kind": kind,
            "label": action_label(action),
            "prob": round(float(prob), 4),
            "called_tile": called_tile,
            "called_tile_cn": tile_str_to_cn(called_tile),
            "valid": False,
        }

    new_meld = {"type": meld_type, "tiles": [*consumed_strs, called_tile]}
    new_melds = [*melds, new_meld]
    new_meld_counts = list(meld_tile_counts)
    for t in new_meld["tiles"]:
        new_meld_counts[tile_to_34(t)] += 1

    bakaze_tid = _WIND_TO_TID.get(bakaze, 27)
    jikaze_tid = _WIND_TO_TID.get(jikaze, 27)
    is_yakuhai_call = (
        meld_type in ("pon", "minkan")
        and called_tid in {31, 32, 33, bakaze_tid, jikaze_tid}
    )

    if meld_type == "minkan":
        # After daiminkan, player draws rinshan; standing tiles is 10 - 3k (already 13-equiv)
        shanten = _shanten_exact(after_tehai, len(new_melds))
        ukeire, ukeire_total, _ = _ukeire_for_hand(
            after_tehai, shanten, len(new_melds), new_meld_counts, remaining
        )
        yaku_pot = _detect_yaku_potential(
            after_tehai, new_melds, False, bakaze_tid, jikaze_tid, shanten
        )
        return {
            "action": action,
            "kind": "daiminkan",
            "label": f"大明杠 {tile_str_to_cn(called_tile)}",
            "prob": round(float(prob), 4),
            "called_tile": called_tile,
            "called_tile_cn": tile_str_to_cn(called_tile),
            "consumed_cn": [tile_str_to_cn(s) for s in consumed_strs],
            "valid": True,
            "shanten": shanten,
            "ukeire_total": ukeire_total,
            "is_yakuhai_call": is_yakuhai_call,
            "dora_gained": dora_tids.count(called_tid) + (1 if called_is_aka else 0),
            "dora_total": _count_hand_dora(after_tehai, after_akas, new_melds, dora_tids),
            "yaku_potential": yaku_pot,
            "standing_after": sum(after_tehai),
        }

    # For chi/pon, player must discard 1 tile immediately (excluding kuikae tiles)
    kuikae_forbidden: set[int] = {called_tid}
    if meld_type == "chi":
        nums = sorted(tile_to_34(t) for t in consumed_strs)
        if action == 38 and (called_tid % 9) <= 5:
            kuikae_forbidden.add(called_tid + 3)
        elif action == 40 and (called_tid % 9) >= 3:
            kuikae_forbidden.add(called_tid - 3)
        _ = nums

    best_after: dict[str, Any] | None = None
    best_key: tuple[Any, ...] | None = None
    for disc_tid in range(34):
        if after_tehai[disc_tid] <= 0 or disc_tid in kuikae_forbidden:
            continue
        disc_counts = list(after_tehai)
        disc_counts[disc_tid] -= 1
        sh = _shanten_exact(disc_counts, len(new_melds))
        uk, uk_tot, all_imp = _ukeire_for_hand(
            disc_counts, sh, len(new_melds), new_meld_counts, remaining
        )
        yp = _detect_yaku_potential(disc_counts, new_melds, False, bakaze_tid, jikaze_tid, sh)
        key = (-sh, yp["open_yaku_ready"], yp["open_yaku_path"], uk_tot)
        if best_key is None or key > best_key:
            best_key = key
            best_after = {
                "best_discard_cn": tile_id_to_cn(disc_tid),
                "shanten": sh,
                "ukeire_total": uk_tot,
                "all_improving": all_imp,
                "yaku_potential": yp,
                "counts": disc_counts,
            }

    if best_after is None:
        # Fallback if only kuikae tiles exist
        sh = _shanten_exact(after_tehai, len(new_melds))
        yp = _detect_yaku_potential(after_tehai, new_melds, False, bakaze_tid, jikaze_tid, sh)
        best_after = {
            "best_discard_cn": None,
            "shanten": sh,
            "ukeire_total": 0,
            "all_improving": [],
            "yaku_potential": yp,
            "counts": after_tehai,
        }

    wait_shape = "none"
    is_good_wait = False
    if best_after["shanten"] == 0:
        wait_shape, is_good_wait = _classify_wait_shape(
            best_after["counts"], best_after["all_improving"], len(new_melds)
        )

    return {
        "action": action,
        "kind": kind,
        "label": action_label(action),
        "prob": round(float(prob), 4),
        "called_tile": called_tile,
        "called_tile_cn": tile_str_to_cn(called_tile),
        "consumed_cn": [tile_str_to_cn(s) for s in consumed_strs],
        "valid": True,
        "shanten": best_after["shanten"],
        "ukeire_total": best_after["ukeire_total"],
        "best_discard_cn": best_after["best_discard_cn"],
        "wait_shape": wait_shape,
        "wait_shape_cn": _WAIT_SHAPE_CN.get(wait_shape, wait_shape),
        "is_good_wait": is_good_wait,
        "is_yakuhai_call": is_yakuhai_call,
        "dora_gained": dora_tids.count(called_tid) + (1 if called_is_aka else 0),
        "dora_total": _count_hand_dora(after_tehai, after_akas, new_melds, dora_tids),
        "yaku_potential": best_after["yaku_potential"],
        "standing_after": max(0, sum(after_tehai) - 1),
    }


def _evaluate_pass_option(
    tehai: list[int],
    akas: list[int],
    melds: list[dict[str, Any]],
    meld_tile_counts: list[int],
    remaining: list[int],
    dora_tids: list[int],
    bakaze: str,
    jikaze: str,
    prob: float,
) -> dict[str, Any]:
    meld_count = len(melds)
    is_menzen = all(m["type"] == "ankan" for m in melds)
    shanten = _shanten_exact(tehai, meld_count)
    ukeire, ukeire_total, all_imp = _ukeire_for_hand(
        tehai, shanten, meld_count, meld_tile_counts, remaining
    )
    bakaze_tid = _WIND_TO_TID.get(bakaze, 27)
    jikaze_tid = _WIND_TO_TID.get(jikaze, 27)
    yaku_pot = _detect_yaku_potential(tehai, melds, is_menzen, bakaze_tid, jikaze_tid, shanten)
    wait_shape = "none"
    is_good_wait = False
    if shanten == 0:
        wait_shape, is_good_wait = _classify_wait_shape(tehai, all_imp, meld_count)
    return {
        "action": 45,
        "kind": "pass",
        "label": "过",
        "prob": round(float(prob), 4),
        "shanten": shanten,
        "ukeire_total": ukeire_total,
        "wait_shape": wait_shape,
        "wait_shape_cn": _WAIT_SHAPE_CN.get(wait_shape, wait_shape),
        "is_good_wait": is_good_wait,
        "is_menzen": is_menzen,
        "dora_total": _count_hand_dora(tehai, akas, melds, dora_tids),
        "yaku_potential": yaku_pot,
        "standing_after": sum(tehai),
    }


def _evaluate_self_kan_option(
    tehai: list[int],
    melds: list[dict[str, Any]],
    prob: float,
) -> dict[str, Any]:
    """Identifies whether a self-turn kan (`action == 42`) is ankan or kakan."""
    kakan_tids: list[int] = []
    for m in melds:
        if m["type"] == "pon":
            tid = tile_to_34(m["tiles"][0])
            if tehai[tid] >= 1:
                kakan_tids.append(tid)
    ankan_tids = [tid for tid, cnt in enumerate(tehai) if cnt >= 4]
    if kakan_tids:
        kan_subkind = "kakan"
        tile_cn = tile_id_to_cn(kakan_tids[0])
    elif ankan_tids:
        kan_subkind = "ankan"
        tile_cn = tile_id_to_cn(ankan_tids[0])
    else:
        kan_subkind = "kan"
        tile_cn = ""
    return {
        "action": 42,
        "kind": kan_subkind,
        "label": f"{'加杠' if kan_subkind == 'kakan' else '暗杠' if kan_subkind == 'ankan' else '杠'} {tile_cn}".strip(),
        "prob": round(float(prob), 4),
        "kan_subkind": kan_subkind,
        "tile_cn": tile_cn,
    }


# --------------------------------------------------------------- main extractor


def _classify_decision_category(chosen: int, best: int, ev_type: str) -> str:
    if is_discard_action(chosen) and is_discard_action(best):
        return "discard_vs_discard"
    if chosen == 37 and is_discard_action(best):
        return "riichi_vs_other"
    if is_discard_action(chosen) and best == 37:
        return "other_vs_riichi"
    if is_call_action(chosen) and best == 45:
        return "kan_vs_pass" if chosen == 42 else "call_vs_pass"
    if chosen == 45 and is_call_action(best):
        return "pass_vs_kan" if best == 42 else "pass_vs_call"
    if chosen == 42 and is_discard_action(best):
        return "self_kan_vs_discard"
    if is_discard_action(chosen) and best == 42:
        return "discard_vs_self_kan"
    if is_call_action(chosen) and is_call_action(best):
        return "call_vs_call"
    if chosen == 43 or best == 43:
        return "agari_decision"
    return "other"


def extract_evidence(
    frame: dict[str, Any],
    decision: dict[str, Any],
    frames: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extracts the complete deterministic Evidence Pack for one decision point.

    Args:
        frame: Replay frame snapshot (`frames[decision["frame_step"]]`) or an
            equivalent dict containing `board`, `event`, `kyoku_label`, etc.
        decision: Decision entry from `replay_analysis.py` (`chosen_action`,
            `top1_action`, `chosen_prob`, `top1_prob`, `turn`, `belief`, ...).
        frames: Optional full replay frames list so post-riichi and same-turn
            genbutsu can be computed exactly across all four rivers.
    """
    board = frame["board"]
    ev = frame.get("event") or {}
    ev_type = str(ev.get("type", ""))
    viewer = int(board["viewer"])
    players = board.get("players") or []
    self_player = players[viewer] if viewer < len(players) else {}

    bakaze = str(board.get("bakaze", "E"))
    jikaze = str(board.get("jikaze", "E"))
    oya = int(board.get("oya", 0))
    kyoku_0 = int(board.get("kyoku", 0))
    honba = int(board.get("honba", 0))
    kyotaku = int(board.get("kyotaku", 0))
    tiles_left = int(board.get("tiles_left", 70))
    turn = int(decision.get("turn") or max(1, (70 - tiles_left) // 4 + 1))
    scores = [int(s) for s in board.get("scores") or [25000] * 4]
    ranks = compute_ranks(scores)
    self_rank = ranks[viewer]
    sorted_scores = sorted(scores, reverse=True)
    self_score = scores[viewer]
    gap_to_above = (sorted_scores[self_rank - 2] - self_score) if self_rank > 1 else 0
    gap_to_below = (self_score - sorted_scores[self_rank]) if self_rank < 4 else 0
    gap_to_first = sorted_scores[0] - self_score
    gap_to_fourth = self_score - sorted_scores[3]

    phase = "early" if turn <= 5 else "mid" if turn <= 11 else "late"
    is_all_last = bool(board.get("is_all_last", False))
    is_south_late = (bakaze == "S" and kyoku_0 >= 6) or is_all_last

    dora_indicators = [str(x) for x in board.get("dora_indicators") or []]
    dora_tids = [tile_to_34(dora_next(ind)) for ind in dora_indicators]

    tehai = [int(x) for x in board.get("self_tehai") or [0] * 34]
    akas = [int(x) for x in board.get("self_akas") or [0, 0, 0]]
    melds = _self_melds_for_calculator(self_player)
    meld_count = len(melds)
    is_menzen = all(m["type"] == "ankan" for m in melds)
    meld_tile_counts = [0] * 34
    for m in melds:
        for t in m["tiles"]:
            meld_tile_counts[tile_to_34(t)] += 1

    self_shanten = _shanten_exact(tehai, meld_count)
    self_dora_count = _count_hand_dora(tehai, akas, melds, dora_tids)

    remaining, total_visible, _ = compute_visibility(board)
    frame_step = decision.get("frame_step", frame.get("step"))
    genbutsu_map = compute_post_riichi_and_same_turn_genbutsu(
        frames, int(frame_step) if isinstance(frame_step, int) else None, board
    )
    self_kawa_tids = {
        tile_to_34(item["tile"])
        for item in (self_player.get("kawa") or [])
        if isinstance(item, dict) and isinstance(item.get("tile"), str)
    }

    belief = decision.get("belief")
    threats = extract_threats(board, turn, dora_tids, genbutsu_map, belief)

    chosen_action = int(decision["chosen_action"])
    best_action = int(decision["top1_action"])
    chosen_prob = float(decision.get("chosen_prob", 0.0))
    best_prob = float(decision.get("top1_prob", 0.0))
    category = _classify_decision_category(chosen_action, best_action, ev_type)

    eval_kwargs = dict(
        tehai=tehai,
        akas=akas,
        melds=melds,
        meld_tile_counts=meld_tile_counts,
        remaining=remaining,
        total_visible=total_visible,
        self_kawa_tids=self_kawa_tids,
        dora_indicators=dora_indicators,
        dora_tids=dora_tids,
        threats=threats,
        genbutsu_map=genbutsu_map,
        bakaze=bakaze,
        jikaze=jikaze,
        oya=oya,
        honba=honba,
        kyotaku=kyotaku,
    )

    called_tile = str(ev.get("pai", "")) if ev_type == "dahai" else ""
    chosen_info: dict[str, Any]
    best_info: dict[str, Any]

    def _eval_action(act: int, prob: float, other_act: int) -> dict[str, Any]:
        if is_discard_action(act):
            return evaluate_discard_option(action=act, prob=prob, **eval_kwargs)
        if act == 37:
            pref = other_act if is_discard_action(other_act) else None
            riichi_disc = _evaluate_best_riichi_discard(preferred_action=pref, **eval_kwargs)
            return {
                "action": 37,
                "kind": "riichi",
                "label": "立直",
                "prob": round(prob, 4),
                "riichi_discard": riichi_disc,
            }
        if act == 45:
            return _evaluate_pass_option(
                tehai=tehai,
                akas=akas,
                melds=melds,
                meld_tile_counts=meld_tile_counts,
                remaining=remaining,
                dora_tids=dora_tids,
                bakaze=bakaze,
                jikaze=jikaze,
                prob=prob,
            )
        if act == 42 and ev_type != "dahai":
            return _evaluate_self_kan_option(tehai=tehai, melds=melds, prob=prob)
        if is_call_action(act) and called_tile:
            return _evaluate_call_option(
                action=act, called_tile=called_tile, prob=prob, **eval_kwargs
            )
        return {
            "action": act,
            "kind": action_kind(act),
            "label": action_label(act),
            "prob": round(prob, 4),
        }

    chosen_info = _eval_action(chosen_action, chosen_prob, best_action)
    best_info = _eval_action(best_action, best_prob, chosen_action)

    # Compute optimal discard baseline for own-turn discard comparisons
    min_possible_shanten = self_shanten
    if is_discard_action(chosen_action) or is_discard_action(best_action):
        best_sh = 8
        for tid in range(34):
            if tehai[tid] <= 0:
                continue
            after = list(tehai)
            after[tid] -= 1
            best_sh = min(best_sh, _shanten_exact(after, meld_count))
        min_possible_shanten = best_sh

    # Strip private _raw_waits before returning JSON-safe evidence
    public_threats = [{k: v for k, v in t.items() if not k.startswith("_")} for t in threats]
    riichi_opps = [t for t in public_threats if t["riichi"]]
    high_threats = [t for t in public_threats if t["danger_level"] == "high"]

    return {
        "context": {
            "kyoku_label": str(decision.get("kyoku_label") or frame.get("kyoku_label") or ""),
            "bakaze": bakaze,
            "jikaze": jikaze,
            "is_oya": viewer == oya,
            "honba": honba,
            "kyotaku": kyotaku,
            "turn": turn,
            "tiles_left": tiles_left,
            "phase": phase,
            "scores": scores,
            "self_score": self_score,
            "self_rank": self_rank,
            "gap_to_above": gap_to_above,
            "gap_to_below": gap_to_below,
            "gap_to_first": gap_to_first,
            "gap_to_fourth": gap_to_fourth,
            "is_all_last": is_all_last,
            "is_south_late": is_south_late,
            "is_menzen": is_menzen,
            "open_meld_count": sum(1 for m in melds if m["type"] != "ankan"),
            "self_shanten": self_shanten,
            "min_possible_shanten": min_possible_shanten,
            "self_dora_count": self_dora_count,
            "dora_tiles_cn": [tile_id_to_cn(tid) for tid in dora_tids],
            "has_belief": belief is not None,
            "riichi_count": len(riichi_opps),
            "high_threat_count": len(high_threats),
            "trigger_event": ev_type,
            "called_tile_cn": tile_str_to_cn(called_tile) if called_tile else None,
        },
        "action_pair": {
            "category": category,
            "severity": str(decision.get("severity", "")),
            "chosen": chosen_info,
            "best": best_info,
            "prob_gap": round(best_prob - chosen_prob, 4),
        },
        "threats": public_threats,
    }
