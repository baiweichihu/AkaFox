"""Human player performance statistics aggregated from local Playground replays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .replay_analysis import grade_for_rating

_SUIT_ORD = {"m": 0, "p": 1, "s": 2, "E": 3, "S": 4, "W": 5, "N": 6, "P": 7, "F": 8, "C": 9}


def _win_tier(points: int, is_dealer: bool) -> str | None:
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


def _tile_order_key(t: str) -> tuple[int, int, int]:
    if t in _SUIT_ORD:
        return (_SUIT_ORD[t], 0, 0)
    if len(t) >= 2 and t[0].isdigit():
        return (_SUIT_ORD.get(t[1], 99), int(t[0]), 0 if t.endswith("r") else 1)
    return (99, 0, 0)


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def compute_human_stats(root: Path) -> dict[str, Any]:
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

    if root.exists():
        for path in sorted(root.glob("*.json")):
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
                recent_games.append(
                    {
                        "rank": game_rank,
                        "score": int(scores[pid]) if len(scores) == 4 else 0,
                        "title": game_title,
                        "created_at": created_at,
                    }
                )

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
                    tiles = (
                        sorted(consumed + ([pai] if pai else []))
                        if kind != "chi"
                        else ([pai] + consumed if pai else consumed)
                    )
                    k_melds.append(
                        {
                            "type": m_type,
                            "tiles": tiles,
                            "called_tile": pai or None,
                            "from_who": int(target_who) if isinstance(target_who, int) else None,
                        }
                    )
                elif kind == "ankan" and actor == pid:
                    consumed = list(ev.get("consumed") or [])
                    for c in consumed:
                        if c in k_hand:
                            k_hand.remove(c)
                    k_melds.append(
                        {
                            "type": "ankan",
                            "tiles": consumed,
                            "called_tile": None,
                            "from_who": None,
                        }
                    )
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
                                closed.sort(key=_tile_order_key)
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

            analyses = data.get("analyses") or {}
            matching = [
                rep
                for rep in analyses.values()
                if isinstance(rep, dict)
                and int(rep.get("target_seat", -1)) == pid
                and int(rep.get("total_decisions", 0)) > 0
            ]
            if matching:
                rep = matching[-1]
                dec_n = int(rep["total_decisions"])
                analyzed_replays += 1
                analyzed_decisions += dec_n
                weighted_rating_sum += float(rep.get("rating", 0.0)) * dec_n

    recent_games.sort(key=lambda g: g["created_at"])
    recent_ranks = recent_games[-10:]
    rating = round(weighted_rating_sum / analyzed_decisions, 1) if analyzed_decisions > 0 else None
    grade = grade_for_rating(rating) if rating is not None else None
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
