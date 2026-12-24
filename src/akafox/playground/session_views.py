"""Pure event-stream projections for live GameSession board & final standings."""

from __future__ import annotations

from typing import Any

from .rules import rule_set_label


def current_kyoku_slice(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    start = 0
    for index, event in enumerate(events):
        if event.get("type") == "start_kyoku":
            start = index
    return events[start:]


def build_melds_detail(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Per-seat meld metadata derived from the current kyoku's MJAI events."""
    melds: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    for event in current_kyoku_slice(events):
        kind = event.get("type")
        actor = event.get("actor")
        if not isinstance(actor, int) or not 0 <= actor < 4:
            continue
        pai = event.get("pai")
        if kind in ("chi", "pon", "daiminkan"):
            consumed = [str(tile) for tile in event.get("consumed") or []]
            tiles = consumed + ([pai] if isinstance(pai, str) else [])
            target = event.get("target")
            from_rel = (target - actor) % 4 if isinstance(target, int) else None
            melds[actor].append(
                {"type": kind, "tiles": tiles, "called": pai, "from_rel": from_rel}
            )
        elif kind == "ankan":
            consumed = [str(tile) for tile in event.get("consumed") or []]
            tiles = consumed if len(consumed) == 4 else ([pai] * 4 if isinstance(pai, str) else [])
            called = consumed[0] if consumed else (pai if isinstance(pai, str) else None)
            melds[actor].append({"type": kind, "tiles": tiles, "called": called, "from_rel": None})
        elif kind == "kakan":
            consumed = [str(tile) for tile in event.get("consumed") or []]
            if isinstance(pai, str) and consumed:
                tiles = consumed + [pai]
            elif isinstance(pai, str):
                tiles = [pai] * 4
            else:
                tiles = consumed
            called = pai if isinstance(pai, str) else None
            base = called.rstrip("r") if called else ""
            upgraded = False
            for existing in melds[actor]:
                if (
                    existing["type"] == "pon"
                    and existing["tiles"]
                    and existing["tiles"][0].rstrip("r") == base
                ):
                    existing["type"] = "kakan"
                    existing["tiles"] = list(existing["tiles"]) + ([called] if called else [])
                    upgraded = True
                    break
            if not upgraded:
                melds[actor].append({"type": kind, "tiles": tiles, "called": called, "from_rel": None})
    return melds


def compute_kawa_called_slots(events: list[dict[str, Any]]) -> list[set[int]]:
    """Indices of each seat's river tiles actually called away (`chi`/`pon`/`daiminkan`)."""
    counts = [0, 0, 0, 0]
    called: list[set[int]] = [set(), set(), set(), set()]
    last_discarder: int | None = None
    for event in current_kyoku_slice(events):
        kind = event.get("type")
        actor = event.get("actor")
        if kind == "dahai" and isinstance(actor, int) and 0 <= actor < 4:
            counts[actor] += 1
            last_discarder = actor
        elif kind in ("chi", "pon", "daiminkan"):
            target = event.get("target")
            tid = int(target) if isinstance(target, int) else last_discarder
            if tid is not None and 0 <= tid < 4 and counts[tid] > 0:
                called[tid].add(counts[tid] - 1)
    return called


def build_final_result(
    *,
    rule_set: str,
    length: int,
    starting_points: int,
    scores: list[int],
    seat_labels: list[str],
) -> dict[str, Any]:
    order = sorted(range(4), key=lambda pid: (-scores[pid], pid))
    ranking = [
        {
            "rank": rank,
            "player_id": pid,
            "label": seat_labels[pid] or f"P{pid}",
            "score": scores[pid],
            "delta": scores[pid] - starting_points,
        }
        for rank, pid in enumerate(order, start=1)
    ]
    return {
        "rule_set": rule_set,
        "rule_set_label": rule_set_label(rule_set),
        "length": length,
        "starting_points": starting_points,
        "scores": scores,
        "ranking": ranking,
    }
