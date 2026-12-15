"""Built-in tile-efficiency (牌效) heuristic model.

This is not a neural network: it scores every legal action by the shanten
number and ukeire (number of live improving tiles) of the resulting hand, and
exposes a softmax distribution so the advisor overlay can show it next to the
learned models.

The heuristic is deliberately written on top of `libriichi`'s Python
`PlayerState` plus the public snapshot, so it works without rebuilding the Rust
extension and stays consistent with the engine's legal action mask.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from mahjong.shanten import Shanten

from ..features import OBS_VERSION

ACTION_SPACE = 46

_TILE_NAMES: tuple[str, ...] = tuple(
    [f"{n}{suit}" for suit in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
)
_TILE_ID: dict[str, int] = {name: index for index, name in enumerate(_TILE_NAMES)}
_TILE_ID.update({"5mr": 4, "5pr": 13, "5sr": 22})

_RED_ACTION_TILE = {34: 4, 35: 13, 36: 22}

#: Softmax temperature used to turn action scores into advisor probabilities.
_TEMPERATURE = 1.5


def tile_to_34(tile: str) -> int:
    tile = str(tile)
    if tile in _TILE_ID:
        return _TILE_ID[tile]
    base = tile.rstrip("r")
    return _TILE_ID[base]


def _action_tile(action: int) -> int | None:
    if 0 <= action <= 33:
        return action
    return _RED_ACTION_TILE.get(action)


def _shanten(counts: list[int]) -> int:
    return int(Shanten.calculate_shanten(counts))


class HeuristicEngine:
    """Tile-efficiency policy implemented in pure Python."""

    kind = "heuristic"
    version = OBS_VERSION
    deterministic = True

    def __init__(self, name: str = "牌效启发式") -> None:
        self.name = name
        self.device = "cpu"

    # ------------------------------------------------------------- evaluation

    def _remaining_tiles(self, table: Any, player_id: int, tehai: list[int]) -> list[int]:
        """Copies of every tile type not visible to this player."""
        seen = [0] * 34
        for tile_id, count in enumerate(tehai):
            seen[tile_id] += int(count)
        try:
            snapshot = json.loads(table.snapshot(False, player_id))
        except Exception:
            snapshot = {}
        for player in snapshot.get("players", []):
            for item in player.get("kawa") or []:
                if not isinstance(item, dict):
                    continue
                # A discarded tile that was called also appears in the meld;
                # only count it once.
                if item.get("called") is not None:
                    continue
                tile = item.get("tile")
                if isinstance(tile, str):
                    seen[tile_to_34(tile)] += 1
            for meld in player.get("fuuro") or []:
                for tile in meld or []:
                    seen[tile_to_34(str(tile))] += 1
            for tile in player.get("ankan") or []:
                seen[tile_to_34(str(tile))] += 1
        for tile in snapshot.get("dora_indicators") or []:
            seen[tile_to_34(str(tile))] += 1
        return [max(0, 4 - min(4, count)) for count in seen]

    @staticmethod
    def _ukeire(counts: list[int], shanten: int, remaining: list[int]) -> int:
        total = 0
        for tile_id in range(34):
            if counts[tile_id] >= 4 or remaining[tile_id] <= 0:
                continue
            waiting = list(counts)
            waiting[tile_id] += 1
            if _shanten(waiting) < shanten:
                total += remaining[tile_id]
        return total

    def _call_options(self, state: Any, mask: list[bool], remaining: list[int]) -> dict[int, int]:
        """Shanten after calling chi/pon for each legal call action."""
        options: dict[int, int] = {}
        tehai = [int(count) for count in state.tehai]
        kawa = state.last_kawa_tile()
        kawa_id = tile_to_34(kawa) if kawa else None
        consumed_map: dict[int, list[int]] = {}
        if mask[38] and kawa_id is not None:
            consumed_map[38] = [kawa_id + 1, kawa_id + 2]  # chi_low: tau + 1,2
        if mask[39] and kawa_id is not None:
            consumed_map[39] = [kawa_id - 1, kawa_id + 1]
        if mask[40] and kawa_id is not None:
            consumed_map[40] = [kawa_id - 2, kawa_id - 1]
        if mask[41] and kawa_id is not None:
            consumed_map[41] = [kawa_id, kawa_id]
        for action, consumed in consumed_map.items():
            counts = list(tehai)
            possible = True
            for tile_id in consumed:
                if not 0 <= tile_id < 34 or counts[tile_id] <= 0:
                    possible = False
                    break
                counts[tile_id] -= 1
            if not possible:
                continue
            options[action] = _shanten(counts)
        return options

    def _scores(self, table: Any, player_id: int) -> tuple[np.ndarray, np.ndarray]:
        state = table.player_state(player_id)
        _, raw_mask = state.encode_obs(OBS_VERSION, False)
        mask = np.asarray(raw_mask, dtype=bool)
        legal = [int(action) for action in np.where(mask)[0]]

        scores = np.full(ACTION_SPACE, -1e9, dtype=np.float64)
        for action in legal:
            scores[action] = 0.0

        if mask[43]:  # agari always dominates
            scores[43] = 100.0

        tehai = [int(count) for count in state.tehai]
        remaining = self._remaining_tiles(table, player_id, tehai)

        # Discards (own turn): shanten after discard, then ukeire.
        discard_actions = [action for action in legal if 0 <= action <= 36]
        best_discard = -1e9
        if discard_actions:
            for action in discard_actions:
                tile_id = _action_tile(action)
                if tile_id is None or tehai[tile_id] <= 0:
                    continue
                after = list(tehai)
                after[tile_id] -= 1
                shanten = _shanten(after)
                ukeire = self._ukeire(after, shanten, remaining)
                score = -shanten * 12.0 + ukeire * 0.25
                if action >= 34:
                    # Keep a red five when the normal five is equally good.
                    score -= 0.3
                scores[action] = score
                best_discard = max(best_discard, score)

        if mask[37]:  # riichi
            if best_discard > -1e8:
                scores[37] = best_discard + 5.0
            else:
                scores[37] = 50.0

        # Calls only happen when no discard is offered (response window).
        if not discard_actions:
            current_shanten = _shanten(tehai)
            if mask[45]:  # pass
                scores[45] = -current_shanten * 12.0
            call_shanten = self._call_options(state, list(mask), remaining)
            for action, shanten in call_shanten.items():
                if mask[43]:
                    continue
                # Opening the hand costs the chance to riichi, so only call
                # when it actually lowers the shanten.
                scores[action] = -shanten * 12.0 - 0.8

        return scores, mask

    def evaluate(self, table: Any, player_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(probs, mask)` where illegal action probabilities are zero."""
        scores, mask = self._scores(table, player_id)
        legal = np.where(mask)[0]
        probs = np.zeros(ACTION_SPACE, dtype=np.float64)
        if legal.size == 0:
            return probs, mask
        values = np.asarray([scores[a] for a in legal], dtype=np.float64)
        # Clamp extreme differences so a single forced action does not produce
        # NaNs while still keeping a clear argmax.
        values = np.clip(values, -1e6, 1e6)
        values = values - values.max()
        exp = np.exp(values / _TEMPERATURE)
        total = float(exp.sum())
        if total <= 0 or not np.isfinite(total):
            probs[legal] = 1.0 / legal.size
        else:
            probs[legal] = exp / total
        return probs, mask

    def choose_action(self, table: Any, player_id: int) -> int:
        probs, mask = self.evaluate(table, player_id)
        legal = np.where(mask)[0]
        if legal.size == 0:
            return ACTION_SPACE - 1
        # np.argmax returns the first index on ties, which is deterministic.
        return int(legal[int(np.argmax(probs[legal]))])

    def policy_action(self, table: Any, player_id: int) -> str:
        state = table.player_state(player_id)
        cans = state.last_cans
        kan_tile = None
        action = self.choose_action(table, player_id)
        if action == 42:
            candidates = list(state.ankan_candidates()) + list(state.kakan_candidates())
            if candidates:
                kan_tile = candidates[0]
        elif action == 41:
            pass
        return table.action_to_mjai(player_id, action, kan_tile)

    def react_batch(self, *args: Any, **kwargs: Any):  # pragma: no cover - defensive
        raise NotImplementedError("Use HeuristicEngine.policy_action / evaluate")
