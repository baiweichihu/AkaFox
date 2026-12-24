"""A single interactive table: seats, autoplay, human input and undo/redo.

`InteractiveTable` is a pure engine with no notion of who plays which seat, so
this module owns all of that: which seats are human, which model plays which
seat, how far the AI is allowed to run, and how a client is allowed to see the
state. Everything the client receives goes through `client_state()`, which is
the only place that decides whether hidden information is included.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Iterable

import libriichi
from mahjong.shanten import Shanten

from ..features import OBS_VERSION
from . import settlement as settlement_mod
from .rules import (
    DEFAULT_RULE_SET,
    RULE_FIELDS,
    RULE_SETS,
    RuleError,
    normalize_rules as _normalize_rules,
    rule_set_label,
)
from .advisor import (
    ACTION_SPACE,
    Advisor,
    action_kind,
    action_label,
    consensus,
    policy_action,
    tsumogiri_action,
)

log = logging.getLogger("akafox.playground.session")

#: Seconds to wait between two AI decisions.
SPEEDS: dict[str, float] = {"instant": 0.0, "fast": 0.16, "normal": 0.7, "slow": 1.8}
# Extra pause after client finishes animations; kept at 0 for fast/normal so turns feel crisp.
THINK_DELAYS: dict[str, float] = {"instant": 0.0, "fast": 0.0, "normal": 0.0, "slow": 0.25}
DEFAULT_SPEED = "normal"

SEAT_KINDS = ("human", "model", "tsumogiri")

#: Default rule set for the playground. Presets live in `rules.py`.
DEFAULT_RULES: dict[str, Any] = dict(RULE_SETS[DEFAULT_RULE_SET]["rules"])
KNOWN_RULES = frozenset(field["key"] for field in RULE_FIELDS)


def normalize_rules(
    rules: dict[str, Any] | None = None,
    rule_set: str | None = None,
) -> tuple[str, dict[str, Any]]:
    try:
        return _normalize_rules(rule_set, rules)
    except RuleError as exc:
        raise SessionError(str(exc)) from exc


class SessionError(RuntimeError):
    """Raised for illegal client requests (wrong turn, nothing to undo, ...)."""


@dataclass
class SeatConfig:
    kind: str
    model_id: str | None = None
    label: str = ""

    def to_dict(self, player_id: int) -> dict[str, Any]:
        return {
            "player_id": player_id,
            "kind": self.kind,
            "model_id": self.model_id,
            "label": self.label,
        }


class GameSession:
    """Owns one `InteractiveTable` and the policies sitting at its four seats."""

    def __init__(
        self,
        session_id: str,
        seats: Iterable[SeatConfig],
        registry: Any,
        human_seat: int | None = 0,
        seed: tuple[int, int] | None = None,
        length: int = 8,
        speed: str = DEFAULT_SPEED,
        god_view: bool = False,
        advisor_models: list[str] | None = None,
        advisor: Advisor | None = None,
        rule_set: str | None = None,
        rules: dict[str, Any] | None = None,
        paused: bool = False,
    ) -> None:
        self.id = session_id
        self.registry = registry
        self.seats = list(seats)
        if len(self.seats) != 4:
            raise SessionError(f"expected 4 seats, got {len(self.seats)}")
        if human_seat is not None and not 0 <= human_seat < 4:
            raise SessionError("human_seat must be 0..3")
        if speed not in SPEEDS:
            raise SessionError(f"unknown speed: {speed}")

        self.human_seat = human_seat
        self.seed = seed
        self.length = length
        self.speed = speed
        self.god_view = god_view
        self.paused = bool(paused)
        self.advisor_open: bool = False
        self._latest_belief: dict[str, Any] | None = None
        self._belief_key: tuple[int, str] | None = None
        self._belief_ver: int = 0
        self.advisor_models = list(advisor_models or [])
        self.advisor = advisor or Advisor(registry)
        self.rule_set, self.rules = normalize_rules(rules, rule_set)

        self.lock = asyncio.Lock()
        self._wakeup = asyncio.Event()

        for seat in self.seats:
            if seat.kind == "model" and not seat.model_id:
                raise SessionError("model seats require a model_id")
            if seat.kind not in SEAT_KINDS:
                raise SessionError(f"unknown seat kind: {seat.kind}")
            if seat.kind == "model":
                self.registry.pin(seat.model_id)
            if not seat.label:
                seat.label = self._default_label(seat)

        self.records: list[dict[int, str]] = []
        self.redo_records: list[dict[int, str]] = []
        self.events_log: list[list[dict]] = []
        self.opening_events: list[dict] = []
        # Events emitted by `poll()` when resuming after a paused kyoku end
        # (start_kyoku, haipai, ...). They are prepended to the next record's
        # event batch so the replay stays event-for-event identical.
        self._carry_events: list[dict] = []
        self._step_events: list[dict] = []
        self._merged_last_events: list[dict] | None = None
        self._table: Any = None
        self.result: dict[str, Any] = {}
        self.pending_settlement: dict[str, Any] | None = None
        self._replay_saved: bool = False
        self._ai_reactions: dict[int, str] = {}
        self._priority_cache: dict[int, int] = {}
        self.state_seq: int = 0
        self._client_ready_seq: int = -1
        self._client_ready_event = asyncio.Event()
        self._reset()

    # ------------------------------------------------------------------ setup

    def _default_label(self, seat: SeatConfig) -> str:
        if seat.kind == "human":
            return "人类"
        if seat.kind == "tsumogiri":
            return "摸切"
        try:
            return self.registry.resolve(seat.model_id).label
        except KeyError:
            return str(seat.model_id)

    def _new_table(self):
        seed = self.seed or _random_seed()
        self.seed = seed
        return libriichi.arena.InteractiveTable(
            length=self.length,
            seed=seed,
            init_scores=[int(self.rules["starting_points"])] * 4,
            negative_points_continue=bool(self.rules["negative_points_continue"]),
            pause_on_kyoku_end=True,
            aka_dora=bool(self.rules["aka_dora"]),
        )

    def _clear_decision_cache(self) -> None:
        self._ai_reactions.clear()
        self._priority_cache.clear()

    def _reset(self) -> None:
        self.records = []
        self.redo_records = []
        self.events_log = []
        self._carry_events = []
        self._step_events = []
        self._merged_last_events = None
        self._latest_belief = None
        self._belief_key = None
        self.pending_settlement = None
        self._replay_saved = False
        self.state_seq = 0
        self._clear_decision_cache()
        self._table = self._new_table()
        self.result = json.loads(self._table.poll())
        self.opening_events = list(self.result["events"])

    @property
    def table(self):
        return self._table

    # ------------------------------------------------------------------ state

    @property
    def ended(self) -> bool:
        return self.result.get("status") == "ended"

    @property
    def actors(self) -> list[int]:
        return [int(pid) for pid in self.result.get("actors", [])]

    @property
    def viewer(self) -> int:
        return self.human_seat if self.human_seat is not None else 0

    @property
    def human_to_act(self) -> bool:
        """True only when the human's decision is actually next.

        In a call window (ron / pon / kan / chi from a discard), reactions are
        resolved in priority order 和 > 碰/杠 > 吃. A human who can only chi is
        not asked while a higher-priority seat's AI decides to pon; that call
        cancels the chi decision right instead.
        """
        if self.human_seat is None or self.human_seat not in self.actors:
            return False
        human = int(self.human_seat)
        tier = self._actor_priority(human)
        for pid in self.actors:
            if pid == human:
                continue
            if self._actor_priority(pid) < tier and not self._is_pass(self._ai_reaction(pid)):
                return False
        return True

    @property
    def status(self) -> str:
        if self.pending_settlement is not None:
            return "settlement"
        if self.ended:
            return "ended"
        return "waiting_human" if self.human_to_act else "acting"

    # --------------------------------------------------- reaction priority

    def _actor_priority(self, pid: int) -> int:
        """Lower is higher priority: 0 ron/tsumo, 1 pon/kan, 2 chi, 3 turn."""
        cached = self._priority_cache.get(pid)
        if cached is not None:
            return cached
        cans = self._table.player_state(pid).last_cans
        if cans.can_ron_agari or cans.can_tsumo_agari:
            tier = 0
        elif cans.can_pon or cans.can_daiminkan:
            tier = 1
        elif cans.can_chi:
            tier = 2
        else:
            tier = 3
        self._priority_cache[pid] = tier
        return tier

    @staticmethod
    def _is_pass(text: str) -> bool:
        try:
            return json.loads(text).get("type") == "none"
        except (TypeError, ValueError):
            return False

    def _ai_reaction(self, pid: int) -> str:
        cached = self._ai_reactions.get(pid)
        if cached is None:
            cached = self._decide(pid)
            self._ai_reactions[pid] = cached
        return cached

    # ------------------------------------------------------------- advancing

    def _record(self, reactions: dict[int, str], result: dict[str, Any], keep_redo: bool) -> None:
        self.records.append(reactions)
        step_events = list(result["events"])
        events = list(step_events)
        if self._carry_events:
            events = self._carry_events + events
            self._carry_events = []
        self._step_events = step_events
        self._merged_last_events = None
        self.events_log.append(events)
        self.result = result
        self.state_seq += 1
        if not keep_redo:
            self.redo_records = []
        self._clear_decision_cache()
        self._maybe_settlement(events)

    def _maybe_settlement(self, batch: list[dict]) -> None:
        """Builds a result card when this batch closed a kyoku."""
        if not any(event.get("type") == "end_kyoku" for event in batch):
            return
        events: list[dict] = []
        try:
            # `poll()` / `step()` redact opponent hands to `"?"`, so pull the full
            # unmasked engine log when available so tenpai / kyuushu / win hands resolve.
            raw_log = json.loads(self._table.export_mjai_log())
            if isinstance(raw_log, list) and raw_log:
                events = raw_log
        except Exception:
            events = []
        if not events:
            events = list(self.opening_events)
            for entry in self.events_log:
                events.extend(entry)
        kyoku_events = settlement_mod.last_kyoku_events(events)
        if not kyoku_events:
            return
        try:
            payload = settlement_mod.analyze_kyoku(kyoku_events)
        except Exception:  # display data must never break the game loop
            log.exception("failed to build settlement for session %s", self.id)
            return
        payload["id"] = f"{len(self.records)}:{payload.get('kyoku', 0)}"
        self._latest_belief = None
        self._belief_key = None
        self.pending_settlement = payload

    def acknowledge_settlement(self) -> bool:
        """Dismisses the result card and advances the table into the next kyoku."""
        if self.pending_settlement is None:
            return False
        settled = self.pending_settlement
        self.pending_settlement = None
        # One-kyoku mode ends immediately after any winning hand (regardless of 30,000 return rule).
        if self.length == 1 and settled.get("kind") == "hora":
            scores = list(settled.get("scores_after") or self.result.get("scores") or [0, 0, 0, 0])
            self.result = {
                "status": "ended",
                "events": [],
                "actors": [],
                "scores": [int(s) for s in scores],
            }
            self.state_seq += 1
            self._clear_decision_cache()
            return True
        # The engine pauses right after `end_kyoku`, so the table still shows
        # the finished kyoku while the result card is open. Only now do we let
        # it transition to the next kyoku (or end the game).
        if self.result.get("status") == "kyoku_end":
            resumed = json.loads(self._table.poll())
            self._carry_events.extend(resumed["events"])
            self.result = resumed
            self._clear_decision_cache()
        self.state_seq += 1
        return True

    def _decide(self, player_id: int) -> str:
        seat = self.seats[player_id]
        if seat.kind == "tsumogiri":
            return tsumogiri_action(self._table, player_id)
        engine = self.registry.load(seat.model_id)
        return policy_action(self._table, engine, player_id)

    def step_ai(self) -> bool:
        """Advances one decision point when no human is involved.

        Returns False when the table is waiting for the human (or is over), so the
        caller knows to stop looping. When the human only holds a lower-priority
        response (e.g. chi while an AI can pon), only the higher-priority AI
        seats react; a declaration immediately cancels the human's decision.
        """
        if self.ended or self.human_to_act:
            return False
        actors = self.actors
        if not actors:
            return False
        human = self.human_seat
        if human is not None and human in actors:
            human_tier = self._actor_priority(int(human))
            reacting = [
                pid
                for pid in actors
                if pid != human and self._actor_priority(pid) < human_tier
            ]
            reactions = {pid: self._ai_reaction(pid) for pid in reacting}
        else:
            reactions = {pid: self._ai_reaction(pid) for pid in actors}
        result = json.loads(self._table.step(reactions))
        self._record(reactions, result, keep_redo=False)
        return True

    def submit_human(self, payload: dict[str, Any]) -> None:
        """Applies a human action (`{"action": idx}`, `{"mjai": {...}}`, or kan)."""
        if self.human_seat is None:
            raise SessionError("this session has no human seat")
        if self.ended:
            raise SessionError("the game has already ended")
        human = self.human_seat
        if human not in self.actors:
            raise SessionError("it is not the human seat's turn now")
        if not self.human_to_act:
            raise SessionError("a higher-priority decision is pending")

        if "action" in payload and int(payload["action"]) == 37 and payload.get("discard"):
            self._submit_riichi(payload)
            return

        text = self._action_to_mjai(payload)
        self._apply_human_action(text)

    def _apply_human_action(self, text: str) -> None:
        human = int(self.human_seat)
        human_tier = self._actor_priority(human)
        human_passes = self._is_pass(text)
        reactions: dict[int, str] = {}
        for pid in self.actors:
            if pid == human:
                continue
            tier = self._actor_priority(pid)
            if tier < human_tier:
                # These seats passed already; human_to_act would be false otherwise.
                continue
            if tier == human_tier or human_passes:
                reactions[pid] = self._ai_reaction(pid)
            # A lower-priority AI seat loses its decision right when the human acts.
        reactions[human] = text
        result = json.loads(self._table.step(reactions))
        self._record(reactions, result, keep_redo=False)

    def _submit_riichi(self, payload: dict[str, Any]) -> None:
        """Declares riichi and discards the chosen tile in one request.

        The engine models riichi as two decision points (`reach`, then a
        restricted discard), so the client sends both together; this keeps the
        UI's pending-riichi selection atomic while the recorded steps still
        replay exactly.
        """
        discard = str(payload["discard"])
        legal = self.legal_actions()
        if not legal:
            raise SessionError("riichi is not available now")
        discard_actions = {
            action["action"]: action
            for action in legal["actions"]
            if action["kind"] in ("discard", "discard_aka")
        }
        valid = set(legal.get("riichi_discards") or [])
        target = next(
            (
                action
                for index, action in discard_actions.items()
                if index in valid and action["mjai"].get("pai") == discard
            ),
            None,
        )
        if target is None:
            raise SessionError(f"cannot declare riichi while discarding {discard}")

        self._apply_human_action(self._action_to_mjai({"action": 37}))
        reach_step_events = list(self._step_events)

        follow = self.legal_actions()
        if not follow:
            raise SessionError("riichi discard is no longer available")
        chosen = next(
            (
                action
                for action in follow["actions"]
                if action["kind"] in ("discard", "discard_aka")
                and action["mjai"].get("pai") == discard
            ),
            None,
        )
        if chosen is None:
            raise SessionError(f"cannot discard {discard} after declaring riichi")
        self._apply_human_action(json.dumps(chosen["mjai"], ensure_ascii=False))
        # Preserve the `reach` declaration event from step 1 alongside the
        # immediate `dahai` step (without re-sending already-presented carry events).
        self._merged_last_events = reach_step_events + list(self._step_events)

    def _action_to_mjai(self, payload: dict[str, Any]) -> str:
        human = int(self.human_seat)
        if "mjai" in payload and payload["mjai"] is not None:
            mjai = payload["mjai"]
            return mjai if isinstance(mjai, str) else json.dumps(mjai)
        if "action" not in payload:
            raise SessionError("payload must contain either `action` or `mjai`")
        action = int(payload["action"])
        if not 0 <= action < ACTION_SPACE:
            raise SessionError(f"action out of range: {action}")
        kan_tile = payload.get("kan_tile")
        return self._table.action_to_mjai(human, action, kan_tile)

    # --------------------------------------------------------- forced actions

    def _forced_discard(self) -> dict[str, Any] | None:
        """Single legal discard the human cannot avoid after riichi.

        Once riichi is in effect the seat simply tsumogiris until something
        worth a decision comes up (a kan, or a winning tile). Those cases add
        extra legal actions, so a mask with exactly one discard is the
        unambiguous "nothing to decide" signal.
        """
        if self.human_seat is None or self.ended or not self.human_to_act:
            return None
        human = self.human_seat
        state = self._table.player_state(human)
        if not (state.self_riichi_accepted or state.self_riichi_declared):
            return None
        if state.last_cans.can_kan:
            return None
        _, mask = state.encode_obs(OBS_VERSION, False)
        legal = [index for index in range(ACTION_SPACE) if mask[index]]
        if len(legal) != 1:
            return None
        kind = action_kind(legal[0])
        if kind not in ("discard", "discard_aka"):
            return None
        return {
            "action": legal[0],
            "kind": kind,
            "label": action_label(legal[0]),
            "mjai": json.loads(self._table.action_to_mjai(human, legal[0])),
        }

    def forced_human_action(self) -> int | None:
        """The 46-dim action the human is forced into, if any."""
        forced = self._forced_discard()
        return None if forced is None else int(forced["action"])

    def step_forced_human(self) -> bool:
        """Plays a forced riichi tsumogiri without waiting for the human."""
        forced = self._forced_discard()
        if forced is None:
            return False
        self.submit_human({"mjai": json.dumps(forced["mjai"], ensure_ascii=False)})
        return True

    # -------------------------------------------------------------- undo/redo

    def _replay(self, upto: int) -> tuple[Any, dict[str, Any], list[list[dict]], list[dict]]:
        """Replays the first `upto` recorded decision points from the seed."""
        table = self._new_table()
        result = json.loads(table.poll())
        opening = list(result["events"])
        events_log: list[list[dict]] = []
        carry: list[dict] = []
        for i in range(upto):
            if result.get("status") == "kyoku_end":
                resumed = json.loads(table.poll())
                carry.extend(resumed["events"])
                result = resumed
            result = json.loads(table.step(self.records[i]))
            events_log.append(carry + list(result["events"]))
            carry = []
        return table, result, events_log, opening

    def _rebuild(self, upto: int) -> None:
        table, result, events_log, opening = self._replay(upto)
        self._table = table
        self.result = result
        self.events_log = events_log
        self.opening_events = opening
        self._carry_events = []
        self._step_events = list(events_log[-1]) if events_log else []
        self._merged_last_events = None
        self.pending_settlement = None
        self._replay_saved = False
        self.state_seq += 1
        self._clear_decision_cache()
        self.records = self.records[:upto]
        if result.get("status") == "kyoku_end":
            self._maybe_settlement(events_log[-1] if events_log else opening)

    def _human_decision_points(self) -> list[int]:
        """Indices of records after which the human actually had to decide.

        Forced riichi tsumogiri points are replayed automatically by the
        autoplay loop, and response points where a higher-priority AI seat
        called are not human decisions, so neither is an undo checkpoint.
        """
        if self.human_seat is None:
            return []
        human = int(self.human_seat)
        table = self._new_table()
        result = json.loads(table.poll())
        points: list[int] = []
        total = len(self.records)
        for index in range(total):
            if result.get("status") == "kyoku_end":
                result = json.loads(table.poll())
            if self._human_must_decide(table, result) and human in self.records[index]:
                points.append(index)
            result = json.loads(table.step(self.records[index]))
        if self.human_to_act:
            points.append(total)
        return points

    def _human_must_decide(self, table: Any, result: dict[str, Any]) -> bool:
        if self.human_seat not in result.get("actors", []):
            return False
        state = table.player_state(int(self.human_seat))
        # Right after a reach declaration the seat only has to pick the
        # restricted declaration discard; it belongs to the same action as the
        # riichi click and is not a separate undo checkpoint.
        if state.self_riichi_declared and not state.self_riichi_accepted:
            return False
        if not (state.self_riichi_accepted or state.self_riichi_declared):
            return True
        if state.last_cans.can_kan:
            return True
        _, mask = state.encode_obs(OBS_VERSION, False)
        return sum(1 for flag in mask if flag) != 1

    def undo(self) -> int:
        """Goes back to the previous point where the human had to decide."""
        if not self.records:
            raise SessionError("nothing to undo")
        cursor = len(self.records)
        if self.human_seat is None:
            target = cursor - 1
        else:
            prior = [p for p in self._human_decision_points() if p < cursor]
            target = max(prior) if prior else cursor - 1

        removed = self.records[target:]
        self.redo_records = list(reversed(removed))
        self._rebuild(target)
        return target

    def redo(self) -> int:
        if not self.redo_records:
            raise SessionError("nothing to redo")
        if self.result.get("status") == "kyoku_end":
            self.pending_settlement = None
            resumed = json.loads(self._table.poll())
            self._carry_events.extend(resumed["events"])
            self.result = resumed
        reactions = self.redo_records.pop()
        result = json.loads(self._table.step(reactions))
        self._record(reactions, result, keep_redo=True)
        return len(self.records)

    def rewind(self, index: int) -> int:
        """Jumps to an arbitrary decision point, discarding later decisions."""
        index = max(0, min(int(index), len(self.records)))
        removed = self.records[index:]
        self.redo_records = list(reversed(removed))
        self._rebuild(index)
        return index

    # ------------------------------------------------------------------- view

    def legal_actions(self) -> dict[str, Any] | None:
        """Legal mjai actions of the human seat, for rendering the action bar."""
        if self.human_seat is None or not self.human_to_act:
            return None
        human = self.human_seat
        state = self._table.player_state(human)
        _, mask = state.encode_obs(OBS_VERSION, False)

        actions: list[dict[str, Any]] = []
        aka_suits = (("5mr", 4, 0), ("5pr", 13, 1), ("5sr", 22, 2))
        for index in range(ACTION_SPACE):
            if not mask[index]:
                continue
            mjai = json.loads(self._table.action_to_mjai(human, index))
            kind = action_kind(index)
            label = action_label(index)
            actions.append(
                {
                    "action": index,
                    "kind": kind,
                    "label": label,
                    "mjai": mjai,
                }
            )
            # `libriichi`'s 46-dim action space collapses aka / non-aka chi and pon
            # variants (e.g. eating 4m with 0m+6m vs 5m+6m) into one action index.
            # Expose the alternative `consumed` choice whenever the hand holds both.
            consumed = mjai.get("consumed")
            if kind in ("chi_low", "chi_mid", "chi_high", "pon") and isinstance(consumed, list):
                for aka_tile, five_id, suit_idx in aka_suits:
                    plain_tile = aka_tile[:2]
                    if aka_tile not in consumed and plain_tile not in consumed:
                        continue
                    has_aka = bool(state.akas_in_hand[suit_idx])
                    total_five = int(state.tehai[five_id])
                    non_aka_five = total_five - (1 if has_aka else 0)
                    c_aka = consumed.count(aka_tile)
                    c_plain = consumed.count(plain_tile)
                    alt_consumed: list[str] | None = None
                    if c_aka >= 1 and non_aka_five >= c_plain + 1:
                        pos = consumed.index(aka_tile)
                        alt_consumed = list(consumed)
                        alt_consumed[pos] = plain_tile
                    elif c_aka == 0 and c_plain >= 1 and has_aka:
                        pos = consumed.index(plain_tile)
                        alt_consumed = list(consumed)
                        alt_consumed[pos] = aka_tile
                    if alt_consumed is not None:
                        actions.append(
                            {
                                "action": index,
                                "kind": kind,
                                "label": label,
                                "mjai": {**mjai, "consumed": alt_consumed},
                            }
                        )
                    break

        kan_options = []
        if state.last_cans.can_kan:
            for tile in list(state.ankan_candidates()) + list(state.kakan_candidates()):
                kan_options.append(
                    {"tile": tile, "mjai": json.loads(self._table.action_to_mjai(human, 42, tile))}
                )

        cans = state.last_cans
        riichi_discards: list[int] = []
        if cans.can_riichi:
            tehai = [int(count) for count in state.tehai]
            for action in actions:
                kind = action["kind"]
                if kind not in ("discard", "discard_aka"):
                    continue
                index = int(action["action"])
                tile_id = index if index <= 33 else {34: 4, 35: 13, 36: 22}.get(index)
                if tile_id is None or tehai[tile_id] <= 0:
                    continue
                after = list(tehai)
                after[tile_id] -= 1
                try:
                    if int(Shanten.calculate_shanten(after)) <= 0:
                        riichi_discards.append(index)
                except ValueError:
                    continue
        return {
            "player_id": human,
            "actions": actions,
            "kan_options": kan_options,
            "can_pass": bool(cans.can_pass),
            "is_tsumogiri_only": len(actions) == 1 and actions[0]["kind"] == "discard",
            "riichi_discards": riichi_discards,
        }

    def _live_belief_payload(self, player_id: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "available": False,
            "reason": "viewer_not_deciding",
            "player_id": player_id,
            "opponents": [(player_id + 1) % 4, (player_id + 2) % 4, (player_id + 3) % 4],
        }
        if (
            self.advisor_models
            and self._latest_belief is not None
            and self._belief_key is not None
            and self._belief_key[1] == self.advisor_models[0]
        ):
            payload["belief"] = self._latest_belief
            payload["model_id"] = self.advisor_models[0]
        return payload

    def needs_belief_refresh(self) -> bool:
        if (
            not self.advisor_open
            or not self.advisor_models
            or self.ended
            or self.pending_settlement is not None
            or self.human_to_act
        ):
            return False
        model_id = self.advisor_models[0]
        key = (len(self.records), model_id)
        if self._belief_key == key:
            return False
        # Skip pure `tsumo` draws which add no public info about opponents' hands.
        if self.events_log:
            batch = self.events_log[-1]
            info_types = {"dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "reach", "start_kyoku"}
            if self._latest_belief is not None and not any(
                ev.get("type") in info_types for ev in batch
            ):
                return False
        return True

    def refresh_belief(self) -> bool:
        if not self.advisor_models or self.ended or self.pending_settlement is not None:
            return False
        model_id = self.advisor_models[0]
        step_at_start = len(self.records)
        try:
            belief = self.advisor.evaluate_belief(self._table, self.viewer, model_id)
        except Exception:
            return False
        if belief is None:
            return False
        self._latest_belief = belief
        self._belief_key = (step_at_start, model_id)
        self._belief_ver += 1
        return True

    def advisor_payload(self) -> dict[str, Any] | None:
        if not self.advisor_models or self.ended:
            return None
        player_id = self.viewer
        if self.human_seat is None:
            # Spectator mode: explain whoever is deciding right now.
            if not self.actors:
                return {"available": False, "reason": "no_actor"}
            player_id = self.actors[0]
        elif not self.human_to_act:
            return self._live_belief_payload(player_id)
        if player_id not in self.actors:
            return self._live_belief_payload(player_id)
        try:
            evals = self.advisor.evaluate(self._table, player_id, self.advisor_models)
        except Exception as exc:  # a broken model must not take the table down
            return {"available": False, "reason": "error", "error": str(exc)}
        if evals and evals[0].belief is not None:
            self._latest_belief = evals[0].belief
            self._belief_key = (len(self.records), self.advisor_models[0])
            self._belief_ver += 1
        mask = evals[0].mask if evals else [False] * ACTION_SPACE
        return {
            "available": True,
            "player_id": player_id,
            "opponents": [(player_id + 1) % 4, (player_id + 2) % 4, (player_id + 3) % 4],
            "models": [e.to_dict() for e in evals],
            "consensus": consensus(evals, mask),
        }

    def melds_detail(self) -> list[list[dict[str, Any]]]:
        """Per-seat meld metadata derived from the current kyoku's mjai events.

        `libriichi` only exposes the tile strings of each meld, which is enough to
        draw it but not enough to rotate the called tile the way a real table
        does. The event stream still has `target`, so this rebuilds a parallel
        `melds_detail` array and leaves `fuuro` / `ankan` untouched.
        """
        events: list[dict[str, Any]] = list(self.opening_events)
        for batch in self.events_log:
            events.extend(batch)
        events.extend(self._carry_events)

        start = 0
        for index, event in enumerate(events):
            if event.get("type") == "start_kyoku":
                start = index

        melds: list[list[dict[str, Any]]] = [[] for _ in range(4)]
        for event in events[start:]:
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

    def _kawa_called_slots(self) -> list[set[int]]:
        """Indices of each seat's river tiles actually called away (`chi`/`pon`/`daiminkan`).

        Note: `libriichi`'s internal `KawaItem.chi_pon` marks the CALLER'S own discard
        after a meld rather than the DISCARDER'S called-away tile, so we derive the
        true called-away indices from the current kyoku's mjai event log instead.
        """
        events: list[dict[str, Any]] = list(self.opening_events)
        for batch in self.events_log:
            events.extend(batch)
        events.extend(self._carry_events)

        start = 0
        for index, event in enumerate(events):
            if event.get("type") == "start_kyoku":
                start = index

        counts = [0, 0, 0, 0]
        called: list[set[int]] = [set(), set(), set(), set()]
        last_discarder: int | None = None
        for event in events[start:]:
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

    def final_result(self) -> dict[str, Any] | None:
        """Final standings once the last kyoku has been acknowledged."""
        if not self.ended or self.pending_settlement is not None:
            return None
        scores = self.result.get("scores")
        if not isinstance(scores, list) or len(scores) != 4:
            try:
                scores = json.loads(self._table.snapshot(False, self.viewer)).get("scores", [0, 0, 0, 0])
            except Exception:
                scores = [0, 0, 0, 0]
        scores = [int(value) for value in scores]
        start = int(self.rules.get("starting_points", 25000))
        order = sorted(range(4), key=lambda pid: (-scores[pid], pid))
        ranking = [
            {
                "rank": rank,
                "player_id": pid,
                "label": self.seats[pid].label or f"P{pid}",
                "score": scores[pid],
                "delta": scores[pid] - start,
            }
            for rank, pid in enumerate(order, start=1)
        ]
        return {
            "rule_set": self.rule_set,
            "rule_set_label": rule_set_label(self.rule_set),
            "length": self.length,
            "starting_points": start,
            "scores": scores,
            "ranking": ranking,
        }

    def client_state(self) -> dict[str, Any]:
        """The complete payload sent to the browser.

        Hidden information only appears when `god_view` is on: the snapshot comes
        straight from the engine, which omits the hidden keys entirely otherwise.
        """
        # Playground always sends hidden hands so the frontend can toggle god view
        # instantaneously with zero network latency or flickering.
        board = json.loads(
            self._table.snapshot(reveal_hidden=True, viewer=self.viewer)
        )
        for player, detail, called_idxs in zip(
            board.get("players", []),
            self.melds_detail(),
            self._kawa_called_slots(),
            strict=False,
        ):
            player["melds_detail"] = detail
            slot_idx = 0
            for item in player.get("kawa") or []:
                if item is None:
                    continue
                item["called"] = {"called_away": True} if slot_idx in called_idxs else None
                slot_idx += 1

        if self.pending_settlement is not None:
            revealed_meta: dict[int, str | None] = {}
            settle_kind = self.pending_settlement.get("kind")
            if settle_kind == "ryukyoku":
                for entry in self.pending_settlement.get("ryukyoku_hands") or []:
                    pid = entry.get("player_id")
                    if isinstance(pid, int):
                        revealed_meta[pid] = (
                            entry.get("last_tsumo") if entry.get("reason") == "kyuushu" else None
                        )
            elif settle_kind == "hora":
                for win in self.pending_settlement.get("wins") or []:
                    pid = win.get("actor")
                    if isinstance(pid, int):
                        revealed_meta[pid] = (
                            str(win.get("win_tile")) if win.get("is_tsumo") and win.get("win_tile") else None
                        )
            if revealed_meta:
                full_hidden = (
                    json.loads(self._table.snapshot(reveal_hidden=True, viewer=self.viewer))
                    .get("hidden", {})
                    .get("players", [])
                )
                board["revealed"] = [
                    {**p, "last_tsumo": revealed_meta[p["player_id"]]}
                    for p in full_hidden
                    if p.get("player_id") in revealed_meta
                ]
        return {
            "session_id": self.id,
            "status": self.status,
            "step": len(self.records),
            "state_seq": int(self.state_seq),
            "seed": list(self.seed) if self.seed else None,
            "length": self.length,
            "speed": self.speed,
            "god_view": self.god_view,
            "paused": bool(self.paused),
            "rule_set": self.rule_set,
            "rule_set_label": rule_set_label(self.rule_set),
            "rules": dict(self.rules),
            "advisor_models": list(self.advisor_models),
            "advisor_open": bool(self.advisor_open),
            "belief_ver": int(self._belief_ver),
            "human_seat": self.human_seat,
            "seats": [seat.to_dict(i) for i, seat in enumerate(self.seats)],
            "actors": self.actors,
            "can_undo": bool(self.records),
            "can_redo": bool(self.redo_records),
            "board": board,
            "human_turn": None if self.pending_settlement is not None else self.legal_actions(),
            "advisor": None if self.pending_settlement is not None else self.advisor_payload(),
            "settlement": self.pending_settlement,
            "final_result": self.final_result(),
            "last_events": (
                self._carry_events
                if self._carry_events
                else (
                    self._merged_last_events
                    if self._merged_last_events is not None
                    else (self._step_events if self.events_log else self.opening_events)
                )
            ),
        }

    def timeline(self) -> dict[str, Any]:
        return {
            "cursor": len(self.records),
            "opening": self.opening_events,
            "records": [
                {
                    "index": i,
                    "actions": {str(pid): json.loads(text) for pid, text in record.items()},
                    "events": events,
                }
                for i, (record, events) in enumerate(zip(self.records, self.events_log, strict=False))
            ],
        }

    # --------------------------------------------------------------- settings

    def configure(
        self,
        god_view: bool | None = None,
        speed: str | None = None,
        advisor_models: list[str] | None = None,
        advisor_open: bool | None = None,
        paused: bool | None = None,
    ) -> None:
        if god_view is not None:
            self.god_view = bool(god_view)
        if paused is not None:
            self.paused = bool(paused)
            self._client_ready_event.set()
        if advisor_open is not None:
            self.advisor_open = bool(advisor_open)
        if speed is not None:
            if speed not in SPEEDS:
                raise SessionError(f"unknown speed: {speed}")
            self.speed = speed
            self._client_ready_event.set()
        if advisor_models is not None:
            for model_id in advisor_models:
                self.registry.resolve(model_id)
                self.registry.pin(model_id)
            if advisor_models != self.advisor_models:
                self._latest_belief = None
                self._belief_key = None
            self.advisor_models = list(advisor_models)

    # ------------------------------------------------------------ push events

    def wake(self) -> None:
        """Signals the autoplay loop that something changed."""
        self._wakeup.set()
        self._client_ready_event.set()

    def mark_client_ready(self, seq: int) -> None:
        """Records that a connected client finished presenting up to `seq`."""
        if seq > self._client_ready_seq:
            self._client_ready_seq = seq
        self._client_ready_event.set()

    async def wait_client_ready(self, target_seq: int, timeout: float = 8.0) -> bool:
        """Waits until a client reports `ready(seq >= target_seq)` or conditions change."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while self._client_ready_seq < target_seq:
            if self.paused or self.ended or self.speed == "instant":
                return False
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            self._client_ready_event.clear()
            if self._client_ready_seq >= target_seq:
                return True
            try:
                await asyncio.wait_for(self._client_ready_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return False
        return True

    async def wait_wakeup(self) -> None:
        await self._wakeup.wait()

    def clear_wakeup(self) -> None:
        self._wakeup.clear()

    def close(self) -> None:
        for seat in self.seats:
            if seat.kind == "model" and seat.model_id:
                self.registry.unpin(seat.model_id)


def _random_seed() -> tuple[int, int]:
    import secrets

    return (secrets.randbits(63), secrets.randbits(63))
