"""Inference policies and the multi-model advisor panel.

Everything that turns a seat's `PlayerState` into an action, and everything that
turns a model's logits into probabilities for the UI, lives here so that the
playground and the smoke harness share one code path.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

TILE_NAMES: tuple[str, ...] = tuple(
    [f"{n}{suit}" for suit in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
)
#: Tile ids 34..36 name the three red fives in the 46-dim action space.
AKA_TILE_NAMES: tuple[str, ...] = ("5mr", "5pr", "5sr")

ACTION_SPACE = 46
ACTION_KINDS: tuple[str, ...] = (
    *("discard" for _ in range(34)),
    *("discard_aka" for _ in range(3)),
    "riichi",
    "chi_low",
    "chi_mid",
    "chi_high",
    "pon",
    "kan",
    "agari",
    "ryukyoku",
    "pass",
)

_ACTION_NAMES = ("立直", "吃(低)", "吃(中)", "吃(高)", "碰", "杠", "和了", "九种九牌", "过")

#: Display names shown in the web UI; `TILE_NAMES` stays ascii for mjai payloads.
_SUIT_CN = {"m": "萬", "p": "筒", "s": "索"}
_HONOUR_CN = {"E": "東", "S": "南", "W": "西", "N": "北", "P": "白", "F": "發", "C": "中"}


def tile_name(action: int) -> str:
    """Tile name for an action index in 0..36 (red fives included)."""
    if 0 <= action <= 33:
        return TILE_NAMES[action]
    if action <= 36:
        return AKA_TILE_NAMES[action - 34]
    raise ValueError(f"not a tile action: {action}")


def tile_cn(action: int) -> str:
    """Chinese tile name (mirrors `TILE_CN` in `web/src/tiles.ts`)."""
    if 0 <= action <= 33:
        name = TILE_NAMES[action]
        return _HONOUR_CN[name] if len(name) == 1 else f"{name[0]}{_SUIT_CN[name[1]]}"
    if action <= 36:
        return f"赤5{_SUIT_CN['mps'[action - 34]]}"
    raise ValueError(f"not a tile action: {action}")


def action_kind(action: int) -> str:
    return ACTION_KINDS[action] if 0 <= action < ACTION_SPACE else "unknown"


def action_label(action: int) -> str:
    """Human readable label for a 46-dim action index."""
    if 0 <= action <= 36:
        return f"打 {tile_cn(action)}"
    if action < ACTION_SPACE:
        return _ACTION_NAMES[action - 37]
    return f"action {action}"


# --------------------------------------------------------------------- policies


def tsumogiri_action(table: Any, player_id: int) -> str:
    """Baseline seat: discard whatever was drawn, never call, never win."""
    state = table.player_state(player_id)
    if not state.last_cans.can_discard:
        return json.dumps({"type": "none"})
    pai = state.last_self_tsumo()
    if pai is None:
        pai = TILE_NAMES[next(i for i, count in enumerate(state.tehai) if count > 0)]
    return json.dumps({"type": "dahai", "actor": player_id, "pai": pai, "tsumogiri": True})


def policy_action(table: Any, engine: Any, player_id: int) -> str:
    """Runs one engine on one seat and returns the mjai action to submit.

    Mirrors `libriichi`'s `MortalBatchAgent`: a second, `at_kan_select` inference
    picks the tile when more than one kan is available, then the chosen 46-dim
    action is decoded by the table so it is always accepted by `step`.
    """
    if getattr(engine, "kind", "") == "heuristic":
        return engine.policy_action(table, player_id)

    state = table.player_state(player_id)
    cans = state.last_cans

    kan_tile = None
    if (cans.can_ankan or cans.can_kakan) and (
        len(state.ankan_candidates()) + len(state.kakan_candidates()) > 1
    ):
        kan_obs, kan_mask = state.encode_obs(engine.version, True)
        actions = engine.react_batch([kan_obs], [kan_mask], None)[0]
        kan_tile = tile_name(actions[0])

    obs, mask = state.encode_obs(engine.version, False)
    actions = engine.react_batch([obs], [mask], None)[0]
    return table.action_to_mjai(player_id, actions[0], kan_tile)


# ---------------------------------------------------------------------- advisor


@dataclass
class PolicyEval:
    """One model's opinion about the current decision point."""

    model_id: str
    label: str
    kind: str
    is_akafox: bool
    argmax: int
    probs: list[float]
    mask: list[bool]
    topk: list[dict[str, Any]] = field(default_factory=list)
    belief: dict[str, Any] | None = None
    stance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "label": self.label,
            "kind": self.kind,
            "is_akafox": self.is_akafox,
            "argmax": self.argmax,
            "probs": self.probs,
            "mask": self.mask,
            "topk": self.topk,
            "belief": self.belief,
            "stance": self.stance,
        }


_STANCE_NAMES: tuple[str, str, str] = ("push", "pivot", "fold")


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else np.zeros_like(values)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _build_stance(raw_probs: Any) -> dict[str, Any] | None:
    """Formats a 3-way `[push, pivot, fold]` stance probability vector for JSON."""
    if raw_probs is None:
        return None
    arr = np.asarray(raw_probs, dtype=np.float32).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        return None
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if total <= 0.0:
        return None
    arr = arr / total
    dominant = _STANCE_NAMES[int(np.argmax(arr))]
    return {
        "push": round(float(arr[0]), 4),
        "pivot": round(float(arr[1]), 4),
        "fold": round(float(arr[2]), 4),
        "dominant": dominant,
    }


def _build_belief(
    tenpai_logits: Any,
    waits_logits: Any,
    opp_threat: Any = None,
    opp_progress: Any = None,
) -> dict[str, Any]:
    """Formats opponent belief head outputs (`tenpai`, `waits`, optional v2 `threat`/`progress`)."""
    tenpai = _sigmoid(np.asarray(tenpai_logits, dtype=np.float32))
    waits = _sigmoid(np.asarray(waits_logits, dtype=np.float32))
    belief: dict[str, Any] = {
        "tenpai": [round(float(p), 4) for p in tenpai],
        # Multi-label (BCE) head: one probability per tile per opponent.
        "waits": [[round(float(p), 4) for p in row] for row in waits],
    }
    if opp_threat is not None:
        threat = np.asarray(opp_threat, dtype=np.float32).reshape(-1)
        if threat.size == 3 and np.all(np.isfinite(threat)):
            threat = np.clip(threat, 0.0, 1.0)
            belief["threat"] = [round(float(v), 4) for v in threat]
    if opp_progress is not None:
        progress = np.asarray(opp_progress, dtype=np.float32).reshape(-1)
        if progress.size == 3 and np.all(np.isfinite(progress)):
            progress = np.clip(progress, 0.0, 1.0)
            belief["progress"] = [round(float(v), 4) for v in progress]
    return belief


@dataclass
class Advisor:
    """Computes per-model action distributions (and belief) for the UI sidebar."""

    registry: Any
    topk: int = 6

    def evaluate(self, table: Any, player_id: int, model_ids: list[str]) -> list[PolicyEval]:
        return [self._evaluate_one(table, player_id, model_id) for model_id in model_ids]

    def _evaluate_one(self, table: Any, player_id: int, model_id: str) -> PolicyEval:
        spec = self.registry.resolve(model_id)
        engine = self.registry.load(model_id)

        belief = None
        stance = None
        if spec.kind == "heuristic":
            probs_np, mask_np = engine.evaluate(table, player_id)
        else:
            state = table.player_state(player_id)
            obs, mask = state.encode_obs(engine.version, False)
            mask_np = np.asarray(mask, dtype=bool)
            if spec.is_akafox:
                probs_np, belief, stance = self._eval_akafox(engine, obs, mask)
            else:
                probs_np = self._eval_onnx(engine, obs, mask)

        legal = np.where(mask_np)[0]
        argmax = int(legal[np.argmax(probs_np[legal])]) if legal.size else 0

        order = legal[np.argsort(probs_np[legal])[::-1]][: self.topk]
        topk = []
        for a in order:
            ai = int(a)
            kind = action_kind(ai)
            item: dict[str, Any] = {
                "action": ai,
                "label": action_label(ai),
                "kind": kind,
                "p": round(float(probs_np[ai]), 4),
            }
            if kind in ("chi_low", "chi_mid", "chi_high", "pon"):
                try:
                    mj = table.action_to_mjai(player_id, ai)
                    import json as _json
                    parsed = _json.loads(mj) if isinstance(mj, str) else mj
                    if isinstance(parsed, dict) and isinstance(parsed.get("consumed"), list):
                        item["consumed"] = [str(t) for t in parsed["consumed"]]
                except Exception:
                    pass
            topk.append(item)

        return PolicyEval(
            model_id=model_id,
            label=spec.label,
            kind=spec.kind,
            is_akafox=spec.is_akafox,
            argmax=argmax,
            probs=[round(float(p), 4) for p in probs_np],
            mask=[bool(m) for m in mask_np],
            topk=topk,
            belief=belief,
            stance=stance,
        )

    def evaluate_belief_and_stance(
        self, table: Any, player_id: int, model_id: str
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Runs belief (and optional v2 stance) heads on the viewer's current observation."""
        spec = self.registry.resolve(model_id)
        if not spec.is_akafox:
            return None, None
        engine = self.registry.load(model_id)
        state = table.player_state(player_id)
        obs, mask = state.encode_obs(engine.version, False)
        mask_np = np.asarray(mask, dtype=bool)
        if not mask_np.any():
            mask_np = np.ones_like(mask_np, dtype=bool)
        _, belief, stance = self._eval_akafox(engine, obs, mask_np)
        return belief, stance

    def evaluate_belief(self, table: Any, player_id: int, model_id: str) -> dict[str, Any] | None:
        """Runs only the belief head on the viewer's current observation for live updates."""
        belief, _ = self.evaluate_belief_and_stance(table, player_id, model_id)
        return belief

    def _eval_akafox(self, engine: Any, obs: np.ndarray, mask: np.ndarray):
        obs_arr = np.asarray(obs, dtype=np.float32)
        mask_arr = np.asarray(mask, dtype=bool)
        if hasattr(engine, "predict_batch"):
            out = engine.predict_batch([obs_arr], [mask_arr], return_belief=True, return_value=False)
            probs = _softmax(out["logits"][0])
            belief = None
            if "tenpai_logits" in out and "waits_logits" in out:
                belief = _build_belief(
                    out["tenpai_logits"][0],
                    out["waits_logits"][0],
                    opp_threat=out["opp_threat"][0] if "opp_threat" in out else None,
                    opp_progress=out["opp_progress"][0] if "opp_progress" in out else None,
                )
            stance = _build_stance(out["stance_probs"][0]) if "stance_probs" in out else None
            return probs, belief, stance

        device = getattr(engine, "device", torch.device("cpu"))
        obs_t = torch.from_numpy(obs_arr).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = engine.model(obs_t, mask_t, return_belief=True, return_value=False)
            logits = out["logits"][0].float().cpu().numpy()
            probs = _softmax(logits)
            tenpai_logits = out["tenpai_logits"][0].float().cpu().numpy()
            waits_logits = out["waits_logits"][0].float().cpu().numpy()
            opp_threat = out["opp_threat"][0].float().cpu().numpy() if "opp_threat" in out else None
            opp_progress = out["opp_progress"][0].float().cpu().numpy() if "opp_progress" in out else None
            stance_probs = out["stance_probs"][0].float().cpu().numpy() if "stance_probs" in out else None

        belief = _build_belief(
            tenpai_logits,
            waits_logits,
            opp_threat=opp_threat,
            opp_progress=opp_progress,
        )
        stance = _build_stance(stance_probs)
        return probs, belief, stance

    @staticmethod
    def _eval_onnx(engine: Any, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        _, q_values, _, _ = engine.react_batch([obs], [mask], None)
        return _softmax(np.asarray(q_values[0], dtype=np.float32))


def consensus(evals: list[PolicyEval], mask: list[bool], threshold: float = 0.15) -> dict[str, Any] | None:
    """Summarises where the models agree and where they disagree."""
    if not evals:
        return None

    probs = np.asarray([e.probs for e in evals], dtype=np.float32)
    mean = probs.mean(axis=0)
    legal = np.where(np.asarray(mask, dtype=bool))[0]
    top_action = int(legal[np.argmax(mean[legal])]) if legal.size else 0

    votes = Counter(e.argmax for e in evals)
    best_votes = votes.most_common(1)[0]

    spread = probs.max(axis=0) - probs.min(axis=0)
    divergent = sorted(
        (int(a) for a in legal if spread[a] >= threshold),
        key=lambda a: -spread[a],
    )[:5]

    return {
        "top_action": top_action,
        "label": action_label(top_action),
        "p": round(float(mean[top_action]), 4),
        "agreement": round(best_votes[1] / len(evals), 3),
        "consensus_action": int(best_votes[0]),
        "divergent": [
            {"action": a, "label": action_label(a), "spread": round(float(spread[a]), 4)} for a in divergent
        ],
    }
