"""Batch AI examiner scoring and per-kyoku rating aggregation for replays."""

from __future__ import annotations

import json
from typing import Any

import libriichi
import numpy as np
import torch

from ..features import OBS_VERSION
from .advisor import _build_belief, _build_stance, _softmax, action_kind, action_label
from .replay_import import FRAME_EVENTS, ReplayError, map_mjai_to_action, round_label


class ReplayTableProxy:
    """Minimal table proxy allowing `HeuristicEngine.evaluate(table, pid)` inside replay analysis."""

    def __init__(self, ps: Any, snapshot_dict: dict[str, Any]) -> None:
        self._ps = ps
        self._snap_json = json.dumps(snapshot_dict)

    def player_state(self, player_id: int) -> Any:
        return self._ps

    def snapshot(self, reveal_hidden: bool = False, viewer: int = 0) -> str:
        return self._snap_json


def eval_batch(
    engine: Any,
    spec: Any,
    items: list[tuple[np.ndarray, np.ndarray, Any]],
) -> list[tuple[np.ndarray, dict[str, Any] | None, dict[str, Any] | None]]:
    if not items:
        return []
    results: list[tuple[np.ndarray, dict[str, Any] | None, dict[str, Any] | None]] = []

    if spec.kind == "heuristic":
        for _, _, proxy in items:
            probs, _ = engine.evaluate(proxy, proxy._ps.player_id)
            results.append((np.asarray(probs, dtype=np.float32), None, None))
        return results

    batch_size = 64
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        obs_list = [np.asarray(o, dtype=np.float32) for o, _, _ in chunk]
        mask_list = [np.asarray(m, dtype=bool) for _, m, _ in chunk]

        if spec.is_akafox:
            if hasattr(engine, "predict_batch"):
                out = engine.predict_batch(obs_list, mask_list, return_belief=True, return_value=False)
                logits_np = out["logits"]
                has_belief = "tenpai_logits" in out and "waits_logits" in out
                tenpai_logits_np = out["tenpai_logits"] if has_belief else None
                waits_logits_np = out["waits_logits"] if has_belief else None
                threat_np = out.get("opp_threat") if has_belief else None
                progress_np = out.get("opp_progress") if has_belief else None
                stance_np = out.get("stance_probs")
            else:
                device = getattr(engine, "device", torch.device("cpu"))
                obs_t = torch.from_numpy(np.stack(obs_list, axis=0)).to(device)
                mask_t = torch.from_numpy(np.stack(mask_list, axis=0)).to(device)
                with torch.inference_mode():
                    out = engine.model(obs_t, mask_t, return_belief=True, return_value=False)
                    logits_np = out["logits"].float().cpu().numpy()
                    tenpai_logits_np = out["tenpai_logits"].float().cpu().numpy()
                    waits_logits_np = out["waits_logits"].float().cpu().numpy()
                    threat_np = out["opp_threat"].float().cpu().numpy() if "opp_threat" in out else None
                    progress_np = out["opp_progress"].float().cpu().numpy() if "opp_progress" in out else None
                    stance_np = out["stance_probs"].float().cpu().numpy() if "stance_probs" in out else None
            for idx in range(len(chunk)):
                probs = _softmax(logits_np[idx])
                belief = (
                    _build_belief(
                        tenpai_logits_np[idx],
                        waits_logits_np[idx],
                        opp_threat=threat_np[idx] if threat_np is not None else None,
                        opp_progress=progress_np[idx] if progress_np is not None else None,
                    )
                    if tenpai_logits_np is not None and waits_logits_np is not None
                    else None
                )
                stance = _build_stance(stance_np[idx]) if stance_np is not None else None
                results.append((probs, belief, stance))
        else:
            _, q_values, _, _ = engine.react_batch(obs_list, mask_list, None)
            q_arr = np.asarray(q_values, dtype=np.float32)
            for idx in range(len(chunk)):
                results.append((_softmax(q_arr[idx]), None, None))
    return results


def grade_for_rating(rating: float) -> str:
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


def build_kyoku_ratings(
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
                "grade": grade_for_rating(k_rating),
            }
        )
    return ratings


def normalize_report(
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
    report["grade"] = grade_for_rating(float(report.get("rating", 0.0)))
    report["kyoku_ratings"] = build_kyoku_ratings(decisions, kyokus)
    report["key_moments"] = sorted(
        (d for d in decisions if d.get("severity") == "blunder"),
        key=lambda d: int(d.get("frame_step", 0)),
    )
    return report


def run_replay_analysis(
    events: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    kyokus: list[dict[str, Any]],
    model_id: str,
    target_seat: int,
    registry: Any,
) -> dict[str, Any]:
    try:
        spec = registry.resolve(model_id)
        engine = registry.load(model_id)
    except Exception as exc:
        raise ReplayError(f"无法加载考官模型 {model_id}：{exc}") from exc

    obs_ver = OBS_VERSION if spec.kind == "heuristic" else registry.obs_version(spec)

    event_to_frame: list[int] = [0] * len(events)
    f_idx = -1
    for e_idx, ev in enumerate(events):
        if ev.get("type") in FRAME_EVENTS and f_idx + 1 < len(frames):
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
            kyoku_label = round_label(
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

            chosen_action: int | None = None
            for look_idx in range(idx + 1, len(events)):
                nxt = events[look_idx]
                nkind = nxt.get("type")
                if nkind in ("end_kyoku", "start_kyoku"):
                    break
                if nxt.get("actor") == target_seat:
                    if nkind in ("dahai", "reach", "chi", "pon", "daiminkan", "ankan", "kakan", "hora", "ryukyoku"):
                        chosen_action = map_mjai_to_action(nxt, mask)
                        break
                elif nkind in ("tsumo", "chi", "pon", "daiminkan", "hora", "ryukyoku"):
                    chosen_action = 45 if mask[45] else None
                    break

            if chosen_action is None or not mask[chosen_action]:
                continue

            f_step = event_to_frame[idx]
            proxy = ReplayTableProxy(ps, frames[f_step]["board"]) if spec.kind == "heuristic" else None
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

    evaluated = eval_batch(engine, spec, eval_inputs)
    decisions: list[dict[str, Any]] = []
    match_count = 0
    blunder_count = 0
    questionable_count = 0
    ratios: list[float] = []

    for meta, (probs_np, belief, stance) in zip(samples, evaluated, strict=True):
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
                "stance": stance,
            }
        )

    total = len(decisions)
    match_rate = round(match_count / total, 4) if total else 1.0
    rating = round(100.0 * sum(r ** 0.5 for r in ratios) / total, 1) if total else 100.0
    grade = grade_for_rating(rating)
    kyoku_ratings = build_kyoku_ratings(decisions, kyokus)
    key_moments = sorted(
        (d for d in decisions if d["severity"] == "blunder"),
        key=lambda d: d["frame_step"],
    )

    return {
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
