"""Replay persistence store and cache facade.

Domain helpers live in:
- `replay_import.py`   — MJAI parsing, validation, and tile/round utilities
- `replay_frames.py`   — step-by-step Board snapshot reconstruction
- `replay_stats.py`    — human performance statistics aggregation
- `replay_analysis.py` — batch AI examiner evaluation and per-kyoku ratings
"""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

from .explainer import explain_decision as _explain_decision
from .replay_analysis import grade_for_rating, normalize_report, run_replay_analysis
from .replay_frames import build_replay_frames
from .replay_import import ReplayError, compute_ranks, validate_mjai_events
from .replay_stats import compute_human_stats

# Backward-compatible alias for tests and callers importing the legacy private helper.
_grade_for_rating = grade_for_rating

__all__ = ["ReplayError", "ReplayStore", "grade_for_rating", "validate_mjai_events"]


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
                "grade": grade_for_rating(float(rep.get("rating", 0.0))),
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
        return compute_human_stats(self.root)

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
        ranks = compute_ranks(scores)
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
        frames, kyokus = build_replay_frames(data["events"], viewer=viewer)
        self._frame_cache[key] = (frames, kyokus)
        while len(self._frame_cache) > self.max_cached_frames:
            self._frame_cache.popitem(last=False)
        return data, frames, kyokus

    def get_detail(self, replay_id: str) -> dict[str, Any]:
        data, frames, kyokus = self._get_frames(replay_id, 0)
        summary = self._summary(data)
        summary["kyokus"] = kyokus
        summary["total_steps"] = len(frames)
        raw_analyses = data.get("analyses") or {}
        summary["analyses"] = {
            k: normalize_report(dict(v), frames, kyokus) for k, v in raw_analyses.items()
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
            return normalize_report(dict(analyses[key]), frames, kyokus)

        report = run_replay_analysis(
            data["events"],
            frames,
            kyokus,
            model_id,
            target_seat,
            registry,
        )
        analyses[key] = report
        self._write_raw(data)
        return report

    def _resolve_analysis_report(
        self,
        data: dict[str, Any],
        model_id: str | None,
        target_seat: int,
    ) -> dict[str, Any]:
        analyses = data.get("analyses") or {}
        if model_id:
            rep = analyses.get(f"{model_id}:{target_seat}")
            if rep is not None:
                return rep
        for rep in analyses.values():
            if int(rep.get("target_seat", -1)) == target_seat:
                if not model_id or rep.get("model_id") == model_id:
                    return rep
        raise ReplayError("该视角尚未生成 AI 复盘评分，请先运行分析")

    def explain_decision(
        self,
        replay_id: str,
        step: int,
        model_id: str | None = None,
        target_seat: int = 0,
        *,
        include_evidence: bool = False,
        locale: str = "zh-CN",
    ) -> dict[str, Any]:
        if not 0 <= target_seat < 4:
            raise ReplayError("target_seat 必须在 0..3 之间")
        data, frames, _ = self._get_frames(replay_id, target_seat)
        if not frames or not (0 <= step < len(frames)):
            raise ReplayError(f"无效的局面步数：{step}")
        report = self._resolve_analysis_report(data, model_id, target_seat)
        decision = next(
            (d for d in (report.get("decisions") or []) if int(d.get("frame_step", -1)) == step),
            None,
        )
        if decision is None:
            raise ReplayError(f"第 {step} 步不是当前视角的多选决策点")

        explained = _explain_decision(
            frames[step],
            decision,
            frames=frames,
            include_evidence=include_evidence,
            locale=locale,
        )
        return {
            "replay_id": replay_id,
            "frame_step": step,
            "model_id": report.get("model_id"),
            "target_seat": target_seat,
            "severity": decision.get("severity"),
            "chosen_label": decision.get("chosen_label"),
            "top1_label": decision.get("top1_label"),
            **explained,
        }

    def explain_blunders(
        self,
        replay_id: str,
        model_id: str | None = None,
        target_seat: int = 0,
        *,
        include_evidence: bool = False,
        locale: str = "zh-CN",
    ) -> list[dict[str, Any]]:
        if not 0 <= target_seat < 4:
            raise ReplayError("target_seat 必须在 0..3 之间")
        data, frames, _ = self._get_frames(replay_id, target_seat)
        report = self._resolve_analysis_report(data, model_id, target_seat)
        out: list[dict[str, Any]] = []
        for dec in report.get("decisions") or []:
            if dec.get("severity") != "blunder":
                continue
            step = int(dec["frame_step"])
            if not (0 <= step < len(frames)):
                continue
            explained = _explain_decision(
                frames[step],
                dec,
                frames=frames,
                include_evidence=include_evidence,
                locale=locale,
            )
            out.append(
                {
                    "replay_id": replay_id,
                    "frame_step": step,
                    "kyoku_label": dec.get("kyoku_label"),
                    "turn": dec.get("turn"),
                    "model_id": report.get("model_id"),
                    "target_seat": target_seat,
                    "severity": dec.get("severity"),
                    "chosen_label": dec.get("chosen_label"),
                    "chosen_prob": dec.get("chosen_prob"),
                    "top1_label": dec.get("top1_label"),
                    "top1_prob": dec.get("top1_prob"),
                    **explained,
                }
            )
        return out
