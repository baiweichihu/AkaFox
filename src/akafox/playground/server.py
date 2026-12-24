"""FastAPI app that exposes `GameSession` over HTTP + WebSocket.

Commands travel over HTTP (so failures are ordinary HTTP errors); the WebSocket
only pushes new state. Every path that touches the engine holds `session.lock`,
and AI inference runs in a worker thread so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..features import OBS_VERSION
from .advisor import Advisor
from .calculator import CalculatorError, calculate_score, calculate_tenpai
from .registry import ModelRegistry
from .replays import ReplayError, ReplayStore
from .rules import DEFAULT_RULE_SET, ENFORCED_RULES, RULE_FIELDS, RULE_SETS
from .session import DEFAULT_SPEED, SEAT_KINDS, SPEEDS, THINK_DELAYS, GameSession, SeatConfig, SessionError

log = logging.getLogger("akafox.playground")

STATIC_DIR = Path(__file__).parent / "static"


class SeatIn(BaseModel):
    kind: str
    model_id: str | None = None
    label: str | None = None


class CreateSessionIn(BaseModel):
    seats: list[SeatIn]
    human_seat: int | None = 0
    seed: int | None = None
    seed_key: int | None = None
    length: int = Field(default=8, ge=1, le=12)
    speed: str = DEFAULT_SPEED
    god_view: bool = False
    advisor_models: list[str] = Field(default_factory=list)
    rule_set: str = DEFAULT_RULE_SET
    rules: dict[str, Any] = Field(default_factory=dict)


class ActionIn(BaseModel):
    action: int | None = None
    mjai: dict[str, Any] | str | None = None
    kan_tile: str | None = None
    discard: str | None = None


class RewindIn(BaseModel):
    index: int


class SettingsIn(BaseModel):
    god_view: bool | None = None
    speed: str | None = None
    advisor_models: list[str] | None = None
    advisor_open: bool | None = None
    paused: bool | None = None


class ValidateReplayIn(BaseModel):
    raw: str


class ImportReplayIn(BaseModel):
    raw: str
    title: str
    notes: str = ""
    seat_names: list[str] | None = None
    length: int | None = None
    human_seat: int | None = 0


class AnalyzeReplayIn(BaseModel):
    model_id: str
    target_seat: int = Field(default=0, ge=0, le=3)
    force: bool = False


class TenpaiToolIn(BaseModel):
    tiles: list[str] | str
    melds: list[dict[str, Any]] | None = None
    visible: list[str] | str | None = None


class ScoreToolIn(BaseModel):
    tiles: list[str] | str
    win_tile: str
    tiles_include_win: bool = False
    melds: list[dict[str, Any]] | None = None
    dora_indicators: list[str] | str | None = None
    ura_indicators: list[str] | str | None = None
    is_tsumo: bool = False
    is_riichi: bool = False
    is_daburu_riichi: bool = False
    is_ippatsu: bool = False
    is_rinshan: bool = False
    is_chankan: bool = False
    is_haitei: bool = False
    is_houtei: bool = False
    is_tenhou: bool = False
    is_chiihou: bool = False
    player_wind: str = "E"
    round_wind: str = "E"
    honba: int = 0
    kyotaku: int = 0


class SessionManager:
    def __init__(
        self,
        registry: ModelRegistry,
        advisor: Advisor,
        replays: ReplayStore | None = None,
    ) -> None:
        self.registry = registry
        self.advisor = advisor
        self.replays = replays
        self.sessions: dict[str, GameSession] = {}
        self.sockets: dict[str, set[WebSocket]] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.belief_tasks: dict[str, asyncio.Task] = {}

    def maybe_save_replay(self, session: GameSession, partial: bool = False) -> None:
        if self.replays is None:
            return
        if not partial and (not session.ended or session.pending_settlement is not None):
            return
        if session._replay_saved:
            return
        try:
            self.replays.save_from_session(session, partial=partial)
        except Exception:  # pragma: no cover - persistence must not crash table
            log.exception("failed to auto-save replay for session %s", session.id)

    # ------------------------------------------------------------------ crud

    def create(self, body: CreateSessionIn) -> GameSession:
        session_id = uuid.uuid4().hex[:12]
        seed = None
        if body.seed is not None:
            seed = (int(body.seed), int(body.seed_key if body.seed_key is not None else 0))
        seats = [
            SeatConfig(kind=seat.kind, model_id=seat.model_id, label=seat.label or "")
            for seat in body.seats
        ]
        session = GameSession(
            session_id=session_id,
            seats=seats,
            registry=self.registry,
            human_seat=body.human_seat,
            seed=seed,
            length=body.length,
            speed=body.speed,
            god_view=body.god_view,
            advisor_models=body.advisor_models,
            advisor=self.advisor,
            rule_set=body.rule_set,
            rules=body.rules,
        )
        self.sessions[session_id] = session
        self.sockets[session_id] = set()
        return session

    def get(self, session_id: str) -> GameSession:
        session = self.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"unknown session: {session_id}")
        return session

    def close(self, session_id: str) -> None:
        task = self.tasks.pop(session_id, None)
        if task is not None:
            task.cancel()
        btask = self.belief_tasks.pop(session_id, None)
        if btask is not None:
            btask.cancel()
        session = self.sessions.pop(session_id, None)
        if session is not None:
            session.close()
        self.sockets.pop(session_id, None)

    # ------------------------------------------------------------- autoplay

    def start(self, session: GameSession) -> None:
        self.tasks[session.id] = asyncio.create_task(self._autoplay(session))

    def schedule_belief_refresh(self, session: GameSession) -> None:
        if not session.needs_belief_refresh():
            return
        existing = self.belief_tasks.get(session.id)
        if existing is not None and not existing.done():
            return
        self.belief_tasks[session.id] = asyncio.create_task(self._refresh_belief_bg(session))

    async def _refresh_belief_bg(self, session: GameSession) -> None:
        try:
            updated = await asyncio.to_thread(session.refresh_belief)
            if updated and session.id in self.sessions:
                async with session.lock:
                    payload = session.client_state()
                await self.broadcast(session.id, payload)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.debug("background belief refresh failed", exc_info=True)

    async def _autoplay(self, session: GameSession) -> None:
        try:
            while True:
                payload: dict[str, Any] | None = None
                waiting = False
                done = False
                # Check what the table needs next without touching the engine.
                async with session.lock:
                    if session.pending_settlement is not None:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True
                    elif session.ended:
                        self.maybe_save_replay(session)
                        payload = session.client_state()
                        done = True
                    elif session.paused:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True
                    elif session.human_to_act and session.forced_human_action() is None:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True

                if payload is not None:
                    await self.broadcast(session.id, payload)
                    if done:
                        return
                    if waiting:
                        await session.wait_wakeup()
                    continue

                # Pace non-human steps: wait for the connected client to finish
                # presenting the current transition's animations, then pause for
                # the configured AI thinking beat. Falls back to `SPEEDS` when
                # running headless with no WebSocket subscriber.
                if session.speed != "instant":
                    target_seq = session.state_seq
                    if target_seq == 0 and not self.sockets.get(session.id):
                        # Brief grace window right after create_session so the
                        # browser's WebSocket attaches before the AI dealer acts.
                        try:
                            await asyncio.wait_for(session._client_ready_event.wait(), timeout=0.5)
                        except asyncio.TimeoutError:
                            pass
                    if self.sockets.get(session.id):
                        await session.wait_client_ready(target_seq, timeout=8.0)
                        think = THINK_DELAYS.get(session.speed, THINK_DELAYS[DEFAULT_SPEED])
                        if think > 0 and not session.paused and not session.ended:
                            await asyncio.sleep(think)
                    else:
                        delay = SPEEDS.get(session.speed, SPEEDS[DEFAULT_SPEED])
                        if delay > 0:
                            await asyncio.sleep(delay)

                async with session.lock:
                    if session.pending_settlement is not None:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True
                    elif session.ended:
                        self.maybe_save_replay(session)
                        payload = session.client_state()
                        done = True
                    elif session.paused:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True
                    elif session.human_to_act:
                        if session.forced_human_action() is not None:
                            # Riichi tsumogiri (or another no-choice discard):
                            # keep the loop moving instead of waiting on a click.
                            await asyncio.to_thread(session.step_forced_human)
                            payload = session.client_state()
                        else:
                            session.clear_wakeup()
                            payload = session.client_state()
                            waiting = True
                    else:
                        await asyncio.to_thread(session.step_ai)
                        payload = session.client_state()
                    # A kyoku may end inside the step above; hold the table at
                    # the result card until the client acknowledges it.
                    if not done and session.pending_settlement is not None:
                        session.clear_wakeup()
                        waiting = True
                    elif (
                        not done
                        and session.human_to_act
                        and session.forced_human_action() is None
                    ):
                        session.clear_wakeup()
                        waiting = True

                await self.broadcast(session.id, payload)
                self.schedule_belief_refresh(session)
                if done:
                    return
                if waiting:
                    await session.wait_wakeup()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - surfaced to the client
            log.exception("autoplay failed")
            await self.broadcast(session.id, {"type": "error", "error": str(exc)})

    async def broadcast(self, session_id: str, payload: dict[str, Any]) -> None:
        sockets = self.sockets.get(session_id)
        if not sockets:
            return
        message = json.dumps({"type": "state", "data": payload}, ensure_ascii=False)
        for socket in list(sockets):
            try:
                await socket.send_text(message)
            except Exception:
                sockets.discard(socket)


def create_app(
    registry: ModelRegistry | None = None,
    static_dir: Path | None = None,
    replay_store: ReplayStore | None = None,
) -> FastAPI:
    registry = registry or ModelRegistry()
    replays = replay_store or ReplayStore()
    manager = SessionManager(registry, Advisor(registry), replays=replays)

    app = FastAPI(title="AkaFox Playground", version="0.1.0")
    app.state.registry = registry
    app.state.manager = manager
    app.state.replays = replays

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "models": [spec.to_dict() for spec in registry.specs()],
            "loaded": registry.loaded_ids(),
            "speeds": list(SPEEDS),
            "seat_kinds": list(SEAT_KINDS),
            "obs_version": OBS_VERSION,
            "default_speed": DEFAULT_SPEED,
            "rule_sets": [
                {
                    "id": rule_set_id,
                    "label": spec["label"],
                    "description": spec["description"],
                    "rules": dict(spec["rules"]),
                }
                for rule_set_id, spec in RULE_SETS.items()
            ],
            "rule_fields": RULE_FIELDS,
            "default_rule_set": DEFAULT_RULE_SET,
            "enforced_rules": list(ENFORCED_RULES),
        }

    @app.post("/api/models/refresh")
    async def refresh_models() -> dict[str, Any]:
        return {"models": [spec.to_dict() for spec in registry.refresh()]}

    @app.post("/api/tools/tenpai")
    async def tool_tenpai(body: TenpaiToolIn) -> dict[str, Any]:
        try:
            return calculate_tenpai(
                body.tiles,
                melds=body.melds,
                visible=body.visible,
            )
        except CalculatorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tools/score")
    async def tool_score(body: ScoreToolIn) -> dict[str, Any]:
        try:
            return calculate_score(
                body.tiles,
                body.win_tile,
                melds=body.melds,
                dora_indicators=body.dora_indicators,
                ura_indicators=body.ura_indicators,
                tiles_include_win=body.tiles_include_win,
                is_tsumo=body.is_tsumo,
                is_riichi=body.is_riichi,
                is_daburu_riichi=body.is_daburu_riichi,
                is_ippatsu=body.is_ippatsu,
                is_rinshan=body.is_rinshan,
                is_chankan=body.is_chankan,
                is_haitei=body.is_haitei,
                is_houtei=body.is_houtei,
                is_tenhou=body.is_tenhou,
                is_chiihou=body.is_chiihou,
                player_wind=body.player_wind,
                round_wind=body.round_wind,
                honba=body.honba,
                kyotaku=body.kyotaku,
            )
        except CalculatorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/sessions")
    async def create_session(body: CreateSessionIn) -> JSONResponse:
        try:
            session = manager.create(body)
        except (SessionError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        manager.start(session)
        return JSONResponse(session.client_state())

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            return JSONResponse(session.client_state())

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, str]:
        session = manager.get(session_id)
        async with session.lock:
            manager.maybe_save_replay(session, partial=True)
        manager.close(session_id)
        return {"status": "closed"}

    @app.post("/api/sessions/{session_id}/action")
    async def submit_action(session_id: str, body: ActionIn) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            try:
                session.submit_human(body.model_dump(exclude_none=True))
            except SessionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
        return JSONResponse(payload)

    @app.post("/api/sessions/{session_id}/undo")
    async def undo(session_id: str) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            try:
                session.undo()
            except SessionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
        return JSONResponse(payload)

    @app.post("/api/sessions/{session_id}/redo")
    async def redo(session_id: str) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            try:
                session.redo()
            except SessionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
        return JSONResponse(payload)

    @app.post("/api/sessions/{session_id}/rewind")
    async def rewind(session_id: str, body: RewindIn) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            try:
                session.rewind(body.index)
            except SessionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
        return JSONResponse(payload)

    @app.post("/api/sessions/{session_id}/settlement/ack")
    async def acknowledge_settlement(session_id: str) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            changed = session.acknowledge_settlement()
            manager.maybe_save_replay(session)
            payload = session.client_state()
        if changed:
            session.wake()
            await manager.broadcast(session_id, payload)
        return JSONResponse(payload)

    @app.patch("/api/sessions/{session_id}/settings")
    async def patch_settings(session_id: str, body: SettingsIn) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            try:
                session.configure(
                    god_view=body.god_view,
                    speed=body.speed,
                    advisor_models=body.advisor_models,
                    advisor_open=body.advisor_open,
                    paused=body.paused,
                )
            except (SessionError, KeyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
        manager.schedule_belief_refresh(session)
        return JSONResponse(payload)

    @app.get("/api/sessions/{session_id}/timeline")
    async def timeline(session_id: str) -> JSONResponse:
        session = manager.get(session_id)
        async with session.lock:
            return JSONResponse(session.timeline())

    @app.get("/api/sessions/{session_id}/log")
    async def export_log(session_id: str) -> JSONResponse:
        """Standard mjai event array of the game played so far."""
        session = manager.get(session_id)
        async with session.lock:
            events = json.loads(session.table.export_mjai_log())
            seed = list(session.seed) if session.seed else None
        return JSONResponse({"events": events, "seed": seed})

    @app.get("/api/replays")
    async def list_replays() -> dict[str, Any]:
        return {"replays": replays.list_replays()}

    @app.get("/api/stats/human")
    async def human_stats() -> dict[str, Any]:
        return replays.human_stats()

    @app.post("/api/replays/validate")
    async def validate_replay(body: ValidateReplayIn) -> dict[str, Any]:
        try:
            validated = replays.validate_import(body.raw)
        except ReplayError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"valid": True, "preview": validated["preview"]}

    @app.post("/api/replays/import")
    async def import_replay(body: ImportReplayIn) -> dict[str, Any]:
        try:
            summary = replays.save_import(
                body.raw,
                title=body.title,
                notes=body.notes,
                seat_names=body.seat_names,
                length=body.length,
                human_seat=body.human_seat,
            )
        except ReplayError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"replay": summary}

    @app.get("/api/replays/{replay_id}")
    async def get_replay(replay_id: str) -> JSONResponse:
        try:
            return JSONResponse(replays.get_detail(replay_id))
        except ReplayError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/replays/{replay_id}/frame")
    async def get_replay_frame(replay_id: str, step: int = 0, viewer: int = 0) -> JSONResponse:
        try:
            return JSONResponse(replays.get_frame(replay_id, step=step, viewer=viewer))
        except ReplayError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/replays/{replay_id}/analyze")
    async def analyze_replay(replay_id: str, body: AnalyzeReplayIn) -> JSONResponse:
        try:
            report = await asyncio.to_thread(
                replays.analyze_replay,
                replay_id,
                body.model_id,
                body.target_seat,
                registry,
                body.force,
            )
        except ReplayError as exc:
            code = 404 if "找不到牌谱" in str(exc) else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc
        return JSONResponse(report)

    @app.get("/api/replays/{replay_id}/explain")
    async def explain_replay_step(
        replay_id: str,
        step: int,
        model_id: str | None = None,
        target_seat: int = 0,
        include_evidence: bool = False,
        locale: str = "zh-CN",
    ) -> JSONResponse:
        try:
            payload = await asyncio.to_thread(
                replays.explain_decision,
                replay_id,
                step,
                model_id,
                target_seat,
                include_evidence=include_evidence,
                locale=locale,
            )
        except ReplayError as exc:
            msg = str(exc)
            code = 404 if ("找不到牌谱" in msg or "不是当前视角" in msg) else 400
            raise HTTPException(status_code=code, detail=msg) from exc
        return JSONResponse(payload)

    @app.patch("/api/replays/{replay_id}")
    async def update_replay(replay_id: str, body: dict[str, Any]) -> JSONResponse:
        try:
            title = body.get("title")
            favorite = body.get("favorite")
            summary = replays.update_replay_meta(
                replay_id,
                title=str(title) if title is not None else None,
                favorite=bool(favorite) if favorite is not None else None,
            )
            return JSONResponse(summary)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="牌谱不存在") from exc
        except ReplayError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/replays/{replay_id}")
    async def delete_replay(replay_id: str) -> dict[str, str]:
        try:
            replays.delete_replay(replay_id)
        except ReplayError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"status": "deleted"}

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
        session = manager.sessions.get(session_id)
        if session is None:
            await websocket.close(code=4404)
            return
        await websocket.accept()
        manager.sockets.setdefault(session_id, set()).add(websocket)
        session._client_ready_event.set()
        try:
            async with session.lock:
                payload = session.client_state()
            await websocket.send_text(json.dumps({"type": "state", "data": payload}, ensure_ascii=False))
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if isinstance(msg, dict) and msg.get("type") == "ready":
                    seq = msg.get("seq")
                    if isinstance(seq, int):
                        session.mark_client_ready(seq)
        except WebSocketDisconnect:
            pass
        except Exception:  # pragma: no cover - client vanished
            pass
        finally:
            manager.sockets.get(session_id, set()).discard(websocket)

    static = static_dir or STATIC_DIR
    if static.exists():
        app.mount("/", StaticFiles(directory=str(static), html=True), name="static")
    else:

        @app.get("/", response_class=HTMLResponse)
        async def placeholder() -> str:
            return (
                "<html><body style='font-family:sans-serif'>"
                "<h1>AkaFox Playground</h1>"
                "<p>前端尚未构建。API 可用：<code>/api/config</code></p>"
                "<p>Phase 3 会把构建产物放到 <code>src/akafox/playground/static/</code>。</p>"
                "</body></html>"
            )

    return app
