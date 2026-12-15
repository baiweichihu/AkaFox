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
from .registry import ModelRegistry
from .rules import DEFAULT_RULE_SET, ENFORCED_RULES, RULE_FIELDS, RULE_SETS
from .session import DEFAULT_SPEED, SEAT_KINDS, SPEEDS, GameSession, SeatConfig, SessionError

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
    length: int = Field(default=8, ge=4, le=12)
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
    paused: bool | None = None


class SessionManager:
    def __init__(self, registry: ModelRegistry, advisor: Advisor) -> None:
        self.registry = registry
        self.advisor = advisor
        self.sessions: dict[str, GameSession] = {}
        self.sockets: dict[str, set[WebSocket]] = {}
        self.tasks: dict[str, asyncio.Task] = {}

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
        session = self.sessions.pop(session_id, None)
        if session is not None:
            session.close()
        self.sockets.pop(session_id, None)

    # ------------------------------------------------------------- autoplay

    def start(self, session: GameSession) -> None:
        self.tasks[session.id] = asyncio.create_task(self._autoplay(session))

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

                # Latency between decisions: every non-human decision waits the
                # configured pace before it is applied, including the first AI
                # turn right after a human action. Human prompts are immediate.
                delay = SPEEDS.get(session.speed, SPEEDS[DEFAULT_SPEED])
                if delay > 0:
                    await asyncio.sleep(delay)

                async with session.lock:
                    if session.pending_settlement is not None:
                        session.clear_wakeup()
                        payload = session.client_state()
                        waiting = True
                    elif session.ended:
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


def create_app(registry: ModelRegistry | None = None, static_dir: Path | None = None) -> FastAPI:
    registry = registry or ModelRegistry()
    manager = SessionManager(registry, Advisor(registry))

    app = FastAPI(title="AkaFox Playground", version="0.1.0")
    app.state.registry = registry
    app.state.manager = manager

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
        manager.get(session_id)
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
                    paused=body.paused,
                )
            except (SessionError, KeyError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = session.client_state()
        session.wake()
        await manager.broadcast(session_id, payload)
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

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
        session = manager.sessions.get(session_id)
        if session is None:
            await websocket.close(code=4404)
            return
        await websocket.accept()
        manager.sockets.setdefault(session_id, set()).add(websocket)
        try:
            async with session.lock:
                payload = session.client_state()
            await websocket.send_text(json.dumps({"type": "state", "data": payload}, ensure_ascii=False))
            while True:
                await websocket.receive_text()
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
