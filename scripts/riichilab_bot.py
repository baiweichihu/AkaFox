"""Connect MapleNet (`MapleNetOnnxEngine` or `MapleNetEngine`) to RiichiLab (riichi.dev).

Supports:
  - Validation mode: `wss://game.riichi.dev/ws/validate`
  - Ranked mode:     `wss://game.riichi.dev/ws/ranked`
  - Dry-run mode:    local mock MJAI stream test (no network required)

The bot token is loaded from environment variable `RIICHILAB_BOT_TOKEN` or a
local gitignored env file (default: `.env.riichilab`). Never hardcode tokens.

Usage:
  PYTHONPATH=src python scripts/riichilab_bot.py --dry-run
  PYTHONPATH=src python scripts/riichilab_bot.py --mode validate
  PYTHONPATH=src python scripts/riichilab_bot.py --mode ranked --max-games 0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import libriichi
import websockets

from akafox.engines import MapleNetEngine, MapleNetOnnxEngine, load_maplenet_checkpoint

DEFAULT_ONNX = "assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx"
DEFAULT_PT = "runs/bc_maplenet_full_4090/bc_best_actor.pt"
DEFAULT_ENV_FILE = ".env.riichilab"

VALIDATE_URL = "wss://game.riichi.dev/ws/validate"
RANKED_URL = "wss://game.riichi.dev/ws/ranked"

MJAI_GAME_EVENTS = frozenset(
    {
        "start_game",
        "start_kyoku",
        "tsumo",
        "dahai",
        "chi",
        "pon",
        "daiminkan",
        "kakan",
        "ankan",
        "reach",
        "reach_accepted",
        "dora",
        "hora",
        "ryukyoku",
        "end_kyoku",
        "end_game",
    }
)


def load_dotenv_file(path: Path) -> None:
    """Minimal .env reader that does not override existing environment vars."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def build_engine(
    model_path: str,
    name: str,
    device: str = "cpu",
    intra_op_threads: int = 4,
    temperature: float = 1.0,
    deterministic: bool = True,
):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix.lower() == ".onnx":
        return MapleNetOnnxEngine(
            onnx_path=path,
            name=name,
            device=device,
            deterministic=deterministic,
            temperature=temperature,
            intra_op_num_threads=intra_op_threads,
        )
    if path.suffix.lower() == ".pt":
        model = load_maplenet_checkpoint(path, device=device)
        return MapleNetEngine(
            model=model,
            name=name,
            device=device,
            deterministic=deterministic,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported model extension: {path.suffix} (expected .onnx or .pt)")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


class RiichiLabSessionHandler:
    """Translates streamed MJAI events + `request_action` into bot replies."""

    def __init__(
        self,
        engine: Any,
        log_dir: Path | None = None,
        dump_protocol: bool = False,
        default_seat: int = 0,
    ) -> None:
        self.engine = engine
        self.log_dir = log_dir
        self.dump_protocol = dump_protocol
        self.default_seat = default_seat

        self.bot: libriichi.mjai.Bot | None = None
        self.seat: int = default_seat
        self.pending_action: dict[str, Any] = {"type": "none"}
        self.has_pending_event_action: bool = False
        self.log_fp = None
        self.games_completed: int = 0
        self.actions_sent: int = 0
        self.total_infer_ms: float = 0.0
        self.max_infer_ms: float = 0.0

    def _open_game_log(self) -> None:
        self._close_game_log()
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"game_{_utc_stamp()}.jsonl"
        self.log_fp = path.open("w", encoding="utf-8")

    def _write_log(self, direction: str, payload: dict[str, Any]) -> None:
        if self.log_fp is None:
            return
        record = {"dir": direction, "ts": time.time(), "msg": payload}
        self.log_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.log_fp.flush()

    def _close_game_log(self) -> None:
        if self.log_fp is not None:
            self.log_fp.close()
            self.log_fp = None

    def _ensure_bot(self, seat: int | None = None) -> libriichi.mjai.Bot:
        if self.bot is None:
            self.seat = self.default_seat if seat is None else int(seat)
            self.bot = libriichi.mjai.Bot(self.engine, self.seat)
            self._open_game_log()
        return self.bot

    def _react_event(self, event: dict[str, Any]) -> dict[str, Any]:
        bot = self._ensure_bot(event.get("id") if event.get("type") == "start_game" else None)
        t0 = time.perf_counter()
        raw_reply = bot.react(json.dumps(event, separators=(",", ":")))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_infer_ms += dt_ms
        if dt_ms > self.max_infer_ms:
            self.max_infer_ms = dt_ms

        if not raw_reply:
            return {"type": "none"}
        try:
            action = json.loads(raw_reply)
        except json.JSONDecodeError:
            return {"type": "none"}
        if not isinstance(action, dict):
            return {"type": "none"}
        return action

    def handle_message(self, raw_text: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Processes one server JSON frame.

        Returns `(reply_dict_or_none, control_info)`.
        """
        msg = json.loads(raw_text)
        msg_type = str(msg.get("type", ""))
        if self.dump_protocol and msg_type not in {"tsumo", "dahai"}:
            print(f"[PROTO<-] {raw_text[:400]}", flush=True)

        if msg_type == "start_game":
            seat = msg.get("id", self.default_seat)
            self.seat = int(seat) if seat is not None else self.default_seat
            self.bot = libriichi.mjai.Bot(self.engine, self.seat)
            self.pending_action = {"type": "none"}
            self.has_pending_event_action = False
            self._open_game_log()
            self._write_log("in", msg)
            print(f"[GAME] start_game seat={self.seat} names={msg.get('names')}", flush=True)
            self._react_event(msg)
            return None, {"event": "start_game"}

        if msg_type in MJAI_GAME_EVENTS:
            self._write_log("in", msg)
            action = self._react_event(msg)
            self.pending_action = action
            self.has_pending_event_action = True

            if msg_type == "end_game":
                self.games_completed += 1
                avg_ms = self.total_infer_ms / max(self.actions_sent, 1)
                print(
                    f"[GAME] end_game #{self.games_completed} actions={self.actions_sent} "
                    f"avg_infer={avg_ms:.2f}ms max_infer={self.max_infer_ms:.2f}ms",
                    flush=True,
                )
                self._close_game_log()
                self.bot = None
                return None, {"event": "end_game"}
            return None, {"event": msg_type}

        if msg_type == "request_action":
            req_id = msg.get("request_id")
            if self.dump_protocol:
                keys = sorted(msg.keys())
                print(f"[PROTO] request_action keys={keys} id={req_id}", flush=True)

            # Clone cached action derived from the latest MJAI event.
            reply = dict(self.pending_action) if self.has_pending_event_action else {"type": "none"}
            # Strip internal libriichi telemetry (`meta`) so we send clean MJAI over the wire.
            reply.pop("meta", None)
            if req_id is not None:
                reply["request_id"] = req_id

            self.actions_sent += 1
            self.has_pending_event_action = False
            self.pending_action = {"type": "none"}
            self._write_log("in", {k: v for k, v in msg.items() if k != "observation"})
            self._write_log("out", reply)
            if self.dump_protocol:
                print(f"[PROTO->] {json.dumps(reply, ensure_ascii=False)}", flush=True)
            return reply, {"event": "request_action"}

        if msg_type == "validation_result":
            self._write_log("in", msg)
            print(f"[VALIDATION] {json.dumps(msg, ensure_ascii=False)}", flush=True)
            self._close_game_log()
            return None, {"event": "validation_result", "passed": bool(msg.get("passed"))}

        if msg_type == "error":
            self._write_log("in", msg)
            print(f"[SERVER ERROR] {json.dumps(msg, ensure_ascii=False)}", flush=True)
            return None, {"event": "error"}

        # Informational / match lifecycle messages (waiting, matched, ping, etc.)
        self._write_log("in", msg)
        print(f"[INFO] {raw_text[:240]}", flush=True)
        return None, {"event": msg_type or "unknown"}

    def close(self) -> None:
        self._close_game_log()


async def run_ws_loop(args: argparse.Namespace, token: str, engine: Any) -> int:
    url = args.url or (VALIDATE_URL if args.mode == "validate" else RANKED_URL)
    log_dir = Path(args.log_dir) if args.log_dir else None
    headers = {"Authorization": f"Bearer {token}"}

    games_played = 0
    backoff = 2.0

    while True:
        print(f"[WS] Connecting ({args.mode}) to {url} as {args.name} ...", flush=True)
        handler = RiichiLabSessionHandler(
            engine=engine,
            log_dir=log_dir,
            dump_protocol=args.dump_protocol,
        )
        try:
            # websockets >= 14 uses `additional_headers`; older versions use `extra_headers`
            connect_kwargs: dict[str, Any] = {
                "ping_interval": 20,
                "ping_timeout": 20,
                "max_size": 8 * 1024 * 1024,
            }
            try:
                cm = websockets.connect(url, additional_headers=headers, **connect_kwargs)
            except TypeError:
                cm = websockets.connect(url, extra_headers=headers, **connect_kwargs)

            async with cm as ws:
                print("[WS] Connected.", flush=True)
                backoff = 2.0
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    reply, info = handler.handle_message(raw)
                    if reply is not None:
                        await ws.send(json.dumps(reply, separators=(",", ":")))

                    event = info.get("event")
                    if event == "validation_result":
                        return 0 if info.get("passed") else 2
                    if event == "end_game":
                        games_played += 1
                        if args.max_games > 0 and games_played >= args.max_games:
                            print(f"[DONE] Reached max_games={args.max_games}.", flush=True)
                            return 0
        except websockets.exceptions.InvalidStatus as exc:
            print(f"[WS] Rejected by server: {exc}", flush=True)
            if args.mode == "validate":
                return 2
        except (OSError, websockets.WebSocketException, asyncio.TimeoutError) as exc:
            print(f"[WS] Disconnected: {exc}", flush=True)
            if args.mode == "validate":
                return 2
        finally:
            handler.close()

        if args.mode == "validate":
            return 2
        print(f"[WS] Reconnecting in {backoff:.1f}s ...", flush=True)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2.0, 60.0)


def run_dry_run(engine: Any, dump_protocol: bool = True) -> int:
    """Smoke-tests MJAI event parsing, MapleNet inference, and `request_id` echo."""
    handler = RiichiLabSessionHandler(engine=engine, log_dir=None, dump_protocol=dump_protocol)
    sample_events = [
        {"type": "start_game", "id": 0, "names": ["MapleNet-v0.1.0-lite", "b1", "b2", "b3"]},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "dora_marker": "1m",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "tehais": [
                ["1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "E"],
                ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
                ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
                ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "E"},
        {"type": "request_action", "request_id": "dry-run-req-1", "bank_ms": 5000},
    ]
    replies = []
    for ev in sample_events:
        reply, _ = handler.handle_message(json.dumps(ev))
        if reply is not None:
            replies.append(reply)

    assert len(replies) == 1, f"Expected 1 reply, got {replies}"
    reply = replies[0]
    assert reply.get("request_id") == "dry-run-req-1", f"Missing request_id in {reply}"
    assert reply.get("type") in {"dahai", "reach", "ankan", "kakan", "hora", "ryukyoku"}, (
        f"Unexpected action type in {reply}"
    )
    print(f"[DRY-RUN OK] reply={json.dumps(reply, ensure_ascii=False)}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AkaFox MapleNet on RiichiLab (riichi.dev).")
    p.add_argument(
        "--mode",
        choices=("validate", "ranked"),
        default="validate",
        help="WebSocket endpoint mode.",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_ONNX,
        help=f"Path to .onnx or .pt model (default: {DEFAULT_ONNX}).",
    )
    p.add_argument(
        "--name",
        default=None,
        help="Bot display name (defaults to RIICHILAB_BOT_NAME or MapleNet-v0.1.0-lite).",
    )
    p.add_argument("--device", default="cpu", help="Inference device (cpu or cuda).")
    p.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads.")
    p.add_argument("--url", default=None, help="Override WebSocket URL.")
    p.add_argument("--env-file", default=DEFAULT_ENV_FILE, help="Local env file with bot token.")
    p.add_argument("--log-dir", default="runs/riichilab/games", help="Directory for game logs.")
    p.add_argument(
        "--max-games",
        type=int,
        default=0,
        help="In ranked mode, stop after N completed games (0 = run indefinitely).",
    )
    p.add_argument(
        "--dump-protocol",
        action="store_true",
        help="Log non-tsumo/dahai protocol messages and outgoing actions.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a local mock MJAI round and exit without connecting.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv_file(Path(args.env_file))
    if args.name is None:
        args.name = os.environ.get("RIICHILAB_BOT_NAME", "MapleNet-v0.1.0-lite")

    engine = build_engine(
        model_path=args.model,
        name=args.name,
        device=args.device,
        intra_op_threads=args.threads,
    )
    print(f"[MODEL] Loaded {args.model} as '{args.name}' on {args.device}", flush=True)

    if args.dry_run:
        return run_dry_run(engine, dump_protocol=True)

    token = os.environ.get("RIICHILAB_BOT_TOKEN", "").strip()
    if not token:
        print(
            f"[ERROR] Missing RIICHILAB_BOT_TOKEN (checked env and {args.env_file}).",
            file=sys.stderr,
        )
        return 1

    return asyncio.run(run_ws_loop(args, token=token, engine=engine))


if __name__ == "__main__":
    raise SystemExit(main())
