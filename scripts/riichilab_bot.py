"""Connect AkaFox engines (`MapleNetOnnxEngine`, `MapleNetEngine`, or `RuleTreeEngine`) to RiichiLab (riichi.dev).

Supports:
  - Validation mode: `wss://game.riichi.dev/ws/validate`
  - Ranked mode:     `wss://game.riichi.dev/ws/ranked`
  - Dry-run mode:    local mock MJAI stream test (no network required)
  - Model formats:   `.onnx` (MapleNet INT8/FP32), `.pt` (PyTorch), `.json` (pure RuleTreeEngine)

The bot token is loaded from environment variable `--token-env` (default:
`RIICHILAB_BOT_TOKEN`) or a local gitignored env file (default: `.env.riichilab`).
Never hardcode tokens.

Usage:
  PYTHONPATH=src python scripts/riichilab_bot.py --dry-run
  PYTHONPATH=src python scripts/riichilab_bot.py --dry-run --model assets/akafox_rule_tree_r3a/rule_tree_optimal.json
  PYTHONPATH=src python scripts/riichilab_bot.py --mode validate
  PYTHONPATH=src python scripts/riichilab_bot.py --mode ranked --max-games 0
  PYTHONPATH=src python scripts/riichilab_bot.py --mode ranked --model assets/akafox_rule_tree_r3a/rule_tree_optimal.json --token-env RULE_BOT_TOKEN --log-dir runs/riichilab/rule_bot
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import libriichi
import numpy as np
import websockets

DEFAULT_ONNX = "assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx"
DEFAULT_PT = "runs/bc_maplenet_full_4090/bc_best_actor.pt"
DEFAULT_RULE_TREE = "assets/akafox_rule_tree_r3a/rule_tree_optimal.json"
DEFAULT_ENV_FILE = ".env.riichilab"
DEFAULT_TOKEN_ENV = "RIICHILAB_BOT_TOKEN"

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
    if not path.is_file():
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


class _StandaloneMapleNetOnnxEngine:
    """Torch-free ONNX runtime engine matching `akafox.engines.MapleNetOnnxEngine`."""

    def __init__(
        self,
        onnx_path: str | Path,
        name: str = "akafox_onnx",
        version: int = 4,
        device: str = "cpu",
        deterministic: bool = True,
        temperature: float = 1.0,
        intra_op_num_threads: int = 4,
        enable_quick_eval: bool = True,
        enable_rule_based_agari_guard: bool = True,
    ) -> None:
        import onnxruntime as ort

        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = False
        self.version = int(version)
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard
        self.deterministic = deterministic
        self.temperature = temperature
        self.onnx_path = str(onnx_path)

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads > 0:
            opts.intra_op_num_threads = intra_op_num_threads

        avail = ort.get_available_providers()
        dev = str(device).lower()
        if (dev.startswith("cuda") or dev == "auto") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        if "policy_logits" in self.output_names:
            self._policy_output = "policy_logits"
        elif "logits" in self.output_names:
            self._policy_output = "logits"
        else:
            self._policy_output = self.output_names[0]
        self._expects_mask_input = len(self.input_names) >= 2

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        try:
            obs_np = np.stack(obs, axis=0).astype(np.float32, copy=False)
            masks_np = np.stack(masks, axis=0).astype(bool, copy=False)
            feed: dict[str, np.ndarray] = {self.input_names[0]: obs_np}
            if self._expects_mask_input:
                feed[self.input_names[1]] = masks_np

            raw = self.session.run([self._policy_output], feed)[0]
            logits = np.where(masks_np, np.asarray(raw, dtype=np.float32), -1e9).astype(
                np.float32, copy=False
            )
            batch_size = logits.shape[0]
            if self.deterministic:
                actions = np.argmax(logits, axis=-1).astype(np.int64)
                is_greedy = np.ones(batch_size, dtype=bool)
            else:
                temp = max(self.temperature, 1e-4)
                scaled = np.where(masks_np, logits / temp, -1e9)
                shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
                exp = np.where(masks_np, np.exp(shifted), 0.0)
                probs = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)
                cdf = np.cumsum(probs, axis=-1)
                cdf[:, -1] = 1.0
                u = np.random.random((batch_size, 1))
                actions = np.argmax(cdf >= u, axis=-1).astype(np.int64)
                is_greedy = np.zeros(batch_size, dtype=bool)
            return actions.tolist(), logits.tolist(), masks_np.tolist(), is_greedy.tolist()
        except Exception as exc:
            raise RuntimeError(f"StandaloneMapleNetOnnxEngine failed: {exc}\n{traceback.format_exc()}") from exc


def _load_rule_tree_engine_cls():
    """Imports `RuleTreeEngine`, falling back to direct module load in torch-free containers."""
    try:
        from akafox.rule_tree import RuleTreeEngine

        return RuleTreeEngine
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise

    candidates: list[Path] = [
        Path(__file__).resolve().parents[1] / "src" / "akafox" / "rule_tree.py",
    ]
    for entry in sys.path:
        if entry:
            candidates.append(Path(entry) / "akafox" / "rule_tree.py")

    for rule_tree_path in candidates:
        if rule_tree_path.is_file():
            spec = importlib.util.spec_from_file_location("_akafox_rule_tree_standalone", rule_tree_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.RuleTreeEngine
    raise ModuleNotFoundError("Could not locate akafox/rule_tree.py in repo or sys.path")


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
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        try:
            from akafox.engines import MapleNetOnnxEngine

            return MapleNetOnnxEngine(
                onnx_path=path,
                name=name,
                device=device,
                deterministic=deterministic,
                temperature=temperature,
                intra_op_num_threads=intra_op_threads,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            return _StandaloneMapleNetOnnxEngine(
                onnx_path=path,
                name=name,
                device=device,
                deterministic=deterministic,
                temperature=temperature,
                intra_op_num_threads=intra_op_threads,
            )
    if suffix == ".json":
        RuleTreeEngine = _load_rule_tree_engine_cls()
        return RuleTreeEngine.from_json(path, name=name)
    if suffix == ".pt":
        from akafox.engines import MapleNetEngine, load_maplenet_checkpoint

        model = load_maplenet_checkpoint(path, device=device)
        return MapleNetEngine(
            model=model,
            name=name,
            device=device,
            deterministic=deterministic,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported model extension: {path.suffix} (expected .onnx, .pt, or .json)")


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
    log_dir = Path(args.log_dir) if args.log_dir and args.log_dir.lower() != "none" else None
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
    """Smoke-tests MJAI event parsing, engine inference, `meta` stripping, and `request_id` echo."""
    handler = RiichiLabSessionHandler(engine=engine, log_dir=None, dump_protocol=dump_protocol)
    sample_events = [
        {"type": "start_game", "id": 0, "names": [getattr(engine, "name", "AkaFox-Bot"), "b1", "b2", "b3"]},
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
    assert "meta" not in reply, f"Internal libriichi meta leaked in {reply}"
    assert reply.get("type") in {"dahai", "reach", "ankan", "kakan", "hora", "ryukyoku"}, (
        f"Unexpected action type in {reply}"
    )
    print(
        f"[DRY-RUN OK] engine={type(engine).__name__} infer={handler.total_infer_ms:.2f}ms "
        f"reply={json.dumps(reply, ensure_ascii=False)}",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run AkaFox MapleNet or RuleTree on RiichiLab (riichi.dev).")
    p.add_argument(
        "--mode",
        choices=("validate", "ranked"),
        default="validate",
        help="WebSocket endpoint mode.",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_ONNX,
        help=f"Path to .onnx, .pt, or .json rule-tree model (default: {DEFAULT_ONNX}).",
    )
    p.add_argument(
        "--name",
        default=None,
        help="Bot display name (defaults to RIICHILAB_BOT_NAME, MapleNet-v0.1.0-lite, or MapleNet-v0.1.0-tree).",
    )
    p.add_argument("--device", default="cpu", help="Inference device (cpu or cuda).")
    p.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads.")
    p.add_argument("--url", default=None, help="Override WebSocket URL.")
    p.add_argument("--env-file", default=DEFAULT_ENV_FILE, help="Local env file with bot token.")
    p.add_argument(
        "--token-env",
        default=DEFAULT_TOKEN_ENV,
        help=f"Environment variable name holding the RiichiLab bot token (default: {DEFAULT_TOKEN_ENV}).",
    )
    p.add_argument("--log-dir", default="runs/riichilab/games", help="Directory for game logs (or 'none').")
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
        is_rule_tree = Path(args.model).suffix.lower() == ".json"
        if is_rule_tree:
            args.name = os.environ.get("RULE_BOT_NAME", "MapleNet-v0.1.0-tree")
        elif args.token_env == DEFAULT_TOKEN_ENV:
            args.name = os.environ.get("RIICHILAB_BOT_NAME", "MapleNet-v0.1.0-lite")
        else:
            args.name = "MapleNet-v0.1.0-lite"

    engine = build_engine(
        model_path=args.model,
        name=args.name,
        device=args.device,
        intra_op_threads=args.threads,
    )
    print(f"[MODEL] Loaded {args.model} ({type(engine).__name__}) as '{args.name}' on {args.device}", flush=True)

    if args.dry_run:
        return run_dry_run(engine, dump_protocol=True)

    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(
            f"[ERROR] Missing {args.token_env} (checked env and {args.env_file}).",
            file=sys.stderr,
        )
        return 1

    return asyncio.run(run_ws_loop(args, token=token, engine=engine))


if __name__ == "__main__":
    raise SystemExit(main())
