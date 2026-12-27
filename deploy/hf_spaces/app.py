"""Zero-dependency 24/7 RiichiLab Bot Supervisor & Status Server for Hugging Face Spaces.

Runs strictly on the Python standard library (`http.server`, `threading`, `subprocess`).
Manages up to two parallel RiichiLab bots inside a single container:
  1. `maplenet` (enabled when `RIICHILAB_BOT_TOKEN` is non-empty and `MAPLENET_ENABLED` is not false):
     Default model: `assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx`
  2. `rule` (enabled when `RULE_BOT_TOKEN` is non-empty and `RULE_BOT_ENABLED` is not false):
     Default model: `assets/akafox_rule_tree_r3a/rule_tree_optimal.json`

HTTP endpoints on `0.0.0.0:${PORT:-7860}`:
  - `GET  /health`                        : Unauthenticated minimal health JSON (for UptimeRobot / Cron-job.org).
  - `GET  /`                              : Live HTML status dashboard (protected by `DASHBOARD_TOKEN` if set).
  - `GET  /api/status`                    : Detailed JSON status + redacted log tails (protected by `DASHBOARD_TOKEN` if set).
  - `POST /api/restart?bot=maplenet|rule|all` : Remote restart (ALWAYS requires `DASHBOARD_TOKEN`).
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
BOT_SCRIPT = REPO_ROOT / "scripts" / "riichilab_bot.py"
BACKOFF_SCHEDULE_S = (5, 10, 30, 60)
LOG_RING_SIZE = 200
STABLE_UPTIME_RESET_S = 120.0

_RE_END_GAME = re.compile(r"\[GAME\]\s+end_game\s+#(\d+)")
_RE_START_GAME = re.compile(r"\[GAME\]\s+start_game\b")
_RE_BEARER = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)
_RE_TOKEN_PARAM = re.compile(r"((?:token|api[_-]?key|secret)\s*[=:]\s*)[^\s&\"']+", re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _collect_secret_values() -> list[str]:
    vals: list[str] = []
    for key in ("RIICHILAB_BOT_TOKEN", "RULE_BOT_TOKEN", "DASHBOARD_TOKEN"):
        v = os.environ.get(key, "").strip()
        if len(v) >= 4:
            vals.append(v)
    return vals


def sanitize_log_line(line: str, secrets_list: list[str] | None = None) -> str:
    """Strips any known secret tokens or Bearer/token patterns from a log line."""
    clean = line.rstrip("\r\n")
    for secret in secrets_list or _collect_secret_values():
        if secret and secret in clean:
            clean = clean.replace(secret, "[REDACTED]")
    clean = _RE_BEARER.sub(r"\1[REDACTED]", clean)
    clean = _RE_TOKEN_PARAM.sub(r"\1[REDACTED]", clean)
    return clean


def _count_finished_games_on_disk(log_dir: Path) -> int:
    """Counts game_*.jsonl files that contain an `end_game` record (best-effort)."""
    if not log_dir.is_dir():
        return 0
    count = 0
    try:
        for fp in log_dir.glob("game_*.jsonl"):
            try:
                if fp.stat().st_size == 0:
                    continue
                # Read tail up to 8 KB since `end_game` is near the end of each game file
                with fp.open("rb") as fh:
                    fh.seek(0, os.SEEK_END)
                    size = fh.tell()
                    fh.seek(max(0, size - 8192))
                    tail = fh.read().decode("utf-8", errors="ignore")
                if '"end_game"' in tail:
                    count += 1
            except OSError:
                continue
    except OSError:
        return 0
    return count


def _parse_bool_env(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "disabled")


@dataclass(frozen=True)
class BotSpec:
    key: str
    display_name: str
    token_env: str
    enabled_env: str
    model_path: str
    mode: str
    log_dir: Path
    threads: int = 2


class BotSupervisor:
    """Supervises a single `scripts/riichilab_bot.py` child process with backoff & ring logs."""

    def __init__(self, spec: BotSpec, stop_event: threading.Event) -> None:
        self.spec = spec
        self.stop_event = stop_event
        token_present = bool(os.environ.get(spec.token_env, "").strip())
        flag_enabled = _parse_bool_env(spec.enabled_env, default=True)
        self.enabled: bool = token_present and flag_enabled
        if not flag_enabled:
            self.disabled_reason: str | None = "paused_by_env"
        elif not token_present:
            self.disabled_reason = "missing_token"
        else:
            self.disabled_reason = None

        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self._restart_requested = False
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

        self.state: str = "starting" if self.enabled else "disabled"
        self.pid: int | None = None
        self.started_at: float | None = None
        self.last_activity_at: float | None = None
        self.restarts: int = 0
        self.last_exit_code: int | None = None
        self.next_retry_at: float | None = None
        self.in_game: bool = False
        self.session_games: int = 0
        self.prior_games: int = 0
        self.logs: collections.deque[str] = collections.deque(maxlen=LOG_RING_SIZE)

        if not self.enabled:
            if self.disabled_reason == "paused_by_env":
                self._append_log(
                    f"[SUPERVISOR] Standby: env `{spec.enabled_env}` is false; bot `{spec.key}` paused."
                )
            else:
                self._append_log(
                    f"[SUPERVISOR] Standby: env `{spec.token_env}` is not set; bot `{spec.key}` disabled."
                )

    def _append_log(self, text: str) -> None:
        clean = sanitize_log_line(text)
        stamp = _utc_now_iso()
        with self._lock:
            self.logs.append(f"{stamp} {clean}")
            self.last_activity_at = time.time()

    def start(self) -> None:
        if not self.enabled:
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"supervisor-{self.spec.key}",
            daemon=True,
        )
        self._thread.start()

    def request_restart(self) -> bool:
        """Signals an immediate graceful restart of this bot (returns False if disabled)."""
        if not self.enabled:
            return False
        self._append_log(f"[SUPERVISOR] Manual restart requested for `{self.spec.key}`.")
        with self._lock:
            self._restart_requested = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self._terminate_proc(proc)
        self._wake_event.set()
        return True

    def shutdown(self) -> None:
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self._terminate_proc(proc)
        self._wake_event.set()

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        except OSError:
            pass

    def _build_command(self) -> list[str]:
        return [
            sys.executable,
            "-u",
            str(BOT_SCRIPT),
            "--mode",
            self.spec.mode,
            "--model",
            self.spec.model_path,
            "--name",
            self.spec.display_name,
            "--token-env",
            self.spec.token_env,
            "--threads",
            str(self.spec.threads),
            "--log-dir",
            str(self.spec.log_dir),
            "--env-file",
            "/nonexistent.env",
            "--max-games",
            "0",
        ]

    def _run_loop(self) -> None:
        backoff_idx = 0
        first_launch = True

        while not self.stop_event.is_set():
            self._wake_event.clear()
            with self._lock:
                self._restart_requested = False

            model_p = Path(self.spec.model_path)
            if not model_p.is_file():
                with self._lock:
                    self.state = "error"
                    self.pid = None
                    self.started_at = None
                self._append_log(
                    f"[SUPERVISOR ERROR] Model file not found: {model_p}. Retrying in 60s."
                )
                with self._lock:
                    self.next_retry_at = time.time() + 60.0
                self._wait_or_wake(60.0)
                continue

            try:
                self.spec.log_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self._append_log(f"[SUPERVISOR WARN] Could not create log_dir {self.spec.log_dir}: {exc}")

            env = os.environ.copy()
            src_dir = str(REPO_ROOT / "src")
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else src_dir
            env["PYTHONUNBUFFERED"] = "1"

            cmd = self._build_command()
            if not first_launch:
                with self._lock:
                    self.restarts += 1
            first_launch = False

            with self._lock:
                self.state = "starting"
                self.next_retry_at = None
                self.session_games = 0
                self.in_game = False

            self._append_log(
                f"[SUPERVISOR] Launching `{self.spec.key}` (mode={self.spec.mode}, model={model_p.name})"
            )

            launch_t = time.time()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except OSError as exc:
                with self._lock:
                    self.state = "error"
                    self.pid = None
                self._append_log(f"[SUPERVISOR ERROR] Failed to spawn process: {exc}")
                delay = BACKOFF_SCHEDULE_S[min(backoff_idx, len(BACKOFF_SCHEDULE_S) - 1)]
                backoff_idx = min(backoff_idx + 1, len(BACKOFF_SCHEDULE_S) - 1)
                with self._lock:
                    self.next_retry_at = time.time() + delay
                self._wait_or_wake(delay)
                continue

            with self._lock:
                self._proc = proc
                self.pid = proc.pid
                self.started_at = launch_t
                self.state = "running"

            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    clean = sanitize_log_line(raw_line)
                    if not clean:
                        continue
                    self._parse_progress(clean)
                    self._append_log(clean)

            rc = proc.wait()
            ran_s = time.time() - launch_t

            with self._lock:
                self._proc = None
                self.pid = None
                self.last_exit_code = rc
                self.in_game = False
                self.prior_games += self.session_games
                self.session_games = 0
                manual = self._restart_requested

            if self.stop_event.is_set():
                with self._lock:
                    self.state = "stopping"
                break

            if manual:
                backoff_idx = 0
                self._append_log(f"[SUPERVISOR] `{self.spec.key}` stopped for manual restart (rc={rc}).")
                continue

            if ran_s >= STABLE_UPTIME_RESET_S:
                backoff_idx = 0

            delay = BACKOFF_SCHEDULE_S[min(backoff_idx, len(BACKOFF_SCHEDULE_S) - 1)]
            backoff_idx = min(backoff_idx + 1, len(BACKOFF_SCHEDULE_S) - 1)
            with self._lock:
                self.state = "backoff"
                self.started_at = None
                self.next_retry_at = time.time() + delay

            self._append_log(
                f"[SUPERVISOR] `{self.spec.key}` exited (rc={rc}, ran={ran_s:.1f}s); restarting in {delay}s."
            )
            self._wait_or_wake(delay)

    def _parse_progress(self, line: str) -> None:
        if _RE_START_GAME.search(line):
            with self._lock:
                self.in_game = True
            return
        m = _RE_END_GAME.search(line)
        if m:
            try:
                num = int(m.group(1))
            except ValueError:
                num = 0
            with self._lock:
                self.in_game = False
                self.session_games = max(self.session_games, num)

    def _wait_or_wake(self, seconds: float) -> None:
        deadline = time.time() + seconds
        while not self.stop_event.is_set() and not self._wake_event.is_set():
            rem = deadline - time.time()
            if rem <= 0:
                break
            self._wake_event.wait(timeout=min(rem, 1.0))

    def health_summary(self) -> dict[str, Any]:
        with self._lock:
            games = max(self.prior_games + self.session_games, _count_finished_games_on_disk(self.spec.log_dir))
            return {
                "enabled": self.enabled,
                "disabled_reason": self.disabled_reason,
                "state": self.state,
                "games_completed": games,
                "restarts": self.restarts,
            }

    def full_status(self, log_tail: int = 80) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            uptime_s = round(now - self.started_at, 1) if self.started_at else 0.0
            retry_in = (
                round(max(0.0, self.next_retry_at - now), 1)
                if self.next_retry_at and self.state == "backoff"
                else None
            )
            disk_games = _count_finished_games_on_disk(self.spec.log_dir)
            games_completed = max(self.prior_games + self.session_games, disk_games)
            logs_list = list(self.logs)[-max(1, min(log_tail, LOG_RING_SIZE)) :]
            return {
                "key": self.spec.key,
                "name": self.spec.display_name,
                "enabled": self.enabled,
                "disabled_reason": self.disabled_reason,
                "enabled_env": self.spec.enabled_env,
                "token_env": self.spec.token_env,
                "state": self.state,
                "in_game": self.in_game,
                "mode": self.spec.mode,
                "model": Path(self.spec.model_path).name,
                "pid": self.pid,
                "uptime_s": uptime_s,
                "restarts": self.restarts,
                "games_completed": games_completed,
                "last_exit_code": self.last_exit_code,
                "next_retry_in_s": retry_in,
                "recent_logs": logs_list,
            }


def build_supervisors(stop_event: threading.Event) -> dict[str, BotSupervisor]:
    log_root = Path(os.environ.get("LOG_ROOT", "/tmp/akafox_riichilab"))
    default_maplenet = str(REPO_ROOT / "assets" / "akafox_maplenet_6L_256_int8" / "akafox_maplenet_6L_256_int8.onnx")
    default_rule = str(REPO_ROOT / "assets" / "akafox_rule_tree_r3a" / "rule_tree_optimal.json")

    def _safe_int(val: str, default: int) -> int:
        try:
            return max(1, int(val))
        except (TypeError, ValueError):
            return default

    specs = [
        BotSpec(
            key="maplenet",
            display_name=os.environ.get("MAPLENET_BOT_NAME", "MapleNet-v0.1.0-lite").strip()
            or "MapleNet-v0.1.0-lite",
            token_env="RIICHILAB_BOT_TOKEN",
            enabled_env="MAPLENET_ENABLED",
            model_path=os.environ.get("MAPLENET_MODEL_PATH", default_maplenet).strip()
            or default_maplenet,
            mode=os.environ.get("MAPLENET_MODE", "ranked").strip() or "ranked",
            log_dir=log_root / "maplenet",
            threads=_safe_int(os.environ.get("MAPLENET_THREADS", "2"), 2),
        ),
        BotSpec(
            key="rule",
            display_name=os.environ.get("RULE_BOT_NAME", "MapleNet-v0.1.0-tree").strip()
            or "MapleNet-v0.1.0-tree",
            token_env="RULE_BOT_TOKEN",
            enabled_env="RULE_BOT_ENABLED",
            model_path=os.environ.get("RULE_BOT_MODEL_PATH", default_rule).strip()
            or default_rule,
            mode=os.environ.get("RULE_BOT_MODE", "ranked").strip() or "ranked",
            log_dir=log_root / "rule_bot",
            threads=1,
        ),
    ]
    return {s.key: BotSupervisor(s, stop_event) for s in specs}


LOGIN_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AkaFox RiichiLab · 鉴权</title>
<style>
  body { margin:0; min-height:100vh; display:grid; place-items:center; background:#0e1116; color:#e6edf3;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; }
  .box { width:min(380px,90vw); background:#161b22; border:1px solid #262c36; border-radius:12px; padding:24px; }
  h1 { font-size:17px; margin:0 0 8px; }
  p { font-size:13px; color:#8b949e; margin:0 0 16px; }
  input { width:100%; box-sizing:border-box; padding:9px 11px; border-radius:8px; border:1px solid #30363d;
          background:#0d1117; color:#e6edf3; font-size:14px; margin-bottom:12px; }
  button { width:100%; padding:9px; border-radius:8px; border:none; background:#238636; color:#fff;
           font-size:14px; font-weight:600; cursor:pointer; }
  button:hover { background:#2ea043; }
</style>
</head>
<body>
  <form class="box" method="GET" action="/">
    <h1>AkaFox RiichiLab 托管面板</h1>
    <p>请输入 <code>DASHBOARD_TOKEN</code> 查看实时状态与日志（<code>/health</code> 保持免鉴权）。</p>
    <input type="password" name="token" placeholder="DASHBOARD_TOKEN" required autofocus />
    <button type="submit">进入控制台</button>
  </form>
</body>
</html>
"""


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AkaFox · RiichiLab 24/7 托管状态</title>
<style>
  :root {
    --bg:#0e1116; --panel:#161b22; --border:#262c36; --text:#e6edf3; --muted:#8b949e;
    --accent:#58a6ff; --good:#3fb950; --warn:#d29922; --bad:#f85149;
  }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px 18px; background:var(--bg); color:var(--text);
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC",sans-serif; line-height:1.5; }
  .wrap { max-width:1040px; margin:0 auto; }
  header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:18px; }
  h1 { margin:0; font-size:19px; font-weight:600; }
  .sub { font-size:12px; color:var(--muted); }
  .actions { display:flex; gap:8px; align-items:center; }
  button { font-size:12px; padding:6px 12px; border-radius:7px; border:1px solid var(--border);
           background:var(--panel); color:var(--text); cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .grid { display:grid; grid-template-columns:repeat(2, 1fr); gap:14px; margin-bottom:16px; }
  @media (max-width:780px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  .card-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px; }
  .bot-title { font-size:15px; font-weight:600; }
  .pill { font-size:11px; padding:2px 9px; border-radius:999px; border:1px solid var(--border); color:var(--muted); }
  .pill.running { color:var(--good); border-color:rgba(63,185,80,.45); }
  .pill.backoff, .pill.starting { color:var(--warn); border-color:rgba(210,153,34,.45); }
  .pill.error { color:var(--bad); border-color:rgba(248,81,73,.45); }
  .kv { display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin:10px 0 12px; }
  .k { font-size:11px; color:var(--muted); }
  .v { font-size:16px; font-weight:600; font-variant-numeric:tabular-nums; }
  .meta { font-size:12px; color:var(--muted); margin-bottom:10px; word-break:break-all; }
  pre { margin:0; padding:10px 12px; border-radius:8px; background:#0d1117; border:1px solid var(--border);
        font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:11.5px; color:#c9d1d9;
        max-height:260px; overflow:auto; white-space:pre-wrap; word-break:break-word; }
  .toast { font-size:12px; color:var(--accent); min-height:18px; margin-bottom:10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AkaFox · RiichiLab 24/7 云端托管</h1>
      <div class="sub" id="serverMeta">正在加载实时状态...</div>
    </div>
    <div class="actions">
      <button id="refreshBtn">立即刷新</button>
      <button id="restartAllBtn">重启全部 Bot</button>
    </div>
  </header>
  <div class="toast" id="toast"></div>
  <div class="grid" id="botsGrid"></div>
</div>
<script>
const params = new URLSearchParams(location.search);
const TOKEN = params.get("token") || "";

function authHeaders() {
  return TOKEN ? { "Authorization": "Bearer " + TOKEN } : {};
}
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}
function fmtUptime(s) {
  s = Math.floor(s || 0);
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}
function setToast(msg) {
  document.getElementById("toast").textContent = msg || "";
}
async function restartBot(target) {
  setToast(`正在请求重启 ${target}...`);
  try {
    const url = `/api/restart?bot=${encodeURIComponent(target)}`;
    const res = await fetch(url, { method: "POST", headers: authHeaders() });
    const data = await res.json();
    if (!res.ok) {
      setToast(`重启失败 (${res.status}): ${data.error || "unknown"}`);
    } else {
      setToast(`已触发重启: ${(data.restarted || []).join(", ") || "无已启用 Bot"}`);
      setTimeout(loadStatus, 1000);
    }
  } catch (e) {
    setToast(`请求异常: ${e}`);
  }
}
function render(data) {
  const canRestart = !!data.restart_enabled;
  document.getElementById("restartAllBtn").disabled = !canRestart;
  document.getElementById("serverMeta").textContent =
    `容器运行时长 ${fmtUptime(data.uptime_s)} · 更新于 ${data.server_time_utc} · 远程重启 ${canRestart ? "已启用" : "需配置 DASHBOARD_TOKEN"}`;

  const grid = document.getElementById("botsGrid");
  const bots = Object.values(data.bots || {});
  grid.innerHTML = bots.map(b => {
    const stateLabel = b.state === "running" ? (b.in_game ? "对局中" : "在线待命")
      : b.state === "disabled" ? (b.disabled_reason === "paused_by_env" ? "手动暂停（待机）" : "未配置 Token（待机）")
      : b.state === "backoff" ? `退避重连 (${b.next_retry_in_s ?? "?"}s)`
      : b.state;
    const logs = (b.recent_logs || []).slice(-60).join("\n") || "(暂无日志)";
    return `<div class="card">
      <div class="card-head">
        <div class="bot-title">${esc(b.name)} <span class="sub">(${esc(b.key)})</span></div>
        <span class="pill ${esc(b.state)}">${esc(stateLabel)}</span>
      </div>
      <div class="meta">模型: <code>${esc(b.model)}</code> · 模式: <code>${esc(b.mode)}</code> · 开关: <code>${esc(b.enabled_env)}</code> · Token: <code>${esc(b.token_env)}</code></div>
      <div class="kv">
        <div><div class="k">运行时长</div><div class="v">${fmtUptime(b.uptime_s)}</div></div>
        <div><div class="k">完结局数</div><div class="v">${b.games_completed}</div></div>
        <div><div class="k">重启次数</div><div class="v">${b.restarts}</div></div>
      </div>
      <div style="margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;">
        <span class="sub">PID: ${b.pid ?? "—"} · 上次退出码: ${b.last_exit_code ?? "—"}</span>
        <button onclick="restartBot('${esc(b.key)}')" ${(!canRestart || !b.enabled) ? "disabled" : ""}>重启此 Bot</button>
      </div>
      <pre>${esc(logs)}</pre>
    </div>`;
  }).join("");
}
async function loadStatus() {
  try {
    const res = await fetch("/api/status", { headers: authHeaders(), cache: "no-store" });
    if (res.status === 401) {
      setToast("鉴权失效，请刷新并输入正确的 DASHBOARD_TOKEN。");
      return;
    }
    render(await res.json());
  } catch (e) {
    setToast(`拉取状态失败: ${e}`);
  }
}
document.getElementById("refreshBtn").onclick = loadStatus;
document.getElementById("restartAllBtn").onclick = () => restartBot("all");
loadStatus();
setInterval(loadStatus, 10000);
</script>
</body>
</html>
"""


def make_handler(
    supervisors: dict[str, BotSupervisor],
    server_started_at: float,
    dashboard_token: str,
):
    class Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", code=code)

        def _extract_token(self, query: dict[str, list[str]]) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            vals = query.get("token")
            if vals:
                return vals[0].strip()
            return ""

        def _is_authorized(self, query: dict[str, list[str]]) -> bool:
            if not dashboard_token:
                return True
            supplied = self._extract_token(query)
            return bool(supplied) and secrets.compare_digest(supplied, dashboard_token)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            # Unauthenticated minimal keep-alive endpoint (for UptimeRobot / Cron-job.org)
            if path == "/health":
                payload = {
                    "ok": True,
                    "uptime_s": round(time.time() - server_started_at, 1),
                    "bots": {k: sup.health_summary() for k, sup in supervisors.items()},
                }
                self._send_json(payload, code=200)
                return

            if path in ("/", "/index.html"):
                if not self._is_authorized(query):
                    self._send_bytes(LOGIN_HTML.encode("utf-8"), "text/html; charset=utf-8", code=401)
                    return
                self._send_bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8", code=200)
                return

            if path == "/api/status":
                if not self._is_authorized(query):
                    self._send_json({"error": "unauthorized"}, code=401)
                    return
                tail = 80
                if "tail" in query:
                    try:
                        tail = max(1, min(int(query["tail"][0]), LOG_RING_SIZE))
                    except ValueError:
                        tail = 80
                payload = {
                    "ok": True,
                    "server_time_utc": _utc_now_iso(),
                    "uptime_s": round(time.time() - server_started_at, 1),
                    "auth_required": bool(dashboard_token),
                    "restart_enabled": bool(dashboard_token),
                    "bots": {k: sup.full_status(log_tail=tail) for k, sup in supervisors.items()},
                }
                self._send_json(payload, code=200)
                return

            self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/api/restart":
                if not dashboard_token:
                    self._send_json(
                        {"error": "DASHBOARD_TOKEN is not configured; remote restart is disabled"},
                        code=403,
                    )
                    return
                if not self._is_authorized(query):
                    self._send_json({"error": "unauthorized"}, code=401)
                    return

                target = (query.get("bot", ["all"])[0] or "all").strip().lower()
                if target not in ("maplenet", "rule", "all"):
                    self._send_json(
                        {"error": f"invalid bot target: {html.escape(target)} (expected maplenet|rule|all)"},
                        code=400,
                    )
                    return

                keys = list(supervisors.keys()) if target == "all" else [target]
                restarted: list[str] = []
                skipped: list[str] = []
                for k in keys:
                    if supervisors[k].request_restart():
                        restarted.append(k)
                    else:
                        skipped.append(k)
                self._send_json({"ok": True, "restarted": restarted, "skipped_disabled": skipped}, code=200)
                return

            self._send_json({"error": "not found"}, code=404)

        def log_message(self, format: str, *args: Any) -> None:
            # Never log raw query strings (which may carry `?token=...`)
            return

    return Handler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AkaFox HF Spaces 24/7 RiichiLab supervisor & HTTP status server.")
    p.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="HTTP bind host.")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")), help="HTTP bind port.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    dashboard_token = os.environ.get("DASHBOARD_TOKEN", "").strip()
    stop_event = threading.Event()
    server_started_at = time.time()

    supervisors = build_supervisors(stop_event)
    for sup in supervisors.values():
        sup.start()

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(supervisors, server_started_at, dashboard_token),
    )

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"[APP] Received signal {signum}; shutting down...", flush=True)
        stop_event.set()
        for sup in supervisors.values():
            sup.shutdown()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    enabled_list = [k for k, s in supervisors.items() if s.enabled]
    print(
        f"[APP] Listening on http://{args.host}:{args.port} | enabled_bots={enabled_list or ['none (standby)']} "
        f"| dashboard_auth={'on' if dashboard_token else 'off'}",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        stop_event.set()
        for sup in supervisors.values():
            sup.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
