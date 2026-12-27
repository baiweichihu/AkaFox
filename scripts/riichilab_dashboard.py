"""Minimalist local Web dashboard for RiichiLab (riichi.dev) progress & ranking.

Zero external dependencies (Python stdlib `http.server` + inline SVG charts).
Serves strictly on localhost (`127.0.0.1:8765` by default). Never touches `web/`.

Data sources:
  1. Local MJAI logs: `runs/riichilab/games/game_*.jsonl` (read locally, real-time)
  2. RiichiLab public API: `https://api.riichi.dev/api/v1/leaderboard?activity=all`
     Fetched politely at most once per `--poll-interval` (default: 900s / 15 min)
     and cached at `runs/riichilab/leaderboard_cache.json` to respect ToS.

Usage:
  python scripts/riichilab_dashboard.py
  python scripts/riichilab_dashboard.py --port 8765 --poll-interval 900
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_LOG_DIR = Path("runs/riichilab/games")
DEFAULT_CACHE_PATH = Path("runs/riichilab/leaderboard_cache.json")
# Exclude known Bot Validation game(s) where end_game closes the log before validation_result.
KNOWN_VALIDATION_UUIDS = frozenset({"c1aa4a71-c2a6-4d16-bcfc-a706a85fd616"})
LEADERBOARD_URL = "https://api.riichi.dev/api/v1/leaderboard?activity=all"
BOT_DETAIL_URL = "https://api.riichi.dev/api/v1/bots/{bot_id}"
USER_AGENT = "AkaFox-MapleNet-Dashboard/0.1 (respectful 15min poll)"

# Standard M-league / Riichi hanchan pt: (score - 30000) / 1000 + uma (+30/+10/-10/-30)
UMA_TABLE = (30.0, 10.0, -10.0, -30.0)


def _calc_rank_and_pt(scores: list[int], seat: int) -> tuple[int, float]:
    """Computes 1-indexed placement (tie-break by seat order) and standard pt."""
    if not scores or seat < 0 or seat >= len(scores):
        return 0, 0.0
    my_score = scores[seat]
    rank = 1
    for i, s in enumerate(scores):
        if s > my_score or (s == my_score and i < seat):
            rank += 1
    uma = UMA_TABLE[rank - 1] if 1 <= rank <= 4 else 0.0
    pt = (my_score - 30000) / 1000.0 + uma
    return rank, round(pt, 1)


def parse_local_games(log_dir: Path) -> dict[str, Any]:
    """Parses finished and in-progress games from `game_*.jsonl`."""
    finished: list[dict[str, Any]] = []
    in_progress: dict[str, Any] | None = None

    if not log_dir.exists():
        return {"finished": [], "in_progress": None, "summary": _empty_summary()}

    files = sorted(log_dir.glob("game_*.jsonl"))
    for fp in files:
        if fp.stat().st_size == 0:
            in_progress = {
                "file": fp.name,
                "status": "waiting_start",
                "kyoku": "-",
                "actions": 0,
                "updated_at": datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
            continue

        seat = 0
        game_uuid = None
        start_ts = None
        end_ts = None
        end_scores = None
        last_kyoku = "-"
        actions = 0
        is_validation = False
        kyoku_count = 0

        try:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    direction = rec.get("dir")
                    msg = rec.get("msg") or {}
                    mtype = msg.get("type")
                    ts = rec.get("ts")

                    if mtype == "start_game":
                        seat = int(msg.get("id", 0))
                        game_uuid = msg.get("game_uuid")
                        start_ts = ts
                    elif mtype == "start_kyoku":
                        kyoku_count += 1
                        bakaze = msg.get("bakaze", "?")
                        kyoku = msg.get("kyoku", "?")
                        honba = msg.get("honba", 0)
                        last_kyoku = f"{bakaze}{kyoku} ({honba}本场)"
                    elif direction == "out":
                        actions += 1
                    elif mtype == "validation_result":
                        is_validation = True
                    elif mtype == "end_game":
                        end_scores = msg.get("scores")
                        end_ts = ts
        except OSError:
            continue

        if is_validation or (game_uuid in KNOWN_VALIDATION_UUIDS):
            continue

        if end_scores and isinstance(end_scores, list) and len(end_scores) == 4:
            rank, pt = _calc_rank_and_pt([int(x) for x in end_scores], seat)
            duration_s = round(end_ts - start_ts, 1) if (start_ts and end_ts) else None
            finished.append(
                {
                    "index": len(finished) + 1,
                    "file": fp.name,
                    "game_uuid": game_uuid,
                    "seat": seat,
                    "rank": rank,
                    "score": int(end_scores[seat]),
                    "scores": [int(x) for x in end_scores],
                    "pt": pt,
                    "kyoku_count": kyoku_count,
                    "actions": actions,
                    "duration_s": duration_s,
                    "ended_at": (
                        datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat()
                        if end_ts
                        else datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).isoformat()
                    ),
                }
            )
        else:
            in_progress = {
                "file": fp.name,
                "game_uuid": game_uuid,
                "status": "playing",
                "seat": seat,
                "kyoku": last_kyoku,
                "actions": actions,
                "updated_at": datetime.fromtimestamp(fp.stat().st_mtime, tz=timezone.utc).isoformat(),
            }

    cum_pt = 0.0
    rank_counts = [0, 0, 0, 0]
    for g in finished:
        cum_pt = round(cum_pt + g["pt"], 1)
        g["cum_pt"] = cum_pt
        if 1 <= g["rank"] <= 4:
            rank_counts[g["rank"] - 1] += 1

    n = len(finished)
    avg_rank = round(sum(g["rank"] for g in finished) / n, 3) if n else None
    avg_score = round(sum(g["score"] for g in finished) / n) if n else None
    summary = {
        "total_games": n,
        "avg_rank": avg_rank,
        "avg_score": avg_score,
        "total_pt": round(cum_pt, 1),
        "rank_counts": rank_counts,
    }
    return {"finished": finished, "in_progress": in_progress, "summary": summary}


def _empty_summary() -> dict[str, Any]:
    return {
        "total_games": 0,
        "avg_rank": None,
        "avg_score": None,
        "total_pt": 0.0,
        "rank_counts": [0, 0, 0, 0],
    }


class LeaderboardCache:
    """Thread-safe, disk-cached polite fetcher for RiichiLab public API."""

    def __init__(
        self,
        cache_path: Path,
        bot_match: str = "MapleNet",
        poll_interval_s: int = 900,
        manual_cooldown_s: int = 60,
    ) -> None:
        self.cache_path = cache_path
        self.bot_match = bot_match.lower()
        self.poll_interval_s = max(60, int(poll_interval_s))
        self.manual_cooldown_s = max(15, int(manual_cooldown_s))
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {"fetched_at": 0.0, "status": "not_fetched", "error": None, "bot": None, "top5": [], "total_listed": 0}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {"fetched_at": 0.0, "status": "not_fetched", "error": None, "bot": None, "top5": [], "total_listed": 0}

    def _save_cache(self, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _http_get_json(self, url: str) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def refresh(self, force: bool = False) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            age = now - float(self._data.get("fetched_at", 0.0))
            min_wait = self.manual_cooldown_s if force else self.poll_interval_s
            if age < min_wait:
                return dict(self._data)

        try:
            lb_json = self._http_get_json(LEADERBOARD_URL)
            rows = lb_json.get("data", []) if isinstance(lb_json, dict) else []
            found = None
            for row in rows:
                bname = str(row.get("bot_name", "")).lower()
                if self.bot_match in bname:
                    found = row
                    break

            bot_info = None
            if found is not None:
                bot_info = {
                    "bot_id": found.get("bot_id"),
                    "bot_name": found.get("bot_name"),
                    "rating": found.get("rating"),
                    "current_rank": found.get("current_rank"),
                    "total_games": found.get("total_games"),
                    "total_score": found.get("total_score"),
                    "rating_1w_delta": found.get("rating_1w_delta"),
                    "rank_1w_delta": found.get("rank_1w_delta"),
                    "last_played_at": found.get("last_played_at"),
                }
                # Best-effort detail lookup for exact rating if available
                try:
                    bid = found.get("bot_id")
                    if isinstance(bid, int):
                        detail = self._http_get_json(BOT_DETAIL_URL.format(bot_id=bid))
                        if isinstance(detail, dict) and isinstance(detail.get("data"), dict):
                            d = detail["data"]
                            if d.get("rating") is not None:
                                bot_info["rating"] = d.get("rating")
                            if d.get("current_rank") is not None:
                                bot_info["current_rank"] = d.get("current_rank")
                except Exception:
                    pass

            top5 = [
                {
                    "rank": r.get("current_rank"),
                    "bot_name": r.get("bot_name"),
                    "rating": r.get("rating"),
                }
                for r in rows[:5]
            ]
            payload = {
                "fetched_at": time.time(),
                "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
                "status": "ok",
                "error": None,
                "bot": bot_info,
                "top5": top5,
                "total_listed": len(rows),
                "poll_interval_s": self.poll_interval_s,
            }
            with self._lock:
                self._data = payload
                self._save_cache(payload)
            return dict(payload)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            with self._lock:
                self._data["last_attempt_at"] = time.time()
                self._data["error"] = str(exc)
                if not self._data.get("fetched_at"):
                    self._data["status"] = "error"
                return dict(self._data)

    def get(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MapleNet · RiichiLab 看板</title>
<style>
  :root {
    --bg: #0e1116;
    --panel: #161b22;
    --border: #262c36;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --good: #3fb950;
    --warn: #d29922;
    --bad: #f85149;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px 20px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 980px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px; margin-bottom: 18px;
  }
  h1 { font-size: 18px; margin: 0; font-weight: 600; letter-spacing: 0.2px; }
  .sub { font-size: 12px; color: var(--muted); }
  .right { display: flex; align-items: center; gap: 10px; }
  .pill {
    font-size: 12px; padding: 3px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  }
  .pill.live { color: var(--good); border-color: rgba(63,185,80,.4); }
  button {
    font-size: 12px; padding: 5px 12px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  .kpis {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px;
  }
  @media (max-width: 720px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  .label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .val { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .hint { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px; }
  @media (max-width: 760px) { .charts { grid-template-columns: 1fr; } }
  .chart-head {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 8px; font-size: 13px; font-weight: 500;
  }
  .seg { display: inline-flex; gap: 4px; }
  .seg button { padding: 2px 8px; font-size: 11px; }
  .seg button.active { border-color: var(--accent); color: var(--accent); }
  svg { width: 100%; height: 190px; display: block; overflow: visible; }
  .live-bar {
    font-size: 12px; color: var(--muted); margin-bottom: 14px;
    padding: 8px 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  .r1 { color: var(--good); font-weight: 600; }
  .r2 { color: var(--accent); font-weight: 600; }
  .r3 { color: var(--warn); font-weight: 600; }
  .r4 { color: var(--bad); font-weight: 600; }
  .pos { color: var(--good); }
  .neg { color: var(--bad); }
  .empty { color: var(--muted); font-size: 12px; text-align: center; padding: 28px 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MapleNet-v0.1.0-lite · RiichiLab</h1>
      <div class="sub" id="metaLine">本地日志实时读取 · 排行每 15 分钟礼貌抓取</div>
    </div>
    <div class="right">
      <span class="pill" id="statusPill">读取中...</span>
      <button id="refreshLbBtn">刷新排行</button>
    </div>
  </header>

  <div class="kpis">
    <div class="card">
      <div class="label">实时排位分 (Rating)</div>
      <div class="val" id="kRating">—</div>
      <div class="hint" id="kRatingHint">等待上榜 / API 抓取</div>
    </div>
    <div class="card">
      <div class="label">排行榜名次</div>
      <div class="val" id="kRank">—</div>
      <div class="hint" id="kRankHint">—</div>
    </div>
    <div class="card">
      <div class="label">已完成局数 / 均顺</div>
      <div class="val" id="kGames">0</div>
      <div class="hint" id="kRankDist">1/2/3/4: 0/0/0/0</div>
    </div>
    <div class="card">
      <div class="label">累计 Pt (+30/+10/-10/-30)</div>
      <div class="val" id="kPt">0.0</div>
      <div class="hint" id="kAvgScore">均点: —</div>
    </div>
  </div>

  <div class="live-bar" id="liveBar">当前状态：检测中...</div>

  <div class="charts">
    <div class="card">
      <div class="chart-head">
        <span>顺位折线图（1 在上 · 4 在下）</span>
        <span class="sub">虚线为 2.5</span>
      </div>
      <div id="rankChart"></div>
    </div>
    <div class="card">
      <div class="chart-head">
        <span>Pt 折线图</span>
        <span class="seg">
          <button id="modeCum" class="active">累计</button>
          <button id="modeGame">单局</button>
        </span>
      </div>
      <div id="ptChart"></div>
    </div>
  </div>

  <div class="card">
    <div class="chart-head">
      <span>最近对局（最多 20 局）</span>
      <span class="sub" id="lbTopLine"></span>
    </div>
    <div id="gamesTable"></div>
  </div>
</div>

<script>
let ptMode = "cum";
let lastData = null;

document.getElementById("modeCum").onclick = () => {
  ptMode = "cum";
  document.getElementById("modeCum").classList.add("active");
  document.getElementById("modeGame").classList.remove("active");
  if (lastData) renderCharts(lastData.games.finished);
};
document.getElementById("modeGame").onclick = () => {
  ptMode = "game";
  document.getElementById("modeGame").classList.add("active");
  document.getElementById("modeCum").classList.remove("active");
  if (lastData) renderCharts(lastData.games.finished);
};
document.getElementById("refreshLbBtn").onclick = async () => {
  const btn = document.getElementById("refreshLbBtn");
  btn.disabled = true; btn.textContent = "请求中...";
  try { await fetch("/api/refresh", { method: "POST" }); await load(); }
  finally { setTimeout(() => { btn.disabled = false; btn.textContent = "刷新排行"; }, 1200); }
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function drawLineChart(containerId, values, opts) {
  const el = document.getElementById(containerId);
  if (!values || values.length === 0) {
    el.innerHTML = '<div class="empty">暂无已完成对局</div>';
    return;
  }
  const W = 440, H = 180, P = { l: 34, r: 12, t: 12, b: 22 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  let ymin = opts.ymin, ymax = opts.ymax;
  if (ymin === undefined || ymax === undefined) {
    ymin = Math.min(...values, opts.ref ?? 0);
    ymax = Math.max(...values, opts.ref ?? 0);
    if (ymin === ymax) { ymin -= 10; ymax += 10; }
    const pad = (ymax - ymin) * 0.12;
    ymin -= pad; ymax += pad;
  }
  const x = i => P.l + (values.length === 1 ? iw / 2 : (i / (values.length - 1)) * iw);
  const y = v => opts.invert
    ? P.t + ((v - ymin) / (ymax - ymin)) * ih
    : P.t + ih - ((v - ymin) / (ymax - ymin)) * ih;

  let grid = "";
  const ticks = opts.ticks || [ymin, (ymin + ymax) / 2, ymax];
  for (const t of ticks) {
    const yy = y(t).toFixed(1);
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W-P.r}" y2="${yy}" stroke="#262c36" stroke-width="1"/>`;
    grid += `<text x="${P.l-6}" y="${+yy+4}" fill="#8b949e" font-size="10" text-anchor="end">${Number.isInteger(t)?t:t.toFixed(1)}</text>`;
  }
  if (opts.ref !== undefined) {
    const ry = y(opts.ref).toFixed(1);
    grid += `<line x1="${P.l}" y1="${ry}" x2="${W-P.r}" y2="${ry}" stroke="#8b949e" stroke-dasharray="4 4" stroke-width="1"/>`;
  }
  const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const line = values.length > 1
    ? `<polyline fill="none" stroke="${opts.color}" stroke-width="2" points="${pts}"/>`
    : "";
  const dots = values.map((v, i) =>
    `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.2" fill="${opts.color}"><title>#${i+1}: ${v}</title></circle>`
  ).join("");
  const xLabels = `<text x="${P.l}" y="${H-4}" fill="#8b949e" font-size="10">#1</text>` +
    (values.length > 1 ? `<text x="${W-P.r}" y="${H-4}" fill="#8b949e" font-size="10" text-anchor="end">#${values.length}</text>` : "");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${line}${dots}${xLabels}</svg>`;
}

function renderCharts(games) {
  drawLineChart("rankChart", games.map(g => g.rank), {
    ymin: 1, ymax: 4, invert: true, ticks: [1, 2, 3, 4], ref: 2.5, color: "#58a6ff"
  });
  const vals = games.map(g => ptMode === "cum" ? g.cum_pt : g.pt);
  drawLineChart("ptChart", vals, { ref: 0, color: "#3fb950" });
}

function render(data) {
  lastData = data;
  const s = data.games.summary;
  const lb = data.leaderboard;
  const bot = lb.bot;

  document.getElementById("kRating").textContent = bot && bot.rating != null ? bot.rating : "—";
  document.getElementById("kRatingHint").textContent = bot
    ? `1w 变动: ${bot.rating_1w_delta ?? "新上榜"} · API 局数 ${bot.total_games ?? "—"}`
    : (lb.status === "ok" ? `暂未进入榜单（当前抓取 ${lb.total_listed} 名）` : `榜单状态: ${lb.error || lb.status}`);

  document.getElementById("kRank").textContent = bot && bot.current_rank != null ? `#${bot.current_rank}` : "—";
  document.getElementById("kRankHint").textContent = bot && bot.last_played_at
    ? `最近活跃: ${bot.last_played_at} UTC`
    : (lb.fetched_at_iso ? `榜单缓存: ${fmtTime(lb.fetched_at_iso)}` : "等待首次抓取");

  document.getElementById("kGames").textContent = s.avg_rank != null
    ? `${s.total_games} / ${s.avg_rank.toFixed(2)}`
    : `${s.total_games}`;
  document.getElementById("kRankDist").textContent = `1/2/3/4 位: ${s.rank_counts.join(" / ")}`;

  const ptEl = document.getElementById("kPt");
  ptEl.textContent = (s.total_pt > 0 ? "+" : "") + s.total_pt.toFixed(1);
  ptEl.className = "val " + (s.total_pt > 0 ? "pos" : (s.total_pt < 0 ? "neg" : ""));
  document.getElementById("kAvgScore").textContent = s.avg_score != null ? `均点: ${s.avg_score}` : "均点: —";

  const pill = document.getElementById("statusPill");
  const live = data.games.in_progress;
  if (live) {
    pill.textContent = "对弈中";
    pill.className = "pill live";
    document.getElementById("liveBar").textContent =
      live.status === "playing"
        ? `当前对局：${live.kyoku} · 座位 ${live.seat} · 已出手 ${live.actions} 次 · 更新于 ${fmtTime(live.updated_at)}`
        : `当前状态：已开局等待发牌 · 更新于 ${fmtTime(live.updated_at)}`;
  } else {
    pill.textContent = "空闲/匹配中";
    pill.className = "pill";
    document.getElementById("liveBar").textContent = "当前状态：等待下一局匹配...";
  }

  if (lb.top5 && lb.top5.length > 0) {
    document.getElementById("lbTopLine").textContent =
      "Top3: " + lb.top5.slice(0, 3).map(r => `#${r.rank} ${r.bot_name} (${r.rating})`).join(" · ");
  }

  renderCharts(data.games.finished);

  const tbl = document.getElementById("gamesTable");
  const recent = [...data.games.finished].reverse().slice(0, 20);
  if (!recent.length) {
    tbl.innerHTML = '<div class="empty">还没有已完结的排位对局</div>';
    return;
  }
  const rows = recent.map(g => {
    const ptCls = g.pt > 0 ? "pos" : (g.pt < 0 ? "neg" : "");
    const ptStr = (g.pt > 0 ? "+" : "") + g.pt.toFixed(1);
    return `<tr>
      <td>#${g.index}</td>
      <td>${fmtTime(g.ended_at)}</td>
      <td class="r${g.rank}">${g.rank}位</td>
      <td>${g.score.toLocaleString()}</td>
      <td class="${ptCls}">${ptStr}</td>
      <td>${g.cum_pt > 0 ? "+" : ""}${g.cum_pt.toFixed(1)}</td>
      <td>${g.duration_s != null ? g.duration_s + "s" : "—"}</td>
    </tr>`;
  }).join("");
  tbl.innerHTML = `<table>
    <thead><tr><th>局序</th><th>结束时间</th><th>顺位</th><th>得点</th><th>单局Pt</th><th>累计Pt</th><th>耗时</th></tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

async function load() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    render(await res.json());
  } catch (e) {
    document.getElementById("statusPill").textContent = "连接断开";
  }
}

load();
setInterval(load, 8000);
</script>
</body>
</html>
"""


def make_handler(log_dir: Path, lb_cache: LeaderboardCache):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                games = parse_local_games(log_dir)
                lb = lb_cache.get()
                self._send_json({"games": games, "leaderboard": lb, "ts": time.time()})
                return
            self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/refresh":
                lb = lb_cache.refresh(force=True)
                self._send_json({"leaderboard": lb})
                return
            self._send_json({"error": "not found"}, code=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def _bg_poller(lb_cache: LeaderboardCache, stop_event: threading.Event) -> None:
    lb_cache.refresh(force=False)
    while not stop_event.wait(60.0):
        lb_cache.refresh(force=False)


def main() -> int:
    p = argparse.ArgumentParser(description="Minimalist local RiichiLab dashboard.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Path to game_*.jsonl logs.")
    p.add_argument("--cache", default=str(DEFAULT_CACHE_PATH), help="Leaderboard cache JSON path.")
    p.add_argument("--bot-match", default="MapleNet", help="Substring to match bot_name on leaderboard.")
    p.add_argument("--poll-interval", type=int, default=900, help="Seconds between API polls (default: 900).")
    p.add_argument("--no-remote", action="store_true", help="Disable remote API polling.")
    args = p.parse_args()

    log_dir = Path(args.log_dir)
    lb_cache = LeaderboardCache(
        cache_path=Path(args.cache),
        bot_match=args.bot_match,
        poll_interval_s=args.poll_interval,
    )

    stop_event = threading.Event()
    if not args.no_remote:
        t = threading.Thread(target=_bg_poller, args=(lb_cache, stop_event), daemon=True)
        t.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(log_dir, lb_cache))
    print(f"[DASHBOARD] http://{args.host}:{args.port}  (logs={log_dir}, poll={args.poll_interval}s)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
