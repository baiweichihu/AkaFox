"""Minimalist unified local Web dashboard for multi-bot RiichiLab (riichi.dev) tracking.

Zero required external dependencies (Python stdlib `http.server` + inline SVG
charts; optional `psutil` enhances local process liveness detection).
Serves strictly on localhost (`127.0.0.1:8765` by default). Never touches `web/`.

Tracked bots by default:
  1. MapleNet-v2-lite  (v2 INT8 · 8.42 MB)       -> runs/riichilab/games_v2_lite
  2. MapleNet-v1-lite  (v1 INT8 · 8.90 MB)       -> runs/riichilab/games
  3. MapleNet-v1-tree  (v1 Rule Tree · 20 KB)    -> runs/riichilab/games_tree

Security invariant:
  When reading optional `.env.riichilab*` files, ONLY `RIICHILAB_BOT_NAME` and
  `RIICHILAB_BOT_ID` are read. Secret tokens (`RIICHILAB_BOT_TOKEN`, JWTs, etc.)
  are never read, cached, logged, or returned in any HTTP response.

Data sources:
  1. Local MJAI logs: `<log_dir>/game_*.jsonl` (incremental mtime/size-cached)
  2. RiichiLab public API: `https://api.riichi.dev/api/v1/leaderboard?activity=all`
     Fetched politely via a single shared request at most once per
     `--poll-interval` (default: 900s / 15 min) and cached at
     `runs/riichilab/leaderboard_cache.json`.

Usage:
  python scripts/riichilab_dashboard.py
  python scripts/riichilab_dashboard.py --port 8765 --poll-interval 900
  python scripts/riichilab_dashboard.py --port 18765 --no-poll
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_V2_LOG_DIR = Path("runs/riichilab/games_v2_lite")
DEFAULT_LOG_DIR = Path("runs/riichilab/games")
DEFAULT_TREE_LOG_DIR = Path("runs/riichilab/games_tree")
DEFAULT_CACHE_PATH = Path("runs/riichilab/leaderboard_cache.json")
DEFAULT_HISTORY_FILENAME = "openskill_history.jsonl"
DEFAULT_HISTORY_PATH = Path("runs/riichilab") / DEFAULT_HISTORY_FILENAME
DEFAULT_HISTORY_MAX_RECORDS = 5000

DEFAULT_V2_BOT_ID = "616639d2-82c0-455e-927e-bf83dc0cc1df"
DEFAULT_LITE_BOT_ID = "764eb9a7-202c-4396-a4c2-1895b50adf42"
DEFAULT_TREE_BOT_ID = "f9aff269-bcaa-49f8-a936-a29fae55f64e"

# Public numeric bot IDs on riichi.dev/bots/<id> for direct OpenSkill lookup
# (also auto-discovered from local finished game UUIDs if omitted).
DEFAULT_V2_PUBLIC_ID = 1037
DEFAULT_LITE_PUBLIC_ID = 1028
DEFAULT_TREE_PUBLIC_ID = 1032

# Rank trend chart only keeps the most recent N finished games per bot;
# Pt / final score trend charts keep the full history.
RANK_CHART_WINDOW = 20

# Normalize legacy v0.1.0 display names to unified v1 naming while keeping
# legacy names as leaderboard matching aliases.
LEGACY_DISPLAY_NAME_MAP: dict[str, str] = {
    "MapleNet-v0.1.0-lite": "MapleNet-v1-lite",
    "MapleNet-v0.1.0-tree": "MapleNet-v1-tree",
}

# Strict allowlist of public, non-secret keys readable from `.env.*` files.
PUBLIC_ENV_KEYS = frozenset({"RIICHILAB_BOT_NAME", "RIICHILAB_BOT_ID", "RIICHILAB_BOT_PUBLIC_ID"})

# Exclude known Bot Validation game(s) where end_game closes the log before validation_result.
KNOWN_VALIDATION_UUIDS = frozenset({"c1aa4a71-c2a6-4d16-bcfc-a706a85fd616"})

LEADERBOARD_URL = "https://api.riichi.dev/api/v1/leaderboard?limit=100&offset=0&activity=all"
BOT_DETAIL_URL = "https://api.riichi.dev/api/v1/bots/{bot_id}?activity=2m"
GAME_DETAIL_URL = "https://api.riichi.dev/api/v1/games/{game_uuid}"
USER_AGENT = "AkaFox-MapleNet-Dashboard/0.3 (respectful shared 15min poll)"

# Standard M-league / Riichi hanchan pt: (score - 30000) / 1000 + uma (+30/+10/-10/-30)
UMA_TABLE = (30.0, 10.0, -10.0, -30.0)

# Thresholds for liveness classification based on latest log activity.
ACTIVE_GAME_TIMEOUT_S = 180.0
ONLINE_LOG_TIMEOUT_S = 300.0
IDLE_LOG_TIMEOUT_S = 1800.0

MJAI_ACTION_TRIGGER_EVENTS = frozenset(
    {
        "tsumo",
        "dahai",
        "chi",
        "pon",
        "daiminkan",
        "kakan",
        "ankan",
        "reach",
        "reach_accepted",
    }
)


@dataclass(frozen=True)
class BotConfig:
    """Public configuration for one tracked RiichiLab bot."""

    key: str
    name: str
    tag: str
    bot_id: str
    log_dir: Path
    accent: str
    match: str = ""
    aliases: tuple[str, ...] = ()
    key_aliases: tuple[str, ...] = ()
    public_id: int | None = None
    env_file: Path | None = None
    is_default_log_dir: bool = False


def _is_safe_public_value(val: str) -> bool:
    """Defense-in-depth guard ensuring secret tokens/JWTs never enter public state."""
    if not val or len(val) > 128:
        return False
    low = val.lower()
    if "eyj" in low or "bearer " in low or "token" in low:
        return False
    if val.count(".") >= 2 and len(val) > 40:
        return False
    return True


def read_public_bot_env(env_path: Path | None) -> dict[str, str]:
    """Reads ONLY `RIICHILAB_BOT_NAME` and `RIICHILAB_BOT_ID` from an env file.

    Never reads, retains, or returns `RIICHILAB_BOT_TOKEN` or any other key.
    """
    result: dict[str, str] = {}
    if env_path is None or not env_path.is_file():
        return result
    try:
        lines = env_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return result

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key not in PUBLIC_ENV_KEYS:
            continue
        cleaned = val.strip().strip('"').strip("'")
        if _is_safe_public_value(cleaned):
            result[key] = cleaned
    return result


def _resolve_display_name_and_aliases(
    raw_name: str | None,
    default_name: str,
    base_aliases: tuple[str, ...],
) -> tuple[str, tuple[str, ...]]:
    """Resolves canonical display name (migrating legacy v0.1.0 -> v1) and ordered aliases."""
    cleaned = (raw_name or "").strip()
    display_name = LEGACY_DISPLAY_NAME_MAP.get(cleaned, cleaned) if cleaned else default_name
    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in (display_name, cleaned, default_name, *base_aliases):
        c = (candidate or "").strip()
        low = c.lower()
        if c and low not in seen:
            seen.add(low)
            ordered.append(c)
    return display_name, tuple(ordered)


def _parse_optional_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    s = str(val).strip()
    if s.isdigit():
        num = int(s)
        return num if num > 0 else None
    return None


def build_default_bots(
    lite_log_dir: Path = DEFAULT_LOG_DIR,
    tree_log_dir: Path = DEFAULT_TREE_LOG_DIR,
    lite_env_file: Path = Path(".env.riichilab"),
    tree_env_file: Path = Path(".env.riichilab.tree"),
    lite_match: str = "",
    v2_log_dir: Path = DEFAULT_V2_LOG_DIR,
    v2_env_file: Path = Path(".env.riichilab.v2"),
    v2_match: str = "",
) -> list[BotConfig]:
    """Builds the default 3-bot roster (MapleNet v2 INT8, v1 INT8, v1 Rule Tree)."""
    v2_pub = read_public_bot_env(v2_env_file)
    lite_pub = read_public_bot_env(lite_env_file)
    tree_pub = read_public_bot_env(tree_env_file)

    v2_name, v2_aliases = _resolve_display_name_and_aliases(
        v2_pub.get("RIICHILAB_BOT_NAME"),
        default_name="MapleNet-v2-lite",
        base_aliases=("MapleNet-v2-lite", "MapleNet-v0.2.0-lite"),
    )
    v2_id = v2_pub.get("RIICHILAB_BOT_ID", DEFAULT_V2_BOT_ID)
    v2_public_id = _parse_optional_int(v2_pub.get("RIICHILAB_BOT_PUBLIC_ID")) or DEFAULT_V2_PUBLIC_ID

    lite_name, lite_aliases = _resolve_display_name_and_aliases(
        lite_pub.get("RIICHILAB_BOT_NAME"),
        default_name="MapleNet-v1-lite",
        base_aliases=("MapleNet-v1-lite", "MapleNet-v0.1.0-lite"),
    )
    lite_id = lite_pub.get("RIICHILAB_BOT_ID", DEFAULT_LITE_BOT_ID)
    lite_public_id = _parse_optional_int(lite_pub.get("RIICHILAB_BOT_PUBLIC_ID")) or DEFAULT_LITE_PUBLIC_ID

    tree_name, tree_aliases = _resolve_display_name_and_aliases(
        tree_pub.get("RIICHILAB_BOT_NAME"),
        default_name="MapleNet-v1-tree",
        base_aliases=("MapleNet-v1-tree", "MapleNet-v0.1.0-tree"),
    )
    tree_id = tree_pub.get("RIICHILAB_BOT_ID", DEFAULT_TREE_BOT_ID)
    tree_public_id = _parse_optional_int(tree_pub.get("RIICHILAB_BOT_PUBLIC_ID")) or DEFAULT_TREE_PUBLIC_ID

    return [
        BotConfig(
            key="v2_lite",
            name=v2_name,
            tag="v2 INT8 · 8.42 MB",
            bot_id=v2_id,
            log_dir=v2_log_dir,
            accent="#10b981",
            match=v2_match or v2_name,
            aliases=v2_aliases,
            key_aliases=("v2",),
            public_id=v2_public_id,
            env_file=v2_env_file,
            is_default_log_dir=False,
        ),
        BotConfig(
            key="lite",
            name=lite_name,
            tag="v1 INT8 · 8.90 MB",
            bot_id=lite_id,
            log_dir=lite_log_dir,
            accent="#38bdf8",
            match=lite_match or lite_name,
            aliases=lite_aliases,
            key_aliases=("v1_lite",),
            public_id=lite_public_id,
            env_file=lite_env_file,
            is_default_log_dir=True,
        ),
        BotConfig(
            key="tree",
            name=tree_name,
            tag="v1 Rule Tree · 20 KB",
            bot_id=tree_id,
            log_dir=tree_log_dir,
            accent="#f59e0b",
            match=tree_name,
            aliases=tree_aliases,
            key_aliases=("v1_tree",),
            public_id=tree_public_id,
            env_file=tree_env_file,
            is_default_log_dir=False,
        ),
    ]


def parse_bot_spec(spec: str, index: int) -> BotConfig:
    """Parses a `--bot key=...,name=...,tag=...,log_dir=...,env_file=...,bot_id=...` flag."""
    fields: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, _, v = item.partition("=")
        fields[k.strip().lower()] = v.strip()

    key = fields.get("key") or f"bot{index + 1}"
    env_file = Path(fields["env_file"]) if fields.get("env_file") else None
    pub = read_public_bot_env(env_file)
    name = fields.get("name") or pub.get("RIICHILAB_BOT_NAME") or key
    bot_id = fields.get("bot_id") or pub.get("RIICHILAB_BOT_ID") or ""
    if not _is_safe_public_value(bot_id):
        bot_id = ""
    tag = fields.get("tag") or "Custom Bot"
    log_dir = Path(fields.get("log_dir") or f"runs/riichilab/{key}")
    palette = ("#10b981", "#38bdf8", "#f59e0b", "#a78bfa", "#fb7185")
    accent = fields.get("accent") or palette[index % len(palette)]
    match = fields.get("match") or name
    raw_aliases = [a.strip() for a in fields.get("aliases", "").split("|") if a.strip()]
    aliases = tuple(dict.fromkeys([name, *raw_aliases]))
    public_id = _parse_optional_int(fields.get("public_id") or pub.get("RIICHILAB_BOT_PUBLIC_ID"))
    return BotConfig(
        key=key,
        name=name,
        tag=tag,
        bot_id=bot_id,
        log_dir=log_dir,
        accent=accent,
        match=match,
        aliases=aliases,
        public_id=public_id,
        env_file=env_file,
        is_default_log_dir=(key == "lite"),
    )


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


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * pct))))
    return round(sorted_vals[idx], 2)


def _summarize_latency(
    local_ms: list[float],
    ack_ms: list[float],
    bank_consumed_events: int,
    window_games: int,
) -> dict[str, Any]:
    s_local = sorted(local_ms)
    s_ack = sorted(ack_ms)
    return {
        "local_median_ms": _percentile(s_local, 0.5),
        "local_avg_ms": round(sum(s_local) / len(s_local), 2) if s_local else None,
        "local_p90_ms": _percentile(s_local, 0.90),
        "local_p95_ms": _percentile(s_local, 0.95),
        "local_p99_ms": _percentile(s_local, 0.99),
        "local_samples": len(s_local),
        "ack_median_ms": _percentile(s_ack, 0.5),
        "ack_avg_ms": round(sum(s_ack) / len(s_ack), 1) if s_ack else None,
        "ack_p90_ms": _percentile(s_ack, 0.90),
        "ack_p95_ms": _percentile(s_ack, 0.95),
        "ack_p99_ms": _percentile(s_ack, 0.99),
        "ack_samples": len(s_ack),
        "bank_consumed_events": bank_consumed_events,
        "window_games": window_games,
    }


def _moving_average(values: list[float], window: int) -> list[float]:
    out: list[float] = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        seg = values[start : i + 1]
        out.append(round(sum(seg) / len(seg), 2))
    return out


def build_bot_chart_series(
    finished: list[dict[str, Any]],
    rank_window: int = RANK_CHART_WINDOW,
) -> dict[str, Any]:
    """Builds chart-ready series: recent-N window for rank, full history for Pt/score."""
    win = max(1, int(rank_window))
    indices_full = [int(g.get("index", i + 1)) for i, g in enumerate(finished)]
    ranks_full = [int(g["rank"]) for g in finished]
    ma5_full = _moving_average([float(r) for r in ranks_full], 5)

    indices_recent = indices_full[-win:]
    ranks_recent = ranks_full[-win:]
    ma5_recent = ma5_full[-win:]

    return {
        "rank_recent": {
            "window": win,
            "total_games": len(finished),
            "shown_games": len(ranks_recent),
            "truncated": len(finished) > win,
            "indices": indices_recent,
            "raw": ranks_recent,
            "ma5": ma5_recent,
        },
        "score_full": {
            "total_games": len(finished),
            "indices": indices_full,
            "cum_pt": [float(g["cum_pt"]) for g in finished],
            "pt": [float(g["pt"]) for g in finished],
            "score": [int(g["score"]) for g in finished],
        },
    }


def _empty_summary() -> dict[str, Any]:
    return {
        "total_games": 0,
        "avg_rank": None,
        "avg_score": None,
        "total_pt": 0.0,
        "avg_pt": None,
        "rank_counts": [0, 0, 0, 0],
        "rank_rates": [0.0, 0.0, 0.0, 0.0],
        "top2_rate": None,
        "avoid4_rate": None,
        "recent10_avg_rank": None,
        "abandoned_logs": 0,
        "latency": _summarize_latency([], [], 0, 0),
    }


class _GameFileCache:
    """Thread-safe per-file cache keyed by `(path, size, mtime_ns)`."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._max_entries = max_entries

    def parse_file(self, fp: Path, size: int, mtime_ns: int, mtime: float) -> dict[str, Any]:
        cache_key = (str(fp), size, mtime_ns)
        with self._lock:
            hit = self._cache.get(cache_key)
            if hit is not None:
                return hit

        parsed = _parse_single_game_file(fp, size=size, mtime=mtime)
        with self._lock:
            if len(self._cache) >= self._max_entries:
                self._cache.clear()
            self._cache[cache_key] = parsed
        return parsed


_GAME_FILE_CACHE = _GameFileCache()


def _parse_single_game_file(fp: Path, size: int, mtime: float) -> dict[str, Any]:
    updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    if size == 0:
        return {
            "kind": "empty",
            "file": fp.name,
            "mtime": mtime,
            "updated_at": updated_at,
        }

    seat = 0
    game_uuid = None
    start_ts = None
    end_ts = None
    end_scores = None
    last_kyoku = "-"
    last_scores: list[int] | None = None
    actions = 0
    is_validation = False
    kyoku_count = 0

    prev_event_ts: float | None = None
    prev_is_self_tsumo = False
    local_ms: list[float] = []
    ack_ms: list[float] = []
    bank_consumed_events = 0

    try:
        with fp.open("r", encoding="utf-8", errors="ignore") as fh:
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
                    sc = msg.get("scores")
                    if isinstance(sc, list) and len(sc) == 4:
                        try:
                            last_scores = [int(x) for x in sc]
                        except (TypeError, ValueError):
                            pass
                elif mtype == "action_ack":
                    elapsed = msg.get("elapsed_ms")
                    if isinstance(elapsed, (int, float)) and 0 <= elapsed <= 60000:
                        ack_ms.append(float(elapsed))
                    if (msg.get("bank_consumed_ms") or 0) > 0:
                        bank_consumed_events += 1
                elif direction == "in" and mtype in MJAI_ACTION_TRIGGER_EVENTS:
                    if isinstance(ts, (int, float)):
                        prev_event_ts = float(ts)
                        prev_is_self_tsumo = mtype == "tsumo" and msg.get("actor") == seat
                elif direction == "in" and mtype == "request_action":
                    if prev_is_self_tsumo and prev_event_ts is not None and isinstance(ts, (int, float)):
                        dt_ms = (float(ts) - prev_event_ts) * 1000.0
                        if 0.0 <= dt_ms <= 2000.0:
                            local_ms.append(dt_ms)
                    prev_event_ts = None
                    prev_is_self_tsumo = False
                elif direction == "out":
                    actions += 1
                elif mtype == "validation_result":
                    is_validation = True
                elif mtype == "end_game":
                    end_scores = msg.get("scores")
                    end_ts = ts
    except OSError:
        return {
            "kind": "unreadable",
            "file": fp.name,
            "mtime": mtime,
            "updated_at": updated_at,
        }

    if is_validation or (game_uuid in KNOWN_VALIDATION_UUIDS):
        return {
            "kind": "validation",
            "file": fp.name,
            "mtime": mtime,
            "updated_at": updated_at,
        }

    local_sorted = sorted(local_ms)
    ack_sorted = sorted(ack_ms)

    if end_scores and isinstance(end_scores, list) and len(end_scores) == 4:
        scores_int = [int(x) for x in end_scores]
        rank, pt = _calc_rank_and_pt(scores_int, seat)
        duration_s = round(end_ts - start_ts, 1) if (start_ts and end_ts) else None
        ended_at = (
            datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat()
            if end_ts
            else updated_at
        )
        return {
            "kind": "finished",
            "mtime": mtime,
            "record": {
                "file": fp.name,
                "game_uuid": game_uuid,
                "seat": seat,
                "rank": rank,
                "score": scores_int[seat],
                "scores": scores_int,
                "pt": pt,
                "kyoku_count": kyoku_count,
                "actions": actions,
                "duration_s": duration_s,
                "ended_at": ended_at,
                "local_median_ms": _percentile(local_sorted, 0.5),
                "ack_median_ms": _percentile(ack_sorted, 0.5),
            },
            "local_ms": local_ms,
            "ack_ms": ack_ms,
            "bank_consumed_events": bank_consumed_events,
        }

    my_live_score = (
        last_scores[seat]
        if (last_scores is not None and 0 <= seat < len(last_scores))
        else None
    )
    return {
        "kind": "incomplete",
        "mtime": mtime,
        "in_progress": {
            "file": fp.name,
            "game_uuid": game_uuid,
            "status": "playing",
            "seat": seat,
            "kyoku": last_kyoku,
            "kyoku_count": kyoku_count,
            "actions": actions,
            "score": my_live_score,
            "scores": last_scores,
            "updated_at": updated_at,
            "local_median_ms": _percentile(local_sorted, 0.5),
            "ack_median_ms": _percentile(ack_sorted, 0.5),
        },
        "local_ms": local_ms,
        "ack_ms": ack_ms,
        "bank_consumed_events": bank_consumed_events,
    }


def parse_local_games(
    log_dir: Path,
    now: float | None = None,
    active_timeout_s: float = ACTIVE_GAME_TIMEOUT_S,
) -> dict[str, Any]:
    """Parses finished games, active game, and latency stats from `game_*.jsonl`."""
    now_ts = time.time() if now is None else float(now)
    finished: list[dict[str, Any]] = []
    in_progress: dict[str, Any] | None = None
    abandoned_logs = 0
    latest_mtime: float | None = None

    if not log_dir.exists():
        return {
            "finished": [],
            "in_progress": None,
            "summary": _empty_summary(),
            "latency_all": _summarize_latency([], [], 0, 0),
            "charts": build_bot_chart_series([]),
            "latest_activity_at": None,
            "latest_activity_age_s": None,
        }

    files = sorted(log_dir.glob("game_*.jsonl"))
    parsed_entries: list[dict[str, Any]] = []
    for fp in files:
        try:
            st = fp.stat()
        except OSError:
            continue
        if latest_mtime is None or st.st_mtime > latest_mtime:
            latest_mtime = st.st_mtime
        parsed_entries.append(_GAME_FILE_CACHE.parse_file(fp, st.st_size, st.st_mtime_ns, st.st_mtime))

    latency_chunks: list[tuple[list[float], list[float], int]] = []
    last_idx = len(parsed_entries) - 1

    for idx, entry in enumerate(parsed_entries):
        kind = entry.get("kind")
        if kind == "finished":
            rec = dict(entry["record"])
            rec["index"] = len(finished) + 1
            finished.append(rec)
            latency_chunks.append(
                (entry.get("local_ms", []), entry.get("ack_ms", []), int(entry.get("bank_consumed_events", 0)))
            )
        elif kind in ("incomplete", "empty"):
            age_s = max(0.0, now_ts - float(entry.get("mtime", 0.0)))
            if idx == last_idx and age_s <= active_timeout_s:
                if kind == "empty":
                    in_progress = {
                        "file": entry["file"],
                        "game_uuid": None,
                        "status": "waiting_start",
                        "seat": None,
                        "kyoku": "-",
                        "kyoku_count": 0,
                        "actions": 0,
                        "score": None,
                        "scores": None,
                        "updated_at": entry["updated_at"],
                        "age_s": round(age_s, 1),
                    }
                else:
                    live = dict(entry["in_progress"])
                    live["age_s"] = round(age_s, 1)
                    in_progress = live
                    latency_chunks.append(
                        (
                            entry.get("local_ms", []),
                            entry.get("ack_ms", []),
                            int(entry.get("bank_consumed_events", 0)),
                        )
                    )
            else:
                abandoned_logs += 1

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
    avg_pt = round(cum_pt / n, 2) if n else None
    rank_rates = [round(c * 100.0 / n, 1) for c in rank_counts] if n else [0.0, 0.0, 0.0, 0.0]
    top2_rate = round((rank_counts[0] + rank_counts[1]) * 100.0 / n, 1) if n else None
    avoid4_rate = round((n - rank_counts[3]) * 100.0 / n, 1) if n else None
    recent10 = finished[-10:]
    recent10_avg_rank = round(sum(g["rank"] for g in recent10) / len(recent10), 3) if recent10 else None

    # Aggregate latency over the most recent 20 games (plus active game if any),
    # and also across all games for full report exports.
    recent_latency_chunks = latency_chunks[-20:]
    recent_local_ms: list[float] = []
    recent_ack_ms: list[float] = []
    recent_bank_events = 0
    for l_ms, a_ms, bank_ev in recent_latency_chunks:
        recent_local_ms.extend(l_ms)
        recent_ack_ms.extend(a_ms)
        recent_bank_events += bank_ev

    full_local_ms: list[float] = []
    full_ack_ms: list[float] = []
    full_bank_events = 0
    for l_ms, a_ms, bank_ev in latency_chunks:
        full_local_ms.extend(l_ms)
        full_ack_ms.extend(a_ms)
        full_bank_events += bank_ev

    summary = {
        "total_games": n,
        "avg_rank": avg_rank,
        "avg_score": avg_score,
        "total_pt": round(cum_pt, 1),
        "avg_pt": avg_pt,
        "rank_counts": rank_counts,
        "rank_rates": rank_rates,
        "top2_rate": top2_rate,
        "avoid4_rate": avoid4_rate,
        "recent10_avg_rank": recent10_avg_rank,
        "abandoned_logs": abandoned_logs,
        "latency": _summarize_latency(
            recent_local_ms,
            recent_ack_ms,
            bank_consumed_events=recent_bank_events,
            window_games=len(recent_latency_chunks),
        ),
    }
    latency_all = _summarize_latency(
        full_local_ms,
        full_ack_ms,
        bank_consumed_events=full_bank_events,
        window_games=len(latency_chunks),
    )

    latest_activity_at = (
        datetime.fromtimestamp(latest_mtime, tz=timezone.utc).isoformat()
        if latest_mtime is not None
        else None
    )
    latest_activity_age_s = (
        round(max(0.0, now_ts - latest_mtime), 1)
        if latest_mtime is not None
        else None
    )
    return {
        "finished": finished,
        "in_progress": in_progress,
        "summary": summary,
        "latency_all": latency_all,
        "charts": build_bot_chart_series(finished),
        "latest_activity_at": latest_activity_at,
        "latest_activity_age_s": latest_activity_age_s,
    }


class ProcessProbe:
    """Optional, read-only, non-leaking liveness probe for local `riichilab_bot.py` processes."""

    def __init__(self, ttl_s: float = 10.0) -> None:
        self.ttl_s = max(2.0, float(ttl_s))
        self._lock = threading.Lock()
        self._checked_at = 0.0
        self._alive_map: dict[str, bool | None] = {}

    def check(self, bots: list[BotConfig]) -> dict[str, bool | None]:
        now = time.time()
        with self._lock:
            if (now - self._checked_at) < self.ttl_s and all(b.key in self._alive_map for b in bots):
                return dict(self._alive_map)

        result = self._scan_processes(bots)
        with self._lock:
            self._checked_at = now
            self._alive_map = result
            return dict(result)

    @staticmethod
    def _scan_processes(bots: list[BotConfig]) -> dict[str, bool | None]:
        try:
            import psutil  # type: ignore[import-not-found]
        except ImportError:
            return {b.key: None for b in bots}

        bot_dirs: dict[str, tuple[str, str]] = {}
        for b in bots:
            resolved = str(b.log_dir.resolve()).lower().replace("\\", "/")
            raw_norm = str(b.log_dir).lower().replace("\\", "/")
            bot_dirs[b.key] = (resolved, raw_norm)

        alive: dict[str, bool | None] = {b.key: False for b in bots}
        saw_access_denied = False
        try:
            for proc in psutil.process_iter(["name", "cmdline"]):
                try:
                    info = proc.info
                    pname = str(info.get("name") or "").lower()
                    if "python" not in pname:
                        continue
                    cmdline = info.get("cmdline")
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    saw_access_denied = True
                    continue
                if cmdline is None:
                    saw_access_denied = True
                    continue
                if not isinstance(cmdline, list):
                    continue
                joined = " ".join(str(x) for x in cmdline).replace("\\", "/")
                joined_low = joined.lower()
                if "riichilab_bot.py" not in joined_low:
                    continue

                # Extract explicit --log-dir and env file basenames if provided (never retain or log cmdline).
                explicit_log_dir: str | None = None
                explicit_env_names: set[str] = set()
                for i, tok in enumerate(cmdline):
                    tok_str = str(tok)
                    if tok_str == "--log-dir" and i + 1 < len(cmdline):
                        explicit_log_dir = str(cmdline[i + 1]).replace("\\", "/").lower()
                    elif tok_str.startswith("--log-dir="):
                        explicit_log_dir = tok_str.split("=", 1)[1].replace("\\", "/").lower()
                    elif tok_str in ("--env", "--env-file") and i + 1 < len(cmdline):
                        explicit_env_names.add(Path(str(cmdline[i + 1])).name.lower())
                    elif tok_str.startswith("--env=") or tok_str.startswith("--env-file="):
                        explicit_env_names.add(Path(tok_str.split("=", 1)[1]).name.lower())

                matched_any = False
                for b in bots:
                    resolved, raw_norm = bot_dirs[b.key]
                    if explicit_log_dir is not None:
                        if explicit_log_dir.rstrip("/") in (resolved.rstrip("/"), raw_norm.rstrip("/")):
                            alive[b.key] = True
                            matched_any = True
                    elif b.env_file is not None and b.env_file.name.lower() in explicit_env_names:
                        alive[b.key] = True
                        matched_any = True

                if not matched_any and explicit_log_dir is None and not explicit_env_names:
                    for b in bots:
                        if b.is_default_log_dir and ".json" not in joined_low:
                            alive[b.key] = True
                            matched_any = True

                if not matched_any:
                    # Fallback match by explicit bot name or alias argument if present.
                    for b in bots:
                        names_to_check = (b.name, *b.aliases)
                        if any(nm.lower() in joined_low for nm in names_to_check if nm):
                            alive[b.key] = True
        except Exception:
            return {b.key: None for b in bots}

        if saw_access_denied:
            for k, v in list(alive.items()):
                if v is False:
                    alive[k] = None
        return alive


def classify_runtime_status(
    games_payload: dict[str, Any],
    process_alive: bool | None,
) -> dict[str, Any]:
    """Combines process liveness + log freshness into a clear UI runtime state."""
    in_progress = games_payload.get("in_progress")
    age_s = games_payload.get("latest_activity_age_s")
    last_at = games_payload.get("latest_activity_at")

    if in_progress is not None:
        is_waiting = in_progress.get("status") == "waiting_start"
        status = "playing"
        label = "等待发牌" if is_waiting else "对局中"
    elif process_alive is True:
        status = "online"
        label = "在线 · 匹配中"
    elif process_alive is False:
        if age_s is not None and age_s <= 60.0:
            status = "idle"
            label = "刚刚结束"
        else:
            status = "offline"
            label = "离线"
    elif age_s is not None and age_s <= ONLINE_LOG_TIMEOUT_S:
        status = "online"
        label = "在线 · 匹配中"
    elif age_s is not None and age_s <= IDLE_LOG_TIMEOUT_S:
        status = "idle"
        label = "近期活跃"
    else:
        status = "offline"
        label = "离线"

    return {
        "status": status,
        "label": label,
        "process_alive": process_alive,
        "last_activity_at": last_at,
        "last_activity_age_s": age_s,
    }


def _match_leaderboard_row(bot: BotConfig, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Matches one bot against leaderboard rows without cross-matching siblings.

    Priority:
      1. Exact Bot UUID / public ID match
      2. Exact canonical name or alias match (case-insensitive, e.g. v0.1.0 -> v1)
      3. Explicit `--bot-match` substring override when distinct from name/aliases
    """
    target_id = (bot.bot_id or "").strip().lower()
    alias_names: list[str] = []
    seen_names: set[str] = set()
    for raw in (bot.name, *bot.aliases):
        norm = (raw or "").strip().lower()
        if norm and norm not in seen_names:
            seen_names.add(norm)
            alias_names.append(norm)
    target_match = (bot.match or "").strip().lower()

    # 1. Exact ID / UUID / public numeric ID match if API exposes it.
    target_ids: set[str] = set()
    if target_id:
        target_ids.add(target_id)
    if bot.public_id is not None:
        target_ids.add(str(bot.public_id))
    if target_ids:
        for row in rows:
            for id_field in ("bot_uuid", "uuid", "public_id", "bot_id", "id"):
                val = row.get(id_field)
                if val is not None and str(val).strip().lower() in target_ids:
                    return row

    # 2. Exact bot_name match against canonical name and aliases (case-insensitive).
    for candidate in alias_names:
        for row in rows:
            bname = str(row.get("bot_name", "")).strip().lower()
            if bname == candidate:
                return row

    # 3. Substring fallback only when explicitly overridden via --bot-match.
    if target_match and target_match not in seen_names:
        for row in rows:
            bname = str(row.get("bot_name", "")).strip().lower()
            if target_match in bname:
                return row

    return None


def _extract_lb_bot_info(row: dict[str, Any]) -> dict[str, Any]:
    openskill = row.get("openskill") if row.get("openskill") is not None else row.get("rating")
    info: dict[str, Any] = {
        "bot_id": row.get("bot_id"),
        "bot_name": row.get("bot_name") or row.get("name"),
        "openskill": openskill,
        "rating": row.get("rating") if row.get("rating") is not None else openskill,
        "current_rank": row.get("current_rank") if row.get("current_rank") is not None else row.get("leaderboard_rank"),
        "total_games": row.get("total_games"),
        "total_score": row.get("total_score"),
        "rating_1w_delta": row.get("rating_1w_delta"),
        "rank_1w_delta": row.get("rank_1w_delta"),
        "last_played_at": row.get("last_played_at"),
        "status": row.get("status"),
        "source": "leaderboard",
    }
    if row.get("mu") is not None:
        info["mu"] = row.get("mu")
    if row.get("sigma") is not None:
        info["sigma"] = row.get("sigma")
    return info


def _merge_bot_detail_info(
    base_info: dict[str, Any] | None,
    detail: dict[str, Any],
    fallback_id: int | None = None,
) -> dict[str, Any]:
    """Merges `/api/v1/bots/{id}?activity=2m` public profile data (OpenSkill + rank) into bot_info."""
    info = dict(base_info) if base_info is not None else {
        "bot_id": fallback_id,
        "bot_name": None,
        "openskill": None,
        "rating": None,
        "current_rank": None,
        "total_games": None,
        "total_score": None,
        "rating_1w_delta": None,
        "rank_1w_delta": None,
        "last_played_at": None,
        "status": None,
        "source": "bot_detail",
    }
    if detail.get("id") is not None:
        info["bot_id"] = detail.get("id")
    elif detail.get("bot_id") is not None:
        info["bot_id"] = detail.get("bot_id")

    remote_name = detail.get("name") or detail.get("bot_name")
    if remote_name and not info.get("bot_name"):
        info["bot_name"] = remote_name

    os_val = detail.get("openskill") if detail.get("openskill") is not None else detail.get("rating")
    if os_val is not None:
        info["openskill"] = os_val
        info["rating"] = detail.get("rating") if detail.get("rating") is not None else os_val

    if detail.get("mu") is not None:
        info["mu"] = detail.get("mu")
    if detail.get("sigma") is not None:
        info["sigma"] = detail.get("sigma")

    rank_val = detail.get("current_rank") if detail.get("current_rank") is not None else detail.get("leaderboard_rank")
    if rank_val is not None:
        info["current_rank"] = rank_val

    for field in ("total_games", "total_score", "last_played_at", "status", "rating_1w_delta", "rank_1w_delta"):
        if detail.get(field) is not None:
            info[field] = detail.get(field)

    info["source"] = "leaderboard+bot_detail" if base_info is not None else "bot_detail"
    return info


def _find_latest_finished_game_uuid_and_seat(log_dir: Path) -> tuple[str | None, int | None]:
    """Finds the most recent finished non-validation game's `(game_uuid, seat)` from local logs."""
    if not log_dir.exists():
        return None, None
    for fp in reversed(sorted(log_dir.glob("game_*.jsonl"))):
        try:
            st = fp.stat()
        except OSError:
            continue
        parsed = _GAME_FILE_CACHE.parse_file(fp, st.st_size, st.st_mtime_ns, st.st_mtime)
        if parsed.get("kind") == "finished":
            rec = parsed.get("record") or {}
            uuid = rec.get("game_uuid")
            seat = rec.get("seat")
            if uuid and isinstance(seat, int):
                return str(uuid), seat
    return None, None


def _extract_history_bot_entry(
    bot: BotConfig | None,
    key: str,
    raw: Any,
) -> dict[str, Any] | None:
    """Extracts a sanitized public OpenSkill snapshot for one bot (zero secrets)."""
    if not isinstance(raw, dict):
        return None
    openskill = raw.get("openskill") if raw.get("openskill") is not None else raw.get("rating")
    current_rank = raw.get("current_rank") if raw.get("current_rank") is not None else raw.get("leaderboard_rank")
    total_games = raw.get("total_games")
    if openskill is None and current_rank is None and total_games is None:
        return None

    bot_id_val: Any = raw.get("bot_id")
    if bot_id_val is None and bot is not None:
        bot_id_val = bot.public_id if bot.public_id is not None else (bot.bot_id or None)
    if isinstance(bot_id_val, str) and not _is_safe_public_value(bot_id_val):
        bot_id_val = None

    name_val = (bot.name if bot is not None else None) or raw.get("name") or raw.get("bot_name") or key
    if isinstance(name_val, str) and not _is_safe_public_value(name_val):
        name_val = key

    return {
        "bot_id": bot_id_val,
        "name": name_val,
        "openskill": openskill,
        "current_rank": current_rank,
        "total_games": total_games,
    }


def _openskill_signature(entry: dict[str, Any] | None) -> tuple[Any, Any, Any]:
    if not isinstance(entry, dict):
        return (None, None, None)
    return (
        entry.get("openskill"),
        entry.get("current_rank"),
        entry.get("total_games"),
    )


class OpenSkillHistoryStore:
    """Thread-safe append-only JSONL history store for multi-week OpenSkill tracking.

    Persists public metrics only (`ts`, `iso`, and per-bot `bot_id`, `name`,
    `openskill`, `current_rank`, `total_games`). Never writes tokens or secrets.
    """

    def __init__(
        self,
        history_path: Path,
        bots: list[BotConfig],
        poll_interval_s: int = 900,
        max_records: int = DEFAULT_HISTORY_MAX_RECORDS,
    ) -> None:
        self.history_path = history_path
        self.bots = list(bots)
        self.poll_interval_s = max(60, int(poll_interval_s))
        self.max_records = max(10, int(max_records))
        self._lock = threading.Lock()
        self._records: deque[dict[str, Any]] = deque(maxlen=self.max_records)
        self._bot_lookup: dict[str, BotConfig] = {}
        for b in self.bots:
            self._bot_lookup[b.key] = b
            for ka in b.key_aliases:
                self._bot_lookup.setdefault(ka, b)
        self._load()

    def _load(self) -> None:
        if not self.history_path.is_file():
            return
        try:
            with self.history_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    ts = rec.get("ts")
                    bots_map = rec.get("bots")
                    if not isinstance(ts, (int, float)) or not isinstance(bots_map, dict):
                        continue
                    iso = rec.get("iso")
                    if not isinstance(iso, str) or not iso:
                        iso = datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
                    cleaned_bots: dict[str, dict[str, Any]] = {}
                    for k, v in bots_map.items():
                        bot_cfg = self._bot_lookup.get(str(k))
                        canon_key = bot_cfg.key if bot_cfg is not None else str(k)
                        entry = _extract_history_bot_entry(bot_cfg, canon_key, v)
                        if entry is not None:
                            cleaned_bots[canon_key] = entry
                    if cleaned_bots:
                        self._records.append(
                            {
                                "ts": float(ts),
                                "iso": iso,
                                "bots": cleaned_bots,
                            }
                        )
        except OSError:
            return

    def _append_line(self, record: dict[str, Any]) -> None:
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with self.history_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        except OSError:
            pass

    def record_snapshot(
        self,
        bots_payload: dict[str, dict[str, Any] | None],
        ts: float | None = None,
        iso: str | None = None,
    ) -> bool:
        """Appends a snapshot if any tracked bot changed or poll interval elapsed."""
        if not isinstance(bots_payload, dict):
            return False

        now_ts = float(time.time() if ts is None else ts)
        iso_str = iso if (isinstance(iso, str) and iso) else datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat()

        snapshot_bots: dict[str, dict[str, Any]] = {}
        seen_keys: set[str] = set()
        for b in self.bots:
            raw = bots_payload.get(b.key)
            if raw is None:
                for ka in b.key_aliases:
                    if bots_payload.get(ka) is not None:
                        raw = bots_payload[ka]
                        break
            entry = _extract_history_bot_entry(b, b.key, raw)
            if entry is not None:
                snapshot_bots[b.key] = entry
                seen_keys.add(b.key)

        for k, raw in bots_payload.items():
            bot_cfg = self._bot_lookup.get(str(k))
            canon_key = bot_cfg.key if bot_cfg is not None else str(k)
            if canon_key in seen_keys:
                continue
            entry = _extract_history_bot_entry(bot_cfg, canon_key, raw)
            if entry is not None:
                snapshot_bots[canon_key] = entry
                seen_keys.add(canon_key)

        if not snapshot_bots:
            return False

        with self._lock:
            if self._records:
                last_rec = self._records[-1]
                last_bots = last_rec.get("bots") if isinstance(last_rec.get("bots"), dict) else {}
                changed = any(
                    _openskill_signature(cur) != _openskill_signature(last_bots.get(k))
                    for k, cur in snapshot_bots.items()
                )
                elapsed = now_ts - float(last_rec.get("ts", 0.0))
                interval_exceeded = elapsed >= float(self.poll_interval_s)
                if not changed and not interval_exceeded:
                    return False

            record = {
                "ts": round(now_ts, 3),
                "iso": iso_str,
                "bots": snapshot_bots,
            }
            self._append_line(record)
            self._records.append(record)
            return True

    def seed_from_cache(self, cache_payload: dict[str, Any]) -> bool:
        """Seeds the initial baseline point from existing leaderboard cache if history is empty."""
        if not isinstance(cache_payload, dict):
            return False
        with self._lock:
            if self._records:
                return False
        bots_map = cache_payload.get("bots")
        if not isinstance(bots_map, dict):
            return False
        fetched_at = cache_payload.get("fetched_at")
        ts = float(fetched_at) if isinstance(fetched_at, (int, float)) and fetched_at > 0 else time.time()
        iso = cache_payload.get("fetched_at_iso")
        return self.record_snapshot(bots_map, ts=ts, iso=iso if isinstance(iso, str) else None)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def get_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._records]

    def get_per_bot_series(self, bots: list[BotConfig] | None = None) -> dict[str, list[dict[str, Any]]]:
        """Returns `{bot_key: [{ts, iso, total_games, openskill, current_rank}, ...]}`."""
        target_bots = list(bots) if bots is not None else self.bots
        series: dict[str, list[dict[str, Any]]] = {b.key: [] for b in target_bots}
        with self._lock:
            records_snapshot = list(self._records)

        for rec in records_snapshot:
            rec_bots = rec.get("bots")
            if not isinstance(rec_bots, dict):
                continue
            ts = rec.get("ts")
            iso = rec.get("iso")
            for b in target_bots:
                entry = rec_bots.get(b.key)
                if entry is None:
                    for ka in b.key_aliases:
                        if rec_bots.get(ka) is not None:
                            entry = rec_bots[ka]
                            break
                if not isinstance(entry, dict):
                    continue
                if (
                    entry.get("openskill") is None
                    and entry.get("current_rank") is None
                    and entry.get("total_games") is None
                ):
                    continue
                series[b.key].append(
                    {
                        "ts": ts,
                        "iso": iso,
                        "total_games": entry.get("total_games"),
                        "openskill": entry.get("openskill"),
                        "current_rank": entry.get("current_rank"),
                    }
                )
        return series


class LeaderboardCache:
    """Thread-safe, disk-cached polite shared fetcher for RiichiLab public API."""

    def __init__(
        self,
        cache_path: Path,
        bots: list[BotConfig] | None = None,
        bot_match: str = "MapleNet",
        poll_interval_s: int = 900,
        manual_cooldown_s: int = 60,
        remote_enabled: bool = True,
        history_path: Path | None = None,
        max_history_records: int = DEFAULT_HISTORY_MAX_RECORDS,
    ) -> None:
        self.cache_path = cache_path
        self.bots: list[BotConfig] = (
            list(bots)
            if bots is not None
            else build_default_bots(lite_match=bot_match)
        )
        self.bot_match = bot_match.lower()
        self.poll_interval_s = max(60, int(poll_interval_s))
        self.manual_cooldown_s = max(15, int(manual_cooldown_s))
        self.remote_enabled = bool(remote_enabled)
        self.history_path = (
            history_path
            if history_path is not None
            else (self.cache_path.parent / DEFAULT_HISTORY_FILENAME)
        )
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._normalize_cache(self._load_cache())
        self.history = OpenSkillHistoryStore(
            history_path=self.history_path,
            bots=self.bots,
            poll_interval_s=self.poll_interval_s,
            max_records=max_history_records,
        )
        self.history.seed_from_cache(self._data)

    def _empty_payload(self) -> dict[str, Any]:
        return {
            "fetched_at": 0.0,
            "fetched_at_iso": None,
            "status": "not_fetched",
            "error": None,
            "bot": None,
            "bots": {b.key: None for b in self.bots},
            "bot_numeric_ids": {},
            "top5": [],
            "total_listed": 0,
            "poll_interval_s": self.poll_interval_s,
            "remote_enabled": self.remote_enabled,
        }

    def _normalize_cache(self, raw: dict[str, Any]) -> dict[str, Any]:
        base = self._empty_payload()
        if not isinstance(raw, dict):
            return base
        base.update({k: v for k, v in raw.items() if k in base or k == "last_attempt_at"})
        bots_map = dict(raw.get("bots") or {}) if isinstance(raw.get("bots"), dict) else {}
        numeric_ids: dict[str, int] = {}
        raw_nids = raw.get("bot_numeric_ids")
        if isinstance(raw_nids, dict):
            for k, v in raw_nids.items():
                nid = _parse_optional_int(v)
                if nid is not None:
                    numeric_ids[str(k)] = nid
        # Migrate legacy single-bot cache smoothly.
        if not bots_map and raw.get("bot") and self.bots:
            legacy_bot = raw["bot"]
            legacy_name = str(legacy_bot.get("bot_name", "")).lower()
            for b in self.bots:
                alias_lows = {a.lower() for a in (b.name, *b.aliases)}
                if legacy_name in alias_lows or (b.key == "lite" and "tree" not in legacy_name and "v2" not in legacy_name):
                    bots_map[b.key] = legacy_bot
                    break
        for b in self.bots:
            if b.key not in bots_map or bots_map.get(b.key) is None:
                for ka in b.key_aliases:
                    if bots_map.get(ka) is not None:
                        bots_map[b.key] = bots_map[ka]
                        break
            bots_map.setdefault(b.key, None)
            entry = bots_map.get(b.key)
            if isinstance(entry, dict):
                if entry.get("openskill") is None and entry.get("rating") is not None:
                    entry = dict(entry)
                    entry["openskill"] = entry["rating"]
                    bots_map[b.key] = entry
                nid = _parse_optional_int(entry.get("bot_id"))
                if nid is not None and b.key not in numeric_ids:
                    numeric_ids[b.key] = nid
        base["bots"] = bots_map
        base["bot_numeric_ids"] = numeric_ids
        primary_key = self.bots[0].key if self.bots else None
        base["bot"] = bots_map.get(primary_key) if primary_key else raw.get("bot")
        base["poll_interval_s"] = self.poll_interval_s
        base["remote_enabled"] = self.remote_enabled
        return base

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return self._empty_payload()
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            return self._empty_payload()

    def _save_cache(self, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _http_get_json(self, url: str) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _discover_numeric_id_from_local_game(self, bot: BotConfig) -> int | None:
        """One-time polite discovery of a bot's public numeric ID via its latest finished game UUID."""
        game_uuid, seat = _find_latest_finished_game_uuid_and_seat(bot.log_dir)
        if not game_uuid or seat is None:
            return None
        try:
            game_resp = self._http_get_json(GAME_DETAIL_URL.format(game_uuid=game_uuid))
        except Exception:
            return None
        players = (game_resp.get("data") or {}).get("players") if isinstance(game_resp, dict) else None
        if not isinstance(players, list):
            return None
        alias_lows = {a.strip().lower() for a in (bot.name, *bot.aliases) if a}
        # Prefer exact seat match, verifying name if available to prevent cross-match.
        for p in players:
            if isinstance(p, dict) and p.get("seat") == seat:
                nid = _parse_optional_int(p.get("bot_id"))
                if nid is not None:
                    return nid
        # Fallback: match player name/alias in that game.
        for p in players:
            if isinstance(p, dict):
                pname = str(p.get("bot_name", "")).strip().lower()
                if pname and pname in alias_lows:
                    nid = _parse_optional_int(p.get("bot_id"))
                    if nid is not None:
                        return nid
        return None

    def refresh(self, force: bool = False) -> dict[str, Any]:
        if not self.remote_enabled:
            with self._lock:
                out = dict(self._data)
                out["remote_disabled"] = True
                return out

        now = time.time()
        with self._lock:
            age = now - float(self._data.get("fetched_at", 0.0))
            min_wait = self.manual_cooldown_s if force else self.poll_interval_s
            if age < min_wait:
                return dict(self._data)
            cached_numeric_ids = dict(self._data.get("bot_numeric_ids") or {})

        try:
            lb_json = self._http_get_json(LEADERBOARD_URL)
            rows = lb_json.get("data", []) if isinstance(lb_json, dict) else []
            matched_bots: dict[str, dict[str, Any] | None] = {}
            resolved_numeric_ids: dict[str, int] = dict(cached_numeric_ids)

            for bot in self.bots:
                found = _match_leaderboard_row(bot, rows)
                bot_info = _extract_lb_bot_info(found) if found is not None else None

                # Resolve public numeric bot ID: leaderboard row > cached > config > local game UUID discovery.
                numeric_id: int | None = None
                if found is not None:
                    numeric_id = _parse_optional_int(found.get("bot_id"))
                if numeric_id is None:
                    numeric_id = _parse_optional_int(resolved_numeric_ids.get(bot.key))
                if numeric_id is None:
                    numeric_id = _parse_optional_int(bot.public_id)
                if numeric_id is None:
                    numeric_id = self._discover_numeric_id_from_local_game(bot)
                if numeric_id is not None:
                    resolved_numeric_ids[bot.key] = numeric_id

                # Direct public bot profile lookup returns live OpenSkill even for unranked / rank >100 bots.
                if numeric_id is not None:
                    try:
                        detail = self._http_get_json(BOT_DETAIL_URL.format(bot_id=numeric_id))
                        if isinstance(detail, dict) and isinstance(detail.get("data"), dict):
                            d = detail["data"]
                            # Guard against misrouted responses if detail explicitly carries a different numeric ID.
                            detail_id = _parse_optional_int(d.get("id") or d.get("bot_id"))
                            if detail_id is None or detail_id == numeric_id:
                                bot_info = _merge_bot_detail_info(bot_info, d, fallback_id=numeric_id)
                    except Exception:
                        pass

                matched_bots[bot.key] = bot_info

            top5 = [
                {
                    "rank": r.get("current_rank"),
                    "bot_name": r.get("bot_name"),
                    "rating": r.get("rating"),
                }
                for r in rows[:5]
            ]
            primary_key = self.bots[0].key if self.bots else None
            payload = {
                "fetched_at": time.time(),
                "fetched_at_iso": datetime.now(timezone.utc).isoformat(),
                "status": "ok",
                "error": None,
                "bot": matched_bots.get(primary_key) if primary_key else None,
                "bots": matched_bots,
                "bot_numeric_ids": resolved_numeric_ids,
                "top5": top5,
                "total_listed": len(rows),
                "poll_interval_s": self.poll_interval_s,
                "remote_enabled": self.remote_enabled,
            }
            with self._lock:
                self._data = payload
                self._save_cache(payload)
                self.history.record_snapshot(
                    matched_bots,
                    ts=payload["fetched_at"],
                    iso=payload["fetched_at_iso"],
                )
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

    def get_openskill_history(self, bots: list[BotConfig] | None = None) -> dict[str, list[dict[str, Any]]]:
        return self.history.get_per_bot_series(bots if bots is not None else self.bots)


def _summarize_openskill_series(points: list[dict[str, Any]]) -> dict[str, Any]:
    os_vals = [float(p["openskill"]) for p in points if isinstance(p.get("openskill"), (int, float))]
    first_pt = points[0] if points else None
    latest_pt = points[-1] if points else None
    delta = None
    if len(os_vals) >= 2:
        diff = os_vals[-1] - os_vals[0]
        delta = int(diff) if diff.is_integer() else round(diff, 2)
    min_os = min(os_vals) if os_vals else None
    max_os = max(os_vals) if os_vals else None
    if isinstance(min_os, float) and min_os.is_integer():
        min_os = int(min_os)
    if isinstance(max_os, float) and max_os.is_integer():
        max_os = int(max_os)
    return {
        "samples": len(points),
        "first": first_pt,
        "latest": latest_pt,
        "min_openskill": min_os,
        "max_openskill": max_os,
        "delta_openskill": delta,
    }


def build_dashboard_state(
    bots: list[BotConfig],
    lb_cache: LeaderboardCache,
    process_probe: ProcessProbe | None = None,
) -> dict[str, Any]:
    """Collects unified multi-bot state for `/api/state` and `/api/bots`."""
    now_ts = time.time()
    lb = lb_cache.get()
    lb_bots = lb.get("bots") if isinstance(lb.get("bots"), dict) else {}
    os_history = lb_cache.get_openskill_history(bots)
    alive_map = process_probe.check(bots) if process_probe is not None else {b.key: None for b in bots}

    bot_states: list[dict[str, Any]] = []
    for bot in bots:
        games = parse_local_games(bot.log_dir, now=now_ts)
        runtime = classify_runtime_status(games, process_alive=alive_map.get(bot.key))
        bot_states.append(
            {
                "key": bot.key,
                "name": bot.name,
                "tag": bot.tag,
                "accent": bot.accent,
                "bot_id": bot.bot_id,
                "public_id": bot.public_id,
                "log_dir": str(bot.log_dir).replace("\\", "/"),
                "runtime": runtime,
                "games": games,
                "leaderboard": lb_bots.get(bot.key),
            }
        )

    primary_games = (
        bot_states[0]["games"]
        if bot_states
        else {
            "finished": [],
            "in_progress": None,
            "summary": _empty_summary(),
            "latency_all": _summarize_latency([], [], 0, 0),
            "charts": build_bot_chart_series([]),
        }
    )
    return {
        "ts": now_ts,
        "generated_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "bots": bot_states,
        "leaderboard": lb,
        "openskill_history": os_history,
        # Backward-compatible top-level alias for legacy single-bot consumers.
        "games": primary_games,
    }


def build_export_summary(
    bots: list[BotConfig],
    lb_cache: LeaderboardCache,
    process_probe: ProcessProbe | None = None,
) -> dict[str, Any]:
    """Builds a structured multi-bot report export payload for `/api/export/summary`."""
    state = build_dashboard_state(bots, lb_cache, process_probe=process_probe)
    lb = state["leaderboard"]
    os_history_map = state["openskill_history"]

    export_bots: list[dict[str, Any]] = []
    for bot_state in state["bots"]:
        key = bot_state["key"]
        games = bot_state["games"]
        finished = games.get("finished") or []
        summary = dict(games.get("summary") or _empty_summary())
        latency_recent = summary.get("latency") or _summarize_latency([], [], 0, 0)
        latency_all = games.get("latency_all") or latency_recent
        summary["first_game_at"] = finished[0]["ended_at"] if finished else None
        summary["last_game_at"] = finished[-1]["ended_at"] if finished else None

        hist_points = os_history_map.get(key, [])
        b_lb = bot_state.get("leaderboard")
        latest_hist = hist_points[-1] if hist_points else None
        if isinstance(b_lb, dict):
            latest_os_val = b_lb.get("openskill") if b_lb.get("openskill") is not None else b_lb.get("rating")
            latest_openskill: dict[str, Any] = {
                "bot_id": b_lb.get("bot_id") or bot_state.get("public_id"),
                "openskill": latest_os_val,
                "rating": b_lb.get("rating") if b_lb.get("rating") is not None else latest_os_val,
                "current_rank": b_lb.get("current_rank"),
                "total_games": b_lb.get("total_games"),
                "total_score": b_lb.get("total_score"),
                "rating_1w_delta": b_lb.get("rating_1w_delta"),
                "rank_1w_delta": b_lb.get("rank_1w_delta"),
                "mu": b_lb.get("mu"),
                "sigma": b_lb.get("sigma"),
                "last_played_at": b_lb.get("last_played_at"),
                "status": b_lb.get("status"),
                "source": b_lb.get("source"),
                "fetched_at_iso": lb.get("fetched_at_iso"),
            }
        elif latest_hist is not None:
            latest_openskill = {
                "bot_id": bot_state.get("public_id"),
                "openskill": latest_hist.get("openskill"),
                "rating": latest_hist.get("openskill"),
                "current_rank": latest_hist.get("current_rank"),
                "total_games": latest_hist.get("total_games"),
                "total_score": None,
                "rating_1w_delta": None,
                "rank_1w_delta": None,
                "mu": None,
                "sigma": None,
                "last_played_at": None,
                "status": None,
                "source": "history",
                "fetched_at_iso": latest_hist.get("iso"),
            }
        else:
            latest_openskill = {
                "bot_id": bot_state.get("public_id"),
                "openskill": None,
                "rating": None,
                "current_rank": None,
                "total_games": None,
                "total_score": None,
                "rating_1w_delta": None,
                "rank_1w_delta": None,
                "mu": None,
                "sigma": None,
                "last_played_at": None,
                "status": None,
                "source": None,
                "fetched_at_iso": lb.get("fetched_at_iso"),
            }

        export_bots.append(
            {
                "key": key,
                "name": bot_state["name"],
                "tag": bot_state["tag"],
                "accent": bot_state["accent"],
                "bot_id": bot_state["bot_id"],
                "public_id": bot_state["public_id"],
                "log_dir": bot_state["log_dir"],
                "runtime": bot_state["runtime"],
                "summary": summary,
                "latency": latency_recent,
                "latency_all_games": latency_all,
                "latest_openskill": latest_openskill,
                "openskill_stats": _summarize_openskill_series(hist_points),
                "openskill_history": hist_points,
            }
        )

    # Cross-bot headline comparison for quick report drafting.
    with_os = [b for b in export_bots if isinstance(b["latest_openskill"].get("openskill"), (int, float))]
    best_os = max(with_os, key=lambda b: float(b["latest_openskill"]["openskill"])) if with_os else None
    with_rank = [b for b in export_bots if isinstance(b["summary"].get("avg_rank"), (int, float))]
    best_rank = min(with_rank, key=lambda b: float(b["summary"]["avg_rank"])) if with_rank else None
    with_games = [b for b in export_bots if int(b["summary"].get("total_games") or 0) > 0]
    best_pt = max(with_games, key=lambda b: float(b["summary"]["total_pt"])) if with_games else None
    with_lat = [b for b in export_bots if isinstance(b["latency"].get("local_median_ms"), (int, float))]
    fastest = min(with_lat, key=lambda b: float(b["latency"]["local_median_ms"])) if with_lat else None

    return {
        "schema_version": "akafox.riichilab.summary.v1",
        "ts": state["ts"],
        "generated_at": state["generated_at"],
        "history_records": lb_cache.history.count(),
        "leaderboard": {
            "status": lb.get("status"),
            "fetched_at": lb.get("fetched_at"),
            "fetched_at_iso": lb.get("fetched_at_iso"),
            "poll_interval_s": lb.get("poll_interval_s"),
            "remote_enabled": lb.get("remote_enabled"),
            "total_listed": lb.get("total_listed"),
            "top5": lb.get("top5") or [],
        },
        "bots": export_bots,
        "openskill_history": os_history_map,
        "comparison": {
            "total_finished_games": sum(int(b["summary"].get("total_games") or 0) for b in export_bots),
            "best_openskill_bot": (
                {"key": best_os["key"], "name": best_os["name"], "openskill": best_os["latest_openskill"]["openskill"]}
                if best_os
                else None
            ),
            "best_avg_rank_bot": (
                {"key": best_rank["key"], "name": best_rank["name"], "avg_rank": best_rank["summary"]["avg_rank"]}
                if best_rank
                else None
            ),
            "best_total_pt_bot": (
                {"key": best_pt["key"], "name": best_pt["name"], "total_pt": best_pt["summary"]["total_pt"]}
                if best_pt
                else None
            ),
            "fastest_local_median_bot": (
                {
                    "key": fastest["key"],
                    "name": fastest["name"],
                    "local_median_ms": fastest["latency"]["local_median_ms"],
                }
                if fastest
                else None
            ),
        },
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AkaFox · RiichiLab 三 Bot 统一看板</title>
<style>
  :root {
    --bg: #090b10;
    --panel: #11151d;
    --panel-2: #161b25;
    --border: #232a36;
    --border-hover: #354054;
    --text: #eef2f7;
    --muted: #8b95a5;
    --subtle: #647082;
    --emerald: #10b981;
    --sky: #38bdf8;
    --amber: #f59e0b;
    --good: #22c55e;
    --warn: #eab308;
    --bad: #f43f5e;
    --radius-lg: 14px;
    --radius-md: 10px;
    --radius-sm: 7px;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px 20px 44px;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1360px; margin: 0 auto; }

  /* Header */
  header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 20px;
  }
  .brand-row { display: flex; align-items: center; gap: 10px; }
  h1 {
    font-size: 19px;
    margin: 0;
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .sub { font-size: 12px; color: var(--muted); margin-top: 3px; }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: var(--subtle);
    flex: none;
  }
  .status-playing { color: var(--good); border-color: rgba(34, 197, 94, 0.35); background: rgba(34, 197, 94, 0.08); }
  .status-playing .dot { background: var(--good); box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18); }
  .status-online { color: var(--sky); border-color: rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.08); }
  .status-online .dot { background: var(--sky); }
  .status-idle { color: var(--amber); border-color: rgba(245, 158, 11, 0.35); background: rgba(245, 158, 11, 0.08); }
  .status-idle .dot { background: var(--amber); }
  .status-offline { color: var(--muted); border-color: var(--border); background: var(--panel); }
  .status-offline .dot { background: var(--subtle); }

  button, .btn-link {
    font-family: inherit;
    font-size: 12px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    cursor: pointer;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
  }
  button:hover:not(:disabled), .btn-link:hover { border-color: var(--border-hover); background: var(--panel-2); }
  button:disabled { opacity: 0.55; cursor: not-allowed; }

  /* Adaptive Multi-Bot Overview Cards (3-col desktop -> 2-col tablet -> 1-col mobile) */
  .bot-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }
  .bot-grid.cols-1 { grid-template-columns: 1fr; }
  .bot-grid.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  @media (max-width: 1120px) {
    .bot-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .bot-grid.cols-1 { grid-template-columns: 1fr; }
  }
  @media (max-width: 740px) {
    .bot-grid, .bot-grid.cols-2 { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 16px 18px;
    transition: border-color 0.18s ease;
  }
  .bot-card {
    position: relative;
    overflow: hidden;
    cursor: pointer;
    display: flex;
    flex-direction: column;
  }
  .bot-card:hover { border-color: var(--border-hover); }
  .bot-card.selected { border-color: var(--bot-accent, var(--sky)); }
  .bot-accent-bar {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--bot-accent, var(--sky));
    opacity: 0.9;
  }
  .bot-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 12px;
  }
  .bot-head-main { min-width: 0; flex: 1; }
  .bot-title-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .bot-name {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .tag-badge {
    font-size: 11px;
    font-weight: 500;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    white-space: nowrap;
  }
  .bot-id-line {
    font-size: 11px;
    color: var(--subtle);
    margin-top: 3px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .metric-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 9px;
    margin-bottom: 12px;
  }
  .metric-box {
    background: var(--panel-2);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-radius: var(--radius-md);
    padding: 9px 11px;
    min-width: 0;
  }
  .metric-label {
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .metric-val {
    font-size: 19px;
    font-weight: 600;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
    display: flex;
    align-items: baseline;
    gap: 6px;
    flex-wrap: wrap;
  }
  .rank-pill {
    font-size: 11px;
    font-weight: 500;
    padding: 1px 6px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: rgba(255, 255, 255, 0.04);
    color: var(--muted);
  }
  .metric-sub {
    font-size: 11px;
    color: var(--muted);
    margin-top: 3px;
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  /* Placement Distribution Stacked Bar */
  .dist-wrap { margin-bottom: 11px; }
  .dist-bar {
    height: 7px;
    border-radius: 999px;
    background: var(--panel-2);
    overflow: hidden;
    display: flex;
    gap: 1px;
    margin-bottom: 6px;
  }
  .dist-seg { height: 100%; transition: width 0.25s ease; }
  .dist-r1 { background: var(--good); }
  .dist-r2 { background: var(--sky); }
  .dist-r3 { background: var(--warn); }
  .dist-r4 { background: var(--bad); }
  .dist-legend {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 4px 8px;
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .dist-legend span strong { font-weight: 600; }

  .bot-footer {
    margin-top: auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    padding-top: 9px;
    border-top: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .bot-footer .live-note { color: var(--text); }

  /* Head-to-Head Comparison Strip */
  .h2h-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px 18px;
    padding: 11px 16px;
    margin-bottom: 16px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    background: var(--panel);
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .h2h-items { display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center; }
  .h2h-item strong { color: var(--text); font-weight: 600; }

  /* Tabs & Section Controls */
  .toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }
  .tabs {
    display: inline-flex;
    flex-wrap: wrap;
    padding: 3px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    background: var(--panel);
    gap: 3px;
  }
  .tab-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    padding: 5px 12px;
    border-radius: var(--radius-sm);
    font-size: 12px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .tab-btn:hover { color: var(--text); background: rgba(255, 255, 255, 0.03); border-color: transparent; }
  .tab-btn.active {
    background: var(--panel-2);
    border-color: var(--border);
    color: var(--text);
  }
  .swatch { width: 7px; height: 7px; border-radius: 999px; display: inline-block; flex: none; }

  /* Charts */
  .charts {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }
  .card.chart-wide { grid-column: 1 / -1; }
  @media (max-width: 860px) { .charts { grid-template-columns: 1fr; } }
  .chart-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 13px;
    font-weight: 500;
  }
  .chart-title-wrap { display: inline-flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .window-badge {
    font-size: 11px;
    font-weight: 500;
    padding: 1px 7px;
    border-radius: 999px;
    border: 1px solid rgba(16, 185, 129, 0.32);
    background: rgba(16, 185, 129, 0.08);
    color: var(--emerald);
  }
  .window-badge.full {
    border-color: rgba(56, 189, 248, 0.28);
    background: rgba(56, 189, 248, 0.08);
    color: var(--sky);
  }
  .window-badge.os {
    border-color: rgba(245, 158, 11, 0.32);
    background: rgba(245, 158, 11, 0.08);
    color: var(--amber);
  }
  .seg { display: inline-flex; gap: 4px; }
  .seg button { padding: 3px 9px; font-size: 11px; }
  .seg button.active { border-color: var(--sky); color: var(--sky); background: rgba(56, 189, 248, 0.08); }
  .chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .chart-legend span { display: inline-flex; align-items: center; gap: 5px; }
  svg.chart-svg { width: 100%; height: 210px; display: block; overflow: visible; }
  svg.chart-svg.chart-wide-svg { height: 240px; }

  /* Table */
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th { color: var(--muted); font-weight: 500; font-size: 11px; }
  tbody tr:hover { background: rgba(255, 255, 255, 0.02); }
  .bot-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
  }
  .r1 { color: var(--good); font-weight: 600; }
  .r2 { color: var(--sky); font-weight: 600; }
  .r3 { color: var(--warn); font-weight: 600; }
  .r4 { color: var(--bad); font-weight: 600; }
  .pos { color: var(--good); }
  .neg { color: var(--bad); }
  .muted { color: var(--muted); }
  .empty { color: var(--muted); font-size: 12px; text-align: center; padding: 30px 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand-row">
        <h1>AkaFox · RiichiLab 三 Bot 统一看板</h1>
      </div>
      <div class="sub" id="metaLine">MapleNet v2 INT8 · MapleNet v1 INT8 · v1 Rule Tree · 本地牌谱实时解析 · OpenSkill 天梯共享礼貌抓取</div>
    </div>
    <div class="header-actions">
      <span class="pill" id="globalStatusPill"><span class="dot"></span><span>读取中...</span></span>
      <span class="pill" id="syncTimePill">同步: —</span>
      <button id="refreshNowBtn" type="button">立即刷新</button>
      <button id="refreshLbBtn" type="button">刷新 OpenSkill / 榜单</button>
      <a class="btn-link" href="/api/export/summary" target="_blank" rel="noopener">导出汇总 JSON</a>
    </div>
  </header>

  <section class="bot-grid" id="botCards" aria-label="三 Bot 总览对比"></section>

  <section class="h2h-strip" id="h2hStrip" aria-label="对比摘要与榜单 Top3">
    <div class="h2h-items" id="h2hMetrics">加载对比数据中...</div>
    <div id="lbTopLine" class="muted"></div>
  </section>

  <div class="toolbar">
    <div class="tabs" id="viewTabs" role="tablist"></div>
    <div class="sub" id="detailMeta"></div>
  </div>

  <section class="charts">
    <div class="card chart-wide" id="openskillCard">
      <div class="chart-head">
        <span class="chart-title-wrap">
          <span>OpenSkill 爬坡</span>
          <span class="window-badge os" id="osHistoryBadge">历史轨迹</span>
        </span>
        <span class="seg">
          <button id="osAxisGames" class="active" type="button">按对局数</button>
          <button id="osAxisTime" type="button">按时间</button>
        </span>
      </div>
      <div class="chart-legend" id="osLegend"></div>
      <div id="osChart"></div>
    </div>
    <div class="card">
      <div class="chart-head">
        <span class="chart-title-wrap">
          <span>顺位走势（1 在上 · 4 在下）</span>
          <span class="window-badge">最近 20 局</span>
        </span>
        <span class="seg">
          <button id="rankModeRaw" class="active" type="button">单局</button>
          <button id="rankModeMa5" type="button">MA5 均顺</button>
        </span>
      </div>
      <div class="chart-legend" id="rankLegend"></div>
      <div id="rankChart"></div>
    </div>
    <div class="card">
      <div class="chart-head">
        <span class="chart-title-wrap">
          <span>Pt / 得点走势</span>
          <span class="window-badge full">全量历史</span>
        </span>
        <span class="seg">
          <button id="ptModeCum" class="active" type="button">累计 Pt</button>
          <button id="ptModeGame" type="button">单局 Pt</button>
          <button id="ptModeScore" type="button">终局得点</button>
        </span>
      </div>
      <div class="chart-legend" id="ptLegend"></div>
      <div id="ptChart"></div>
    </div>
  </section>

  <section class="card">
    <div class="chart-head">
      <span id="tableTitle">最近对局记录</span>
      <span class="sub" id="tableSub"></span>
    </div>
    <div class="table-wrap" id="gamesTable"></div>
  </section>
</div>

<script>
const RANK_WINDOW = 20;
let selectedView = "all";
let osAxisMode = "games";
let rankMode = "raw";
let ptMode = "cum";
let lastData = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return String(iso);
  return d.toLocaleTimeString("zh-CN", { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtAge(ageS) {
  if (ageS == null || isNaN(ageS)) return "暂无记录";
  if (ageS < 5) return "刚刚";
  if (ageS < 60) return `${Math.round(ageS)}s 前`;
  if (ageS < 3600) return `${Math.floor(ageS / 60)}m 前`;
  return `${(ageS / 3600).toFixed(1)}h 前`;
}

function fmtSigned(val, digits = 1) {
  if (val == null || isNaN(val)) return "—";
  const n = Number(val);
  return (n > 0 ? "+" : "") + n.toFixed(digits);
}

function fmtOpenSkill(val) {
  if (val == null || isNaN(val)) return "—";
  const n = Number(val);
  return Number.isInteger(n) ? n.toLocaleString() : n.toFixed(1);
}

function shortId(id) {
  if (!id) return "—";
  return id.length > 16 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
}

function shortBotLabel(name, key) {
  const cleaned = String(name || "").replace(/^MapleNet-/i, "");
  return cleaned || key;
}

function movingAverage(arr, win) {
  return arr.map((_, i) => {
    const start = Math.max(0, i - win + 1);
    const slice = arr.slice(start, i + 1);
    return Number((slice.reduce((a, b) => a + b, 0) / slice.length).toFixed(2));
  });
}

function getBotOpenSkill(bLb) {
  if (!bLb) return null;
  if (bLb.openskill != null) return bLb.openskill;
  if (bLb.rating != null) return bLb.rating;
  return null;
}

function fmtShortDateTime(tsSec, spanSec) {
  if (tsSec == null || isNaN(tsSec)) return "—";
  const d = new Date(Number(tsSec) * 1000);
  if (isNaN(d.getTime())) return "—";
  const pad2 = n => String(n).padStart(2, "0");
  const md = `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  if (spanSec >= 86400 * 3) return md;
  if (spanSec >= 43200) return `${md} ${hm}`;
  return hm;
}

function fmtFullDateTime(iso, tsSec) {
  const d = iso ? new Date(iso) : (tsSec != null ? new Date(Number(tsSec) * 1000) : null);
  if (!d || isNaN(d.getTime())) return "—";
  const pad2 = n => String(n).padStart(2, "0");
  return `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function downsamplePoints(points, maxPts) {
  if (points.length <= maxPts) return points;
  const out = [points[0]];
  const step = (points.length - 1) / (maxPts - 1);
  for (let i = 1; i < maxPts - 1; i++) {
    out.push(points[Math.round(i * step)]);
  }
  out.push(points[points.length - 1]);
  return out;
}

function drawOpenSkillChart(containerId, seriesList, axisMode) {
  const el = document.getElementById(containerId);
  const prepared = [];

  for (const s of seriesList) {
    const rawPts = (s.points || []).filter(p => p && p.openskill != null && !isNaN(Number(p.openskill)));
    if (!rawPts.length) continue;

    let mapped = rawPts.map((p, idx) => {
      const yVal = Number(p.openskill);
      const gamesVal = (p.total_games != null && !isNaN(Number(p.total_games))) ? Number(p.total_games) : null;
      const tsVal = (p.ts != null && !isNaN(Number(p.ts))) ? Number(p.ts) : idx;
      const xVal = axisMode === "games" ? (gamesVal != null ? gamesVal : idx + 1) : tsVal;
      return {
        x: xVal,
        y: yVal,
        ts: tsVal,
        iso: p.iso || null,
        total_games: gamesVal,
        current_rank: p.current_rank ?? null,
      };
    });

    if (axisMode === "games") {
      // Collapse consecutive identical (games, openskill) samples so idle heartbeats don't stack dots.
      const dedup = [];
      for (const pt of mapped) {
        const prev = dedup[dedup.length - 1];
        if (prev && prev.x === pt.x && prev.y === pt.y) {
          dedup[dedup.length - 1] = pt;
        } else {
          dedup.push(pt);
        }
      }
      mapped = dedup;
    }

    const plotted = downsamplePoints(mapped, 400);
    prepared.push({
      ...s,
      rawCount: rawPts.length,
      points: plotted,
    });
  }

  if (!prepared.length) {
    el.innerHTML = '<div class="empty">暂无 OpenSkill 采样点（首次远程同步后自动记录）</div>';
    return;
  }

  const W = 1120, H = 240, P = { l: 54, r: 158, t: 18, b: 28 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const allPts = prepared.flatMap(s => s.points);
  const allX = allPts.map(p => p.x);
  const allY = allPts.map(p => p.y);

  let xmin = Math.min(...allX);
  let xmax = Math.max(...allX);
  const singleX = xmin === xmax;
  const xSpan = xmax - xmin;

  let ymin = Math.min(...allY);
  let ymax = Math.max(...allY);
  if (ymin === ymax) {
    ymin -= 50;
    ymax += 50;
  } else {
    const pad = Math.max(20, (ymax - ymin) * 0.14);
    ymin -= pad;
    ymax += pad;
  }
  ymin = Math.floor(ymin / 10) * 10;
  ymax = Math.ceil(ymax / 10) * 10;
  if (ymax <= ymin) ymax = ymin + 40;

  const mapX = v => {
    if (singleX) return P.l + iw / 2;
    const xPad = 12;
    return P.l + xPad + ((v - xmin) / xSpan) * Math.max(1, iw - xPad * 2);
  };
  const mapY = v => P.t + ih - ((v - ymin) / (ymax - ymin)) * ih;

  let grid = "";
  const yTickCount = 4;
  for (let i = 0; i <= yTickCount; i++) {
    const v = ymin + ((ymax - ymin) * i) / yTickCount;
    const yy = mapY(v).toFixed(1);
    const lbl = Math.round(v).toLocaleString();
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W - P.r}" y2="${yy}" stroke="#232a36" stroke-width="1"/>`;
    grid += `<text x="${P.l - 8}" y="${(+yy + 3.5).toFixed(1)}" fill="#8b95a5" font-size="10.5" text-anchor="end">${esc(lbl)}</text>`;
  }

  // X-axis grid & labels
  let xLabels = "";
  if (singleX) {
    const cx = (P.l + iw / 2).toFixed(1);
    grid += `<line x1="${cx}" y1="${P.t}" x2="${cx}" y2="${H - P.b}" stroke="#232a36" stroke-dasharray="3 4" stroke-width="1"/>`;
    const lbl = axisMode === "games"
      ? `${Math.round(xmin)} 局（基线采样）`
      : `${fmtFullDateTime(allPts[0].iso, xmin)}（基线采样）`;
    xLabels += `<text x="${cx}" y="${H - 6}" fill="#8b95a5" font-size="10.5" text-anchor="middle">${esc(lbl)}</text>`;
  } else {
    const xTickCount = 4;
    for (let i = 0; i <= xTickCount; i++) {
      const v = xmin + (xSpan * i) / xTickCount;
      const xx = mapX(v).toFixed(1);
      if (i > 0 && i < xTickCount) {
        grid += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${H - P.b}" stroke="#1a202c" stroke-width="1"/>`;
      }
      const anchor = i === 0 ? "start" : (i === xTickCount ? "end" : "middle");
      const lbl = axisMode === "games" ? `${Math.round(v)} 局` : fmtShortDateTime(v, xSpan);
      xLabels += `<text x="${xx}" y="${H - 6}" fill="#8b95a5" font-size="10.5" text-anchor="${anchor}">${esc(lbl)}</text>`;
    }
  }

  let paths = "";
  const annotations = [];

  for (const s of prepared) {
    const pts = s.points;
    const coords = pts.map(p => ({ p, cx: mapX(p.x), cy: mapY(p.y) }));
    if (coords.length >= 2) {
      const polyPts = coords.map(c => `${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");
      paths += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" points="${polyPts}"/>`;
    } else {
      // Single-point baseline: draw subtle horizontal guide so value reads cleanly against Y-axis.
      const only = coords[0];
      paths += `<line x1="${P.l}" y1="${only.cy.toFixed(1)}" x2="${only.cx.toFixed(1)}" y2="${only.cy.toFixed(1)}" stroke="${s.color}" stroke-opacity="0.32" stroke-dasharray="3 4" stroke-width="1.2"/>`;
    }

    const fmtTip = p => {
      const rk = p.current_rank != null ? ` (#${p.current_rank})` : "";
      const gm = p.total_games != null ? ` · ${p.total_games} 局` : "";
      const tm = fmtFullDateTime(p.iso, p.ts);
      return `${s.label} · OpenSkill ${fmtOpenSkill(p.y)}${rk}${gm} · ${tm}`;
    };

    const showAllDots = coords.length <= 45;
    if (showAllDots) {
      for (let i = 0; i < coords.length; i++) {
        const c = coords[i];
        const isLast = i === coords.length - 1;
        const r = coords.length <= 2 ? 4.4 : (isLast ? 4.0 : 2.7);
        if (isLast || coords.length <= 2) {
          paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="${(r + 4).toFixed(1)}" fill="${s.color}" fill-opacity="0.18"/>`;
        }
        paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${s.color}"><title>${esc(fmtTip(c.p))}</title></circle>`;
      }
    } else {
      const first = coords[0];
      const last = coords[coords.length - 1];
      paths += `<circle cx="${first.cx.toFixed(1)}" cy="${first.cy.toFixed(1)}" r="2.6" fill="${s.color}"><title>${esc(fmtTip(first.p))}</title></circle>`;
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="8" fill="${s.color}" fill-opacity="0.18"/>`;
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="4.0" fill="${s.color}"><title>${esc(fmtTip(last.p))}</title></circle>`;
    }

    const last = coords[coords.length - 1];
    const extraTag = last.p.current_rank != null
      ? ` #${last.p.current_rank}`
      : (last.p.total_games != null ? ` · ${last.p.total_games}局` : "");
    annotations.push({
      color: s.color,
      cx: last.cx,
      cy: last.cy,
      y: last.cy,
      text: `${s.shortLabel} ${fmtOpenSkill(last.p.y)}${extraTag}`,
    });
  }

  // Vertical anti-collision layout for right-side direct value labels
  annotations.sort((a, b) => a.y - b.y);
  const minGap = 15;
  const minY = P.t + 8;
  const maxY = H - P.b - 6;
  for (let i = 1; i < annotations.length; i++) {
    if (annotations[i].y - annotations[i - 1].y < minGap) {
      annotations[i].y = annotations[i - 1].y + minGap;
    }
  }
  for (let i = annotations.length - 1; i >= 0; i--) {
    if (annotations[i].y > maxY) {
      annotations[i].y = maxY;
    }
    if (i > 0 && annotations[i].y - annotations[i - 1].y < minGap) {
      annotations[i - 1].y = Math.max(minY, annotations[i].y - minGap);
    }
  }
  for (const a of annotations) {
    a.y = Math.max(minY, Math.min(maxY, a.y));
    const labelX = singleX ? (a.cx + 14) : (W - P.r + 10);
    if (singleX) {
      if (Math.abs(a.y - a.cy) > 1.5) {
        paths += `<line x1="${(a.cx + 6).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 3).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${a.color}" stroke-opacity="0.45" stroke-width="1"/>`;
      }
    } else {
      const dist = labelX - a.cx;
      const op = dist > 160 ? "0.22" : "0.40";
      paths += `<line x1="${(a.cx + 5).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 4).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${a.color}" stroke-opacity="${op}" stroke-dasharray="2 3" stroke-width="1"/>`;
    }
    paths += `<text x="${labelX.toFixed(1)}" y="${(a.y + 3.5).toFixed(1)}" fill="${a.color}" font-size="11" font-weight="600">${esc(a.text)}</text>`;
  }

  el.innerHTML = `<svg class="chart-svg chart-wide-svg" viewBox="0 0 ${W} ${H}">${grid}${paths}${xLabels}</svg>`;
}

function drawMultiLineChart(containerId, seriesList, opts) {
  const el = document.getElementById(containerId);
  const nonEmpty = seriesList.filter(s => s.values && s.values.length > 0);
  if (nonEmpty.length === 0) {
    el.innerHTML = '<div class="empty">暂无已完成对局</div>';
    return;
  }

  const W = 540, H = 205, P = { l: 44, r: 16, t: 14, b: 24 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const maxLen = Math.max(...nonEmpty.map(s => s.values.length));
  const allVals = nonEmpty.flatMap(s => s.values);

  let ymin = opts.ymin, ymax = opts.ymax;
  if (ymin === undefined || ymax === undefined) {
    ymin = Math.min(...allVals, opts.ref ?? allVals[0]);
    ymax = Math.max(...allVals, opts.ref ?? allVals[0]);
    if (ymin === ymax) {
      const bump = Math.abs(ymin) > 100 ? 2000 : 10;
      ymin -= bump; ymax += bump;
    }
    const pad = (ymax - ymin) * 0.12;
    ymin -= pad; ymax += pad;
  }

  const x = (i, len) => {
    if (maxLen === 1) return P.l + iw / 2;
    const denom = Math.max(1, maxLen - 1);
    const slot = opts.alignRight ? (maxLen - len + i) : i;
    return P.l + (slot / denom) * iw;
  };
  const y = v => opts.invert
    ? P.t + ((v - ymin) / (ymax - ymin)) * ih
    : P.t + ih - ((v - ymin) / (ymax - ymin)) * ih;

  let grid = "";
  const ticks = opts.ticks || [ymin, (ymin + ymax) / 2, ymax];
  for (const t of ticks) {
    const yy = y(t).toFixed(1);
    const label = opts.fmtTick ? opts.fmtTick(t) : (Number.isInteger(t) ? String(t) : t.toFixed(1));
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W - P.r}" y2="${yy}" stroke="#232a36" stroke-width="1"/>`;
    grid += `<text x="${P.l - 7}" y="${+yy + 3.5}" fill="#8b95a5" font-size="10" text-anchor="end">${esc(label)}</text>`;
  }
  if (opts.ref !== undefined) {
    const ry = y(opts.ref).toFixed(1);
    grid += `<line x1="${P.l}" y1="${ry}" x2="${W - P.r}" y2="${ry}" stroke="#647082" stroke-dasharray="4 4" stroke-width="1"/>`;
  }

  let paths = "";
  for (const s of nonEmpty) {
    const indices = s.indices || s.values.map((_, idx) => idx + 1);
    const pts = s.values.map((v, i) => `${x(i, s.values.length).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    if (s.values.length > 1) {
      paths += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${pts}"/>`;
    }
    const showDots = s.values.length <= 45;
    if (showDots) {
      paths += s.values.map((v, i) => {
        const valText = opts.fmtTip ? opts.fmtTip(v) : v;
        const gIdx = indices[i] ?? (i + 1);
        return `<circle cx="${x(i, s.values.length).toFixed(1)}" cy="${y(v).toFixed(1)}" r="2.9" fill="${s.color}"><title>${esc(s.label)} #${gIdx}: ${esc(valText)}</title></circle>`;
      }).join("");
    } else {
      const lastI = s.values.length - 1;
      const gIdx = indices[lastI] ?? (lastI + 1);
      const valText = opts.fmtTip ? opts.fmtTip(s.values[lastI]) : s.values[lastI];
      paths += `<circle cx="${x(lastI, s.values.length).toFixed(1)}" cy="${y(s.values[lastI]).toFixed(1)}" r="3.5" fill="${s.color}"><title>${esc(s.label)} #${gIdx}: ${esc(valText)}</title></circle>`;
    }
  }

  let xLeft = "#1", xRight = `#${maxLen}`;
  if (opts.xLeftLabel != null) xLeft = opts.xLeftLabel;
  if (opts.xRightLabel != null) xRight = opts.xRightLabel;

  const xLabels = `<text x="${P.l}" y="${H - 5}" fill="#8b95a5" font-size="10">${esc(xLeft)}</text>` +
    (maxLen > 1 ? `<text x="${W - P.r}" y="${H - 5}" fill="#8b95a5" font-size="10" text-anchor="end">${esc(xRight)}</text>` : "");
  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${paths}${xLabels}</svg>`;
}

function renderBotCards(data) {
  const container = document.getElementById("botCards");
  const bots = data.bots || [];
  const lb = data.leaderboard || {};

  container.className = "bot-grid" + (bots.length === 1 ? " cols-1" : (bots.length === 2 ? " cols-2" : ""));

  container.innerHTML = bots.map(bot => {
    const s = bot.games.summary;
    const rt = bot.runtime || {};
    const live = bot.games.in_progress;
    const bLb = bot.leaderboard;
    const lat = s.latency || {};
    const isSel = selectedView === bot.key;

    const osVal = getBotOpenSkill(bLb);
    let ratingMainHtml = "定级中";
    let ratingSub = lb.status === "ok"
      ? "等待同步 OpenSkill"
      : (lb.remote_enabled === false ? "离线模式 (--no-poll)" : `状态: ${lb.error || lb.status || "等待中"}`);

    if (osVal != null || (bLb && bLb.current_rank != null)) {
      const osStr = osVal != null ? `OpenSkill ${fmtOpenSkill(osVal)}` : "定级中";
      const rkBadge = (bLb && bLb.current_rank != null)
        ? `<span class="rank-pill">#${esc(bLb.current_rank)}</span>`
        : `<span class="rank-pill">定级中</span>`;
      ratingMainHtml = `<span>${esc(osStr)}</span>${rkBadge}`;

      const subParts = [];
      if (bLb && bLb.total_games != null) subParts.push(`API ${bLb.total_games} 局`);
      if (bLb && bLb.rating_1w_delta != null) subParts.push(`1w ${bLb.rating_1w_delta}`);
      if (bLb && bLb.mu != null && bLb.sigma != null) {
        subParts.push(`μ${Number(bLb.mu).toFixed(1)} σ${Number(bLb.sigma).toFixed(1)}`);
      }
      if (!subParts.length) subParts.push(bLb && bLb.current_rank != null ? `天梯 #${bLb.current_rank}` : "实时 OpenSkill");
      ratingSub = subParts.join(" · ");
    }

    const avgRankMain = s.avg_rank != null ? s.avg_rank.toFixed(3) : "—";
    const avgRankCls = s.avg_rank != null ? (s.avg_rank < 2.5 ? "pos" : (s.avg_rank > 2.5 ? "neg" : "")) : "";
    const recentSub = s.recent10_avg_rank != null ? ` · 近10局 ${s.recent10_avg_rank.toFixed(2)}` : "";

    const ptCls = s.total_pt > 0 ? "pos" : (s.total_pt < 0 ? "neg" : "");
    const ptMain = fmtSigned(s.total_pt, 1);
    const avgScoreStr = s.avg_score != null ? s.avg_score.toLocaleString() : "—";
    const ratesSub = s.top2_rate != null ? ` · 连对 ${s.top2_rate}% · 避四 ${s.avoid4_rate}%` : "";

    const inferMain = lat.local_median_ms != null ? `${lat.local_median_ms.toFixed(1)} ms` : "—";
    const inferSubParts = [];
    if (lat.local_p95_ms != null) inferSubParts.push(`P95 ${lat.local_p95_ms.toFixed(1)}ms`);
    if (lat.ack_median_ms != null) inferSubParts.push(`RTT ${Math.round(lat.ack_median_ms)}ms`);
    if (lat.bank_consumed_events != null && lat.ack_samples > 0) {
      inferSubParts.push(`扣时 ${lat.bank_consumed_events}次`);
    }
    const inferSub = inferSubParts.length ? inferSubParts.join(" · ") : "等待采样";

    const rc = s.rank_counts || [0, 0, 0, 0];
    const rr = s.rank_rates || [0, 0, 0, 0];
    const distWidths = s.total_games > 0 ? rr : [25, 25, 25, 25];
    const distOpacity = s.total_games > 0 ? "1" : "0.2";

    let liveHtml = `<span>等待匹配 · 最近活跃 ${esc(fmtAge(rt.last_activity_age_s))}</span>`;
    if (live) {
      if (live.status === "playing") {
        const scTxt = live.score != null ? ` · ${live.score.toLocaleString()}点` : "";
        liveHtml = `<span class="live-note">进行中：${esc(live.kyoku)} · 座${live.seat} · ${live.actions}手${scTxt}</span>`;
      } else {
        liveHtml = `<span class="live-note">已匹配 · 等待发牌（${esc(fmtAge(live.age_s))}）</span>`;
      }
    }
    const procHint = rt.process_alive === true
      ? "进程存活"
      : ((rt.status === "playing" || rt.status === "online")
          ? `活跃 (${fmtAge(rt.last_activity_age_s)})`
          : (rt.process_alive === false ? "进程未运行" : "日志状态"));

    const idMeta = bot.public_id != null
      ? `riichi.dev/bots/${bot.public_id} · ${shortId(bot.bot_id)}`
      : `Bot ID: ${shortId(bot.bot_id)} · ${bot.log_dir}`;

    return `<article class="card bot-card ${isSel ? "selected" : ""}" style="--bot-accent:${esc(bot.accent)}" data-bot-key="${esc(bot.key)}">
      <div class="bot-accent-bar"></div>
      <div class="bot-head">
        <div class="bot-head-main">
          <div class="bot-title-row">
            <span class="bot-name">${esc(bot.name)}</span>
            <span class="tag-badge">${esc(bot.tag)}</span>
          </div>
          <div class="bot-id-line" title="${esc(bot.bot_id)} | ${esc(bot.log_dir)}">${esc(idMeta)}</div>
        </div>
        <span class="pill status-${esc(rt.status || "offline")}"><span class="dot"></span><span>${esc(rt.label || "离线")}</span></span>
      </div>

      <div class="metric-grid">
        <div class="metric-box">
          <div class="metric-label">OpenSkill / 天梯</div>
          <div class="metric-val">${ratingMainHtml}</div>
          <div class="metric-sub" title="${esc(ratingSub)}">${esc(ratingSub)}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">平均顺位（本地 ${s.total_games} 局）</div>
          <div class="metric-val ${avgRankCls}">${esc(avgRankMain)}</div>
          <div class="metric-sub">均Pt ${fmtSigned(s.avg_pt, 2)}${esc(recentSub)}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">累计 Pt (+30/+10/-10/-30)</div>
          <div class="metric-val ${ptCls}">${esc(ptMain)}</div>
          <div class="metric-sub">均点 ${esc(avgScoreStr)}${esc(ratesSub)}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">本地中位推理延迟</div>
          <div class="metric-val">${esc(inferMain)}</div>
          <div class="metric-sub" title="${esc(inferSub)}">${esc(inferSub)}</div>
        </div>
      </div>

      <div class="dist-wrap">
        <div class="dist-bar" style="opacity:${distOpacity}">
          <div class="dist-seg dist-r1" style="width:${distWidths[0]}%"></div>
          <div class="dist-seg dist-r2" style="width:${distWidths[1]}%"></div>
          <div class="dist-seg dist-r3" style="width:${distWidths[2]}%"></div>
          <div class="dist-seg dist-r4" style="width:${distWidths[3]}%"></div>
        </div>
        <div class="dist-legend">
          <span><strong class="r1">1位</strong> ${rc[0]} (${rr[0].toFixed(1)}%)</span>
          <span><strong class="r2">2位</strong> ${rc[1]} (${rr[1].toFixed(1)}%)</span>
          <span><strong class="r3">3位</strong> ${rc[2]} (${rr[2].toFixed(1)}%)</span>
          <span><strong class="r4">4位</strong> ${rc[3]} (${rr[3].toFixed(1)}%)</span>
        </div>
      </div>

      <div class="bot-footer">
        ${liveHtml}
        <span>${esc(procHint)}</span>
      </div>
    </article>`;
  }).join("");

  container.querySelectorAll(".bot-card").forEach(card => {
    card.onclick = () => {
      const k = card.getAttribute("data-bot-key");
      selectedView = (selectedView === k) ? "all" : k;
      if (lastData) render(lastData);
    };
  });
}

function renderH2H(data) {
  const bots = data.bots || [];
  const h2hEl = document.getElementById("h2hMetrics");
  if (bots.length >= 2) {
    const totalGames = bots.reduce((acc, x) => acc + x.games.summary.total_games, 0);
    const countsPart = bots.map(b => `${shortBotLabel(b.name, b.key)} ${b.games.summary.total_games}`).join(" · ");
    const items = [
      `<span class="h2h-item">${bots.length} Bot 合计完结 <strong>${totalGames}</strong> 局（${esc(countsPart)}）</span>`
    ];

    const withOs = bots.map(b => ({ b, os: getBotOpenSkill(b.leaderboard) })).filter(x => x.os != null);
    if (withOs.length > 0) {
      const osStr = withOs.map(x => `${shortBotLabel(x.b.name, x.b.key)} ${fmtOpenSkill(x.os)}`).join(" · ");
      items.push(`<span class="h2h-item">OpenSkill <strong>${esc(osStr)}</strong></span>`);
    }

    const withRank = bots.filter(b => b.games.summary.avg_rank != null);
    if (withRank.length >= 2) {
      const sorted = [...withRank].sort((a, b) => a.games.summary.avg_rank - b.games.summary.avg_rank);
      const rankStr = withRank.map(b => b.games.summary.avg_rank.toFixed(2)).join(" / ");
      const best = sorted[0];
      items.push(`<span class="h2h-item">均顺 <strong>${esc(rankStr)}</strong>（领先: ${esc(shortBotLabel(best.name, best.key))}）</span>`);
    }

    const withLat = bots.filter(b => b.games.summary.latency?.local_median_ms != null);
    if (withLat.length >= 2) {
      const fastest = [...withLat].sort((a, b) => a.games.summary.latency.local_median_ms - b.games.summary.latency.local_median_ms)[0];
      const latStr = withLat.map(b => `${b.games.summary.latency.local_median_ms.toFixed(1)}ms`).join(" / ");
      items.push(`<span class="h2h-item">推理 <strong>${esc(latStr)}</strong>（最快: ${esc(shortBotLabel(fastest.name, fastest.key))}）</span>`);
    }

    h2hEl.innerHTML = items.join("");
  } else {
    h2hEl.textContent = "单 Bot 追踪模式";
  }

  const lb = data.leaderboard || {};
  const topEl = document.getElementById("lbTopLine");
  if (lb.top5 && lb.top5.length > 0) {
    const topStr = lb.top5.slice(0, 3).map(r => `#${r.rank} ${r.bot_name} (${r.rating})`).join(" · ");
    const cacheTime = lb.fetched_at_iso ? ` · 缓存 ${fmtTime(lb.fetched_at_iso)}` : "";
    topEl.textContent = `天梯 Top3: ${topStr}${cacheTime}`;
  } else {
    topEl.textContent = lb.remote_enabled === false ? "远程榜单抓取已关闭 (--no-poll)" : "等待首次榜单抓取";
  }
}

function renderTabs(data) {
  const tabsEl = document.getElementById("viewTabs");
  const bots = data.bots || [];
  const btns = [
    `<button type="button" class="tab-btn ${selectedView === "all" ? "active" : ""}" data-view="all">全部对比</button>`,
    ...bots.map(b =>
      `<button type="button" class="tab-btn ${selectedView === b.key ? "active" : ""}" data-view="${esc(b.key)}"><span class="swatch" style="background:${esc(b.accent)}"></span>${esc(b.name)}</button>`
    )
  ];
  tabsEl.innerHTML = btns.join("");
  tabsEl.querySelectorAll(".tab-btn").forEach(btn => {
    btn.onclick = () => {
      selectedView = btn.getAttribute("data-view");
      if (lastData) render(lastData);
    };
  });

  const detailMeta = document.getElementById("detailMeta");
  if (selectedView === "all") {
    detailMeta.textContent = "同屏叠加展示全部 Bot 曲线，点击上方卡片或标签可聚焦单 Bot";
  } else {
    const cur = bots.find(b => b.key === selectedView);
    detailMeta.textContent = cur ? `当前聚焦：${cur.name}（${cur.tag}）` : "";
  }
}

function renderChartsAndTable(data) {
  const bots = data.bots || [];
  const activeBots = selectedView === "all" ? bots : bots.filter(b => b.key === selectedView);
  const osHistoryMap = data.openskill_history || {};
  const lb = data.leaderboard || {};

  // OpenSkill climb curve: multi-bot overlay with games / time X-axis toggle
  const osSeries = activeBots.map(b => {
    let pts = Array.isArray(osHistoryMap[b.key]) ? osHistoryMap[b.key] : [];
    const validPts = pts.filter(p => p && p.openskill != null && !isNaN(Number(p.openskill)));
    if (!validPts.length) {
      const liveOs = getBotOpenSkill(b.leaderboard);
      if (liveOs != null) {
        pts = [{
          ts: lb.fetched_at || data.ts,
          iso: lb.fetched_at_iso || data.generated_at,
          total_games: b.leaderboard?.total_games ?? b.games?.summary?.total_games ?? 0,
          openskill: liveOs,
          current_rank: b.leaderboard?.current_rank ?? null,
        }];
      }
    }
    return {
      key: b.key,
      label: b.name,
      shortLabel: shortBotLabel(b.name, b.key),
      color: b.accent,
      points: pts,
    };
  });

  const maxOsSamples = osSeries.reduce((mx, s) => Math.max(mx, s.points.length), 0);
  const osBadgeEl = document.getElementById("osHistoryBadge");
  if (osBadgeEl) {
    osBadgeEl.textContent = maxOsSamples > 0 ? `历史轨迹 · ${maxOsSamples} 采样点` : "等待采样";
  }

  document.getElementById("osLegend").innerHTML = osSeries.map(s => {
    const valid = s.points.filter(p => p && p.openskill != null && !isNaN(Number(p.openskill)));
    if (!valid.length) {
      return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} (暂无采样)</span>`;
    }
    const first = valid[0];
    const last = valid[valid.length - 1];
    const delta = valid.length >= 2 ? (Number(last.openskill) - Number(first.openskill)) : null;
    const deltaStr = delta != null ? ` (${fmtSigned(delta, Number.isInteger(delta) ? 0 : 1)})` : "";
    const rkStr = last.current_rank != null ? ` · #${last.current_rank}` : "";
    return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} ${esc(fmtOpenSkill(last.openskill))}${esc(deltaStr)}${esc(rkStr)} · ${valid.length}点</span>`;
  }).join("");

  drawOpenSkillChart("osChart", osSeries, osAxisMode);

  // Rank chart: strictly last 20 games per bot
  const rankSeries = activeBots.map(b => {
    const ch = b.games.charts?.rank_recent;
    if (ch) {
      return {
        label: b.name,
        color: b.accent,
        total: ch.total_games,
        shown: ch.shown_games,
        indices: ch.indices || [],
        values: rankMode === "ma5" ? (ch.ma5 || []) : (ch.raw || []),
      };
    }
    const rawFull = b.games.finished.map(g => g.rank);
    const ma5Full = movingAverage(rawFull, 5);
    const indicesFull = b.games.finished.map((g, i) => g.index ?? (i + 1));
    const vals = (rankMode === "ma5" ? ma5Full : rawFull).slice(-RANK_WINDOW);
    return {
      label: b.name,
      color: b.accent,
      total: rawFull.length,
      shown: vals.length,
      indices: indicesFull.slice(-RANK_WINDOW),
      values: vals,
    };
  });

  document.getElementById("rankLegend").innerHTML = rankSeries.map(s => {
    const scopeTxt = s.total > RANK_WINDOW ? `近 ${s.shown}/${s.total} 局` : `${s.shown} 局`;
    return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} (${esc(scopeTxt)})</span>`;
  }).join("");

  const rankNonEmpty = rankSeries.filter(s => s.values.length > 0);
  const rankMaxLen = rankNonEmpty.length ? Math.max(...rankNonEmpty.map(s => s.values.length)) : 0;
  const singleRank = activeBots.length === 1 && rankNonEmpty.length === 1;
  const rankXLeft = singleRank
    ? `#${rankNonEmpty[0].indices[0] ?? 1}`
    : (rankMaxLen > 1 ? `近 ${rankMaxLen} 局起点` : "最新");
  const rankXRight = singleRank
    ? `#${rankNonEmpty[0].indices[rankNonEmpty[0].indices.length - 1] ?? rankMaxLen}`
    : "最新";

  drawMultiLineChart("rankChart", rankSeries, {
    ymin: 1,
    ymax: 4,
    invert: true,
    ticks: [1, 2, 3, 4],
    ref: 2.5,
    alignRight: !singleRank,
    xLeftLabel: rankXLeft,
    xRightLabel: rankXRight,
    fmtTip: v => `${v}位`,
  });

  // Pt / Score chart: complete full history untouched
  const ptSeries = activeBots.map(b => {
    const ch = b.games.charts?.score_full;
    if (ch) {
      const vals = ptMode === "cum" ? ch.cum_pt : (ptMode === "game" ? ch.pt : ch.score);
      return {
        label: b.name,
        color: b.accent,
        total: ch.total_games,
        indices: ch.indices || [],
        values: vals || [],
      };
    }
    return {
      label: b.name,
      color: b.accent,
      total: b.games.finished.length,
      indices: b.games.finished.map((g, i) => g.index ?? (i + 1)),
      values: b.games.finished.map(g => (ptMode === "cum" ? g.cum_pt : (ptMode === "game" ? g.pt : g.score))),
    };
  });

  document.getElementById("ptLegend").innerHTML = ptSeries.map(s =>
    `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} (全量 ${s.total} 局)</span>`
  ).join("");

  drawMultiLineChart("ptChart", ptSeries, {
    ref: ptMode === "score" ? 25000 : 0,
    alignRight: false,
    fmtTick: ptMode === "score" ? v => `${(v / 1000).toFixed(0)}k` : undefined,
    fmtTip: ptMode === "score" ? v => `${Number(v).toLocaleString()}点` : v => `${fmtSigned(v, 1)} Pt`,
  });

  // Table
  const showBotCol = selectedView === "all";
  let merged = [];
  for (const b of activeBots) {
    for (const g of b.games.finished) {
      merged.push({ ...g, _botKey: b.key, _botName: b.name, _botAccent: b.accent });
    }
  }
  merged.sort((a, b) => String(b.ended_at || "").localeCompare(String(a.ended_at || "")));
  const recent = merged.slice(0, 30);

  document.getElementById("tableTitle").textContent = showBotCol
    ? "最近对局明细（全部 Bot 合并，最多 30 局）"
    : `最近对局明细（${activeBots[0]?.name || ""}，最多 30 局）`;
  document.getElementById("tableSub").textContent = `共 ${merged.length} 局已完成`;

  const tbl = document.getElementById("gamesTable");
  if (!recent.length) {
    tbl.innerHTML = '<div class="empty">还没有已完结的排位对局</div>';
    return;
  }

  const rows = recent.map(g => {
    const ptCls = g.pt > 0 ? "pos" : (g.pt < 0 ? "neg" : "");
    const cumCls = g.cum_pt > 0 ? "pos" : (g.cum_pt < 0 ? "neg" : "");
    const botCell = showBotCol
      ? `<td><span class="bot-chip"><span class="swatch" style="background:${esc(g._botAccent)}"></span>${esc(shortBotLabel(g._botName, g._botKey))}</span></td>`
      : "";
    const latStr = g.local_median_ms != null ? `${g.local_median_ms.toFixed(1)} ms` : "—";
    return `<tr>
      ${botCell}
      <td>#${g.index}</td>
      <td>${esc(fmtTime(g.ended_at))}</td>
      <td class="r${g.rank}">${g.rank}位</td>
      <td>${Number(g.score).toLocaleString()}</td>
      <td class="${ptCls}">${esc(fmtSigned(g.pt, 1))}</td>
      <td class="${cumCls}">${esc(fmtSigned(g.cum_pt, 1))}</td>
      <td>${g.kyoku_count || "—"}</td>
      <td>${g.duration_s != null ? `${g.duration_s}s` : "—"}</td>
      <td class="muted">${esc(latStr)}</td>
    </tr>`;
  }).join("");

  tbl.innerHTML = `<table>
    <thead><tr>
      ${showBotCol ? "<th>Bot</th>" : ""}
      <th>局序</th>
      <th>结束时间</th>
      <th>顺位</th>
      <th>终局得点</th>
      <th>单局 Pt</th>
      <th>累计 Pt</th>
      <th>小局数</th>
      <th>耗时</th>
      <th>中位推理</th>
    </tr></thead>
    <tbody>${rows}</tbody>
  </table>`;
}

function render(data) {
  lastData = data;
  const bots = data.bots || [];
  const activeCount = bots.filter(b => b.runtime && (b.runtime.status === "playing" || b.runtime.status === "online")).length;
  const playingCount = bots.filter(b => b.runtime && b.runtime.status === "playing").length;

  const pill = document.getElementById("globalStatusPill");
  const statusClass = playingCount > 0 ? "status-playing" : (activeCount > 0 ? "status-online" : "status-offline");
  pill.className = `pill ${statusClass}`;
  pill.innerHTML = `<span class="dot"></span><span>${activeCount}/${bots.length} 在线${playingCount > 0 ? ` · ${playingCount} 对局中` : ""}</span>`;
  document.getElementById("syncTimePill").textContent = `同步: ${fmtTime(data.generated_at)}`;

  renderBotCards(data);
  renderH2H(data);
  renderTabs(data);
  renderChartsAndTable(data);
}

function setOsAxisMode(mode) {
  osAxisMode = mode;
  document.getElementById("osAxisGames").classList.toggle("active", mode === "games");
  document.getElementById("osAxisTime").classList.toggle("active", mode === "time");
  if (lastData) renderChartsAndTable(lastData);
}
document.getElementById("osAxisGames").onclick = () => setOsAxisMode("games");
document.getElementById("osAxisTime").onclick = () => setOsAxisMode("time");

document.getElementById("rankModeRaw").onclick = () => {
  rankMode = "raw";
  document.getElementById("rankModeRaw").classList.add("active");
  document.getElementById("rankModeMa5").classList.remove("active");
  if (lastData) renderChartsAndTable(lastData);
};
document.getElementById("rankModeMa5").onclick = () => {
  rankMode = "ma5";
  document.getElementById("rankModeMa5").classList.add("active");
  document.getElementById("rankModeRaw").classList.remove("active");
  if (lastData) renderChartsAndTable(lastData);
};
function setPtMode(mode) {
  ptMode = mode;
  document.getElementById("ptModeCum").classList.toggle("active", mode === "cum");
  document.getElementById("ptModeGame").classList.toggle("active", mode === "game");
  document.getElementById("ptModeScore").classList.toggle("active", mode === "score");
  if (lastData) renderChartsAndTable(lastData);
}
document.getElementById("ptModeCum").onclick = () => setPtMode("cum");
document.getElementById("ptModeGame").onclick = () => setPtMode("game");
document.getElementById("ptModeScore").onclick = () => setPtMode("score");

document.getElementById("refreshNowBtn").onclick = async () => {
  const btn = document.getElementById("refreshNowBtn");
  btn.disabled = true;
  try { await load(); } finally { btn.disabled = false; }
};
document.getElementById("refreshLbBtn").onclick = async () => {
  const btn = document.getElementById("refreshLbBtn");
  btn.disabled = true;
  btn.textContent = "请求中...";
  try {
    await fetch("/api/refresh", { method: "POST" });
    await load();
  } finally {
    setTimeout(() => { btn.disabled = false; btn.textContent = "刷新 OpenSkill / 榜单"; }, 1200);
  }
};

async function load() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    render(await res.json());
  } catch (e) {
    const pill = document.getElementById("globalStatusPill");
    pill.className = "pill status-offline";
    pill.innerHTML = '<span class="dot"></span><span>本地连接断开</span>';
  }
}

load();
setInterval(load, 8000);
</script>
</body>
</html>
"""


def make_handler(
    bots_or_log_dir: list[BotConfig] | Path,
    lb_cache: LeaderboardCache,
    process_probe: ProcessProbe | None = None,
):
    if isinstance(bots_or_log_dir, Path):
        bots = build_default_bots(lite_log_dir=bots_or_log_dir)
    else:
        bots = list(bots_or_log_dir)

    probe = process_probe if process_probe is not None else ProcessProbe()
    bot_index: dict[str, BotConfig] = {}
    for b in bots:
        bot_index[b.key] = b
        for ka in b.key_aliases:
            bot_index.setdefault(ka, b)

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
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "ts": time.time(),
                        "bot_keys": [b.key for b in bots],
                    }
                )
                return

            if path == "/api/state":
                self._send_json(build_dashboard_state(bots, lb_cache, process_probe=probe))
                return

            if path == "/api/export/summary":
                self._send_json(build_export_summary(bots, lb_cache, process_probe=probe))
                return

            if path == "/api/bots":
                state = build_dashboard_state(bots, lb_cache, process_probe=probe)
                self._send_json(
                    {
                        "ts": state["ts"],
                        "generated_at": state["generated_at"],
                        "bots": state["bots"],
                        "leaderboard": state["leaderboard"],
                        "openskill_history": state["openskill_history"],
                    }
                )
                return

            if path.startswith("/api/bots/"):
                key = path[len("/api/bots/") :]
                if key not in bot_index:
                    self._send_json({"error": "bot not found", "key": key}, code=404)
                    return
                target_bot = bot_index[key]
                state = build_dashboard_state([target_bot], lb_cache, process_probe=probe)
                self._send_json(
                    {
                        "ts": state["ts"],
                        "generated_at": state["generated_at"],
                        "bot": state["bots"][0],
                        "leaderboard": state["leaderboard"],
                        "openskill_history": state["openskill_history"].get(target_bot.key, []),
                    }
                )
                return

            self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimalist unified multi-bot RiichiLab dashboard.")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p.add_argument(
        "--v2-log-dir",
        default=str(DEFAULT_V2_LOG_DIR),
        help="Path to MapleNet-v2-lite game_*.jsonl logs (default: runs/riichilab/games_v2_lite).",
    )
    p.add_argument(
        "--log-dir",
        default=str(DEFAULT_LOG_DIR),
        help="Path to MapleNet-v1-lite game_*.jsonl logs (default: runs/riichilab/games).",
    )
    p.add_argument(
        "--tree-log-dir",
        default=str(DEFAULT_TREE_LOG_DIR),
        help="Path to MapleNet-v1-tree game_*.jsonl logs (default: runs/riichilab/games_tree).",
    )
    p.add_argument(
        "--v2-env",
        default=".env.riichilab.v2",
        help="Optional env file for v2-lite bot public name/id (tokens are never read).",
    )
    p.add_argument(
        "--lite-env",
        default=".env.riichilab",
        help="Optional env file for v1-lite bot public name/id (tokens are never read).",
    )
    p.add_argument(
        "--tree-env",
        default=".env.riichilab.tree",
        help="Optional env file for v1-tree bot public name/id (tokens are never read).",
    )
    p.add_argument(
        "--bot",
        action="append",
        default=None,
        help=(
            "Repeatable custom bot spec replacing defaults: "
            "key=v2_lite,name=MapleNet-v2-lite,tag=v2 INT8,log_dir=runs/riichilab/games_v2_lite"
        ),
    )
    p.add_argument("--cache", default=str(DEFAULT_CACHE_PATH), help="Leaderboard cache JSON path.")
    p.add_argument(
        "--history-path",
        default=None,
        help="Path to append-only OpenSkill history JSONL (default: openskill_history.jsonl next to --cache).",
    )
    p.add_argument("--bot-match", default="", help="Optional leaderboard substring override for v1-lite bot.")
    p.add_argument("--poll-interval", type=int, default=900, help="Seconds between API polls (default: 900).")
    p.add_argument(
        "--no-poll",
        "--no-remote",
        dest="no_poll",
        action="store_true",
        help="Disable remote RiichiLab API polling (serve local logs + existing cache only).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.bot:
        bots = [parse_bot_spec(spec, idx) for idx, spec in enumerate(args.bot)]
    else:
        bots = build_default_bots(
            v2_log_dir=Path(args.v2_log_dir),
            lite_log_dir=Path(args.log_dir),
            tree_log_dir=Path(args.tree_log_dir),
            v2_env_file=Path(args.v2_env),
            lite_env_file=Path(args.lite_env),
            tree_env_file=Path(args.tree_env),
            lite_match=args.bot_match,
        )

    cache_path = Path(args.cache)
    history_path = (
        Path(args.history_path)
        if args.history_path
        else (cache_path.parent / DEFAULT_HISTORY_FILENAME)
    )
    lb_cache = LeaderboardCache(
        cache_path=cache_path,
        history_path=history_path,
        bots=bots,
        bot_match=args.bot_match or "MapleNet",
        poll_interval_s=args.poll_interval,
        remote_enabled=not args.no_poll,
    )
    probe = ProcessProbe()

    stop_event = threading.Event()
    if not args.no_poll:
        t = threading.Thread(target=_bg_poller, args=(lb_cache, stop_event), daemon=True)
        t.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(bots, lb_cache, process_probe=probe))
    roster = ", ".join(f"{b.key}={b.name}({b.log_dir})" for b in bots)
    mode_str = "no-poll" if args.no_poll else f"poll={args.poll_interval}s"
    print(f"[DASHBOARD] http://{args.host}:{args.port}  [{roster}] ({mode_str})", flush=True)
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
