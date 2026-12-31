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
# Zero-sum standard 4P uma with 25,000 start / 30,000 return (+20 oka to 1st): 10-30 uma + 20 oka = (50, 10, -10, -30).
UMA_TABLE = (50.0, 10.0, -10.0, -30.0)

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

    def __init__(self, max_entries: int = 100_000) -> None:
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
                # Evict oldest entry instead of wiping the whole cache (prevents thrashing).
                oldest_key = next(iter(self._cache))
                self._cache.pop(oldest_key, None)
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
<title>AkaFox · RiichiLab</title>
<script>
  try {
    const saved = localStorage.getItem("akafox-dashboard-theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.dataset.theme = saved;
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.documentElement.dataset.theme = "dark";
    }
  } catch (_) {}
</script>
<style>
  :root {
    color-scheme: light;
    --bg: #f4f5f7;
    --surface: #ffffff;
    --surface-hover: #fafafa;
    --track: #f1f3f6;
    --border: #e5e7eb;
    --border-hover: #d1d5db;
    --text: #111827;
    --secondary: #4b5563;
    --muted: #6b7280;
    --subtle: #9ca3af;
    --grid: #eef0f3;
    --grid-soft: #f5f6f8;
    --grid-strong: #d1d5db;
    --r1: #34d399;
    --r2: #60a5fa;
    --r3: #fbbf24;
    --r4: #f87171;
    --err: #dc2626;
    --radius: 14px;
    --radius-sm: 8px;
  }
  html[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0c0f14;
    --surface: #141922;
    --surface-hover: #1b2230;
    --track: #1e2533;
    --border: #232b38;
    --border-hover: #334155;
    --text: #f1f5f9;
    --secondary: #cbd5e1;
    --muted: #94a3b8;
    --subtle: #64748b;
    --grid: #1e2633;
    --grid-soft: #19202c;
    --grid-strong: #334155;
    --r1: #34d399;
    --r2: #60a5fa;
    --r3: #fbbf24;
    --r4: #f87171;
    --err: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 28px 20px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .wrap {
    max-width: 1240px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }

  /* Header */
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 2px 2px 4px;
  }
  h1 {
    margin: 0;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--text);
  }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .error-note {
    font-size: 12px;
    color: var(--err);
    display: none;
  }
  .error-note.visible {
    display: inline;
  }
  button {
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 6px 12px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
  }
  button:hover:not(:disabled) {
    border-color: var(--border-hover);
    background: var(--surface-hover);
  }
  button:disabled {
    opacity: 0.6;
    cursor: not-allowed;
  }
  .icon-btn {
    width: 34px;
    height: 34px;
    padding: 0;
    color: var(--secondary);
  }
  .icon-btn:hover:not(:disabled) {
    color: var(--text);
  }
  .icon-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
  }
  .icon-wrap svg {
    width: 15px;
    height: 15px;
    stroke-width: 1.9;
  }
  .icon-sun { display: none; }
  html[data-theme="dark"] .icon-moon { display: none; }
  html[data-theme="dark"] .icon-sun { display: inline-flex; }
  @keyframes spin {
    to { transform: rotate(360deg); }
  }
  .spinning svg {
    animation: spin 0.75s linear infinite;
  }

  /* Card Base */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 22px 24px;
    min-width: 0;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 18px;
  }
  .card-title {
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.25;
    color: var(--text);
  }

  /* 1. Top Game Counts Strip */
  .games-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }
  .games-strip.cols-1 { grid-template-columns: 1fr; }
  .games-strip.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .game-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .model-label {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 500;
    color: var(--secondary);
    min-width: 0;
  }
  .model-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .swatch {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    display: inline-block;
    flex: none;
  }
  .game-count-row {
    display: flex;
    align-items: baseline;
    gap: 5px;
  }
  .game-count-num {
    font-size: 32px;
    font-weight: 300;
    letter-spacing: -0.03em;
    line-height: 1.1;
    color: var(--text);
    font-variant-numeric: tabular-nums;
  }
  .game-count-unit {
    font-size: 12.5px;
    font-weight: 400;
    color: var(--subtle);
  }

  /* 2-4. Three-column Comparison Row */
  .compare-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 1024px) {
    .compare-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 720px) {
    .games-strip,
    .games-strip.cols-2,
    .compare-grid {
      grid-template-columns: 1fr;
    }
  }

  svg.cmp-svg {
    width: 100%;
    height: 176px;
    display: block;
    overflow: visible;
  }

  /* Placement Stacked Bar Comparison */
  .dist-shared-legend {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
  }
  .dist-shared-legend span {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .dist-dot {
    width: 7px;
    height: 7px;
    border-radius: 2px;
    display: inline-block;
    flex: none;
  }
  .dist-list {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding-top: 2px;
  }
  .dist-row {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .dist-row-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }
  .dist-bot {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--text);
    font-weight: 500;
    white-space: nowrap;
  }
  .dist-vals {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 11.5px;
    color: var(--muted);
    white-space: nowrap;
  }
  .dist-bar {
    height: 12px;
    border-radius: 999px;
    background: var(--track);
    overflow: hidden;
    display: flex;
    gap: 1.5px;
  }
  .dist-seg {
    height: 100%;
    transition: width 0.25s ease;
  }
  .dist-r1 { background: var(--r1); }
  .dist-r2 { background: var(--r2); }
  .dist-r3 { background: var(--r3); }
  .dist-r4 { background: var(--r4); }

  /* Segmented Control (OpenSkill axis toggle) */
  .seg {
    display: inline-flex;
    background: var(--track);
    padding: 2px;
    border-radius: var(--radius-sm);
    gap: 2px;
  }
  .seg button {
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    padding: 3px 10px;
    font-size: 11.5px;
    border-radius: 6px;
  }
  .seg button:hover:not(:disabled) {
    background: transparent;
    border-color: transparent;
    color: var(--text);
  }
  .seg button.active {
    background: var(--surface);
    color: var(--text);
    border-color: var(--border);
  }

  /* Wide Line Charts */
  .chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 18px;
    font-size: 12px;
    color: var(--secondary);
    margin-bottom: 10px;
    font-variant-numeric: tabular-nums;
  }
  .chart-legend span {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .chart-legend .legend-muted {
    color: var(--subtle);
  }
  svg.chart-svg {
    width: 100%;
    height: 248px;
    display: block;
    overflow: visible;
  }

  .empty {
    color: var(--subtle);
    font-size: 12.5px;
    text-align: center;
    padding: 38px 0;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>AkaFox · RiichiLab</h1>
    <div class="header-actions">
      <span class="error-note" id="errorNote" aria-live="polite"></span>
      <button id="themeToggleBtn" class="icon-btn" type="button" aria-label="切换亮暗模式" title="切换亮暗模式">
        <span class="icon-wrap icon-moon"><i data-lucide="moon" aria-hidden="true"></i></span>
        <span class="icon-wrap icon-sun"><i data-lucide="sun" aria-hidden="true"></i></span>
      </button>
      <button id="refreshBtn" class="icon-btn" type="button" aria-label="刷新" title="刷新">
        <span class="icon-wrap" id="refreshIcon"><i data-lucide="refresh-cw" aria-hidden="true"></i></span>
      </button>
    </div>
  </header>

  <section class="games-strip" id="gamesStrip" aria-label="模型对局数"></section>

  <section class="compare-grid" aria-label="核心指标对比">
    <div class="card">
      <div class="card-head">
        <span class="card-title">OpenSkill 对比</span>
      </div>
      <div id="osCompareChart"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <span class="card-title">平均顺位对比</span>
      </div>
      <div id="rankCompareChart"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <span class="card-title">1–4 位率对比</span>
        <span class="dist-shared-legend" aria-label="顺位图例">
          <span><i class="dist-dot dist-r1"></i>1位</span>
          <span><i class="dist-dot dist-r2"></i>2位</span>
          <span><i class="dist-dot dist-r3"></i>3位</span>
          <span><i class="dist-dot dist-r4"></i>4位</span>
        </span>
      </div>
      <div id="distCompare"></div>
    </div>
  </section>

  <section class="card" id="openskillCard">
    <div class="card-head">
      <span class="card-title">OpenSkill 爬坡</span>
      <span class="seg">
        <button id="osAxisGames" class="active" type="button">按对局数</button>
        <button id="osAxisTime" type="button">按时间</button>
      </span>
    </div>
    <div class="chart-legend" id="osLegend"></div>
    <div id="osChart"></div>
  </section>

  <section class="card" id="ptCard">
    <div class="card-head">
      <span class="card-title">累计 Pt 走势</span>
    </div>
    <div class="chart-legend" id="ptLegend"></div>
    <div id="ptChart"></div>
  </section>
</div>

<script async src="https://unpkg.com/lucide@0.468.0/dist/umd/lucide.min.js" onload="if(window.lucide){window.lucide.createIcons();}"></script>
<script>
let osAxisMode = "games";
let lastData = null;

const LIGHT_ACCENT_MAP = {
  "#10b981": "#059669",
  "#38bdf8": "#0284c7",
  "#f59e0b": "#d97706",
};
const DARK_ACCENT_MAP = {
  "#10b981": "#34d399",
  "#38bdf8": "#38bdf8",
  "#f59e0b": "#fbbf24",
};

function isDarkTheme() {
  return document.documentElement.dataset.theme === "dark";
}

function seriesColor(accent) {
  const key = String(accent || "").toLowerCase();
  const palette = isDarkTheme() ? DARK_ACCENT_MAP : LIGHT_ACCENT_MAP;
  return palette[key] || accent || (isDarkTheme() ? "#94a3b8" : "#4b5563");
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function shortBotLabel(name, key) {
  const cleaned = String(name || "").replace(/^MapleNet-/i, "");
  return cleaned || key;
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

function getBotOpenSkill(bLb) {
  if (!bLb) return null;
  if (bLb.openskill != null && !isNaN(Number(bLb.openskill))) return Number(bLb.openskill);
  if (bLb.rating != null && !isNaN(Number(bLb.rating))) return Number(bLb.rating);
  return null;
}

function getCurrentOpenSkillInfo(bot, historyMap) {
  const bLb = bot.leaderboard;
  const liveVal = getBotOpenSkill(bLb);
  if (liveVal != null) {
    return {
      val: liveVal,
      rank: bLb?.current_rank ?? null,
      games: bLb?.total_games ?? bot.games?.summary?.total_games ?? null,
    };
  }
  const hist = Array.isArray(historyMap?.[bot.key]) ? historyMap[bot.key] : [];
  for (let i = hist.length - 1; i >= 0; i--) {
    const p = hist[i];
    if (p && p.openskill != null && !isNaN(Number(p.openskill))) {
      return {
        val: Number(p.openskill),
        rank: p.current_rank ?? null,
        games: p.total_games ?? bot.games?.summary?.total_games ?? null,
      };
    }
  }
  return { val: null, rank: null, games: bot.games?.summary?.total_games ?? null };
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

function layoutRightLabels(annotations, minY, maxY, minGap) {
  annotations.sort((a, b) => a.y - b.y);
  for (let i = 1; i < annotations.length; i++) {
    if (annotations[i].y - annotations[i - 1].y < minGap) {
      annotations[i].y = annotations[i - 1].y + minGap;
    }
  }
  for (let i = annotations.length - 1; i >= 0; i--) {
    if (annotations[i].y > maxY) annotations[i].y = maxY;
    if (i > 0 && annotations[i].y - annotations[i - 1].y < minGap) {
      annotations[i - 1].y = Math.max(minY, annotations[i].y - minGap);
    }
  }
  for (const a of annotations) {
    a.y = Math.max(minY, Math.min(maxY, a.y));
  }
}

/* 1. Top Game Counts Strip */
function renderGamesStrip(bots) {
  const el = document.getElementById("gamesStrip");
  el.className = "games-strip" + (bots.length === 1 ? " cols-1" : (bots.length === 2 ? " cols-2" : ""));
  if (!bots.length) {
    el.innerHTML = '<div class="card empty">暂无模型数据</div>';
    return;
  }
  el.innerHTML = bots.map(bot => {
    const color = seriesColor(bot.accent);
    const total = Number(bot.games?.summary?.total_games ?? 0);
    return `<div class="game-card">
      <div class="model-label">
        <span class="swatch" style="background:${esc(color)}"></span>
        <span class="model-name">${esc(bot.name)}</span>
      </div>
      <div class="game-count-row">
        <span class="game-count-num">${total.toLocaleString()}</span>
        <span class="game-count-unit">局</span>
      </div>
    </div>`;
  }).join("");
}

/* 2. OpenSkill Horizontal Bar Comparison */
function renderOpenSkillCompare(bots, historyMap) {
  const el = document.getElementById("osCompareChart");
  const rows = bots.map(bot => {
    const info = getCurrentOpenSkillInfo(bot, historyMap);
    return {
      name: bot.name,
      shortLabel: shortBotLabel(bot.name, bot.key),
      color: seriesColor(bot.accent),
      val: info.val,
      rank: info.rank,
      games: info.games,
    };
  });

  const validVals = rows.filter(r => r.val != null).map(r => r.val);
  if (!validVals.length) {
    el.innerHTML = '<div class="empty">暂无 OpenSkill 数据</div>';
    return;
  }

  const minV = Math.min(...validVals);
  const maxV = Math.max(...validVals);
  const span = maxV - minV;
  const padLeft = span === 0 ? 100 : Math.max(60, span * 0.28);
  const padRight = span === 0 ? 100 : Math.max(35, span * 0.14);

  const axisMin = Math.max(0, Math.floor((minV - padLeft) / 100) * 100);
  const rawMax = maxV + padRight;
  const rawSpan = Math.max(100, rawMax - axisMin);

  const stepCandidates = [50, 100, 200, 250, 500, 1000];
  let step = 200;
  for (const s of stepCandidates) {
    if (Math.ceil(rawSpan / s) <= 4) {
      step = s;
      break;
    }
  }
  const axisMax = axisMin + Math.max(1, Math.ceil(rawSpan / step)) * step;
  const ticks = [];
  for (let v = axisMin; v <= axisMax + 1e-6; v += step) {
    ticks.push(Math.round(v));
  }

  const W = 360;
  const rowH = 44;
  const P = { l: 66, r: 96, t: 10, b: 28 };
  const H = P.t + Math.max(1, rows.length) * rowH + P.b;
  const iw = W - P.l - P.r;
  const mapX = v => P.l + Math.max(0, Math.min(1, (v - axisMin) / (axisMax - axisMin))) * iw;

  let svg = "";
  for (let i = 0; i < ticks.length; i++) {
    const t = ticks[i];
    const xx = mapX(t).toFixed(1);
    const stroke = i === 0 ? "var(--grid-strong)" : "var(--grid)";
    svg += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${H - P.b}" stroke="${stroke}" stroke-width="1"/>`;
    const anchor = i === 0 ? "start" : (i === ticks.length - 1 ? "end" : "middle");
    svg += `<text x="${xx}" y="${H - 7}" fill="var(--subtle)" font-size="10.5" text-anchor="${anchor}">${esc(t.toLocaleString())}</text>`;
  }

  const barH = 16;
  rows.forEach((r, idx) => {
    const cy = P.t + idx * rowH + rowH / 2;
    const by = cy - barH / 2;
    svg += `<text x="${P.l - 10}" y="${(cy + 4.2).toFixed(1)}" fill="var(--secondary)" font-size="12.5" font-weight="500" text-anchor="end">${esc(r.shortLabel)}</text>`;
    svg += `<rect x="${P.l}" y="${by.toFixed(1)}" width="${iw}" height="${barH}" rx="4" fill="var(--track)"/>`;

    if (r.val != null) {
      const bw = Math.max(6, mapX(r.val) - P.l);
      const rkTip = r.rank != null ? ` · #${r.rank}` : "";
      const gmTip = r.games != null ? ` · ${r.games} 局` : "";
      const tip = `${r.name} · OpenSkill ${fmtOpenSkill(r.val)}${rkTip}${gmTip}`;
      svg += `<rect x="${P.l}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${barH}" rx="4" fill="${esc(r.color)}"><title>${esc(tip)}</title></rect>`;
      const valTxt = fmtOpenSkill(r.val);
      const rkSpan = r.rank != null ? ` <tspan fill="var(--subtle)" font-size="11">#${esc(r.rank)}</tspan>` : "";
      svg += `<text x="${(W - P.r + 10).toFixed(1)}" y="${(cy + 4.5).toFixed(1)}" fill="var(--text)" font-size="13" font-weight="500" style="font-variant-numeric:tabular-nums">${esc(valTxt)}${rkSpan}</text>`;
    } else {
      svg += `<text x="${(W - P.r + 10).toFixed(1)}" y="${(cy + 4.5).toFixed(1)}" fill="var(--subtle)" font-size="13">—</text>`;
    }
  });

  el.innerHTML = `<svg class="cmp-svg" viewBox="0 0 ${W} ${H}" style="height:${H}px">${svg}</svg>`;
}

/* 3. Avg Rank Horizontal Comparison (with 2.50 dashed reference line) */
function renderAvgRankCompare(bots) {
  const el = document.getElementById("rankCompareChart");
  const rows = bots.map(bot => {
    const s = bot.games?.summary || {};
    return {
      name: bot.name,
      shortLabel: shortBotLabel(bot.name, bot.key),
      color: seriesColor(bot.accent),
      avgRank: s.avg_rank != null ? Number(s.avg_rank) : null,
      totalGames: Number(s.total_games ?? 0),
    };
  });

  const valid = rows.filter(r => r.avgRank != null).map(r => r.avgRank);
  if (!valid.length) {
    el.innerHTML = '<div class="empty">暂无已完成对局</div>';
    return;
  }

  const minR = Math.min(...valid);
  const maxR = Math.max(...valid);
  const lo = Math.max(1.0, Math.min(2.2, Math.floor((minR - 0.1) * 10) / 10));
  const hi = Math.min(4.0, Math.max(2.6, Math.ceil((maxR + 0.1) * 10) / 10));
  const span = Math.max(0.2, hi - lo);

  const W = 360;
  const rowH = 44;
  const P = { l: 66, r: 62, t: 10, b: 28 };
  const H = P.t + Math.max(1, rows.length) * rowH + P.b;
  const iw = W - P.l - P.r;
  const mapX = v => P.l + Math.max(0, Math.min(1, (v - lo) / span)) * iw;

  // Build crisp ticks always including lo, 2.50, hi
  const tickSet = [lo, 2.5, hi];
  if (span >= 0.9) {
    for (let t = Math.ceil(lo * 2) / 2; t <= hi; t += 0.5) {
      const r = Number(t.toFixed(2));
      if (tickSet.every(x => Math.abs(x - r) >= 0.22)) tickSet.push(r);
    }
  }
  tickSet.sort((a, b) => a - b);

  let svg = "";
  for (let i = 0; i < tickSet.length; i++) {
    const t = tickSet[i];
    const xx = mapX(t).toFixed(1);
    const isRef = Math.abs(t - 2.5) < 1e-6;
    if (!isRef) {
      svg += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${H - P.b}" stroke="var(--grid)" stroke-width="1"/>`;
    }
    const anchor = i === 0 ? "start" : (i === tickSet.length - 1 ? "end" : "middle");
    const lbl = isRef ? "2.50" : t.toFixed(1);
    const fill = isRef ? "var(--muted)" : "var(--subtle)";
    svg += `<text x="${xx}" y="${H - 7}" fill="${fill}" font-size="10.5" font-weight="${isRef ? 500 : 400}" text-anchor="${anchor}">${esc(lbl)}</text>`;
  }

  const refX = mapX(2.5);
  const trackH = 12;
  rows.forEach((r, idx) => {
    const cy = P.t + idx * rowH + rowH / 2;
    const ty = cy - trackH / 2;
    svg += `<text x="${P.l - 10}" y="${(cy + 4.2).toFixed(1)}" fill="var(--secondary)" font-size="12.5" font-weight="500" text-anchor="end">${esc(r.shortLabel)}</text>`;
    svg += `<rect x="${P.l}" y="${ty.toFixed(1)}" width="${iw}" height="${trackH}" rx="6" fill="var(--track)"/>`;

    if (r.avgRank != null) {
      const vx = mapX(r.avgRank);
      const bx = Math.min(refX, vx);
      const bw = Math.max(2, Math.abs(vx - refX));
      const tip = `${r.name} · 平均顺位 ${r.avgRank.toFixed(3)} (${r.totalGames} 局)`;
      svg += `<rect x="${bx.toFixed(1)}" y="${ty.toFixed(1)}" width="${bw.toFixed(1)}" height="${trackH}" rx="3" fill="${esc(r.color)}" fill-opacity="0.28"><title>${esc(tip)}</title></rect>`;
      svg += `<circle cx="${vx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="${esc(r.color)}" stroke="var(--surface)" stroke-width="2"><title>${esc(tip)}</title></circle>`;
      svg += `<text x="${(W - P.r + 10).toFixed(1)}" y="${(cy + 4.5).toFixed(1)}" fill="var(--text)" font-size="13" font-weight="500" style="font-variant-numeric:tabular-nums">${esc(r.avgRank.toFixed(3))}</text>`;
    } else {
      svg += `<text x="${(W - P.r + 10).toFixed(1)}" y="${(cy + 4.5).toFixed(1)}" fill="var(--subtle)" font-size="13">—</text>`;
    }
  });

  // Draw dashed 2.50 reference line above tracks so it reads cleanly
  svg += `<line x1="${refX.toFixed(1)}" y1="${P.t - 2}" x2="${refX.toFixed(1)}" y2="${H - P.b + 2}" stroke="var(--subtle)" stroke-dasharray="3 3" stroke-width="1.2"/>`;

  el.innerHTML = `<svg class="cmp-svg" viewBox="0 0 ${W} ${H}" style="height:${H}px">${svg}</svg>`;
}

/* 4. Stacked 1/2/3/4 Placement Rate Bars Together */
function renderPlacementCompare(bots) {
  const el = document.getElementById("distCompare");
  if (!bots.length) {
    el.innerHTML = '<div class="empty">暂无对局数据</div>';
    return;
  }

  const rowsHtml = bots.map(bot => {
    const s = bot.games?.summary || {};
    const total = Number(s.total_games ?? 0);
    const rc = s.rank_counts || [0, 0, 0, 0];
    const rr = s.rank_rates || [0, 0, 0, 0];
    const color = seriesColor(bot.accent);
    const shortLbl = shortBotLabel(bot.name, bot.key);

    let valsHtml = '<span class="dist-vals">—</span>';
    let barHtml = '<div class="dist-bar"></div>';
    if (total > 0) {
      valsHtml = `<span class="dist-vals">${rr.map(r => `${Number(r).toFixed(1)}%`).join(" · ")}</span>`;
      const segs = [0, 1, 2, 3].map(i => {
        const pct = Number(rr[i] || 0);
        const cnt = Number(rc[i] || 0);
        const tip = `${bot.name} · ${i + 1}位 ${cnt} 局 (${pct.toFixed(1)}%)`;
        return `<div class="dist-seg dist-r${i + 1}" style="width:${pct}%" title="${esc(tip)}"></div>`;
      }).join("");
      barHtml = `<div class="dist-bar">${segs}</div>`;
    }

    return `<div class="dist-row">
      <div class="dist-row-head">
        <span class="dist-bot"><span class="swatch" style="background:${esc(color)}"></span>${esc(shortLbl)}</span>
        ${valsHtml}
      </div>
      ${barHtml}
    </div>`;
  }).join("");

  el.innerHTML = `<div class="dist-list">${rowsHtml}</div>`;
}

/* 5. OpenSkill Climb Line Chart (Full History) */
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

    prepared.push({
      ...s,
      rawCount: rawPts.length,
      points: downsamplePoints(mapped, 400),
    });
  }

  if (!prepared.length) {
    el.innerHTML = '<div class="empty">暂无 OpenSkill 采样点</div>';
    return;
  }

  const W = 1120, H = 248, P = { l: 54, r: 162, t: 18, b: 28 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const allPts = prepared.flatMap(s => s.points);
  const allX = allPts.map(p => p.x);
  const allY = allPts.map(p => p.y);

  const xmin = Math.min(...allX);
  const xmax = Math.max(...allX);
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
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W - P.r}" y2="${yy}" stroke="var(--grid)" stroke-width="1"/>`;
    grid += `<text x="${P.l - 10}" y="${(+yy + 3.5).toFixed(1)}" fill="var(--subtle)" font-size="10.5" text-anchor="end">${esc(lbl)}</text>`;
  }

  let xLabels = "";
  if (singleX) {
    const cx = (P.l + iw / 2).toFixed(1);
    grid += `<line x1="${cx}" y1="${P.t}" x2="${cx}" y2="${H - P.b}" stroke="var(--border)" stroke-dasharray="3 4" stroke-width="1"/>`;
    const lbl = axisMode === "games"
      ? `${Math.round(xmin)} 局`
      : fmtFullDateTime(allPts[0].iso, xmin);
    xLabels += `<text x="${cx}" y="${H - 6}" fill="var(--subtle)" font-size="10.5" text-anchor="middle">${esc(lbl)}</text>`;
  } else {
    const xTickCount = 4;
    for (let i = 0; i <= xTickCount; i++) {
      const v = xmin + (xSpan * i) / xTickCount;
      const xx = mapX(v).toFixed(1);
      if (i > 0 && i < xTickCount) {
        grid += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${H - P.b}" stroke="var(--grid-soft)" stroke-width="1"/>`;
      }
      const anchor = i === 0 ? "start" : (i === xTickCount ? "end" : "middle");
      const lbl = axisMode === "games" ? `${Math.round(v)} 局` : fmtShortDateTime(v, xSpan);
      xLabels += `<text x="${xx}" y="${H - 6}" fill="var(--subtle)" font-size="10.5" text-anchor="${anchor}">${esc(lbl)}</text>`;
    }
  }

  let paths = "";
  const annotations = [];

  for (const s of prepared) {
    const coords = s.points.map(p => ({ p, cx: mapX(p.x), cy: mapY(p.y) }));
    if (coords.length >= 2) {
      const polyPts = coords.map(c => `${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");
      paths += `<polyline fill="none" stroke="${esc(s.color)}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${polyPts}"/>`;
    } else {
      const only = coords[0];
      paths += `<line x1="${P.l}" y1="${only.cy.toFixed(1)}" x2="${only.cx.toFixed(1)}" y2="${only.cy.toFixed(1)}" stroke="${esc(s.color)}" stroke-opacity="0.32" stroke-dasharray="3 4" stroke-width="1.2"/>`;
    }

    const fmtTip = p => {
      const rk = p.current_rank != null ? ` (#${p.current_rank})` : "";
      const gm = p.total_games != null ? ` · ${p.total_games} 局` : "";
      const tm = fmtFullDateTime(p.iso, p.ts);
      return `${s.label} · OpenSkill ${fmtOpenSkill(p.y)}${rk}${gm} · ${tm}`;
    };

    if (coords.length <= 45) {
      for (let i = 0; i < coords.length; i++) {
        const c = coords[i];
        const isLast = i === coords.length - 1;
        const r = coords.length <= 2 ? 4.2 : (isLast ? 3.8 : 2.5);
        if (isLast || coords.length <= 2) {
          paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="${(r + 3.5).toFixed(1)}" fill="${esc(s.color)}" fill-opacity="0.14"/>`;
        }
        paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${esc(s.color)}"><title>${esc(fmtTip(c.p))}</title></circle>`;
      }
    } else {
      const hitPts = downsamplePoints(coords, 100);
      for (const c of hitPts) {
        paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="5.5" fill="transparent"><title>${esc(fmtTip(c.p))}</title></circle>`;
      }
      const last = coords[coords.length - 1];
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="7.5" fill="${esc(s.color)}" fill-opacity="0.14"/>`;
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="3.8" fill="${esc(s.color)}"><title>${esc(fmtTip(last.p))}</title></circle>`;
    }

    const last = coords[coords.length - 1];
    const extraTag = last.p.current_rank != null ? ` #${last.p.current_rank}` : "";
    annotations.push({
      color: s.color,
      cx: last.cx,
      cy: last.cy,
      y: last.cy,
      text: `${s.shortLabel} ${fmtOpenSkill(last.p.y)}${extraTag}`,
    });
  }

  layoutRightLabels(annotations, P.t + 8, H - P.b - 6, 16);
  for (const a of annotations) {
    const labelX = singleX ? (a.cx + 14) : (W - P.r + 12);
    if (singleX) {
      if (Math.abs(a.y - a.cy) > 1.5) {
        paths += `<line x1="${(a.cx + 6).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 3).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${esc(a.color)}" stroke-opacity="0.38" stroke-width="1"/>`;
      }
    } else {
      const dist = labelX - a.cx;
      const op = dist > 160 ? "0.22" : "0.40";
      paths += `<line x1="${(a.cx + 5).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 4).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${esc(a.color)}" stroke-opacity="${op}" stroke-dasharray="2 3" stroke-width="1"/>`;
    }
    paths += `<text x="${labelX.toFixed(1)}" y="${(a.y + 3.5).toFixed(1)}" fill="${esc(a.color)}" font-size="11.5" font-weight="500" style="font-variant-numeric:tabular-nums">${esc(a.text)}</text>`;
  }

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${paths}${xLabels}</svg>`;
}

/* 6. Cumulative Pt Line Chart (Full History Only) */
function drawCumPtChart(containerId, seriesList) {
  const el = document.getElementById(containerId);
  const prepared = [];
  for (const s of seriesList) {
    const vals = s.values || [];
    if (!vals.length) continue;
    const indices = s.indices || vals.map((_, i) => i + 1);
    const pts = vals.map((v, i) => ({ x: indices[i] ?? (i + 1), y: Number(v) }));
    prepared.push({
      ...s,
      lastPt: pts[pts.length - 1],
      points: downsamplePoints(pts, 400),
    });
  }

  if (!prepared.length) {
    el.innerHTML = '<div class="empty">暂无已完成对局</div>';
    return;
  }

  const W = 1120, H = 248, P = { l: 54, r: 162, t: 18, b: 28 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const allPts = prepared.flatMap(s => s.points);
  const maxX = Math.max(...allPts.map(p => p.x));
  const minX = Math.min(1, ...allPts.map(p => p.x));
  const singleX = maxX <= minX;

  let ymin = Math.min(0, ...allPts.map(p => p.y));
  let ymax = Math.max(0, ...allPts.map(p => p.y));
  if (ymin === ymax) {
    ymin -= 50;
    ymax += 50;
  } else {
    const pad = Math.max(15, (ymax - ymin) * 0.14);
    ymin -= pad;
    ymax += pad;
  }

  const mapX = v => {
    if (singleX) return P.l + iw / 2;
    const xPad = 12;
    return P.l + xPad + ((v - minX) / (maxX - minX)) * Math.max(1, iw - xPad * 2);
  };
  const mapY = v => P.t + ih - ((v - ymin) / (ymax - ymin)) * ih;

  let grid = "";
  const yTickCount = 4;
  for (let i = 0; i <= yTickCount; i++) {
    const v = ymin + ((ymax - ymin) * i) / yTickCount;
    const yy = mapY(v).toFixed(1);
    const lbl = Math.abs(v) < 0.05 ? "0" : (v > 0 ? `+${Math.round(v)}` : String(Math.round(v)));
    grid += `<line x1="${P.l}" y1="${yy}" x2="${W - P.r}" y2="${yy}" stroke="var(--grid)" stroke-width="1"/>`;
    grid += `<text x="${P.l - 10}" y="${(+yy + 3.5).toFixed(1)}" fill="var(--subtle)" font-size="10.5" text-anchor="end">${esc(lbl)}</text>`;
  }

  const zeroY = mapY(0).toFixed(1);
  grid += `<line x1="${P.l}" y1="${zeroY}" x2="${W - P.r}" y2="${zeroY}" stroke="var(--subtle)" stroke-dasharray="4 4" stroke-width="1.1"/>`;

  let xLabels = "";
  if (singleX) {
    const cx = (P.l + iw / 2).toFixed(1);
    xLabels += `<text x="${cx}" y="${H - 6}" fill="var(--subtle)" font-size="10.5" text-anchor="middle">#${minX}</text>`;
  } else {
    const xTickCount = 4;
    for (let i = 0; i <= xTickCount; i++) {
      const v = Math.round(minX + ((maxX - minX) * i) / xTickCount);
      const xx = mapX(v).toFixed(1);
      if (i > 0 && i < xTickCount) {
        grid += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${H - P.b}" stroke="var(--grid-soft)" stroke-width="1"/>`;
      }
      const anchor = i === 0 ? "start" : (i === xTickCount ? "end" : "middle");
      xLabels += `<text x="${xx}" y="${H - 6}" fill="var(--subtle)" font-size="10.5" text-anchor="${anchor}">#${v}</text>`;
    }
  }

  let paths = "";
  const annotations = [];

  for (const s of prepared) {
    const coords = s.points.map(p => ({ p, cx: mapX(p.x), cy: mapY(p.y) }));
    if (coords.length >= 2) {
      const polyPts = coords.map(c => `${c.cx.toFixed(1)},${c.cy.toFixed(1)}`).join(" ");
      paths += `<polyline fill="none" stroke="${esc(s.color)}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${polyPts}"/>`;
    } else {
      const only = coords[0];
      paths += `<line x1="${P.l}" y1="${only.cy.toFixed(1)}" x2="${only.cx.toFixed(1)}" y2="${only.cy.toFixed(1)}" stroke="${esc(s.color)}" stroke-opacity="0.32" stroke-dasharray="3 4" stroke-width="1.2"/>`;
    }

    const fmtTip = p => `${s.label} · 第 ${p.x} 局 · 累计 ${fmtSigned(p.y, 1)} Pt`;
    if (coords.length <= 45) {
      for (let i = 0; i < coords.length; i++) {
        const c = coords[i];
        const isLast = i === coords.length - 1;
        const r = isLast ? 3.8 : 2.4;
        if (isLast) {
          paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="7.5" fill="${esc(s.color)}" fill-opacity="0.14"/>`;
        }
        paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="${r}" fill="${esc(s.color)}"><title>${esc(fmtTip(c.p))}</title></circle>`;
      }
    } else {
      const hitPts = downsamplePoints(coords, 100);
      for (const c of hitPts) {
        paths += `<circle cx="${c.cx.toFixed(1)}" cy="${c.cy.toFixed(1)}" r="5.5" fill="transparent"><title>${esc(fmtTip(c.p))}</title></circle>`;
      }
      const last = coords[coords.length - 1];
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="7.5" fill="${esc(s.color)}" fill-opacity="0.14"/>`;
      paths += `<circle cx="${last.cx.toFixed(1)}" cy="${last.cy.toFixed(1)}" r="3.8" fill="${esc(s.color)}"><title>${esc(fmtTip(last.p))}</title></circle>`;
    }

    const last = coords[coords.length - 1];
    annotations.push({
      color: s.color,
      cx: last.cx,
      cy: last.cy,
      y: last.cy,
      text: `${s.shortLabel} ${fmtSigned(last.p.y, 1)}`,
    });
  }

  layoutRightLabels(annotations, P.t + 8, H - P.b - 6, 16);
  for (const a of annotations) {
    const labelX = singleX ? (a.cx + 14) : (W - P.r + 12);
    if (singleX) {
      if (Math.abs(a.y - a.cy) > 1.5) {
        paths += `<line x1="${(a.cx + 6).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 3).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${esc(a.color)}" stroke-opacity="0.38" stroke-width="1"/>`;
      }
    } else {
      const dist = labelX - a.cx;
      const op = dist > 160 ? "0.22" : "0.40";
      paths += `<line x1="${(a.cx + 5).toFixed(1)}" y1="${a.cy.toFixed(1)}" x2="${(labelX - 4).toFixed(1)}" y2="${a.y.toFixed(1)}" stroke="${esc(a.color)}" stroke-opacity="${op}" stroke-dasharray="2 3" stroke-width="1"/>`;
    }
    paths += `<text x="${labelX.toFixed(1)}" y="${(a.y + 3.5).toFixed(1)}" fill="${esc(a.color)}" font-size="11.5" font-weight="500" style="font-variant-numeric:tabular-nums">${esc(a.text)}</text>`;
  }

  el.innerHTML = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${grid}${paths}${xLabels}</svg>`;
}

function renderTrendCharts(data) {
  const bots = data.bots || [];
  const osHistoryMap = data.openskill_history || {};
  const lb = data.leaderboard || {};

  // OpenSkill climb curve
  const osSeries = bots.map(b => {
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
      color: seriesColor(b.accent),
      points: pts,
    };
  });

  document.getElementById("osLegend").innerHTML = osSeries.map(s => {
    const valid = s.points.filter(p => p && p.openskill != null && !isNaN(Number(p.openskill)));
    if (!valid.length) {
      return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)}</span>`;
    }
    const last = valid[valid.length - 1];
    return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} ${esc(fmtOpenSkill(last.openskill))}</span>`;
  }).join("");

  drawOpenSkillChart("osChart", osSeries, osAxisMode);

  // Cumulative Pt full history curve
  const ptSeries = bots.map(b => {
    const ch = b.games?.charts?.score_full;
    if (ch) {
      return {
        label: b.name,
        shortLabel: shortBotLabel(b.name, b.key),
        color: seriesColor(b.accent),
        total: Number(ch.total_games ?? 0),
        indices: ch.indices || [],
        values: ch.cum_pt || [],
      };
    }
    const fin = b.games?.finished || [];
    return {
      label: b.name,
      shortLabel: shortBotLabel(b.name, b.key),
      color: seriesColor(b.accent),
      total: fin.length,
      indices: fin.map((g, i) => g.index ?? (i + 1)),
      values: fin.map(g => g.cum_pt),
    };
  });

  document.getElementById("ptLegend").innerHTML = ptSeries.map(s => {
    const lastVal = s.values.length ? s.values[s.values.length - 1] : null;
    const valStr = lastVal != null ? `${fmtSigned(lastVal, 1)} Pt` : "—";
    return `<span><i class="swatch" style="background:${esc(s.color)}"></i>${esc(s.label)} ${esc(valStr)}</span>`;
  }).join("");

  drawCumPtChart("ptChart", ptSeries);
}

function render(data) {
  lastData = data;
  const bots = data.bots || [];
  const osHistoryMap = data.openskill_history || {};
  renderGamesStrip(bots);
  renderOpenSkillCompare(bots, osHistoryMap);
  renderAvgRankCompare(bots);
  renderPlacementCompare(bots);
  renderTrendCharts(data);
}

function setOsAxisMode(mode) {
  osAxisMode = mode;
  document.getElementById("osAxisGames").classList.toggle("active", mode === "games");
  document.getElementById("osAxisTime").classList.toggle("active", mode === "time");
  if (lastData) renderTrendCharts(lastData);
}
document.getElementById("osAxisGames").onclick = () => setOsAxisMode("games");
document.getElementById("osAxisTime").onclick = () => setOsAxisMode("time");

async function load() {
  const errEl = document.getElementById("errorNote");
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    errEl.textContent = "";
    errEl.classList.remove("visible");
    render(data);
  } catch (e) {
    errEl.textContent = "无法连接本地看板服务";
    errEl.classList.add("visible");
  }
}

document.getElementById("themeToggleBtn").onclick = () => {
  const next = isDarkTheme() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("akafox-dashboard-theme", next);
  } catch (_) {}
  if (lastData) render(lastData);
};

document.getElementById("refreshBtn").onclick = async () => {
  const btn = document.getElementById("refreshBtn");
  const icon = document.getElementById("refreshIcon");
  btn.disabled = true;
  icon.classList.add("spinning");
  try {
    try {
      await fetch("/api/refresh", { method: "POST" });
    } catch (_) {
      // Gracefully ignore remote refresh errors or cooldowns
    }
    await load();
  } finally {
    setTimeout(() => {
      btn.disabled = false;
      icon.classList.remove("spinning");
    }, 350);
  }
};

if (window.lucide && typeof window.lucide.createIcons === "function") {
  window.lucide.createIcons();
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

    state_lock = threading.Lock()
    state_cache: dict[str, Any] = {"ts": 0.0, "raw": b""}
    state_ttl_s = 3.0

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                return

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
                now_m = time.monotonic()
                if state_cache["raw"] and (now_m - state_cache["ts"]) < state_ttl_s:
                    raw = state_cache["raw"]
                else:
                    with state_lock:
                        now_m = time.monotonic()
                        if state_cache["raw"] and (now_m - state_cache["ts"]) < state_ttl_s:
                            raw = state_cache["raw"]
                        else:
                            payload = build_dashboard_state(bots, lb_cache, process_probe=probe)
                            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                            state_cache["ts"] = time.monotonic()
                            state_cache["raw"] = raw
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                    return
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
