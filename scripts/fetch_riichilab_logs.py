#!/usr/bin/env python3
"""Download CC BY 4.0 daily MJAI archives and full leaderboard ratings from RiichiLab (riichi.dev).

License notice:
  Archives indexed by `https://logs.riichi.dev/archives/mjai/v1/latest.json`
  (games ending on or after 2026-12-13 UTC) are published under CC BY 4.0.
  Credit RiichiLab (riichi.dev) when sharing logs or derivative models/datasets.

Usage:
  python scripts/fetch_riichilab_logs.py --out-dir data/riichilab_raw --proxy http://127.0.0.1:7890
  python scripts/fetch_riichilab_logs.py --out-dir data/riichilab_raw --days 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

CC_BY_4_0_CUTOFF_DATE = "2026-12-13"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LATEST_INDEX_URL = "https://logs.riichi.dev/archives/mjai/v1/latest.json"
ARCHIVE_BASE_URL = "https://logs.riichi.dev/"
LEADERBOARD_API = "https://api.riichi.dev/api/v1/leaderboard?activity=all&limit=100&offset={offset}"
USER_AGENT = "AkaFox-MapleNet-v2-Fetcher/0.2 (respectful batch download)"

ATTRIBUTION_TEXT = """Data Source Attribution (CC BY 4.0)
===================================
Daily ranked MJAI archives downloaded from RiichiLab (https://riichi.dev/games/downloads).
Games concluded on or after 2026-12-13 00:00 UTC are licensed under:
  Creative Commons Attribution 4.0 International (CC BY 4.0)
  https://creativecommons.org/licenses/by/4.0/

Do NOT commit raw archives to Git. Credit RiichiLab (riichi.dev) in derivative
datasets, reports, and public model releases.
"""


def _build_opener(proxy: str | None) -> urllib.request.OpenerDirector:
    handlers: list[Any] = []
    p = proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if p:
        handlers.append(urllib.request.ProxyHandler({"http": p, "https": p}))
    return urllib.request.build_opener(*handlers)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_leaderboard(opener: urllib.request.OpenerDirector, out_path: Path) -> list[dict[str, Any]]:
    all_bots: dict[int, dict[str, Any]] = {}
    for offset in range(0, 2000, 100):
        url = LEADERBOARD_API.format(offset=offset)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with opener.open(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("data", [])
        if not rows:
            break
        added = 0
        for row in rows:
            bid = int(row["bot_id"])
            if bid not in all_bots:
                all_bots[bid] = row
                added += 1
        if len(rows) < 100 or added == 0:
            break
    bots = sorted(all_bots.values(), key=lambda x: int(x.get("current_rank") or 999999))
    out_path.write_text(json.dumps(bots, ensure_ascii=False, indent=2), encoding="utf-8")
    return bots


def filter_cc_by_4_0_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strictly keep only entries with ISO date >= CC_BY_4_0_CUTOFF_DATE."""
    kept: list[dict[str, Any]] = []
    rejected: list[str] = []
    for entry in entries:
        date_str = str(entry.get("date", "")).strip()
        if not _ISO_DATE_RE.match(date_str) or date_str < CC_BY_4_0_CUTOFF_DATE:
            rejected.append(date_str or "<missing>")
            continue
        kept.append(entry)
    if rejected:
        print(
            f"[COMPLIANCE WARN] Rejected {len(rejected)} non-CC-BY-4.0 archive entries "
            f"(< {CC_BY_4_0_CUTOFF_DATE}): {rejected}",
            flush=True,
        )
    assert all(str(e["date"]) >= CC_BY_4_0_CUTOFF_DATE for e in kept), (
        f"Found non-CC-BY-4.0 entry before {CC_BY_4_0_CUTOFF_DATE}"
    )
    return kept


def download_file(
    opener: urllib.request.OpenerDirector,
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    if expected_sha256:
        actual = _sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch for {dest.name}: got {actual}, expected {expected_sha256}")
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch CC BY 4.0 RiichiLab daily archives & leaderboard")
    ap.add_argument("--out-dir", default="data/riichilab_raw")
    ap.add_argument("--proxy", default="", help="Optional HTTP/HTTPS proxy (e.g. http://127.0.0.1:7890)")
    ap.add_argument("--days", type=int, default=0, help="Download only the N most recent days (0 = all CC BY 4.0 days)")
    ap.add_argument("--dates", nargs="*", default=None, help="Explicit YYYY-MM-DD dates to download")
    ap.add_argument("--skip-leaderboard", action="store_true")
    ap.add_argument("--verify-existing", action="store_true", help="Re-check SHA256 of already-downloaded ZIPs")
    ap.add_argument("--sleep", type=float, default=0.5, help="Polite delay between ZIP downloads (seconds)")
    args = ap.parse_args()

    if args.dates:
        bad_dates = [
            d for d in args.dates if not _ISO_DATE_RE.match(d) or d < CC_BY_4_0_CUTOFF_DATE
        ]
        if bad_dates:
            raise ValueError(
                f"Compliance violation: requested dates before CC BY 4.0 cutoff "
                f"{CC_BY_4_0_CUTOFF_DATE}: {bad_dates}"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ATTRIBUTION_CC_BY_4.0.txt").write_text(ATTRIBUTION_TEXT, encoding="utf-8")

    opener = _build_opener(args.proxy or None)

    if not args.skip_leaderboard:
        t0 = time.perf_counter()
        bots = fetch_leaderboard(opener, out_dir / "leaderboard_full.json")
        print(f"[LB] Saved {len(bots)} bots to {out_dir / 'leaderboard_full.json'} ({time.perf_counter()-t0:.1f}s)", flush=True)

    req = urllib.request.Request(LATEST_INDEX_URL, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=20) as resp:
        index_data = json.loads(resp.read().decode("utf-8"))
    (out_dir / "latest.json").write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")

    entries: list[dict[str, Any]] = filter_cc_by_4_0_entries(list(index_data.get("dates", [])))
    if args.dates:
        wanted = set(args.dates)
        entries = [e for e in entries if e["date"] in wanted]
    elif args.days > 0:
        entries = entries[: args.days]

    total_4p = sum(int(e.get("games_4p", 0)) for e in entries)
    total_mb = sum(int(e.get("bytes", 0)) for e in entries) / (1024 * 1024)
    print(f"[INDEX] Selected {len(entries)} CC BY 4.0 daily ZIPs ({total_4p:,} 4P games, {total_mb:.1f} MB)", flush=True)

    for idx, entry in enumerate(entries, start=1):
        date_str = str(entry["date"])
        assert date_str >= CC_BY_4_0_CUTOFF_DATE, (
            f"Refusing to download non-CC-BY-4.0 archive date={date_str} (< {CC_BY_4_0_CUTOFF_DATE})"
        )
        sha = str(entry.get("sha256", ""))
        rel_path = str(entry["path"])
        url = ARCHIVE_BASE_URL + rel_path.lstrip("/")
        dest = out_dir / f"{date_str}.zip"

        if dest.exists():
            if not args.verify_existing or not sha or _sha256_file(dest).lower() == sha.lower():
                print(f"[{idx}/{len(entries)}] SKIP {dest.name} (already exists, {dest.stat().st_size/1e6:.1f} MB)", flush=True)
                continue
            print(f"[{idx}/{len(entries)}] RE-DOWNLOAD {dest.name} (checksum mismatch)", flush=True)

        t0 = time.perf_counter()
        download_file(opener, url, dest, expected_sha256=sha or None)
        dt = time.perf_counter() - t0
        mb = dest.stat().st_size / (1024 * 1024)
        print(
            f"[{idx}/{len(entries)}] OK {dest.name} ({mb:.1f} MB, {entry.get('games_4p', 0):,} 4P games, {dt:.1f}s)",
            flush=True,
        )
        if idx < len(entries) and args.sleep > 0:
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()
