#!/usr/bin/env python3
"""Curated catalog and downloader for open-source Riichi Mahjong ONNX models.

The catalog is deliberately conservative: every entry must be a publicly
downloadable, non-LLM Riichi Mahjong policy with an open license and the
libriichi-compatible ONNX interface (observation + action mask -> 46 Q values).
Closed-source or pirated weights (for example NAGA or leaked Suphx exports) are
never listed or downloaded.

Usage:
    python scripts/fetch_open_models.py --list
    python scripts/fetch_open_models.py --download mortal3
    python scripts/fetch_open_models.py --download mortal4 --dest assets
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

#: Hosts that may serve curated public weights. Restricting downloads to these
#: hosts prevents a malformed catalog entry from pointing at an arbitrary URL.
ALLOWED_HOSTS = (
    "huggingface.co",
    "github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
)

#: Open-source license families accepted by the catalog validator.
OPEN_LICENSE_MARKERS = (
    "apache-2.0",
    "agpl-3.0",
    "gpl-3.0",
    "lgpl-3.0",
    "mit",
    "bsd-",
    "mpl-2.0",
    "cc-by",
)


@dataclass(frozen=True)
class OpenModelSpec:
    """Metadata for one publicly downloadable ONNX policy."""

    id: str
    name: str
    kind: str
    obs_version: int
    filename: str
    url: str
    sha256: str | None
    size_mb: float
    source: str
    license: str
    license_url: str
    target_dir: str
    notes: str = ""
    open_source: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sha256"] = self.sha256 or ""
        data["sha256_pinned"] = bool(self.sha256)
        return data


#: Primary curated catalog. IDs are stable CLI identifiers.
CATALOG: dict[str, OpenModelSpec] = {
    "mortal3": OpenModelSpec(
        id="mortal3",
        name="Mortal v3 (b40c192)",
        kind="mortal",
        obs_version=3,
        filename="mortal.onnx",
        url="https://huggingface.co/hhim8826/mortal3-b40c192/resolve/main/mortal.onnx",
        # Upstream does not publish a pinned digest for this file; the
        # downloader computes and reports it after download.
        sha256=None,
        size_mb=43.0,
        source="https://huggingface.co/hhim8826/mortal3-b40c192",
        license="AGPL-3.0-or-later (Mortal code; see model card)",
        license_url="https://github.com/Equim-chan/Mortal/blob/main/LICENSE",
        target_dir="mortal3",
        notes=(
            "Existing AkaFox benchmark baseline. ResNet 40x192, 11.3M params, "
            "libriichi obs v3 (934x34)."
        ),
    ),
    "mortal4": OpenModelSpec(
        id="mortal4",
        name="Mortal v4 S42 (ONNX)",
        kind="mortal",
        obs_version=4,
        filename="model.onnx",
        url="https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx",
        sha256="30381bf21389e2d25d3edf48fed11bf772336ef3daeee67d1bdae7fb9dd30cb4",
        size_mb=41.6,
        source="https://huggingface.co/xzhe121/Mortal-S42-onnx",
        license="Apache-2.0 (weights); AGPL-3.0-or-later (Mortal graph code)",
        license_url="https://huggingface.co/xzhe121/Mortal-S42-onnx",
        target_dir="mortal4",
        notes=(
            "ONNX export of haor/Mortal-S42, a Mortal v4 model. obs v4 "
            "(1012x34), 40x192 ResNet, outputs 46 Q values. Weights unchanged "
            "from the Apache-2.0 upstream release."
        ),
    ),
}

#: Convenience aliases accepted by `--download`.
ALIASES: dict[str, str] = {
    "mortal3-b40c192": "mortal3",
    "mortal3-b40c192-onnx": "mortal3",
    "mortal4-s42": "mortal4",
    "mortal4-s42-onnx": "mortal4",
    "mortal-s42": "mortal4",
    "mortal-s42-onnx": "mortal4",
    "s42": "mortal4",
}


def validate_entry(entry: OpenModelSpec) -> None:
    """Refuses entries that are not clearly public, open-source ONNX policies."""
    if not entry.open_source:
        raise ValueError(f"{entry.id}: refusing non-open-source model")
    if entry.kind not in ("mortal", "other"):
        raise ValueError(f"{entry.id}: unsupported ONNX model kind {entry.kind!r}")
    if entry.obs_version not in (1, 2, 3, 4):
        raise ValueError(f"{entry.id}: unsupported obs version {entry.obs_version!r}")
    parsed = urllib.parse.urlparse(entry.url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"{entry.id}: untrusted download URL {entry.url!r}")
    license_text = entry.license.lower()
    if not any(marker in license_text for marker in OPEN_LICENSE_MARKERS):
        raise ValueError(f"{entry.id}: license is not a recognized open license")
    if entry.sha256 is not None:
        digest = entry.sha256.lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"{entry.id}: invalid SHA-256 metadata")


def validate_catalog() -> None:
    for entry in CATALOG.values():
        validate_entry(entry)


def resolve_model_id(model_id: str) -> str:
    """Resolves a catalog id or alias; raises KeyError for unknown models."""
    normalized = model_id.strip().lower()
    if normalized in CATALOG:
        return normalized
    if normalized in ALIASES:
        return ALIASES[normalized]
    raise KeyError(model_id)


def get_model(model_id: str) -> OpenModelSpec:
    return CATALOG[resolve_model_id(model_id)]


def list_models() -> list[OpenModelSpec]:
    """Returns catalog entries in declaration order."""
    return list(CATALOG.values())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_listing(models: list[OpenModelSpec] | None = None) -> str:
    """Human-readable metadata listing used by `--list`."""
    entries = models if models is not None else list_models()
    lines = [
        "Curated open-source, non-LLM Riichi Mahjong ONNX models",
        "(libriichi-compatible observation + mask -> 46 Q values)",
        "",
    ]
    for entry in entries:
        sha = entry.sha256 or "unpinned (computed on download)"
        lines.extend(
            [
                f"[{entry.id}] {entry.name}",
                f"  kind: {entry.kind} | obs_version: {entry.obs_version} | size: ~{entry.size_mb:.1f} MB",
                f"  license: {entry.license}",
                f"  source: {entry.source}",
                f"  download: {entry.url}",
                f"  sha256: {sha}",
            ]
        )
        if entry.notes:
            lines.append(f"  notes: {entry.notes}")
        lines.append("")
    lines.append("Fetch with: python scripts/fetch_open_models.py --download <id>")
    return "\n".join(lines)


def download_model(
    model_id: str,
    dest: str | Path = "assets",
    *,
    force: bool = False,
    verify: bool = True,
) -> Path:
    """Downloads one curated ONNX model into `dest/<target_dir>/<filename>`."""
    entry = get_model(model_id)
    validate_entry(entry)

    dest_root = Path(dest)
    target_dir = dest_root / entry.target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / entry.filename

    if target.exists() and not force:
        if verify and entry.sha256:
            actual = _sha256_file(target)
            if actual.lower() != entry.sha256.lower():
                raise RuntimeError(
                    f"{target} exists but SHA-256 differs; pass --force to re-download"
                )
        print(f"already present: {target}")
        return target

    tmp = target.with_suffix(target.suffix + ".part")
    print(f"downloading {entry.name} (obs_version: {entry.obs_version}) from {entry.url}")
    request = urllib.request.Request(
        entry.url,
        headers={"User-Agent": "akafox-fetch-open-models/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if verify:
            actual = _sha256_file(tmp)
            if entry.sha256:
                if actual.lower() != entry.sha256.lower():
                    raise RuntimeError(
                        f"SHA-256 mismatch for {entry.id}: expected {entry.sha256}, got {actual}"
                    )
            else:
                print(
                    f"note: {entry.id} has no pinned SHA-256 upstream; "
                    f"downloaded digest is {actual}"
                )
        tmp.replace(target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    size_mb = target.stat().st_size / 1e6
    print(f"saved {target} ({size_mb:.1f} MB)")
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="List and download curated open-source Riichi Mahjong ONNX models."
    )
    parser.add_argument("--list", action="store_true", help="list the curated catalog")
    parser.add_argument(
        "--download",
        metavar="ID",
        help="download a curated model by id (for example: mortal3, mortal4)",
    )
    parser.add_argument(
        "--dest",
        default="assets",
        help="destination root for downloaded models (default: assets)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing file when downloading",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit catalog metadata as JSON (with --list)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_catalog()

    if args.list:
        if args.json:
            print(json.dumps([entry.to_dict() for entry in list_models()], indent=2))
        else:
            print(format_listing())
        return 0

    if args.download:
        try:
            target = download_model(args.download, args.dest, force=args.force)
        except KeyError:
            print(f"error: unknown model id: {args.download}", file=sys.stderr)
            return 1
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"registry will discover it under: {target}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
