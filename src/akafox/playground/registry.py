"""Model registry: discovery, lazy loading and an LRU engine cache."""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import libriichi

from ..engines import MapleNetEngine, MapleNetOnnxEngine, MortalOnnxEngine, load_maplenet_checkpoint
from ..features import OBS_VERSION

#: Checkpoint file names that hold a `MapleNet` actor. Everything else (e.g.
#: `grp.pt`) is deliberately ignored.
AKAFOX_NAME_PATTERNS = ("*_actor.pt", "ckpt_best.pt", "ckpt_latest.pt", "ppo_best.pt", "ppo_latest.pt")

#: Auxiliary ONNX artifacts (belief/value heads, reward predictors) live next to
#: the policy models but cannot play a seat.
ONNX_EXCLUDE_STEMS = ("grp", "tenpai", "belief", "value", "aux")
_ONNX_AUX_SUFFIXES = ("_grp", "_tenpai", "_belief", "_value", "_aux")

#: Path markers used to classify discovered ONNX policies.
_MORTAL_MARKERS = ("mortal",)
_AKAFOX_ONNX_MARKERS = ("akafox", "maplenet", "maple_net")

#: Public ONNX model kinds exposed to the playground.
MODEL_KINDS = ("akafox", "mortal", "heuristic", "other")

DEFAULT_ROOTS = ("runs", "assets")

#: Flagship AkaFox checkpoints shown in the Playground selector by default when
#: present (all other checkpoints remain loadable via `resolve()` or a custom
#: `runs/playground_models.json` manifest).
DEFAULT_AKAFOX_ALLOWLIST = (
    "maplenet_v2_elite_polish/maplenet_v2_best_actor.pt",
    "bc_maplenet_full_4090/bc_best_actor.pt",
    "ppo_akafox_full_4090/iter_0100_actor.pt",
)
MANIFEST_FILENAME = "playground_models.json"

#: Preferred ordering for AkaFox models in `specs()` so MapleNet v2 lite INT8
#: appears first as the recommended default lightweight flagship.
_AKAFOX_SORT_PRIORITY = (
    "akafox_maplenet_v2_small_int8",
    "maplenet_v2_best_actor.pt",
    "akafox_maplenet_6l_256_int8",
    "bc_best_actor.pt",
    "iter_0100_actor.pt",
)

#: Built-in tile-efficiency model; always available without a checkpoint.
HEURISTIC_MODEL_ID = "heuristic:tile-efficiency"
HEURISTIC_SPEC = None  # initialised below once ModelSpec exists


@dataclass(frozen=True)
class ModelSpec:
    """A loadable model, identified by its path relative to the project root."""

    model_id: str
    label: str
    kind: str
    path: str
    obs_version: int = 0
    size_mb: float = 0.0

    @property
    def is_akafox(self) -> bool:
        return self.kind == "akafox"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "label": self.label,
            "kind": self.kind,
            "obs_version": self.obs_version,
            "size_mb": round(self.size_mb, 1),
        }


HEURISTIC_SPEC = ModelSpec(
    model_id=HEURISTIC_MODEL_ID,
    label="牌效启发式",
    kind="heuristic",
    path="",
    obs_version=OBS_VERSION,
    size_mb=0.0,
)


def _infer_obs_version_from_path(path: Path) -> int:
    """Best-effort observation version from well-known model/directory names.

    Used when the ONNX graph cannot be opened (for example a truncated test
    fixture) or when its input shape is dynamic.
    """
    text = f"{path.parent.parent.name} {path.parent.name} {path.stem}".lower()
    if any(marker in text for marker in _AKAFOX_ONNX_MARKERS):
        return OBS_VERSION
    match = re.search(r"mortal[\s._-]*v?([1-4])", text)
    if match:
        return int(match.group(1))
    if "s42" in text:
        return 4
    if "b40c192" in text:
        return 3
    version_match = re.search(r"(?:^|[^a-z0-9])v([1-4])(?:[^0-9]|$)", text)
    if version_match:
        return int(version_match.group(1))
    return 3


def _read_sidecar_metadata(path: Path) -> dict[str, Any]:
    """Reads optional `model_meta.json` next to an ONNX file."""
    meta_path = path.parent / "model_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _sniff_onnx_obs_version(path: Path) -> int:
    """Infers which libriichi observation version an ONNX model expects."""
    meta = _read_sidecar_metadata(path)
    meta_version = meta.get("obs_version")
    if isinstance(meta_version, int) and 1 <= meta_version <= OBS_VERSION:
        return meta_version

    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        shape = session.get_inputs()[0].shape
        channels = shape[1] if len(shape) >= 2 else None
        if not isinstance(channels, int):
            channels = None
    except Exception:
        channels = None

    if channels is not None:
        for version in dict.fromkeys((OBS_VERSION, 4, 3, 2, 1)):
            try:
                if libriichi.consts.obs_shape(version)[0] == channels:
                    return version
            except Exception:
                continue
    return _infer_obs_version_from_path(path)


def _is_auxiliary_onnx(path: Path) -> bool:
    stem = path.stem.lower()
    return stem in ONNX_EXCLUDE_STEMS or stem.endswith(_ONNX_AUX_SUFFIXES)


def _classify_onnx(path: Path) -> str:
    """Classifies an ONNX policy as `mortal`, `akafox` or `other`."""
    meta = _read_sidecar_metadata(path)
    meta_kind = str(meta.get("kind", "")).lower()
    if meta_kind in ("mortal", "akafox", "other"):
        return meta_kind

    text = f"{path.parent.parent.name} {path.parent.name} {path.stem}".lower()
    if any(marker in text for marker in _AKAFOX_ONNX_MARKERS):
        return "akafox"
    if any(marker in text for marker in _MORTAL_MARKERS):
        return "mortal"
    return "other"


def _is_int8_onnx(path: Path) -> bool:
    """Returns True for quantized INT8 ONNX artifacts (CPU-only to avoid CUDA copy penalties)."""
    if "int8" in path.stem.lower() or "int8" in path.parent.name.lower():
        return True
    meta = _read_sidecar_metadata(path)
    quant = str(meta.get("quantization", "")).lower()
    return "int8" in quant


def _resolve_onnx_threads() -> int:
    """Reads optional `AKAFOX_ONNX_THREADS` (e.g. `2` for 2-vCPU deployments)."""
    raw = os.environ.get("AKAFOX_ONNX_THREADS", "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return 4


def _readable_onnx_label(path: Path, kind: str) -> str:
    meta = _read_sidecar_metadata(path)
    for key in ("label", "name"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    parent = path.parent.name
    stem = path.stem
    if kind == "mortal":
        combined = f"{parent} {stem}".lower()
        if "s42" in combined:
            return "Mortal v4 S42"
        match = re.search(r"mortal[\s._-]*v?([1-4])", combined)
        if match:
            suffix = " (b40c192)" if "b40c192" in combined else ""
            return f"Mortal v{match.group(1)}{suffix}"
        if stem.lower() == "mortal" or stem.lower().startswith("mortal"):
            if stem.lower() != "mortal":
                return stem
            return "Mortal"
        if parent and parent.lower() not in ("assets", "runs", "models", "onnx"):
            return f"Mortal ({parent})"
        return "Mortal"
    if kind == "akafox":
        base = stem.removesuffix("_actor")
        if parent and parent.lower() not in ("assets", "runs", "models", "onnx"):
            return f"{parent}/{base}"
        return base
    if stem.lower() in ("model", "policy", "network", "weights") and parent:
        return parent
    return stem


class ModelRegistry:
    """Discovers local checkpoints and keeps a bounded LRU of loaded engines."""

    def __init__(
        self,
        roots: Iterable[str | Path] = DEFAULT_ROOTS,
        device: str = "cpu",
        max_loaded: int = 6,
    ) -> None:
        self.roots = tuple(Path(r) for r in roots)
        self.device = device
        self.max_loaded = max_loaded

        self._lock = threading.RLock()
        self._specs: dict[str, ModelSpec] = {}
        self._all_specs: dict[str, ModelSpec] = {}
        self._engines: OrderedDict[str, Any] = OrderedDict()
        self._pinned: set[str] = set()
        self._scanned = False

    # ------------------------------------------------------------------ models

    def _load_manifest_allowlist(self) -> list[str] | None:
        for root in self.roots:
            manifest = root / MANIFEST_FILENAME
            if manifest.exists():
                try:
                    data = json.loads(manifest.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("akafox"), list):
                        return [str(x).replace("\\", "/") for x in data["akafox"]]
                    if isinstance(data, list):
                        return [str(x).replace("\\", "/") for x in data]
                except Exception:
                    pass
        return None

    def refresh(self) -> list[ModelSpec]:
        """Rescans the filesystem for models."""
        all_specs: dict[str, ModelSpec] = {HEURISTIC_SPEC.model_id: HEURISTIC_SPEC}
        for root in self.roots:
            if not root.exists():
                continue
            for pattern in AKAFOX_NAME_PATTERNS:
                for path in sorted(root.rglob(pattern)):
                    spec = self._make_akafox_spec(path)
                    all_specs[spec.model_id] = spec
            for path in sorted(root.rglob("*.onnx")):
                if _is_auxiliary_onnx(path):
                    continue
                spec = self._make_onnx_spec(path)
                all_specs[spec.model_id] = spec

        allowlist = self._load_manifest_allowlist()
        if allowlist is None:
            akafox_all = [s for s in all_specs.values() if s.kind == "akafox"]
            flagships = [
                s
                for s in akafox_all
                if any(s.model_id.endswith(suffix) for suffix in DEFAULT_AKAFOX_ALLOWLIST)
            ]
            # If the repository runs under default roots where flagships exist, hide
            # intermediate/proto checkpoints; otherwise (e.g. isolated test dirs) keep all.
            allowed_akafox_ids = (
                {s.model_id for s in flagships}
                if flagships
                else {s.model_id for s in akafox_all}
            )
        else:
            allowed_akafox_ids = {
                s.model_id
                for s in all_specs.values()
                if s.kind == "akafox"
                and any(s.model_id.endswith(suffix) or s.model_id == suffix for suffix in allowlist)
            }

        visible_specs: dict[str, ModelSpec] = {
            mid: spec
            for mid, spec in all_specs.items()
            if spec.kind != "akafox"
            or mid in allowed_akafox_ids
            or spec.path.lower().endswith(".onnx")
        }

        with self._lock:
            self._all_specs = all_specs
            self._specs = visible_specs
            self._scanned = True
        return self.specs()

    @staticmethod
    def _spec_sort_key(spec: ModelSpec) -> tuple[str, int, str]:
        if spec.kind == "akafox":
            lower = spec.model_id.lower()
            for rank, marker in enumerate(_AKAFOX_SORT_PRIORITY):
                if marker in lower:
                    return (spec.kind, rank, spec.label)
            return (spec.kind, len(_AKAFOX_SORT_PRIORITY), spec.label)
        return (spec.kind, 0, spec.label)

    def specs(self) -> list[ModelSpec]:
        if not self._scanned:
            return self.refresh()
        with self._lock:
            return sorted(self._specs.values(), key=self._spec_sort_key)

    def resolve(self, model_id: str) -> ModelSpec:
        self.specs()
        norm = str(model_id).replace("\\", "/")
        with self._lock:
            spec = self._specs.get(norm) or self._all_specs.get(norm)
        if spec is None:
            path = Path(model_id)
            if path.is_file():
                spec = (
                    self._make_onnx_spec(path)
                    if path.suffix.lower() == ".onnx"
                    else self._make_akafox_spec(path)
                )
                with self._lock:
                    self._all_specs[spec.model_id] = spec
            else:
                raise KeyError(f"unknown model id: {model_id}")
        return spec

    def _make_akafox_spec(self, path: Path) -> ModelSpec:
        return ModelSpec(
            model_id=str(path).replace("\\", "/"),
            label=f"{path.parent.name}/{path.stem.removesuffix('_actor')}",
            kind="akafox",
            path=str(path),
            obs_version=OBS_VERSION,
            size_mb=path.stat().st_size / 1e6,
        )

    def _make_mortal_spec(self, path: Path) -> ModelSpec:
        """Backward-compatible alias for ONNX discovery."""
        return self._make_onnx_spec(path)

    def _make_onnx_spec(self, path: Path) -> ModelSpec:
        kind = _classify_onnx(path)
        return ModelSpec(
            model_id=str(path).replace("\\", "/"),
            label=_readable_onnx_label(path, kind),
            kind=kind,
            path=str(path),
            # Resolved once here so the UI shows the real observation version.
            obs_version=_sniff_onnx_obs_version(path),
            size_mb=path.stat().st_size / 1e6,
        )

    # ----------------------------------------------------------------- engines

    def obs_version(self, spec: ModelSpec) -> int:
        """Observation version of a spec, sniffing ONNX inputs on first use."""
        if spec.obs_version > 0:
            return spec.obs_version
        version = _sniff_onnx_obs_version(Path(spec.path))
        with self._lock:
            self._specs[spec.model_id] = ModelSpec(
                model_id=spec.model_id,
                label=spec.label,
                kind=spec.kind,
                path=spec.path,
                obs_version=version,
                size_mb=spec.size_mb,
            )
        return version

    def load(self, model_id: str) -> Any:
        """Returns the engine for `model_id`, loading and caching it if needed."""
        with self._lock:
            engine = self._engines.get(model_id)
            if engine is not None:
                self._engines.move_to_end(model_id)
                return engine

            spec = self.resolve(model_id)
            engine = self._build(spec)
            self._engines[model_id] = engine
            self._evict_locked()
            return engine

    def _build(self, spec: ModelSpec):
        if spec.kind == "heuristic":
            from .heuristic import HeuristicEngine

            return HeuristicEngine(spec.label)
        if spec.is_akafox:
            if spec.path.lower().endswith(".onnx"):
                is_int8 = _is_int8_onnx(Path(spec.path))
                return MapleNetOnnxEngine(
                    spec.path,
                    name=spec.label,
                    version=self.obs_version(spec),
                    device="cpu" if is_int8 else self.device,
                    providers=["CPUExecutionProvider"] if is_int8 else None,
                    deterministic=True,
                    intra_op_num_threads=_resolve_onnx_threads(),
                )
            model = load_maplenet_checkpoint(spec.path, self.device)
            return MapleNetEngine(
                model,
                name=spec.label,
                device=self.device,
                deterministic=True,
            )
        return MortalOnnxEngine(
            spec.path,
            name=spec.label,
            version=self.obs_version(spec),
        )

    def _evict_locked(self) -> None:
        while len(self._engines) > self.max_loaded:
            for candidate in self._engines:
                if candidate not in self._pinned:
                    self._engines.pop(candidate)
                    break
            else:
                # Everything is pinned; keep the cache as is.
                return

    def pin(self, model_id: str) -> None:
        with self._lock:
            self._pinned.add(model_id)

    def unpin(self, model_id: str) -> None:
        with self._lock:
            self._pinned.discard(model_id)

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._engines)
