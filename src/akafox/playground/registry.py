"""Model registry: discovery, lazy loading and an LRU engine cache."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import libriichi

from ..engines import MapleNetEngine, MortalOnnxEngine, load_maplenet_checkpoint
from ..features import OBS_VERSION

#: Checkpoint file names that hold a `MapleNet` actor. Everything else (e.g.
#: `grp.pt`) is deliberately ignored.
AKAFOX_NAME_PATTERNS = ("*_actor.pt", "ckpt_best.pt", "ckpt_latest.pt", "ppo_best.pt", "ppo_latest.pt")

#: Auxiliary ONNX artifacts (belief/value heads, reward predictors) live next to
#: the policy models but cannot play a seat.
ONNX_EXCLUDE_STEMS = ("grp", "tenpai", "belief", "value", "aux")

DEFAULT_ROOTS = ("runs", "assets")

#: Flagship AkaFox checkpoints shown in the Playground selector by default when
#: present (all other checkpoints remain loadable via `resolve()` or a custom
#: `runs/playground_models.json` manifest).
DEFAULT_AKAFOX_ALLOWLIST = (
    "bc_maplenet_full_4090/bc_best_actor.pt",
    "ppo_akafox_full_4090/iter_0100_actor.pt",
)
MANIFEST_FILENAME = "playground_models.json"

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


def _sniff_onnx_obs_version(path: Path) -> int:
    """Infers which libriichi observation version an ONNX model expects."""
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        shape = session.get_inputs()[0].shape
        channels = int(shape[1])
    except Exception:
        return 3

    for version in (OBS_VERSION, 3, 2, 1):
        try:
            if libriichi.consts.obs_shape(version)[0] == channels:
                return version
        except Exception:
            continue
    return 3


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
                if path.stem.lower() in ONNX_EXCLUDE_STEMS:
                    continue
                spec = self._make_mortal_spec(path)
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
            if spec.kind != "akafox" or mid in allowed_akafox_ids
        }

        with self._lock:
            self._all_specs = all_specs
            self._specs = visible_specs
            self._scanned = True
        return self.specs()

    def specs(self) -> list[ModelSpec]:
        if not self._scanned:
            return self.refresh()
        with self._lock:
            return sorted(self._specs.values(), key=lambda s: (s.kind, s.label))

    def resolve(self, model_id: str) -> ModelSpec:
        self.specs()
        norm = str(model_id).replace("\\", "/")
        with self._lock:
            spec = self._specs.get(norm) or self._all_specs.get(norm)
        if spec is None:
            path = Path(model_id)
            if path.is_file():
                spec = (
                    self._make_mortal_spec(path)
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
        return ModelSpec(
            model_id=str(path).replace("\\", "/"),
            label=path.stem,
            kind="mortal",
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
