"""Inference engines compatible with libriichi.arena.OneVsThree."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import torch
from torch.distributions import Categorical

from .features import OBS_VERSION
from .model import MapleNet, ModelConfig
from .model_v2 import MapleNetV2, MapleNetV2Config


def load_maplenet_checkpoint(
    ckpt_path: str | Path, device: str | torch.device = "cpu"
) -> MapleNet | MapleNetV2:
    """Loads a `MapleNet` (v1) or `MapleNetV2` actor from a training checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "maplenet_v1")
    if arch == "maplenet_v2" or "stage1_layers" in (ckpt.get("model_config") or {}):
        cfg = MapleNetV2Config(**ckpt["model_config"])
        model: MapleNet | MapleNetV2 = MapleNetV2(cfg)
    else:
        cfg_v1 = ModelConfig(**ckpt["model_config"])
        model = MapleNet(cfg_v1)
    model.load_state_dict(ckpt.get("actor", ckpt.get("model")))
    return model.to(device).eval()


class MortalOnnxEngine:
    """Wraps a Mortal ONNX model (e.g., mortal3-b40c192/mortal.onnx) for libriichi Arena."""

    def __init__(
        self,
        onnx_path: str | Path,
        name: str = "mortal_v3",
        version: int | None = None,
        providers: Sequence[str] | None = None,
        enable_quick_eval: bool = True,
        enable_rule_based_agari_guard: bool = True,
        intra_op_num_threads: int = 4,
    ):
        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = False
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard

        opts = ort.SessionOptions()
        if intra_op_num_threads > 0:
            opts.intra_op_num_threads = intra_op_num_threads
        if providers is None:
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=list(providers))
        inputs = self.session.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.output_names = [o.name for o in self.session.get_outputs()]
        if version is None:
            channels = inputs[0].shape[1] if inputs and len(inputs[0].shape) >= 2 else None
            if channels == 1012:
                version = 4
            elif channels == 934:
                version = 3
            elif channels == 862:
                version = 2
            elif channels == 676:
                version = 1
            else:
                version = 3
        self.version = int(version)

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        try:
            obs_np = np.stack(obs, axis=0).astype(np.float32, copy=False)
            masks_np = np.stack(masks, axis=0).astype(bool, copy=False)
            q_out = self.session.run(
                self.output_names,
                {self.input_names[0]: obs_np, self.input_names[1]: masks_np},
            )[0]
            q_masked = np.where(masks_np, q_out, -1e9)
            actions = np.argmax(q_masked, axis=-1).astype(np.int64)
            is_greedy = [True] * obs_np.shape[0]
            return actions.tolist(), q_masked.tolist(), masks_np.tolist(), is_greedy
        except Exception as exc:
            raise RuntimeError(f"MortalOnnxEngine failed: {exc}\n{traceback.format_exc()}") from exc


class MapleNetEngine:
    """Wraps our PyTorch MapleNet model for libriichi Arena and self-play."""

    def __init__(
        self,
        model: MapleNet,
        name: str = "akafox",
        version: int = OBS_VERSION,
        device: torch.device | str = "cpu",
        enable_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        enable_quick_eval: bool = True,
        enable_rule_based_agari_guard: bool = True,
        deterministic: bool = True,
        temperature: float = 1.0,
        boltzmann_epsilon: float = 0.0,
    ):
        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = False
        self.version = version
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard

        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.enable_amp = enable_amp and self.device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.deterministic = deterministic
        self.temperature = temperature
        self.boltzmann_epsilon = boltzmann_epsilon
        self.has_belief = True
        self.has_value = True

    def predict_batch(
        self,
        obs: Sequence[np.ndarray],
        masks: Sequence[np.ndarray] | None = None,
        return_belief: bool = True,
        return_value: bool = False,
    ) -> dict[str, np.ndarray]:
        """Runs forward pass and returns NumPy arrays for policy (and optional belief/value)."""
        with (
            torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.enable_amp),
            torch.inference_mode(),
        ):
            obs_t = torch.from_numpy(np.stack(obs, axis=0)).to(device=self.device, dtype=torch.float32)
            masks_t = (
                torch.from_numpy(np.stack(masks, axis=0)).to(device=self.device, dtype=torch.bool)
                if masks is not None
                else None
            )
            out = self.model(obs_t, masks_t, return_belief=return_belief, return_value=return_value)
            res: dict[str, np.ndarray] = {
                "logits": out["logits"].float().cpu().numpy(),
            }
            if return_belief and "tenpai_logits" in out and "waits_logits" in out:
                res["tenpai_logits"] = out["tenpai_logits"].float().cpu().numpy()
                res["waits_logits"] = out["waits_logits"].float().cpu().numpy()
            if return_belief and "opp_progress" in out and "opp_threat" in out:
                res["opp_progress"] = out["opp_progress"].float().cpu().numpy()
                res["opp_threat"] = out["opp_threat"].float().cpu().numpy()
            if "stance_probs" in out:
                res["stance_probs"] = out["stance_probs"].float().cpu().numpy()
            if return_value and "value" in out:
                res["value"] = out["value"].float().cpu().numpy()
            return res

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        try:
            with (
                torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                obs_t = torch.from_numpy(np.stack(obs, axis=0)).to(device=self.device, dtype=torch.float32)
                masks_t = torch.from_numpy(np.stack(masks, axis=0)).to(device=self.device, dtype=torch.bool)
                out = self.model(obs_t, masks_t, return_belief=False, return_value=False)
                logits = out["logits"].float()

                batch_size = obs_t.shape[0]
                if self.deterministic:
                    actions = logits.argmax(dim=-1)
                    is_greedy = torch.ones(batch_size, dtype=torch.bool, device=self.device)
                else:
                    scaled = (logits / max(self.temperature, 1e-4)).masked_fill(~masks_t, -1e9)
                    sampled = Categorical(logits=scaled).sample()
                    if self.boltzmann_epsilon > 0.0:
                        is_greedy = torch.bernoulli(
                            torch.full((batch_size,), 1.0 - self.boltzmann_epsilon, device=self.device)
                        ).bool()
                        actions = torch.where(is_greedy, logits.argmax(dim=-1), sampled)
                    else:
                        is_greedy = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                        actions = sampled

                return (
                    actions.cpu().tolist(),
                    logits.cpu().tolist(),
                    masks_t.cpu().tolist(),
                    is_greedy.cpu().tolist(),
                )
        except Exception as exc:
            raise RuntimeError(f"MapleNetEngine failed: {exc}\n{traceback.format_exc()}") from exc


def _resolve_ort_providers(
    device: str | torch.device = "auto",
    providers: Sequence[str] | None = None,
) -> list[str]:
    if providers is not None:
        return list(providers)
    avail = ort.get_available_providers()
    dev = str(device).lower()
    if dev == "cpu":
        return ["CPUExecutionProvider"]
    if dev.startswith("cuda") or dev == "auto":
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class MapleNetOnnxEngine:
    """Wraps an exported MapleNet ONNX model (FP32 / FP16 / INT8) with full Belief support.

    Matches `MapleNetEngine`'s `react_batch` and `predict_batch` interfaces so it can
    drop into libriichi Arena, Playground Advisor, and Replay Analysis seamlessly.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        name: str = "akafox_onnx",
        version: int = OBS_VERSION,
        device: str | torch.device = "auto",
        providers: Sequence[str] | None = None,
        enable_quick_eval: bool = True,
        enable_rule_based_agari_guard: bool = True,
        deterministic: bool = True,
        temperature: float = 1.0,
        boltzmann_epsilon: float = 0.0,
        intra_op_num_threads: int = 4,
    ):
        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = False
        self.version = int(version)
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard
        self.deterministic = deterministic
        self.temperature = temperature
        self.boltzmann_epsilon = boltzmann_epsilon
        self.onnx_path = str(onnx_path)

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads > 0:
            opts.intra_op_num_threads = intra_op_num_threads

        resolved_providers = _resolve_ort_providers(device=device, providers=providers)
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=resolved_providers,
        )
        self.active_providers = list(self.session.get_providers())
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

        if "policy_logits" in self.output_names:
            self._policy_output = "policy_logits"
        elif "logits" in self.output_names:
            self._policy_output = "logits"
        else:
            self._policy_output = self.output_names[0]

        self.has_belief = (
            "tenpai_logits" in self.output_names and "waits_logits" in self.output_names
        )
        self.has_value = "value" in self.output_names
        self._expects_mask_input = len(self.input_names) >= 2

    def predict_batch(
        self,
        obs: Sequence[np.ndarray],
        masks: Sequence[np.ndarray] | None = None,
        return_belief: bool = True,
        return_value: bool = False,
    ) -> dict[str, np.ndarray]:
        """Runs ONNX inference requesting only the needed output heads."""
        obs_np = np.stack(obs, axis=0).astype(np.float32, copy=False)
        masks_np = (
            np.stack(masks, axis=0).astype(bool, copy=False)
            if masks is not None
            else None
        )

        feed: dict[str, np.ndarray] = {self.input_names[0]: obs_np}
        if self._expects_mask_input:
            if masks_np is not None:
                feed[self.input_names[1]] = masks_np
            else:
                feed[self.input_names[1]] = np.ones((obs_np.shape[0], 46), dtype=bool)

        requested = [self._policy_output]
        want_belief = return_belief and self.has_belief
        want_value = return_value and self.has_value
        if want_belief:
            requested.extend(["tenpai_logits", "waits_logits"])
        if want_value:
            requested.append("value")

        raw = self.session.run(requested, feed)
        by_name = dict(zip(requested, raw, strict=True))

        logits = np.asarray(by_name[self._policy_output], dtype=np.float32)
        if masks_np is not None:
            logits = np.where(masks_np, logits, -1e9).astype(np.float32, copy=False)

        res: dict[str, np.ndarray] = {"logits": logits}
        if want_belief:
            res["tenpai_logits"] = np.asarray(by_name["tenpai_logits"], dtype=np.float32)
            res["waits_logits"] = np.asarray(by_name["waits_logits"], dtype=np.float32)
        if want_value:
            res["value"] = np.asarray(by_name["value"], dtype=np.float32)
        return res

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        try:
            masks_np = np.stack(masks, axis=0).astype(bool, copy=False)
            out = self.predict_batch(obs, masks_np, return_belief=False, return_value=False)
            logits = out["logits"]
            batch_size = logits.shape[0]
            greedy_actions = np.argmax(logits, axis=-1).astype(np.int64)

            if self.deterministic:
                actions = greedy_actions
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
                sampled = np.argmax(cdf >= u, axis=-1).astype(np.int64)
                if self.boltzmann_epsilon > 0.0:
                    is_greedy = np.random.random(batch_size) < (1.0 - self.boltzmann_epsilon)
                    actions = np.where(is_greedy, greedy_actions, sampled)
                else:
                    is_greedy = np.zeros(batch_size, dtype=bool)
                    actions = sampled

            return (
                actions.tolist(),
                logits.tolist(),
                masks_np.tolist(),
                is_greedy.tolist(),
            )
        except Exception as exc:
            raise RuntimeError(f"MapleNetOnnxEngine failed: {exc}\n{traceback.format_exc()}") from exc


TileTransformerEngine = MapleNetEngine
