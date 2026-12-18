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


def load_maplenet_checkpoint(
    ckpt_path: str | Path, device: str | torch.device = "cpu"
) -> MapleNet:
    """Loads a `MapleNet` actor from a training checkpoint (`*_actor.pt` or `ckpt_*.pt`)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = MapleNet(cfg)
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
        self.deterministic = deterministic
        self.temperature = temperature
        self.boltzmann_epsilon = boltzmann_epsilon

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        try:
            with (
                torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.enable_amp),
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


TileTransformerEngine = MapleNetEngine
