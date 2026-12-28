"""Integration and parity tests for MapleNet ONNX export, engine, advisor, and replay analysis.

Runs standalone (`PYTHONPATH=src python tests/test_maplenet_onnx.py`) like the other test modules.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import libriichi
import numpy as np
import torch

from akafox.engines import MapleNetEngine, MapleNetOnnxEngine, load_maplenet_checkpoint
from akafox.features import ACTION_SPACE, NUM_TILES, OBS_CHANNELS, OBS_VERSION
from akafox.model import MapleNet, ModelConfig
from akafox.model_v2 import MapleNetV2, MapleNetV2Config
from akafox.playground.advisor import Advisor
from akafox.playground.registry import ModelRegistry
from akafox.playground.replay_analysis import eval_batch
from akafox.playground.session import GameSession, SeatConfig

BC_CKPT = Path("runs/bc_maplenet_full_4090/bc_best_actor.pt")
BC_ONNX_FP32 = Path("quantized/bc_best/bc_best_maplenet_fp32.onnx")
BC_ONNX_FP16 = Path("quantized/bc_best/bc_best_maplenet_fp16.onnx")
BC_ONNX_INT8_DYN = Path("quantized/bc_best/bc_best_maplenet_int8_dyn.onnx")
BC_ONNX_INT8_KH = Path("quantized/bc_best/bc_best_maplenet_int8_dyn_keepheads.onnx")


def _export_tiny_onnx(out_dir: Path) -> tuple[MapleNet, Path]:
    from scripts.export_maplenet_onnx import export_fp32

    cfg = ModelConfig.from_preset("tiny")
    model = MapleNet(cfg).eval()
    onnx_path = out_dir / "tiny_maplenet_fp32.onnx"
    export_fp32(model, onnx_path, opset=17)
    return model, onnx_path


def test_tiny_onnx_engine_parity_and_dynamic_batch() -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    with tempfile.TemporaryDirectory() as tmp:
        model, onnx_path = _export_tiny_onnx(Path(tmp))
        pt_eng = MapleNetEngine(model, name="pt_tiny", device="cpu", deterministic=True)
        ox_eng = MapleNetOnnxEngine(onnx_path, name="ox_tiny", device="cpu", deterministic=True)

        assert ox_eng.has_belief is True
        assert ox_eng.has_value is True
        assert ox_eng.version == OBS_VERSION

        rng = np.random.default_rng(7)
        for bs in (1, 4, 9):
            obs = [rng.standard_normal((OBS_CHANNELS, NUM_TILES)).astype(np.float32) for _ in range(bs)]
            masks = []
            for _ in range(bs):
                m = np.zeros(ACTION_SPACE, dtype=bool)
                m[rng.choice(ACTION_SPACE, size=8, replace=False)] = True
                masks.append(m)

            pt_out = pt_eng.predict_batch(obs, masks, return_belief=True, return_value=True)
            ox_out = ox_eng.predict_batch(obs, masks, return_belief=True, return_value=True)

            assert np.max(np.abs(pt_out["logits"] - ox_out["logits"])) < 1e-4
            assert np.max(np.abs(pt_out["tenpai_logits"] - ox_out["tenpai_logits"])) < 1e-4
            assert np.max(np.abs(pt_out["waits_logits"] - ox_out["waits_logits"])) < 1e-4
            assert np.max(np.abs(pt_out["value"] - ox_out["value"])) < 1e-4

            pt_act, _, _, pt_greedy = pt_eng.react_batch(obs, masks, None)
            ox_act, _, _, ox_greedy = ox_eng.react_batch(obs, masks, None)
            assert pt_act == ox_act
            assert pt_greedy == ox_greedy == [True] * bs

        # Non-deterministic sampling smoke test
        ox_stoch = MapleNetOnnxEngine(
            onnx_path, name="ox_stoch", device="cpu", deterministic=False, temperature=1.0, boltzmann_epsilon=0.5
        )
        obs1 = [rng.standard_normal((OBS_CHANNELS, NUM_TILES)).astype(np.float32)]
        mask1 = [np.zeros(ACTION_SPACE, dtype=bool)]
        mask1[0][[0, 5, 10]] = True
        act, _, _, _ = ox_stoch.react_batch(obs1, mask1, None)
        assert act[0] in (0, 5, 10)


def test_flagship_onnx_playground_advisor_and_replay_analysis() -> None:
    if not (BC_CKPT.is_file() and BC_ONNX_FP32.is_file() and BC_ONNX_INT8_DYN.is_file()):
        print("Skipping flagship ONNX test (artifacts not present)")
        return

    registry = ModelRegistry(roots=("runs", "assets"), max_loaded=6)
    spec_fp32 = registry.resolve(str(BC_ONNX_FP32))
    spec_int8 = registry.resolve(str(BC_ONNX_INT8_DYN))
    assert spec_fp32.is_akafox and spec_fp32.obs_version == OBS_VERSION
    assert spec_int8.is_akafox and spec_int8.obs_version == OBS_VERSION

    eng_fp32 = registry.load(str(BC_ONNX_FP32))
    eng_int8 = registry.load(str(BC_ONNX_INT8_DYN))
    assert isinstance(eng_fp32, MapleNetOnnxEngine)
    assert isinstance(eng_int8, MapleNetOnnxEngine)
    assert eng_fp32.has_belief and eng_int8.has_belief

    advisor = Advisor(registry)
    session = GameSession(
        "onnx-advisor-test",
        [SeatConfig(kind="human"), *[SeatConfig(kind="tsumogiri") for _ in range(3)]],
        registry,
        human_seat=0,
        seed=(1001, 7),
        length=4,
        advisor_models=[str(BC_CKPT), str(BC_ONNX_FP32), str(BC_ONNX_INT8_DYN)],
    )
    evals = advisor.evaluate(
        session.table, 0, [str(BC_CKPT), str(BC_ONNX_FP32), str(BC_ONNX_INT8_DYN)]
    )
    pt_eval, fp32_eval, int8_eval = evals

    for ev in evals:
        assert ev.is_akafox is True
        assert ev.belief is not None
        assert len(ev.belief["tenpai"]) == 3
        assert len(ev.belief["waits"]) == 3 and len(ev.belief["waits"][0]) == 34
        assert all(0.0 <= p <= 1.0 for p in ev.belief["tenpai"])

    # PyTorch vs ONNX FP32 must match identically on policy & belief
    assert pt_eval.argmax == fp32_eval.argmax
    assert np.max(np.abs(np.array(pt_eval.probs) - np.array(fp32_eval.probs))) < 1e-3
    assert np.max(np.abs(np.array(pt_eval.belief["tenpai"]) - np.array(fp32_eval.belief["tenpai"]))) < 1e-3

    # Live belief endpoint works on ONNX engine
    live_belief = advisor.evaluate_belief(session.table, 0, str(BC_ONNX_INT8_DYN))
    assert live_belief is not None and len(live_belief["tenpai"]) == 3

    # Replay analysis batch helper works on MapleNetOnnxEngine
    state = session.table.player_state(0)
    obs, mask = state.encode_obs(OBS_VERSION, False)
    batch_res = eval_batch(eng_int8, spec_int8, [(obs, mask, None), (obs, mask, None)])
    assert len(batch_res) == 2
    for probs, belief in batch_res:
        assert probs.shape == (ACTION_SPACE,)
        assert belief is not None and len(belief["tenpai"]) == 3


def test_tiny_maplenet_v2_onnx_parity_and_int8() -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from scripts.export_maplenet_onnx import (
        _prepare_for_quantization,
        export_fp32,
        quantize_int8_dynamic,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cfg = MapleNetV2Config.from_preset("tiny")
        model = MapleNetV2(cfg).eval()
        fp32_path = tmp_dir / "tiny_maplenet_v2_fp32.onnx"
        prep_path = tmp_dir / "tiny_maplenet_v2_prep.onnx"
        int8_path = tmp_dir / "tiny_maplenet_v2_int8_kh.onnx"
        export_fp32(model, fp32_path, opset=17)
        _prepare_for_quantization(fp32_path, prep_path)
        excluded = quantize_int8_dynamic(prep_path, int8_path, keep_heads_fp32=True)
        assert len(excluded) >= 20, f"Expected v2 head nodes to be excluded, got {len(excluded)}"

        pt_eng = MapleNetEngine(model, name="pt_v2_tiny", device="cpu", deterministic=True)
        ox_fp32 = MapleNetOnnxEngine(fp32_path, name="ox_v2_fp32", device="cpu", deterministic=True)
        ox_int8 = MapleNetOnnxEngine(int8_path, name="ox_v2_int8", device="cpu", deterministic=True)

        assert ox_fp32.input_names == ["obs"]
        assert ox_fp32.output_names == ["policy_logits", "tenpai_logits", "waits_logits", "value"]
        assert ox_fp32.has_belief is True and ox_fp32.has_value is True
        assert ox_int8.has_belief is True and ox_int8.has_value is True

        rng = np.random.default_rng(11)
        for bs in (1, 4):
            obs = [rng.standard_normal((OBS_CHANNELS, NUM_TILES)).astype(np.float32) for _ in range(bs)]
            masks = []
            for _ in range(bs):
                m = np.zeros(ACTION_SPACE, dtype=bool)
                m[rng.choice(ACTION_SPACE, size=8, replace=False)] = True
                masks.append(m)

            pt_out = pt_eng.predict_batch(obs, masks, return_belief=True, return_value=True)
            ox_out = ox_fp32.predict_batch(obs, masks, return_belief=True, return_value=True)
            assert np.max(np.abs(pt_out["logits"] - ox_out["logits"])) < 1e-4
            assert np.max(np.abs(pt_out["tenpai_logits"] - ox_out["tenpai_logits"])) < 1e-4
            assert np.max(np.abs(pt_out["waits_logits"] - ox_out["waits_logits"])) < 1e-4
            assert np.max(np.abs(pt_out["value"] - ox_out["value"])) < 1e-4

            pt_act, _, _, _ = pt_eng.react_batch(obs, masks, None)
            ox_act, _, _, _ = ox_fp32.react_batch(obs, masks, None)
            assert pt_act == ox_act

            # INT8 engine executes cleanly and always selects a legal action
            i8_act, _, _, i8_greedy = ox_int8.react_batch(obs, masks, None)
            assert len(i8_act) == bs and i8_greedy == [True] * bs
            for b in range(bs):
                assert bool(masks[b][i8_act[b]]) is True


if __name__ == "__main__":
    test_tiny_onnx_engine_parity_and_dynamic_batch()
    test_tiny_maplenet_v2_onnx_parity_and_int8()
    test_flagship_onnx_playground_advisor_and_replay_analysis()
    print("ALL_MAPLENET_ONNX_TESTS_PASSED")
