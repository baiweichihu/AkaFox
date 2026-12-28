#!/usr/bin/env python3
"""Export MapleNet checkpoints to ONNX (FP32 / FP16 / INT8) with full numerical verification.

Preserves all four heads:
  - policy_logits: (B, 46) float32 (unmasked; apply legal mask in MapleNetOnnxEngine)
  - tenpai_logits: (B, 3) float32
  - waits_logits : (B, 3, 34) float32
  - value        : (B,) float32

Examples:
    PYTHONPATH=src python scripts/export_maplenet_onnx.py \
        --ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
        --out-dir quantized/bc_best \
        --prefix bc_best_maplenet
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers import float16 as ort_float16

from akafox.dataset import ShardedDecisionDataset, discover_shards
from akafox.engines import load_maplenet_checkpoint
from akafox.features import NUM_TILES
from akafox.model import MapleNet
from akafox.model_v2 import MapleNetV2

DEFAULT_VARIANTS = ("fp32", "fp16", "int8_dyn", "int8_dyn_keepheads", "int8_static")
INT4_VARIANTS = ("int4_rtn_b128", "int4_rtn_b32", "int4_hqq_b32", "int4_hqq_b32_all")
ALL_VARIANTS = DEFAULT_VARIANTS + INT4_VARIANTS

# Node name prefixes belonging to final prediction heads (v1 & v2 policy / belief / stance / value).
HEAD_NODE_MARKERS = (
    "/discard_head/",
    "/aka_head/",
    "/global_action_head/",
    "/opp_ctx_proj/",
    "/tenpai_head/",
    "/waits_opp_proj/",
    "/waits_tile_proj/",
    "/value_head/",
    # MapleNetV2 hierarchical belief / stance / multi-path policy heads
    "/opp_progress_head/",
    "/opp_threat_head/",
    "/tile_risk_inject/",
    "/global_risk_inject/",
    "/opp_risk_inject/",
    "/stance_head/",
    "/stance_to_global/",
    "/stance_to_tile/",
    "/offense_discard_head/",
    "/pivot_discard_head/",
    "/defense_discard_head/",
)
STEM_NODE_MARKERS = ("/stem/",)

# Ops kept in FP32 during FP16 conversion to keep 10-layer Transformer numerically stable.
FP16_OP_BLOCK_LIST = [
    "LayerNormalization",
    "Softmax",
    "ReduceMean",
    "Pow",
    "Sqrt",
]


class MapleNetOnnxExportWrapper(nn.Module):
    """Export wrapper exposing all 4 MapleNet outputs with ONNX/quant-friendly ops.

    Replaces `torch.einsum("bod,btd->bot", o_proj, t_proj)` with mathematically
    identical `torch.matmul(o_proj, t_proj.transpose(-1, -2))` and outputs raw
    unmasked `policy_logits` so FP16 graphs never underflow on `-1e9` masking.
    """

    def __init__(self, model: MapleNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_global, h_tiles = self.model.encode(obs)
        bsz = obs.shape[0]

        g_exp = h_global.unsqueeze(1).expand(-1, NUM_TILES, -1)
        tile_feat = torch.cat([h_tiles, g_exp], dim=-1)
        discard_logits = self.model.discard_head(tile_feat).squeeze(-1)

        aka_tiles = h_tiles[:, self.model.aka_idx, :]
        aka_feat = torch.cat([aka_tiles, h_global.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
        aka_logits = (
            discard_logits[:, self.model.aka_idx]
            + self.model.aka_head(aka_feat).squeeze(-1)
        )

        pooled = torch.cat(
            [h_global, h_tiles.mean(dim=1), h_tiles.max(dim=1).values], dim=-1
        )
        other_logits = self.model.global_action_head(pooled)
        policy_logits = torch.cat([discard_logits, aka_logits, other_logits], dim=-1).float()

        opp_q = self.model.opp_queries.expand(bsz, -1, -1)
        opp_ctx = self.model.opp_ctx_proj(
            torch.cat([opp_q, h_global.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
        )
        tenpai_logits = self.model.tenpai_head(opp_ctx).squeeze(-1).float()

        o_proj = self.model.waits_opp_proj(opp_ctx)
        t_proj = self.model.waits_tile_proj(h_tiles)
        waits_logits = (
            torch.matmul(o_proj, t_proj.transpose(-1, -2))
            / math.sqrt(float(self.model.cfg.d_model))
        ).float()

        v_feat = torch.cat([h_global, h_tiles.mean(dim=1)], dim=-1)
        value = self.model.value_head(v_feat).squeeze(-1).float()

        return policy_logits, tenpai_logits, waits_logits, value


class MapleNetV2OnnxExportWrapper(nn.Module):
    """Export wrapper for MapleNetV2 matching v1's exact 4-output ONNX contract.

    Replaces `torch.einsum("bod,btd->bot", o_proj, t_proj)` with mathematically
    identical `torch.matmul(o_proj, t_proj.transpose(-1, -2))` and outputs raw
    unmasked `policy_logits` so FP16 graphs never underflow on `-1e9` masking.
    Optionally appends `(opp_progress, opp_threat, stance_probs)` when `include_v2_heads=True`.
    """

    def __init__(self, model: MapleNetV2, include_v2_heads: bool = False) -> None:
        super().__init__()
        self.model = model
        self.include_v2_heads = bool(include_v2_heads)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        m = self.model
        x = m.stem(obs)  # (B, 38, d)

        # ---- Stage 1: Opponent & Board Perception ----
        for blk in m.blocks_stage1:
            x = blk(x)
        s1 = m.norm_stage1(x)
        h_g1 = s1[:, 0, :]
        h_opp1 = s1[:, 1:4, :]
        h_t1 = s1[:, 4:, :]

        opp_ctx = m.opp_ctx_proj(
            torch.cat([h_opp1, h_g1.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
        )
        tenpai_logits = m.tenpai_head(opp_ctx).squeeze(-1)
        opp_progress_logits = m.opp_progress_head(opp_ctx).squeeze(-1)
        opp_threat_logits = m.opp_threat_head(opp_ctx).squeeze(-1)

        o_proj = m.waits_opp_proj(opp_ctx)
        t_proj = m.waits_tile_proj(h_t1)
        waits_logits = torch.matmul(o_proj, t_proj.transpose(-1, -2)) / math.sqrt(float(m.cfg.d_model))

        p_tenpai = torch.sigmoid(tenpai_logits)
        opp_progress = torch.sigmoid(opp_progress_logits)
        opp_threat = torch.sigmoid(opp_threat_logits)
        p_wait = torch.sigmoid(waits_logits)

        deal_in = p_tenpai.unsqueeze(-1) * p_wait
        d0, d1, d2 = deal_in[:, 0, :], deal_in[:, 1, :], deal_in[:, 2, :]
        any_deal_in = 1.0 - (1.0 - d0) * (1.0 - d1) * (1.0 - d2)
        weighted_threat_tile = (deal_in * opp_threat.unsqueeze(-1)).sum(dim=1)
        max_wait_tile = p_wait.max(dim=1).values

        tile_risk_feats = torch.stack(
            [d0, d1, d2, any_deal_in, weighted_threat_tile, max_wait_tile],
            dim=-1,
        )
        global_risk_feats = torch.cat(
            [
                p_tenpai,
                opp_progress,
                opp_threat,
                opp_threat.max(dim=-1, keepdim=True).values,
                p_tenpai.sum(dim=-1, keepdim=True) / 3.0,
            ],
            dim=-1,
        )
        opp_self_feats = torch.stack(
            [p_tenpai, opp_progress, opp_threat, p_wait.max(dim=-1).values],
            dim=-1,
        )

        x_g = x[:, 0:1, :] + torch.tanh(m.belief_global_gate) * m.global_risk_inject(global_risk_feats).unsqueeze(1)
        x_o = x[:, 1:4, :] + torch.tanh(m.belief_opp_gate) * m.opp_risk_inject(opp_self_feats)
        x_t = x[:, 4:, :] + torch.tanh(m.belief_tile_gate) * m.tile_risk_inject(tile_risk_feats)
        x = torch.cat([x_g, x_o, x_t], dim=1)

        # ---- Stage 2: Strategic Stance ----
        for blk in m.blocks_stage2:
            x = blk(x)
        s2 = m.norm_stage2(x)
        h_g2 = s2[:, 0, :]
        h_opp2 = s2[:, 1:4, :]
        h_t2 = s2[:, 4:, :]

        stance_in = torch.cat([h_g2, h_opp2.mean(dim=1), h_t2.mean(dim=1), global_risk_feats], dim=-1)
        stance_logits = m.stance_head(stance_in)
        stance_probs = F.softmax(stance_logits, dim=-1)

        s_gate = torch.tanh(m.stance_gate)
        x_g2 = x[:, 0:1, :] + s_gate * m.stance_to_global(stance_probs).unsqueeze(1)
        x_t2 = x[:, 4:, :] + s_gate * m.stance_to_tile(stance_probs).unsqueeze(1)
        x = torch.cat([x_g2, x[:, 1:4, :], x_t2], dim=1)

        # ---- Stage 3: Tactical Decision Layer ----
        for blk in m.blocks_stage3:
            x = blk(x)
        s3 = m.final_norm(x)
        h_g3 = s3[:, 0, :]
        h_opp3 = s3[:, 1:4, :]
        h_t3 = s3[:, 4:, :]

        g3_exp = h_g3.unsqueeze(1).expand(-1, NUM_TILES, -1)
        tile_feat_off = torch.cat([h_t3, g3_exp], dim=-1)
        tile_feat_def = torch.cat([h_t3, g3_exp, tile_risk_feats], dim=-1)

        off_logits = m.offense_discard_head(tile_feat_off).squeeze(-1)
        piv_logits = m.pivot_discard_head(tile_feat_def).squeeze(-1)
        def_logits = m.defense_discard_head(tile_feat_def).squeeze(-1)

        w_push = stance_probs[:, 0:1]
        w_pivot = stance_probs[:, 1:2]
        w_fold = stance_probs[:, 2:3]
        discard_logits = w_push * off_logits + w_pivot * piv_logits + w_fold * def_logits

        aka_tiles = h_t3[:, m.aka_idx, :]
        aka_risk = tile_risk_feats[:, m.aka_idx, :]
        aka_feat = torch.cat(
            [aka_tiles, h_g3.unsqueeze(1).expand(-1, 3, -1), aka_risk],
            dim=-1,
        )
        aka_logits = discard_logits[:, m.aka_idx] + m.aka_head(aka_feat).squeeze(-1)

        pooled = torch.cat(
            [
                h_g3,
                h_t3.mean(dim=1),
                h_t3.max(dim=1).values,
                h_opp3.mean(dim=1),
                stance_probs,
                global_risk_feats,
            ],
            dim=-1,
        )
        other_logits = m.global_action_head(pooled)
        policy_logits = torch.cat([discard_logits, aka_logits, other_logits], dim=-1).float()

        v_feat = torch.cat([h_g3, h_t3.mean(dim=1), global_risk_feats], dim=-1)
        value = m.value_head(v_feat).squeeze(-1).float()

        if self.include_v2_heads:
            return (
                policy_logits,
                tenpai_logits.float(),
                waits_logits.float(),
                value,
                opp_progress.float(),
                opp_threat.float(),
                stance_probs.float(),
            )
        return policy_logits, tenpai_logits.float(), waits_logits.float(), value


class ObsCalibrationReader(CalibrationDataReader):
    """Feeds real mahjong observation batches to ORT static PTQ calibrator."""

    def __init__(self, obs_array: np.ndarray, batch_size: int = 16, input_name: str = "obs") -> None:
        self._obs = obs_array.astype(np.float32, copy=False)
        self._batch_size = max(1, int(batch_size))
        self._input_name = input_name
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= self._obs.shape[0]:
            return None
        batch = self._obs[self._idx : self._idx + self._batch_size]
        self._idx += self._batch_size
        return {self._input_name: batch}

    def rewind(self) -> None:
        self._idx = 0


def _load_real_samples(
    data_dir: Path, split: str, max_samples: int, seed: int = 42
) -> dict[str, np.ndarray] | None:
    shards = discover_shards(data_dir, split)
    if not shards:
        return None
    ds = ShardedDecisionDataset(shards, load_oracle=False)
    total = len(ds)
    if total == 0:
        return None
    n = min(max_samples, total)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(total, size=n, replace=False)) if n < total else np.arange(total)
    obs_list, mask_list, tenpai_list, waits_list = [], [], [], []
    for idx in indices:
        item = ds[int(idx)]
        obs_list.append(item["obs"].numpy().astype(np.float32))
        mask_list.append(item["mask"].numpy().astype(bool))
        tenpai_list.append(item["tenpai"].numpy().astype(np.float32))
        waits_list.append(item["waits"].numpy().astype(np.float32))
    return {
        "obs": np.stack(obs_list, axis=0),
        "masks": np.stack(mask_list, axis=0),
        "tenpai": np.stack(tenpai_list, axis=0),
        "waits": np.stack(waits_list, axis=0),
    }


def _make_synthetic_samples(obs_channels: int, num_samples: int, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((num_samples, obs_channels, NUM_TILES)).astype(np.float32) * 0.25
    masks = np.zeros((num_samples, 46), dtype=bool)
    for i in range(num_samples):
        k = int(rng.integers(2, 15))
        masks[i, rng.choice(46, size=k, replace=False)] = True
    return {"obs": obs, "masks": masks}


def _find_head_matmul_nodes(onnx_path: Path, include_stem: bool = False) -> list[str]:
    model = onnx.load(str(onnx_path))
    markers = HEAD_NODE_MARKERS + (STEM_NODE_MARKERS if include_stem else ())
    excluded: list[str] = []
    for node in model.graph.node:
        if node.op_type in ("MatMul", "Gemm") and any(marker in node.name for marker in markers):
            excluded.append(node.name)
            if node.op_type == "Gemm":
                # ORT dynamic quantizer converts Gemm -> MatMul (`<name>_MatMul`) before checking exclusions
                excluded.append(f"{node.name}_MatMul")
    return excluded


def _find_non_const_matmul_nodes(onnx_path: Path) -> list[str]:
    """Returns MatMul nodes whose second input is NOT a constant initializer (e.g. Q@K^T, probs@V)."""
    model = onnx.load(str(onnx_path))
    initializers = {init.name for init in model.graph.initializer}
    const_outputs = {
        out
        for node in model.graph.node
        if node.op_type == "Constant"
        for out in node.output
    }
    const_names = initializers | const_outputs
    non_const = []
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2:
            if node.input[1] not in const_names:
                non_const.append(node.name)
    return non_const


def export_fp32(
    model: MapleNet | MapleNetV2,
    out_path: Path,
    opset: int = 17,
    include_v2_heads: bool = False,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_v2 = isinstance(model, MapleNetV2)
    extra_heads = bool(is_v2 and include_v2_heads)
    wrapper: nn.Module = (
        MapleNetV2OnnxExportWrapper(model, include_v2_heads=extra_heads).eval()
        if is_v2
        else MapleNetOnnxExportWrapper(model).eval()
    )
    output_names = ["policy_logits", "tenpai_logits", "waits_logits", "value"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "obs": {0: "batch"},
        "policy_logits": {0: "batch"},
        "tenpai_logits": {0: "batch"},
        "waits_logits": {0: "batch"},
        "value": {0: "batch"},
    }
    if extra_heads:
        output_names.extend(["opp_progress", "opp_threat", "stance_probs"])
        dynamic_axes["opp_progress"] = {0: "batch"}
        dynamic_axes["opp_threat"] = {0: "batch"}
        dynamic_axes["stance_probs"] = {0: "batch"}

    dummy = torch.zeros(2, model.cfg.obs_channels, NUM_TILES, dtype=torch.float32)
    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out_path),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=["obs"],
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)


def _dedup_and_topo_sort_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Deduplicates identical Cast nodes and topologically sorts graph nodes.

    Works around two known quirks in `onnxruntime.transformers.float16`:
    (1) duplicate Cast nodes with identical input/output names when a tensor feeds
    multiple FP32-blocked consumers, and (2) appended input Cast nodes.
    """
    graph = model.graph
    nodes: list[onnx.NodeProto] = []
    seen_outputs: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for node in graph.node:
        sig = (node.op_type, tuple(node.input), tuple(node.output))
        if node.op_type == "Cast" and sig in seen_outputs:
            continue
        if node.op_type == "Cast":
            seen_outputs.add(sig)
        nodes.append(node)

    producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = idx

    in_degree = [0] * len(nodes)
    dependents: list[list[int]] = [[] for _ in range(len(nodes))]
    for idx, node in enumerate(nodes):
        seen_parents: set[int] = set()
        for inp in node.input:
            if inp in producer and producer[inp] != idx:
                p = producer[inp]
                if p not in seen_parents:
                    seen_parents.add(p)
                    in_degree[idx] += 1
                    dependents[p].append(idx)

    ready = [i for i, deg in enumerate(in_degree) if deg == 0]
    ordered_indices: list[int] = []
    head = 0
    while head < len(ready):
        cur = ready[head]
        head += 1
        ordered_indices.append(cur)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)

    if len(ordered_indices) != len(nodes):
        raise RuntimeError("Cycle detected while topologically sorting ONNX graph")

    del graph.node[:]
    graph.node.extend(nodes[i] for i in ordered_indices)
    return model


def convert_fp16(fp32_path: Path, out_path: Path) -> None:
    model = onnx.load(str(fp32_path))
    block_list = list(dict.fromkeys(list(ort_float16.DEFAULT_OP_BLOCK_LIST) + FP16_OP_BLOCK_LIST))
    model_fp16 = ort_float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=block_list,
    )
    model_fp16 = _dedup_and_topo_sort_graph(model_fp16)
    onnx.save(model_fp16, str(out_path))
    onnx.checker.check_model(str(out_path))


def _prepare_for_quantization(fp32_path: Path, prep_path: Path) -> Path:
    """Runs ORT pre-processing with skip_symbolic_shape=True (avoids dynamic Reshape assert)."""
    quant_pre_process(
        input_model=str(fp32_path),
        output_model_path=str(prep_path),
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=True,
        auto_merge=False,
    )
    return prep_path


def quantize_int8_dynamic(
    prep_path: Path,
    out_path: Path,
    weight_type: QuantType = QuantType.QUInt8,
    keep_heads_fp32: bool = False,
    keep_stem_fp32: bool = False,
) -> list[str]:
    nodes_to_exclude = (
        _find_head_matmul_nodes(prep_path, include_stem=keep_stem_fp32)
        if keep_heads_fp32
        else []
    )
    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(out_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=weight_type,
        nodes_to_exclude=nodes_to_exclude,
        extra_options={"MatMulConstBOnly": True},
    )
    return nodes_to_exclude


def quantize_int8_static(
    prep_path: Path,
    out_path: Path,
    calib_obs: np.ndarray,
    weight_type: QuantType = QuantType.QInt8,
    activation_type: QuantType = QuantType.QUInt8,
    keep_heads_fp32: bool = True,
    keep_stem_fp32: bool = False,
    percentile: float = 99.99,
) -> None:
    exclude = list(_find_non_const_matmul_nodes(prep_path))
    if keep_heads_fp32:
        exclude.extend(_find_head_matmul_nodes(prep_path, include_stem=keep_stem_fp32))
    exclude = sorted(set(exclude))

    reader = ObsCalibrationReader(calib_obs, batch_size=16, input_name="obs")
    quantize_static(
        model_input=str(prep_path),
        model_output=str(out_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=activation_type,
        weight_type=weight_type,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude,
        calibrate_method=CalibrationMethod.Percentile,
        extra_options={
            "CalibPercentile": percentile,
            "ActivationSymmetric": False,
            "WeightSymmetric": weight_type == QuantType.QInt8,
            "MatMulConstBOnly": True,
        },
    )


def _rewrite_gemm_to_matmul_add(model: onnx.ModelProto) -> onnx.ModelProto:
    """Rewrites standard `Gemm(A, B, C)` (with const B) into `MatMul(A, B^T) + Add(C)`.

    `MatMulNBitsQuantizer` only quantizes `MatMul` ops, so rewriting `Gemm` allows
    attention `out_proj` (and optionally head layers) to be 4-bit quantized as well.
    """
    from onnx import helper, numpy_helper

    init_map = {init.name: init for init in model.graph.initializer}
    new_nodes: list[onnx.NodeProto] = []
    used_inits: set[str] = set()
    replaced_inits: set[str] = set()

    for node in model.graph.node:
        if node.op_type != "Gemm" or len(node.input) < 2 or node.input[1] not in init_map:
            new_nodes.append(node)
            continue

        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        trans_a = int(attrs.get("transA", 0))
        trans_b = int(attrs.get("transB", 0))
        if abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6 or trans_a != 0:
            new_nodes.append(node)
            continue

        w_init = init_map[node.input[1]]
        w_arr = numpy_helper.to_array(w_init)
        if w_arr.ndim != 2:
            new_nodes.append(node)
            continue
        if trans_b:
            w_arr = np.ascontiguousarray(w_arr.T)

        new_w_name = f"{w_init.name}_mm_t"
        if new_w_name not in init_map:
            new_init = numpy_helper.from_array(w_arr.astype(np.float32, copy=False), name=new_w_name)
            model.graph.initializer.append(new_init)
            init_map[new_w_name] = new_init
        replaced_inits.add(w_init.name)

        if len(node.input) >= 3 and node.input[2]:
            mm_out = f"{node.output[0]}_mm_out"
            new_nodes.append(
                helper.make_node(
                    "MatMul",
                    inputs=[node.input[0], new_w_name],
                    outputs=[mm_out],
                    name=node.name,
                )
            )
            new_nodes.append(
                helper.make_node(
                    "Add",
                    inputs=[mm_out, node.input[2]],
                    outputs=[node.output[0]],
                    name=f"{node.name}_bias_add",
                )
            )
        else:
            new_nodes.append(
                helper.make_node(
                    "MatMul",
                    inputs=[node.input[0], new_w_name],
                    outputs=[node.output[0]],
                    name=node.name,
                )
            )

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    for n in model.graph.node:
        for inp in n.input:
            used_inits.add(inp)
    kept_inits = [
        init for init in model.graph.initializer
        if init.name not in replaced_inits or init.name in used_inits
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)
    return model


def quantize_int4_nbits(
    fp32_path: Path,
    out_path: Path,
    algo: str = "rtn",
    block_size: int = 32,
    keep_heads_fp32: bool = True,
    accuracy_level: int = 4,
) -> None:
    """4-bit weight-only quantization via ORT `MatMulNBitsQuantizer` (RTN or HQQ)."""
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        HQQWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    nodes_to_exclude = _find_head_matmul_nodes(fp32_path) if keep_heads_fp32 else []
    model = _rewrite_gemm_to_matmul_add(onnx.load(str(fp32_path)))

    if algo == "hqq":
        algo_cfg = HQQWeightOnlyQuantConfig(block_size=block_size, bits=4)
    else:
        algo_cfg = DefaultWeightOnlyQuantConfig(
            block_size=block_size,
            is_symmetric=False,
            accuracy_level=accuracy_level,
            bits=4,
        )
    quant = MatMulNBitsQuantizer(
        model=model,
        bits=4,
        block_size=block_size,
        is_symmetric=False,
        accuracy_level=accuracy_level,
        nodes_to_exclude=nodes_to_exclude,
        algo_config=algo_cfg,
    )
    quant.process()
    quant.model.save_model_to_file(str(out_path))


def _softmax_masked(logits: np.ndarray, masks: np.ndarray) -> np.ndarray:
    masked = np.where(masks, logits, -1e9)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp = np.where(masks, np.exp(shifted), 0.0)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _bce_with_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # Numerically stable elementwise BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
    return np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))


def run_pytorch_reference(
    model: MapleNet | MapleNetV2, obs: np.ndarray, batch_size: int = 32
) -> dict[str, np.ndarray]:
    pol_list, tp_list, wt_list, val_list = [], [], [], []
    prog_list, thr_list, st_list = [], [], []
    is_v2 = isinstance(model, MapleNetV2)
    with torch.inference_mode():
        for start in range(0, obs.shape[0], batch_size):
            x = torch.from_numpy(obs[start : start + batch_size]).float()
            out = model(x, masks=None, return_belief=True, return_value=True)
            pol_list.append(out["logits"].float().cpu().numpy())
            tp_list.append(out["tenpai_logits"].float().cpu().numpy())
            wt_list.append(out["waits_logits"].float().cpu().numpy())
            val_list.append(out["value"].float().cpu().numpy())
            if is_v2:
                prog_list.append(out["opp_progress"].float().cpu().numpy())
                thr_list.append(out["opp_threat"].float().cpu().numpy())
                st_list.append(out["stance_probs"].float().cpu().numpy())
    res: dict[str, np.ndarray] = {
        "policy_logits": np.concatenate(pol_list, axis=0),
        "tenpai_logits": np.concatenate(tp_list, axis=0),
        "waits_logits": np.concatenate(wt_list, axis=0),
        "value": np.concatenate(val_list, axis=0),
    }
    if is_v2:
        res["opp_progress"] = np.concatenate(prog_list, axis=0)
        res["opp_threat"] = np.concatenate(thr_list, axis=0)
        res["stance_probs"] = np.concatenate(st_list, axis=0)
    return res


def run_onnx_outputs(
    onnx_path: Path, obs: np.ndarray, batch_size: int = 32, intra_threads: int = 4
) -> dict[str, np.ndarray]:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if intra_threads > 0:
        opts.intra_op_num_threads = intra_threads
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    # Smoke-check dynamic batch sizes 1 and 4 on the first few samples
    for test_bs in (1, min(4, obs.shape[0])):
        test_raw = sess.run(out_names, {"obs": obs[:test_bs].astype(np.float32, copy=False)})
        test_map = dict(zip(out_names, test_raw, strict=True))
        assert test_map["policy_logits"].shape == (test_bs, 46), f"Unexpected policy shape {test_map['policy_logits'].shape}"
        assert test_map["tenpai_logits"].shape == (test_bs, 3), f"Unexpected tenpai shape {test_map['tenpai_logits'].shape}"
        assert test_map["waits_logits"].shape == (test_bs, 3, 34), f"Unexpected waits shape {test_map['waits_logits'].shape}"
        assert test_map["value"].shape == (test_bs,), f"Unexpected value shape {test_map['value'].shape}"
        if "opp_progress" in test_map:
            assert test_map["opp_progress"].shape == (test_bs, 3)
        if "opp_threat" in test_map:
            assert test_map["opp_threat"].shape == (test_bs, 3)
        if "stance_probs" in test_map:
            assert test_map["stance_probs"].shape == (test_bs, 3)

    accum: dict[str, list[np.ndarray]] = {name: [] for name in out_names}
    for start in range(0, obs.shape[0], batch_size):
        batch = obs[start : start + batch_size].astype(np.float32, copy=False)
        raw = sess.run(out_names, {"obs": batch})
        for name, arr in zip(out_names, raw, strict=True):
            accum[name].append(arr)
    return {name: np.concatenate(chunks, axis=0) for name, chunks in accum.items()}


def benchmark_onnx_latency(
    onnx_path: Path,
    obs_single: np.ndarray,
    warmup: int = 5,
    runs: int = 30,
    intra_threads: int = 4,
) -> dict[str, float]:
    """Benchmarks single-step (batch=1) CPU latency for policy-only and full outputs."""
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_threads > 0:
        opts.intra_op_num_threads = intra_threads
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    x1 = obs_single[:1].astype(np.float32, copy=False)
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    pol_name = "policy_logits" if "policy_logits" in out_names else out_names[0]

    for _ in range(warmup):
        sess.run([pol_name], {in_name: x1})
    pol_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run([pol_name], {in_name: x1})
        pol_ms.append((time.perf_counter() - t0) * 1000.0)

    for _ in range(warmup):
        sess.run(out_names, {in_name: x1})
    full_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(out_names, {in_name: x1})
        full_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "latency_bs1_policy_p50_ms": round(float(np.median(pol_ms)), 3),
        "latency_bs1_policy_mean_ms": round(float(np.mean(pol_ms)), 3),
        "latency_bs1_full_p50_ms": round(float(np.median(full_ms)), 3),
        "latency_bs1_full_mean_ms": round(float(np.mean(full_ms)), 3),
    }


def compute_accuracy_metrics(
    pt_out: dict[str, np.ndarray],
    onnx_out: dict[str, np.ndarray],
    masks: np.ndarray,
    gt_tenpai: np.ndarray | None = None,
    gt_waits: np.ndarray | None = None,
) -> dict[str, float]:
    # Policy metrics over legal actions
    pt_pol = pt_out["policy_logits"]
    ox_pol = onnx_out["policy_logits"]
    legal_diff = np.abs(pt_pol - ox_pol)[masks]
    pol_max_diff = float(legal_diff.max()) if legal_diff.size else 0.0
    pol_mean_diff = float(legal_diff.mean()) if legal_diff.size else 0.0

    p_pt = _softmax_masked(pt_pol, masks)
    p_ox = _softmax_masked(ox_pol, masks)
    eps = 1e-12
    kl_per_sample = np.sum(
        np.where(masks, p_pt * (np.log(np.maximum(p_pt, eps)) - np.log(np.maximum(p_ox, eps))), 0.0),
        axis=-1,
    )
    kl_mean = float(np.mean(kl_per_sample))
    kl_p99 = float(np.percentile(kl_per_sample, 99))

    pt_masked = np.where(masks, pt_pol, -1e9)
    ox_masked = np.where(masks, ox_pol, -1e9)
    pt_top1 = np.argmax(pt_masked, axis=-1)
    ox_top1 = np.argmax(ox_masked, axis=-1)
    top1_agree = float(np.mean(pt_top1 == ox_top1))

    # Top-1 probability regret: P_pt(pt_top1) - P_pt(ox_top1)
    row_idx = np.arange(pt_pol.shape[0])
    top1_prob_gap = float(np.mean(p_pt[row_idx, pt_top1] - p_pt[row_idx, ox_top1]))

    # Belief: tenpai
    pt_tp_log = pt_out["tenpai_logits"]
    ox_tp_log = onnx_out["tenpai_logits"]
    pt_tp_prob = _sigmoid(pt_tp_log)
    ox_tp_prob = _sigmoid(ox_tp_log)
    tp_logit_max = float(np.max(np.abs(pt_tp_log - ox_tp_log)))
    tp_prob_mae = float(np.mean(np.abs(pt_tp_prob - ox_tp_prob)))
    tp_prob_max = float(np.max(np.abs(pt_tp_prob - ox_tp_prob)))

    # Belief: waits
    pt_wt_log = pt_out["waits_logits"]
    ox_wt_log = onnx_out["waits_logits"]
    pt_wt_prob = _sigmoid(pt_wt_log)
    ox_wt_prob = _sigmoid(ox_wt_log)
    wt_logit_max = float(np.max(np.abs(pt_wt_log - ox_wt_log)))
    wt_prob_mae = float(np.mean(np.abs(pt_wt_prob - ox_wt_prob)))
    wt_prob_max = float(np.max(np.abs(pt_wt_prob - ox_wt_prob)))

    # Value
    val_diff = np.abs(pt_out["value"] - onnx_out["value"])
    val_max = float(val_diff.max())
    val_mae = float(val_diff.mean())

    metrics: dict[str, float] = {
        "policy_max_abs_diff": pol_max_diff,
        "policy_mean_abs_diff": pol_mean_diff,
        "policy_kl_mean": kl_mean,
        "policy_kl_p99": kl_p99,
        "policy_top1_agree": top1_agree,
        "policy_top1_prob_gap": top1_prob_gap,
        "tenpai_logit_max_abs_diff": tp_logit_max,
        "tenpai_prob_mae": tp_prob_mae,
        "tenpai_prob_max_abs_diff": tp_prob_max,
        "waits_logit_max_abs_diff": wt_logit_max,
        "waits_prob_mae": wt_prob_mae,
        "waits_prob_max_abs_diff": wt_prob_max,
        "value_max_abs_diff": val_max,
        "value_mae": val_mae,
    }

    for extra_key in ("opp_progress", "opp_threat", "stance_probs"):
        if extra_key in pt_out and extra_key in onnx_out:
            ediff = np.abs(pt_out[extra_key] - onnx_out[extra_key])
            metrics[f"{extra_key}_mae"] = float(ediff.mean())
            metrics[f"{extra_key}_max_abs_diff"] = float(ediff.max())

    if gt_tenpai is not None and gt_waits is not None:
        pt_tp_bce = float(np.mean(_bce_with_logits(pt_tp_log, gt_tenpai)))
        ox_tp_bce = float(np.mean(_bce_with_logits(ox_tp_log, gt_tenpai)))
        metrics["tenpai_gt_bce_pt"] = pt_tp_bce
        metrics["tenpai_gt_bce_onnx"] = ox_tp_bce
        metrics["tenpai_gt_bce_delta"] = ox_tp_bce - pt_tp_bce

        tp_mask = gt_tenpai > 0.5
        if np.any(tp_mask):
            pt_wt_bce = float(np.mean(_bce_with_logits(pt_wt_log, gt_waits)[tp_mask]))
            ox_wt_bce = float(np.mean(_bce_with_logits(ox_wt_log, gt_waits)[tp_mask]))
            metrics["waits_gt_bce_pt"] = pt_wt_bce
            metrics["waits_gt_bce_onnx"] = ox_wt_bce
            metrics["waits_gt_bce_delta"] = ox_wt_bce - pt_wt_bce

    return metrics


def _resolve_quant_type(name: str) -> QuantType:
    low = name.lower()
    if low == "quint8":
        return QuantType.QUInt8
    if low == "qint8":
        return QuantType.QInt8
    raise ValueError(f"Unsupported quant type: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export and quantize MapleNet to ONNX")
    ap.add_argument("--ckpt", required=True, help="Path to MapleNet checkpoint (*.pt)")
    ap.add_argument("--out-dir", required=True, help="Output directory under akafox/")
    ap.add_argument(
        "--prefix",
        default="",
        help="Output filename prefix (must include 'maplenet' or 'akafox' for auto-classification)",
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        choices=list(ALL_VARIANTS),
        help="Variants to export",
    )
    ap.add_argument(
        "--int4-accuracy-level",
        type=int,
        default=4,
        choices=[0, 1, 2, 3, 4],
        help="ORT MatMulNBits accuracy_level (4=FP32 act, 1=INT8 act)",
    )
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--int8-weight-type",
        default="quint8",
        choices=["quint8", "qint8"],
        help="Weight quantization type for dynamic INT8 (quint8 avoids AVX2 overflow on non-VNNI CPUs)",
    )
    ap.add_argument(
        "--static-weight-type",
        default="qint8",
        choices=["quint8", "qint8"],
        help="Weight quantization type for static QDQ INT8",
    )
    ap.add_argument("--calib-data-dir", default="data/smoke_shards")
    ap.add_argument("--calib-samples", type=int, default=256)
    ap.add_argument("--val-samples", type=int, default=512)
    ap.add_argument(
        "--include-v2-heads",
        action="store_true",
        help="For MapleNetV2, also export opp_progress, opp_threat, and stance_probs after the 4 standard outputs",
    )
    ap.add_argument(
        "--keep-stem-fp32",
        action="store_true",
        help="In keepheads INT8 modes, also keep input stem MatMul/Gemm layers in FP32",
    )
    ap.add_argument("--bench-runs", type=int, default=30, help="Single-step (batch=1) CPU latency benchmark runs (0=skip)")
    ap.add_argument("--bench-threads", type=int, default=4, help="ORT intra_op_num_threads for verification/benchmark")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--keep-prep", action="store_true", help="Keep intermediate *_prep.onnx file")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.prefix.strip()
    if not prefix:
        stem = ckpt_path.stem.removesuffix("_actor")
        prefix = stem if any(m in stem.lower() for m in ("akafox", "maplenet")) else f"{stem}_maplenet"

    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    model = load_maplenet_checkpoint(ckpt_path, device="cpu")
    is_v2 = isinstance(model, MapleNetV2)
    arch_name = MapleNetV2.ARCH_NAME if is_v2 else "maplenet_v1"
    ckpt_size_mb = ckpt_path.stat().st_size / 1e6
    print(f"Detected architecture: {arch_name} (params={sum(p.numel() for p in model.parameters()):,})", flush=True)

    variants = list(dict.fromkeys(args.variants))
    fp32_path = out_dir / f"{prefix}_fp32.onnx"
    need_fp32_base = any(v in variants for v in ALL_VARIANTS)
    exported_files: dict[str, Path] = {}

    if need_fp32_base and (not fp32_path.is_file() or "fp32" in variants):
        t0 = time.perf_counter()
        print(f"[1] Exporting FP32 ONNX (opset {args.opset}, arch={arch_name}) -> {fp32_path}", flush=True)
        export_fp32(model, fp32_path, opset=args.opset, include_v2_heads=args.include_v2_heads)
        print(
            f"    Done in {time.perf_counter() - t0:.1f}s ({fp32_path.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
    if "fp32" in variants:
        exported_files["fp32"] = fp32_path

    if "fp16" in variants:
        t0 = time.perf_counter()
        fp16_path = out_dir / f"{prefix}_fp16.onnx"
        print(f"[2] Converting FP16 ONNX (keep IO + LayerNorm/Softmax FP32) -> {fp16_path}", flush=True)
        convert_fp16(fp32_path, fp16_path)
        print(
            f"    Done in {time.perf_counter() - t0:.1f}s ({fp16_path.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        exported_files["fp16"] = fp16_path

    need_quant = any(v in variants for v in ("int8_dyn", "int8_dyn_keepheads", "int8_static"))
    prep_path = out_dir / f"_{prefix}_prep.onnx"
    if need_quant:
        t0 = time.perf_counter()
        print(f"[3] Running ORT quantization pre-process -> {prep_path}", flush=True)
        _prepare_for_quantization(fp32_path, prep_path)
        print(f"    Done in {time.perf_counter() - t0:.1f}s", flush=True)

    dyn_wtype = _resolve_quant_type(args.int8_weight_type)
    if "int8_dyn" in variants:
        t0 = time.perf_counter()
        p_dyn = out_dir / f"{prefix}_int8_dyn.onnx"
        print(f"[4] Dynamic INT8 ({args.int8_weight_type}, all MatMul/Gemm) -> {p_dyn}", flush=True)
        quantize_int8_dynamic(prep_path, p_dyn, weight_type=dyn_wtype, keep_heads_fp32=False)
        print(
            f"    Done in {time.perf_counter() - t0:.1f}s ({p_dyn.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        exported_files["int8_dyn"] = p_dyn

    if "int8_dyn_keepheads" in variants:
        t0 = time.perf_counter()
        p_kh = out_dir / f"{prefix}_int8_dyn_keepheads.onnx"
        scope_desc = "stem + output heads" if args.keep_stem_fp32 else "output heads"
        print(
            f"[5] Dynamic INT8 ({args.int8_weight_type}, keep {scope_desc} FP32) -> {p_kh}",
            flush=True,
        )
        excluded = quantize_int8_dynamic(
            prep_path,
            p_kh,
            weight_type=dyn_wtype,
            keep_heads_fp32=True,
            keep_stem_fp32=args.keep_stem_fp32,
        )
        print(
            f"    Done in {time.perf_counter() - t0:.1f}s ({p_kh.stat().st_size / 1e6:.2f} MB, excluded {len(excluded)} FP32 nodes)",
            flush=True,
        )
        exported_files["int8_dyn_keepheads"] = p_kh

    if "int8_static" in variants:
        t0 = time.perf_counter()
        p_st = out_dir / f"{prefix}_int8_static.onnx"
        calib_data = _load_real_samples(Path(args.calib_data_dir), "train", args.calib_samples, seed=101)
        if calib_data is None:
            print("    Warning: no real calibration shards found; falling back to synthetic data", flush=True)
            calib_data = _make_synthetic_samples(model.cfg.obs_channels, args.calib_samples, seed=101)
        print(
            f"[6] Static INT8 QDQ (Percentile 99.99%, {calib_data['obs'].shape[0]} samples, keep heads FP32) -> {p_st}",
            flush=True,
        )
        quantize_int8_static(
            prep_path,
            p_st,
            calib_obs=calib_data["obs"],
            weight_type=_resolve_quant_type(args.static_weight_type),
            activation_type=QuantType.QUInt8,
            keep_heads_fp32=True,
            keep_stem_fp32=args.keep_stem_fp32,
        )
        print(
            f"    Done in {time.perf_counter() - t0:.1f}s ({p_st.stat().st_size / 1e6:.2f} MB)",
            flush=True,
        )
        exported_files["int8_static"] = p_st

    if prep_path.exists() and not args.keep_prep:
        prep_path.unlink()

    int4_specs = {
        "int4_rtn_b128": ("rtn", 128, True),
        "int4_rtn_b32": ("rtn", 32, True),
        "int4_hqq_b32": ("hqq", 32, True),
        "int4_hqq_b32_all": ("hqq", 32, False),
    }
    for vname, (algo, bsize, keep_heads) in int4_specs.items():
        if vname in variants:
            t0 = time.perf_counter()
            p_i4 = out_dir / f"{prefix}_{vname}.onnx"
            print(
                f"[INT4] {algo.upper()} block_size={bsize} acc_lvl={args.int4_accuracy_level} "
                f"(keep_heads_fp32={keep_heads}) -> {p_i4}",
                flush=True,
            )
            quantize_int4_nbits(
                fp32_path,
                p_i4,
                algo=algo,
                block_size=bsize,
                keep_heads_fp32=keep_heads,
                accuracy_level=args.int4_accuracy_level,
            )
            print(
                f"    Done in {time.perf_counter() - t0:.1f}s ({p_i4.stat().st_size / 1e6:.2f} MB)",
                flush=True,
            )
            exported_files[vname] = p_i4

    report: dict[str, Any] = {
        "checkpoint": str(ckpt_path).replace("\\", "/"),
        "arch": arch_name,
        "ckpt_size_mb": round(ckpt_size_mb, 2),
        "opset": args.opset,
        "int8_weight_type": args.int8_weight_type,
        "include_v2_heads": bool(is_v2 and args.include_v2_heads),
        "keep_stem_fp32": bool(args.keep_stem_fp32),
        "variants": {},
    }

    if not args.skip_verify and exported_files:
        val_data = _load_real_samples(Path(args.calib_data_dir), "val", args.val_samples, seed=202)
        source_desc = f"real val shards ({args.calib_data_dir}/val)"
        if val_data is None:
            val_data = _make_synthetic_samples(model.cfg.obs_channels, args.val_samples, seed=202)
            source_desc = "synthetic"
        n_val = int(val_data["obs"].shape[0])
        report["validation_source"] = source_desc
        report["validation_samples"] = n_val
        print(f"\nVerifying PyTorch FP32 vs ONNX on {n_val} samples from {source_desc}...", flush=True)

        t0 = time.perf_counter()
        pt_out = run_pytorch_reference(model, val_data["obs"])
        print(f"  PyTorch reference computed in {time.perf_counter() - t0:.1f}s", flush=True)

        for name, path in exported_files.items():
            size_mb = path.stat().st_size / 1e6
            t1 = time.perf_counter()
            ox_out = run_onnx_outputs(path, val_data["obs"], intra_threads=args.bench_threads)
            elapsed = time.perf_counter() - t1
            metrics = compute_accuracy_metrics(
                pt_out,
                ox_out,
                val_data["masks"],
                gt_tenpai=val_data.get("tenpai"),
                gt_waits=val_data.get("waits"),
            )
            lat: dict[str, float] = {}
            if args.bench_runs > 0:
                lat = benchmark_onnx_latency(
                    path,
                    val_data["obs"],
                    runs=args.bench_runs,
                    intra_threads=args.bench_threads,
                )
            entry = {
                "path": str(path).replace("\\", "/"),
                "size_mb": round(size_mb, 2),
                "compression_vs_pt": round(ckpt_size_mb / max(size_mb, 1e-6), 2),
                "val_eval_sec": round(elapsed, 2),
                **lat,
                "metrics": metrics,
            }
            report["variants"][name] = entry
            lat_str = (
                f" | bs1={lat['latency_bs1_policy_p50_ms']:.2f}ms (full={lat['latency_bs1_full_p50_ms']:.2f}ms)"
                if lat
                else ""
            )
            print(
                f"  [{name:18s}] {size_mb:5.2f} MB ({entry['compression_vs_pt']:.2f}x) | "
                f"pol_max={metrics['policy_max_abs_diff']:.4f} KL={metrics['policy_kl_mean']:.6f} "
                f"top1={metrics['policy_top1_agree']*100:.2f}% | "
                f"tp_mae={metrics['tenpai_prob_mae']:.5f} wt_mae={metrics['waits_prob_mae']:.5f} "
                f"val_mae={metrics['value_mae']:.5f}{lat_str}",
                flush=True,
            )
    else:
        for name, path in exported_files.items():
            size_mb = path.stat().st_size / 1e6
            report["variants"][name] = {
                "path": str(path).replace("\\", "/"),
                "size_mb": round(size_mb, 2),
                "compression_vs_pt": round(ckpt_size_mb / max(size_mb, 1e-6), 2),
            }

    report_path = out_dir / "export_report.json"
    if report_path.is_file():
        try:
            prev = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("variants"), dict):
                merged_variants = dict(prev["variants"])
                merged_variants.update(report["variants"])
                report["variants"] = merged_variants
        except Exception:
            pass
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved export report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
