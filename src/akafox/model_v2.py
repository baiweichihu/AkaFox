"""MapleNet v2: Hierarchical Belief-Injected & Stance-Gated Tile-Token Transformer.

Architecture (38 tokens = 1 GLOBAL + 3 OPPONENT + 34 TILE):
  - Stage 1 (Opponent & Board Perception):
      Dedicated opponent tokens attend across all 34 tiles and predict:
        * tenpai_logits (B, 3)
        * waits_logits  (B, 3, 34)
        * opp_progress  (B, 3)  [1 - shanten/6]
        * opp_threat    (B, 3)  [composite opponent hand strength/danger]
      Explicit per-tile deal-in risks and global threat summaries are projected
      and residually injected into Stage 2 tokens (closing v1's belief-policy gap).
  - Stage 2 (Strategic Stance Layer):
      Outputs a soft 3-way strategic distribution [Push, Pivot, Fold] and feeds
      stance context into Stage 3.
  - Stage 3 (Tactical Decision Layer):
      Combines 3 specialized discard heads (offense / pivot / defense) via soft
      stance gating, plus Aka-5 residual delta, global non-discard head, and
      local value head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    AKA_TILE_INDICES,
    NUM_TILES,
    OBS_CHANNELS,
    TILE_RANK_IDS,
    TILE_SUIT_IDS,
)
from .model import TransformerBlock


@dataclass
class MapleNetV2Config:
    obs_channels: int = OBS_CHANNELS
    d_model: int = 384
    n_heads: int = 8
    d_ff: int = 1536
    stage1_layers: int = 6
    stage2_layers: int = 2
    stage3_layers: int = 2
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: Literal["default", "small", "tiny"] = "default") -> "MapleNetV2Config":
        if preset == "default":
            # ~22M params (full strength, 4090 / 4090D training target)
            return cls()
        if preset == "small":
            # ~6.5M params (distillation / ~9 MB INT8 deployment target)
            return cls(
                d_model=256,
                n_heads=8,
                d_ff=1024,
                stage1_layers=4,
                stage2_layers=1,
                stage3_layers=1,
            )
        if preset == "tiny":
            # Fast CPU unit-test & smoke preset
            return cls(
                d_model=128,
                n_heads=4,
                d_ff=512,
                stage1_layers=2,
                stage2_layers=1,
                stage3_layers=1,
            )
        raise ValueError(f"Unknown MapleNetV2 preset: {preset}")


class SuitAwareStemV2(nn.Module):
    """Suit-aware stem producing 38 tokens: [GLOBAL, OPP_0, OPP_1, OPP_2, 34 TILES]."""

    def __init__(self, in_channels: int, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.suit_conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.suit_conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.suit_norm = nn.LayerNorm(d_model)

        self.honor_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.honor_norm = nn.LayerNorm(d_model)

        self.register_buffer("suit_ids", torch.tensor(TILE_SUIT_IDS, dtype=torch.long), persistent=False)
        self.register_buffer("rank_ids", torch.tensor(TILE_RANK_IDS, dtype=torch.long), persistent=False)
        self.register_buffer("tile_ids", torch.arange(NUM_TILES, dtype=torch.long), persistent=False)

        self.tile_embed = nn.Embedding(NUM_TILES, d_model)
        self.suit_embed = nn.Embedding(4, d_model)
        self.rank_embed = nn.Embedding(16, d_model)

        self.global_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.global_proj = nn.Linear(d_model, d_model)

        # Dedicated relative-seat opponent tokens: 0=Shimocha, 1=Toimen, 2=Kamicha
        self.opp_tokens = nn.Parameter(torch.zeros(1, 3, d_model))
        self.opp_init_proj = nn.Linear(d_model, d_model)

        nn.init.normal_(self.global_token, std=0.02)
        nn.init.normal_(self.opp_tokens, std=0.02)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, C, 34) -> tokens: (B, 38, d_model)."""
        x = self.proj(obs.transpose(1, 2))  # (B, 34, d)

        suits = x[:, :27, :]
        honors = x[:, 27:, :]

        bsz, _, d = suits.shape
        suits_seq = suits.reshape(bsz * 3, 9, d).transpose(1, 2)
        h_suits = F.gelu(self.suit_conv1(suits_seq))
        h_suits = self.suit_conv2(h_suits)
        suits_out = self.suit_norm(suits + h_suits.transpose(1, 2).reshape(bsz, 27, d))
        honors_out = self.honor_norm(honors + self.honor_mlp(honors))

        tiles = torch.cat([suits_out, honors_out], dim=1)  # (B, 34, d)
        pos = (
            self.tile_embed(self.tile_ids)
            + self.suit_embed(self.suit_ids)
            + self.rank_embed(self.rank_ids)
        ).unsqueeze(0)
        tiles = tiles + pos

        tile_mean = tiles.mean(dim=1, keepdim=True)  # (B, 1, d)
        g_tok = self.global_token.expand(bsz, -1, -1) + self.global_proj(tile_mean)
        o_tok = self.opp_tokens.expand(bsz, -1, -1) + self.opp_init_proj(tile_mean)
        return torch.cat([g_tok, o_tok, tiles], dim=1)  # (B, 38, d)


class MapleNetV2(nn.Module):
    """MapleNet v2 hierarchical 3-stage architecture with explicit belief & stance routing."""

    ARCH_NAME = "maplenet_v2"

    def __init__(self, cfg: MapleNetV2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.stem = SuitAwareStemV2(cfg.obs_channels, d, dropout=cfg.dropout)

        # Stage 1: Board & Opponent Hand Perception
        self.blocks_stage1 = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.stage1_layers)]
        )
        self.norm_stage1 = nn.LayerNorm(d)

        self.opp_ctx_proj = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.tenpai_head = nn.Linear(d, 1)
        self.opp_progress_head = nn.Linear(d, 1)
        self.opp_threat_head = nn.Linear(d, 1)
        self.waits_opp_proj = nn.Linear(d, d)
        self.waits_tile_proj = nn.Linear(d, d)

        # Explicit Stage-1 -> Stage-2 residual belief injection
        self.tile_risk_inject = nn.Sequential(
            nn.Linear(6, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        self.global_risk_inject = nn.Sequential(
            nn.Linear(11, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        self.opp_risk_inject = nn.Sequential(
            nn.Linear(4, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        self.belief_tile_gate = nn.Parameter(torch.tensor(0.25))
        self.belief_global_gate = nn.Parameter(torch.tensor(0.25))
        self.belief_opp_gate = nn.Parameter(torch.tensor(0.25))

        # Stage 2: Strategic Stance (Push / Pivot / Fold)
        self.blocks_stage2 = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.stage2_layers)]
        )
        self.norm_stage2 = nn.LayerNorm(d)
        self.stance_head = nn.Sequential(
            nn.Linear(d * 3 + 11, d),
            nn.GELU(),
            nn.Linear(d, 3),  # [Push, Pivot, Fold]
        )
        self.stance_to_global = nn.Sequential(
            nn.Linear(3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        self.stance_to_tile = nn.Linear(3, d)
        self.stance_gate = nn.Parameter(torch.tensor(0.25))

        # Stage 3: Tactical Decision & Soft-Gated Multi-Path Heads
        self.blocks_stage3 = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.stage3_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        self.offense_discard_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.pivot_discard_head = nn.Sequential(
            nn.Linear(d * 2 + 6, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.defense_discard_head = nn.Sequential(
            nn.Linear(d * 2 + 6, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.aka_head = nn.Sequential(
            nn.Linear(d * 2 + 6, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.global_action_head = nn.Sequential(
            nn.Linear(d * 4 + 14, d),
            nn.GELU(),
            nn.Linear(d, 9),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d * 2 + 11, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        self.register_buffer("aka_idx", torch.tensor(AKA_TILE_INDICES, dtype=torch.long), persistent=False)

    def forward(
        self,
        obs: torch.Tensor,
        masks: torch.Tensor | None = None,
        return_belief: bool = True,
        return_value: bool = False,
    ) -> dict[str, torch.Tensor]:
        x = self.stem(obs)  # (B, 38, d)

        # ---- Stage 1: Opponent & Board Perception ----
        for blk in self.blocks_stage1:
            x = blk(x)
        s1 = self.norm_stage1(x)
        h_g1 = s1[:, 0, :]       # (B, d)
        h_opp1 = s1[:, 1:4, :]   # (B, 3, d)
        h_t1 = s1[:, 4:, :]      # (B, 34, d)

        opp_ctx = self.opp_ctx_proj(
            torch.cat([h_opp1, h_g1.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
        )  # (B, 3, d)
        tenpai_logits = self.tenpai_head(opp_ctx).squeeze(-1)              # (B, 3)
        opp_progress_logits = self.opp_progress_head(opp_ctx).squeeze(-1)  # (B, 3)
        opp_threat_logits = self.opp_threat_head(opp_ctx).squeeze(-1)      # (B, 3)

        o_proj = self.waits_opp_proj(opp_ctx)  # (B, 3, d)
        t_proj = self.waits_tile_proj(h_t1)    # (B, 34, d)
        waits_logits = torch.einsum("bod,btd->bot", o_proj, t_proj) / (self.cfg.d_model ** 0.5)

        # Compute explicit per-tile & global risk summaries (ONNX/WASM-friendly ops)
        p_tenpai = torch.sigmoid(tenpai_logits)           # (B, 3)
        opp_progress = torch.sigmoid(opp_progress_logits) # (B, 3)
        opp_threat = torch.sigmoid(opp_threat_logits)     # (B, 3)
        p_wait = torch.sigmoid(waits_logits)              # (B, 3, 34)

        deal_in = p_tenpai.unsqueeze(-1) * p_wait         # (B, 3, 34)
        d0, d1, d2 = deal_in[:, 0, :], deal_in[:, 1, :], deal_in[:, 2, :]
        any_deal_in = 1.0 - (1.0 - d0) * (1.0 - d1) * (1.0 - d2)
        weighted_threat_tile = (deal_in * opp_threat.unsqueeze(-1)).sum(dim=1)
        max_wait_tile = p_wait.max(dim=1).values

        tile_risk_feats = torch.stack(
            [d0, d1, d2, any_deal_in, weighted_threat_tile, max_wait_tile],
            dim=-1,
        )  # (B, 34, 6)
        global_risk_feats = torch.cat(
            [
                p_tenpai,
                opp_progress,
                opp_threat,
                opp_threat.max(dim=-1, keepdim=True).values,
                p_tenpai.sum(dim=-1, keepdim=True) / 3.0,
            ],
            dim=-1,
        )  # (B, 11)
        opp_self_feats = torch.stack(
            [p_tenpai, opp_progress, opp_threat, p_wait.max(dim=-1).values],
            dim=-1,
        )  # (B, 3, 4)

        # Gated residual belief injection into Stage 2 stream
        x_g = x[:, 0:1, :] + torch.tanh(self.belief_global_gate) * self.global_risk_inject(global_risk_feats).unsqueeze(1)
        x_o = x[:, 1:4, :] + torch.tanh(self.belief_opp_gate) * self.opp_risk_inject(opp_self_feats)
        x_t = x[:, 4:, :] + torch.tanh(self.belief_tile_gate) * self.tile_risk_inject(tile_risk_feats)
        x = torch.cat([x_g, x_o, x_t], dim=1)

        # ---- Stage 2: Strategic Stance (Push / Pivot / Fold) ----
        for blk in self.blocks_stage2:
            x = blk(x)
        s2 = self.norm_stage2(x)
        h_g2 = s2[:, 0, :]
        h_opp2 = s2[:, 1:4, :]
        h_t2 = s2[:, 4:, :]

        stance_in = torch.cat([h_g2, h_opp2.mean(dim=1), h_t2.mean(dim=1), global_risk_feats], dim=-1)
        stance_logits = self.stance_head(stance_in)  # (B, 3)
        stance_probs = F.softmax(stance_logits, dim=-1)

        s_gate = torch.tanh(self.stance_gate)
        x_g2 = x[:, 0:1, :] + s_gate * self.stance_to_global(stance_probs).unsqueeze(1)
        x_t2 = x[:, 4:, :] + s_gate * self.stance_to_tile(stance_probs).unsqueeze(1)
        x = torch.cat([x_g2, x[:, 1:4, :], x_t2], dim=1)

        # ---- Stage 3: Tactical Decision Layer ----
        for blk in self.blocks_stage3:
            x = blk(x)
        s3 = self.final_norm(x)
        h_g3 = s3[:, 0, :]
        h_opp3 = s3[:, 1:4, :]
        h_t3 = s3[:, 4:, :]

        g3_exp = h_g3.unsqueeze(1).expand(-1, NUM_TILES, -1)
        tile_feat_off = torch.cat([h_t3, g3_exp], dim=-1)                       # (B, 34, 2d)
        tile_feat_def = torch.cat([h_t3, g3_exp, tile_risk_feats], dim=-1)      # (B, 34, 2d+6)

        off_logits = self.offense_discard_head(tile_feat_off).squeeze(-1)       # (B, 34)
        piv_logits = self.pivot_discard_head(tile_feat_def).squeeze(-1)         # (B, 34)
        def_logits = self.defense_discard_head(tile_feat_def).squeeze(-1)       # (B, 34)

        w_push = stance_probs[:, 0:1]
        w_pivot = stance_probs[:, 1:2]
        w_fold = stance_probs[:, 2:3]
        discard_logits = w_push * off_logits + w_pivot * piv_logits + w_fold * def_logits

        aka_tiles = h_t3[:, self.aka_idx, :]
        aka_risk = tile_risk_feats[:, self.aka_idx, :]
        aka_feat = torch.cat(
            [aka_tiles, h_g3.unsqueeze(1).expand(-1, 3, -1), aka_risk],
            dim=-1,
        )
        aka_logits = discard_logits[:, self.aka_idx] + self.aka_head(aka_feat).squeeze(-1)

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
        other_logits = self.global_action_head(pooled)  # (B, 9)

        logits = torch.cat([discard_logits, aka_logits, other_logits], dim=-1).float()
        if masks is not None:
            logits = logits.masked_fill(~masks.bool(), -1e9)

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "stance_logits": stance_logits.float(),
            "stance_probs": stance_probs.float(),
        }
        if return_belief:
            out["tenpai_logits"] = tenpai_logits.float()
            out["waits_logits"] = waits_logits.float()
            out["opp_progress_logits"] = opp_progress_logits.float()
            out["opp_threat_logits"] = opp_threat_logits.float()
            out["opp_progress"] = opp_progress.float()
            out["opp_threat"] = opp_threat.float()
        if return_value:
            v_feat = torch.cat([h_g3, h_t3.mean(dim=1), global_risk_feats], dim=-1)
            out["value"] = self.value_head(v_feat).squeeze(-1).float()
        return out
