"""Tile-Token Transformer hybrid architecture and Oracle Critic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import (
    ACTION_SPACE,
    AKA_TILE_INDICES,
    NUM_TILES,
    OBS_CHANNELS,
    ORACLE_OBS_CHANNELS,
    TILE_RANK_IDS,
    TILE_SUIT_IDS,
)


@dataclass
class ModelConfig:
    obs_channels: int = OBS_CHANNELS
    oracle_channels: int = ORACLE_OBS_CHANNELS
    d_model: int = 384
    n_layers: int = 10
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05
    critic_d_model: int = 256
    critic_n_layers: int = 6
    critic_n_heads: int = 8
    critic_d_ff: int = 1024

    @classmethod
    def from_preset(cls, preset: Literal["default", "small", "tiny"] = "default") -> "ModelConfig":
        if preset == "default":
            # ~19.5M actor + ~5.5M oracle critic
            return cls()
        if preset == "small":
            # ~5.7M actor + ~2.4M oracle critic
            return cls(
                d_model=256,
                n_layers=6,
                n_heads=8,
                d_ff=1024,
                critic_d_model=192,
                critic_n_layers=4,
                critic_n_heads=6,
                critic_d_ff=768,
            )
        if preset == "tiny":
            # Fast unit-test preset
            return cls(
                d_model=128,
                n_layers=2,
                n_heads=4,
                d_ff=512,
                critic_d_model=128,
                critic_n_layers=2,
                critic_n_heads=4,
                critic_d_ff=512,
            )
        raise ValueError(f"Unknown preset: {preset}")


class SuitAwareStem(nn.Module):
    """Projects per-tile channels to d_model with zero cross-suit conv leakage."""

    def __init__(self, in_channels: int, d_model: int, dropout: float = 0.05):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Shared 1D conv across the 3 suit sequences (9 tiles each) to capture sequences/shapes
        self.suit_conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.suit_conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.suit_norm = nn.LayerNorm(d_model)

        # Dedicated projection for honors (7 tiles without sequential adjacency)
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

        nn.init.normal_(self.global_token, std=0.02)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, C, 34) -> returns tokens: (B, 35, d_model)."""
        # (B, C, 34) -> (B, 34, C) -> (B, 34, d)
        x = self.proj(obs.transpose(1, 2))

        # Split into 3 suits (each 9 tiles) and honors (7 tiles)
        suits = x[:, :27, :]  # (B, 27, d)
        honors = x[:, 27:, :]  # (B, 7, d)

        bsz, _, d = suits.shape
        # Reshape into (B * 3, d, 9) so conv never crosses 9m->1p or 9p->1s boundaries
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

        g_tok = self.global_token.expand(bsz, -1, -1) + self.global_proj(tiles.mean(dim=1, keepdim=True))
        return torch.cat([g_tok, tiles], dim=1)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer Encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class MapleNet(nn.Module):
    """MapleNet: Actor + Belief + Local Value network over 35 tokens (GLOBAL + 34 tiles)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.stem = SuitAwareStem(cfg.obs_channels, d, dropout=cfg.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Tile-aligned discard head for actions 0..33
        self.discard_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Aka-5 residual delta head for actions 34..36 (5mr, 5pr, 5sr)
        self.aka_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Global non-discard actions 37..45 (riichi, chi_l/m/h, pon, kan, agari, ryukyoku, pass)
        self.global_action_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 9),
        )

        # Auxiliary Belief Head: opponent tenpai (3) & waits (3, 34)
        self.opp_queries = nn.Parameter(torch.zeros(1, 3, d))
        nn.init.normal_(self.opp_queries, std=0.02)
        self.opp_ctx_proj = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
        )
        self.tenpai_head = nn.Linear(d, 1)
        self.waits_tile_proj = nn.Linear(d, d)
        self.waits_opp_proj = nn.Linear(d, d)

        # Local value head (optional for inference-time search)
        self.value_head = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        self.register_buffer("aka_idx", torch.tensor(AKA_TILE_INDICES, dtype=torch.long), persistent=False)

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (h_global: (B, d), h_tiles: (B, 34, d))."""
        x = self.stem(obs)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return x[:, 0, :], x[:, 1:, :]

    def forward(
        self,
        obs: torch.Tensor,
        masks: torch.Tensor | None = None,
        return_belief: bool = True,
        return_value: bool = False,
    ) -> dict[str, torch.Tensor]:
        h_global, h_tiles = self.encode(obs)
        bsz = obs.shape[0]

        g_exp = h_global.unsqueeze(1).expand(-1, NUM_TILES, -1)
        tile_feat = torch.cat([h_tiles, g_exp], dim=-1)  # (B, 34, 2d)
        discard_logits = self.discard_head(tile_feat).squeeze(-1)  # (B, 34)

        aka_tiles = h_tiles[:, self.aka_idx, :]  # (B, 3, d)
        aka_feat = torch.cat([aka_tiles, h_global.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
        aka_logits = discard_logits[:, self.aka_idx] + self.aka_head(aka_feat).squeeze(-1)  # (B, 3)

        pooled = torch.cat([h_global, h_tiles.mean(dim=1), h_tiles.max(dim=1).values], dim=-1)
        other_logits = self.global_action_head(pooled)  # (B, 9)

        logits = torch.cat([discard_logits, aka_logits, other_logits], dim=-1).float()  # (B, 46)
        if masks is not None:
            logits = logits.masked_fill(~masks.bool(), -1e9)

        out: dict[str, torch.Tensor] = {"logits": logits}

        if return_belief:
            opp_q = self.opp_queries.expand(bsz, -1, -1)
            opp_ctx = self.opp_ctx_proj(
                torch.cat([opp_q, h_global.unsqueeze(1).expand(-1, 3, -1)], dim=-1)
            )  # (B, 3, d)
            tenpai_logits = self.tenpai_head(opp_ctx).squeeze(-1)  # (B, 3)

            # Bilinear-like dot product between opponent context and each tile token
            o_proj = self.waits_opp_proj(opp_ctx)  # (B, 3, d)
            t_proj = self.waits_tile_proj(h_tiles)  # (B, 34, d)
            waits_logits = torch.einsum("bod,btd->bot", o_proj, t_proj) / (self.cfg.d_model ** 0.5)
            out["tenpai_logits"] = tenpai_logits
            out["waits_logits"] = waits_logits

        if return_value:
            v_feat = torch.cat([h_global, h_tiles.mean(dim=1)], dim=-1)
            out["value"] = self.value_head(v_feat).squeeze(-1)

        return out


class OracleCritic(nn.Module):
    """Asymmetric RL Critic seeing both observable obs and oracle invisible_obs.

    Predicts both macro rank-pt return (`value`) and auxiliary within-kyoku score
    outcome (`round_score`) to stabilize micro/macro representation learning.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.obs_channels + cfg.oracle_channels
        d = cfg.critic_d_model
        self.stem = SuitAwareStem(in_ch, d, dropout=cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d, cfg.critic_n_heads, cfg.critic_d_ff, dropout=cfg.dropout)
                for _ in range(cfg.critic_n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)
        self.value_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.round_score_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(
        self,
        obs: torch.Tensor,
        invisible_obs: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([obs, invisible_obs], dim=1)  # (B, 1012 + 217, 34)
        x = self.stem(x_in)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        h_global = x[:, 0, :]
        h_mean = x[:, 1:, :].mean(dim=1)
        feat = torch.cat([h_global, h_mean], dim=-1)
        v_pt = self.value_head(feat).squeeze(-1)
        if return_aux:
            v_score = self.round_score_head(feat).squeeze(-1)
            return v_pt, v_score
        return v_pt


TileTokenTransformer = MapleNet


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def build_actor_critic(preset: Literal["default", "small", "tiny"] = "default") -> tuple[MapleNet, OracleCritic, ModelConfig]:
    cfg = ModelConfig.from_preset(preset)
    return MapleNet(cfg), OracleCritic(cfg), cfg
