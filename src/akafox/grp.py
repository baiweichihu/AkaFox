"""Global Reward Predictor (GRP) and Potential-Based Reward Shaping (PBRS)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import TENHOU_PT

# Engineered kyoku feature dimension per POV seat:
#   grand_kyoku one-hot (16: E1..W4+) + rel_oya one-hot (4) +
#   honba/10 (1) + kyotaku/10 (1) + rel_scores/10k (4) +
#   score_diffs_to_self (3) + current_rank one-hot (4) +
#   is_all_last_or_later (1) + progress (1) = 35 dims
GRP_ENGINEERED_DIM = 35


def encode_grp_state(
    grand_kyoku: np.ndarray,
    honba: np.ndarray,
    kyotaku: np.ndarray,
    scores: np.ndarray,
    player_id: np.ndarray | int,
) -> np.ndarray:
    """Encode kyoku boundary states into seat-relative features of shape (N, 35).

    Args:
        grand_kyoku: (N,) int array, 0=E1 .. 3=E4, 4=S1 .. 7=S4, 8+=W1..
        honba: (N,) float/int array.
        kyotaku: (N,) float/int array.
        scores: (N, 4) float array in raw points (e.g. 25000) OR in 10k units if <= 100.
        player_id: int or (N,) int array in {0, 1, 2, 3}.
    """
    gk = np.asarray(grand_kyoku, dtype=np.int64).reshape(-1)
    n = gk.shape[0]
    hb = np.asarray(honba, dtype=np.float32).reshape(n)
    kt = np.asarray(kyotaku, dtype=np.float32).reshape(n)
    sc = np.asarray(scores, dtype=np.float32).reshape(n, 4)
    # Normalize to 10k units if given in raw points
    if np.abs(sc).max() > 100.0 if n > 0 else False:
        sc = sc / 10000.0

    if isinstance(player_id, (int, np.integer)):
        pid = np.full(n, int(player_id), dtype=np.int64)
    else:
        pid = np.asarray(player_id, dtype=np.int64).reshape(n)

    feat = np.zeros((n, GRP_ENGINEERED_DIM), dtype=np.float32)
    idx = 0

    # 1. grand_kyoku one-hot (capped at 15)
    gk_c = np.clip(gk, 0, 15)
    feat[np.arange(n), idx + gk_c] = 1.0
    idx += 16

    # 2. relative oya: (oya - pid) % 4, where oya == gk % 4
    oya = gk % 4
    rel_oya = (oya - pid) % 4
    feat[np.arange(n), idx + rel_oya] = 1.0
    idx += 4

    # 3. honba, kyotaku
    feat[:, idx] = np.clip(hb, 0.0, 20.0) / 10.0
    feat[:, idx + 1] = np.clip(kt, 0.0, 20.0) / 10.0
    idx += 2

    # 4. scores rotated so index 0 is POV player
    rel_idx = (pid[:, None] + np.arange(4)[None, :]) % 4
    rel_scores = np.take_along_axis(sc, rel_idx, axis=1)
    feat[:, idx : idx + 4] = (rel_scores - 2.5) / 2.5
    idx += 4

    # 5. score diffs relative to self
    feat[:, idx : idx + 3] = (rel_scores[:, 1:] - rel_scores[:, :1]) / 2.5
    idx += 3

    # 6. current rank of self (tie-broken by seat index from E1 oya == 0)
    # Higher score is better; earlier seat (smaller player_id) wins ties
    tie_adjusted = sc - np.arange(4, dtype=np.float32)[None, :] * 1e-5
    order = np.argsort(-tie_adjusted, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(n)[:, None], order] = np.arange(4)[None, :]
    self_rank = ranks[np.arange(n), pid]
    feat[np.arange(n), idx + self_rank] = 1.0
    idx += 4

    # 7. all-last or West entry flag & game progress
    feat[:, idx] = (gk >= 7).astype(np.float32)
    feat[:, idx + 1] = np.clip(gk.astype(np.float32) / 8.0, 0.0, 1.5)
    idx += 2

    assert idx == GRP_ENGINEERED_DIM
    return feat


class GlobalRewardPredictor(nn.Module):
    """Predicts final 4-rank distribution given kyoku-boundary state."""

    def __init__(self, in_dim: int = GRP_ENGINEERED_DIM, hidden_dim: int = 128, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.inference_mode()
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=-1)


def grp_expected_pt(
    model: GlobalRewardPredictor,
    grand_kyoku: np.ndarray | Sequence[int],
    honba: np.ndarray | Sequence[int],
    kyotaku: np.ndarray | Sequence[int],
    scores: np.ndarray,
    player_id: np.ndarray | int,
    pt_table: Sequence[float] = TENHOU_PT,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute potential Phi(s_k, player_id) = E[final_pt | s_k]."""
    feat = encode_grp_state(
        np.asarray(grand_kyoku),
        np.asarray(honba),
        np.asarray(kyotaku),
        np.asarray(scores),
        player_id,
    )
    if device is None:
        device = next(model.parameters()).device
    with torch.inference_mode():
        t = torch.from_numpy(feat).to(device=device, dtype=torch.float32)
        probs = model.predict_probs(t).cpu().numpy()
    pts = np.asarray(pt_table, dtype=np.float32).reshape(1, 4)
    return (probs * pts).sum(axis=-1).astype(np.float32)
