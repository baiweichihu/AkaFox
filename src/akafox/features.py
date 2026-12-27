"""Feature constants and belief-target extraction aligned with libriichi v4."""

from __future__ import annotations

import numpy as np
import torch

OBS_VERSION: int = 4
OBS_CHANNELS: int = 1012
ORACLE_OBS_CHANNELS: int = 217
NUM_TILES: int = 34
ACTION_SPACE: int = 46
GRP_DIM: int = 7

# Standard Tenhou Houou hanchan rank pt
TENHOU_PT: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0)

# Layout of opponent blocks inside libriichi invisible_obs (v2/v3/v4):
# Each of the 3 opponents occupies 17 rows:
#   0..4  : tehai (4)
#   4..7  : akas_in_hand (3)
#   7..14 : shanten one-hot for 0..=6 (row +7 is shanten == 0, i.e. tenpai)
#   14    : shanten / 6.0
#   15    : waits (34 tiles)
#   16    : at_furiten
_OPP_STRIDE = 17
_OPP_AKAS_SLICES = tuple(slice(4 + i * _OPP_STRIDE, 7 + i * _OPP_STRIDE) for i in range(3))
_OPP_TENPAI_ROWS = (7, 7 + _OPP_STRIDE, 7 + 2 * _OPP_STRIDE)
_OPP_SHANTEN_NORM_ROWS = (14, 14 + _OPP_STRIDE, 14 + 2 * _OPP_STRIDE)
_OPP_WAITS_ROWS = (15, 15 + _OPP_STRIDE, 15 + 2 * _OPP_STRIDE)
_OPP_FURITEN_ROWS = (16, 16 + _OPP_STRIDE, 16 + 2 * _OPP_STRIDE)

# Critical-decision bitmask flags stored in v2 shard `critical_mask.npy`
CRIT_OPP_TENPAI: int = 1 << 0       # At least one opponent is tenpai
CRIT_NON_DISCARD_LEGAL: int = 1 << 1  # Riichi / Chi / Pon / Kan / Agari is legal
CRIT_EXPERT_NON_DISCARD: int = 1 << 2  # Expert selected a non-discard action
CRIT_HIGH_OPP_THREAT: int = 1 << 3  # Max opponent threat >= 0.65

# Tile metadata for structured embeddings:
# 0..8: 1m..9m, 9..17: 1p..9p, 18..26: 1s..9s, 27..33: E, S, W, N, P, F, C
TILE_SUIT_IDS: tuple[int, ...] = tuple(
    [0] * 9 + [1] * 9 + [2] * 9 + [3] * 7
)
# Rank id: 0..8 for 1..9 in suits; 9..15 for E, S, W, N, P, F, C
TILE_RANK_IDS: tuple[int, ...] = tuple(
    list(range(9)) * 3 + list(range(9, 16))
)

AKA_TILE_INDICES: tuple[int, int, int] = (4, 13, 22)  # 5m, 5p, 5s


def extract_belief_targets(invisible_obs: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Extract (tenpai, waits) ground-truth targets from libriichi invisible_obs.

    Args:
        invisible_obs: Array/tensor of shape (..., 217, 34).

    Returns:
        tenpai: float32 array of shape (..., 3) with values in {0.0, 1.0}.
        waits: float32 array of shape (..., 3, 34) with values in {0.0, 1.0}.
    """
    if isinstance(invisible_obs, torch.Tensor):
        arr = invisible_obs.detach().cpu().numpy()
    else:
        arr = np.asarray(invisible_obs)

    tenpai = (arr[..., list(_OPP_TENPAI_ROWS), 0] > 0.5).astype(np.float32)
    waits = (arr[..., list(_OPP_WAITS_ROWS), :] > 0.5).astype(np.float32)
    # Only consider waits meaningful when opponent is tenpai
    waits = waits * tenpai[..., :, None]
    return tenpai, waits


def extract_belief_and_threat_targets(
    invisible_obs: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Stage-1 opponent perception ground-truth targets from libriichi invisible_obs.

    Returns:
        tenpai:       (..., 3) float32 in {0.0, 1.0}
        waits:        (..., 3, 34) float32 in {0.0, 1.0} (masked by tenpai)
        opp_progress: (..., 3) float32 in [0.0, 1.0] (`1 - shanten / 6`, 1.0 = tenpai)
        opp_threat:   (..., 3) float32 in [0.0, 1.0] composite opponent hand strength/danger
                      combining shanten progress, tenpai, hidden akas, wait width, and furiten.
    """
    if isinstance(invisible_obs, torch.Tensor):
        arr = invisible_obs.detach().cpu().numpy()
    else:
        arr = np.asarray(invisible_obs)

    tenpai, waits = extract_belief_targets(arr)
    sh_norm = np.clip(arr[..., list(_OPP_SHANTEN_NORM_ROWS), 0].astype(np.float32), 0.0, 1.0)
    opp_progress = np.clip(1.0 - sh_norm, 0.0, 1.0).astype(np.float32)

    akas_sum = np.stack(
        [(arr[..., sl, 0] > 0.5).sum(axis=-1) for sl in _OPP_AKAS_SLICES],
        axis=-1,
    ).astype(np.float32)
    aka_bonus = np.clip(akas_sum / 3.0, 0.0, 1.0)
    waits_width = np.clip(waits.sum(axis=-1) / 4.0, 0.0, 1.0)
    furiten = (arr[..., list(_OPP_FURITEN_ROWS), 0] > 0.5).astype(np.float32)

    opp_threat = np.clip(
        0.45 * opp_progress
        + 0.30 * tenpai
        + 0.15 * aka_bonus
        + 0.10 * (tenpai * waits_width)
        - 0.15 * furiten,
        0.0,
        1.0,
    ).astype(np.float32)
    return tenpai, waits, opp_progress, opp_threat


def compute_critical_mask(
    masks: np.ndarray,
    actions: np.ndarray,
    tenpai: np.ndarray,
    opp_threat: np.ndarray,
) -> np.ndarray:
    """Computes uint8 critical-decision bitmask for targeted weighting & diagnostics."""
    n = actions.shape[0]
    flags = np.zeros(n, dtype=np.uint8)
    flags |= ((tenpai > 0.5).any(axis=-1).astype(np.uint8) * CRIT_OPP_TENPAI)
    flags |= (masks[:, 37:44].any(axis=-1).astype(np.uint8) * CRIT_NON_DISCARD_LEGAL)
    flags |= ((actions >= 37).astype(np.uint8) * CRIT_EXPERT_NON_DISCARD)
    flags |= ((opp_threat.max(axis=-1) >= 0.65).astype(np.uint8) * CRIT_HIGH_OPP_THREAT)
    return flags


def compute_bot_rating_weight(
    rating: float,
    total_games: int,
    *,
    min_rating: float = 1880.0,
    min_games: int = 50,
    anchor_rating: float = 1920.0,
    rating_temp: float = 35.0,
    min_weight: float = 0.25,
    max_weight: float = 3.0,
) -> float:
    """Computes smooth monotonic supervision weight from a bot's RiichiLab rating.

    Returns 0.0 for bots below `min_rating` or `min_games`.
    """
    if total_games < min_games or rating < min_rating:
        return 0.0
    raw = float(np.exp((rating - anchor_rating) / max(rating_temp, 1.0)))
    return float(np.clip(raw, min_weight, max_weight))
