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
_OPP_TENPAI_ROWS = (7, 7 + _OPP_STRIDE, 7 + 2 * _OPP_STRIDE)
_OPP_WAITS_ROWS = (15, 15 + _OPP_STRIDE, 15 + 2 * _OPP_STRIDE)
_OPP_FURITEN_ROWS = (16, 16 + _OPP_STRIDE, 16 + 2 * _OPP_STRIDE)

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
