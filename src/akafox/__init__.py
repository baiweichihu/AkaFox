"""AkaFox: Riichi Mahjong AI powered by MapleNet."""

from .features import (
    ACTION_SPACE,
    GRP_DIM,
    NUM_TILES,
    OBS_VERSION,
    OBS_CHANNELS,
    ORACLE_OBS_CHANNELS,
    TENHOU_PT,
    extract_belief_targets,
)
from .grp import GlobalRewardPredictor, grp_expected_pt
from .model import MapleNet, OracleCritic, TileTokenTransformer, build_actor_critic

__all__ = [
    "ACTION_SPACE",
    "GRP_DIM",
    "NUM_TILES",
    "OBS_VERSION",
    "OBS_CHANNELS",
    "ORACLE_OBS_CHANNELS",
    "TENHOU_PT",
    "GlobalRewardPredictor",
    "MapleNet",
    "OracleCritic",
    "TileTokenTransformer",
    "build_actor_critic",
    "extract_belief_targets",
    "grp_expected_pt",
]
