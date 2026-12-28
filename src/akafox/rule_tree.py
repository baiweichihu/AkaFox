"""Interpretable, zero-neural-parameter Rule Tree engine & feature decoder for Riichi Mahjong.

Decodes human-readable mahjong signals directly from `libriichi` v4 observations
(`1012 x 34` float32) + legal action masks (`46,` bool), matching the exact layout
verified against `third_party/Mortal/libriichi/src/state/obs_repr.rs`.

Architecture (compact, transparent, <120 scalar parameters total):
  Priority 0: Kan tile selection (`at_kan_select`)
  Priority 1: Hora (Agari) & Kyushu Kyuhai (Ryukyoku)
  Priority 2: Riichi Decision Tree (depth <= 3, <= 8 leaves)
  Priority 3: Reaction Calls — Pon / Chi Trees (depth <= 4) + Yaku guard + smart Chi variant
  Priority 3b: Own-turn Ankan / Kakan Tree (depth <= 2)
  Priority 4: Threat Response —
      - If own Riichi already declared: ALWAYS pick best Attack wait (never fold on riichi discard!)
      - If opponent Riichi & a 100% safe `keep_shanten` tile exists: play best-EV safe `keep_shanten` tile!
      - Else if opponent Riichi (genuine Push vs Fold conflict): evaluate Push/Fold Rule Tree (depth <= 3)
        -> Betaori (strict safety hierarchy) / Mawashi (blended) / Push (attack)
      - Else if threatening open opponent (>=2 melds, late game, shanten>=1): mild defensive blend
  Priority 5: Compact Linear Discard Utility (Attack SP-active / Attack Early-hand / Strict Defense)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Action space constants (libriichi v4, 46 actions)
# ---------------------------------------------------------------------------
ACTION_RIICHI = 37
ACTION_CHI_LOW = 38
ACTION_CHI_MID = 39
ACTION_CHI_HIGH = 40
ACTION_PON = 41
ACTION_KAN = 42
ACTION_AGARI = 43
ACTION_RYUKYOKU = 44
ACTION_PASS = 45

CHI_ACTIONS = (ACTION_CHI_LOW, ACTION_CHI_MID, ACTION_CHI_HIGH)
CALL_ACTIONS = (ACTION_CHI_LOW, ACTION_CHI_MID, ACTION_CHI_HIGH, ACTION_PON, ACTION_KAN)

# ---------------------------------------------------------------------------
# Exact libriichi v4 observation channel indices (1012 x 34)
# ---------------------------------------------------------------------------
CH_TEHAI = slice(0, 4)
CH_AKAS = slice(4, 7)
CH_SCORES_100K = (7, 9, 11, 13)
CH_RANK = slice(15, 19)
CH_KYOKU = slice(19, 23)
CH_HONBA = 23
CH_KYOTAKU = 24
CH_BAKAZE = 25
CH_JIKAZE = 26
CH_ROUND_PROG = 27
CH_DORA_IND = slice(28, 32)
CH_SELF_KAWA_REC = 131
CH_OPP_KAWA_BASE = 132
OPP_KAWA_STRIDE = 195
OPP_REC_OFFSET = 192
OPP_TEDASHI_REC_OFFSET = 193
OPP_RIICHI_REC_OFFSET = 194
CH_TILES_LEFT = 717
CH_DORAS_OWNED = slice(718, 722)
CH_DORAS_UNSEEN = 722
CH_KAWA_OVERVIEW_BASE = 723
CH_FUURO_OVERVIEW_BASE = 751
CH_ANKAN_OVERVIEW = slice(831, 835)
CH_TILES_SEEN = 835
CH_RIICHI_SUTEHAI_BASE = 845
CH_RIICHI_DECLARED = slice(854, 857)
CH_RIICHI_ACCEPTED = slice(857, 860)
CH_WAITS = 860
CH_AT_FURITEN = 861
CH_SHANTEN = slice(862, 869)
CH_SELF_RIICHI_ACC = 869
CH_AT_KAN_SELECT = 870
CH_LAST_KAWA_TILE = 871
CH_LAST_KAWA_AKA = 872
CH_LAST_KAWA_DORA = 873
CH_CAN_DISCARD_TILES = 874
CH_KEEP_SHANTEN = 875
CH_NEXT_SHANTEN = 876
CH_UNCOND_TENPAI = 877
CH_SELF_RIICHI_DECL = 878
CH_CAN_RIICHI = 879
CH_CAN_CHI = slice(880, 883)
CH_CAN_PON = 883
CH_CAN_DAIMINKAN = 884
CH_CAN_ANKAN = 885
CH_CAN_KAKAN = 886
CH_CAN_AGARI = 887
CH_CAN_RYUKYOKU = 888
CH_MAX_EV_100K = 889
CH_MAX_EV_30K = 890
CH_REQ_KEEP = slice(891, 925)
CH_REQ_DOWN = slice(925, 959)
CH_MAX_UKEIRE_TID = 959
CH_REQ_NON_DISCARD = 960
CH_SP_TENPAI_0 = 961
CH_SP_WIN_0 = 978
CH_SP_EV_0 = 995

TILE_IS_HONOR = np.array([1.0 if t >= 27 else 0.0 for t in range(34)], dtype=np.float32)
TILE_IS_TERMINAL = np.array(
    [1.0 if (t < 27 and (t % 9 in (0, 8))) else 0.0 for t in range(34)], dtype=np.float32
)
TILE_IS_SIMPLE = 1.0 - np.maximum(TILE_IS_HONOR, TILE_IS_TERMINAL)
_RANK_DANGER = (0.28, 0.48, 0.72, 0.92, 1.00, 0.92, 0.72, 0.48, 0.28)
TILE_BASE_DANGER = np.array(
    [_RANK_DANGER[t % 9] if t < 27 else 0.35 for t in range(34)], dtype=np.float32
)

NEXT_DORA = np.zeros(34, dtype=np.int64)
for _t in range(34):
    if _t < 27:
        NEXT_DORA[_t] = (_t // 9) * 9 + ((_t % 9 + 1) % 9)
    elif _t < 31:
        NEXT_DORA[_t] = 27 + ((_t - 27 + 1) % 4)
    else:
        NEXT_DORA[_t] = 31 + ((_t - 31 + 1) % 3)


STATE_FEATURE_NAMES = [
    "shanten",
    "tiles_left",
    "turn",
    "is_oya",
    "bakaze_south",
    "round_prog",
    "my_rank",
    "my_score_k",
    "gap_to_1st_k",
    "gap_to_4th_k",
    "my_doras",
    "my_melds",
    "n_opp_riichi",
    "opp_riichi_oya",
    "n_opp_open2",
    "max_opp_melds",
    "max_ev_k",
    "max_win_prob",
    "max_tenpai_prob",
    "best_ukeire_live",
    "waits_live",
    "at_furiten",
    "has_uncond_tenpai",
    "has_genbutsu",
    "has_safe_keep_shanten",
    "best_safety_score",
]

CALL_FEATURE_NAMES = STATE_FEATURE_NAMES + [
    "can_pon",
    "can_chi",
    "called_is_required",
    "called_is_yakuhai",
    "called_is_dora",
    "called_is_aka",
    "hand_non_simple_cnt",
    "already_has_yaku",
    "called_tile_is_simple",
    "cur_hand_win_prob",
    "cur_hand_ev_k",
]

ATTACK_TILE_FEATURES = [
    "ev_rel",
    "win_prob",
    "tenpai_prob",
    "keep_shanten",
    "ukeire_live",
    "is_max_ukeire",
    "uncond_tenpai",
    "is_dora",
    "is_aka",
    "is_honor",
    "is_terminal",
    "is_yakuhai",
    "hand_count",
    "adj1_count",
    "adj2_count",
    "safety_score",
]

# Pure safety features for strict Betaori (NO ev_rel overriding safety!)
DEFENSE_TILE_FEATURES = [
    "genbutsu_all",
    "genbutsu_frac",
    "kabe_no_chance",
    "kabe_one_chance",
    "suji_outer",
    "suji_inner",
    "suji_half",
    "honor_dead",
    "honor_seen2",
    "base_danger",
    "is_dora",
    "is_aka",
    "opp_open_genbutsu",
    "keep_shanten",
    "ev_rel",
]

PURE_DEFENSE_FEATURE_MASK = [
    1.0,  # genbutsu_all
    1.0,  # genbutsu_frac
    1.0,  # kabe_no_chance
    1.0,  # kabe_one_chance
    1.0,  # suji_outer
    1.0,  # suji_inner
    1.0,  # suji_half
    1.0,  # honor_dead
    1.0,  # honor_seen2
    1.0,  # base_danger
    1.0,  # is_dora
    1.0,  # is_aka
    1.0,  # opp_open_genbutsu
    0.0,  # keep_shanten -> controlled explicitly as tiny tie-breaker
    0.0,  # ev_rel -> NEVER override safety during Betaori!
]


def _compute_suji_and_kabe(
    opp_genbutsu_list: list[np.ndarray],
    tiles_seen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes outer/inner/half suji vs all active threats and kabe (no/one-chance)."""
    suji_outer = np.ones(34, dtype=np.float32)
    suji_inner = np.ones(34, dtype=np.float32)
    suji_half = np.ones(34, dtype=np.float32)

    if not opp_genbutsu_list:
        suji_outer[:] = 0.0
        suji_inner[:] = 0.0
        suji_half[:] = 0.0
    else:
        for gb in opp_genbutsu_list:
            so = np.zeros(34, dtype=np.float32)
            si = np.zeros(34, dtype=np.float32)
            sh = np.zeros(34, dtype=np.float32)
            for s in range(3):
                b = s * 9
                if gb[b + 3] > 0.5:
                    so[b + 0] = 1.0
                    so[b + 6] = 1.0
                if gb[b + 4] > 0.5:
                    so[b + 1] = 1.0
                    so[b + 7] = 1.0
                if gb[b + 5] > 0.5:
                    so[b + 2] = 1.0
                    so[b + 8] = 1.0
                c0, c6 = gb[b + 0] > 0.5, gb[b + 6] > 0.5
                if c0 and c6:
                    si[b + 3] = 1.0
                elif c0 or c6:
                    sh[b + 3] = 1.0
                c1, c7 = gb[b + 1] > 0.5, gb[b + 7] > 0.5
                if c1 and c7:
                    si[b + 4] = 1.0
                elif c1 or c7:
                    sh[b + 4] = 1.0
                c2, c8 = gb[b + 2] > 0.5, gb[b + 8] > 0.5
                if c2 and c8:
                    si[b + 5] = 1.0
                elif c2 or c8:
                    sh[b + 5] = 1.0
            suji_outer *= so
            suji_inner *= si
            suji_half *= np.maximum(si, sh)

    kabe_no = np.zeros(34, dtype=np.float32)
    kabe_one = np.zeros(34, dtype=np.float32)
    for s in range(3):
        b = s * 9
        if tiles_seen[b + 1] >= 3.5:
            kabe_no[b + 0] = 1.0
        elif tiles_seen[b + 1] >= 2.5:
            kabe_one[b + 0] = 1.0
        if tiles_seen[b + 2] >= 3.5:
            kabe_no[b + 0] = 1.0
            kabe_no[b + 1] = 1.0
        elif tiles_seen[b + 2] >= 2.5:
            kabe_one[b + 0] = 1.0
            kabe_one[b + 1] = 1.0
        if tiles_seen[b + 3] >= 3.5:
            kabe_no[b + 1] = 1.0
            kabe_no[b + 2] = 1.0
        elif tiles_seen[b + 3] >= 2.5:
            kabe_one[b + 2] = 1.0
        if tiles_seen[b + 7] >= 3.5:
            kabe_no[b + 8] = 1.0
        elif tiles_seen[b + 7] >= 2.5:
            kabe_one[b + 8] = 1.0
        if tiles_seen[b + 6] >= 3.5:
            kabe_no[b + 8] = 1.0
            kabe_no[b + 7] = 1.0
        elif tiles_seen[b + 6] >= 2.5:
            kabe_one[b + 8] = 1.0
            kabe_one[b + 7] = 1.0
        if tiles_seen[b + 5] >= 3.5:
            kabe_no[b + 7] = 1.0
            kabe_no[b + 6] = 1.0
        elif tiles_seen[b + 5] >= 2.5:
            kabe_one[b + 6] = 1.0

    return suji_outer, suji_inner, suji_half, kabe_no, kabe_one


def decode_obs_context(obs: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Extracts all interpretable state, call, and per-tile features from v4 obs."""
    tehai = obs[CH_TEHAI].sum(axis=0)
    tiles_seen = np.clip(obs[CH_TILES_SEEN] * 4.0, 0.0, 4.0)
    unseen = np.clip(4.0 - tiles_seen, 0.0, 4.0)

    scores_k = [float(obs[r, 0]) * 100.0 for r in CH_SCORES_100K]
    my_score_k = scores_k[0]
    my_rank = float(int(np.argmax(obs[CH_RANK, 0])) + 1)
    gap_to_1st_k = my_score_k - max(scores_k)
    gap_to_4th_k = my_score_k - min(scores_k)

    bakaze_tid = int(np.argmax(obs[CH_BAKAZE]))
    jikaze_tid = int(np.argmax(obs[CH_JIKAZE]))
    bakaze_south = 1.0 if bakaze_tid >= 28 else 0.0
    is_oya = 1.0 if jikaze_tid == 27 else 0.0
    round_prog = float(obs[CH_ROUND_PROG, 0]) * 7.0

    tiles_left = float(obs[CH_TILES_LEFT, 0]) * 69.0
    turn = max(0.0, (69.0 - tiles_left) / 4.0)
    shanten = float(int(np.argmax(obs[CH_SHANTEN, 0])))
    my_doras = float(obs[CH_DORAS_OWNED][0, 0]) * 12.0

    dora_ind_counts = obs[CH_DORA_IND].sum(axis=0)
    dora_mult = np.zeros(34, dtype=np.float32)
    for ind_t in np.nonzero(dora_ind_counts > 0.5)[0]:
        dora_mult[NEXT_DORA[ind_t]] += dora_ind_counts[ind_t]
    is_dora_tile = (dora_mult > 0.5).astype(np.float32)

    is_yakuhai = np.zeros(34, dtype=np.float32)
    is_yakuhai[31:34] = 1.0
    if 27 <= bakaze_tid <= 30:
        is_yakuhai[bakaze_tid] = 1.0
    if 27 <= jikaze_tid <= 30:
        is_yakuhai[jikaze_tid] = 1.0

    # Open melds count, dora count, and Honitsu (flush) threat detection per opponent
    melds_per_player = []
    opp_honitsu_suit_danger = np.zeros(34, dtype=np.float32)
    opp_doras = [float(obs[CH_DORAS_OWNED][1 + q, 0]) * 12.0 for q in range(3)]
    for p in range(4):
        base = CH_FUURO_OVERVIEW_BASE + p * 20
        cnt = 0
        meld_mask = np.zeros(34, dtype=np.float32)
        for m in range(4):
            m_sum = obs[base + m * 5 : base + m * 5 + 4].sum(axis=0)
            if m_sum.sum() > 0.5:
                cnt += 1
                meld_mask += m_sum
        melds_per_player.append(cnt)
        # If an opponent has >=2 open melds and ALL meld number tiles lie in a single suit -> Honitsu/Chinitsu alert!
        if p >= 1 and cnt >= 2:
            suit_hits = [meld_mask[s * 9 : (s + 1) * 9].sum() > 0.5 for s in range(3)]
            if sum(suit_hits) == 1:
                flush_s = suit_hits.index(True)
                opp_honitsu_suit_danger[flush_s * 9 : (flush_s + 1) * 9] = 1.0
                # Also flag honors slightly if they have honor melds
                if meld_mask[27:34].sum() > 0.5:
                    opp_honitsu_suit_danger[27:34] = np.maximum(opp_honitsu_suit_danger[27:34], 0.5)
    my_melds = float(melds_per_player[0])
    opp_melds = melds_per_player[1:]
    n_opp_open2 = float(sum(1 for c in opp_melds if c >= 2))
    max_opp_melds = float(max(opp_melds))
    max_opp_open_doras = float(max((opp_doras[q] for q in range(3) if opp_melds[q] >= 2), default=0.0))

    riichi_flags = [
        bool(obs[854 + q, 0] > 0.5 or obs[857 + q, 0] > 0.5) for q in range(3)
    ]
    n_opp_riichi = float(sum(riichi_flags))
    opp_oya_q = {28: 2, 29: 1, 30: 0}.get(jikaze_tid, -1)
    opp_riichi_oya = 1.0 if (opp_oya_q >= 0 and riichi_flags[opp_oya_q]) else 0.0

    all_kawa_rec = [obs[CH_SELF_KAWA_REC]] + [
        obs[CH_OPP_KAWA_BASE + q * OPP_KAWA_STRIDE + OPP_REC_OFFSET] for q in range(3)
    ]
    max_any_kawa_rec = np.maximum.reduce(all_kawa_rec)

    riichi_genbutsu_list: list[np.ndarray] = []
    for q in range(3):
        if not riichi_flags[q]:
            continue
        k_ov = (obs[CH_KAWA_OVERVIEW_BASE + (q + 1) * 7] > 0.5).astype(np.float32)
        r_rec_row = obs[CH_OPP_KAWA_BASE + q * OPP_KAWA_STRIDE + OPP_RIICHI_REC_OFFSET]
        r_rec = float(r_rec_row.max())
        if r_rec > 1e-7:
            post_r = (max_any_kawa_rec >= r_rec - 1e-6).astype(np.float32)
            gb = np.maximum(k_ov, post_r)
        else:
            gb = k_ov
        riichi_genbutsu_list.append(gb)

    if riichi_genbutsu_list:
        genbutsu_all = np.minimum.reduce(riichi_genbutsu_list)
        genbutsu_frac = np.mean(riichi_genbutsu_list, axis=0).astype(np.float32)
    else:
        genbutsu_all = np.zeros(34, dtype=np.float32)
        genbutsu_frac = np.zeros(34, dtype=np.float32)

    open_gb_list = [
        (obs[CH_KAWA_OVERVIEW_BASE + (q + 1) * 7] > 0.5).astype(np.float32)
        for q in range(3)
        if opp_melds[q] >= 2
    ]
    opp_open_genbutsu = (
        np.mean(open_gb_list, axis=0).astype(np.float32)
        if open_gb_list
        else np.zeros(34, dtype=np.float32)
    )

    threat_gb_list = riichi_genbutsu_list if riichi_genbutsu_list else open_gb_list
    suji_outer, suji_inner, suji_half, kabe_no, kabe_one = _compute_suji_and_kabe(
        threat_gb_list, tiles_seen
    )

    honor_dead = (TILE_IS_HONOR * (tiles_seen >= 2.5)).astype(np.float32)
    honor_seen2 = (TILE_IS_HONOR * ((tiles_seen >= 1.5) & (tiles_seen < 2.5))).astype(np.float32)

    # Compact safety score per tile (used in attack tie-breaking and mawashi)
    safety_score = (
        3.0 * genbutsu_all
        + 1.5 * genbutsu_frac
        + 1.2 * honor_dead
        + 0.95 * kabe_no
        + 0.65 * suji_outer
        + 0.45 * suji_inner
        + 0.45 * honor_seen2
        + 0.30 * kabe_one
        + 0.25 * suji_half
        + 0.35 * opp_open_genbutsu
        - 0.80 * TILE_BASE_DANGER
        - 0.45 * is_dora_tile
    ).astype(np.float32)

    max_ev_k = float(obs[CH_MAX_EV_30K, 0]) * 30.0
    if max_ev_k >= 29.99:
        max_ev_k = float(obs[CH_MAX_EV_100K, 0]) * 100.0
    ev_rel = obs[CH_SP_EV_0]
    win_prob = obs[CH_SP_WIN_0]
    tenpai_prob = obs[CH_SP_TENPAI_0]
    keep_shanten = obs[CH_KEEP_SHANTEN]
    uncond_tenpai = obs[CH_UNCOND_TENPAI]
    is_max_ukeire = obs[CH_MAX_UKEIRE_TID]

    req_keep = obs[CH_REQ_KEEP]
    req_down = obs[CH_REQ_DOWN]
    ukeire_keep = req_keep @ unseen
    ukeire_down = req_down @ unseen
    ukeire_live = np.where(keep_shanten > 0.5, ukeire_keep, ukeire_down) / 36.0

    legal_disc_34 = np.zeros(34, dtype=bool)
    legal_disc_34[:] = mask[:34]
    if mask[34]:
        legal_disc_34[4] = True
    if mask[35]:
        legal_disc_34[13] = True
    if mask[36]:
        legal_disc_34[22] = True

    if legal_disc_34.any():
        max_win_prob = float(win_prob[legal_disc_34].max())
        max_tenpai_prob = float(tenpai_prob[legal_disc_34].max())
        best_ukeire_live = float(ukeire_live[legal_disc_34].max())
        has_genbutsu = float(genbutsu_all[legal_disc_34].max() > 0.5)
        has_safe_keep_shanten = float(
            np.any(legal_disc_34 & (keep_shanten > 0.5) & (genbutsu_all > 0.5))
        )
        best_safety = float(safety_score[legal_disc_34].max())
        has_uncond_tenpai = float(uncond_tenpai[legal_disc_34].max() > 0.5)
    else:
        max_win_prob = float(win_prob[0])
        max_tenpai_prob = float(tenpai_prob[0])
        best_ukeire_live = float((obs[CH_REQ_NON_DISCARD] @ unseen) / 36.0)
        has_genbutsu = 0.0
        has_safe_keep_shanten = 0.0
        best_safety = 0.0
        has_uncond_tenpai = 0.0

    waits_live = float((obs[CH_WAITS] @ unseen) / 16.0)
    at_furiten = float(obs[CH_AT_FURITEN, 0] > 0.5)

    state_vec = np.array(
        [
            shanten,
            tiles_left,
            turn,
            is_oya,
            bakaze_south,
            round_prog,
            my_rank,
            my_score_k,
            gap_to_1st_k,
            gap_to_4th_k,
            my_doras,
            my_melds,
            n_opp_riichi,
            opp_riichi_oya,
            n_opp_open2,
            max_opp_melds,
            max_ev_k,
            max_win_prob,
            max_tenpai_prob,
            best_ukeire_live,
            waits_live,
            at_furiten,
            has_uncond_tenpai,
            has_genbutsu,
            has_safe_keep_shanten,
            best_safety,
        ],
        dtype=np.float32,
    )

    called_tid = int(np.argmax(obs[CH_LAST_KAWA_TILE])) if obs[CH_LAST_KAWA_TILE].max() > 0.5 else -1
    called_is_required = float(obs[CH_REQ_NON_DISCARD, called_tid] > 0.5) if called_tid >= 0 else 0.0
    called_is_yakuhai = float(is_yakuhai[called_tid]) if called_tid >= 0 else 0.0
    called_is_dora = float(obs[CH_LAST_KAWA_DORA, 0] > 0.5)
    called_is_aka = float(obs[CH_LAST_KAWA_AKA, 0] > 0.5)
    called_is_simple = float(TILE_IS_SIMPLE[called_tid]) if called_tid >= 0 else 0.0

    my_fuuro_tiles = obs[CH_FUURO_OVERVIEW_BASE : CH_FUURO_OVERVIEW_BASE + 20]
    meld_tile_counts = np.zeros(34, dtype=np.float32)
    for m in range(4):
        meld_tile_counts += my_fuuro_tiles[m * 5 : m * 5 + 4].sum(axis=0)
    non_simple_cnt = float(((tehai + meld_tile_counts) * (1.0 - TILE_IS_SIMPLE)).sum())
    has_yakuhai_trip = bool(np.any(((tehai + meld_tile_counts) >= 2.5) & (is_yakuhai > 0.5)))
    already_has_yaku = float(has_yakuhai_trip or (non_simple_cnt <= 0.5))

    call_vec = np.concatenate(
        [
            state_vec,
            np.array(
                [
                    float(mask[ACTION_PON]),
                    float(mask[ACTION_CHI_LOW] or mask[ACTION_CHI_MID] or mask[ACTION_CHI_HIGH]),
                    called_is_required,
                    called_is_yakuhai,
                    called_is_dora,
                    called_is_aka,
                    non_simple_cnt,
                    already_has_yaku,
                    called_is_simple,
                    float(win_prob[0]),
                    max_ev_k,
                ],
                dtype=np.float32,
            ),
        ]
    )

    adj1 = np.zeros(34, dtype=np.float32)
    adj2 = np.zeros(34, dtype=np.float32)
    for s in range(3):
        b = s * 9
        for r in range(9):
            t = b + r
            if r >= 1:
                adj1[t] += tehai[t - 1]
            if r <= 7:
                adj1[t] += tehai[t + 1]
            if r >= 2:
                adj2[t] += tehai[t - 2]
            if r <= 6:
                adj2[t] += tehai[t + 2]

    legal_disc_actions = [a for a in range(37) if mask[a]]
    attack_mat = None
    defense_mat = None
    sp_active = bool(legal_disc_34.any() and float(ev_rel[legal_disc_34].max()) > 1e-6)
    if legal_disc_actions:
        atk_rows = []
        def_rows = []
        for a in legal_disc_actions:
            if a < 34:
                t = a
                is_aka = 0.0
            else:
                t = (4, 13, 22)[a - 34]
                is_aka = 1.0
            atk_rows.append(
                [
                    float(ev_rel[t]),
                    float(win_prob[t]),
                    float(tenpai_prob[t]),
                    float(keep_shanten[t]),
                    float(ukeire_live[t]),
                    float(is_max_ukeire[t]),
                    float(uncond_tenpai[t]),
                    float(is_dora_tile[t]),
                    is_aka,
                    float(TILE_IS_HONOR[t]),
                    float(TILE_IS_TERMINAL[t]),
                    float(is_yakuhai[t]),
                    float(tehai[t]),
                    float(adj1[t]),
                    float(adj2[t]),
                    float(safety_score[t]),
                ]
            )
            def_rows.append(
                [
                    float(genbutsu_all[t]),
                    float(genbutsu_frac[t]),
                    float(kabe_no[t]),
                    float(kabe_one[t]),
                    float(suji_outer[t]),
                    float(suji_inner[t]),
                    float(suji_half[t]),
                    float(honor_dead[t]),
                    float(honor_seen2[t]),
                    float(TILE_BASE_DANGER[t]),
                    float(is_dora_tile[t]),
                    is_aka,
                    float(opp_open_genbutsu[t]),
                    float(keep_shanten[t]),
                    float(ev_rel[t]),
                ]
            )
        attack_mat = np.asarray(atk_rows, dtype=np.float32)
        defense_mat = np.asarray(def_rows, dtype=np.float32)

    return {
        "state_vec": state_vec,
        "call_vec": call_vec,
        "legal_disc_actions": legal_disc_actions,
        "attack_mat": attack_mat,
        "defense_mat": defense_mat,
        "genbutsu_all": genbutsu_all,
        "keep_shanten": keep_shanten,
        "safety_score": safety_score,
        "is_dora_tile": is_dora_tile,
        "tehai": tehai,
        "called_tid": called_tid,
        "called_is_yakuhai": called_is_yakuhai > 0.5,
        "already_has_yaku": already_has_yaku > 0.5,
        "non_simple_cnt": non_simple_cnt,
        "has_safe_keep_shanten": has_safe_keep_shanten > 0.5,
        "has_uncond_tenpai": has_uncond_tenpai > 0.5,
        "self_riichi_declared": bool(obs[CH_SELF_RIICHI_DECL, 0] > 0.5),
        "sp_active": sp_active,
        "opp_honitsu_suit_danger": opp_honitsu_suit_danger,
        "max_opp_open_doras": max_opp_open_doras,
        "max_ev_k": max_ev_k,
        "max_win_prob": max_win_prob,
        "my_rank": int(my_rank),
        "round_prog": float(round_prog),
        "n_opp_riichi": int(n_opp_riichi),
        "max_opp_melds": int(max_opp_melds),
        "n_opp_open2": int(n_opp_open2),
        "shanten": int(shanten),
        "turn": float(turn),
        "at_kan_select": bool(obs[CH_AT_KAN_SELECT, 0] > 0.5),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Compact CART Decision Tree
# ---------------------------------------------------------------------------
class SimpleCartTree:
    """Compact CART decision tree with Gini impurity & optional sample weights."""

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 30,
        n_classes: int = 2,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.n_classes = n_classes
        self.feature_names: list[str] = []
        self.tree: dict[str, Any] = {}

    @staticmethod
    def _gini_weighted(counts: np.ndarray) -> float:
        total = float(counts.sum())
        if total <= 0.0:
            return 0.0
        probs = counts / total
        return float(1.0 - np.sum(probs * probs))

    def _fit_node(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, depth: int
    ) -> dict[str, Any]:
        n = len(y)
        counts = np.bincount(y, weights=w, minlength=self.n_classes).astype(np.float64)
        total_w = float(counts.sum())
        probs = (counts / max(total_w, 1e-12)).tolist()
        pred = int(np.argmax(counts))

        if (
            depth >= self.max_depth
            or n < 2 * self.min_samples_leaf
            or float(counts.max()) >= total_w - 1e-9
        ):
            return {
                "leaf": True,
                "pred": pred,
                "probs": [round(p, 3) for p in probs],
                "n": int(n),
            }

        parent_gini = self._gini_weighted(counts)
        best_gain = 1e-6
        best_f = -1
        best_t = 0.0

        for f in range(X.shape[1]):
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 20:
                qs = np.linspace(0.05, 0.95, 19)
                thresholds = np.unique(np.quantile(col, qs))
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0

            for t in thresholds:
                left = col <= t
                nl = int(np.sum(left))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                cl = np.bincount(y[left], weights=w[left], minlength=self.n_classes)
                cr = counts - cl
                wl = float(cl.sum())
                wr = float(cr.sum())
                g = (wl * self._gini_weighted(cl) + wr * self._gini_weighted(cr)) / max(total_w, 1e-12)
                gain = parent_gini - g
                if gain > best_gain:
                    best_gain = gain
                    best_f = f
                    best_t = float(t)

        if best_f < 0:
            return {
                "leaf": True,
                "pred": pred,
                "probs": [round(p, 3) for p in probs],
                "n": int(n),
            }

        left_mask = X[:, best_f] <= best_t
        return {
            "leaf": False,
            "feature": self.feature_names[best_f],
            "feature_idx": int(best_f),
            "threshold": round(best_t, 3),
            "n": int(n),
            "probs": [round(p, 3) for p in probs],
            "left": self._fit_node(X[left_mask], y[left_mask], w[left_mask], depth + 1),
            "right": self._fit_node(X[~left_mask], y[~left_mask], w[~left_mask], depth + 1),
        }

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
        sample_weight: np.ndarray | None = None,
    ) -> "SimpleCartTree":
        self.feature_names = list(feature_names)
        w = (
            np.ones(len(y), dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        self.tree = self._fit_node(X.astype(np.float32), y.astype(np.int64), w, 0)
        return self

    @classmethod
    def from_dict(cls, tree_dict: dict[str, Any], feature_names: list[str]) -> "SimpleCartTree":
        obj = cls()
        obj.feature_names = list(feature_names)
        obj.tree = tree_dict
        return obj

    def predict_node(self, x: np.ndarray) -> dict[str, Any]:
        node = self.tree
        while node and not node.get("leaf"):
            if x[node["feature_idx"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def predict_one(self, x: np.ndarray) -> int:
        node = self.predict_node(x)
        return int(node["pred"]) if node else 0

    def predict_proba_one(self, x: np.ndarray) -> list[float]:
        node = self.predict_node(x)
        return list(node.get("probs", [1.0, 0.0])) if node else [1.0, 0.0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.predict_one(row) for row in X], dtype=np.int64)

    def count_leaves(self) -> int:
        def _cnt(node: dict[str, Any]) -> int:
            if not node or node.get("leaf"):
                return 1
            return _cnt(node["left"]) + _cnt(node["right"])

        return _cnt(self.tree)

    def format_rules(self, labels: list[str]) -> list[str]:
        lines: list[str] = []

        def _walk(node: dict[str, Any], indent: int) -> None:
            pad = "  " * indent
            if node.get("leaf"):
                lbl = labels[node["pred"]] if node["pred"] < len(labels) else str(node["pred"])
                p_str = "/".join(f"{p:.2f}" for p in node.get("probs", []))
                lines.append(f"{pad}-> **{lbl}** (p=[{p_str}], n={node['n']})")
                return
            lines.append(f"{pad}- IF `{node['feature']} <= {node['threshold']}`:")
            _walk(node["left"], indent + 1)
            lines.append(f"{pad}- ELSE (`{node['feature']} > {node['threshold']}`):")
            _walk(node["right"], indent + 1)

        _walk(self.tree, 0)
        return lines


# ---------------------------------------------------------------------------
# Runnable Pure Rule-Tree Engine for libriichi.arena.OneVsThree
# ---------------------------------------------------------------------------
class RuleTreeEngine:
    """Pure interpretable Rule Tree engine (zero neural parameters)."""

    def __init__(
        self,
        ruleset: dict[str, Any],
        name: str = "akafox_rule_tree",
        enable_quick_eval: bool = True,
        enable_rule_based_agari_guard: bool = True,
    ) -> None:
        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = False
        self.version = 4
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard

        self.ruleset = ruleset
        self.riichi_tree = (
            SimpleCartTree.from_dict(ruleset["riichi_tree"], STATE_FEATURE_NAMES)
            if ruleset.get("riichi_tree")
            else None
        )
        self.pon_tree = (
            SimpleCartTree.from_dict(ruleset["pon_tree"], CALL_FEATURE_NAMES)
            if ruleset.get("pon_tree")
            else None
        )
        self.chi_tree = (
            SimpleCartTree.from_dict(ruleset["chi_tree"], CALL_FEATURE_NAMES)
            if ruleset.get("chi_tree")
            else None
        )
        self.kan_tree = (
            SimpleCartTree.from_dict(ruleset["kan_tree"], STATE_FEATURE_NAMES)
            if ruleset.get("kan_tree")
            else None
        )
        self.fold_tree = (
            SimpleCartTree.from_dict(ruleset["fold_tree"], STATE_FEATURE_NAMES)
            if ruleset.get("fold_tree")
            else None
        )

        atk_map = ruleset.get("attack_weights", {})
        atk_tenpai_map = ruleset.get("attack_tenpai_weights", atk_map)
        atk_early_map = ruleset.get("attack_early_weights", atk_map)
        def_map = ruleset.get("defense_weights", {})
        self.w_attack = np.array(
            [float(atk_map.get(k, 0.0)) for k in ATTACK_TILE_FEATURES], dtype=np.float32
        )
        self.w_attack_tenpai = np.array(
            [float(atk_tenpai_map.get(k, 0.0)) for k in ATTACK_TILE_FEATURES], dtype=np.float32
        )
        self.w_attack_early = np.array(
            [float(atk_early_map.get(k, 0.0)) for k in ATTACK_TILE_FEATURES], dtype=np.float32
        )
        self.w_defense = np.array(
            [float(def_map.get(k, 0.0)) for k in DEFENSE_TILE_FEATURES], dtype=np.float32
        )

        pol = ruleset.get("policy", {})
        self.riichi_prob_thresh = float(pol.get("riichi_prob_thresh", 0.50))
        self.chase_riichi_prob_thresh = float(pol.get("chase_riichi_prob_thresh", 0.50))
        self.pon_prob_thresh = float(pol.get("pon_prob_thresh", 0.45))
        self.chi_prob_thresh = float(pol.get("chi_prob_thresh", 0.35))
        self.kan_prob_thresh = float(pol.get("kan_prob_thresh", 0.65))
        self.fold_prob_thresh = float(pol.get("fold_prob_thresh", 0.50))
        self.mawashi_prob_thresh = float(pol.get("mawashi_prob_thresh", 0.28))
        self.mawashi_def_blend = float(pol.get("mawashi_def_blend", 0.55))
        self.hard_fold_shanten2 = bool(pol.get("hard_fold_shanten2", False))
        self.open_threat_melds = int(pol.get("open_threat_melds", 2))
        self.open_threat_turn = float(pol.get("open_threat_turn", 7.0))
        self.open_threat_def_blend = float(pol.get("open_threat_def_blend", 0.35))
        self.open_threat_min_shanten = int(pol.get("open_threat_min_shanten", 2))
        self.honitsu_penalty = float(pol.get("honitsu_penalty", 0.0))
        self.late_safety_weight = float(pol.get("late_safety_weight", 0.0))
        self.ryukyoku_min_shanten = int(pol.get("ryukyoku_min_shanten", 4))
        self.allow_daiminkan = bool(pol.get("allow_daiminkan", False))
        self.prefer_safe_keep_shanten = bool(pol.get("prefer_safe_keep_shanten", True))
        self.strict_yaku_call_guard = bool(pol.get("strict_yaku_call_guard", True))

    @classmethod
    def from_json(cls, path: str | Path, name: str = "akafox_rule_tree") -> "RuleTreeEngine":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, name=name)

    def _choose_chi_variant(self, ctx: dict[str, Any], mask: np.ndarray) -> int:
        """Selects chi variant avoiding dora/terminal consumption when possible."""
        legal_chis = [a for a in CHI_ACTIONS if mask[a]]
        if len(legal_chis) == 1:
            return legal_chis[0]
        tid = ctx["called_tid"]
        dora = ctx["is_dora_tile"]
        tehai = ctx["tehai"]
        best_a = legal_chis[0]
        best_val = -1e9
        for a in legal_chis:
            if a == ACTION_CHI_LOW:
                c1, c2 = tid + 1, tid + 2
            elif a == ACTION_CHI_MID:
                c1, c2 = tid - 1, tid + 1
            else:
                c1, c2 = tid - 2, tid - 1
            val = 0.0
            # Prefer filling kanchan (chi_mid) or consuming isolated tiles; avoid spending dora or pairs
            if a == ACTION_CHI_MID:
                val += 0.4
            for c in (c1, c2):
                if 0 <= c < 27:
                    if dora[c] > 0.5:
                        val -= 1.0
                    if tehai[c] >= 2:
                        val -= 0.5
                    # Prefer keeping tanyao (avoid consuming simples if we have terminals? actually prefer consuming 1/9 if not tanyao)
                    if ctx["non_simple_cnt"] <= 2 and (c % 9 in (0, 8)):
                        val -= 1.5
            if val > best_val:
                best_val = val
                best_a = a
        return best_a

    def _decide_one(self, obs: np.ndarray, mask: np.ndarray) -> int:
        legal_ids = np.flatnonzero(mask)
        if len(legal_ids) == 0:
            return ACTION_PASS
        if len(legal_ids) == 1:
            return int(legal_ids[0])

        ctx = decode_obs_context(obs, mask)

        # Priority 0: Kan tile selection phase
        if ctx["at_kan_select"]:
            return int(legal_ids[0])

        # Priority 1: Hora (always win if legal)
        if mask[ACTION_AGARI]:
            return ACTION_AGARI

        # Priority 1b: Kyushu Kyuhai
        if mask[ACTION_RYUKYOKU]:
            if ctx["shanten"] >= self.ryukyoku_min_shanten:
                return ACTION_RYUKYOKU

        # Priority 2: Riichi decision
        if mask[ACTION_RIICHI]:
            if self.riichi_tree is not None:
                p_riichi = self.riichi_tree.predict_proba_one(ctx["state_vec"])[1]
                thresh = (
                    self.chase_riichi_prob_thresh
                    if ctx["n_opp_riichi"] >= 1
                    else self.riichi_prob_thresh
                )
                if p_riichi >= thresh:
                    return ACTION_RIICHI
            else:
                return ACTION_RIICHI

        # Priority 3: Reaction Calls (Pon / Chi / Daiminkan vs Pass)
        if mask[ACTION_PASS]:
            yaku_ok = (
                (not self.strict_yaku_call_guard)
                or ctx["already_has_yaku"]
                or ctx["called_is_yakuhai"]
                or ctx["non_simple_cnt"] <= 2.0
                or ctx["shanten"] == 0
            )
            if yaku_ok:
                if mask[ACTION_PON] and self.pon_tree is not None:
                    p_pon = self.pon_tree.predict_proba_one(ctx["call_vec"])[1]
                    if p_pon >= self.pon_prob_thresh:
                        return ACTION_PON
                if any(mask[a] for a in CHI_ACTIONS) and self.chi_tree is not None:
                    p_chi = self.chi_tree.predict_proba_one(ctx["call_vec"])[1]
                    if p_chi >= self.chi_prob_thresh:
                        return self._choose_chi_variant(ctx, mask)
                if mask[ACTION_KAN] and self.allow_daiminkan:
                    if ctx["shanten"] == 0 and ctx["n_opp_riichi"] == 0:
                        return ACTION_KAN
            return ACTION_PASS

        # Priority 3b: Own-turn Ankan / Kakan
        if mask[ACTION_KAN] and self.kan_tree is not None:
            if ctx["n_opp_riichi"] == 0:
                p_kan = self.kan_tree.predict_proba_one(ctx["state_vec"])[1]
                if p_kan >= self.kan_prob_thresh:
                    return ACTION_KAN

        # Priority 4 & 5: Discard
        cands = ctx["legal_disc_actions"]
        if not cands:
            return int(legal_ids[0])
        if len(cands) == 1:
            return int(cands[0])

        # 3-stage compact Attack utility: Tenpai/Finish (92.6% Top-1) / Mid / Early
        if not ctx["sp_active"]:
            w_atk = self.w_attack_early
        elif ctx["has_uncond_tenpai"]:
            w_atk = self.w_attack_tenpai
        else:
            w_atk = self.w_attack
        atk_scores = ctx["attack_mat"] @ w_atk
        def_scores = ctx["defense_mat"] @ self.w_defense

        # If we JUST declared Riichi, ALWAYS choose best attacking wait (never fold on riichi discard!)
        if ctx["self_riichi_declared"]:
            scores = atk_scores
        elif ctx["n_opp_riichi"] >= 1:
            # Golden rule: if a 100% genbutsu tile ALSO keeps our shanten, play the best-EV one!
            if self.prefer_safe_keep_shanten and ctx["has_safe_keep_shanten"]:
                scores = atk_scores.copy()
                for idx, a in enumerate(cands):
                    tid = a if a < 34 else (4, 13, 22)[a - 34]
                    if ctx["genbutsu_all"][tid] > 0.5 and ctx["keep_shanten"][tid] > 0.5:
                        scores[idx] += 50.0
            else:
                # Hard Betaori guard at shanten >= 2 (unless South 4 desperate 4th place)
                desperate_last = ctx["round_prog"] >= 6.5 and ctx["my_rank"] == 4
                if self.hard_fold_shanten2 and ctx["shanten"] >= 2 and not desperate_last:
                    scores = def_scores
                else:
                    if self.fold_tree is not None:
                        p_fold = self.fold_tree.predict_proba_one(ctx["state_vec"])[1]
                    else:
                        p_fold = 1.0 if ctx["shanten"] >= 2 else 0.2
                    if p_fold >= self.fold_prob_thresh:
                        scores = def_scores
                    elif p_fold >= self.mawashi_prob_thresh:
                        atk_std = float(np.std(atk_scores)) or 1.0
                        def_std = float(np.std(def_scores)) or 1.0
                        atk_norm = (atk_scores - float(np.mean(atk_scores))) / atk_std
                        def_norm = (def_scores - float(np.mean(def_scores))) / def_std
                        scores = (1.0 - self.mawashi_def_blend) * atk_norm + self.mawashi_def_blend * def_norm
                    else:
                        scores = atk_scores
        else:
            # Check open-hand threat (>=2 melds late/high-dora, or >=3 melds!)
            open_high_threat = (
                ctx["max_opp_melds"] >= 3
                or (
                    ctx["max_opp_melds"] >= self.open_threat_melds
                    and (ctx["turn"] >= self.open_threat_turn or ctx["max_opp_open_doras"] >= 2.0)
                )
            )
            if (
                open_high_threat
                and ctx["shanten"] >= self.open_threat_min_shanten
                and ctx["max_ev_k"] < 2.4
            ):
                atk_std = float(np.std(atk_scores)) or 1.0
                def_std = float(np.std(def_scores)) or 1.0
                atk_norm = (atk_scores - float(np.mean(atk_scores))) / atk_std
                def_norm = (def_scores - float(np.mean(def_scores))) / def_std
                blend = self.open_threat_def_blend * (1.45 if ctx["max_opp_melds"] >= 3 else 1.0)
                blend = min(blend, 0.78)
                scores = (1.0 - blend) * atk_norm + blend * def_norm
            else:
                scores = atk_scores

            # Progressive late-game safety: on turn >= 7, gently prefer safer tiles (especially if shanten >= 2)
            if self.late_safety_weight > 0.0 and ctx["turn"] >= 7.0 and ctx["shanten"] >= 1:
                turn_scale = min(1.0, (ctx["turn"] - 6.0) / 10.0)
                sh_scale = 1.6 if ctx["shanten"] >= 2 else 0.7
                scores = scores.copy()
                for idx, a in enumerate(cands):
                    tid = a if a < 34 else (4, 13, 22)[a - 34]
                    scores[idx] += self.late_safety_weight * turn_scale * sh_scale * float(ctx["safety_score"][tid])

            # Honitsu (open flush) suit avoidance when shanten >= 1
            if self.honitsu_penalty > 0.0 and ctx["shanten"] >= 1 and ctx["opp_honitsu_suit_danger"].max() > 0.1:
                scores = scores.copy()
                for idx, a in enumerate(cands):
                    tid = a if a < 34 else (4, 13, 22)[a - 34]
                    if ctx["opp_honitsu_suit_danger"][tid] > 0.1:
                        scores[idx] -= self.honitsu_penalty * float(ctx["opp_honitsu_suit_danger"][tid])

        # Strict red-5 preservation when plain 5 of same suit is legal
        cand_set = set(cands)
        adjusted = scores.astype(np.float64, copy=True)
        for idx, a in enumerate(cands):
            if a == 34 and 4 in cand_set:
                adjusted[idx] -= 100.0
            elif a == 35 and 13 in cand_set:
                adjusted[idx] -= 100.0
            elif a == 36 and 22 in cand_set:
                adjusted[idx] -= 100.0

        return int(cands[int(np.argmax(adjusted))])

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        actions: list[int] = []
        q_list: list[list[float]] = []
        m_list: list[list[bool]] = []
        greedy: list[bool] = []
        for o, m in zip(obs, masks):
            o_f = np.asarray(o, dtype=np.float32)
            m_bool = np.asarray(m, dtype=bool)
            a = self._decide_one(o_f, m_bool)
            actions.append(a)
            q = [0.0 if m_bool[i] else -1e9 for i in range(46)]
            if a == ACTION_AGARI and int(m_bool.sum()) > 1:
                m_alt = m_bool.copy()
                m_alt[ACTION_AGARI] = False
                if m_alt.any():
                    alt_a = self._decide_one(o_f, m_alt)
                    q[alt_a] = 0.5
            q[a] = 1.0
            q_list.append(q)
            m_list.append(m_bool.tolist())
            greedy.append(True)
        return actions, q_list, m_list, greedy
