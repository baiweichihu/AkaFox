"""Stage 2: Self-play PPO with Asymmetric Oracle Critic, GRP PBRS, KL anchor, and Opponent Pool."""

from __future__ import annotations

import copy
import gzip
import json
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import libriichi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .engines import MapleNetEngine, MortalOnnxEngine
from .features import OBS_VERSION, TENHOU_PT
from .grp import GlobalRewardPredictor, grp_expected_pt
from .model import MapleNet, ModelConfig, OracleCritic


@dataclass
class StepRecord:
    obs: np.ndarray            # (1012, 34) float16
    invisible_obs: np.ndarray  # (217, 34) float16
    mask: np.ndarray           # (46,) bool
    action: int
    old_logp: float
    old_value: float
    kyoku_idx: int


class RolloutCollectorEngine:
    """Actor engine used inside libriichi OneVsThree/TwoVsTwo to record RL trajectories.

    Sets `is_oracle = True` so libriichi passes `invisible_obs` to `react_batch`,
    enabling exact Oracle Critic evaluation during rollout collection while the
    Actor itself ONLY sees `obs`.
    """

    def __init__(
        self,
        actor: MapleNet,
        critic: OracleCritic,
        name: str = "ppo_learner",
        version: int = OBS_VERSION,
        device: torch.device | str = "cpu",
        enable_amp: bool = False,
        temperature: float = 1.0,
        boltzmann_epsilon: float = 0.0,
    ):
        self.engine_type = "mortal"
        self.name = name
        self.is_oracle = True
        self.version = version
        self.enable_quick_eval = True
        self.enable_rule_based_agari_guard = True

        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.critic = critic.to(self.device).eval()
        self.enable_amp = enable_amp and self.device.type == "cuda"
        self.temperature = temperature
        self.boltzmann_epsilon = boltzmann_epsilon

        self.player_ids: list[int] = []
        self.active_kyoku: list[int] = []
        self.trajectories: list[list[StepRecord]] = []

    def set_player_ids(self, player_ids: list[int]) -> None:
        self.player_ids = list(player_ids)
        self.active_kyoku = [0] * len(self.player_ids)
        self.trajectories = [[] for _ in self.player_ids]

    def end_kyoku(self, game_idx: int) -> None:
        self.active_kyoku[game_idx] += 1

    def start_game(self, game_idx: int) -> None:
        pass

    def end_game(self, game_idx: int, scores: list[int]) -> None:
        pass

    def react_batch(
        self,
        obs: list[np.ndarray],
        masks: list[np.ndarray],
        invisible_obs: list[np.ndarray] | None,
    ) -> tuple[list[int], list[list[float]], list[list[bool]], list[bool]]:
        raise RuntimeError("RolloutCollectorEngine requires game-indexed batching or log replay")


def _bakaze_to_grand_kyoku(bakaze: str, kyoku: int) -> int:
    if bakaze == "E":
        return int(kyoku) - 1
    if bakaze == "S":
        return 3 + int(kyoku)
    return 7 + int(kyoku)


def _compute_final_ranks(scores: list[int]) -> list[int]:
    # Lower seat index wins ties
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0] * 4
    for r, pid in enumerate(order):
        ranks[pid] = r
    return ranks


def collect_selfplay_rollouts(
    actor: MapleNet,
    critic: OracleCritic,
    grp: GlobalRewardPredictor,
    opponent_engines: list[Any],
    num_games_per_opponent: int = 4,
    seed_start: int = 50000,
    device: torch.device | str = "cpu",
    use_amp: bool = False,
    temperature: float = 1.0,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
    pt_table: tuple[float, float, float, float] = TENHOU_PT,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Plays 1v3 games against opponent_engines and reconstructs exact trajectories with GRP PBRS + Oracle GAE.

    Uses libriichi OneVsThree to run fast parallel Rust simulations, dumps compressed logs
    to a temporary directory, then replays the learner seat with GameplayLoader(oracle=True)
    to align exact (obs, invisible_obs, mask, action) with GRP kyoku-level PBRS rewards.
    """
    dev = torch.device(device)
    actor_eval = copy.deepcopy(actor).to(dev).eval()
    critic_eval = critic.to(dev).eval()

    learner_engine = MapleNetEngine(
        actor_eval,
        name="ppo_learner",
        version=OBS_VERSION,
        device=dev,
        enable_amp=use_amp,
        enable_quick_eval=True,
        enable_rule_based_agari_guard=True,
        deterministic=False,
        temperature=temperature,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="riichi_rl_"))
    loader = libriichi.dataset.GameplayLoader(
        OBS_VERSION,
        oracle=True,
        player_names=["ppo_learner"],
        always_include_kan_select=False,
    )

    all_obs: list[np.ndarray] = []
    all_inv: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_actions: list[int] = []
    all_old_logp: list[float] = []
    all_returns: list[float] = []
    all_advantages: list[float] = []
    all_round_scores: list[float] = []
    ep_pts: list[float] = []
    ep_ranks: list[int] = []
    games_played = 0

    try:
        seed_cursor = seed_start
        for idx, opp in enumerate(opponent_engines):
            sub_dir = tmp_dir / f"opp_{idx}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            num_seeds = max(1, (num_games_per_opponent + 3) // 4)
            seed_key = random.getrandbits(64)

            arena = libriichi.arena.OneVsThree(
                disable_progress_bar=True,
                log_dir=str(sub_dir),
            )
            arena.py_vs_py(
                challenger=learner_engine,
                champion=opp,
                seed_start=(seed_cursor, seed_key),
                seed_count=num_seeds,
            )
            seed_cursor += num_seeds

            for gz_path in sorted(sub_dir.glob("*.json.gz")):
                with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
                    raw_log = fh.read()
                gameplays = loader.load_log(raw_log)
                if not gameplays:
                    continue
                gp = gameplays[0]
                pid = int(gp.take_player_id())
                grp_obj = gp.take_grp()
                grp_feat = np.asarray(grp_obj.take_feature(), dtype=np.float32)  # (K, 7)
                final_scores = list(grp_obj.take_final_scores())
                ranks = _compute_final_ranks(final_scores)
                final_rank = ranks[pid]
                final_pt = float(pt_table[final_rank])

                obs_list = gp.take_obs()
                inv_list = gp.take_invisible_obs()
                acts = gp.take_actions()
                masks_list = gp.take_masks()
                at_kyoku = gp.take_at_kyoku()
                if not acts:
                    continue

                obs_arr = np.stack(obs_list, axis=0).astype(np.float16)
                inv_arr = np.stack(inv_list, axis=0).astype(np.float16)
                masks_arr = np.stack(masks_list, axis=0).astype(bool)
                acts_arr = np.asarray(acts, dtype=np.int64)
                kyoku_arr = np.frombuffer(bytes(at_kyoku), dtype=np.uint8).astype(np.int64)

                # Skip forced 1-option states for gradient updates, or keep trajectory intact for GAE
                # Compute GRP potential Phi(s_k) at every kyoku start
                n_k = grp_feat.shape[0]
                phi = grp_expected_pt(
                    grp,
                    grand_kyoku=grp_feat[:, 0],
                    honba=grp_feat[:, 1],
                    kyotaku=grp_feat[:, 2],
                    scores=grp_feat[:, 3:7],
                    player_id=pid,
                    pt_table=pt_table,
                    device=dev,
                )
                # Potential-based reward per kyoku:
                # R_k = Phi(s_{k+1}) - Phi(s_k), and for final kyoku: final_pt - Phi(s_{K-1})
                # Normalize by 100.0 for stable value scale (~[-1.35, +0.90])
                kyoku_rewards = np.zeros(n_k, dtype=np.float32)
                for k in range(n_k - 1):
                    kyoku_rewards[k] = (phi[k + 1] - phi[k]) / 100.0
                kyoku_rewards[n_k - 1] = (final_pt - phi[n_k - 1]) / 100.0

                # Within-kyoku net score delta in 10k units (auxiliary micro target for Oracle Critic)
                kyoku_score_deltas = np.zeros(n_k, dtype=np.float32)
                for k in range(n_k):
                    cur_s = float(grp_feat[k, 3 + pid])
                    nxt_s = float(grp_feat[k + 1, 3 + pid]) if k + 1 < n_k else float(final_scores[pid]) / 10000.0
                    kyoku_score_deltas[k] = nxt_s - cur_s
                step_round_scores = kyoku_score_deltas[np.clip(kyoku_arr, 0, n_k - 1)]

                # Assign kyoku reward to the last decision step of each kyoku
                T = len(acts_arr)
                step_rewards = np.zeros(T, dtype=np.float32)
                for k in range(n_k):
                    idxs = np.where(kyoku_arr == k)[0]
                    if idxs.size > 0:
                        step_rewards[idxs[-1]] += kyoku_rewards[k]
                    elif k > 0:
                        # If player had no action in kyoku k, carry reward to previous active step
                        prev_idxs = np.where(kyoku_arr < k)[0]
                        if prev_idxs.size > 0:
                            step_rewards[prev_idxs[-1]] += kyoku_rewards[k]
                        else:
                            step_rewards[0] += kyoku_rewards[k]

                # Evaluate old_logp (from actor) and old_value (from Oracle Critic)
                with (
                    torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp),
                    torch.inference_mode(),
                ):
                    obs_t = torch.from_numpy(obs_arr.astype(np.float32)).to(dev)
                    inv_t = torch.from_numpy(inv_arr.astype(np.float32)).to(dev)
                    mask_t = torch.from_numpy(masks_arr).to(dev)
                    act_t = torch.from_numpy(acts_arr).to(dev)

                    a_out = actor_eval(obs_t, mask_t, return_belief=False, return_value=False)
                    scaled = (a_out["logits"].float() / max(temperature, 1e-4)).masked_fill(~mask_t, -1e9)
                    log_probs = F.log_softmax(scaled, dim=-1)
                    old_logp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1).cpu().numpy()
                    old_val = critic_eval(obs_t, inv_t).float().cpu().numpy()

                # Compute GAE over the full game trajectory
                adv = np.zeros(T, dtype=np.float32)
                last_gae = 0.0
                for t in reversed(range(T)):
                    next_v = 0.0 if t == T - 1 else old_val[t + 1]
                    delta = step_rewards[t] + gamma * next_v - old_val[t]
                    last_gae = delta + gamma * gae_lambda * last_gae
                    adv[t] = last_gae
                ret = adv + old_val

                # Filter out forced single-option decisions for policy update
                non_forced = masks_arr.sum(axis=1) > 1
                if np.any(non_forced):
                    all_obs.append(obs_arr[non_forced])
                    all_inv.append(inv_arr[non_forced])
                    all_masks.append(masks_arr[non_forced])
                    all_actions.extend(acts_arr[non_forced].tolist())
                    all_old_logp.extend(old_logp[non_forced].tolist())
                    all_returns.extend(ret[non_forced].tolist())
                    all_advantages.extend(adv[non_forced].tolist())
                    all_round_scores.extend(step_round_scores[non_forced].tolist())

                ep_pts.append(final_pt)
                ep_ranks.append(final_rank + 1)
                games_played += 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not all_actions:
        raise RuntimeError("No decision samples collected during self-play rollout")

    adv_np = np.asarray(all_advantages, dtype=np.float32)
    adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-6)

    batch_dict = {
        "obs": torch.from_numpy(np.concatenate(all_obs, axis=0)),
        "invisible_obs": torch.from_numpy(np.concatenate(all_inv, axis=0)),
        "masks": torch.from_numpy(np.concatenate(all_masks, axis=0)),
        "actions": torch.tensor(all_actions, dtype=torch.long),
        "old_logp": torch.tensor(all_old_logp, dtype=torch.float32),
        "returns": torch.tensor(all_returns, dtype=torch.float32),
        "advantages": torch.from_numpy(adv_norm),
        "round_scores": torch.tensor(all_round_scores, dtype=torch.float32),
    }
    stats = {
        "games_played": float(games_played),
        "num_steps": float(len(all_actions)),
        "mean_ep_pt": float(np.mean(ep_pts)) if ep_pts else 0.0,
        "mean_ep_rank": float(np.mean(ep_ranks)) if ep_ranks else 2.5,
        "adv_std_raw": float(adv_np.std()),
    }
    return batch_dict, stats


def ppo_update_epoch(
    actor: MapleNet,
    critic: OracleCritic,
    bc_anchor: MapleNet | None,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rollout: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 64,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    kl_coef: float = 0.05,
    ent_coef: float = 0.01,
    update_actor: bool = True,
) -> dict[str, float]:
    """Runs PPO + Oracle Critic mini-batch updates over collected rollout."""
    n = int(rollout["actions"].shape[0])
    actor.train(update_actor)
    critic.train()
    if bc_anchor is not None:
        bc_anchor.eval()

    sums = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "score_loss": 0.0,
        "kl_bc": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
    }
    n_batches = 0

    for _ in range(ppo_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue

            obs = rollout["obs"][idx].to(device=device, dtype=torch.float32)
            inv = rollout["invisible_obs"][idx].to(device=device, dtype=torch.float32)
            mask = rollout["masks"][idx].to(device=device)
            act = rollout["actions"][idx].to(device=device)
            old_logp = rollout["old_logp"][idx].to(device=device)
            ret = rollout["returns"][idx].to(device=device)
            adv = rollout["advantages"][idx].to(device=device)
            round_sc = rollout["round_scores"][idx].to(device=device)

            # Update Dual-Head Oracle Critic (macro pt value + auxiliary within-kyoku score)
            opt_critic.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                val_pred, score_pred = critic(obs, inv, return_aux=True)
                v_pt_loss = F.mse_loss(val_pred.float(), ret)
                v_sc_loss = F.mse_loss(score_pred.float(), round_sc)
                v_loss = v_pt_loss + 0.25 * v_sc_loss
            scaler.scale(v_loss).backward()
            scaler.unscale_(opt_critic)
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            scaler.step(opt_critic)

            p_loss_val = 0.0
            kl_bc_val = 0.0
            ent_val = 0.0
            approx_kl_val = 0.0
            clip_frac_val = 0.0

            if update_actor:
                opt_actor.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = actor(obs, mask, return_belief=False, return_value=False)
                    logits = out["logits"].float().masked_fill(~mask, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()

                    new_logp = log_probs.gather(1, act.unsqueeze(1)).squeeze(1)
                    ratio = (new_logp - old_logp).exp()
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    p_loss = -torch.min(surr1, surr2).mean()

                    # Masked entropy over legal actions only
                    legal_probs = probs * mask.float()
                    legal_logp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
                    entropy = -(legal_probs * legal_logp).sum(dim=-1).mean()

                    if bc_anchor is not None and kl_coef > 0.0:
                        with torch.no_grad():
                            bc_out = bc_anchor(obs, mask, return_belief=False, return_value=False)
                            bc_logits = bc_out["logits"].float().masked_fill(~mask, -1e9)
                            bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                            bc_probs = bc_log_probs.exp()
                        # KL(pi_bc || pi_theta) over legal actions
                        kl_terms = torch.where(mask, bc_probs * (bc_log_probs - log_probs), torch.zeros_like(log_probs))
                        kl_bc = kl_terms.sum(dim=-1).mean()
                    else:
                        kl_bc = torch.zeros((), device=device)

                    actor_loss = p_loss + kl_coef * kl_bc - ent_coef * entropy

                scaler.scale(actor_loss).backward()
                scaler.unscale_(opt_actor)
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                scaler.step(opt_actor)

                with torch.no_grad():
                    p_loss_val = float(p_loss.item())
                    kl_bc_val = float(kl_bc.item())
                    ent_val = float(entropy.item())
                    approx_kl_val = float((old_logp - new_logp).mean().item())
                    clip_frac_val = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())

            scaler.update()

            sums["value_loss"] += float(v_pt_loss.item())
            sums["score_loss"] += float(v_sc_loss.item())
            sums["policy_loss"] += p_loss_val
            sums["kl_bc"] += kl_bc_val
            sums["entropy"] += ent_val
            sums["approx_kl"] += approx_kl_val
            sums["clip_frac"] += clip_frac_val
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in sums.items()}
