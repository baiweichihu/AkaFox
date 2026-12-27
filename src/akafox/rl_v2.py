"""RL v2 engine: 4-worker parallel GPU self-play, 24-proc CPU log parser, PPO v2, Dueling Soft-Q MC-RL, and High-Leverage weighting."""

from __future__ import annotations

import copy
import gzip
import multiprocessing as mp
import os
import random
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import libriichi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engines import MapleNetEngine, MortalOnnxEngine
from .features import OBS_VERSION, TENHOU_PT, extract_belief_targets
from .grp import GlobalRewardPredictor, grp_expected_pt
from .model import MapleNet, ModelConfig, OracleCritic


class PretrainedOracleCritic(nn.Module):
    """Oracle Critic initialized from 150k-step pretrained bc_best MapleNet trunk + zero-init invisible_obs adapter.

    Starts at step 0 with full Mahjong hand/danger representations and fuses hidden hands + remaining wall
    via self-attention across all 35 tokens for high explained variance on kyoku-level GRP returns.
    """

    def __init__(self, bc_model: MapleNet):
        super().__init__()
        self.cfg = bc_model.cfg
        d = self.cfg.d_model
        self.stem = copy.deepcopy(bc_model.stem)
        self.blocks = copy.deepcopy(bc_model.blocks)
        self.final_norm = copy.deepcopy(bc_model.final_norm)

        self.oracle_proj = nn.Sequential(
            nn.Linear(self.cfg.oracle_channels, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.oracle_proj[-1].weight)
        nn.init.zeros_(self.oracle_proj[-1].bias)
        self.oracle_global = nn.Linear(d, d)
        nn.init.zeros_(self.oracle_global.weight)
        nn.init.zeros_(self.oracle_global.bias)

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
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(
        self,
        obs: torch.Tensor,
        invisible_obs: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(obs)  # (B, 35, d)
        o_tiles = self.oracle_proj(invisible_obs.transpose(1, 2))  # (B, 34, d)
        o_glob = self.oracle_global(o_tiles.mean(dim=1, keepdim=True))  # (B, 1, d)
        x = x + torch.cat([o_glob, o_tiles], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        h_global = x[:, 0, :]
        h_mean = x[:, 1:, :].mean(dim=1)
        feat = torch.cat([h_global, h_mean], dim=-1)
        v_pt = self.value_head(feat).squeeze(-1)
        if return_aux:
            return v_pt, self.round_score_head(feat).squeeze(-1)
        return v_pt


def _compute_final_ranks(scores: list[int]) -> list[int]:
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0] * 4
    for r, pid in enumerate(order):
        ranks[pid] = r
    return ranks


def _parse_log_chunk(
    args: tuple[list[str], str, tuple[float, float, float, float]],
) -> list[dict[str, Any]]:
    """Worker function for true multi-process log parsing (bypasses Python GIL)."""
    gz_paths, player_name, pt_table = args
    loader = libriichi.dataset.GameplayLoader(
        OBS_VERSION,
        oracle=True,
        player_names=[player_name],
        always_include_kan_select=False,
    )
    results: list[dict[str, Any]] = []
    for p_str in gz_paths:
        with gzip.open(p_str, "rt", encoding="utf-8") as fh:
            raw_log = fh.read()
        gameplays = loader.load_log(raw_log)
        if not gameplays:
            continue
        gp = gameplays[0]
        pid = int(gp.take_player_id())
        grp_obj = gp.take_grp()
        grp_feat = np.asarray(grp_obj.take_feature(), dtype=np.float32)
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

        results.append(
            {
                "pid": pid,
                "grp_feat": grp_feat,
                "final_scores": final_scores,
                "final_rank": final_rank,
                "final_pt": final_pt,
                "obs": np.stack(obs_list, axis=0).astype(np.float16),
                "inv": np.stack(inv_list, axis=0).astype(np.float16),
                "masks": np.stack(masks_list, axis=0).astype(bool),
                "actions": np.asarray(acts, dtype=np.int64),
                "kyoku": np.frombuffer(bytes(at_kyoku), dtype=np.uint8).astype(np.int64),
            }
        )
    return results


def _sim_worker_loop(
    worker_id: int,
    role: str,
    cfg_dict: dict[str, Any],
    bc_ckpt_path: str,
    opp_onnx_path: str,
    device_str: str,
    use_amp: bool,
    cmd_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    """Persistent GPU worker process running OneVsThree for one opponent role."""
    torch.set_num_threads(2)
    dev = torch.device(device_str)
    cfg = ModelConfig(**cfg_dict)
    learner_model = MapleNet(cfg).to(dev).eval()

    opp_model: MapleNet | None = None
    opp_engine: Any = None
    if role == "mortal4" or role == "mortal3":
        opp_engine = MortalOnnxEngine(opp_onnx_path, name=f"pool_{role}", intra_op_num_threads=2)
    elif role == "bc":
        bc_d = torch.load(bc_ckpt_path, map_location="cpu", weights_only=False)
        opp_model = MapleNet(cfg).to(dev).eval()
        opp_model.load_state_dict(bc_d["actor"])
        opp_engine = MapleNetEngine(
            opp_model, name="pool_bc", version=OBS_VERSION, device=dev, enable_amp=use_amp, deterministic=False, temperature=1.0
        )
    elif role in ("self", "self_a", "self_b", "hist"):
        opp_model = MapleNet(cfg).to(dev).eval()
        opp_engine = MapleNetEngine(
            opp_model, name=f"pool_{role}", version=OBS_VERSION, device=dev, enable_amp=use_amp, deterministic=False, temperature=1.0
        )

    res_q.put((worker_id, "ready", None))

    while True:
        task = cmd_q.get()
        if task is None:
            break
        try:
            actor_path = task["actor_path"]
            n_games = int(task["n_games"])
            seed_start = int(task["seed_start"])
            seed_key = int(task["seed_key"])
            out_dir = task["out_dir"]
            temp = float(task["temperature"])
            eps = float(task["boltzmann_epsilon"])
            hist_path = task.get("hist_path")

            sd = torch.load(actor_path, map_location=dev, weights_only=True)
            learner_model.load_state_dict(sd)

            if role in ("self", "self_a", "self_b"):
                assert opp_model is not None
                opp_model.load_state_dict(sd)
                opp_engine.temperature = temp
                opp_engine.boltzmann_epsilon = eps
            elif role == "hist":
                assert opp_model is not None
                if hist_path and os.path.exists(hist_path):
                    hd = torch.load(hist_path, map_location="cpu", weights_only=False)
                    opp_model.load_state_dict(hd["actor"])
                else:
                    bc_d = torch.load(bc_ckpt_path, map_location="cpu", weights_only=False)
                    opp_model.load_state_dict(bc_d["actor"])

            learner_engine = MapleNetEngine(
                learner_model,
                name="ppo_learner",
                version=OBS_VERSION,
                device=dev,
                enable_amp=use_amp,
                enable_quick_eval=True,
                enable_rule_based_agari_guard=True,
                deterministic=False,
                temperature=temp,
                boltzmann_epsilon=eps,
            )
            num_seeds = max(1, (n_games + 3) // 4)
            arena = libriichi.arena.OneVsThree(disable_progress_bar=True, log_dir=out_dir)
            arena.py_vs_py(
                challenger=learner_engine,
                champion=opp_engine,
                seed_start=(seed_start, seed_key),
                seed_count=num_seeds,
            )
            res_q.put((worker_id, "ok", out_dir))
        except Exception as exc:
            import traceback
            res_q.put((worker_id, "err", f"{exc}\n{traceback.format_exc()}"))


class ParallelArenaPool:
    """Manages persistent parallel GPU simulation workers + multi-process CPU log parser."""

    def __init__(
        self,
        cfg: ModelConfig,
        bc_ckpt_path: str,
        mortal4_onnx: str | None,
        mortal3_onnx: str | None,
        device: str = "cuda",
        use_amp: bool = True,
        parse_workers: int = 24,
    ):
        self.ctx = mp.get_context("spawn")
        self.roles: list[tuple[str, str]] = [("self_a", ""), ("self_b", "")]
        if mortal4_onnx and os.path.exists(mortal4_onnx):
            self.roles.append(("mortal4", mortal4_onnx))
        if mortal3_onnx and os.path.exists(mortal3_onnx):
            self.roles.append(("mortal3", mortal3_onnx))
        self.roles.append(("bc", ""))
        self.roles.append(("hist", ""))

        self.cmd_qs: list[mp.Queue] = []
        self.res_q: mp.Queue = self.ctx.Queue()
        self.procs: list[mp.Process] = []

        for wid, (role, onnx_p) in enumerate(self.roles):
            cq = self.ctx.Queue()
            p = self.ctx.Process(
                target=_sim_worker_loop,
                args=(wid, role, cfg.__dict__, bc_ckpt_path, onnx_p, device, use_amp, cq, self.res_q),
                daemon=True,
            )
            p.start()
            self.cmd_qs.append(cq)
            self.procs.append(p)

        for _ in self.roles:
            wid, status, msg = self.res_q.get(timeout=120)
            if status != "ready":
                raise RuntimeError(f"Worker {wid} failed init: {msg}")

        self.parse_pool = ProcessPoolExecutor(max_workers=parse_workers, mp_context=self.ctx)
        self.parse_workers = parse_workers
        shm_base = Path("/dev/shm") if Path("/dev/shm").exists() else Path(tempfile.gettempdir())
        self.sync_actor_path = shm_base / f"akafox_actor_sync_{os.getpid()}.pt"

    def close(self) -> None:
        for cq in self.cmd_qs:
            try:
                cq.put(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self.parse_pool.shutdown(wait=False)
        try:
            self.sync_actor_path.unlink(missing_ok=True)
        except Exception:
            pass

    def simulate_all(
        self,
        actor: MapleNet,
        alloc: dict[str, int],
        tmp_dir: Path,
        seed_start: int,
        temperature: float,
        boltzmann_epsilon: float,
        hist_path: str | None = None,
    ) -> list[Path]:
        # Save actor weights to /dev/shm (~0.03s) for instant zero-pickle loading across workers
        sd_cpu = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
        torch.save(sd_cpu, self.sync_actor_path)

        dispatched = 0
        seed_cursor = seed_start
        for wid, (role, _) in enumerate(self.roles):
            n_games = int(alloc.get(role, 0))
            if n_games <= 0:
                continue
            sub_dir = tmp_dir / f"opp_{role}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            num_seeds = max(1, (n_games + 3) // 4)
            self.cmd_qs[wid].put(
                {
                    "actor_path": str(self.sync_actor_path),
                    "n_games": n_games,
                    "seed_start": seed_cursor,
                    "seed_key": random.getrandbits(64),
                    "out_dir": str(sub_dir),
                    "temperature": temperature,
                    "boltzmann_epsilon": boltzmann_epsilon,
                    "hist_path": hist_path,
                }
            )
            seed_cursor += num_seeds
            dispatched += 1

        out_dirs: list[Path] = []
        for _ in range(dispatched):
            wid, status, payload = self.res_q.get(timeout=900)
            if status != "ok":
                raise RuntimeError(f"Sim worker {wid} failed: {payload}")
            out_dirs.append(Path(payload))
        return out_dirs


def collect_rollouts_v2(
    actor: MapleNet,
    critic: OracleCritic,
    grp: GlobalRewardPredictor,
    arena_pool: ParallelArenaPool,
    alloc: dict[str, int],
    hist_path: str | None = None,
    seed_start: int = 50000,
    device: torch.device | str = "cuda",
    use_amp: bool = True,
    temperature: float = 1.0,
    boltzmann_epsilon: float = 0.0,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    pt_table: tuple[float, float, float, float] = TENHOU_PT,
    eval_batch_size: int = 512,
    leverage_alpha: float = 0.0,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """High-throughput parallel 1v3 self-play rollout collector + multi-process parser + batched GPU eval."""
    t_total0 = time.perf_counter()
    dev = torch.device(device)
    actor_eval = copy.deepcopy(actor).to(dev).eval()
    critic_eval = critic.to(dev).eval()

    learner_name = "ppo_learner"
    tmp_dir = Path(tempfile.mkdtemp(prefix="riichi_rlv2_"))

    try:
        t0 = time.perf_counter()
        sub_dirs = arena_pool.simulate_all(
            actor=actor,
            alloc=alloc,
            tmp_dir=tmp_dir,
            seed_start=seed_start,
            temperature=temperature,
            boltzmann_epsilon=boltzmann_epsilon,
            hist_path=hist_path,
        )
        t_sim = time.perf_counter() - t0

        # Behavioral telemetry via Rust libriichi.stat
        total_agari = total_houjuu = total_riichi = total_fuuro = total_tobi = 0
        total_rounds = total_games_stat = 0
        gz_files: list[str] = []
        for sd in sorted(sub_dirs):
            st = libriichi.stat.Stat.from_dir(str(sd), player_name=learner_name, disable_progress_bar=True)
            total_agari += int(st.agari)
            total_houjuu += int(st.houjuu)
            total_riichi += int(st.riichi)
            total_fuuro += int(st.fuuro)
            total_tobi += int(st.tobi)
            total_rounds += int(st.round)
            total_games_stat += int(st.game)
            gz_files.extend(str(p) for p in sorted(sd.glob("*.json.gz")))

        # True multi-process parallel gzip + GameplayLoader parsing (bypasses GIL!)
        t1 = time.perf_counter()
        n_chunks = min(arena_pool.parse_workers, max(1, len(gz_files) // 4))
        chunks = [gz_files[i::n_chunks] for i in range(n_chunks) if gz_files[i::n_chunks]]
        parsed_games: list[dict[str, Any]] = []
        for chunk_res in arena_pool.parse_pool.map(
            _parse_log_chunk, [(c, learner_name, pt_table) for c in chunks]
        ):
            parsed_games.extend(chunk_res)
        t_parse = time.perf_counter() - t1

        if not parsed_games:
            raise RuntimeError("No games parsed during rollout")

        # Batched GPU forward pass across all steps
        t2 = time.perf_counter()
        lengths = [len(g["actions"]) for g in parsed_games]
        total_steps_raw = sum(lengths)
        obs_all = np.concatenate([g["obs"] for g in parsed_games], axis=0)
        inv_all = np.concatenate([g["inv"] for g in parsed_games], axis=0)
        masks_all = np.concatenate([g["masks"] for g in parsed_games], axis=0)
        acts_all = np.concatenate([g["actions"] for g in parsed_games], axis=0)
        # Drop big arrays from parsed_games immediately to halve peak RAM
        for g in parsed_games:
            g.pop("obs", None)
            g.pop("inv", None)

        old_logp_all = np.empty(total_steps_raw, dtype=np.float32)
        old_val_all = np.empty(total_steps_raw, dtype=np.float32)
        actor_val_all = np.empty(total_steps_raw, dtype=np.float32)
        top1_prob_all = np.empty(total_steps_raw, dtype=np.float32)

        with torch.inference_mode():
            for s in range(0, total_steps_raw, eval_batch_size):
                e = min(s + eval_batch_size, total_steps_raw)
                obs_t = torch.from_numpy(obs_all[s:e].astype(np.float32)).to(dev, non_blocking=True)
                inv_t = torch.from_numpy(inv_all[s:e].astype(np.float32)).to(dev, non_blocking=True)
                mask_t = torch.from_numpy(masks_all[s:e]).to(dev, non_blocking=True)
                act_t = torch.from_numpy(acts_all[s:e]).to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp and dev.type == "cuda"):
                    a_out = actor_eval(obs_t, mask_t, return_belief=False, return_value=True)
                    val_t = critic_eval(obs_t, inv_t)
                scaled = (a_out["logits"].float() / max(temperature, 1e-4)).masked_fill(~mask_t, -1e9)
                log_probs = F.log_softmax(scaled, dim=-1)
                probs = log_probs.exp()
                old_logp_all[s:e] = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1).cpu().numpy()
                old_val_all[s:e] = val_t.float().cpu().numpy()
                actor_val_all[s:e] = a_out["value"].float().cpu().numpy()
                top1_prob_all[s:e] = probs.max(dim=-1).values.cpu().numpy()

        all_keep_idx: list[np.ndarray] = []
        all_returns: list[np.ndarray] = []
        all_mc_returns: list[np.ndarray] = []
        all_advantages: list[np.ndarray] = []
        all_old_vals: list[np.ndarray] = []
        all_round_scores: list[np.ndarray] = []
        all_weights: list[np.ndarray] = []
        ep_pts: list[float] = []
        ep_ranks: list[int] = []

        cursor = 0
        for g in parsed_games:
            T = len(g["actions"])
            sl = slice(cursor, cursor + T)
            cursor += T

            pid = g["pid"]
            grp_feat = g["grp_feat"]
            final_scores = g["final_scores"]
            final_pt = g["final_pt"]
            kyoku_arr = g["kyoku"]
            masks_arr = g["masks"]
            old_val = old_val_all[sl]
            top1_p = top1_prob_all[sl]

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
            kyoku_rewards = np.zeros(n_k, dtype=np.float32)
            for k in range(n_k - 1):
                kyoku_rewards[k] = (phi[k + 1] - phi[k]) / 100.0
            kyoku_rewards[n_k - 1] = (final_pt - phi[n_k - 1]) / 100.0

            kyoku_score_deltas = np.zeros(n_k, dtype=np.float32)
            for k in range(n_k):
                cur_s = float(grp_feat[k, 3 + pid])
                nxt_s = float(grp_feat[k + 1, 3 + pid]) if k + 1 < n_k else float(final_scores[pid]) / 10000.0
                kyoku_score_deltas[k] = nxt_s - cur_s
            step_round_scores = kyoku_score_deltas[np.clip(kyoku_arr, 0, n_k - 1)]

            step_rewards = np.zeros(T, dtype=np.float32)
            kyoku_done = np.zeros(T, dtype=bool)
            for k in range(n_k):
                idxs = np.where(kyoku_arr == k)[0]
                if idxs.size > 0:
                    step_rewards[idxs[-1]] = kyoku_rewards[k]
                    kyoku_done[idxs[-1]] = True
            kyoku_done[T - 1] = True

            # Reset MC return & GAE at EVERY kyoku boundary!
            # GRP Phi(s_{k+1}) already encapsulates all future kyokus' expected pt,
            # so each kyoku is an independent episode with terminal reward (Phi(k+1)-Phi(k))/100.
            mc_ret = np.zeros(T, dtype=np.float32)
            running_g = 0.0
            for t in reversed(range(T)):
                if kyoku_done[t]:
                    running_g = step_rewards[t]
                else:
                    running_g = step_rewards[t] + gamma * running_g
                mc_ret[t] = running_g

            adv = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                if kyoku_done[t]:
                    delta = step_rewards[t] - old_val[t]
                    last_gae = delta
                else:
                    delta = step_rewards[t] + gamma * old_val[t + 1] - old_val[t]
                    last_gae = delta + gamma * gae_lambda * last_gae
                adv[t] = last_gae
            ret = adv + old_val

            non_forced = masks_arr.sum(axis=1) > 1
            if np.any(non_forced):
                global_idx = np.nonzero(non_forced)[0] + (cursor - T)
                all_keep_idx.append(global_idx)
                all_returns.append(ret[non_forced])
                all_mc_returns.append(mc_ret[non_forced])
                all_advantages.append(adv[non_forced])
                all_old_vals.append(old_val[non_forced])
                all_round_scores.append(step_round_scores[non_forced])

                if leverage_alpha > 0.0:
                    inv_sub = inv_all[global_idx].astype(np.float32)
                    tp_sub, _ = extract_belief_targets(inv_sub)
                    opp_tenpai = (tp_sub.sum(axis=-1) > 0.5).astype(np.float32)
                    can_call_or_riichi = masks_arr[non_forced, 37:45].any(axis=-1).astype(np.float32)
                    contested = (top1_p[non_forced] < 0.72).astype(np.float32)
                    late_round = (grp_feat[np.clip(kyoku_arr[non_forced], 0, n_k - 1), 0] >= 5).astype(np.float32)
                    raw_w = 0.35 + leverage_alpha * (
                        1.0 * contested + 1.0 * opp_tenpai + 0.8 * can_call_or_riichi + 0.6 * late_round
                    )
                    all_weights.append(raw_w.astype(np.float32))
                else:
                    all_weights.append(np.ones(global_idx.shape[0], dtype=np.float32))

            ep_pts.append(final_pt)
            ep_ranks.append(g["final_rank"] + 1)

        t_eval = time.perf_counter() - t2
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    keep_idx = np.concatenate(all_keep_idx, axis=0)
    obs_keep = obs_all[keep_idx].copy()
    inv_keep = inv_all[keep_idx].copy()
    masks_keep = masks_all[keep_idx].copy()
    acts_keep = acts_all[keep_idx].copy()
    old_logp_keep = old_logp_all[keep_idx].copy()
    n_parsed_games = len(parsed_games)
    del obs_all, inv_all, masks_all, acts_all, parsed_games
    ret_np = np.concatenate(all_returns, axis=0)
    mc_ret_np = np.concatenate(all_mc_returns, axis=0)
    adv_np = np.concatenate(all_advantages, axis=0)
    old_val_np = np.concatenate(all_old_vals, axis=0)
    round_sc_np = np.concatenate(all_round_scores, axis=0)
    weights_np = np.concatenate(all_weights, axis=0)
    weights_np = weights_np / max(float(weights_np.mean()), 1e-6)

    tenpai_np, waits_np = extract_belief_targets(inv_keep.astype(np.float32))

    var_y = float(np.var(ret_np))
    explained_var = 1.0 - float(np.var(ret_np - old_val_np)) / (var_y + 1e-8) if var_y > 1e-8 else 0.0
    critic_corr = float(np.corrcoef(old_val_np, mc_ret_np)[0, 1]) if (np.std(old_val_np) > 1e-7 and np.std(mc_ret_np) > 1e-7) else 0.0
    actor_val_keep = actor_val_all[keep_idx]
    var_mc = float(np.var(mc_ret_np))
    vhead_ev = 1.0 - float(np.var(mc_ret_np - actor_val_keep)) / (var_mc + 1e-8) if var_mc > 1e-8 else 0.0
    vhead_corr = float(np.corrcoef(actor_val_keep, mc_ret_np)[0, 1]) if (np.std(actor_val_keep) > 1e-7 and np.std(mc_ret_np) > 1e-7) else 0.0

    # Diagnostic: check call vs pass advantage bias directly!
    can_call_m = masks_keep[:, 38:43].any(axis=-1) & masks_keep[:, 45]
    chose_call_m = can_call_m & (acts_keep >= 38) & (acts_keep <= 42)
    chose_pass_m = can_call_m & (acts_keep == 45)
    call_adv_mean = float(adv_np[chose_call_m].mean()) if np.any(chose_call_m) else 0.0
    pass_adv_mean = float(adv_np[chose_pass_m].mean()) if np.any(chose_pass_m) else 0.0

    # Scale advantages by std WITHOUT global mean shift when critic is accurate (avoids cross-action bias),
    # and softly clip extreme yakuman/tobi outliers at +/- 4 std.
    adv_norm = np.clip(adv_np / (adv_np.std() + 1e-6), -4.0, 4.0)

    batch_dict = {
        "obs": torch.from_numpy(obs_keep),
        "invisible_obs": torch.from_numpy(inv_keep),
        "masks": torch.from_numpy(masks_keep),
        "actions": torch.from_numpy(acts_keep),
        "old_logp": torch.from_numpy(old_logp_keep),
        "returns": torch.from_numpy(ret_np),
        "mc_returns": torch.from_numpy(mc_ret_np),
        "advantages": torch.from_numpy(adv_norm),
        "round_scores": torch.from_numpy(round_sc_np),
        "tenpai": torch.from_numpy(tenpai_np.astype(np.float16)),
        "waits": torch.from_numpy(waits_np.astype(np.float16)),
        "step_weights": torch.from_numpy(weights_np),
    }
    rounds_denom = max(total_rounds, 1)
    games_denom = max(total_games_stat, 1)
    stats = {
        "games_played": float(n_parsed_games),
        "num_steps": float(len(keep_idx)),
        "mean_ep_pt": float(np.mean(ep_pts)),
        "mean_ep_rank": float(np.mean(ep_ranks)),
        "adv_std_raw": float(adv_np.std()),
        "explained_var": float(explained_var),
        "critic_corr": float(critic_corr),
        "vhead_ev": float(vhead_ev),
        "vhead_corr": float(vhead_corr),
        "call_adv_mean": float(call_adv_mean),
        "pass_adv_mean": float(pass_adv_mean),
        "win_rate": float(total_agari) / rounds_denom,
        "deal_in_rate": float(total_houjuu) / rounds_denom,
        "riichi_rate": float(total_riichi) / rounds_denom,
        "call_rate": float(total_fuuro) / rounds_denom,
        "tobi_rate": float(total_tobi) / games_denom,
        "t_sim": round(t_sim, 2),
        "t_parse": round(t_parse, 2),
        "t_eval": round(t_eval, 2),
        "t_rollout_total": round(time.perf_counter() - t_total0, 2),
    }
    return batch_dict, stats


def _belief_loss(
    out: dict[str, torch.Tensor],
    tenpai: torch.Tensor,
    waits: torch.Tensor,
    pos_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tp_loss = F.binary_cross_entropy_with_logits(out["tenpai_logits"].float(), tenpai)
    wt_logits = out["waits_logits"].float()
    tp_mask = tenpai.unsqueeze(-1)
    denom = (tp_mask.sum() * waits.shape[-1]).clamp_min(1.0)
    wt_bce = F.binary_cross_entropy_with_logits(wt_logits, waits, pos_weight=pos_w, reduction="none")
    wt_loss = (wt_bce * tp_mask).sum() / denom
    total = 0.2 * tp_loss + 0.5 * wt_loss
    return total, tp_loss, wt_loss


def ppo_v2_update(
    actor: MapleNet,
    critic: OracleCritic | PretrainedOracleCritic,
    bc_anchor: MapleNet,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rollout: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 512,
    ppo_epochs: int = 2,
    clip_eps: float = 0.15,
    kl_coef: float = 0.08,
    kl_mode: str = "reverse",
    belief_coef: float = 0.15,
    ent_coef: float = 0.0,
    target_approx_kl: float = 0.015,
    temperature: float = 1.0,
    critic_buffer: list[dict[str, torch.Tensor]] | None = None,
    update_actor: bool = True,
) -> dict[str, float]:
    """PPO v2 update with exact temperature-matched on-policy ratios, rolling critic buffer, KL anchor, and Belief preservation."""
    n = int(rollout["actions"].shape[0])
    actor.train(update_actor)
    critic.train()
    bc_anchor.eval()
    pos_w = torch.tensor(8.0, device=device, dtype=torch.float32)
    inv_temp = 1.0 / max(temperature, 1e-4)

    sums = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "score_loss": 0.0,
        "kl_bc": 0.0,
        "kl_bc_fwd": 0.0,
        "belief_loss": 0.0,
        "tenpai_loss": 0.0,
        "waits_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
    }
    n_critic_batches = 0
    n_actor_batches = 0
    actor_stopped = False

    # 1. Update Critic on rolling buffer WITHOUT torch.cat memory spike!
    buf_list = critic_buffer if (critic_buffer and len(critic_buffer) > 0) else [rollout]
    per_buf_samples = max(batch_size, (n if update_actor else 2 * n) // len(buf_list))
    for buf in buf_list:
        bn = int(buf["mc_returns"].shape[0])
        take = min(bn, per_buf_samples)
        b_perm = torch.randperm(bn)[:take]
        for start in range(0, take, batch_size):
            idx = b_perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            obs = buf["obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            inv = buf["invisible_obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            ret = buf["mc_returns"][idx].to(device=device, non_blocking=True)
            round_sc = buf["round_scores"][idx].to(device=device, non_blocking=True)

            opt_critic.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                val_pred, score_pred = critic(obs, inv, return_aux=True)
                v_pt_loss = F.smooth_l1_loss(val_pred.float(), ret, beta=0.5)
                v_sc_loss = F.smooth_l1_loss(score_pred.float(), round_sc, beta=0.5)
                v_loss = v_pt_loss + 0.25 * v_sc_loss
            scaler.scale(v_loss).backward()
            scaler.unscale_(opt_critic)
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            scaler.step(opt_critic)
            scaler.update()
            sums["value_loss"] += float(v_pt_loss.item())
            sums["score_loss"] += float(v_sc_loss.item())
            n_critic_batches += 1

    # 2. Update Actor on current on-policy rollout with EXACT temperature-matched log_probs
    if update_actor:
        for _ in range(ppo_epochs):
            if actor_stopped:
                break
            perm = torch.randperm(n)
            for start in range(0, n, batch_size):
                if actor_stopped:
                    break
                idx = perm[start : start + batch_size]
                if idx.numel() < 2:
                    continue

                obs = rollout["obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                mask = rollout["masks"][idx].to(device=device, non_blocking=True)
                act = rollout["actions"][idx].to(device=device, non_blocking=True)
                old_logp = rollout["old_logp"][idx].to(device=device, non_blocking=True)
                adv = rollout["advantages"][idx].to(device=device, non_blocking=True)
                tp = rollout["tenpai"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                wt = rollout["waits"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                sw = rollout["step_weights"][idx].to(device=device, dtype=torch.float32, non_blocking=True)

                opt_actor.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = actor(obs, mask, return_belief=(belief_coef > 0.0), return_value=False)
                    raw_logits = out["logits"].float()
                    # Exact behavior-policy temperature for on-policy PPO ratio (ratio == 1.0 at step 0!)
                    beh_logits = (raw_logits * inv_temp).masked_fill(~mask, -1e9)
                    beh_log_probs = F.log_softmax(beh_logits, dim=-1)
                    new_logp = beh_log_probs.gather(1, act.unsqueeze(1)).squeeze(1)

                    log_ratio = torch.clamp(new_logp - old_logp, -10.0, 10.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    p_loss = -(torch.min(surr1, surr2) * sw).mean()

                    # T=1.0 policy distribution for KL anchor vs BC & entropy
                    logits = raw_logits.masked_fill(~mask, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()
                    legal_probs = probs * mask.float()
                    legal_logp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
                    entropy = -(legal_probs * legal_logp).sum(dim=-1).mean()

                    with torch.no_grad():
                        bc_out = bc_anchor(obs, mask, return_belief=False, return_value=False)
                        bc_logits = bc_out["logits"].float().masked_fill(~mask, -1e9)
                        bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                        bc_probs = bc_log_probs.exp()

                    kl_rev = torch.where(mask, probs * (log_probs - bc_log_probs), torch.zeros_like(log_probs)).sum(dim=-1).mean()
                    kl_fwd = torch.where(mask, bc_probs * (bc_log_probs - log_probs), torch.zeros_like(log_probs)).sum(dim=-1).mean()
                    if kl_mode == "reverse":
                        kl_pen = kl_rev
                    elif kl_mode == "symmetric":
                        kl_pen = 0.5 * (kl_rev + kl_fwd)
                    else:
                        kl_pen = kl_fwd

                    if belief_coef > 0.0:
                        b_loss, tp_loss, wt_loss = _belief_loss(out, tp, wt, pos_w)
                    else:
                        b_loss = tp_loss = wt_loss = torch.zeros((), device=device)

                    actor_loss = p_loss + kl_coef * kl_pen + belief_coef * b_loss - ent_coef * entropy

                scaler.scale(actor_loss).backward()
                scaler.unscale_(opt_actor)
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                scaler.step(opt_actor)
                scaler.update()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
                    sums["policy_loss"] += float(p_loss.item())
                    sums["kl_bc"] += float(kl_rev.item())
                    sums["kl_bc_fwd"] += float(kl_fwd.item())
                    sums["belief_loss"] += float(b_loss.item())
                    sums["tenpai_loss"] += float(tp_loss.item())
                    sums["waits_loss"] += float(wt_loss.item())
                    sums["entropy"] += float(entropy.item())
                    sums["approx_kl"] += approx_kl
                    sums["clip_frac"] += clip_frac
                    n_actor_batches += 1
                    if target_approx_kl > 0.0 and approx_kl > 1.5 * target_approx_kl:
                        actor_stopped = True

    out_metrics = {
        "value_loss": sums["value_loss"] / max(n_critic_batches, 1),
        "score_loss": sums["score_loss"] / max(n_critic_batches, 1),
    }
    for k in ("policy_loss", "kl_bc", "kl_bc_fwd", "belief_loss", "tenpai_loss", "waits_loss", "entropy", "approx_kl", "clip_frac"):
        out_metrics[k] = sums[k] / max(n_actor_batches, 1)
    out_metrics["actor_batches"] = float(n_actor_batches)
    return out_metrics


def mc_value_update(
    actor: MapleNet,
    critic: OracleCritic | PretrainedOracleCritic,
    bc_anchor: MapleNet,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rollout: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 512,
    epochs: int = 2,
    q_tau: float = 0.012,
    mc_blend: float = 1.0,
    kl_coef: float = 0.08,
    belief_coef: float = 0.15,
    v_head_coef: float = 0.5,
    critic_buffer: list[dict[str, torch.Tensor]] | None = None,
    warmup_vhead_only: bool = False,
) -> dict[str, float]:
    """Mortal-style Dueling Soft-Q MC-RL update over MapleNet's native logits + value_head."""
    n = int(rollout["actions"].shape[0])
    actor.train()
    critic.train()
    bc_anchor.eval()
    pos_w = torch.tensor(8.0, device=device, dtype=torch.float32)

    sums = {
        "q_loss": 0.0,
        "v_head_loss": 0.0,
        "critic_loss": 0.0,
        "kl_bc": 0.0,
        "belief_loss": 0.0,
        "entropy": 0.0,
    }
    n_batches = 0

    # If warmup_vhead_only and we have a rolling buffer, train value_head across buffered iters smoothly!
    if warmup_vhead_only and critic_buffer and len(critic_buffer) > 0:
        per_buf = max(batch_size, n // len(critic_buffer))
        for buf in critic_buffer:
            bn = int(buf["mc_returns"].shape[0])
            take = min(bn, per_buf)
            b_perm = torch.randperm(bn)[:take]
            for start in range(0, take, batch_size):
                idx = b_perm[start : start + batch_size]
                if idx.numel() < 2:
                    continue
                obs = buf["obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
                ret_mc = buf["mc_returns"][idx].to(device=device, non_blocking=True)
                opt_actor.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = actor(obs, None, return_belief=False, return_value=True)
                    v_head_loss = F.smooth_l1_loss(out["value"].float(), ret_mc, beta=0.5)
                scaler.scale(v_head_loss).backward()
                scaler.unscale_(opt_actor)
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                scaler.step(opt_actor)
                scaler.update()
                sums["v_head_loss"] += float(v_head_loss.item())
                n_batches += 1
        return {k: v / max(n_batches, 1) for k, v in sums.items()}

    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue

            obs = rollout["obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            inv = rollout["invisible_obs"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            mask = rollout["masks"][idx].to(device=device, non_blocking=True)
            act = rollout["actions"][idx].to(device=device, non_blocking=True)
            ret_gae = rollout["returns"][idx].to(device=device, non_blocking=True)
            ret_mc = rollout["mc_returns"][idx].to(device=device, non_blocking=True)
            round_sc = rollout["round_scores"][idx].to(device=device, non_blocking=True)
            tp = rollout["tenpai"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            wt = rollout["waits"][idx].to(device=device, dtype=torch.float32, non_blocking=True)
            sw = rollout["step_weights"][idx].to(device=device, dtype=torch.float32, non_blocking=True)

            target_q = mc_blend * ret_mc + (1.0 - mc_blend) * ret_gae

            if mc_blend < 0.999:
                opt_critic.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    c_val, c_sc = critic(obs, inv, return_aux=True)
                    c_loss = F.smooth_l1_loss(c_val.float(), ret_mc, beta=0.5) + 0.25 * F.smooth_l1_loss(c_sc.float(), round_sc, beta=0.5)
                scaler.scale(c_loss).backward()
                scaler.unscale_(opt_critic)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                scaler.step(opt_critic)
            else:
                c_loss = torch.zeros((), device=device)

            opt_actor.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = actor(obs, mask, return_belief=(belief_coef > 0.0 and not warmup_vhead_only), return_value=True)
                v_pred = out["value"].float()
                v_head_loss = F.smooth_l1_loss(v_pred, target_q, beta=0.5)

                if warmup_vhead_only:
                    loss = v_head_loss
                    q_loss = torch.zeros((), device=device)
                    kl_rev = torch.zeros((), device=device)
                    b_loss = torch.zeros((), device=device)
                    entropy = torch.zeros((), device=device)
                else:
                    logits = out["logits"].float().masked_fill(~mask, -1e9)
                    log_probs = F.log_softmax(logits, dim=-1)
                    probs = log_probs.exp()

                    # Zero-mean advantage under detached policy probs so gradient focuses on Q calibration
                    safe_logits = torch.where(mask, logits, torch.zeros_like(logits))
                    mean_logit = (probs.detach() * safe_logits).sum(dim=-1, keepdim=True)
                    adv_q = q_tau * (safe_logits - mean_logit)
                    # Detach v_pred in Q branch so policy logits only learn action advantage (R_k - V(s))!
                    q_all = v_pred.detach().unsqueeze(-1) + adv_q
                    q_taken = q_all.gather(1, act.unsqueeze(1)).squeeze(1)

                    q_loss = (F.smooth_l1_loss(q_taken, target_q, beta=0.5, reduction="none") * sw).mean()

                    with torch.no_grad():
                        bc_out = bc_anchor(obs, mask, return_belief=False, return_value=False)
                        bc_logits = bc_out["logits"].float().masked_fill(~mask, -1e9)
                        bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                        bc_probs = bc_log_probs.exp()
                    kl_rev = torch.where(mask, probs * (log_probs - bc_log_probs), torch.zeros_like(log_probs)).sum(dim=-1).mean()
                    kl_fwd = torch.where(mask, bc_probs * (bc_log_probs - log_probs), torch.zeros_like(log_probs)).sum(dim=-1).mean()
                    kl_sym = 0.5 * (kl_rev + kl_fwd)

                    legal_probs = probs * mask.float()
                    legal_logp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
                    entropy = -(legal_probs * legal_logp).sum(dim=-1).mean()

                    if belief_coef > 0.0:
                        b_loss, _, _ = _belief_loss(out, tp, wt, pos_w)
                    else:
                        b_loss = torch.zeros((), device=device)

                    loss = q_loss + v_head_coef * v_head_loss + kl_coef * kl_sym + belief_coef * b_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt_actor)
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            scaler.step(opt_actor)
            scaler.update()

            sums["q_loss"] += float(q_loss.item())
            sums["v_head_loss"] += float(v_head_loss.item())
            sums["critic_loss"] += float(c_loss.item())
            sums["kl_bc"] += float(kl_rev.item())
            sums["belief_loss"] += float(b_loss.item())
            sums["entropy"] += float(entropy.item())
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in sums.items()}
