# AkaFox

**AkaFox** is a specialized deep reinforcement learning agent for four-player Riichi Mahjong (Tenhou Houou ruleset), built on the **MapleNet** suit-aware tile-token Transformer architecture and trained over the complete 46-dimensional action space (discards, riichi, chi, pon, kan, agari, kyushu kyuhai, and pass).

## Architecture & Methodology

- **MapleNet (`akafox.model.MapleNet`)**: A ~21M-parameter hybrid neural architecture over 35 structured tokens (`[GLOBAL]` + 34 tile types). Suit-isolated local convolutions capture intra-suit sequence and block shapes without cross-suit boundary leakage, followed by Transformer self-attention blocks to model long-range tile interactions (suji, kabe, sanshoku, dora synergy, and multi-opponent discards).
- **Multi-Task Behavioral Cloning & Belief Modeling (Stage 1)**: Pretrained on full-game Tenhou Houou logs (`hhim8826/tenhou-houou-mjai`) with joint policy supervision (46 actions) and auxiliary opponent belief heads (tenpai status and wait distributions), alongside a **Global Reward Predictor (GRP)** for expected final rank points.
- **Asymmetric RL Fine-Tuning (Stage 2)**: Self-play PPO with an **Oracle Critic** (which observes hidden opponent hands and remaining wall during training only to reduce advantage variance), **GRP Potential-Based Reward Shaping (PBRS)** for unbiased rank-aware credit assignment across kyoku boundaries, KL anchoring to the BC prior, and an evolving historical opponent pool.
- **Duplicate Arena Evaluation**: Automated 1v3 duplicate evaluation powered by `libriichi` with seed-clustered 95% confidence intervals and detailed round statistics (win rate, deal-in rate, riichi rate, call rate, and rank distribution).

## Repository Layout

```text
AkaFox/
├── docs/
│   └── DESIGN.md            # Technical design, reward formulation, and architecture notes
├── src/akafox/
│   ├── features.py          # libriichi v4 feature constants and belief-target extraction
│   ├── grp.py               # Global Reward Predictor and PBRS potential calculation
│   ├── model.py             # MapleNet (actor + belief + value) and OracleCritic
│   ├── engines.py           # MapleNetEngine and MortalOnnxEngine for libriichi arena
│   ├── arena.py             # 1v3 duplicate arena runner and seed-clustered statistics
│   ├── dataset.py           # Memory-mapped shards and on-the-fly Parquet streaming dataset
│   └── ppo.py               # Self-play rollout collector, GRP PBRS, and PPO updater
├── scripts/
│   ├── extract_dataset.py   # Multiprocessing 46-action + Oracle + Belief + GRP extractor
│   ├── train_grp.py         # GRP training script
│   ├── train_bc.py          # Stage 1 multi-task pretraining (--resume, FP16 AMP)
│   ├── train_ppo.py         # Stage 2 PPO fine-tuning (--resume, FP16 AMP, opponent pool)
│   ├── eval_arena.py        # 1v3 duplicate arena evaluation CLI
│   └── cluster/             # Setup and resumable pipeline scripts for single-GPU RTX 2080 Ti nodes
└── tests/
    └── test_smoke.py        # End-to-end verification checks
```

## Quick Start

```bash
# Editable install (requires libriichi built separately as a runtime dependency)
pip install --no-deps -e .

# Run verification checks
python tests/test_smoke.py

# Run 1v3 duplicate arena evaluation
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

For single-GPU RTX 2080 Ti cluster deployment, see [scripts/cluster/README.md](scripts/cluster/README.md).

## Dependencies & Attribution

- Game simulation, state encoding, and duplicate arena execution rely on [`libriichi`](https://github.com/Equim-chan/Mortal) (AGPL-3.0-or-later, kept strictly as an external runtime dependency and excluded from this repository).
- Baseline evaluation checkpoints use third-party weights (`hhim8826/mortal3-b40c192`) for offline benchmarking.
