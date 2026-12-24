<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

**AkaFox** is a specialized deep reinforcement learning agent for four-player Riichi Mahjong (Tenhou Houou ruleset), built on the **MapleNet** suit-aware tile-token Transformer architecture and trained over the complete 46-dimensional action space (discards, riichi, chi, pon, kan, agari, kyushu kyuhai, and pass).

## Architecture & Methodology

- **MapleNet (`akafox.model.MapleNet`)**: A ~21M-parameter hybrid neural architecture over 35 structured tokens (`[GLOBAL]` + 34 tile types). Suit-isolated local convolutions capture intra-suit sequence and block shapes without cross-suit boundary leakage, followed by Transformer self-attention blocks to model long-range tile interactions (suji, kabe, sanshoku, dora synergy, and multi-opponent discards).
- **Multi-Task Behavioral Cloning & Belief Modeling (Stage 1)**: Pretrained on full-game Tenhou Houou logs (`hhim8826/tenhou-houou-mjai`) with joint policy supervision (46 actions) and auxiliary opponent belief heads (tenpai status and wait distributions), alongside a **Global Reward Predictor (GRP)** for expected final rank points.
- **Asymmetric RL Fine-Tuning (Stage 2)**: Self-play PPO with an **Oracle Critic** (which observes hidden opponent hands and remaining wall during training only to reduce advantage variance), **GRP Potential-Based Reward Shaping (PBRS)** for unbiased rank-aware credit assignment across kyoku boundaries, KL anchoring to the BC prior, and an evolving historical opponent pool.
- **Duplicate Arena Evaluation**: Automated 1v3 duplicate evaluation powered by `libriichi` with seed-clustered 95% confidence intervals and detailed round statistics (win rate, deal-in rate, riichi rate, call rate, and rank distribution).
- **Interactive Table (`libriichi.arena.InteractiveTable`)**: A locally patched `libriichi` primitive that advances a single hanchan one decision point at a time with four independent seats, exposing per-seat `PlayerState` (for model input and human reaction validation) plus an optional god-view snapshot (other hands, wall, ura dora) for debugging and UI. Verified to replay `arena.OneVsThree` event-for-event on identical seeds.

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
│   ├── ppo.py               # Self-play rollout collector, GRP PBRS, and PPO updater
│   └── playground/          # Interactive multi-model table (registry/advisor/session/server)
├── scripts/
│   ├── extract_dataset.py   # Multiprocessing 46-action + Oracle + Belief + GRP extractor
│   ├── train_grp.py         # GRP training script
│   ├── train_bc.py          # Stage 1 multi-task pretraining (--resume, FP16 AMP)
│   ├── train_ppo.py         # Stage 2 PPO fine-tuning (--resume, FP16 AMP, opponent pool)
│   ├── eval_arena.py        # 1v3 duplicate arena evaluation CLI
│   ├── smoke_interactive.py # InteractiveTable full-hanchan smoke test + view-isolation checks
│   ├── run_playground.py    # Playground server (FastAPI + WebSocket)
│   └── cluster/             # Setup and resumable pipeline scripts for single-GPU RTX 2080 Ti nodes
├── patches/
│   └── libriichi-interactive-table.patch  # Local libriichi patch (third_party/ is gitignored)
├── web/                     # Playground frontend (Vite + vanilla TS, builds into the package)
│   ├── src/                 # tiles.ts + views/{setup,game,table,modals}.ts
│   └── public/tiles/        # CC0 tile face SVGs (copied into the package on build)
└── tests/
    ├── test_smoke.py        # End-to-end verification checks
    ├── test_playground.py   # Registry, advisor, session state machine and HTTP API
    └── test_interactive_parity.py  # InteractiveTable vs arena event-for-event parity
```

## Quick Start

```bash
# Editable install (requires libriichi built separately as a runtime dependency)
pip install --no-deps -e .

# Run verification checks
python tests/test_smoke.py

# Drive a full hanchan through InteractiveTable (4 seats, view-isolation + god-view checks)
python scripts/smoke_interactive.py --seed 20261213

# Run 1v3 duplicate arena evaluation
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

For single-GPU RTX 2080 Ti cluster deployment, see [scripts/cluster/README.md](scripts/cluster/README.md).

## Interactive Playground

A local web workbench for playing and debugging games where each of the four seats can be a human, an AkaFox checkpoint, Mortal v3, or `tsumogiri`. It is built on the locally patched `libriichi.arena.InteractiveTable`.

```bash
pip install -e ".[playground]"          # fastapi + uvicorn + mahjong
python scripts/run_playground.py --port 8000
```

The server discovers every `runs/**/*_actor.pt` / `ckpt_*.pt` / `runs|assets/**/*.onnx` policy, loads them lazily into a bounded LRU cache, and exposes:

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | Discovered models, speeds, obs version |
| `POST /api/sessions` | Create a table: `{seats: [{kind, model_id}], human_seat, seed, seed_key, length, speed, god_view, advisor_models}` |
| `GET /api/sessions/{id}` | Full client state (board + legal actions + advisor panel + pending settlement) |
| `POST /api/sessions/{id}/action` | Human move: `{action}` (46-dim index), `{action, kan_tile}`, or `{mjai}` |
| `POST /api/sessions/{id}/undo` / `redo` / `rewind` | Step back to the previous human decision, replay, or jump |
| `POST /api/sessions/{id}/settlement/ack` | Dismiss the kyoku result card; autoplay resumes |
| `PATCH /api/sessions/{id}/settings` | Toggle `god_view`, `speed`, `advisor_models` |
| `GET /api/sessions/{id}/timeline` | Every recorded decision and its mjai events |
| `GET /api/sessions/{id}/log` | Standard mjai event array for export |
| `WS /ws/{id}` | State push after every mutation |

Two guarantees enforced server-side:

- **View isolation**: `hidden` (other hands, wall, ura dora) is absent from the payload unless `god_view` is on; the engine omits the keys entirely rather than blanking them.
- **Advisor parity**: action probabilities come from the same masked logits the seat uses to move, and the AkaFox belief head (`tenpai` / `waits`) is shown as-is, so it can be compared against the god-view ground truth.

### Frontend

Vite + vanilla TypeScript (no UI framework), built into `src/akafox/playground/static/` so the server serves it without extra steps. The committed bundle means `python scripts/run_playground.py` works on a fresh clone.

```bash
cd web
npm install
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run dev          # hot reload on :5173, proxying /api and /ws to :8000
```

The UI is a full-viewport Majsoul-style table, not a dashboard: a fixed 1440x810 canvas scaled to the window, so there are no scrollbars at any resolution. It renders public-domain (CC0) SVG tile faces from [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles) (`web/public/tiles/`, 37 faces plus the teal back), four standing hands on the table edges, four rotated discard rivers with sideways riichi tiles, melds anchored at each seat's bottom-right (ankan drawn as `[back, face, face, back]`, kakan stacked), a 5-slot dora rack with riichi/honba sticks in the top-left, and a centre well with rotated score readouts, wind badges, an active-seat glow and placed riichi sticks.

Each kyoku ends with a separate settlement dialog (yaku names + han, total han/fu, hand points, winning hand and dora/ura indicators, four-seat score changes and arrows). The engine pauses at the end of the kyoku, keeping the finished table visible behind the dialog until it is acknowledged; the yaku breakdown is computed server-side with Tenhou rules and verified against the engine's own score deltas. After riichi the human seat's single forced discard is played automatically; only real decisions (kan, win, ...) wait for input. A standalone welcome landing page leads into the setup page, which only arranges the four seats; the top-right settings dialog holds the rule preset (雀魂 / 天凤 / Mリーグ / custom), game settings (length, AI speed, initial god view, wall seed), and the discovered model library. Rule presets and custom toggles are carried in the session state; starting points, aka dora and negative-points-continue (tobi) are wired into `InteractiveTable` today.

There are no persistent panels. A god-view toggle simply flips the three opponents' standing hands face-up in place (live shanten badges, true waits highlighted) instead of opening a separate view; the wall, rinshan and ura indicators live in the settings modal. The AI advisor opens as a translucent centre overlay: 2-4 models evaluated on the same `obs`, per-action probability bars, consensus and largest disagreements, and the AkaFox belief head scored against the true hands when god view is on.

Keyboard: `P` pass, `U` undo, `R` redo, `G` god view, `A` advisor overlay, `S` settings, `Esc` close. The left strip (`自动和牌 / 允许鸣牌 / 上帝视角 / 概率提示`) toggles auto-agari, mute-calls, god view and the hand probability hints.


## Dependencies & Attribution

- Game simulation, state encoding, and duplicate arena execution rely on [`libriichi`](https://github.com/Equim-chan/Mortal) (AGPL-3.0-or-later, kept strictly as an external runtime dependency and excluded from this repository).
- Baseline evaluation checkpoints use third-party weights (`hhim8826/mortal3-b40c192`) for offline benchmarking.
- Tile face artwork in the playground comes from [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles), released into the public domain under CC0 1.0.
- Yaku / fu / point breakdowns in the settlement dialog use the [`mahjong`](https://github.com/MahjongRepository/mahjong) Python package (MIT).
