<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  Deep reinforcement learning agent (<strong>MapleNet</strong>) and local interactive Riichi Mahjong workbench for playing against AI, reviewing MJAI replays, tracking stats, and calculating hand efficiency &amp; scores.
</p>

<p align="center">
  <img src="docs/screenshots/en/in-game.png" alt="AkaFox Playground Table" width="100%" />
</p>

<details open>
  <summary><strong>Screenshots</strong></summary>
  <table>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/en/homepage.png" alt="Welcome Hub" /><br /><sub>Welcome Hub</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/en/ai-analysis.png" alt="Live AI Analysis" /><br /><sub>Live AI Analysis &amp; Tenpai/Wait Prediction</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/en/replay.png" alt="Replay Review" /><br /><sub>Replay Review (Match Overview &amp; Kyoku Grading)</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/en/statistics.png" alt="Statistics Dashboard" /><br /><sub>Statistics Dashboard &amp; Best Hand</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/en/toolbox-tenpai.png" alt="Tenpai / Shanten Toolbox" /><br /><sub>Toolbox — Tenpai / Shanten</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/en/toolbox-score.png" alt="Score Calculator Toolbox" /><br /><sub>Toolbox — Yaku / Han / Fu Score Calculator</sub></td>
    </tr>
  </table>
</details>

---

## Architecture & Methodology

- **MapleNet (`akafox.model.MapleNet`)**: A ~21M-parameter hybrid neural architecture over 35 structured tokens (`[GLOBAL]` + 34 tile types). Suit-isolated local convolutions capture intra-suit sequence and block shapes without cross-suit boundary leakage, followed by Transformer self-attention blocks modeling long-range tile interactions (suji, kabe, sanshoku, dora synergy, and multi-opponent discards).
- **Multi-Task Behavioral Cloning & Belief Modeling (Stage 1)**: Pretrained on full-game Tenhou Houou logs (`hhim8826/tenhou-houou-mjai`) with joint 46-action policy supervision and auxiliary opponent belief heads (tenpai status and wait distributions), alongside a **Global Reward Predictor (GRP)** for expected final rank points.
- **Asymmetric RL Fine-Tuning (Stage 2)**: Self-play PPO with an **Oracle Critic** (observing hidden opponent hands and wall during training only to reduce advantage variance), **GRP Potential-Based Reward Shaping (PBRS)** for unbiased rank-aware credit assignment across kyoku boundaries, KL anchoring to the BC prior, and an evolving historical opponent pool.
- **Duplicate Arena Evaluation**: Automated 1v3 duplicate evaluation powered by `libriichi` with seed-clustered 95% confidence intervals and detailed round statistics (win rate, deal-in rate, riichi rate, call rate, and rank distribution).
- **Interactive Table (`libriichi.arena.InteractiveTable`)**: A locally patched `libriichi` primitive that advances a match one decision point at a time with four independent seats, exposing per-seat `PlayerState` plus an optional god-view snapshot, verified to match `arena.OneVsThree` event-for-event on identical seeds.

---

## AkaFox Playground

A full-featured local web workbench built on FastAPI + WebSocket and Vanilla TypeScript + Vite.

### Core Modules

- **Human & AI Matches**: Configure all four seats freely with Human, **AkaFox (MapleNet)** checkpoints, **Mortal v3 / v4 ONNX**, or the built-in **Tile-Efficiency Heuristic**. Supports **Single Kyoku**, **East-only (Tonpuu)**, and **Hanchan** matches with native 4-player Tenhou rules (plus ruleset presets and Tobi toggle).
- **Majsoul-Style Animated Table**: Fixed `1440×810` viewport-scaled canvas with CC0 SVG tile faces, deterministic timeline animations (`deal`, `draw`, `discard`, `meld`, `riichi`, call bursts, and sequential multi-ron settlement playback), 5-slot Dora/Ura indicator rack, ivory riichi/honba sticks, and animated Yaku + Fu + score-transfer settlement dialogs.
- **Live AI Analysis & God View**:
  - Left utility strip toggles **Auto-Agari**, **No Calls**, **Auto-Tsumogiri**, and **God View** (in-place face-up opponent hands).
  - Integrated **AI Analysis** toggle & overlay button beside the player seat plate: enabling displays absolute discard probabilities directly on the hand; opening reveals a translucent split overlay with action probability bars on the left and a 3-opponent Tenpai/Wait belief table with confidence readouts on the right.
- **Replay Library, AI Review & Stats**:
  - Automatic archiving of finished matches (and exited matches with at least one completed kyoku), standard **MJAI log import**, favorites filtering, inline renaming, and confirmation dialogs.
  - **Split Replay Analysis Panel**: **Match Overview** (overall S–F AI grade defaulting to MapleNet `bc_best` + average Haipai opening-hand score) and **Current Kyoku** (kyoku switcher, per-kyoku grade, per-kyoku Haipai score, and filterable blunder list `This Kyoku / All`), alongside the same live AI Analysis overlay at any decision step.
  - **Stats Dashboard**: Overall rating & average rank hero, rank distribution, recent 10-game rank trend chart, core metrics, and Best Win showcase with winning hand and direct replay link.
- **Riichi Mahjong Toolbox**:
  - **Tenpai / Shanten Calculator** (13/14-tile shanten, waits, and pure tile-efficiency optimal discards with meld support).
  - **Score Calculator** (automatic sorting with the 14th tile fixed as winning tile, Dora/Ura indicators, wind/honba/kyoutaku and situational yaku flags, rendering a settlement-style Yaku/Fu breakdown modal).
- **4-Language UI (i18n) & URL Routing**:
  - Instant client-side localization in **简体中文 (`zh-CN`)**, **繁體中文 (`zh-TW`)**, **English with Romaji Mahjong terms (`en`)**, and **日本語 (`ja`)**, configurable from the Home top-right Settings modal.
  - Unified query-driven routing (`?view=...`, `?session=...`, `?replay=...`) with full browser Back/Forward support.

### Controls & Keyboard Shortcuts

- **In-Game Keyboard Controls** *(opt-in via in-game Table Settings)*:
  - **Discard**: Automatically focuses the rightmost legal tile each turn; `←` / `→` moves focus, `Enter` discards.
  - **Calls & Special Actions**: `H` Agari (Ron/Tsumo), `R` Riichi, `P` Pon, `C` Chi, `K` Kan, `N` Kyuushu Kyuuhai, `Space` Pass.
  - **Multi-Option Call Picker**: Consolidated Chi / Pon / Kan buttons open a tile-preview picker whenever multiple combinations exist (`←` / `→` to select from leftmost default, `Enter` to confirm, `Esc` to cancel — always active for both mouse and keyboard).
  - **Settlement Dialog**: `Enter` confirms and advances to the next kyoku.
- **Replay & Modals**: `←` / `→` steps backward/forward in replay review; `Esc` closes active modals and overlays.

---

## Quick Start

### 1. Install & Run Playground

```bash
# Editable install with Playground dependencies (requires libriichi installed separately)
pip install -e ".[playground]"

# Launch local Playground server (serves the prebuilt frontend bundle out of the box)
python scripts/run_playground.py --port 8000
```

Open `http://127.0.0.1:8000` in your browser. The server automatically discovers MapleNet checkpoints (`runs/**/*_actor.pt`, `ckpt_*.pt`) and ONNX models (`runs|assets/**/*.onnx`), loading them lazily into a bounded LRU cache.

> **Pretrained Weights (`v0.1.0`)**: Download `bc_best_actor.pt` from [GitHub Releases (`v0.1.0`)](https://github.com/baiweichihu/AkaFox/releases/tag/v0.1.0) and place it at `runs/bc_maplenet_full_4090/bc_best_actor.pt` so Playground and Replay Review automatically detect it.

### 2. Training, Evaluation & Verification

```bash
# Run Python smoke & unit tests
python tests/test_smoke.py
pytest tests/

# Drive a full hanchan through InteractiveTable (4 seats, view-isolation + god-view checks)
python scripts/smoke_interactive.py --seed 20261213

# Run 1v3 duplicate arena evaluation
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

For single-GPU RTX 2080 Ti cluster deployment, see [scripts/cluster/README.md](scripts/cluster/README.md).

### 3. Frontend Development & Tests

The frontend uses Vite + Vanilla TypeScript (no heavy UI framework) and builds directly into `src/akafox/playground/static/`.

```bash
cd web
npm install
npm test             # Vitest unit tests (timeline scheduler & 4-locale i18n parity)
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run dev          # Hot reload on :5173, proxying /api and /ws to :8000
```

---

## Playground HTTP & WebSocket API

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | Discovered models, speeds, rule presets, and obs version |
| `POST /api/sessions` | Create a match (`seats`, `human_seat`, `length`, `speed`, `god_view`, `rule_set`, `rules`, `seed`) |
| `GET /api/sessions/{id}` / `DELETE /api/sessions/{id}` | Fetch live client state or end session (auto-archiving completed kyokus) |
| `POST /api/sessions/{id}/action` | Submit human move (`{action}`, `{action, kan_tile}`, or `{mjai}`) |
| `POST /api/sessions/{id}/settlement/ack` | Acknowledge kyoku settlement and resume autoplay |
| `PATCH /api/sessions/{id}/settings` | Update `god_view`, `speed`, and active `advisor_models` |
| `GET /api/sessions/{id}/timeline` / `/log` | Full recorded timeline or standard MJAI event array |
| `WS /ws/{id}` | Real-time state push after every match mutation |
| `GET /api/replays` / `POST /api/replays/import` | List saved replays or validate/import standard MJAI logs |
| `GET /api/replays/{id}` / `/frame` / `POST /analyze` | Replay metadata, step-by-step table frames, and AI examiner reports |
| `PATCH /api/replays/{id}` / `DELETE /api/replays/{id}` | Rename, star/favorite, or delete saved replays |
| `GET /api/stats/human` | Aggregated human match stats, rank trend, and best win |
| `POST /api/tools/tenpai` / `/score` | Offline 13/14-tile tenpai/shanten & yaku/fu score calculators |

Server-side guarantees:
- **View Isolation**: Hidden opponent hands, remaining wall, and ura-dora indicators are omitted from payloads unless `god_view` is enabled.
- **Advisor Parity**: Action probabilities are computed from the exact masked logits used for play, and MapleNet's belief head (`tenpai` / `waits`) is reported directly.

---

## Repository Layout

```text
AkaFox/
├── docs/
│   └── DESIGN.md                     # Technical design, reward formulation, and architecture notes
├── src/akafox/
│   ├── features.py                   # libriichi v4 feature constants and belief-target extraction
│   ├── grp.py                        # Global Reward Predictor and PBRS potential calculation
│   ├── model.py                      # MapleNet (actor + belief + value) and OracleCritic
│   ├── engines.py                    # MapleNetEngine and MortalOnnxEngine for libriichi arena
│   ├── arena.py                      # 1v3 duplicate arena runner and seed-clustered statistics
│   ├── dataset.py                    # Memory-mapped shards and Parquet streaming dataset
│   ├── ppo.py                        # Self-play rollout collector, GRP PBRS, and PPO updater
│   └── playground/                   # FastAPI server, InteractiveTable session, replays & tools
│       ├── server.py                 # HTTP & WebSocket API
│       ├── session.py                # Match state machine & session views
│       ├── advisor.py                # Single-model live policy + belief analysis
│       ├── registry.py               # Model discovery & bounded LRU cache
│       ├── calculator.py             # Tenpai/shanten, score & opening-hand (Haipai) calculators
│       ├── settlement.py             # Server-side Yaku/Fu/point settlement breakdown
│       ├── replays.py                # Replay store + replay_{import,frames,analysis,stats}.py
│       └── static/                   # Prebuilt frontend bundle served at `/`
├── scripts/
│   ├── extract_dataset.py            # Multiprocessing 46-action + Oracle + Belief + GRP extractor
│   ├── train_{grp,bc,ppo}.py         # GRP, Stage 1 BC, and Stage 2 PPO training entrypoints
│   ├── eval_arena.py                 # 1v3 duplicate arena evaluation CLI
│   ├── smoke_interactive.py          # InteractiveTable full-hanchan smoke test
│   ├── run_playground.py             # Playground server entrypoint
│   └── cluster/                      # Single-GPU RTX 2080 Ti training pipeline scripts
├── patches/
│   └── libriichi-interactive-table.patch  # Local libriichi patch (`third_party/` is gitignored)
├── web/                              # Playground frontend (Vite + Vanilla TS + Vitest)
│   ├── public/
│   │   ├── akafox-logo.svg           # Official AkaFox brand & avatar SVG emblem
│   │   └── tiles/                    # CC0 SVG tile faces
│   └── src/
│       ├── game/                     # Deterministic table animation timeline & tests
│       ├── i18n/                     # 4-locale UI & domain translations (zh-CN/zh-TW/en/ja)
│       ├── store/                    # Query-driven router & modular state stores
│       ├── styles/                   # Theme, motion & table-motion stylesheets
│       └── views/                    # Welcome/Setup, Table, Replays, Stats, Toolbox & Modals
└── tests/
    ├── test_smoke.py                 # End-to-end model & training smoke checks
    ├── test_playground.py            # Registry, advisor, session, replays & HTTP API tests
    └── test_interactive_parity.py    # InteractiveTable vs arena event-for-event parity
```

---

## Dependencies & Attribution

- Game simulation, state encoding, and duplicate arena execution rely on [`libriichi`](https://github.com/Equim-chan/Mortal) (AGPL-3.0-or-later, kept strictly as an external runtime dependency and excluded from this repository).
- Baseline evaluation checkpoints use third-party Mortal weights (`mortal3` / `mortal4`) for offline benchmarking (`assets/` is gitignored).
- Tile face artwork in the playground comes from [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles), released into the public domain under CC0 1.0.
- Yaku, fu, and point breakdowns use the [`mahjong`](https://github.com/MahjongRepository/mahjong) Python package (MIT).
- UI iconography uses [`lucide`](https://lucide.dev/) (ISC).

## License

This project is licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [LICENSE](LICENSE) for details.
