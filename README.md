<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  Hierarchical deep learning Riichi Mahjong AI (<strong>MapleNet-v2</strong>) and interactive workbench (local server &amp; 100% client-side browser WASM) for playing against AI, reviewing MJAI replays, tracking stats, and calculating hand efficiency &amp; scores.
</p>

<p align="center">
  <a href="https://baiweichihu.github.io/AkaFox/"><strong>Play Online (Browser WASM · Zero Install)</strong></a> ·
  <a href="https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0"><strong>Release v0.2.0 Weights</strong></a> ·
  <a href="docs/RELEASE_NOTES_v0.2.0.md"><strong>v0.2.0 Release Notes</strong></a>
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

## MapleNet-v2 (`v0.2.0`) Benchmarks & Architecture

> **Versioning Convention**: `v0.1.0` / `v0.2.0` refer to **AkaFox software & GitHub Release versions**; **`MapleNet-v1`** / **`MapleNet-v2`** refer to **MapleNet model generations**.

### 2,400-Game Out-of-Sample (OOS) Dual-Benchmark Results

Evaluated in 1v3 duplicate arenas (`libriichi`, unseen seeds `seed_start=40000, seed_key=20261227`, 1,200 games vs **Mortal v4 S42** + 1,200 games vs **Mortal v3**; seed-clustered 95% CI, lower avg rank is stronger, baseline `2.5000`):

| Model | Spec & Size | CPU Latency (bs=1 p50) | vs Mortal v4 S42 (1,200g) | vs Mortal v3 (1,200g) | **2,400g Combined Avg Rank** | Belief (`tenpai / waits BCE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** *(recommended default)* | `4+1+1×256` INT8 ONNX (**8.42 MB**) | **`2.60 ms`** | **`2.4633 ± 0.0528`** (`+5.25 pt`, deal-in `11.04%`) | **`2.4050 ± 0.0575`** (`+7.20 pt`, deal-in `10.58%`) | **`2.4342`** (`-0.0821` vs v1!) | `0.1418 / 0.5600` (`94.44%`) |
| **`MapleNet-v2` Full** | `6+2+2×384` FP32 (22.33M, 85.24 MB) | — | **`2.4875 ± 0.0571`** (`+1.76 pt`, deal-in `10.73%`) | **`2.4283 ± 0.0576`** (`+4.50 pt`, deal-in `11.07%`) | **`2.4579`** (`-0.0584` vs v1) | **`0.1399 / 0.5585`** (`94.54%`) |
| `MapleNet-v1` Full (`bc_best`, `v0.1.0`) | `8L×384` FP32 (20.97M, 83.93 MB) | — | `2.5383` | `2.4942` | `2.5163` | `0.1401 / 0.5594` |
| `MapleNet-v1-lite` (`v0.1.1`) | `6L×256` INT8 ONNX (8.90 MB) | `2.09 ms` | `2.4750` *(400g screen)* | `2.5700` *(400g screen)* | — | — |

- In a 400-game direct head-to-head match, **`MapleNet-v2` Full** defeated **`MapleNet-v1` (`bc_best`)** with **`2.4525 ± 0.0863`** avg rank (`+4.16 pt`).
- **`MapleNet-v2-lite`** achieves **`95.05%`** top-1 agreement with its 85 MB teacher while running at **`2.60 ms/step`** on CPU and fitting cleanly into browser WASM.

### Architecture & Training Methodology

- **MapleNet-v2 (`akafox.model_v2.MapleNetV2`)**: A 3-stage hierarchical reading architecture over **38 structured tokens** (`[GLOBAL]` + 3 dedicated `[OPP]` opponent tokens + 34 `[TILE]` tokens) with suit-isolated local convolutions:
  1. **Stage 1 — Opponent Reading & Threat Perception**: Explicitly predicts opponent `tenpai`, 34-tile `waits`, `opp_progress`, and `opp_threat` supervised directly from ground-truth hidden hands, then injects 6-dim per-tile deal-in risk features and global threat summaries back into token embeddings.
  2. **Stage 2 — Soft Push/Pivot/Fold Stance Bottleneck**: Learns a differentiable 3-way `stance_probs = [Push, Pivot, Fold]` vector modulating upper layers.
  3. **Stage 3 — 3-Pathway Decision Head**: Blends specialized Offense, Pivot, and Defense discard pathways via `stance_probs`, paired with an Aka-5 residual head, threat-aware non-discard head (Riichi/Calls/Pass), and value head.
- **CC BY 4.0 Training & Hard-Step Upweighting**: Trained exclusively on **RiichiLab (`riichi.dev`)** public 4-player ranked archives from **`2026-12-13` (UTC) onward** (CC BY 4.0) with smooth per-seat rating weighting, rule-tree disagreement hard-example upweighting (`val_acc_hard`), and Stage B Top-40 elite annealing polish.
- **Distillation, INT8 Quantization & Interpretable Rule Trees**: Knowledge-distilled into `MapleNet-v2-lite` (`8.42 MB` dynamic INT8 ONNX) and ultra-compact zero-NN rule trees (`MapleNet-v1-tree` / `MapleNet-v2-tree`).
- **RiichiLab Bot Family**: Live ranked ladder bots on [RiichiLab (`riichi.dev`)](https://riichi.dev/) — **`MapleNet-v2-lite`**, **`MapleNet-v2-tree`**, **`MapleNet-v1-lite`**, and **`MapleNet-v1-tree`**.
- **Interactive Table (`libriichi.arena.InteractiveTable`)**: Locally patched `libriichi` primitive driving matches one decision at a time with 4 independent seats and event-for-event parity with `arena.OneVsThree`, also compiled to WebAssembly for zero-install browser play.

---

## AkaFox Playground (Local Server & Browser WASM)

Available both as a **100% client-side browser app** at **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** (Rust WASM + ONNX Runtime Web running `MapleNet-v2-lite` locally on your device) and as a local FastAPI + WebSocket workbench.

### Core Modules

- **Human & AI Matches**: Configure all four seats freely with Human, **AkaFox (`MapleNet-v2-lite` / `MapleNet-v2` Full / `MapleNet-v1`)**, **Mortal v3 / v4 ONNX**, or the built-in **Tile-Efficiency Heuristic**. Supports **Single Kyoku**, **East-only (Tonpuu)**, and **Hanchan** matches with native 4-player Tenhou rules (plus Tobi toggle).
- **Majsoul-Style Animated Table**: Fixed `1440×810` viewport-scaled canvas with CC0 SVG tile faces, deterministic timeline animations (`deal`, `draw`, `discard`, `meld`, `riichi`, call bursts, and sequential multi-ron settlement playback), 5-slot Dora/Ura indicator rack, ivory riichi/honba sticks, and animated Yaku + Fu + score-transfer settlement dialogs.
- **Live AI Analysis & God View**:
  - Left utility strip toggles **Auto-Agari**, **No Calls**, **Auto-Tsumogiri**, and **God View** (zero-latency face-up opponent hands).
  - Integrated **AI Analysis** toggle & overlay button beside the player seat plate: displays discard probabilities directly on the hand and opens a split overlay with action probability bars and a 3-opponent Tenpai/Wait belief table with confidence readouts.
- **Replay Library, AI Review & Stats**:
  - Automatic archiving of finished matches (and exited matches with at least one completed kyoku), standard **MJAI log import**, favorites filtering, inline renaming, and confirmation dialogs.
  - **Split Replay Analysis Panel**: **Match Overview** (overall S–F AI grade defaulting to `MapleNet-v2-lite` + average Haipai opening-hand score) and **Current Kyoku** (kyoku switcher, per-kyoku grade, per-kyoku Haipai score, and filterable blunder list `This Kyoku / All`), alongside live AI Analysis at any decision step.
  - **Stats Dashboard**: Overall rating & average rank hero, rank distribution, recent 10-game rank trend chart, core metrics, and Best Win showcase with direct replay link.
- **Riichi Mahjong Toolbox**:
  - **Tenpai / Shanten Calculator** (13/14-tile shanten, waits, and pure tile-efficiency optimal discards with meld support).
  - **Score Calculator** (automatic sorting with the 14th tile fixed as winning tile, Dora/Ura indicators, wind/honba/kyoutaku and situational yaku flags, rendering a settlement-style Yaku/Fu breakdown modal).
- **4-Language UI (i18n) & URL Routing**:
  - Instant client-side localization in **简体中文 (`zh-CN`)**, **繁體中文 (`zh-TW`)**, **English with Romaji Mahjong terms (`en`)**, and **日本語 (`ja`)**.
  - Unified query-driven routing (`?view=...`, `?session=...`, `?replay=...`) with full browser Back/Forward support.

### Controls & Keyboard Shortcuts

- **In-Game Keyboard Controls** *(opt-in via in-game Table Settings)*:
  - **Discard**: Automatically focuses the rightmost legal tile each turn; `←` / `→` moves focus, `Enter` discards.
  - **Calls & Special Actions**: `H` Agari (Ron/Tsumo), `R` Riichi, `P` Pon, `C` Chi, `K` Kan, `N` Kyuushu Kyuuhai, `Space` Pass.
  - **Multi-Option Call Picker**: Consolidated Chi / Pon / Kan buttons open a tile-preview picker whenever multiple combinations exist (`←` / `→`, `Enter`, `Esc`).
  - **Settlement Dialog**: `Enter` confirms and advances to the next kyoku.
- **Replay & Modals**: `←` / `→` steps backward/forward in replay review; `Esc` closes active modals and overlays.

---

## Quick Start

### 1. Try Instantly in Your Browser (Zero Install)

Open **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** — runs `MapleNet-v2-lite` (`8.42 MB` INT8 ONNX) and the Rust WASM Mahjong engine entirely inside your browser.

### 2. Install & Run Local Playground

```bash
# Editable install with Playground dependencies (requires libriichi installed separately)
pip install -e ".[playground]"

# Launch local Playground server (serves the prebuilt frontend bundle out of the box)
python scripts/run_playground.py --port 8000
```

Open `http://127.0.0.1:8000` in your browser. The server automatically discovers `MapleNet-v2` / `MapleNet-v1` checkpoints and ONNX models (`runs|assets/**/*.onnx`), loading them lazily into a bounded LRU cache.

> **Release `v0.2.0` Pretrained Assets** ([GitHub Releases `v0.2.0`](https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0)):
> - **`akafox_maplenet_v2_small_int8.onnx` (8.42 MB, recommended default)** → place at `assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx`
> - **`maplenet_v2_best_actor.pt` (85.24 MB, full 22.33M FP32)** → place at `runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt`
> - **`rule_tree_v2_optimal.json` (zero-NN rule tree)** → place at `assets/akafox_rule_tree_v2/rule_tree_v2_optimal.json`

### 3. Training, Evaluation & Verification

```bash
# Run Python smoke & unit tests
python tests/test_smoke.py
python tests/test_playground.py
pytest tests/

# Drive a full hanchan through InteractiveTable (4 seats, view-isolation + god-view checks)
python scripts/smoke_interactive.py --seed 20261213

# Run 1v3 duplicate arena evaluation
python scripts/eval_arena.py --champion-onnx assets/mortal4/model.onnx --num-games 20
```

### 4. Frontend Development & Static WASM Build

The frontend uses Vite + Vanilla TypeScript and builds directly into `src/akafox/playground/static/` (or `web/dist-pages/` for static WASM deployment).

```bash
cd web
npm install
npm test             # Vitest unit tests (timeline scheduler & 4-locale i18n parity)
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run build:pages  # Static browser-only WASM + MapleNet-v2-lite ONNX bundle -> dist-pages/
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

---

## Repository Layout

```text
AkaFox/
├── docs/
│   ├── DESIGN.md                     # Technical design, reward formulation, and architecture notes
│   ├── MAPLENET_V2_PLAN.md           # MapleNet-v2 3-stage architecture & hard-step weighting plan
│   └── RELEASE_NOTES_v0.2.0.md       # v0.2.0 release notes & 2,400-game OOS benchmarks
├── src/akafox/
│   ├── features.py                   # libriichi v4 feature constants and belief-target extraction
│   ├── model.py                      # MapleNet-v1 (actor + belief + value) and OracleCritic
│   ├── model_v2.py                   # MapleNet-v2 (38-token 3-stage hierarchical reading architecture)
│   ├── rule_tree.py                  # Zero-NN distilled interpretable rule-tree engine
│   ├── engines.py                    # MapleNetEngine, MapleNetOnnxEngine, and MortalOnnxEngine
│   ├── arena.py                      # 1v3 duplicate arena runner and seed-clustered statistics
│   ├── dataset.py                    # Memory-mapped shards and streaming RiichiLab dataset
│   └── playground/                   # FastAPI server, InteractiveTable session, replays & tools
│       ├── server.py                 # HTTP & WebSocket API
│       ├── session.py                # Match state machine & session views
│       ├── advisor.py                # Single-model live policy + belief analysis
│       ├── registry.py               # Model discovery (v2/v1 ONNX & PT) & bounded LRU cache
│       ├── calculator.py             # Tenpai/shanten, score & opening-hand (Haipai) calculators
│       ├── settlement.py             # Server-side Yaku/Fu/point settlement breakdown
│       ├── replays.py                # Replay store + replay_{import,frames,analysis,stats}.py
│       └── static/                   # Prebuilt frontend bundle served at `/`
├── scripts/
│   ├── train_bc_v2.py                # MapleNet-v2 Stage A/B trainer with rule-disagreement boost
│   ├── prune_and_distill.py          # Knowledge distillation into MapleNet-v2-lite (4+1+1×256)
│   ├── export_maplenet_onnx.py       # FP32 / FP16 / INT8 ONNX export & numerical verification
│   ├── eval_arena.py                 # 1v3 duplicate arena evaluation CLI
│   ├── riichilab_bot.py              # RiichiLab ranked ladder WebSocket bot client
│   ├── smoke_interactive.py          # InteractiveTable full-hanchan smoke test
│   └── run_playground.py             # Playground server entrypoint
├── wasm/akafox-wasm/                 # Rust WebAssembly Mahjong table & tools for browser mode
├── web/                              # Playground frontend (Vite + Vanilla TS + ORT Web + Vitest)
└── tests/
    ├── test_smoke.py                 # End-to-end model & training smoke checks
    ├── test_playground.py            # Registry, advisor, session, replays & HTTP API tests
    └── test_interactive_parity.py    # InteractiveTable vs arena event-for-event parity
```

---

## Dependencies & Data Attribution

- **Training Data Attribution (CC BY 4.0)**: All publicly released **`MapleNet-v2`** weights (`maplenet_v2_best_actor.pt`, `akafox_maplenet_v2_small_int8.onnx`) and **`MapleNet-v2-tree`** (`rule_tree_v2_optimal.json`) are trained exclusively on public 4-player ranked game archives from **[`RiichiLab (riichi.dev)`](https://riichi.dev/)** dated **`2026-12-13` (UTC) onward**, licensed under **Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))**. Pre-`2026-12-13` archives are strictly excluded from all released weights.
- Game simulation, state encoding, and duplicate arena execution rely on [`libriichi`](https://github.com/Equim-chan/Mortal) (AGPL-3.0-or-later, kept as an external runtime dependency and excluded from this repository).
- Baseline evaluation checkpoints use third-party Mortal weights (`mortal3` / `mortal4`) for offline benchmarking (`assets/` is gitignored).
- Tile face artwork in the playground comes from [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles), released into the public domain under CC0 1.0.
- Yaku, fu, and point breakdowns use the [`mahjong`](https://github.com/MahjongRepository/mahjong) Python package (MIT).
- UI iconography uses [`lucide`](https://lucide.dev/) (ISC).

## License

This project is licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [LICENSE](LICENSE) for details.
