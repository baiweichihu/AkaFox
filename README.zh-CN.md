<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  基于自研三段式分层读牌神经网络 <strong>MapleNet-v2</strong> 的四人立直麻将 AI，以及集成对弈、MJAI 牌谱复盘、数据统计与离线计算工具箱的交互式工作台（支持本地服务与 100% 纯前端浏览器 WASM 运行）。
</p>

<p align="center">
  <a href="https://baiweichihu.github.io/AkaFox/"><strong>在线试玩（纯前端 WASM · 免安装）</strong></a> ·
  <a href="https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0"><strong>Release v0.2.0 模型下载</strong></a> ·
  <a href="docs/RELEASE_NOTES_v0.2.0.md"><strong>v0.2.0 发布说明</strong></a>
</p>

<p align="center">
  <img src="docs/screenshots/zh-cn/in-game.png" alt="AkaFox Playground 局内牌桌" width="100%" />
</p>

<details open>
  <summary><strong>界面预览</strong></summary>
  <table>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/homepage.png" alt="首页" /><br /><sub>首页</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/ai-analysis.png" alt="局内 AI 分析" /><br /><sub>局内 AI 分析与听牌/待牌预测</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/replay.png" alt="历史牌谱复盘" /><br /><sub>历史牌谱复盘（整局概览与单局评分）</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/statistics.png" alt="数据统计" /><br /><sub>数据统计与精选和牌</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/toolbox-tenpai.png" alt="工具箱 - 听牌向听" /><br /><sub>工具箱 · 听牌 / 向听计算</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-cn/toolbox-score.png" alt="工具箱 - 和牌算点" /><br /><sub>工具箱 · 和牌番符点数计算</sub></td>
    </tr>
  </table>
</details>

---

## MapleNet-v2（`v0.2.0`）战报与架构亮点

> **版本号规范**：`v0.1.0` / `v0.2.0` 专指 **AkaFox 项目与 GitHub Release 的软件版本号**；**`MapleNet-v1`** / **`MapleNet-v2`** 专指 **MapleNet 模型代际版本号**。

### 2,400 局严格 OOS 双基准实测战报

在完全未见种子（`seed_start=40000, seed_key=20261227`）的 `libriichi` 1v3 复式评测中，分别对阵 **Mortal v4 S42**（1,200 局）与 **Mortal v3**（1,200 局），共 **2,400 局**（95% 种子聚类置信区间，平均顺位越低越强，基准期望 `2.5000`）：

| 模型版本 | 规格与体积 | CPU 推理 (bs=1 p50) | vs Mortal v4 S42 (1,200 局) | vs Mortal v3 (1,200 局) | **2,400 局综合均顺** | Belief (`tenpai / waits BCE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** *（推荐默认主力）* | `4+1+1×256` INT8 ONNX（**8.42 MB**） | **`2.60 ms`** | **`2.4633 ± 0.0528`**（`+5.25 pt`，放铳 `11.04%`） | **`2.4050 ± 0.0575`**（`+7.20 pt`，放铳 `10.58%`） | **`2.4342`**（净胜 v1 **`-0.0821`**！） | `0.1418 / 0.5600`（`94.44%`） |
| **`MapleNet-v2` 满血版** | `6+2+2×384` FP32（22.33M，85.24 MB） | — | **`2.4875 ± 0.0571`**（`+1.76 pt`，放铳 `10.73%`） | **`2.4283 ± 0.0576`**（`+4.50 pt`，放铳 `11.07%`） | **`2.4579`**（净胜 v1 `-0.0584`） | **`0.1399 / 0.5585`**（`94.54%`） |
| `MapleNet-v1` 满血版（`bc_best`，`v0.1.0`） | `8L×384` FP32（20.97M，83.93 MB） | — | `2.5383` | `2.4942` | `2.5163` | `0.1401 / 0.5594` |
| `MapleNet-v1-lite`（`v0.1.1`） | `6L×256` INT8 ONNX（8.90 MB） | `2.09 ms` | `2.4750` *（400 局快筛）* | `2.5700` *（400 局快筛）* | — | — |

- 在 400 局直接对决中，**`MapleNet-v2` 满血版** 以 **`2.4525 ± 0.0863`**（`+4.16 pt`）击败前代 **`MapleNet-v1` (`bc_best`)**；
- **`MapleNet-v2-lite`** 经 40k 步知识蒸馏（教师 Top-1 吻合率 **`95.05%`**）并动态 INT8 量化至 **8.42 MB**，CPU 单步仅 **`2.60 ms`**，反超 85 MB 满血教师并可直接流畅运行在纯前端浏览器 WASM 中。

### 架构与训练方法

- **MapleNet-v2（`akafox.model_v2.MapleNetV2`）**：基于 **38 个结构化 Token**（`[GLOBAL]` + 3 个独立 `[OPP]` 对手 Token + 34 种牌 Token）与花色隔离局部卷积的三段式分层读牌架构：
  1. **Stage 1 · 场况与他家读牌感知层**：直接利用真实暗牌监督预测三家 `tenpai`、34 张牌的 `waits`、`opp_progress` 与打点威胁 `opp_threat`，并将每张牌 6 维显式放铳风险特征与全局对手威胁残差回注至 Token 表示。
  2. **Stage 2 · 攻防态势软门控层**：端到端输出 `stance_probs = [进攻 Push, 兜牌 Pivot, 弃和 Fold]` 软态势瓶颈，统一引导上层策略。
  3. **Stage 3 · 三通路精决策出牌层**：通过 `stance_probs` 软门控融合进攻 / 兜牌 / 防守三条专精切牌通路，并结合赤五残差头、融合威胁感知的非弃牌头（立直/吃/碰/杠/和/过）及价值头。
- **CC BY 4.0 训练与难例聚焦**：仅使用 **RiichiLab (`riichi.dev`)** `2026-12-13` (UTC) 及之后的 CC BY 4.0 公开四麻排位牌谱，按单家长期天梯 Rating 平滑加权，叠加**规则树分歧难例加权（`val_acc_hard`）**与 Stage B Top-40 精英退火精修。
- **轻量蒸馏与纯规则树**：支持蒸馏量化为 **8.42 MB INT8 ONNX（`MapleNet-v2-lite`）** 及零神经网络可解释规则树（`MapleNet-v1-tree` / `MapleNet-v2-tree`）。
- **RiichiLab Bot 家族**：在 [RiichiLab (`riichi.dev`)](https://riichi.dev/) 排位天梯运行的 Bot 家族包括 **`MapleNet-v2-lite`**、**`MapleNet-v2-tree`**、**`MapleNet-v1-lite`** 与 **`MapleNet-v1-tree`**。
- **可交互牌桌（`libriichi.arena.InteractiveTable`）**：本地补丁扩展的 `libriichi` 原语，支持逐决策点推进与四席独立控座（已与 `arena.OneVsThree` 逐事件一致校验），并已编译为 WebAssembly 支撑纯前端免安装试玩。

---

## AkaFox Playground（本地服务 & 浏览器 WASM）

支持 **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** **100% 纯前端浏览器免安装体验**（Rust WASM 牌桌 + ONNX Runtime Web 本地运行 8.42 MB `MapleNet-v2-lite`），同时提供完整的本地 FastAPI + WebSocket 工作台。

### 核心功能

- **人机与多 AI 对弈**：自由编排四家座位（人类玩家 / **AkaFox `MapleNet-v2-lite` & `MapleNet-v2` 满血 & `MapleNet-v1`** / **Mortal v3 & v4 ONNX** / 内置**牌效启发式**）。支持 **一局战**、**东风战** 与 **半庄战**，默认采用天凤原生四麻规则（含击飞开关）。
- **雀魂风动画牌桌**：固定 `1440×810` 等比缩放全屏画布，使用 CC0 开源 SVG 牌面，配备确定性时间轴动画（发牌、摸牌、切牌、副露、立直、鸣牌字效与多家荣和顺序结算）、5 格宝牌/里宝牌指示架、立体点棒以及带役种/符数/点数滚动的结算弹窗。
- **局内实时 AI 分析与上帝视角**：
  - 左侧工具条提供 **自动和牌**、**不吃碰杠**、**自动摸切** 与 **上帝视角**（零延迟原地翻明三家手牌）。
  - 左下角集成 **AI 分析** 开关与面板入口：开启后手牌上方显示绝对切牌概率；点开可查看半透明双栏分析面板（左侧为动作概率柱状图，右侧为三家听牌/待牌预测表及场况可信度）。
- **历史牌谱库、复盘与数据统计**：
  - 完赛或中途退出（至少打完 1 小局）自动存档；支持标准 **MJAI 牌谱校验与导入**、重命名、收藏及筛选。
  - **双段式复盘分析面板**：**整局概览**（默认优先使用 `MapleNet-v2-lite` 给出 S–F 综合评级 + 全局平均初始手牌评分）与 **当前小局**（小局下拉切换、单局评级、单局初始手牌评分、可切换「本局 / 全部」的恶手清单），并支持任意决策点呼出同款 AI 分析面板。
  - **数据统计页**：综合评分与平均顺位、顺位分布、近 10 场顺位趋势折线图、核心指标，以及附带完整手牌与牌谱直达链接的「精选和牌」。
- **立直麻将工具箱**：
  - **听牌 / 向听计算**：13/14 张牌向听数、待牌查询与纯牌效率最优切法（支持副露）。
  - **和牌算点计算器**：自动理牌（末张固定为和牌张）、宝牌/里宝牌指示与各类场况役种，弹出结算同款番符点数面板。
- **四语界面（i18n）与 URL 路由**：
  - 内置 **简体中文（`zh-CN`）**、**繁體中文（`zh-TW`）**、**English（罗马音，`en`）** 与 **日本語（`ja`）**，在首页右上角设置弹窗中一键切换。
  - 统一 Query 参数路由（`?view=...`、`?session=...`、`?replay=...`），完整支持浏览器前进/后退。

### 操作与快捷键

- **局内键盘操作** *（在局内右上角「牌桌设置」中开启）*：
  - **切牌**：轮到自家时默认聚焦最右侧可切手牌；`←` / `→` 移动焦点，`Enter` 切牌。
  - **鸣牌与特殊动作**：`H` 和了（荣和/自摸），`R` 立直，`P` 碰，`C` 吃，`K` 杠，`N` 九种九牌，`Space` 过。
  - **多候选鸣牌选择框**：合并后的吃/碰/杠按钮在存在多个候选组合时弹出全尺寸牌面预览框（`←` / `→` 选择，`Enter` 确认，`Esc` 取消）。
  - **小局结算弹窗**：`Enter` 确认并进入下一局。
- **复盘与弹窗**：复盘中支持 `←` / `→` 单步前后跳转；`Esc` 关闭当前弹窗或浮层。

---

## 快速开始

### 1. 免安装在线试玩（纯前端浏览器 WASM）

直接访问 **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)**，即可在浏览器本地运行 `MapleNet-v2-lite`（8.42 MB INT8 ONNX）与 Rust WASM 牌桌引擎。

### 2. 安装并启动本地 Playground

```bash
# 可编辑安装 Playground 依赖（需预先单独安装运行时依赖 libriichi）
pip install -e ".[playground]"

# 启动本地服务（仓库已内置构建好的前端静态资源，开箱即用）
python scripts/run_playground.py --port 8000
```

浏览器打开 `http://127.0.0.1:8000`。服务端会自动发现 `MapleNet-v2` / `MapleNet-v1` 权重与 ONNX 模型（`runs|assets/**/*.onnx`），并按 LRU 缓存惰性加载。

> **Release `v0.2.0` 预训练资产**（[GitHub Releases `v0.2.0`](https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0)）：
> - **`akafox_maplenet_v2_small_int8.onnx`（8.42 MB，推荐默认主力）** → 放置于 `assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx`
> - **`maplenet_v2_best_actor.pt`（85.24 MB，22.33M FP32 满血版）** → 放置于 `runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt`
> - **`rule_tree_v2_optimal.json`（零神经网络纯规则树）** → 放置于 `assets/akafox_rule_tree_v2/rule_tree_v2_optimal.json`

### 3. 训练、评测与测试

```bash
# 运行 Python 冒烟与单元测试
python tests/test_smoke.py
python tests/test_playground.py
pytest tests/

# 使用 InteractiveTable 完整跑通一场半庄（含视角隔离与上帝视角校验）
python scripts/smoke_interactive.py --seed 20261213

# 运行 1v3 复式评测
python scripts/eval_arena.py --champion-onnx assets/mortal4/model.onnx --num-games 20
```

### 4. 前端开发与纯前端 WASM 构建

前端采用 Vite + Vanilla TypeScript，构建产物直接输出到 `src/akafox/playground/static/`（或通过 `build:pages` 输出至 `web/dist-pages/`）。

```bash
cd web
npm install
npm test             # Vitest 单元测试（动画时间轴调度与四语 i18n 键对齐校验）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run build:pages  # 构建纯前端 WASM + MapleNet-v2-lite ONNX 静态包 -> dist-pages/
npm run dev          # :5173 热重载，自动代理 /api 与 /ws 至 :8000
```

---

## Playground HTTP 与 WebSocket 接口

| 接口 | 用途 |
|---|---|
| `GET /api/config` | 发现的模型列表、速度档位、规则预设与 obs 版本 |
| `POST /api/sessions` | 创建对局（`seats`、`human_seat`、`length`、`speed`、`god_view`、`rule_set`、`rules`、`seed`） |
| `GET /api/sessions/{id}` / `DELETE /api/sessions/{id}` | 获取实时牌桌状态或结束对局（已打完至少 1 小局时自动存档） |
| `POST /api/sessions/{id}/action` | 提交人类动作（`{action}`、`{action, kan_tile}` 或 `{mjai}`） |
| `POST /api/sessions/{id}/settlement/ack` | 确认小局结算并恢复自动推进 |
| `PATCH /api/sessions/{id}/settings` | 切换 `god_view`、`speed` 与分析模型 `advisor_models` |
| `GET /api/sessions/{id}/timeline` / `/log` | 获取完整决策时间轴或标准 MJAI 事件数组 |
| `WS /ws/{id}` | 每次状态变更后的实时推送 |
| `GET /api/replays` / `POST /api/replays/import` | 列出已存档牌谱或校验/导入标准 MJAI 牌谱 |
| `GET /api/replays/{id}` / `/frame` / `POST /analyze` | 牌谱元信息、单步牌桌帧与 AI 考官分析报告 |
| `PATCH /api/replays/{id}` / `DELETE /api/replays/{id}` | 重命名、收藏/取消收藏或删除牌谱 |
| `GET /api/stats/human` | 人类玩家汇总统计、顺位趋势与精选和牌 |
| `POST /api/tools/tenpai` / `/score` | 离线 13/14 张听牌/向听与和牌番符点数计算 |

---

## 仓库目录结构

```text
AkaFox/
├── docs/
│   ├── DESIGN.md                     # 模型架构、奖励塑形与训练设计文档
│   ├── MAPLENET_V2_PLAN.md           # MapleNet-v2 三段式架构与难例加权方案
│   └── RELEASE_NOTES_v0.2.0.md       # v0.2.0 发布说明与 2,400 局 OOS 完整战报
├── src/akafox/
│   ├── features.py                   # libriichi v4 特征常量与 Belief 目标提取
│   ├── model.py                      # MapleNet-v1（策略/读牌/价值）与 OracleCritic
│   ├── model_v2.py                   # MapleNet-v2（38-Token 三段式分层读牌架构）
│   ├── rule_tree.py                  # 零神经网络可解释蒸馏规则树引擎
│   ├── engines.py                    # 适配 libriichi 的 MapleNet / ONNX / Mortal 引擎
│   ├── arena.py                      # 1v3 复式评测运行器与种子聚类统计
│   ├── dataset.py                    # 内存映射分片与流式 RiichiLab 数据集
│   └── playground/                   # FastAPI 服务端、InteractiveTable 会话、复盘与工具箱
│       ├── server.py                 # HTTP 与 WebSocket 接口
│       ├── session.py                # 对局状态机与视角构建
│       ├── advisor.py                # 单模型实时策略与读牌分析
│       ├── registry.py               # 模型自动发现（v2/v1 ONNX & PT）与 LRU 缓存
│       ├── calculator.py             # 听牌/向听、和牌算点与初始手牌评分
│       ├── settlement.py             # 服务端番符与点数结算明细
│       ├── replays.py                # 牌谱存储与 replay_{import,frames,analysis,stats}.py
│       └── static/                   # 预构建前端静态产物（挂载于 `/`）
├── scripts/
│   ├── train_bc_v2.py                # MapleNet-v2 Stage A/B 难例加权训练入口
│   ├── prune_and_distill.py          # MapleNet-v2-lite (4+1+1×256) 知识蒸馏
│   ├── export_maplenet_onnx.py       # FP32 / FP16 / INT8 ONNX 导出与数值校验
│   ├── eval_arena.py                 # 1v3 复式评测命令行工具
│   ├── riichilab_bot.py              # RiichiLab 天梯 WebSocket Bot 客户端
│   ├── smoke_interactive.py          # InteractiveTable 整局冒烟测试
│   └── run_playground.py             # Playground 服务启动脚本
├── wasm/akafox-wasm/                 # 浏览器端 Rust WebAssembly 牌桌与计算核心
├── web/                              # Playground 前端（Vite + Vanilla TS + ORT Web + Vitest）
└── tests/
    ├── test_smoke.py                 # 端到端模型与训练冒烟测试
    ├── test_playground.py            # 注册表、分析器、会话、牌谱与 HTTP API 测试
    └── test_interactive_parity.py    # InteractiveTable 与 arena 逐事件一致校验
```

---

## 致谢与数据合规署名

- **训练数据署名（CC BY 4.0）**：所有公开发布的 **`MapleNet-v2`** 模型权重（`maplenet_v2_best_actor.pt`、`akafox_maplenet_v2_small_int8.onnx`）与 **`MapleNet-v2-tree`** 规则树（`rule_tree_v2_optimal.json`），均**仅使用 `2026-12-13`（UTC）及之后**的 **[`RiichiLab (riichi.dev)`](https://riichi.dev/)** 公开四人排位牌谱归档，遵循 **Creative Commons Attribution 4.0 International（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）** 许可协议，特此署名 **`RiichiLab (riichi.dev)`**。`2026-12-12` 及之前的归档严格未混入任何公开发布权重。
- 游戏模拟、特征编码与复式评测基于 [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later，作为外部运行时依赖，未包含在本仓库内）。
- 基线评测权重使用第三方开源 Mortal 模型（`mortal3` / `mortal4`，`assets/` 已忽略）。
- 麻将牌面素材来自 [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0 公有领域）。
- 小局结算与算点器的役种/符数计算依赖 [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）。
- 界面图标使用 [`lucide`](https://lucide.dev/)（ISC）。

## 开源协议

本项目基于 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 协议开源，详情请参阅 [LICENSE](LICENSE)。
