<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> · <a href="README.zh-TW.md">繁體中文</a> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  基于自研深度强化学习模型 <strong>MapleNet</strong> 的四人立直麻将 AI，以及集成对弈、MJAI 牌谱复盘、数据统计与离线计算工具箱的本地交互式工作台。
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

## 架构与训练方法

- **MapleNet（`akafox.model.MapleNet`）**：约 21M 参数的混合神经网络，输入为 35 个结构化 Token（`[GLOBAL]` + 34 种牌）。花色隔离的局部卷积在不产生跨花色边界泄漏的前提下提取面子/搭子形状，再通过 Transformer 自注意力建模长距离牌理关系（筋牌、壁牌、三色、宝牌协同及多方弃牌特征）。
- **第一阶段：多任务行为克隆与读牌建模（BC + Belief）**：基于天凤凤凰桌实谱（`hhim8826/tenhou-houou-mjai`）进行 46 维全动作空间监督训练，同时联合训练他家听牌状态与待牌分布预测头（Belief Head），以及用于预测终局顺位分数的 **全局奖励预测器（GRP）**。
- **第二阶段：非对称强化学习微调（Asymmetric PPO）**：自博弈 PPO 引入仅在训练期可见他家暗牌与剩余牌山的 **Oracle Critic** 以显著降低优势方差；配合基于 **GRP 势能的奖励塑形（PBRS）** 实现跨小局的顺位信用分配，并加入 BC 先验 KL 锚定与历史对手池演化。
- **复式对局评测（Duplicate Arena）**：基于 `libriichi` 的自动化 1v3 复式评测，输出按种子聚类的 95% 置信区间以及和牌率、放铳率、立直率、副露率与顺位分布等完整指标。
- **可交互牌桌（`libriichi.arena.InteractiveTable`）**：本地补丁扩展的 `libriichi` 原语，支持逐决策点推进对局与四席独立控座，并按需暴露上帝视角快照；已在相同种子下与 `arena.OneVsThree` 完成逐事件一致校验。

---

## AkaFox Playground

基于 FastAPI + WebSocket 与 Vanilla TypeScript + Vite 构建的本地 Web 工作台。

### 核心功能

- **人机与多 AI 对弈**：自由编排四家座位（人类玩家 / **AkaFox MapleNet** / **Mortal v3 & v4 ONNX** / 内置**牌效启发式**）。支持 **一局战**、**东风战** 与 **半庄战**，默认采用天凤原生四麻规则（含规则预设与击飞开关）。
- **雀魂风动画牌桌**：固定 `1440×810` 等比缩放全屏画布，使用 CC0 开源 SVG 牌面，配备确定性时间轴动画（发牌、摸牌、切牌、副露、立直、鸣牌字效与多家荣和顺序结算）、5 格宝牌/里宝牌指示架、立体点棒以及带役种/符数/点数滚动的结算弹窗。
- **局内实时 AI 分析与上帝视角**：
  - 左侧工具条提供 **自动和牌**、**不吃碰杠**、**自动摸切** 与 **上帝视角**（原地翻明三家手牌）。
  - 左下角集成 **AI 分析** 开关与面板入口：开启后手牌上方显示绝对切牌概率；点开可查看半透明双栏分析面板（左侧为动作概率柱状图，右侧为三家听牌/待牌预测表及场况可信度）。
- **历史牌谱库、复盘与数据统计**：
  - 完赛或中途退出（至少打完 1 小局）自动存档；支持标准 **MJAI 牌谱校验与导入**、重命名、收藏及筛选。
  - **双段式复盘分析面板**：**整局概览**（默认采用 MapleNet `bc_best` 的 AI 考官综合评级 S–F + 全局平均初始手牌评分）与 **当前小局**（小局下拉切换、单局评级、单局初始手牌评分、可切换「本局 / 全部」的恶手清单），并支持任意决策点呼出同款 AI 分析面板。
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
  - **多候选鸣牌选择框**：合并后的吃/碰/杠按钮在存在多个候选组合时弹出全尺寸牌面预览框（`←` / `→` 选择，默认最左侧，`Enter` 确认，`Esc` 取消；鼠标与键盘均适用）。
  - **小局结算弹窗**：`Enter` 确认并进入下一局。
- **复盘与弹窗**：复盘中支持 `←` / `→` 单步前后跳转；`Esc` 关闭当前弹窗或浮层。

---

## 快速开始

### 1. 安装并启动 Playground

```bash
# 可编辑安装 Playground 依赖（需预先单独安装运行时依赖 libriichi）
pip install -e ".[playground]"

# 启动本地服务（仓库已内置构建好的前端静态资源，开箱即用）
python scripts/run_playground.py --port 8000
```

浏览器打开 `http://127.0.0.1:8000`。服务端会自动发现 MapleNet 权重（`runs/**/*_actor.pt`、`ckpt_*.pt`）和 ONNX 模型（`runs|assets/**/*.onnx`），并按 LRU 缓存惰性加载。

> **预训练权重（`v0.1.0`）**：可前往 [GitHub Releases (`v0.1.0`)](https://github.com/baiweichihu/AkaFox/releases/tag/v0.1.0) 下载 `bc_best_actor.pt`，放置于 `runs/bc_maplenet_full_4090/bc_best_actor.pt`，Playground 与复盘考官即可自动识别。

### 2. 训练、评测与测试

```bash
# 运行 Python 冒烟与单元测试
python tests/test_smoke.py
pytest tests/

# 使用 InteractiveTable 完整跑通一场半庄（含视角隔离与上帝视角校验）
python scripts/smoke_interactive.py --seed 20261213

# 运行 1v3 复式评测
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

单卡 RTX 2080 Ti 集群训练流水线详见 [scripts/cluster/README.md](scripts/cluster/README.md)。

### 3. 前端开发与测试

前端采用 Vite + Vanilla TypeScript，构建产物直接输出到 `src/akafox/playground/static/`。

```bash
cd web
npm install
npm test             # Vitest 单元测试（动画时间轴调度与四语 i18n 键对齐校验）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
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

服务端保障：
- **视角隔离**：未开启 `god_view` 时，响应体直接省略他家暗牌、牌山与里宝牌等隐藏字段。
- **分析一致性**：AI 分析概率直接来自与实际出牌一致的合法动作掩码 logits，MapleNet Belief Head 原样输出 `tenpai` / `waits`。

---

## 仓库目录结构

```text
AkaFox/
├── docs/
│   └── DESIGN.md                     # 模型架构、奖励塑形与训练设计文档
├── src/akafox/
│   ├── features.py                   # libriichi v4 特征常量与 Belief 目标提取
│   ├── grp.py                        # 全局奖励预测器（GRP）与 PBRS 势能计算
│   ├── model.py                      # MapleNet（策略/读牌/价值）与 OracleCritic
│   ├── engines.py                    # 适配 libriichi 评测的 MapleNet / Mortal ONNX 引擎
│   ├── arena.py                      # 1v3 复式评测运行器与种子聚类统计
│   ├── dataset.py                    # 内存映射分片与流式 Parquet 数据集
│   ├── ppo.py                        # 自博弈采样、GRP PBRS 与 PPO 更新器
│   └── playground/                   # FastAPI 服务端、InteractiveTable 会话、复盘与工具箱
│       ├── server.py                 # HTTP 与 WebSocket 接口
│       ├── session.py                # 对局状态机与视角构建
│       ├── advisor.py                # 单模型实时策略与读牌分析
│       ├── registry.py               # 模型自动发现与 LRU 缓存
│       ├── calculator.py             # 听牌/向听、和牌算点与初始手牌评分
│       ├── settlement.py             # 服务端番符与点数结算明细
│       ├── replays.py                # 牌谱存储与 replay_{import,frames,analysis,stats}.py
│       └── static/                   # 预构建前端静态产物（挂载于 `/`）
├── scripts/
│   ├── extract_dataset.py            # 多进程 46 维动作 + Oracle + Belief + GRP 提取
│   ├── train_{grp,bc,ppo}.py         # GRP、第一阶段 BC 与第二阶段 PPO 训练入口
│   ├── eval_arena.py                 # 1v3 复式评测命令行工具
│   ├── smoke_interactive.py          # InteractiveTable 整局冒烟测试
│   ├── run_playground.py             # Playground 服务启动脚本
│   └── cluster/                      # 单卡 RTX 2080 Ti 训练流水线脚本
├── patches/
│   └── libriichi-interactive-table.patch  # 本地 libriichi 补丁（`third_party/` 已忽略）
├── web/                              # Playground 前端（Vite + Vanilla TS + Vitest）
│   ├── public/
│   │   ├── akafox-logo.svg           # 官方 AkaFox 品牌与头像 SVG Logo
│   │   └── tiles/                    # CC0 SVG 麻将牌面
│   └── src/
│       ├── game/                     # 确定性牌桌动画时间轴与单元测试
│       ├── i18n/                     # 四语界面与术语翻译（zh-CN/zh-TW/en/ja）
│       ├── store/                    # URL Query 路由与模块化状态管理
│       ├── styles/                   # 主题、界面动效与牌桌动效样式表
│       └── views/                    # 首页/建局、牌桌、复盘、统计、工具箱与弹窗
└── tests/
    ├── test_smoke.py                 # 端到端模型与训练冒烟测试
    ├── test_playground.py            # 注册表、分析器、会话、牌谱与 HTTP API 测试
    └── test_interactive_parity.py    # InteractiveTable 与 arena 逐事件一致校验
```

---

## 致谢与依赖

- 游戏模拟、特征编码与复式评测基于 [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later，作为外部运行时依赖，未包含在本仓库内）。
- 基线评测权重使用第三方开源 Mortal 模型（`mortal3` / `mortal4`，`assets/` 已忽略）。
- 麻将牌面素材来自 [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0 公有领域）。
- 小局结算与算点器的役种/符数计算依赖 [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）。
- 界面图标使用 [`lucide`](https://lucide.dev/)（ISC）。

## 开源协议

本项目基于 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 协议开源，详情请参阅 [LICENSE](LICENSE)。
