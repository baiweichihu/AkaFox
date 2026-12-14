# AkaFox Playground：本地多模型交互打牌器与可解释性工作台设计文档

> 状态：Phase 1–3 全部完成（`InteractiveTable` + 后端 + Web 前端，均已端到端验证）；前端随后按 `PLAYGROUND_UI_REDESIGN.md` 重做为雀魂/天凤风格全屏牌桌

## 1. 设计背景与定位

当前 `akafox` 已完成 Stage 1b（`bc_best_actor.pt`）与 Stage 2（`PPO iter_025..200`）的全量训练，在 1,600 局 1v3 评测中达到与 `mortal3-b40c192` 持平并微弱占优的水准。但仅靠命令行 `eval_arena.py` 存在三个明显短板：
1. **黑盒诊断困难**：无法直观定位「为什么 PPO 后期副露率从 30% 飙到 41%」「具体在哪类场况下 `BC` 与 `Mortal` 产生决策分歧」。
2. **缺乏交互与体验载体**：单纯发布权重文件与已有开源基线差异化不足；而结合 **多模型同台混战 + 人类亲自下场 + 上帝视角/Belief 对照 + 多 AI 实时参谋**，即可形成兼具研究调试价值与个人复盘练牌价值的完整产品亮点。
3. **只支持 1v3 / 2v2**：现有 `libriichi.arena.OneVsThree` / `TwoVsTwo` 仅支持两个引擎配置，且内部批量跑到终局，不支持 4 席独立选模型、人类单步操作与实时读取剩余牌山/暗牌。

---

## 2. 核心功能需求

### 2.1 四席自由编排与对局模式
- **独立 4 席配置**（东/南/西/北起家，支持随机座次或指定座次）：
  - `Human`（人类玩家主视角交互）
  - `AkaFox` 任意本地 checkpoint（如 `bc_best_actor.pt`、`iter_0100_actor.pt`、`ppo_latest_actor.pt` 等，支持切换贪心/采样温度）
  - `Mortal v3`（`assets/mortal3/mortal.onnx`）
  - `Tsumogiri`（纯摸切基线，用于快速验证规则或新手陪练）
- **对局设置**：
  - 规则：半庄（东风+南风）或东风战，支持固定 `(seed, seed_key)` 开局（**复现同牌山对比同一手牌的不同打法**）或随机开局。
  - AI 自动落子速度调节（`即时` / `300ms` / `800ms` / `单步暂停`），方便人类观察三家出牌节奏。

### 2.2 人类主视角交互（Human Play）
- **完整立直麻将操作覆盖**：
  - 自己回合：点击手牌打出（精确区分普通 5 与赤 5m/5p/5s）、触发立直/双立直后再选要打出的宣言牌、暗杠/加杠选择（若有多个杠候选弹出候选列表）、自摸和了、九种九牌流局。
  - 他家打牌后响应：若存在合法副露/荣和候选（吃低/吃中/吃高、碰、大明杠、荣和），弹出操作栏（含 `Skip / 过`）；支持「自动和牌 / 不鸣牌（鸣き無し）」快捷开关减少无效确认。
- **局况信息展示**：场风/局数/本场/场供、四家点数与即时顺位、剩余牌数、宝牌指示牌（及开杠新宝牌）、各家牌河（含立直横置、鸣牌标记与手切/摸切标识）。

### 2.3 上帝视角开关（God View Toggle）
- **默认关闭（真实竞技视角）**：
  - 严格隔离隐藏信息，仅向前端下发主视角可见信息（他家牌背展示、牌山仅显示剩余张数）。
- **一键开启（上帝视角透视）**：
  - **他家手牌明牌显示**：实时展开其他三家的完整手牌、即时向听数（`PlayerState.shanten`）与真实听牌待牌（`PlayerState.waits`）。
  - **牌山完整透视**：按摸牌顺序展示剩余牌山（`Board.yama` 倒序出牌队列）、岭上牌（`Board.rinshan`）与未翻开的宝牌/里宝牌指示牌（`dora_indicators` / `ura_indicators`），直观看到「下一张进张在牌山第几巡」「某张危险牌是不是在王牌里」。
  - **训练期上帝裁判透视（可选）**：若后台加载了 `OracleCritic` + `grp.pt`，同步显示上帝视角客观局势估值与 GRP 顺位期望。

### 2.4 AI 参谋面板（Multi-Model Advisor Toggle）
- 仅在主视角可操作状态（或复盘任意历史帧）生效，且支持一个总开关随时开启/关闭：
  - **多模型勾选对比**：可同时勾选 2–4 个模型（例如 `AkaFox BC` vs `AkaFox PPO iter100` vs `Mortal v3`），对当前同一份公开观测 `obs` 并发推理：
    - **Top-K 动作推荐与概率柱状图**：并排显示每个模型对当前合法动作（含立直、鸣牌、过、各切牌选项）的 Softmax 概率（或 Mortal Q-value Softmax 温度归一化对比），高亮展示「模型共识」与「分歧最大的动作」。
    - **手牌区概率热力角标**：直接把选中主参谋模型的推荐度映射为手牌上方迷你概率条/颜色提示，不必低头对照列表。
  - **AkaFox 独家读牌透视（Belief Head）**：
    - 展示 `MapleNet` 对另外三家当前**听牌概率（`tenpai_prob`）**与**Top 待牌分布（`waits` 34 牌概率）**的预测。
    - 当同时开启「上帝视角」时，在 Belief 预测旁直接对照显示各家**真实是否听牌与真实待牌**，用于检验神经网络的读牌准确度。

### 2.5 实时回退与牌谱复盘
- 每步决策记录轻量快照（`(step_idx, mjai_events_len, seed)`）或完整 `mjai` 事件流。
- 支持**悔棋/时间轴回溯**：点击时间轴回到本局任意一巡，重新选择打法（“如果刚才不立直/不鸣牌会怎样？”）或对比不同模型在该巡的分歧。
- 支持导出标准 `mjai` `.json` 牌谱文件，兼容常规牌谱查看器。

---

## 3. 系统架构设计

```text
┌────────────────────────────────────────────────────────────────────┐
│                    Web Frontend (浏览器 localhost:8000)             │
│  ┌──────────────────────┐  ┌────────────────────────────────────┐  │
│  │  四家麻将牌桌主画布    │  │  右侧控制台 & AI 参谋侧栏           │  │
│  │  - 手牌点击/鸣牌弹条  │  │  - [开关] 上帝视角 (他家手牌+牌山)   │  │
│  │  - 牌河(手切/摸切)    │  │  - [开关] AI 参谋 (多模型概率柱状图) │  │
│  │  - 牌山透视抽屉(God)  │  │  - Belief 读牌 vs 真实听牌对比       │  │
│  └──────────▲───────────┘  └──────────────────▲─────────────────┘  │
└─────────────┼─────────────────────────────────┼────────────────────┘
              │ WebSocket (状态推送 / 人类动作)  │ HTTP REST (建局/模型列表/复盘)
┌─────────────▼─────────────────────────────────▼────────────────────┐
│                 Python Backend (FastAPI, 运行于 a1 环境)            │
│  src/akafox/playground/                                            │
│  ├── registry.py   : 模型注册表 (Lazy Load + LRU 缓存, CPU/GPU)     │
│  ├── advisor.py    : 多模型并发推理 + Belief/OracleCritic 解释器     │
│  ├── session.py    : 单局状态机调度、AI 自动推进循环、悔棋与复盘日志  │
│  └── server.py     : FastAPI 路由与 WebSocket 事件驱动               │
└─────────────────────────────────▲──────────────────────────────────┘
                                  │ PyO3 原生调用
┌─────────────────────────────────▼──────────────────────────────────┐
│            libriichi Rust 扩展新增: InteractiveTable                 │
│  (复用 third_party/Mortal/libriichi/src/arena/board.rs & game.rs)  │
│  - 精确 Tenhou 规则状态机（单步 poll -> 返回当前待决策者与候选）     │
│  - 暴露 encode_obs / PlayerState / 真实 BoardState(yama/tehai)     │
└────────────────────────────────────────────────────────────────────┘
```

### 3.1 为什么底层推荐扩展 `libriichi`（而非纯 Python 重写规则或强用 `OneVsThree`）
1. **规避规则分歧**：立直麻将边界规则极多（四风连打、四杠散了、振听规则、包牌、抢杠、同巡振听、西入结束条件、赤宝牌与里宝牌），`third_party/Mortal/libriichi/src/arena/board.rs` 的 `BoardState` 已经完整实现了严格一致的规则状态机。
2. **打破 1v3 / 2v2 限制并支持牌山透视**：目前 Python 侧仅暴露了 `OneVsThree` 与 `TwoVsTwo`，内部一次跑完整个 `seed_count` 批量对局，且不向外部暴露进行中的 `Board.yama` 与各家原始 `tehai`。
3. **改动极小且可控**：本机已验证 `D:\DevTools\cargo` + `maturin` 可在 1–2 分钟内重编安装 `libriichi` wheel；只需在 `libriichi/src/arena/` 新增约 150–200 行的 `interactive.rs`（导出 `#[pyclass] InteractiveTable`），复用现成 `BoardState` 推进单步 `poll()` / `apply_reaction()`，不改动任何现有训练与评测代码路径。

### 3.2 `InteractiveTable`（Rust/PyO3）已实现接口
> 已落地代码：`third_party/Mortal/libriichi/src/arena/interactive.rs`，改动导出为 `patches/libriichi-interactive-table.patch`（`third_party/` 被 gitignore，重装依赖时用该 patch 重放）。

- `InteractiveTable(length=8, seed=(seed_lo, seed_hi), init_scores=[25000]*4)`
- `poll() -> str`（JSON）：
  - 自动推进无需决策的系统事件（配牌、摸牌、流局/和牌结算、进入下一局）直到某位或多位玩家出现合法动作候选，或者半庄结束。
  - 返回 `{"status": "acting"|"ended", "actors": [ids], "events": [自上次调用以来新产生的 mjai 事件]}`；`ended` 时附带 `scores`。
- `step(reactions: dict[int, str | dict]) -> str`（JSON，结构同上）：
  - 提交当前待决策玩家的合法动作（mjai 协议），推进状态并返回新产生的事件。
  - 缺席即视为「过」（`Event::None`）；必须行动（打牌/立直/自摸）却缺席会直接报错，避免静默推进。
- `player_state(player_id) -> libriichi.state.PlayerState`（副本）：
  - 现成 getter 覆盖 `tehai` / `akas_in_hand` / `shanten` / `waits` / `last_cans` / `ankan_candidates` / `kakan_candidates` / `at_furiten` 等；可直接调用 `encode_obs(version, at_kan_select)` 生成模型输入、`validate_reaction(json)` 校验人类动作。
- `action_to_mjai(player_id, action: int, kan_tile: str | None) -> str`：
  - 46 维动作 → mjai 动作。与竞技场共用 `agent::action_to_event`（从 `MortalBatchAgent` 抽出），保证与训练/评测解码完全一致（含赤 5 与杠选择二次推理）。
- `snapshot(reveal_hidden: bool = False, viewer: int = 0) -> str`（JSON）：
  - **公开字段**：`kyoku`/`honba`/`kyotaku`/`bakaze`/`jikaze`/`scores`/`oya`/`tiles_left`/`tsumo_actor`/`dora_indicators`，`self_tehai`/`self_akas`/`self_shanten`/`self_waits`/`self_at_furiten`/`self_can_riichi`/`self_tsumo`（本次刚摸到的牌，供 UI 单独分离显示），以及 `players[4]`（各家 `kawa`（含手切/摸切、立直横置、鸣牌标记，`null` 为鸣牌后跳过玩家的对齐占位）、`fuuro`、`ankan`、`riichi_declared/accepted`、`last_tedashi`、`riichi_sutehai`）。
  - **公开字段（续）**：`players[i].tehai_count` / `has_tsumo`（闭牌数与是否刚摸牌，供三家立牌绘制而不泄露牌面），以及 `melds_detail`（由 `session.py` 从当局面 mjai 事件还原的副露元数据：`type` / `tiles` / `called` / `from_rel`）。
  - **隐藏字段（仅 `reveal_hidden=True`）**：`hidden.players[4]`（`tehai`/`akas`/`shanten`/`waits`/`at_furiten`，`waits` 是 Belief 对照所需的真实待牌）、`hidden.yama`（已按真实摸牌顺序倒序排列，`yama[0]` 为下一张）、`hidden.rinshan`、`hidden.dora_indicators_remaining`、`hidden.ura_indicators`、`hidden.haipai`。
  - `reveal_hidden=False` 时隐藏键完全不出现，是后端视角隔离的唯一出口。
- `encode_oracle_obs(player_id, version) -> ndarray`：上帝视角 obs，用于 OracleCritic/GRP 解释。
- `export_mjai_log() -> str`：导出完整标准 `mjai` 事件数组。


### 3.3 后端数据安全与推理对齐细节
1. **视角隔离原则**：当用户在前端关闭「上帝视角」时，后端 `session.py` **根本不下发** `tehais`（他家）和 `yama` 字段给 WebSocket 客户端，保证无法在浏览器抓包意外剧透；仅当用户主动打开「上帝视角」开关时再推送隐藏数据。
2. **46 维动作到 `mjai` 动作的精确映射**：
   - AI 模型输出 46 维 logits（`0..33` 打牌、`34..36` 打赤 5、`37` 立直、`38..40` 吃、`41` 碰、`42` 杠、`43` 和、`44` 九种九牌、`45` 过），需复用与 `libriichi` `MortalBatchAgent` 一致的动作解码逻辑（包含 `kan_select` 二次抉择：选择具体暗杠或加杠牌面，以及立直宣言后进入必填打牌步）。
   - 人类玩家直接点选前端 UI 的合法牌或操作按钮，先经 `PlayerState.validate_reaction` 校验后再交给 `InteractiveTable.step`。
3. **模型并发管理与内存预算**：
   - 精简推理权重（`*_actor.pt`）每个仅约 80 MB，`mortal.onnx` 约 43 MB；同时加载 4 个不同模型在 CPU 内存仅占用 ~500 MB，单步推理（batch=1）在 16 核 CPU 上约 **10~25 ms**，人类视角体感几乎零延迟。
   - `registry.py` 自动扫描 `runs/**/bc_best_actor.pt`、`runs/**/*actor.pt`、`assets/**/*.onnx` 供前端下拉框发现。

---

## 4. 目录与模块规划（建议新增位置）

```text
akafox/
├── third_party/Mortal/libriichi/src/arena/
│   └── interactive.rs              # 新增 InteractiveTable PyO3 封装（不破坏现有 OneVsThree）
├── src/akafox/playground/
│   ├── __init__.py
│   ├── registry.py                 # 模型扫描、加载与 LRU 缓存
│   ├── advisor.py                  # 多模型并行推理 + Belief + 共识/分歧
│   ├── session.py                  # 对局状态机、上帝视角隔离、AI 自动步进、历史帧回放
│   ├── server.py                   # FastAPI + WebSocket 服务
│   └── static/                     # 前端构建产物（npm run build 生成，随仓库提交）
├── web/                            # 前端源码：Vite + 原生 TypeScript，无 UI 框架
│   ├── index.html
│   ├── vite.config.ts              # outDir 直指 src/akafox/playground/static
│   └── src/
│       ├── main.ts                 # 入口 + 快捷键 + SVG defs 挂载
│       ├── store.ts                # 单一状态源与全部动作（含浮窗/显示开关）
│       ├── api.ts / types.ts       # HTTP/WS 客户端与 wire 类型
│       ├── tile_art.ts             # 37 张牌面 + 牌背的内联 SVG 矢量美术
│       ├── tiles.ts / icons.ts     # 牌元素、宝牌推算、点棒与头像 SVG
│       ├── format.ts               # 局况与动作文案
│       ├── dom.ts                  # 20 行 DOM 助手（无虚拟 DOM）
│       ├── styles.css
│       └── views/                  # setup / game / table / modals（无 sidebar）
├── scripts/
│   └── run_playground.py           # CLI 启动入口：python scripts/run_playground.py --port 8000
└── tests/
    └── test_playground.py          # InteractiveTable 推进、视角隔离、多模型推理单元测试
```

---

## 5. 分阶段实施路线

1. **Phase 1：底层交互引擎打通（已完成）**
   - `InteractiveTable` 已实现并重编 wheel（`maturin` + `D:\DevTools\cargo`，约 2 分钟），改动已导出为 `patches/libriichi-interactive-table.patch`。
   - 顺手把 `MortalBatchAgent` 里的 46 维动作解码抽成 `agent::action_to_event`，竞技场与 `InteractiveTable` 共用同一条解码路径。
   - 两个验证脚本：
     - `python scripts/smoke_interactive.py`：4 个不同模型（`bc_best` + `ppo_iter100` + `mortal.onnx` + `Tsumogiri`）打完东风战/半庄；逐个决策点断言「公开快照无隐藏字段」「`len(yama) == tiles_left`」「上帝视角 136 张牌守恒（每副鸣牌 +1，因被鸣的牌仍留在放铳者牌河）」。实测半庄 955 个决策点、23.6 ms/step。
     - `python tests/test_interactive_parity.py`：同一 seed 下 `InteractiveTable` 的 mjai 日志与 `arena.OneVsThree` **逐事件完全一致**（Mortal v3 1239 事件、AkaFox BC 907 事件，后者含击飞提前结束）。
   - `libriichi` 自身 28 个单元测试全绿。
2. **Phase 2：后端状态机与多模型 Advisor API（已完成）**
   - 落地位置 `src/akafox/playground/`：
     - `registry.py`：扫描 `runs/**/*_actor.pt`、`ckpt_*/ppo_*` 与 `runs|assets/**/*.onnx`（排除 `grp`/`tenpai` 等辅助模型），ONNX 的 obs version 由输入通道数反查 `libriichi.consts.obs_shape` 自动识别；引擎按 LRU 懒加载，被座位占用的模型 `pin` 住不被驱逐。
     - `advisor.py`：`policy_action`（与竞技场同一条 46 维解码，含杠的二次推理）、`tsumogiri_action`、`Advisor.evaluate`（AkaFox 走一次前向同时拿 policy softmax 与 belief sigmoid；Mortal 走 Q 值 softmax）、`consensus`（平均概率、投票一致度、分歧动作）。
     - `session.py`：`GameSession` 管 4 席、AI 自动步进、人类动作、`undo/redo/rewind`（记录每步 mjai 动作、按 seed 重放，无需重新推理）、`legal_actions`（直接由 mask 生成可选动作与其 mjai 文本）、`client_state`（唯一的视图出口）。
     - `server.py`：FastAPI，命令走 HTTP、状态走 WebSocket 推送；所有触达引擎的路径都持 `session.lock`，推理放在 `asyncio.to_thread`，每个 session 一个 autoplay 协程。
   - 启动：`python scripts/run_playground.py --port 8000`；依赖 `pip install -e ".[playground]"`。
   - 验证：`python tests/test_playground.py` 覆盖发现/LRU、advisor 概率归一与 belief 形状、全东风战人类打牌 + undo/redo 重放一致性、非法请求拒绝、HTTP API（含 TestClient 端到端）；另用真实服务 + WebSocket 客户端跑通「人类打牌 → 三家模型应答 → 上帝视角核对 → 悔棋」。
3. **Phase 3：Web 牌桌界面与调试功能（已完成）**
   - 技术选型：Vite + 原生 TypeScript（不用 React/Vue/Svelte），构建产物输出到 `src/akafox/playground/static/`，由 `server.py` 直接挂载；`npm run dev` 时走 5173 代理 `/api` 与 `/ws` 到 8000。
   - 已实现（经 `PLAYGROUND_UI_REDESIGN.md` 重做）：固定 1440×810 画布按视口等比缩放的全屏牌桌、左上 5 格宝牌架 + 点棒、中央八角风板（四向旋转点数、四角风位、行动方发光边、台上立直棒）、四家头像名牌、四家场上立牌（上帝视角原地翻明，不另开面板）、四向旋转牌河（立直横置、摸切淡色、被鸣走牌可阴影显示）、四家右下角副露（暗杠 `[背,面,面,背]`、加杠叠放）、可点击手牌（赤 5、概率提示条与角标）、浮动鸣牌按钮、右上「设置 / 门户」、左侧快捷开关（和/鳴/神/示）、右缘 AI 参谋入口、居中半透明参谋浮窗与设置弹窗（含时间轴、种子、导出）、终局横幅。
   - 已移除：侧边栏、事件流面板、顶栏与底部时间轴条。
   - 单次页面加载只保留一个 `client_state()` 出口，配合 rAF 合并重绘；模型推理在上游线程池执行，前端不会因推理卡顿。
   - 端到端实测：人类打牌 → 三家模型应答 → 碰牌进副露 → 悔棋回退到该决策点 → 重做完全复原；全 AI 观战东风战 293 步跑完并可导出 482 条 mjai 事件。
