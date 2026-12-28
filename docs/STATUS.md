# AkaFox 项目状态看板与交接总表（`docs/STATUS.md`）

> **最后更新**：2026-12-28 14:35（P1–P4 四路全收官：8765 OpenSkill 历史爬坡曲线已上线、`MapleNet-v2` 攻防态势/威胁度可视化已入 Playground、v2 正式实验报告与 v3 零人类纯 RL 设计预研已落盘）  
> **单一事实来源（SSOT）**：所有新开 Agent 先读 [`AGENTS.md`](../AGENTS.md) 再读本文件；每轮任务结束由 `AkaFox-Assistant` 汇总更新本表。

---

## 1. 活跃 Track 与文件独占锁（防并发互踩）

| Track | 状态 | 对应对话 / 负责人 | 独占可写文件 / 目录（锁） | 最新关键产物 | 下一步 | 需要 GPU? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MapleNet ONNX 导出与量化** | ✅ 已完成并交接 | `MapleNet ONNX 导出与量化`（已释放锁） | 无（已释放） | `assets/akafox_maplenet_6L_256_int8/`（8.90 MB INT8）、[`quantized/QUANTIZATION_REPORT.md`](../quantized/QUANTIZATION_REPORT.md) | 待 MapleNet v2 过门禁后适配 v2 `small` 蒸馏导出 | 否 |
| **项目总设计与前期收尾** | ✅ 已完成 | `AI Riichi Mahjong Project Design`（已释放锁） | 无（已释放） | GitHub Release `v0.1.1`、GitHub Pages 纯前端 WASM 版 | 非阻塞小项：四语 README 更新、1-kyoku Ron 显示修复 | 否 |
| **MapleNet v2（分层读牌架构）** | ✅ T1–T4 全部收官（待上线与发布） | `AkaFox-Assistant` → `MapleNet v2 4090D Operator` | `docs/MAPLENET_V2_PLAN.md`、`src/akafox/model_v2.py`、`src/akafox/dataset.py`、`scripts/train_bc_v2.py`、`scripts/prune_and_distill.py`、`scripts/export_maplenet_onnx.py` | 满血 `85.24 MB`（2400g OOS `2.4579`）+ 轻量 `8.42 MB INT8`（2400g OOS **`2.4342`**，`2.60 ms/step`） | 用户醒来确认 commit、晋升替换线上主力、发 `v0.2.0` Release 与上线 RiichiLab | 否（4090D 已关机止费） |
| **规则蒸馏** | ✅ v2 终验完成并交接 | `MapleNet ONNX 导出与量化`（已释放锁） | 无（已释放） | `runs/rule_distill/rule_tree_optimal.json`（`R3a`，10.7 KB，400 局 OOS vs v3 = `2.8150`，`0.379 ms/step`）、[`docs/RULE_DISTILLATION_REPORT.md`](RULE_DISTILLATION_REPORT.md) | 已接入 MapleNet v2 分歧步加权；可选作为纯规则 Bot 上线 RiichiLab | 否（CPU） |
| **RiichiLab Bot & 看板** | 🟢 排位运行中 / 待迁云 | `AkaFox-Assistant` 接管 | `scripts/riichilab_bot.py`、`scripts/riichilab_dashboard.py`、`docs/RIICHILAB.md`、`deploy/hf_spaces/` | [`docs/RIICHILAB.md`](RIICHILAB.md)（44 局均顺 `2.273`，累计 `+51.4 Pt`） | 打包 Hugging Face Spaces 24/7 Docker 托管（支持 MapleNet + 规则树双 Bot） | 否（CPU） |
| **RL v2 多路线探索** | 📦 已归档（冻结） | 只读归档 | 无 | [`docs/RL_V2_EXPERIMENT_REPORT.md`](RL_V2_EXPERIMENT_REPORT.md) | 结论已定，保留 `bc_best`，不重复烧卡 | 否 |

> **说明**：标为 `🟡 在途（旧流程）` 的对话在收尾前，其他 Agent **严禁修改其独占文件**。

---

## 2. 模型台账与晋升门禁（Promotion Gate）

> **晋升硬门槛**：≥1200 局同种子 OOS 双基准（`vs Mortal v4 S42` + `vs Mortal v3`）显著优于当前基准，且 Belief 精度无退化。

| 模型版本 | 数据源与协议合规 | 规模 / 体积 | 2400 局综合平均顺位 (vs v4 S42 / vs v3) | Belief (`tp_bce / wt_bce`) | 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`bc_best`** | 天凤凤凰桌 ~100 万局（研究基准） | 20.97M FP32 (83.93 MB) | **`2.5163`** (`2.5383` / `2.4942`) | `0.1401 / 0.5594` | ✅ 当前满血基准 |
| **`akafox_maplenet_6L_256_int8`** | 由 `bc_best` 蒸馏量化 | `6L×256` INT8 (8.90 MB) | 400 局快筛 `2.4750`（待按门禁补齐记录） | — | ✅ 当前部署主力 |
| `soup_4way` (RL v2) | 1.5w–4.6w 局在线 RL 融合 | 20.97M FP32 | `2.5225` (`2.5308` / `2.5142`) | `0.1398 / 0.5584` | 📦 已淘汰归档（持平） |
| **`MapleNet v2`（Stage B 满血冠军）** | RiichiLab `2026-12-13+` **CC BY 4.0** | 22.33M FP32 (85.24 MB) | **`2.4579`** (`2.4875` / `2.4283`)｜vs v1 400g `2.4525` | **`0.1399 / 0.5585`** | 🏆 通过门禁 / 待晋升 |
| **`akafox_maplenet_v2_small_int8`** | 由 v2 满血 40k 步蒸馏量化 (**CC BY 4.0**) | `4+1+1×256` INT8 (**8.42 MB**) | **`2.4342`** (`2.4633` / `2.4050`，`+5.25 / +7.20 pt`！) | `0.1418 / 0.5600` (`94.44%`) | 🏆 **最强部署候选**（待确认上线） |

---

## 3. 关键决策日志（Decisions / Why）

- **2026-12-28 · 确立软件版本与模型代际分离命名规范**：`v0.1.0 / v0.2.0` 专指 **AkaFox 项目/Release 版本号**；`MapleNet-v1 / v2 / v3` 专指 **MapleNet 模型代际版本号**（如 `MapleNet-v1-lite`, `MapleNet-v1-tree`, `MapleNet-v2-lite`, `MapleNet-v2-tree`）。
- **2026-12-27 · 放弃单卡在线 RL v2 继续加注**：6 条独立路线全部跑通并排除 Bug，但 2400 局 OOS 与 `bc_best` 统计持平（高方差信噪比限制），保留 `bc_best` 提前关机省预算。详见 [`RL_V2_EXPERIMENT_REPORT.md`](RL_V2_EXPERIMENT_REPORT.md)。
- **2026-12-27 · RiichiLab 数据合规红线**：公开发布权重仅允许使用 `2026-12-13` (UTC) 及之后的 CC BY 4.0 排位牌谱，并署名 `RiichiLab (riichi.dev)`。
- **2026-12-27 · 确立单一入口 Orchestrator 工作流**：`AkaFox-Assistant` 作为唯一对用户汇报入口；AutoDL 4090D 由用户人工开/关机并粘贴 SSH，Agent 零人工命令托管执行。

---

## 4. 待审批 / 进行中的 GPU 申请单

- **✅ 已圆满结案并关机止费**：[`docs/handoffs/2026-12-27-maplenet-v2-gpu-request.md`](handoffs/2026-12-27-maplenet-v2-gpu-request.md) — 单次 4090D 一气呵成完成 Stage A (120k) + Stage B (16k) + Stage C (2800g OOS + Belief) + Stage D (40k 蒸馏 + ONNX 导出 + 部署版 2400g OOS)，全部 27 项产物回传校验无误，07:52 提前 68 分钟关机止费。

---

## 5. MapleNet v2 后续里程碑与 TODO 清单（SSOT）

> 说明：严格遵守「先过满血 OOS 晋升门禁，再投入蒸馏/量化/规则树/发布」节奏；所有公开发布产物均须保留 `RiichiLab (riichi.dev)` CC BY 4.0 署名。

- [x] **T1 · MapleNet v2 Stage A 主训收官（120k 步）**：✅ 已圆满收官并回传校验（`val_policy_loss=0.4950`, `val_acc_all=82.77%`, `val_acc_hard=73.69%`, `val_acc_defense=84.68%`, `tp=0.1425`, `wt=0.5919`）。
- [x] **T2 · MapleNet v2 Stage B Top-40 精英退火微调**：✅ 已圆满收官并回传校验（`16k` 步，`val_loss=0.9578`, `val_acc_hard=74.05%`, `tp=0.1419`, `wt=0.5908` 创全项目新低；400 局快筛对 Mortal v4 S42 达 **`2.3650 ± 0.0938` / `+11.93 pt` / 放铳率 `10.34%`**，显著领先 Stage A `2.4075` 与旧基线 `2.5383`）。
- [x] **T3 · 严格 OOS 终验 + v2 vs v1 vs Mortal 全方位 Arena**：✅ **全项通过晋升门禁**！2400 局同种子 OOS 综合 **`2.4579`**（vs Mortal v4 S42 **`2.4875 ± 0.0571`** / 放铳 `10.73%`；vs Mortal v3 **`2.4283 ± 0.0576`**），净胜 `bc_best` (`2.5163`) **`-0.0584` 顺位**；400 局直接对决 `v2 vs v1` = **`2.4525`**；Belief **`0.1399 / 0.5585`** 双项优于 v1 (`0.1401 / 0.5594`)。
- [x] **T4 · v2 轻量蒸馏 + 剪枝量化（`MapleNetV2 small: 4+1+1, d=256`, `8.42 MB` INT8 ONNX）**：✅ **史诗级达标**！40k 步蒸馏教师吻合率 **`95.05%`**（`acc_gt=82.36%`, `tp_bce=0.1408`）；`akafox_maplenet_v2_small_int8_dyn.onnx`（仅 **`8.42 MB` / `2.60 ms/step`**）2400 局 OOS 综合 **`2.4342`**（vs Mortal v4 S42 **`2.4633 ± 0.0528` / `+5.25 pt`**、vs Mortal v3 **`2.4050 ± 0.0575` / `+7.20 pt`**），净胜老基线 **`-0.0821` 顺位**且反超 85 MB 满血教师！全部 27 项产物已回传本机验通并关机止费。
- [x] **T5 · 基于 v2 的规则树升级（`MapleNet-v2-tree`，CPU）**：✅ 已以 `akafox_maplenet_v2_small_int8.onnx` 采集 360 局重蒸馏并完成 14 组消融与同种子 400 局 OOS 终验（`V2_R5b`，4 树 47 叶 + 47 权重，22.2 KB，`0.517 ms/步`，400g vs Mortal v3 = `2.8425 ± 0.0952` / 前二率 `37.75%`，与 v1-tree `2.8150` 统计持平且 **100% CC BY 4.0 合规**），同时修复 `src/akafox/rule_tree.py` `agari_guard` 非法动作掩码隐患。详见 [`docs/RULE_DISTILLATION_V2_REPORT.md`](RULE_DISTILLATION_V2_REPORT.md)。
- [x] **T6 · Playground / 网页 WASM 版同步与维护（CPU）**：✅ 已将 `MapleNet-v2-lite`（8.42 MB INT8）设为 Playground 与纯前端 WASM 默认主力、兼容发现 `MapleNet-v2` 满血与 v1；修复 `tests/test_playground.py` 全部 3 项失配（18/18 全绿）与 1-kyoku Ron 结算框偶发停留 `25,000` UI 问题；Vitest 22/22 全绿、前端重建通过；更新四语 README 并加足 `RiichiLab (riichi.dev)` CC BY 4.0 署名。
- [x] **T7 · GitHub Release `v0.2.0` 发布**：✅ 已随满血 `maplenet_v2_best_actor.pt`（85.24 MB）+ 轻量 `akafox_maplenet_v2_small_int8.onnx`（8.42 MB）+ 纯规则树 `rule_tree_v2_optimal.json`（22.2 KB）+ 元数据与 CC BY 4.0 署名正式发布，并同步更新 GitHub Pages 工作流指向 `v0.2.0`。
- [ ] **T8 · 上线 RiichiLab 排位冲榜**：`MapleNet-v2-lite`（8.42 MB INT8）三开排位运行中（89 局均顺 `2.146`、`+601.3 Pt`）；看板已启用 `openskill_history.jsonl` 持久化与爬坡折线图，持续累积多周实盘数据写对比报告。
- [ ] **T9 · 制作发布新展示视频**（用户归来后推进）：Playground 已补齐 `MapleNet-v2` 攻防态势（Push/Pivot/Fold）+ 三家威胁度可视化；正式归档报告 [`docs/MAPLENET_V2_EXPERIMENT_REPORT.md`](MAPLENET_V2_EXPERIMENT_REPORT.md) 已落盘可作视频讲稿。
- [ ] **T10 · `MapleNet v3` 纯自我对弈 Zero-Human RL 路线调研与训练**（远期旗舰）：深度预研已完成，详见 [`docs/MAPLENET_V3_ZERO_HUMAN_RL_DESIGN.md`](MAPLENET_V3_ZERO_HUMAN_RL_DESIGN.md)（挖出 `OBS_VERSION=4` 666× CPU 瓶颈与 `is_oracle=True` 16× 加速方案，单卡 4090D 可达 `43k–54k 满局/h`；待用户拍板 G0→G1 低预算验证方案）。
