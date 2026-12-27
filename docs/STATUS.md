# AkaFox 项目状态看板与交接总表（`docs/STATUS.md`）

> **最后更新**：2026-12-27 22:10（量化/规则蒸馏/RiichiLab 正式交接解冻；MapleNet v2 4090D 全量流式开训中）  
> **单一事实来源（SSOT）**：所有新开 Agent 先读 [`AGENTS.md`](../AGENTS.md) 再读本文件；每轮任务结束由 `AkaFox-Assistant` 汇总更新本表。

---

## 1. 活跃 Track 与文件独占锁（防并发互踩）

| Track | 状态 | 对应对话 / 负责人 | 独占可写文件 / 目录（锁） | 最新关键产物 | 下一步 | 需要 GPU? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MapleNet ONNX 导出与量化** | ✅ 已完成并交接 | `MapleNet ONNX 导出与量化`（已释放锁） | 无（已释放） | `assets/akafox_maplenet_6L_256_int8/`（8.90 MB INT8）、[`quantized/QUANTIZATION_REPORT.md`](../quantized/QUANTIZATION_REPORT.md) | 待 MapleNet v2 过门禁后适配 v2 `small` 蒸馏导出 | 否 |
| **项目总设计与前期收尾** | ✅ 已完成 | `AI Riichi Mahjong Project Design`（已释放锁） | 无（已释放） | GitHub Release `v0.1.1`、GitHub Pages 纯前端 WASM 版 | 非阻塞小项：四语 README 更新、1-kyoku Ron 显示修复 | 否 |
| **MapleNet v2（分层读牌架构）** | 🟢 在途（4090D 托管训练） | `AkaFox-Assistant` → `MapleNet v2 4090D Operator` | `docs/MAPLENET_V2_PLAN.md`、`src/akafox/model_v2.py`、`src/akafox/dataset.py`、`scripts/train_bc_v2.py`、`scripts/extract_riichilab_dataset.py`、`scripts/fetch_riichilab_logs.py` | 14 天 CC BY 4.0 数据（182,191 局 / 1.22 GB）+ 流式管线 + BF16 冒烟通过 | 4090D 120k 步流式主训 + 周期回传 + 2400 局双基准 OOS 终验 | **是**（AutoDL 4090D 运行中，预计 ~3.5–5h） |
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
| `MapleNet v2`（计划） | RiichiLab `2026-12-13+` **CC BY 4.0** | ~22M / 轻量 ~9 MB | 目标 **≤ 2.40** | 目标优于 v1 | 🔵 待训练 |

---

## 3. 关键决策日志（Decisions / Why）

- **2026-12-27 · 放弃单卡在线 RL v2 继续加注**：6 条独立路线全部跑通并排除 Bug，但 2400 局 OOS 与 `bc_best` 统计持平（高方差信噪比限制），保留 `bc_best` 提前关机省预算。详见 [`RL_V2_EXPERIMENT_REPORT.md`](RL_V2_EXPERIMENT_REPORT.md)。
- **2026-12-27 · RiichiLab 数据合规红线**：公开发布权重仅允许使用 `2026-12-13` (UTC) 及之后的 CC BY 4.0 排位牌谱，并署名 `RiichiLab (riichi.dev)`。
- **2026-12-27 · 确立单一入口 Orchestrator 工作流**：`AkaFox-Assistant` 作为唯一对用户汇报入口；AutoDL 4090D 由用户人工开/关机并粘贴 SSH，Agent 零人工命令托管执行。

---

## 4. 待审批 / 进行中的 GPU 申请单

- **🟢 进行中**：[`docs/handoffs/2026-12-27-maplenet-v2-gpu-request.md`](handoffs/2026-12-27-maplenet-v2-gpu-request.md) — `MapleNet v2` 全量 CC BY 4.0 流式训练（120k 步, BF16 + `torch.compile`）+ ≥1200 局双基准 OOS 终验（RTX 4090D，预计 ~3.5–5h，硬止损 8h）。
