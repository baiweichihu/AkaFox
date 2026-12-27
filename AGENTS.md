# AkaFox Agent Workflow & Rules (`AGENTS.md`)

> 所有在本仓库工作的 Agent（包括 `AkaFox-Assistant` 总控与各任务 Worker）**开局必读本文件与 `docs/STATUS.md`**。

## 1. 角色分工：单一入口 Orchestrator 模式

- **用户（决策者）**：只与专属 **`AkaFox-Assistant`** 对话沟通；负责拍板方向、确认 Git commit、人工在 AutoDL 控制台开关机并粘贴 SSH 连接信息。**用户绝不手动敲远端命令行**，所有 4090D 命令由 Agent 通过 SSH 执行。
- **`AkaFox-Assistant`（唯一总控 / 幕僚长）**：唯一对用户汇报和接收自然语言指令的入口；负责拆分任务、派发 Worker（子代理或 `docs/handoffs/` 交接单）、汇总验收结果、维护 `docs/STATUS.md`、发起 GPU 申请单、提醒用户关机止费与分批 commit。
- **Worker Agent（执行者）**：只在自己被分配的 **Track 与独占文件白名单** 内干活；**严禁自行 `git commit`**、严禁替用户决定换掉线上模型、严禁绕开 `AkaFox-Assistant` 越权扩 scope。完成后向 `AkaFox-Assistant` 汇报（子代理发消息 / 独立对话写交接单并更新自己那一行状态）。

## 2. 必读上下文与现有技能

- 动态状态看板与文件锁：[`docs/STATUS.md`](docs/STATUS.md)（Single Source of Truth）
- 远程训练 / 存盘 / 断点续训硬规范：KB `guides/remote-training-and-checkpoint-guidelines.md`
- 派活给 DeepSeek (`codebuddy`) 写 Python 后端时，遵守 [`.agents/skills/codebuddy-pm-handoff/SKILL.md`](.agents/skills/codebuddy-pm-handoff/SKILL.md)（强制 `--model deepseek-v4.1-flash`，禁止派发 UI/SVG/CSS 任务）。
- UI 与图标规范（如涉及前端）：KB `guides/frontend-ui-guidelines.md`（优先 `shadcn/ui` + `lucide`）。

## 3. 环境与常用验证命令

- **Python 解释器（Windows 本机）**：`D:\Miniconda\Miniconda\envs\a1\python.exe`（运行脚本时按需设 `$env:PYTHONPATH="src"`）
- **后端冒烟与测试**：
  - `D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_smoke.py`
  - `pytest tests/`
  - `D:\Miniconda\Miniconda\envs\a1\python.exe scripts/smoke_interactive.py --seed 20261213`
- **前端构建**：`Push-Location web; npm run build; Pop-Location`（产物写入 `src/akafox/playground/static/`）

## 4. 硬禁区与合规红线

1. **严禁触碰或提交密钥**：`.env`、`.env.*`（含 `.env.riichilab` 里的 RiichiLab Bot Token）**绝不可写入代码、报告、日志或 Git**。
2. **默认不碰的目录/文件**（除非任务明确授权）：
   - `TODO-only-for-user-read.md`
   - `third_party/`、`runs/`、`data/`、`assets/`
   - 其他 Track 在 `docs/STATUS.md` 中声明独占的文件
3. **数据许可合规**：RiichiLab (`riichi.dev`) 牌谱仅 **`2026-12-13` (UTC) 及之后** 的归档为 **CC BY 4.0**（可用于公开发布模型，须署名 `RiichiLab (riichi.dev)`）；`2026-12-12` 及之前仅限个人非商用研究，**严禁混入公开发布权重**。
4. **实验报告只归档不反复篡改**：长篇报告（如 `docs/RL_V2_EXPERIMENT_REPORT.md`）定稿后冻结，最新结论摘要统一写在 `docs/STATUS.md`。

## 5. 模型晋升硬门禁（Promotion Gate）

- **当前线上基准**：`bc_best`（20.97M FP32，2400 局 OOS 综合平均顺位 `2.5163`；部署版 `8.90 MB` `6L-256 INT8 ONNX`）。
- **禁止拿 400 局快筛改写基线结论**：任何候选模型必须通过 **≥1200 局同种子 OOS 双基准终验**（`vs Mortal v4 S42` + `vs Mortal v3`）及 `eval_belief.py` 校验，方可由 `AkaFox-Assistant` 提议替换线上模型。

## 6. 算力分流与 AutoDL 4090D 零命令行规范

- **本机 CPU（默认）**：开发、单测、前端构建、轻量规则蒸馏、RiichiLab 挂机 & 看板、ONNX CPU 校验、小样本 smoke test / dry-run。
- **AutoDL 4090D GPU（人工开卡）**：全量训练、分歧精修、蒸馏导出、≥1200 局双基准 OOS 终验。
- **铁律**：**绝不开着 4090D 写代码或 debug**。申请开卡必须先完成本机 smoke test，并填写 [`docs/templates/GPU_REQUEST_TEMPLATE.md`](docs/templates/GPU_REQUEST_TEMPLATE.md)（含预计耗时、超时止损线、KB 远程 5 项自检）。
- 用户粘贴 SSH 信息后，由 Agent 全程托管执行、高频存盘并**每阶段立刻回传本地**；校验无误后第一时间提醒用户去 AutoDL 控制台关机止费。

## 7. Commit 与汇报纪律

- 所有 Worker **完成一轮后严禁自动 `git commit`**。
- 由 `AkaFox-Assistant` 汇总：改了什么、跑了哪些验证命令及结果、当前风险/遗留项 → 经用户验收确认后再分批 commit。
