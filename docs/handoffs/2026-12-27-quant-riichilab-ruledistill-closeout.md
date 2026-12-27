# 任务交接单（`2026-12-27-quant-riichilab-ruledistill-closeout`）

- **发起方 → 接收方**：`MapleNet ONNX 导出与量化`（对话 `93b56c71-fdaf-4f3d-845a-198dc7a65db6`）→ `AkaFox-Assistant`
- **关联 Track**：
  1. `MapleNet ONNX 导出与量化`（✅ 已完成并提交，可释放独占锁）
  2. `RiichiLab Bot & 看板`（✅ 已完成并提交，2 个本地守护进程运行中）
  3. `规则蒸馏`（✅ v2 终验完成，**待验收与分批 Git Commit**，完成后可释放独占锁）
- **状态**：`待验收`（所有计算与测试已收尾，无远程 GPU 占用）

---

## 1. 目标（一句话）

完成 `MapleNet` 蒸馏/量化部署（8.90 MB INT8）、RiichiLab 排位挂机与本地极简看板上线、以及零神经网络参数的紧凑规则树蒸馏与 **400 局 OOS 复式对阵 Mortal v3 终验**，并将全部产物、验证结果与未提交文件边界清晰移交 `AkaFox-Assistant` 统一总控。

---

## 2. 输入资产与前置条件

- **参考文档 / 报告**：
  - 量化与蒸馏报告：[`quantized/QUANTIZATION_REPORT.md`](../../quantized/QUANTIZATION_REPORT.md)
  - RL v2 归档报告：[`docs/RL_V2_EXPERIMENT_REPORT.md`](../RL_V2_EXPERIMENT_REPORT.md)
  - RiichiLab 接入与合规说明：[`docs/RIICHILAB.md`](../RIICHILAB.md)
  - 规则蒸馏最终报告：[`docs/RULE_DISTILLATION_REPORT.md`](../RULE_DISTILLATION_REPORT.md)
- **最终产物路径（模型 / 规则 / 评测明细，严禁含密钥）**：
  - 当前部署主力模型（已交付）：`assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx`（`8.90 MB`，`6L×256` INT8，对外展示名 `MapleNet-v0.1.0-lite`）
  - 满血基准权重（只读参考）：`runs/bc_maplenet_full_4090/bc_best_actor.pt`（20.97M FP32）
  - RiichiLab 本地密钥文件（已 `.gitignore`，严禁入库）：`.env.riichilab`
  - RiichiLab 本地实时对局日志与榜单缓存（已 `.gitignore`）：`runs/riichilab/games/game_*.jsonl`、`runs/riichilab/leaderboard_cache.json`
  - 规则蒸馏最优规则树（`R3a_clean_betaori`，10.7 KB JSON，零神经参数，已被 MapleNet v2 只读引用）：`runs/rule_distill/rule_tree_optimal.json`（同 `runs/rule_distill/rule_tree_r3a.json`）
  - 规则蒸馏缓存数据集与评测明细（已 `.gitignore`）：
    - `runs/rule_distill/dataset_v2.pkl`（260 局内存录制数据集）
    - `runs/rule_distill/ablation_40g.json`、`runs/rule_distill/r3_dev_40g.json`、`runs/rule_distill/r4_dev_40g.json`、`runs/rule_distill/r5_dev_40g.json`、`runs/rule_distill/r3a_vs_r6_dev_80g.json`
    - **`runs/rule_distill/final_400g_oos_vs_mortal3.json`**（400 局 OOS 终验 JSON）

---

## 3. 文件边界（防并发互踩）

- **已提交的 Track 产物（`main` 分支）**：
  - `ab3fe38`：量化/蒸馏管线、RL v2 框架与归档报告（`quantized/`、`scripts/export_maplenet_onnx.py`、`scripts/benchmark_maplenet_onnx.py`、`scripts/prune_and_distill.py`、`docs/RL_V2_EXPERIMENT_REPORT.md` 等）
  - `ff840fa`：`.gitignore`（补充 `.env` / `.env.*`）、`docs/RIICHILAB.md`、`scripts/riichilab_bot.py`
  - `be1d900`：`scripts/riichilab_dashboard.py`
- **本次规则蒸馏新增/修改且尚未 Commit 的独占文件（供 `AkaFox-Assistant` 汇总验收后分批提交）**：
  - 核心引擎：`src/akafox/rule_tree.py`
  - 脚本：`scripts/rule_distill.py`（v1）、`scripts/rule_distill_v2.py`（v2 采集与拟合）、`scripts/eval_rule_tree.py`（复式评测与耗时统计）
  - 调参消融脚本（可视需要保留或清理）：`scripts/tune_rule_tree.py`、`scripts/tune_r4.py`、`scripts/tune_r5.py`
  - 单元测试：`tests/test_rule_tree.py`
  - 文档与本交接单：`docs/RULE_DISTILLATION_REPORT.md`、`docs/handoffs/2026-12-27-quant-riichilab-ruledistill-closeout.md`
- **禁止触碰（全程严格遵守，零改动）**：
  - `web/`、`TODO-only-for-user-read.md`、`.env.*`（仅本机写 `.env.riichilab`，未入库）、`third_party/`、以及 `MapleNet v2` Track 独占文件（`src/akafox/model_v2.py`、`src/akafox/dataset.py`、`docs/MAPLENET_V2_PLAN.md`、`docs/STATUS.md` 等）。

---

## 4. 验证命令与实测结果

```powershell
# 1. 规则树与主仓库冒烟单测（全部通过）
$env:PYTHONPATH="src"
D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_rule_tree.py
# -> ALL RULE TREE UNIT TESTS PASSED!

D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_smoke.py
# -> ALL_SMOKE_TESTS_PASSED

# 2. 规则蒸馏 v2 留出集模仿精度（260 局，80/20 shuffled split）
D:\Miniconda\Miniconda\envs\a1\python.exe scripts/rule_distill_v2.py --collect --distill --seeds-m4 40 --seeds-self 25 --threads 4
# -> riichi: n=1248 val_acc=83.6% (8 leaves) | pon: n=3105 val_acc=87.9% (13 leaves)
# -> chi: n=5282 val_acc=93.3% (14 leaves)   | kan: n=242 val_acc=77.6% (4 leaves)
# -> fold_conflict: n=1269 val_acc=74.8% vs 50.8% maj (8 leaves)
# -> attack_sp: n=23579 Top-1=67.7% / Top-3=95.1% | defense_pure: n=4501 Top-1=60.5% / Top-3=91.5%

# 3. 规则蒸馏开发集消融（同种子复式 vs Mortal v3，seed=20000）
# R0_basic_no_eff (40g):       Avg Rank 3.5750 ± 0.2536 | Avg Pt -84.38
# R1_eff_naive_def (40g):      Avg Rank 2.9500 ± 0.2167 | Avg Pt -33.75 | Deal-in 20.0%
# R2_distilled_compact (40g):  Avg Rank 2.9250 ± 0.3656 | Avg Pt -34.88 | Deal-in 17.3%
# R3a_clean_betaori (40g/80g): Avg Rank 2.7250 / 2.7625 ± 0.2423 | Avg Pt -21.94 | rule_infer=0.385ms/step
# R6_late_safety_stage3 (80g): Avg Rank 2.8250 ± 0.2440 | Avg Pt -24.75

# 4. 最终 400 局 OOS 复式终验（最优纯规则树 R3a_clean_betaori vs 3× Mortal v3）
$env:PYTHONPATH="src"
D:\Miniconda\Miniconda\envs\a1\python.exe scripts/eval_rule_tree.py `
  --rulesets runs/rule_distill/rule_tree_optimal.json `
  --num-games 400 --seed-start 10000 --seed-key 20261208 --threads 4 `
  --out-json runs/rule_distill/final_400g_oos_vs_mortal3.json
# -> [R3a_clean_betaori vs mortal_v3] 400 games (100 dup-seeds) in 1132.2s (rule_infer=0.379ms/step)
# -> Rankings [1st,2nd,3rd,4th]: [66, 81, 114, 139]
# -> Avg Rank: 2.8150 ± 0.0951 (95% CI) | Avg Pt: -22.95 ± 7.55 (95% CI)
# -> Win=0.1761 | Deal-in=0.1432 | Riichi=0.2029 | Call=0.1942 | Tobi=0.0975
# -> Complexity: 47 leaves + 47 linear weights + 14 policy scalars = 10,727 bytes JSON

# 5. RiichiLab Bot 认证赛与线上挂机验证
# Validation (wss://game.riichi.dev/ws/validate): passed=true, 161步 avg_infer=10.60ms / max=77.05ms, bank_consumed_ms=0
# Ranked 实况快照（2026-12-27 22:05）: 已完结 44 局, 均顺 2.273, 顺位 [11, 18, 7, 8], 均点 26,623, 累计 Pt +51.4（第 45 局进行中）

# 未运行项说明：
# - `pytest tests/`：当前 `a1` 环境未安装 `pytest` 模块，已改用 `python tests/test_rule_tree.py` 与 `python tests/test_smoke.py` 验证。
# - `akafox_maplenet_6L_256_int8` 的 ≥1200 局双基准 OOS 门禁复核尚未补齐（当前仅有 400 局 vs Mortal v4 S42 = 2.4750 ± 0.0854）。
```

---

## 5. 未完成项、风险与下一步建议

- **遗留 / 未完成项**：
  1. **后台守护进程交接注意**：本对话下目前仍有 2 个本地后台守护进程在运行（若关闭或重启本对话，需由新对话或独立终端重拉）：
     - `scripts/riichilab_bot.py --mode ranked`（正在挂 `MapleNet-v0.1.0-lite` 打天梯，截至 22:05 已完结 44 局、均顺 `2.273`）
     - `scripts/riichilab_dashboard.py --host 127.0.0.1 --port 8765 --poll-interval 900`（本机看板 `http://127.0.0.1:8765`，每 15 分钟礼貌抓取一次排行 API）
  2. **部署主力 INT8 的晋升门禁补齐**：`akafox_maplenet_6L_256_int8` 仅有 400 局 vs Mortal v4 S42 快筛记录，尚未补跑 ≥1200 局双基准 OOS（可等 `MapleNet v2` 训完后决定是否直接蒸馏 v2 替代）。
  3. **消融临时脚本整理**：`scripts/tune_rule_tree.py`、`scripts/tune_r4.py`、`scripts/tune_r5.py` 为中间消融脚本，建议 `AkaFox-Assistant` 决定是随主脚本一并提交还是精简删除后仅提交 `src/akafox/rule_tree.py`、`scripts/rule_distill_v2.py`、`scripts/eval_rule_tree.py`、`tests/test_rule_tree.py`、`docs/RULE_DISTILLATION_REPORT.md` 与本交接单。
  4. **本地密钥与安全提醒**：`.env.riichilab` 中的 Bot Token 此前曾在对话上下文中出现过，建议上线稳定后在 `riichi.dev` 后台择机轮换并更新本地 `.env.riichilab`。
  5. **规则树定位**：`runs/rule_distill/rule_tree_optimal.json`（`R3a`）已证明纯规则树对 Mortal v3 400 局可达 `2.8150` 且每步仅 `0.379 ms`，适合作为教学/可解释基准、或继续供 `MapleNet v2` 做分歧步加权使用（**不建议替代神经网络上线**）。
- **是否需要 GPU（AutoDL 4090D）**：`否`（本交接单全部涉及 CPU 任务，且此前 RL v2 使用的 AutoDL 实例均已关机）
- **Git Commit 状态**：
  - 量化/蒸馏/RL v2 (`ab3fe38`)、RiichiLab 客户端 (`ff840fa`)、本地看板 (`be1d900`) **均已提交**；
  - 本次规则蒸馏新增文件及本交接单 **未提交（等待 `AkaFox-Assistant` 汇总并由用户确认后再分批提交）**。
- **文件锁释放声明**：本对话收尾完成，释放 `MapleNet ONNX 导出与量化` 与 `规则蒸馏` 两条 Track 的全部独占文件锁；请 `AkaFox-Assistant` 同步更新 `docs/STATUS.md`。
