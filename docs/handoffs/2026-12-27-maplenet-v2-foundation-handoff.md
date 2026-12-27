# 任务交接单（`2026-12-27-maplenet-v2-foundation-handoff`）

- **发起方 → 接收方**：`AI Riichi Mahjong Project Design` (`c969e6e5-576b-4ffa-b769-02968b65878f`) → `AkaFox-Assistant`
- **关联 Track**：`项目总设计与前期收尾` / `MapleNet v2（分层读牌架构）`
- **状态**：`待验收`

---

## 1. 目标（一句话）

收尾本对话已交付的 **AkaFox 浏览器纯前端 WASM 版 / `v0.1.1` 上线** 及 **MapleNet v2 本地 CPU 架构、RiichiLab CC BY 4.0 加权数据管线与规则树分歧标注工程**，完整交接给 `AkaFox-Assistant` 统一总控验收、分批提交与后续 AutoDL 4090D 训练排期。

---

## 2. 输入资产与前置条件

- 参考文档 / 报告：
  - `AGENTS.md`、`docs/STATUS.md`
  - `docs/RIICHILAB.md`（RiichiLab 数据源与合规条款）
  - `docs/RL_V2_EXPERIMENT_REPORT.md`（v1 满血基线 `bc_best` 2400 局 OOS = `2.5163` 与信噪比结论）
  - `docs/MAPLENET_V2_PLAN.md`（本轮新建，含 G1–G5 里程碑、Bot Rating 加权公式、规则树分歧步专题与三段式架构 spec）
- 已就绪的本地依赖资产（均位于 `.gitignore` 忽略目录，未入库、无任何密钥）：
  - `data/riichilab_raw/latest.json`（CC BY 4.0 14 天索引，2026-12-13 ~ 2026-12-26，182,191 局四麻 / 1.22 GB）
  - `data/riichilab_raw/leaderboard_full.json`（620 个天梯 Bot 全量 Rating 映射）
  - `data/riichilab_raw/2026-12-26.zip`（93.9 MB 单日样本包，14,348 局四麻，已验证含完整四家暗牌 `tehais`）
  - `runs/rule_distill/rule_tree_r2.json`（平行「规则蒸馏」Track 产物，已验证可由 `akafox.rule_tree.RuleTreeEngine` 直接零重放调用）
  - `runs/bc_maplenet_full_4090/bc_best_actor.pt`（可选教师 KL 锚定权重）
- 历史已推送的在线产物（均已 commit & push，基线 `c282a43`）：
  - GitHub Release `v0.1.1`（附 `akafox_maplenet_6L_256_int8.onnx` 8.49 MiB + `model_meta.json`）
  - GitHub Pages 静态 WASM + ONNX Runtime Web 在线版：`https://baiweichihu.github.io/AkaFox/`

---

## 3. 文件边界（防并发互踩）

- **本轮实际新增 / 修改（未提交，共 11 个文件，含本交接单）**：
  - 新增规范与交接：
    - `docs/MAPLENET_V2_PLAN.md`
    - `docs/handoffs/2026-12-27-maplenet-v2-foundation-handoff.md`
  - 新增模型架构与训练 / 数据管线：
    - `src/akafox/model_v2.py`（`MapleNetV2Config`、`SuitAwareStemV2`、`MapleNetV2`：38 tokens + Stage 1 读牌/敌家威胁回注 + Stage 2 软门控攻防态势 + Stage 3 三通路弃牌头）
    - `scripts/fetch_riichilab_logs.py`（拉取 CC BY 4.0 每日 ZIP + 天梯全量 Rating + SHA256 校验 + 自动写 `ATTRIBUTION_CC_BY_4.0.txt`）
    - `scripts/extract_riichilab_dataset.py`（多进程抽取：仅 4P 干净座位 + 平滑 Rating 加权 + Stage 1 `opp_progress`/`opp_threat` + `critical_mask` + 对接 `RuleTreeEngine` 写入 `rule_disagree.npy`）
    - `scripts/score_rule_disagreement.py`（规则树升级后秒级重标分片 `rule_disagree.npy`，无需重抽 `obs.npy`）
    - `scripts/train_bc_v2.py`（复合加权训练器 + 可选 `bc_best` KL 锚定 + 分项输出 `val_acc_hard` / `val_acc_routine` / `val_acc_defense`）
    - `tests/test_maplenet_v2.py`（v2 前向/反向/梯度穿透/checkpoint 加载/引擎兼容/加权与威胁标签单测）
  - 兼容扩展现有核心模块：
    - `src/akafox/features.py`（新增 `extract_belief_and_threat_targets`、`compute_critical_mask`、`compute_bot_rating_weight` 及位掩码常量；保留 v1 `extract_belief_targets` 不变）
    - `src/akafox/dataset.py`（`ShardedDecisionDataset` 向后兼容读取 v2 可选字段，旧 v1 分片自动回退默认值）
    - `src/akafox/engines.py`（`load_maplenet_checkpoint` 自动识别 `"arch": "maplenet_v2"` 分派加载，`MapleNetEngine.predict_batch` 透传 `opp_progress`/`opp_threat`/`stance_probs`）
- **明确未触碰（注意分批 commit 时勿混入）**：
  - 平行「规则蒸馏」Track 工作区未提交文件：`src/akafox/rule_tree.py`、`scripts/rule_distill.py`、`scripts/rule_distill_v2.py`、`scripts/tune_rule_tree.py`、`docs/RULE_DISTILLATION_REPORT.md`（均未改动，仅只读调用 `akafox.rule_tree.RuleTreeEngine`）
  - 严格未触碰：`TODO-only-for-user-read.md`、`.env.*`、`third_party/`、`docs/STATUS.md`、`quantized/`

---

## 4. 验证命令与实测结果

```powershell
# 1. MapleNet v2 单测（presets 参数量、38-token 前向/反向、Belief/Stance 门控梯度、checkpoint/Engine 兼容、Rating 权重与 Threat 标签）
Set-Location "d:\Personal\0-Project\akafox"; $env:PYTHONPATH="src"
D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_maplenet_v2.py
# 结果: ALL_MAPLENET_V2_TESTS_PASSED

# 2. v1 回归冒烟 + ONNX 引擎测试
D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_smoke.py
D:\Miniconda\Miniconda\envs\a1\python.exe tests/test_maplenet_onnx.py
# 结果: ALL_SMOKE_TESTS_PASSED / ALL_MAPLENET_ONNX_TESTS_PASSED

# 3. 真实 RiichiLab 样本包（2026-12-26.zip）60 局端到端加权抽片 + RuleTreeEngine 分歧标注
D:\Miniconda\Miniconda\envs\a1\python.exe scripts/extract_riichilab_dataset.py `
  --raw-dir data/riichilab_raw --leaderboard data/riichilab_raw/leaderboard_full.json `
  --out-dir data/riichilab_v2_smoke --rule-tree runs/rule_distill/rule_tree_r2.json `
  --min-rating 1880 --min-games 50 --limit-games 60 --val-ratio 0.15 --shard-size 50000 --workers 4
# 结果: games_ok=60, games_fail=0, rule_align_ok=139, rule_align_mismatch=0,
#       train_samples=18,609 (rule_disagree_rate=36.31%, rating_mean=1915.1, weight_mean=1.0723),
#       val_samples=2,368, elapsed=30.13s

# 4. MapleNet v2 本地 CPU 10 步训练 + 验证 + 权重保存/重加载推理冒烟（测完已清理临时烟测目录）
D:\Miniconda\Miniconda\envs\a1\python.exe scripts/train_bc_v2.py `
  --data-dir data/riichilab_v2_smoke --out-dir runs/maplenet_v2_smoke `
  --preset tiny --batch-size 64 --max-steps 10 --eval-every 5 --save-every 10 --log-every 5 `
  --rule-disagree-boost 2.0 --crit-defense-boost 1.5 --device cpu
# 结果: val_loss 2.8349 -> 2.7853, val_acc_all 0.2690 -> 0.2884, val_acc_hard 0.1166 -> 0.1187,
#       val_acc_defense 0.3108 -> 0.3341, val_tenpai_loss 0.5698 -> 0.4920;
#       maplenet_v2_best_actor.pt 经 load_maplenet_checkpoint + MapleNetEngine 加载推理正常

# 5. 独立分歧重标脚本验证
D:\Miniconda\Miniconda\envs\a1\python.exe scripts/score_rule_disagreement.py `
  --data-dir data/riichilab_v2_smoke --rule-tree runs/rule_distill/rule_tree_r2.json --splits val
# 结果: [val] shards=1 n=2,368 disagree=39.48% (disc=48.15%, non_disc=11.45%) elapsed=1.7s
```

- **未运行项**：`pytest tests/` 全量套件未单独执行（仅运行了上述 3 项核心 Python 测试 + 端到端抽片/训练冒烟）；全量 14 天 ZIP 下载及 GPU 正式训练尚未执行。

---

## 5. 未完成项、风险与下一步建议

- **未完成项（按建议顺序由 `AkaFox-Assistant` 统筹推进）**：
  1. **审阅与分批 commit**：验收上述 11 个 MapleNet v2 文件（与平行规则蒸馏 Track 的 5 个未提交文件分开 commit，避免混包），并同步更新 `docs/STATUS.md` 中 `MapleNet v2` 行状态为「本机工程与冒烟就绪，待拉全量数据与上卡」。
  2. **本机拉齐全部 CC BY 4.0 归档（~3 分钟，CPU）**：运行 `python scripts/fetch_riichilab_logs.py --out-dir data/riichilab_raw --proxy http://127.0.0.1:7890` 拉完剩余 13 天（总计 1.22 GB，182,191 局四麻）；**严禁拉取/混入 `2026-12-12` 及之前的非商用归档**。
  3. **提交 AutoDL 4090D GPU 申请单**：按 `docs/templates/GPU_REQUEST_TEMPLATE.md` 走审批，云机解压抽片（约 15–25 分钟，多核 CPU + ≥150 GB 磁盘）后执行 `scripts/train_bc_v2.py --preset default --batch-size 256 --amp --compile`（约 6–10 GPU·h），并完成 **≥1200 局同种子 OOS 双基准终验**（vs `Mortal v4 S42` + `Mortal v3`）与 `eval_belief.py`。
  4. **蒸馏与 ONNX 导出适配（后续）**：当前 `scripts/export_maplenet_onnx.py` 与 `scripts/prune_and_distill.py` 面向 v1；待 `MapleNetV2` 满血版通过 OOS 晋升门禁后，再在量化 Track 适配 `MapleNetV2 (small: 4+1+1 层, d=256)` 蒸馏与 INT8 ONNX 导出（保持 `logits / tenpai_logits / waits_logits / value` 输出兼容，可选扩展 `opp_threat / stance_probs`）。
  5. **收尾文档/小项（来自旧对话待办，非阻塞）**：
     - 更新四语 README（`README.md` / `zh-CN` / `zh-TW` / `ja`）补充 GitHub Pages 在线体验链接、`v0.1.1` 8.49 MiB INT8 模型与 RiichiLab Bot 信息；
     - 静态网页端小局结算 `点数变化` 框在 1-kyoku Ron 偶发显示 `25,000` 的轻微 UI 问题（Helium QA 记录，非阻塞）。
- **风险提示**：
  - `scripts/train_bc_v2.py` 的 `--teacher-ckpt` KL 锚定系数（建议 `0.03~0.05`）需在云机前几千步观察 `val_acc_hard` 与 `val_policy_loss`，防止过强 KL 把 v2 拉回 v1 天凤人类偏置；
  - 若平行「规则蒸馏」Track 后续更新为 `rule_tree_r3.json` 等更强规则树，上卡抽片前优先使用最新版规则树或跑一次 `scripts/score_rule_disagreement.py` 刷新分歧标签。
- **是否需要 GPU（AutoDL 4090D）**：`是（下一阶段正式训练与 1200 局 OOS 终验需要，预计 6–10 GPU·h；待 AkaFox-Assistant 补齐剩余 13 天本地拉数后填写 GPU 申请单）`
- **Git Commit 状态**：`未提交（等待 AkaFox-Assistant 汇总并由用户确认）`
