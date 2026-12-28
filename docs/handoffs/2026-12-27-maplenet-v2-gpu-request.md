# AutoDL 4090D GPU 开卡申请单（MapleNet v2 全量流式训练与 OOS 终验）

> **硬规矩**：
> 1. **绝不开着 4090D 写代码、修 Bug 或调环境**。本任务已在本机 CPU 完成全套单测与流式/续训端到端冒烟测试。
> 2. **用户零命令行**：用户已开机并提供 SSH 凭据（凭据仅存当前会话内存，**严禁写入本文件或任何 Git 文件**），后续上传、训练、巡检、阶段回传与终验均由 Agent 全程托管。
> 3. **远程安全铁律**：严格遵守 KB `guides/remote-training-and-checkpoint-guidelines.md`。

---

## 1. 任务概况

- **申请日期 / Track**：`2026-12-27` / `MapleNet v2（分层读牌架构）`
- **任务目标**：基于全部 14 天 RiichiLab **CC BY 4.0** 排位牌谱（`2026-12-13` ~ `2026-12-26`，182,191 局四麻 / 97,345 合格高分局），采用零扩容流式管线 + `rule_tree_optimal.json` 分歧难例加权 + 轻量 `bc_best` KL 锚定，在单卡 RTX 4090D 训练满血 `MapleNetV2 (default, 22.3M)` 120k 步，并在同机完成 ≥1200 局同种子 OOS 双基准终验（`vs Mortal v4 S42` + `vs Mortal v3`）与 `eval_belief.py` 校验。
- **执行脚本与核心命令**：
  ```bash
  # Stage 1: 抽取 14 天均匀覆盖的固定确定性验证集（~5 万步, ~3.4 GB, 零泄露）
  PYTHONPATH=src python scripts/extract_riichilab_dataset.py \
    --raw-dir data/riichilab_raw \
    --leaderboard data/riichilab_raw/leaderboard_full.json \
    --out-dir data/riichilab_v2_val \
    --rule-tree runs/rule_distill/rule_tree_optimal.json \
    --min-rating 1880 --min-games 50 --val-ratio 0.03 \
    --val-only --limit-val-games 160 --shard-size 60000 --workers 12

  # Stage 2: 全量流式训练（nohup 后台防断线, BF16 + torch.compile, 支持 --resume）
  PYTHONPATH=src python -u scripts/train_bc_v2.py \
    --riichilab-raw-dir data/riichilab_raw \
    --leaderboard data/riichilab_raw/leaderboard_full.json \
    --rule-tree runs/rule_distill/rule_tree_optimal.json \
    --val-data-dir data/riichilab_v2_val \
    --out-dir runs/maplenet_v2_riichilab \
    --preset default --batch-size 256 --max-steps 120000 \
    --lr 3e-4 --min-lr 1e-5 --warmup-steps 2000 --weight-decay 0.02 \
    --rule-disagree-boost 2.0 --crit-defense-boost 1.5 \
    --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt --teacher-kl 0.03 \
    --min-rating 1880 --min-games 50 --val-ratio 0.03 \
    --shuffle-buffer 8192 --num-workers 10 \
    --eval-every 4000 --eval-max-batches 200 \
    --save-every 4000 --snapshot-every 20000 --log-every 200 \
    --bf16 --compile --resume

  # Stage 3: 严苛 OOS 双基准终验（vs Mortal v4 S42 1200 局 + vs Mortal v3 1200 局）+ Belief 评测
  ```
- **前置本机验证（必填）**：
  - [x] 已在本机 CPU 跑通全量单测、合规拦截测试与端到端流式训练/验证/`--resume` 冒烟
  - 对应验证命令与结果：
    - `tests/test_maplenet_v2.py` → `ALL_MAPLENET_V2_TESTS_PASSED`；`tests/test_smoke.py` → `ALL_SMOKE_TESTS_PASSED`；`scripts/smoke_interactive.py --seed 20261213` → `SMOKE_OK`
    - 流式冒烟：`extract --val-only` 80 局 → `25,754` 样本（`0` 失败，`165/165` 规则对齐）；`train_bc_v2` 流式 8 步 + `--resume` 续跑至 10 步：`val_loss 2.8994 -> 2.8390`，`val_acc_hard 0.1257 -> 0.1428`，`seed` 自动推进防重放。
    - 4090D CUDA 冒烟：`MapleNetV2(default)` BF16 + `torch.compile` 实测 `52.00 ms/step`（`4,923 samples/s`），峰值显存 `2.11 GB`。

---

## 2. 资源与预算止损

- **推荐机型**：`RTX 4090D (24GB)` · 16 vCPU / 62 GiB RAM
- **数据盘需求**：`50 GB` 默认数据盘即充足（无需扩容：原始 ZIP `1.22 GB` + 固定 val `~3.4 GB` + Checkpoints `~2.5 GB` + 评测模型 `~0.17 GB` ≈ 仅用 **~8 GB / 48 GB**）
- **预计耗时**：主训 ~2.5–3.5 小时 + 双基准 2400 局 OOS 与 Belief 评测 ~1–1.5 小时，总计 **~3.5–5.0 小时**
- **硬超时止损线**：**8 小时**（若超时或验证指标异常发散，立即存盘回传本地并提醒用户关机止损）

---

## 3. 上传 / 远端拉取资产清单

| 本地 / 来源路径 | 体积 | 远端目标路径 | 用途 |
| :--- | :--- | :--- | :--- |
| `src/`, `scripts/`, `tests/`, `pyproject.toml` | ~1 MB | `/root/autodl-tmp/akafox/` | 最新训练、流式数据与评测代码 |
| `data/riichilab_raw/2026-12-13..26.zip` + `leaderboard_full.json` | `1.22 GB` | `/root/autodl-tmp/akafox/data/riichilab_raw/` | CC BY 4.0 合规训练/验证原始牌谱（14/14 SHA256 核验） |
| `runs/rule_distill/rule_tree_optimal.json` | `20 KB` | `/root/autodl-tmp/akafox/runs/rule_distill/` | 当前最优规则树（`r3a`），用于难例分歧标注 |
| `runs/bc_maplenet_full_4090/bc_best_actor.pt` | `80.05 MB` | `/root/autodl-tmp/akafox/runs/bc_maplenet_full_4090/` | 可选轻量 KL 锚定教师（`--teacher-kl 0.03`） |
| `assets/mortal3/mortal.onnx`, `model_meta.json`, `assets/mortal4/model.onnx` | `85.0 MB` | `/root/autodl-tmp/akafox/assets/` | Stage 3 ≥1200 局双基准 OOS 终验对手 |

---

## 4. 远端安全 5 项自检（全部打勾）

- [x] **支持 `--resume`**：`train_bc_v2.py --resume` 完整恢复 `actor / optimizer / scaler / step / best_val_loss / rng / train_log.json`，并自动将流式 `seed` 推进至 `seed + step`
- [x] **定时完整存盘 + 原子写**：每 `4000` 步（~5–6 分钟）先写 `.tmp` 再原子替换 `ckpt_latest.pt` 与 `train_log.json`；验证集刷新最优即原子写入 `ckpt_best.pt` + `maplenet_v2_best_actor.pt`；每 `20000` 步留档 `snapshots/step_XXXXX.pt`
- [x] **阶段产物即时回传**：每逢 `20k` 步里程碑、最优权重刷新及每项 OOS 评测结束，**立刻回传至本机 `runs/maplenet_v2_riichilab/`**
- [x] **防断线与幂等跳过**：`nohup` 后台运行并记录 PID 与日志；验证集存在即跳过重复抽取
- [x] **验收与关机闭环**：明确以 ≥1200 局双基准 OOS（目标综合平均顺位 ≤ 2.40，当前基线 `2.5163`）+ Belief（优于 `0.1401 / 0.5594`）验收；全部产物本地核验完立即提醒用户关机止费

---

## 5. 回传产物与验收标准

- **必须回传本地的产物**：
  - `runs/maplenet_v2_riichilab/maplenet_v2_best_actor.pt`（最优推理权重）
  - `runs/maplenet_v2_riichilab/train_log.json` 与 `train_stdout.log`
  - `runs/maplenet_v2_riichilab/arena_1200g_oos_vs_mortal4.json`
  - `runs/maplenet_v2_riichilab/arena_1200g_oos_vs_mortal3.json`
  - `runs/maplenet_v2_riichilab/belief_maplenet_v2.json`
- **验收标准**：1200 局 `vs Mortal v4 S42` + 1200 局 `vs Mortal v3` 同种子 OOS 综合平均顺位显著优于 `bc_best`（`2.5163`，目标 ≤ `2.40`），且 Belief 无退化。

---

## 6. 用户回执区（已脱敏，严禁记录密码）

- **SSH 主机与端口**：`root@connect.westc.seetacloud.com` (Port `52211`)
- **密码 / 认证方式**：*已由用户在对话中临时提供，仅存当前会话内存，绝不写入任何文件*
- **实例备注 / 关机确认**：
  - [x] 产物已全部回传本地并校验大小/完整性（27/27 项产物 + 本地 `riichilab_bot.py --dry-run` 通过；2400g OOS 满血 `2.4579` / `8.42 MB INT8` **`2.4342`**）
  - [x] **`AkaFox-Assistant` 已按用户 02:24 书面授权执行自动关机止费并提醒用户核验控制台**
  - [ ] **用户已在 AutoDL 控制台确认关机（并可择机释放该实例）**
