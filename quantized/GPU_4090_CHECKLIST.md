# AkaFox MapleNet — RTX 4090 压缩、蒸馏与验收执行清单

> **目标场景**：HF Spaces 免费 CPU（2 vCPU，低延迟 + `<25 MB`）& 浏览器端 / 移动端极致轻量（`<10 MB`），完整保留 Policy + Belief（`tenpai_logits` / `waits_logits`）+ Value 多头输出。  
> **锁定满血模型**：`runs/bc_maplenet_full_4090/bc_best_actor.pt`（Phase 1 已跳过，PPO 暂不纳入本次实验）。  
> **数据复用**：直接复用现有 4090 实例上已有的天凤牌谱（免重新拉取）。  
> **总预算目标**：**~2.6 – 3.6 个 4090 GPU 时**。

---

## 附：满血主力候选对比（`bc_best` vs `ppo_iter100`，现有 1200 局 OOS 实测）

| 指标 | `bc_best_actor.pt` | `iter_0100_actor.pt` (PPO) | 简评 |
|---|---:|---:|---|
| 1200 局 OOS 平均顺位 (vs Mortal v3) | **2.4917 ± 0.0515** | 2.4983 ± 0.0562 | `bc_best` 略优（差距在 CI 内） |
| 1200 局 OOS 平均 Pt | **+0.68 ± 4.03** | -1.35 ± 4.37 | `bc_best` 为正期望 |
| 名次 `[1st, 2nd, 3rd, 4th]` | `[294, 318, 292, 296]` | `[308, 305, 268, 319]` | PPO 1 位更多但 4 位率偏高（26.6% vs 24.7%） |
| 和了 / 放铳 / 立直 / 副露 | 21.9% / **12.9%** / 19.1% / 29.7% | **22.6%** / 13.2% / 19.6% / 38.4% | `bc_best` 均衡稳健；PPO 偏激进副露进攻 |
| Belief Tenpai GT BCE (512 val) | **0.1301** | 0.1353 | `bc_best` 听牌判断更准 |
| Belief Waits GT BCE (512 val) | 0.3049 | **0.2985** | PPO 听牌牌张分布略准 |
| INT8 量化 Top-1 一致率 / KL | **99.80% / 0.00017** | 99.22% / 0.00026 | `bc_best` 量化抗噪性更好 |

**初步建议**：倾向选 **`bc_best_actor.pt`** 作为唯一满血基准（稳健、4 位率更低、听牌预测更准、量化掉点更小）；若想彻底定夺，在 Phase 1 用 20 分钟跑一场 400 局同种子直面战一锤定音。

---

## Phase 0：上机前本地准备（✅ 已全部完成，0 GPU 时）

- [x] **0.1 接入 INT4 (`MatMulNBits`) 导出能力并完成本地实测**：已在 `scripts/export_maplenet_onnx.py` 新增 `int4_rtn_b128` / `int4_rtn_b32` / `int4_hqq_b32` / `int4_hqq_b32_all`（含 `Gemm -> MatMul+Add` 改写）。本地实测结论：**CPU 上 INT4 比 INT8 慢 1.8×–7× 且 KL 差 3–5×、体积仍有 19–22 MB**，因此在 CPU/浏览器端 `<10 MB` 场景中，应放弃满血 INT4，改用「紧凑架构蒸馏 + INT8」。
- [x] **0.2 编写结构化剪枝 + KL/Belief 蒸馏脚本**：已完成 `scripts/prune_and_distill.py`（支持 Policy+Belief 联合敏感度选层、FFN 通道剪枝、`d_model=256` 紧凑学生蒸馏、`amp + compile + resume`、流式 parquet 读取，并已完成本地端到端 dry-run 与 ONNX 导出验证）。
- [x] **0.3 本地剪枝敏感度与精确体积/延迟实测**：已在 `quantized/pruning_analysis/pruning_sensitivity.json` 完成分析：
  - 发现 **第 4、7 层最冗余**，**第 9 层绝不能剪**（直接影响 Waits 听牌预测）；
  - 实测精确 INT8 体积与 2-vCPU 延迟：`8L x d=384 x d_ff=1024` 为 **17.3–20.0 MB / 5.29 ms**；`6L x d=256 x d_ff=1024` 为 **7.7–8.9 MB / 2.83 ms**（真正打进 `<10 MB` 且无需慢速 INT4！）。

---

## Phase 1：~~唯一满血模型定型~~（已跳过，锁定 `bc_best_actor.pt`）

- [x] 已拍板以 `runs/bc_maplenet_full_4090/bc_best_actor.pt` 作为本次唯一满血模型与蒸馏 Teacher。
- [ ] **1.1 远程实例接入与环境核查**（~0.05 h）：SSH 连通现有 4090 实例，确认已有牌谱目录（如 `data/raw_full` / `data/val_fixed`）、仓库同步以及 `onnx`/`onnx-ir`/`onnxruntime-gpu` 依赖。

---

## Phase 2：满血模型全套量化（含 INT4）与 CUDA/CPU Benchmark（预计 0.25 GPU 时）

- [ ] **2.1 全精度矩阵导出与精度核验**：对锁定的满血模型导出并核验 `fp32`、`fp16`、`int8_dyn`、`int8_dyn_keepheads`、`int8_static`、`int4_rtn(b32/b128)`、`int4_hqq(b32)`。
- [ ] **2.2 4090 CUDA Benchmark**：运行 `scripts/benchmark_maplenet_onnx.py --device cuda`，补齐 PyTorch FP32 / PyTorch AMP FP16 vs ORT CUDA FP32 / FP16 延迟与吞吐表（`batch=1, 32, 64`）。
- [ ] **2.3 INT4 准入门槛判断**：检验 20M 满血模型压到 INT4（~13–15 MB）后的 Policy KL、Top-1 与 Belief 误差，决定 INT4 满血版是否进入 Phase 4 Arena 验收。

---

## Phase 3：复用已有牌谱 + 结构化剪枝与 KL/Belief 蒸馏恢复（冲击 `<10 MB`）（预计 1.4 – 1.8 GPU 时）

- [ ] **3.1 核验已有牌谱路径**（~0.05 h）：直接复用现有 4090 实例上的 `data/raw_full` 与 `data/val_fixed`（零下载等待）。
- [ ] **3.2 剪枝 + 蒸馏候选 A（HF Spaces 高速均衡版，实测 17.3–20.0 MB / 5.29 ms）**（~0.6 h）：
  - 结构：`d=384, n_layers: 10 → 8`（`keep=[0,1,2,3,5,6,8,9]`，剪去最冗余的第 4、7 层并保护第 9 层 Belief），`d_ff: 1536 → 1024`（14.27M 参数，未训练初始 Top-1 已达 97.1%）。
  - 命令模板：
    ```bash
    PYTHONPATH=src python scripts/prune_and_distill.py \
      --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
      --parquet-dir data/raw_full --val-data-dir data/val_fixed \
      --keep-layers 0 1 2 3 5 6 8 9 --target-layers 8 --target-dff 1024 \
      --batch-size 1024 --max-steps 20000 --lr 1.5e-4 --min-lr 1e-5 --warmup-steps 500 \
      --eval-every 1000 --save-every 2000 --num-workers 8 --device cuda --amp --compile --augmented --resume \
      --out-dir quantized/distill_8L_384_1024
    ```
- [ ] **3.3 紧凑蒸馏候选 B（浏览器/移动端真正 `<10 MB` 版，实测 7.72–8.90 MB / 2.83 ms）**（~1.0–1.2 h）：
  - 结构：`d=256, n_heads=8, n_layers=6, d_ff=1024`（6.27M 参数，`small` 架构），导出快速 INT8 即可稳稳 `<10 MB`（7.72 MB `int8_dyn` / 8.90 MB `int8_dyn_keepheads`），无需慢速 INT4。
  - 命令模板：
    ```bash
    PYTHONPATH=src python scripts/prune_and_distill.py \
      --teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt \
      --parquet-dir data/raw_full --val-data-dir data/val_fixed \
      --target-dmodel 256 --target-heads 8 --target-layers 6 --target-dff 1024 \
      --batch-size 1024 --max-steps 50000 --lr 4e-4 --min-lr 1e-5 --warmup-steps 1000 \
      --eval-every 2000 --save-every 2000 --num-workers 8 --device cuda --amp --compile --augmented --resume \
      --out-dir quantized/distill_6L_256_1024
    ```
- [ ] **3.4 离线精度筛查**：全部蒸馏导出模型在固定 `val` 集上核验 Policy KL、Top-1 一致率、Tenpai/Waits BCE，淘汰掉点过大的配置。

---

## Phase 4：400 局 1v3 复式 Arena 严格验收（预计 1.1 – 1.5 GPU 时）

使用统一 OOS 种子（`num_games=400`，100 组复式种子，95% CI ≈ `±0.08–0.09` 顺位，4090 单轮约 20–25 分钟）：

- [ ] **4.1 满血主力 `int8_dyn_keepheads`（~26.8 MB）400 局 vs Mortal v3**（~0.35 h）——验收 HF Spaces 高精度主力版零回退。
- [ ] **4.2 剪枝蒸馏均衡版（~14–15 MB INT8）400 局 vs Mortal v3**（~0.35 h）——检验体积再砍一半后的棋力保留率。
- [ ] **4.3 极致 `<10 MB` 轻量版（候选 B INT8 / INT4 择优）400 局 vs Mortal v3**（~0.35 h）——验收浏览器/移动端 `<10 MB` 版本的实际棋力底线。
- [ ] **4.4（按需）满血 INT4 400 局验收**（~0.35 h，仅在 Phase 2 离线 KL 达标时执行）。

---

## Phase 5：最终双档部署包封装 & 回传本地（预计 0.15 GPU 时）

- [ ] **5.1 打包标准化部署产物**至 `quantized/release/`：
  - **HF Spaces / 桌面主力包**：`<name>_int8.onnx` + `model_meta.json`（含 `kind="akafox"`、`obs_version=4`、`label`、`sha256`、`benchmark` 摘要），直接丢进 Playground `assets/` 即可自动识别加载并带完整听牌预测。
  - **浏览器/移动端 `<10 MB` 轻量包**：`<name>_lite_int8.onnx`（及可选 `int4.onnx`）+ `model_meta.json`。
  - **GPU 满血包（可选）**：`<name>_fp16.onnx`（42.3 MB，100% 逐手无损）。
- [ ] **5.2 汇总最终报告与回传**：将 `quantized/release/`、`quantized/benchmarks/` 与更新后的 `QUANTIZATION_REPORT.md` 同步回本地，确认所有测试通过后交由你验收与提交，然后关闭 4090 计费实例。

---

## 预算汇总

| 阶段 | 预计 4090 GPU 时 |
|---|---:|
| Phase 0（本地预处理） | 0.00 h |
| Phase 1（环境核查，已锁定 `bc_best`） | 0.05 h |
| Phase 2（全量化 + INT4 + CUDA Benchmark） | 0.20 h |
| Phase 3（复用牌谱 + 2 组结构化剪枝/蒸馏） | 1.40 – 1.80 h |
| Phase 4（3 轮 400 局复式 Arena 验收） | 1.00 – 1.40 h |
| Phase 5（打包与回传） | 0.10 h |
| **合计** | **2.75 – 3.55 h** |

## 远程无人值守盯梢机制

1. 远程所有长任务统一跑在 `nohup` / `tmux` 会话中，输出定向至独立日志和 `.done` 退出码标记（SSH 闪断不影响远程训练）。
2. 本地通过定时唤醒轮询（每 3–5 分钟检查 `nvidia-smi` + 日志尾部 + 阶段状态），持续向用户播报 step / loss / KL / 进度 / GPU 利用率。
3. 每阶段完成自动校验产物与指标，达标后无缝衔接下一阶段；如遇 OOM、异常中断或掉点超预期则立即暂停并汇报。
