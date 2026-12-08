# AkaFox 2080 Ti 集群训练指南

针对单卡 **NVIDIA RTX 2080 Ti (11 GiB VRAM)**、2 核 CPU、宿主机约 7 GiB RAM 与算力节点可能被抢占/回收的场景优化。

## 关键工程适配点

1. **严格使用 FP16 混合精度（`--amp`）**：2080 Ti (Turing) 不支持原生 BF16，`train_bc.py` 与 `train_ppo.py` 的 `--amp` 均显式锁定为 `torch.float16` + `GradScaler`。
2. **全量 212 万局不炸盘**：不把 212 万局预解压成几十 TB 的张量文件，而是：
   - 用 `scripts/extract_dataset.py --grp-only` 从全量 parquet 抽取 `grp_train.npz` / `grp_val.npz`（仅几百 MB，几分钟完成）；
   - 用 `scripts/extract_dataset.py --limit-games 3000` 抽一小份固定 `val` 分片（用于快速一致评测）；
   - `train_bc.py` 传入 `--parquet-dir` 启动 **`ParquetStreamingDataset`**，通过 `libriichi` Rust 多线程边解包边训，主机内存占用 < 1 GiB。
3. **断点续训防节点回收**：`train_grp.py`、`train_bc.py`、`train_ppo.py` 均支持 `--resume`，保存完整优化器 / Scaler / RNG / Opponent Pool 状态，节点重启后直接重跑同一脚本即可无痛接续。
4. **复用现有集群资产**：可直接使用 `/homes/lliel/jev/bin/python`（已含 CUDA PyTorch、`libriichi`、`onnxruntime`）及 `/homes/lliel/hf` 下的 `mortal.onnx` 缓存。
5. **同一时刻只跑一个加载模型的进程**：计算节点仅 2 核，避免多进程并发抢 CPU/RAM。

## 运行流程

```bash
# 1. 初始化依赖与拉取全量天凤牌谱（优先复用 /homes/lliel/jev 与 /homes/lliel/hf）
bash scripts/cluster/setup_cluster.sh /homes/lliel/akafox

# 2. 一键顺序执行：GRP -> MapleNet BC+Belief 预训练 -> PPO+Oracle Critic 自博弈 + 定期 Arena 打榜
bash scripts/cluster/run_pipeline.sh /homes/lliel/akafox
```
