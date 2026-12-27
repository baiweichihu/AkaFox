# RiichiLab (`riichi.dev`) 接入与牌谱说明

## 1. 高质量公开牌谱来源

- **下载地址**：https://riichi.dev/games/downloads
- **说明**：RiichiLab 公开提供天梯对局牌谱下载，主要来自开源 Top 麻将 AI（如 Miai、Epsilon-Prism、Mortal 系列等）的真实对战数据，质量极高。
- **用途**：后续可用于监督学习（BC）、策略对比分析与规则蒸馏。
- **合规提醒**：下载和使用前须遵守 RiichiLab 对应的数据许可与署名条款（公开牌谱通常为 CC BY 4.0，发布衍生数据集/模型或对外展示时按要求标注来源，且勿将下载的原始牌谱提交至仓库）。

## 2. AkaFox Bot 注册信息

- **平台**：https://riichi.dev/
- **WebSocket 入口**：`wss://game.riichi.dev/ws/ranked`（以官方文档为准）
- **Bot 名称**：`MapleNet-v0.1.0-lite`（对外展示名；网页端注册名可同步更新）
- **Bot ID**：`764eb9a7-202c-4396-a4c2-1895b50adf42`
- **令牌（Token）**：**严禁写入 Git 跟踪的文档或代码。** 本地已保存在已被 `.gitignore` 忽略的文件 `.env.riichilab` 中：
  - `RIICHILAB_BOT_NAME`
  - `RIICHILAB_BOT_ID`
  - `RIICHILAB_BOT_TOKEN`
  - 如该令牌曾出现在公开聊天/日志中，建议在天梯上线后或必要时到平台后台轮换。

## 3. 模型选型建议（全量 FP32 vs 蒸馏 INT8）

| 模型 | 路径 | 体积 | CPU 推理 | 备注 |
| --- | --- | --- | --- | --- |
| 全量 FP32 (`bc_best`) | `runs/bc_maplenet_full_4090/bc_best_actor.pt` | 83.93 MB (20.97M) | 较慢 | 满血基准，2400 局 OOS vs Mortal v3/v4 平均顺位 `2.5163` |
| 蒸馏 INT8 (`candB_6L_256_int8`) | `assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx` | 8.90 MB (`6L×256`) | ~2.1–2.8 ms | 部署主力候选，400 局 vs Mortal v4 S42 = `2.4750 ± 0.0854`（`+2.48 pt`） |

- **建议**：
  - 先用 **蒸馏 INT8 (`MapleNet-v0.1.0-lite` / `candB_6L_256_int8.onnx`)** 跑通协议、通过 Bot Validation 并挂机攒初始对局数：CPU 占用极低、响应极快（不容易因超时判负），且本身就是后续对外发布的部署版本。
  - 若想测“满血天花板”，可以在另一轮（或另起一个版本标签）挂 **全量 FP32 (`bc_best_actor.pt`)**，或干脆跑满血 FP32 的 **ONNX 导出**版本以提高 CPU 速度，避免 PyTorch CPU 推理偶发超时。

## 4. 接入与验证状态（2026-12-27）

- **接入脚本**：`scripts/riichilab_bot.py`（封装 `MapleNetOnnxEngine` / `MapleNetEngine` + `libriichi.mjai.Bot`）
  - 自动从环境变量 `RIICHILAB_BOT_TOKEN` 或本地 `.env.riichilab` 读取令牌。
  - 发送前剥离 `libriichi` 内部 `meta` 字段（不向线上泄露 Q 值与掩码遥测）。
  - 所有对局事件与决策自动落盘至 `runs/riichilab/games/game_*.jsonl`（已被 `.gitignore` 忽略）。
- **Bot Validation（`wss://game.riichi.dev/ws/validate`）**：
  - 结果：**一次通过**（`{"passed": true, "type": "validation_result"}`），零违规、零超时、全程 `bank_consumed_ms: 0`。
  - 性能：161 次决策，CPU 平均 `10.60 ms`、最大 `77.05 ms`，含网络 RTT 单步约 `130 ms`。
  - 终局分数：`[86000, -4700, 1600, 17100]`。
- **Ranked 排位（`wss://game.riichi.dev/ws/ranked`）**：
  - 已启动本地挂机进程，成功匹配进入首场对局并持续收到 `status: "accepted"` / `bank_consumed_ms: 0`（单步含网络约 `140–170 ms`）。

### 常用命令

```powershell
# 本地干跑自检（无需联网）
$env:PYTHONPATH="src"; D:\Miniconda\Miniconda\envs\a1\python.exe scripts/riichilab_bot.py --dry-run

# 认证赛（首次激活 Bot）
$env:PYTHONPATH="src"; D:\Miniconda\Miniconda\envs\a1\python.exe scripts/riichilab_bot.py --mode validate --dump-protocol

# 正式天梯挂机（默认使用 8.90 MB 蒸馏 INT8）
$env:PYTHONPATH="src"; D:\Miniconda\Miniconda\envs\a1\python.exe scripts/riichilab_bot.py --mode ranked

# 切换满血 FP32 模型
$env:PYTHONPATH="src"; D:\Miniconda\Miniconda\envs\a1\python.exe scripts/riichilab_bot.py --mode ranked --model runs/bc_maplenet_full_4090/bc_best_actor.pt
```
