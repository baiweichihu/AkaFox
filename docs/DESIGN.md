# AkaFox 系统架构与训练机理设计（MapleNet）

## 1. 硬件约束与算力基线

- **训练硬件**：单卡 NVIDIA RTX 2080 Ti (11 GiB VRAM)，使用 FP16 混合精度（2080 Ti 不支持原生 BF16）。
- **设计原则**：在 RL 自博弈阶段，**决策吞吐量（games/sec）与模型容量同样决定最终棋力上限**。因此主干参数量控制在 **15M ~ 25M** 左右（略高于 Mortal v3 的 11.3M，同时远轻于通用 LLM），兼顾表达能力与高速模拟采样。

## 2. 动作空间与特征表示

### 2.1 46 维动作空间（与 `libriichi` 对齐）
- `0..33`：打出 34 种常规牌（1m..9m, 1p..9p, 1s..9s, E, S, W, N, P, F, C）
- `34..36`：打出赤五（5mr, 5pr, 5sr）
- `37`：立直（Riichi）
- `38..40`：吃（Chi：低/中/高）
- `41`：碰（Pon）
- `42`：杠（Kan：大明杠/暗杠/加杠由合法动作编码区分或由引擎映射）
- `43`：和了（Agari：荣和/自摸）
- `44`：九种九牌（Ryukyoku）
- `45`：过（Pass）

### 2.2 为什么采用 Tile-Token Transformer 混合架构
Mortal v3 使用 1D ResNet (`40 blocks × 192 ch`) 滑过 34 种牌：
1. 1D 卷积会在 `9m | 1p`、`9p | 1s`、`9s | E` 处发生跨花色边界混叠；
2. 筋牌（间隔 3）、三色同顺（间隔 9/18）等长距离关系需要堆叠极深才能交互。

本方案将局面表示整理为 **35 个 Token**（34 种牌 Token + 1 个全局场况 Token `[GLOBAL]`）：
- **花色内局部卷积（可选/轻量）**：仅在万、饼、索各自 9 张牌内部做小卷积，提取顺子/搭子/壁特征，杜绝跨花色串台；
- **结构化位置编码**：显式注入 `Suit Embedding (m/p/s/z)` + `Rank Embedding (1..9/风/三元)`；
- **Transformer Encoder（6~8 层，d_model=256 或 384，8 heads）**：$35 \times 35$ 的自注意力矩阵计算极快，使任意两张牌在单层内直接交互（筋牌、役牌、三色、他家牌河安全度）。

### 2.3 多头输出
- **Policy Head (46)**：牌相关动作直接对齐 34 个 Tile Token 输出（Tile-aligned head），全局动作从 `[GLOBAL]` 与候选聚合输出，经合法动作掩码（Legal Mask）后做 Softmax。
- **Belief Head（辅助头）**：预测三家是否听牌 `tenpai (3)` 及待牌分布 `waits (3, 34)`，用于在预训练期强迫骨干网络学习读牌与隐藏信息推断，并在 Stage 3 支持推理期搜索。
- **Value Head / Oracle Critic**：
  - Actor 侧价值估计（供局部观测或搜索使用）；
  - RL 训练期使用独立/共享的 **Oracle Critic**，额外输入模拟器中的真实对手手牌与剩余牌山，大幅降低 Advantage 估计方差。

## 3. Reward 函数设计：GRP 势能塑形 (PBRS)

直接优化终局顺位分 $\text{pt}_{\text{final}} \in \{+90, +45, 0, -135\}$ 方差过高；直接优化单局得点差会丧失顺位战略（如南四局条件战）。

1. **Global Reward Predictor (GRP)**：
   - 预训练轻量网络，输入局间状态 $s_k = (\text{场风, 局数, 本场, 供托, 亲家, 四家点数})$，预测终局 1~4 位概率分布，计算预期顺位分 $\Phi(s_k) = \mathbb{E}[\text{pt} \mid s_k]$。
2. **局间势能塑形奖励**：
   - 第 $k$ 小局结束进入 $s_{k+1}$ 时：$R_k = \Phi(s_{k+1}) - \Phi(s_k)$；
   - 半庄终局时：$R_{\text{last}} = \text{pt}_{\text{final}} - \Phi(s_{\text{last}})$。
   - **性质**：所有局间奖励累加和精确等于 $\text{pt}_{\text{final}} - \Phi(s_0)$，不引入任何策略偏差，同时为每小局提供精确、具顺位意识的稠密反馈。
3. **单局内信用分配**：不在局内手写人工启发式奖励（避免 Reward Hacking），由 **Oracle Critic + GAE($\lambda$)** 自动回传到局内每次打牌与副露决策。

## 4. 四阶段实施计划

- **Stage 0**：搭建 `libriichi` 1v3 Duplicate Arena 评测管线，验证吞吐量并建立 `mortal.onnx` 基线刻度。
- **Stage 1**：实现全量牌谱二进制/张量预处理管线，训出高精度 GRP，并在全量 46 维动作上完成 BC + Belief 多任务预训练。
- **Stage 2**：从 BC 初始化 Actor，先热身 Oracle Critic，再运行带 KL 锚定与历史对手池（Opponent Pool）的 PPO 自博弈，持续在 Arena 中追踪对 `mortal.onnx` 的顺位提升。
- **Stage 3**：在已击败 `mortal.onnx` 的纯网络基础上，加入高熵局面的 Belief-conditioned PIMC / 浅层推演，进一步拔高上限。
