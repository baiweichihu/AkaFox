# `MapleNet-v3` 纯自我对弈 Zero-Human RL 深度技术预研与算力可行性设计

> **文档状态**：P2 深度技术预研与立项评审稿（2026-12-28）  
> **对标目标**：MIT 开发者 `nanomena`（Zhiyuan Fan）用 0 人类牌谱纯强化学习训练并冲至 RiichiLab 四麻天梯 Top 2 的 **`Miai`**，以及腾讯 **`LuckyJ`**、微软 **`Suphx`**、开源 **`Mortal`** 与 JAX 全 GPU 模拟器 **`Mahjax`**。  
> **前置基线参照**：AkaFox 现有最强部署版 **`MapleNet-v2-lite`**（`6.88M` / `8.42 MB INT8`，基于 RiichiLab CC BY 4.0 牌谱蒸馏，2,400 局 OOS 综合均顺 **`2.4342`**，vs Mortal v4 S42 `2.4633` / vs Mortal v3 `2.4050`）与纯规则树 **`MapleNet-v2-tree`**（400 局 OOS vs Mortal v3 **`2.8425`**）。

---

## 执行摘要（TL;DR）

1. **我们实测挖出了制约单卡自博弈的“头号隐藏杀手”**：
   - 在本机对 `libriichi` 做微基准剖析后发现：**`encode_obs(v=4)`（1012 通道，含 Mortal v4 单人牌效精确 DP 表）单步耗时高达 `2.398 ms`（仅 `417 calls/s/核`）**，占整个模拟 CPU 时间的 **98.3%**；而纯规则推进 `step` 仅需 `0.022 ms`，`encode_oracle_obs`（217 通道）仅需 `0.004 ms`！
   - 切换至不含人工单人 DP 的 **`encode_obs(v=3)`（934 通道）** 后，单步编码骤降至 **`0.0036 ms`（`281,531 calls/s/核`）——编码提速 `666×`**！配合 `is_oracle=True` 直接在内存中回调 `invisible_obs (217, 34)`、取消 `.json.gz` 落盘与双倍模拟解析，`OneVsThree` 随机天花板立即从 `2.48 g/s` 暴涨至 **`39.66 g/s`（`2,379 g/min`，提速 `16×`）**。
   - 再修复 `OneVsThree` 仅 4 局并发导致 GPU 推理 `avg_bs = 3.35 / 10.05` 的严重饥饿（改造为 **G0 批量自博弈引擎 `BatchArena`，`bs = 256–512`**），单张 **RTX 4090D** 的 4 座位全提取自博弈+单轮异步 PPO 训练吞吐可从旧版 `rl_v2.py` 的 **`~2,700 局/小时`** 跃迁至 **`~43,000–54,000 局/小时`（`small 6.88M`）** 与 **`~150,000 局/小时`（`tiny 1.40M`）**（提升 **16×–55×**）。
2. **诚实的可行性边界（单卡 RTX 4090D 账本）**：
   - **G1（纯 0 人类数据打赢规则树 `2.84`，约天凤 2–3 段）**：需 `50万–150万` 半庄，单卡 4090D 仅需 **`~12–35 GPU·h`（约 ¥30–85）**，**高度可行**。
   - **G2（纯 0 人类数据挑战 `Mortal v3` `2.50` 线，约天凤 7–8 段）**：需 `300万–800万` 半庄，单卡 4090D 需 **`~70–185 GPU·h`（3–8 天连续算力，约 ¥170–450）**，**中度可行、需严格阶段止损**。
   - **G3（冲击 `Mortal v4 S42 ≤ 2.46` / RiichiLab Top 5 `Miai` 梯队）**：需 `1,500万–5,000万+` 半庄，单卡 4090D 需 **`350–1,200+ GPU·h`（约 ¥850–3,000+）**，**已超出单卡低预算舒适区**，更适合在 G2 证伪/证实后再考虑多卡或迁入 JAX 全 GPU 环境（如 `Mahjax` 范式）。
3. **架构破局的核心抓手**：
   - 零人类数据下不依赖人类牌谱，却依然能拥有**稠密零方差监督信号**——直接用自博弈模拟器零成本吐出的 `invisible_obs (217×34)` 监督 `MapleNet-v3` **Stage 1 读牌头（`tenpai / waits / opp_progress / opp_threat`）**，并驱动 **Baisero & Amato (2022) 无偏历史-状态 Oracle Critic** 极致压低优势估计方差；同时在 `GLOBAL` Token 注入 **4 维 Pt-Profile 条件向量**，原生复刻 `Miai A / B / C / H` 单模型多风格顺位偏好。

---

## 一、核心问题诊断：为何天真 PPO 微调打平，而 `Miai` 等纯 RL 能冲到 Top 2？

### 1.1 内部复盘：AkaFox `RL v2` 单卡 6 路线持平的四重本质

回顾 [`RL_V2_EXPERIMENT_REPORT.md`](RL_V2_EXPERIMENT_REPORT.md) 中耗资 17.5 GPU·h、跑通全部 6 条在线 RL 路线（PPO v2 / Kyoku-PPO / PretrainedOracle-PPO / `T=0.40` PPO / Dueling Soft-Q MC-RL / 4 座位零和 AWR）却在 2,400 局 OOS 上与 `bc_best`（`2.5163` vs `soup_4way 2.5225`）统计持平的根本原因：

1. **信噪比（SNR）与样本规模的硬数学约束**：
   - `bc_best` 已经吸收了约 100 万半庄（1.53 亿步）零方差高段人类监督信号，在强手分歧步上的真实期望差仅 $\Delta Q \approx 0.015$（1.5 pt），而单局 GRP 势函数差的标准差 $\sigma \approx 0.25$（25 pt）。
   - 单步信噪比仅 $\text{SNR} = \Delta Q / \sigma \approx 0.06$（即每确认 1 个标准差以上的真实梯度方向，至少需要 $\sigma^2 / \Delta Q^2 \approx 278$ 倍的有效同态样本；覆盖高维状态空间则需百万局量级）。
   - 旧版 `rl_v2.py` 每路线仅产出 `1.5万–4.6万` 玩家局（约 `0.4万–1.15万` 完整四家半庄），**规模落后临界阈值整整 2 个数量级**。
2. **吞吐被三重工程瓶颈锁死在 `~2,700 局/小时`**（本次实测精确定位）：
   - **瓶颈 A（`v4` 编码 666× 慢）**：`OBS_VERSION=4` 在 Rust 内为每一步重算 78 通道单人精确牌效 DP，耗时 `2.398 ms/step`，把 16 核 CPU 全烧在特征构造上。
   - **瓶颈 B（`OneVsThree` 极小批尺寸导致 GPU 饥饿）**：`OneVsThree` 按单个复式种子（4 局）调度，本机实测 `react_batch` 平均批大小仅 `avg_bs = 3.35`（challenger）与 `10.05`（champion）。RTX 4090D 跑 `bs=4` 的 Transformer 几乎全在等 Python/CUDA Kernel 启动，Tensor Core 利用率不足 5%。
   - **瓶颈 C（落盘 `.json.gz` + 双倍模拟重编码）**：[`src/akafox/rl_v2.py`](../src/akafox/rl_v2.py) 跑完模拟后先把全量牌谱压缩写入磁盘，再用 `GameplayLoader` 解压并**把整场半庄从头再模拟+再编码一遍**。实测 8 局解析耗时长于模拟本身（`5.91s` vs `4.60s`）。
3. **“从强 BC 往上挤 0.03”与“从零自博弈（Zero-Human）”是两类完全不同的优化问题**：
   - **强 BC 微调**处在高段局部极小值盆地边缘：任何一点梯度噪声（比如 `T=1.0` 醉酒探索破坏门清牌效、或欠拟合 Critic 造成 `+0.16` 假鸣牌偏差）都会先让棋力掉 `0.06–0.10` 顺位，必须靠强 KL 锚定锁死，反过来又限制了跳出人类局部最优的空间。
   - **纯零人类数据自博弈（Tabula Rasa）**没有人类先验枷锁，前期（随机 → 2.84 → 2.55）的真实信号 $\Delta Q$ 比微调大 **10×–30×**（例如基本牌效、听牌立直、现物弃和带来的期望差高达 `15–40 pt`，SNR 高出 1–2 个数量级），能快速爬升；但在冲过 `2.50` 以后，同样会撞上信噪比墙，**唯有靠千万局级吞吐 + 极致方差压制 + 多样化对手池才能冲到 Top 2**。

### 1.2 外部前沿体系横向拆解：`Miai` / `LuckyJ` / `Suphx` / `Mortal` / `Mahjax`

| 代表系统 | 人类数据依赖 | 核心网络与特征 | 核心算法与压方差机制 | 算力/吞吐量级与公开里程碑 | 对 `MapleNet-v3` 的直接启发 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Miai`**（`nanomena` / MIT，`miai.moe` / `Mikiri`） | **0 人类牌谱**（纯自博弈，无人工启发式规则） | 轻量高效网络（支持浏览器端 C++/TS `Mikiri` 推理） | 纯自博弈 RL；通过不同风险/顺位目标导出多策略变体：**Miai A（冲一）/ B（均衡）/ C & H（避四）** | 冲上 **RiichiLab 四麻天梯 Top 2**（开源推理端，训练集群细节未公开，估计千万局级自博弈） | ① 证实 0 人类数据可登顶四麻 AI 第一梯队；② **多 Pt-Profile 条件化**（冲一/均衡/避四）极具实战价值；③ 去除人工牌效特征也能强 |
| **`LuckyJ`**（腾讯 AI Lab，Haobo Fu 团队） | **0 人类牌谱**（纯自博弈） | 大规模深度网络 + 完美信息/隐状态表征 | 结合博弈论与深度 RL（同团队 ICLR 2022 **Actor-Critic Hedge / ACH** 将 CFR 遗憾最小化引入大规模不完全信息 Actor-Critic）+ 策略空间多样性/避四优化 | 大规模分布式自博弈；2023 年仅用 **1,321 局登顶天凤十段** | ① 非传递博弈中必须防策略循环（League / 历史池 / 正则化策略迭代）；② 避四与激进攻防切换可在纯自博弈中涌现 |
| **`Suphx`**（MSRA, arXiv:2003.13590） | 百万级天凤人类日志 SL 预训练 + RL | ResNet + 专用牌面特征 | **Global Reward Prediction (GRP)** 解决跨局信用分配；**Oracle Guiding**（先全知后特征 Dropout 退火迁移至盲眼）；推理期 **pMCPA** | **44 GPU**（4 Titan XP + 40 K80）× 2 天跑 **150 万局 RL**；天凤稳定 8.74 段（峰值十段） | ① **GRP** 是半庄跨局压方差标配；② 全信息引导（我们改用无偏 Oracle Critic + Stage-1 Oracle Belief 监督，避免 Suphx Dropout 退火时的分布断层） |
| **`Mortal`**（Equim, `libriichi`） | 百万级天凤凤凰桌 SL + 在线 RL | 40 块 ResNet + Channel Attention（v3 `934ch` / v4 `1012ch`） | Rust `libriichi` 高速模拟 + GRP + Dueling DQN (Boltzmann) → 社区演进至 PPO + CQL/KL | 单张消费级 **RTX 4090 + 多核 Ryzen** 每小时数万局自博弈；天凤十段水平 | ① 证明 Rust 模拟器 + 单张 4090 足够跑通千万级步骤；② Boltzmann 探索极难调参，**PPO + 熵调度 + 非对称 Critic** 更稳 |
| **`Mahjax`**（Nishimori et al., arXiv:2605.20577） | 支持 0 人类纯自博弈（论文验证 PPO+KL） | JAX 静态张量特征 + 预计算役种位掩码 | 全 GPU `vmap + jit` 向量化环境，零 CPU-GPU 拷贝，端到端 GPU 内自博弈 + PPO | **8×A100 达 `1M–6.3M steps/s`**（单张 A100 约 `15万–70万 steps/s`） | 若未来冲击 G3（千万～五千万局），**全 GPU 向量化环境**是跨越算力墙的终极武器；但 G0–G2 阶段用 Rust `libriichi v3` 已足够把单卡 4090D 喂饱 |

> **关键理论补正（Asymmetric Actor-Critic 无偏性）**：
> Pinto et al. (2018) 早期将全状态 $s$ 直接喂给 Critic 虽能加速收敛，但 Baisero & Amato (2022, *Unbiased Asymmetric Reinforcement Learning under Partial Observability*) 证明，若 Critic 只看隐藏状态 $s$ 而忽略智能体观测历史 $h$，策略梯度在 POMDP 中存在偏差；**必须构造历史-状态价值函数 $V^\pi(h, s)$** 才能在保持策略梯度严格无偏的前提下实现极致降方差。`libriichi` 的 `obs (934 ch)` 本身已完整编码牌河历史、副露与巡目，因此将 **`[obs, invisible_obs]`** 拼接喂给 `OracleCritic` 天然满足无偏历史-状态价值函数要求。

---

## 二、`MapleNet-v3` 目标架构设计

### 2.1 输入特征决策：放弃 `v4 (1012 ch)`，全面转向 `v3 (934 ch)`

这是一个**同时赢得“零人类启发式纯度”与“666× 工程提速”的双赢决策**：
- `libriichi v4 (1012 ch)` 比 `v3 (934 ch)` 多出的 78 个通道是人工编写的单人精确牌效 DP 估值表（计算每打的期望点数与听牌概率），单核耗时高达 **`2.398 ms/step`**。
- `libriichi v3 (934 ch)` 包含完整原始牌局状态（手牌、四家牌河、副露、宝牌指示牌、点棒、场风自风、立直状态、巡目等），单核耗时仅 **`0.0036 ms/step`**；且 `encode_oracle_obs(v=3)` 与 `v4` 完全一致（`(217, 34)`，耗时 **`0.0040 ms/step`**）。
- [`src/akafox/model_v2.py`](../src/akafox/model_v2.py) 的 `SuitAwareStemV2` 通过 `obs_channels` 参数化输入通道，切换至 `obs_channels=934` **零架构破坏**。

### 2.2 整体架构拓扑（38-Token 分层读牌 Actor + 无偏 Oracle Critic + 自举 GRP）

```mermaid
flowchart LR
    subgraph Env["G0 内存批量自博弈引擎 (libriichi v3 + Oracle)"]
        OBS["公开观测 obs (934x34)<br/>0.0036 ms/step"]
        INV["全知状态 invisible_obs (217x34)<br/>0.0040 ms/step"]
        PT["4维 Pt-Profile 条件向量<br/>(冲一 / 均衡 / 避四)"]
    end

    subgraph Actor["MapleNet-v3 Actor (部署时仅需本分支)"]
        STEM["SuitAwareStemV3<br/>38 Tokens: GLOBAL + 3 OPP + 34 TILE"]
        S1["Stage 1: 牌河与他家感知<br/>预测 tenpai/waits/progress/threat"]
        INJ["门控残差风险注入<br/>tile_risk + global_risk"]
        S2["Stage 2: 攻防姿态路由<br/>Push / Pivot / Fold"]
        S3["Stage 3: 战术决策头<br/>46 动作 Logits (含 Aka-5 残差)"]
        STEM --> S1 --> INJ --> S2 --> S3
    end

    subgraph TrainOnly["仅训练期辅助模块 (推理零开销)"]
        BEL["零方差 Oracle Belief 监督<br/>从 invisible_obs 提取精确真值"]
        CRIT["独立 Asymmetric Oracle Critic<br/>输入: obs(934)+inv(217)+Pt(4)<br/>输出: HL-Gauss 价值分布 + 局净点"]
        GRP["自举迭代 GRP (35->4)<br/>每 250k 局用自博弈半庄重训"]
    end

    OBS --> STEM
    PT --> STEM
    OBS --> CRIT
    INV --> CRIT
    PT --> CRIT
    INV --> BEL
    BEL -. "稠密零方差梯度 (Stage 1)" .-> S1
    CRIT -. "低方差非对称 GAE" .-> S3
    GRP -. "跨局势函数差 Phi(k+1)-Phi(k)" .-> CRIT
```

### 2.3 三大核心模块规格

1. **Actor：`MapleNet-v3`（38-Token 分层读牌 + Pt-Profile 条件化）**
   - 保留 `MapleNet-v2` 已在 2,400 局 OOS 验证成功的 3 阶段分层读牌主干（[`src/akafox/model_v2.py`](../src/akafox/model_v2.py)），仅做两项关键增量：
     - **Pt-Profile 风格条件注入**：在 `SuitAwareStemV2` 的 `GLOBAL` Token 上加一个线性投影 `Linear(4, d_model)`，输入归一化的 4 维顺位 pt 权重（例如训练期随机采样：标准凤凰桌 `[+0.90, +0.45, 0.00, -1.35]`、冲一位 `[+1.20, +0.30, -0.30, -1.20]`、极致避四 `[+0.80, +0.45, +0.10, -1.65]`、纯点数 `[0, 0, 0, 0]` 叠加素点权重）。推理期通过切换这 4 个浮点数即可零成本切换 **`Miai A / B / C`** 风格，且在 G2/G3 中自然构造出异构风格对手！
     - **Scale 梯队**（精确参数量来自本机实测）：
       - `MapleNet-v3-tiny`：`2+1+1` 层，`d=128`，**`1.40M`** 参数 — 用于 G1 快速冷启动验证与超参消融；
       - `MapleNet-v3-small`：`4+1+1` 层，`d=256`，**`6.88M`** 参数 — **G1/G2 主力旗舰**（部署 INT8 仅 `8.42 MB`，已在 v2 证明足以压过 Mortal v4 S42！）；
       - `MapleNet-v3-default`：`6+2+2` 层，`d=384`，**`22.33M`** 参数 — 仅 G3 大算力阶段启用。
   - **Zero-Human 的秘密武器：Stage 1 零方差自监督 Oracle Belief Loss**
     - 每次自博弈步都从 `invisible_obs` 免费提取精确 `(tenpai, waits, opp_progress, opp_threat)`（复用 [`src/akafox/features.py`](../src/akafox/features.py) 的 `extract_belief_and_threat_targets`），对 Stage 1 施加标准 BCE/MSE 监督损失（权重 `belief_coef = 0.25 → 0.15`）。
     - **为什么这彻底改变零人类 RL 的收敛曲线？** 它完全不使用任何人类数据，却让前 `4` 层 Transformer（占 `small` 参数的 65%）从第 1 步开始就接收到**无噪声、稠密、逐牌面的读牌梯度**，在几十万局内就能学会根据牌河切顺、副露、手切/摸切推断他家听牌与危险牌，而不需要苦等终局稀疏胜负信号慢慢反推！

2. **独立全信息 Asymmetric Oracle Critic（`1151 ch` + HL-Gauss 分布式价值头）**
   - **彻底独立主干**（不与 Actor 共享前层权重）：避免早期随机策略剧烈漂移时，大梯度 Value Loss 把 Actor 的读牌表征拉崩。
   - 规格匹配：
     - 配 `tiny` Actor：`4L×192` 独立 Oracle Critic（~`2.0M` 参数）；
     - 配 `small` Actor：`5L×256` 独立 Oracle Critic（~`5.8M` 参数，含 `934+217=1151` 通道 Stem + `Pt-Profile` 注入）。
   - **HL-Gauss（Histogram Loss with Gaussian targets）51-bin 分布式价值头**（Farebrother et al., ICML 2024 *Stop Regressing*）：
     - 立直麻将单局回报极端偏态（常规流局 `0`，小和 `+0.15`，亲满/跳满放铳 `-1.20`，被飞 `-2.0`）。传统 MSE 回归会被偶发役满/被飞的巨额梯度冲爆；改用 `[-2.5, +2.5]` 区间 51-bin 交叉熵分类损失（$\sigma_{\text{hl}} = 0.75 \times \text{bin\_width}$）后，梯度有界且能自然捕捉多峰风险分布，同时保留辅助头 `aux_round_score` 预测本局素点净变化（`±score/10000`）以锚定基础和牌/放铳估值。

3. **自举迭代 GRP（Self-Bootstrapped Global Reward Predictor）**
   - 严守 **0 人类数据红线**：绝不加载基于天凤人类牌谱训练的旧 `grp.pt`！
   - 复用 [`src/akafox/grp.py`](../src/akafox/grp.py) 的 35 维局间边界编码器与轻量 3 层 MLP（仅 ~30K 参数，训练耗时 <15 秒）：
     - **阶段 0（0–30 万局）**：尚无稳定半庄分布，用确定性解析顺位势函数近似（例如基于当前得分差与剩余局数的 Softmax 顺位估计 + 直接素点变化）；
     - **阶段 1+（每 25 万局）**：收集最近 10 万局自博弈半庄的局间边界状态 `(grand_kyoku, honba, kyotaku, scores)` 与真实终局顺位，离线拟合新 GRP 模型，并与上一代 GRP 输出做 `0.5 / 0.5` EMA 平滑切换，防止价值目标突变。

4. **附：零人类数据纯 RL 规则树（`MapleNet-v3-tree`）可行性**
   - 如 [`STATUS.md`](STATUS.md) T10 所述，我们评估了两条零人类数据规则树路线：
     - **路线 T-A（纯 CPU CMA-ES / OpenAI-ES 直接自博弈演化）**：`RuleTreeEngine` 仅有 47 个线性切牌权重 + 16 个策略标量 + 约 40 个树分裂阈值（总计 ~100 个连续参数）。借助 `libriichi v3` 在本机 16 核 CPU 上 `~250–350 局/秒` 的规则树自博弈速度，**¥0 GPU** 即可在 6–12 小时内跑完 500 万局黑盒演化自博弈！但受限于 [`RULE_DISTILLATION_V2_REPORT.md`](RULE_DISTILLATION_V2_REPORT.md) 证实的 16 维线性特征表达天花板，其理论上限约在 `2.75–2.85`（vs Mortal v3），适合作为 **G0.5 零成本冷启动趣味实验**。
     - **路线 T-B（G2 后神经→符号蒸馏）**：待 `MapleNet-v3-small` 在 G2 达到 `≤ 2.55` 后，复用 `scripts/rule_distill_v2.py` 将其蒸馏为 100% 零人类数据的 `MapleNet-v3-tree`（CPU 耗时仅 15 分钟），作为纯学术/开源展示资产。

---

## 三、训练算法与防崩溃机制

### 3.1 跨越“随机策略 0.1% 和率荒漠”的冷启动课程

纯随机切牌在四人立直麻将中的和牌率低于 `0.1%`，99.9% 的局以荒牌流局告终——**如果直接拿随机网络跑整场半庄终局顺位 PPO，前 10 万局几乎收不到任何有效正向和牌信号**。为严格遵守 0 人类数据前提又能快速破冰，我们设计 **两档冷启动方案（推荐方案 B）**：

| 冷启动方案 | 是否含人类数据/人工策略 | 具体机制 | 破冰耗时（达到和率 18%） |
| :--- | :--- | :--- | :--- |
| **方案 A（极端纯粹 Tabula Rasa）** | **绝对零先验**（仅保留规则允许的 `agari_guard` 能和必和） | 全程只给单局素点差 + 顺位奖惩，依赖纯探索偶然撞出和牌 | 极慢（预计需 **150万–300万局** 才能学会基本牌效，额外多烧 3–5× 算力） |
| **方案 B（推荐：纯规则数学向听 PBRS 退火课程）** | **0 人类牌谱、0 人工策略**（向听数 `shanten` 是和牌规则的纯数学图距离定义） | ① 前 `15万` 局跑 **1-Kyoku 短局**（加速回合周转 8×）+ 严格无偏势函数塑形 $r^{\text{shaping}}_t = \eta_t \cdot (\text{shanten}(s_t) - \text{shanten}(s_{t+1}))$（$\eta_0 = 0.04$）+ `agari_guard`；② 当自博弈和率突破 `15%` 后，$\eta_t$ 线性退火至 **`0.0`**（确保终态最优策略数学上完全不受塑形偏置）；③ `30万` 局起切换为 **全半庄（8 局）** 并启动自举 GRP | 极快（预计 **10万–25万局 / 2–4 GPU·h** 即可跨过 18% 和率，建立完整门清牌效） |

### 3.2 双时间尺度奖励与每局边界 GAE 重置

严格沿用并升级 `RL v2` 血泪验证出的黄金法则——**必须在每个 Kyoku（单局）边界重置 GAE 与 MC Return**，绝不把东一局的切牌动作跨局归因到南四局的发牌运气上：

1. **单局终结混合回报（Dual-Timescale Kyoku Reward）**：
   $$R_k = (1 - \beta_t) \cdot \text{clip}\!\left(\frac{\Delta \text{score}_k}{10000},\,-2.0,\,+2.0\right) + \beta_t \cdot \frac{\Phi_{\text{GRP}}(s_{k+1}) - \Phi_{\text{GRP}}(s_k)}{100}$$
   - 其中末局 $k = K-1$ 用真实终局顺位 pt 替换 $\Phi_{\text{GRP}}(s_K)$；
   - **$\beta_t$ 退火日程**：G1 前期 $\beta_t = 0.25$（高信噪比素点主导，快速习得做牌、打点、立直与防铳）；G1 后期 → G2 逐步升至 $\beta_t = 0.85 \to 1.00$（完全对齐半庄顺位与避四策略）。
2. **非对称 GAE（Unbiased History-State Advantage）**：
   - 在同一局内 $t \in [0, T_k - 1]$，用独立 Oracle Critic 计算 $\delta_t = r_t + \gamma (1 - d_t) V_\psi(h_{t+1}, s_{t+1}) - V_\psi(h_t, s_t)$（$\gamma = 0.995, \lambda = 0.95$，局末 $d_{T_k-1}=1$）。
   - **严禁做跨动作全局减均值偏置**（`RL v2` 已证实）：仅对同一局内/同批次优势做标准差缩放与 `[-4.0, +4.0]` 软截断，并持续监控 `call_adv_mean` 与 `pass_adv_mean` 确保无鸣牌系统偏差。

### 3.3 算法主体：大 Batch 单轮异步 PPO / V-trace 与熵调度

针对 `RL v2` 的小批过拟合与醉酒采样教训，制定以下硬约束：
- **大 Batch + 1–2 Epoch（高吞吐低方差）**：每轮收集 `2,048` 局 4 座位全提取轨迹（约 `120万` 有效决策步），以 `minibatch = 4,096` 执行 **`1` 轮（或最多 `2` 轮）PPO-Clip**（`clip_eps = 0.15`，`target_kl = 0.02` 早停）。若采用异步 Actor/Learner 架构（APPO），加 V-trace 重要性权重截断（$\bar{\rho}=\bar{c}=1.0$）吸收 1–2 步策略延迟。
- **拒绝 `T=1.0` 醉酒探索，改用靶向熵退火**：
  - 早期（G1 冷启动）：`ent_coef = 0.025`，强制策略充分探索立直、副露、防守分支，防止过早坍缩到“无脑全攻”或“无脑副露”；
  - 中期（G1→G2）：`ent_coef` 线性退火 `0.025 → 0.008 → 0.003`，配合 `T_rollout = 0.85 → 0.70`（或以 `50%` 座位 `T=1.0` 探索 + `50%` 座位 `T=0.55` 锐化对打），避免门清手牌因高熵随机切错一张孤张而崩毁牌效。
- **四项实时崩溃断路器（Circuit Breakers）**：
  - 每 10 万局自动检查：`call_rate > 48%`（过鸣崩塌）、`riichi_rate < 10%`（弃立直退化）、`deal_in_rate > 18%`（盲目全攻）、`critic_ev < 0.05`（Critic 失焦）。任一指标连续 2 次触发即自动回滚至上一个健康快照并降学习率 `0.5×`。

### 3.4 PFSP 历史快照池与防遗忘联赛（100% 隔离外部 AI）

四人麻将存在显著的**非传递循环**（例如：极速副露流克制慢速门清大牌流 → 铁壁防守反击流克制极速副露流 → 门清立直高打点流克制过度防守流）。若只做纯最新权重镜像自博弈，模型会在几种极端风格间来回震荡甚至遗忘基础防守。

因此采用轻量单机版 **AlphaStar PFSP 对手池**：
- **4 座位对局配比**：
  - **`50%` 最新主策略 4P 镜像自博弈**：4 个座位全部提取训练轨迹（**4× 样本效率**），保证主干对最新强度的快速演进；
  - **`35%` PFSP 历史快照池（1 vs 3 或 2 vs 2）**：每 `10万` 局存一个历史快照（容量 32 个，按对数时间间距保留早期/中期/近期代表），维护主策略对每个快照的滑动均顺 $\bar{r}_i$，按权重 $p_i \propto \max(0.05,\,\bar{r}_i - 2.0)^2$ 优先抽取**最能让当前主策略吃瘪的历史版本**；
  - **`15%` 异构 Pt-Profile 风格对手**：用当前模型（或近期快照）但强制切换为“极端冲一”或“极端避四”的 Pt-Profile 条件向量作为对手，低成本模拟 League Exploiter，迫使主策略在攻防极端环境下依然稳健。
- **零污染纪律**：训练全过程**严禁将 Mortal v3 / v4 或 MapleNet-v2 放入对手池**！Mortal v3 / v4 仅在离线评估阶段作为只读标尺使用，确保产出的 `MapleNet-v3` 是货真价实的 **100% Zero-Human / Zero-Teacher RL 模型**。

---

## 四、本机实测吞吐剖析与 AutoDL 4090D 算力/预算账本

### 4.1 本机实测数据总表（2026-12-28，16 核 CPU，内存实测、零落盘污染）

| 实测项 | 参数量 / 配置 | 实测速度 | 关键诊断指标 | 核心结论 |
| :--- | :--- | :--- | :--- | :--- |
| `MapleNetV2(tiny)` | `1,402,584` (`2+1+1×128`) | `0.164 g/s` (`9.87 g/min`) | CPU `OneVsThree` `v4` | 纯 CPU 训神经网太慢，仅限单测/冒烟 |
| `MapleNetV2(small)` | `6,875,032` (`4+1+1×256`) | `0.116 g/s` (`6.97 g/min`) | CPU `OneVsThree` `v4` | 同上 |
| `MapleNetV2(default)` | `22,325,592` (`6+2+2×384`) | `0.060 g/s` (`3.63 g/min`) | CPU `OneVsThree` `v4` | 同上 |
| `MapleNet-v2-small` INT8 ONNX | `8.42 MB` INT8 | `0.254 g/s` (`15.22 g/min`) | CPU `OneVsThree` `v4` | 推理极快，但被 `v4` 编码拖垮 |
| `OneVsThree` Random (`v4`, 无落盘) | 纯引擎上限（无神经网） | `2.48 g/s` (`148.8 g/min`) | **`avg_bs = 3.35 / 10.05`** | **致命发现 1**：`OneVsThree` 批大小极小，4090D 严重饥饿 |
| `OneVsThree` Random (`v4`, 落盘+解析) | 模拟 + `.json.gz` + `GameplayLoader` | 模拟 `1.74 g/s` + 解析 `1.35 g/s` | 解析 `1,190 steps/s/核` | **致命发现 2**：落盘与双倍模拟让总耗时直接翻倍以上 |
| `InteractiveTable` 微剖析 (`v4`) | 单步耗时分解（500 步） | `step=0.022ms`, `oracle=0.004ms`, **`obs_v4=1.666ms`** | `obs_v4` 占 **98.3%** CPU | **致命发现 3**：`v4` 单人牌效 DP 是绝对性能黑洞 |
| `encode_obs` v1 / v2 / v3 / v4 对比 | 单核 100 次调用均值 | `v1: 0.0034ms` / `v2: 0.0035ms` / **`v3: 0.0036ms`** / **`v4: 2.3983ms`** | **`v3` 比 `v4` 快 `666×`** | **破局钥匙 1**：切 `v3 (934ch)` 立即释放全部 CPU 算力 |
| `OneVsThree` Random (**`v3 + is_oracle=True`**) | 内存直出 `inv (217, 34)`，零落盘 | **`39.66 g/s` (`2,379 g/min`)** | **`37,388 steps/s`**（单进程 Rust） | **破局钥匙 2**：单机 CPU 模拟瞬间提速 **`16.0×`**，且免二次解析！ |

### 4.2 锚定 RTX 4090D 实测的端到端吞吐推算

锚定基准（来自 [`2026-12-27-maplenet-v2-gpu-request.md`](handoffs/2026-12-27-maplenet-v2-gpu-request.md) 实测）：
- **`MapleNetV2(default, 22.33M)`** 在单张 RTX 4090D 上（BF16 + `torch.compile`, `bs=256`）实测全量训练（前向+反向+优化器）= **`52.00 ms/step` = `4,923 samples/s`**，峰值显存仅 `2.11 GB`。
- 单场 4 人半庄有效非强制决策步数：据 [`RULE_DISTILLATION_V2_REPORT.md`](RULE_DISTILLATION_V2_REPORT.md) 实测 `148.4 步/座位/局` × 4 座位 ≈ **`600 有效步/满局`**（开启 `quick_eval` 跳过单选强制步；原始含强制步约 `900 步/局`）。

由此推算 **G0 引擎改造后（`v3 934ch` + 内存 RingBuffer 零落盘 + `bs=256–512` 批量推理 + 1-Epoch 异步 PPO/APPO 流水线）** 在单张 RTX 4090D（16 vCPU / 62 GB RAM）上的保守可持续吞吐：

| 模型组合（Actor + 独立 Oracle Critic） | 理论 FLOPs 比 (vs 22.3M) | 4090D 训练吞吐（Actor+Critic 联合, BF16） | 4090D 批量推理吞吐（`bs=256`） | **净端到端吞吐（1-Epoch 异步重叠）** | **每 100 万满局耗时（400 万玩家局）** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| *旧基线：`rl_v2.py` (`v4` + `OneVsThree` + 22.3M)* | `1.00×` | `~3,300 samples/s` | 被 CPU & `bs=4` 锁死 | **`~2,700 局/h`** (`10.8k` 玩家局/h) | **`~370 GPU·h`**（完全不可行） |
| **`MapleNet-v3-tiny`**（1.40M + 2.0M Critic） | `~0.10×` | `~28,000–35,000 samples/s` | `~120,000+ steps/s` | **`~140,000–170,000 局/h`** (`~600k` 玩家局/h) | **`~6–7 GPU·h`**（约 ¥15–18） |
| **`MapleNet-v3-small`**（6.88M + 5.8M Critic） | `~0.42×` | `~8,500–10,500 samples/s` | `~45,000 steps/s` | **`~43,000–54,000 局/h`** (`~190k` 玩家局/h) | **`~18.5–23 GPU·h`**（约 ¥45–58） |
| **`MapleNet-v3-default`**（22.33M + 10M Critic） | `~1.35×` | `~3,200–3,600 samples/s` | `~15,000 steps/s` | **`~16,000–19,500 局/h`** (`~70k` 玩家局/h) | **`~51–63 GPU·h`**（约 ¥125–160） |

> **关键系统工程结论**：在 `G0` 改造后，对于 **`MapleNet-v3-small`（6.88M）**，16 核 CPU 跑 `v3` 环境可输出 `15万–25万 steps/s`，**完全喂饱**单张 4090D 的 `~10,000 samples/s` 训练上限（训练端而非模拟端成为主瓶颈，GPU 利用率将从旧版的 `<15%` 飙升至 `>85%`！）。这意味着 **G1/G2 阶段无需重写 JAX 模拟器**，基于我们现有 Rust `libriichi` 做轻量 `BatchArena` 即可榨干单张 4090D！

### 4.3 分阶段里程碑路线图、算力账本与硬止损 Go/No-Go 门禁

> 费用按 AutoDL 华西/华北 RTX 4090D 市场均价 **¥2.4 / GPU·h** 估算；所有评测均采用 **1,200 局严格同种子 OOS（`seed_start=40000`）**，严禁拿 400 局快筛拍板。

| 阶段 | 目标与交付物 | 推荐模型规模 | 自博弈局数（满局 / 玩家局） | 预计 GPU 耗时 | 预计 AutoDL 费用 | **硬止损 & Go/No-Go 晋升门禁** |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| **G0**（前置基建，CPU） | 编写 `BatchSelfPlayEnv`（基于 `libriichi v3` + 内存 `is_oracle=True` + 共享内存 RingBuffer + 异步批推理 `bs=256`）+ `MapleNetV3` 与 HL-Gauss Critic + CPU 冒烟测试；*可选 G0.5：纯 CPU CMA-ES 规则树实验* | 引擎与代码框架 | 本地冒烟 1,000 局 | **`0 GPU·h`**（仅 10 分钟 4090D 吞吐验机） | **¥0–5** | **Go 门槛**：4090D 验机实测 `small` 净吞吐 **`≥ 35,000 局/h`**、显存 `< 12 GB`、内存 `< 40 GB`、无泄漏且支持 `--resume`。不达标绝不进 G1！ |
| **G1**（零人类冷启动验证） | 从零自博弈跨越冷启动荒漠，证明 0 人类数据模型**显著打赢纯规则树 `MapleNet-v2-tree` (`2.84`)** | `tiny (1.40M)` 先探路 → `small (6.88M)` 主跑 | `50万–150万` 满局（`200万–600万` 玩家局） | **`15–35 GPU·h`**（含 2 次 1200g OOS） | **¥36–85** | **Go 门槛**：1200g OOS vs Mortal v3 **`≤ 2.75`**（稳赢规则树 `2.84`），和率 `≥ 19%`，放铳 `≤ 13.5%`，Stage-1 `tp_bce ≤ 0.17`。<br>**硬止损**：100 万局仍 `> 2.82` 或触发 3 次崩溃断路器即停机复盘。 |
| **G2**（单卡旗舰挑战） | 启动自举 GRP + PFSP 32 快照池 + 多 Pt-Profile 联训，挑战 **`Mortal v3` 持平线**（约天凤 7–8 段）并可导出 `8.4 MB INT8` 部署版 | **`small (6.88M)`**（与 `v2-lite` 同体积！） | 累计 `300万–800万` 满局（`1,200万–3,200万` 玩家局） | **`70–175 GPU·h`**（分 3–5 个 24–36h 波次，每波次存盘回传） | **¥170–420** | **Go 门槛**：1200g OOS vs Mortal v3 **`≤ 2.52`**（逼近/打平 Mortal v3），Belief `tp_bce ≤ 0.15`。<br>**硬止损**：每推进 100 万局（~20h）必做一次 1200g OOS，若连续 **200 万局均顺净改善 `< 0.015`**，立即止损收官。 |
| **G3**（远期冲榜探索） | 冲击 **`Mortal v4 S42 (≤ 2.46)` / RiichiLab Top 5 (`Miai` 梯队)**：扩至 `default (22.3M)` 或 `small` + 推理期轻搜索（pMCPA）+ 多卡/JAX 引擎 | `small (6.88M)` 深度精修 或 `default (22.3M)` | 累计 `1,500万–5,000万+` 满局 | **`350–1,200+ GPU·h`**（建议 4×–8× 卡或迁 `Mahjax`） | **¥850–3,000+** | **独立再立项**：绝不在 G2 未达标前预支 G3 预算；须基于 G2 边际斜率决定是否引入多卡或 JAX 模拟器。 |

> **G0 引擎改造具体实现路径（最低风险、最快落地）**：
> 我们甚至无需一开始就改写 `libriichi` Rust 源码！在 G0 第一版中，可直接用 Python `multiprocessing` 起 `12` 个轻量 Worker 进程，每个进程维护 `N=32` 个 `libriichi.arena.InteractiveTable` 实例（使用 `encode_obs(v=3)` + `encode_oracle_obs(v=3)`），通过共享内存（`/dev/shm` 或 `torch.multiprocessing` Shared Tensor）把 `12 × 32 = 384` 张桌子的待决策步汇聚到主进程 GPU 做 **`bs=256–384` 单次超大批前向推理**，并同步把 `(obs_u8/f16, inv_f16, mask, action, logp, kyoku_id, score_delta)` 写入内存 RingBuffer。
> - 性能核验：单核 `InteractiveTable + v3 + oracle` = `0.030 ms/step` → 12 核理论 `~400,000 steps/s`，即使考虑 Python 胶水与序列化开销打 3 折，仍达 **`~120,000 steps/s`**，已经比单张 4090D 的 `small` 训练速度（`~10,000 samples/s`）高出整整一个数量级！
> - **唯一内存注意项**：`obs (934×34)` + `inv (217×34)` 若存 `float16` 占 `78 KB/步`，`120 万` 步全量常驻内存需 `93 GB`（会撑爆 62 GB RAM）！解决方案极其简单：**`libriichi` 观测中 95%+ 通道为二值 `{0, 1}` 或小整数，用 `uint8` / 半字节压缩存储（或每轮 rollout 控制在 `30万` 步 = `500` 局 = `23 GB` `float16` / `11.5 GB` `uint8` 量化存储，配合梯度累积 `4×` 实现等效 `120 万` 步超大 Batch）**，峰值 RAM 稳压在 **`< 28 GB`**！

---

## 五、坦诚的风险评估与给用户的拍板选项

### 5.1 五大硬核风险（不粉饰、直面现实）

1. **投入产出比（ROI）现实**：我们手里已经拥有通过 2,400 局 OOS 门禁的 **`MapleNet-v2-lite`（8.42 MB INT8，综合均顺 `2.4342`，已压过 Mortal v4 S42 且 100% CC BY 4.0 合规）**。`MapleNet-v3` 纯零人类 RL 在 G2（花 ~¥200–450）的预期上限是**追平 `Mortal v3`（`2.50`）**，短期内**大概率打不过我们自己的 `MapleNet-v2-lite` (`2.4342`)**。它的核心价值在于：**科研突破性、脱离任何牌谱数据源的独立自主性、以及向 `Miai` 范式迈出的工程门票**，而非立刻替换线上最强模型。
2. **冷启动局部最优陷阱**：四人麻将在纯自博弈早期极易锁定在“极速低打点副露流”（俗称“断幺九速和内卷”）或“全员铁缩弃和流”，导致牌局进入奇异纳什均衡——自博弈内斗胜率高，但一拿去打 Mortal v3 立刻惨败（顺位 `2.9+`）。缓解手段是 **G1 起就引入高熵退火 + 多 Pt-Profile + 定期 OOS 诊断**，但依然存在 20–30% 的调参试错成本。
3. **`v3` 去除单人牌效 DP 后的收敛代价**：虽然 `v3` 让速度暴涨 `666×`，但网络必须靠自己学会算向听与有效进张（`ukeire`）。好在 `MapleNet` 的 `SuitAwareStem`（按万/筒/索分花色 `Conv1d(k=3)`）天然带有顺子/搭子归纳偏置，配合 G1 退火向听 PBRS 课程可把额外步数控制在 `20–30%` 以内。
4. **自举 GRP 的非平稳漂移风险**：当自博弈从“菜鸟互啄（满局点差大、放铳高）”进化到“中段攻防（流局多、点差紧凑）”时，旧 GRP 的顺位概率映射会失真，若刷新过于频繁又会引发 Critic 目标震荡。因此必须采用 **低频（每 25 万局）+ 50% EMA 平滑**。
5. **超长训练波次的运维与现金流风险**：G2 预计需要 `70–175 GPU·h`（不能靠一次 8 小时通宵跑完，需要分 3–5 个波次断点续训，每次开机自动 `--resume`、每 25 万局自动回传本地并验机）。任何一次忘记关机或未设硬止损，都可能造成额外算力浪费。

### 5.2 给用户的三个清晰拍板选项

请用户结合项目阶段目标（**立刻用 `v0.2.0` 冲榜出片** vs **立项硬核零人类 RL 科研旗舰**）拍板其一：

- **选项 A（推荐 · 务实阶梯式验证，总预算封顶 ¥90）**：
  1. 先完成 `v0.2.0` 既定的 RiichiLab 冲榜与展示视频（T8/T9，零 GPU 成本）；
  2. 在本机 CPU 推进 **G0（`BatchSelfPlayEnv v3` 引擎 + 零落盘内存管线 + 可选 G0.5 纯 CPU CMA-ES 规则树）**；
  3. 仅申请 **1 次 ¥40–85 的 4090D 小预算跑 G1**（`MapleNet-v3-small`，50万–150万局），以 **“0 人类数据、纯自博弈打赢纯规则树 `2.84` 并跑出清晰收敛斜率”** 作为硬验收点；拿到真实收敛曲线与实测吞吐后，再二次拍板是否追加 ¥200–400 冲 G2。
- **选项 B（硬核科研旗舰直推，总预算封顶 ¥500）**：
  - 立刻启动 `MapleNet-v3` 专项 Track，一口气规划 **G0 → G1 → G2**（单卡 4090D 分波次冲 300万–800万局），目标是交付开源社区极为稀缺的 **“单张消费级 GPU、100% Zero-Human、8.4 MB 可网页运行的 `Mortal v3` 级四麻 AI”**（并产出完整技术论文/长文报告与零人类蒸馏规则树 `MapleNet-v3-tree`）。
- **选项 C（极致省钱 · 暂缓 Zero-Human 全训）**：
  - 保留本设计文档作为远期蓝图；当前把精力集中在投入产出比最高的两条低成本路线：① 基于现成 `MapleNet-v2-lite (2.4342)` 探索 **推理期轻搜索（1-ply Belief 蒙特卡洛风险模拟）** 冲刺 `2.38`（零训练成本、高确定性）；② 在本机 CPU 仅做 **G0.5 纯零人类 CMA-ES 规则树实验（¥0 GPU）** 作为趣味验证。
