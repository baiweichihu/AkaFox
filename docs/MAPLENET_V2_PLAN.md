# MapleNet v2 架构、数据加权与训练方案

> **版本目标**：直接跃迁至 **MapleNet v2** 分层读牌决策架构，基于 RiichiLab (`riichi.dev`) CC BY 4.0 高质量 Top AI 对局数据训练，冲击 **RiichiLab 四麻天梯榜一**，并同步作为 AkaFox Playground 下一代底座模型。  
> **数据署名与合规**：使用 `2026-12-13`（UTC）及之后的 RiichiLab 排位牌谱，遵循 **CC BY 4.0** 协议（公开发布模型、报告或衍生数据时须署名 `RiichiLab (riichi.dev)` 并附协议链接）；`2026-12-12` 及之前的归档仅限个人非商用研究，**不用于公开发布的权重**。

---

## 一、核心目标（Goals & 量化验收标准）

| 里程碑 | 目标定义 | 量化验收标准 |
|---|---|---|
| **G1 · 数据与权重管线** | 下载并解析 RiichiLab CC BY 4.0 四麻牌谱，关联全量天梯 Rating，构建带 `sample_weight` 与 Stage-1 威胁标签的分片数据 | 解析失败率 `< 0.5%`；仅保留无掉线/无罚分的强 Bot 动作；保留全量四家暗牌用于读牌监督 |
| **G2 · MapleNet v2 架构实现** | 实现 `38-token` 三段式分层架构（他家手牌/危险度感知 → 攻防态势软门控 → 三通路出牌决策）并完全兼容现有引擎/ONNX 推理接口 | 单测、前向/反向、checkpoint 读写、`MapleNetEngine` 推理全通过，且 v1 回归零破坏 |
| **G3 · 规则树分歧难例聚焦（★核心重点）** | 在规则树蒸馏产物（`runs/rule_distill/rule_tree_v1.json`）就绪后，对全量训练/验证集标注“与规则树不一致的决策步”，重点加权训练并独立追踪难例指标 | 验证集独立汇报 `val_acc_hard`（规则树分歧步 / 防守步 / 鸣牌步 / 立直步），显著压低关键攻防失误 |
| **G4 · 满血版 OOS 终验** | 单卡 RTX 4090 / 4090D 训练满血 `MapleNetV2`（~22M 参数），经受严格 OOS 双基准检验 | **≥1200 局同种子 OOS 双基准**（vs `Mortal v4 S42` + `Mortal v3`）综合平均顺位 **≤ 2.40**（基线 `bc_best` 为 `2.5163`），Belief 精度显著优于 v1（`tp_bce < 0.1401`, `wt_bce < 0.5594`） |
| **G5 · 轻量化部署与天梯冲榜** | 复用蒸馏量化管线导出 ~9 MB 轻量 INT8 ONNX，部署至 RiichiLab 天梯与 AkaFox Playground（含网页纯前端 WASM 版） | RiichiLab 四麻天梯稳定进入 **Top 5** 并向 **#1（Rating > 2044）** 发起冲击 |

---

## 二、RiichiLab 样本包实测画像（`2026-12-26` 基准）

对 `2026-12-26.zip`（93.9 MB）与全量天梯 API（620 个 Bot）完成实测：

- **数据规模**：
  - 仅 `2026-12-13` ~ `2026-12-26`（14 天 CC BY 4.0）就有 **182,191 局四麻**（日均 ~1.3 万局，压缩总计 **1.22 GB**，且每天持续增长 ~1.4 万局）。
  - 单日 `2026-12-26` 含 `14,348` 局四麻 = `57,244` 个无掉线/无罚分玩家局，`unlisted=0`（100% 匹配天梯 Bot ID）。
- **四家暗牌与 `libriichi` 兼容性**：
  - 抽检 25 局四麻，`libriichi.dataset.GameplayLoader(4, oracle=True)` **25/25 零失败**；
  - 日志完整包含四家配牌 `tehais` 与全部 `tsumo`，单局 4 家合计均值 **621.6 个决策步**，`invisible_obs (217, 34)` 原生可用。
- **实力分层参考**（天梯实测锚点：`Mortal 4.1b` = `#39 / R=1921`，`Epsilon-Prism u4` = `#46 / R=1914`，`Miai B` = `#4 / R=1986`）：
  - `Rating ≥ 1950`：1,693 玩家局/天（3.0%，含 `ハク` R=1983、`瀧山隆成` R=1970、`YomiYori` R=1966、`Mushin` R=1965 等）
  - `Rating 1900–1949`：12,699 玩家局/天（22.2%，含 `mayumi`、`RIN3`、`Teru4p`、`pxr_7M_latest`、`Aurora`、`Shesha` 等）
  - `Rating 1850–1899`：10,314 玩家局/天（18.0%）
  - **14 天 CC BY 4.0 累计**：仅 `R ≥ 1900` 就有约 **18–20 万玩家局 / ~2,800 万决策步**；放宽至 `R ≥ 1880` 可达 **~3,800 万高质量 AI 决策步**。

---

## 三、按 Bot 排名的单家视角平滑加权策略

1. **只按单家（seat）加权，不按整局一刀切**：
   - 过滤掉 `is_disconnected == true` 或 `is_penalized == true` 的座位。
   - 过滤掉天梯 `total_games < 50` 的新号/临时波动号（避免低样本虚高 Rating 污染权重）。
   - 低于 `min_rating`（默认 `1880`）的座位 `policy_weight = 0.0`（不学其动作）；但当同桌有高分 Bot 时，低分座位的真实暗牌仍天然参与高分座位的 Stage-1 读牌标签。
2. **平滑单调 Rating 权重函数**（集成多强引擎优势，避免过拟合单一 Bot）：
   $$w_{\text{bot}}(R) = \operatorname{clip}\!\left(\exp\!\left(\frac{R - R_0}{\tau}\right),\; w_{\min},\; w_{\max}\right)$$
   - 默认锚点：$R_0 = 1920$（约 `Mortal 4.1b` 水平），$\tau = 35.0$，$w_{\min} = 0.25$，$w_{\max} = 3.0$：
     - `R = 1880` → `0.32`
     - `R = 1900` → `0.56`
     - `R = 1920` → `1.00`
     - `R = 1950` → `2.36`
     - `R ≥ 1960` → `3.00`（平滑封顶，防止样本集中于极少数高活跃 Bot）
   - 额外保留 **名次轻度修正可选开关**（默认关闭，优先信任长期 Rating 而非单局运气）。

---

## 四、★ 重点专题：规则树完成后的“分歧决策步”聚焦机制

> **核心洞察**：日麻对局中约 **75%–85%** 的决策属于确定性极高的常规牌效步（切孤张客风/边张、明显牌效进张、必和牌等），所有强 AI 与简单规则树几乎完全一致；真正拉开天梯差距的是剩下 **15%–25%** 的**高杠杆决策步**——尤其是：
> 1. **攻防切换**（敌家立直或高打点副露时，何时全攻、何时兜牌、何时彻底弃和）；
> 2. **防守选张方法**（现物耗尽时在筋牌、壁牌、生张字牌、低打点早外之间的精细权衡，以及保留后续安牌）；
> 3. **高阶鸣牌与默听/立直判断**（早巡加速 vs 打点损失、防放铳提前立直/默听诱导）。

### 落地流程（已无缝对接 `akafox.rule_tree.RuleTreeEngine`）

1. **规则树产物接口**：平行任务已产出的 `runs/rule_distill/rule_tree_r2.json`（及后续迭代版本），由 `akafox.rule_tree.RuleTreeEngine` 直接基于 `obs (1012, 34)` + `mask (46,)` 零重放开销评估。
2. **抽取期与离线双模式分歧标注**：
   - 抽取期直接传 `--rule-tree runs/rule_distill/rule_tree_r2.json`，自动在分片中写入精确 `rule_disagree.npy`；
   - 后续规则树继续升级（如 `r3` / `v3`）时，无需重新抽取 `obs.npy`，运行 `scripts/score_rule_disagreement.py` 即可秒级覆写分片中的 `rule_disagree.npy` 并输出弃牌/非弃牌分歧率报告；
   - 当 `a_rule != a_expert`（且合法动作数 `> 1`）时，标记 `rule_disagree = 1`。
3. **训练期难例加权（Hard-Step Upweighting）**：
   $$w_{\text{total}} = w_{\text{bot}}(R) \times \bigl(1 + \beta_{\text{rule}} \cdot \mathbb{I}[\text{rule\_disagree}]\bigr) \times \bigl(1 + \beta_{\text{crit}} \cdot \mathbb{I}[\text{critical\_defense}]\bigr)$$
   - 推荐默认：$\beta_{\text{rule}} = 1.0$（即规则树分歧步权重 **`2.0×`**，可在 `1.5× ~ 2.5×` 间调参），$\beta_{\text{crit}} = 0.5$（攻防高危步额外 `1.5×`）。
   - 同时在训练日志和验证评估中**拆分统计**以下子集精度，避免总准确率掩盖防守短板：
     - `val_acc_routine`（规则树一致的常规牌效步）
     - `val_acc_hard`（**规则树分歧步 — 核心北极星指标**）
     - `val_acc_defense`（至少一家听牌/高威胁时的防守与攻防权衡步）
     - `val_acc_non_disc`（立直 / 吃碰杠 / 过牌决策）
4. **二阶段微调 / 难例精修（Hard-Example Polish）**：
   - 在 v2 主干收敛后，可用更低学习率（`lr = 3e-5`）对高权重分歧步与防守步做短程退火精修（保留一定比例常规步防遗忘），进一步打磨攻防与兜牌细节。

---

## 五、MapleNet v2 分层架构设计（`src/akafox/model_v2.py`）

彻底解决 v1（`src/akafox/model.py`）的两大瓶颈：
1. v1 仅有 `35 tokens (1 GLOBAL + 34 TILE)`，3 个对手没有独立 Token 参与注意力交互；
2. v1 的 `Belief Head` 与 `Policy Head` 在最后一层**并行分叉**，出牌头无法显式看到每张牌的点铳风险与对手手牌强弱。

### 三段式分层结构（端到端可微 + 中间层深监督）

```text
obs: (B, 1012, 34)
   │
   ▼ SuitAwareStemV2 (35 → 38 tokens)
   [GLOBAL (1)] + [OPP_0 下家, OPP_1 对家, OPP_2 上家 (3)] + [34 TILE tokens]
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 1 · 场况理解与他家手牌感知层 (L1–L6, 6 Transformer Blocks)          │
│                                                                         │
│ 显式中间读牌头（从真实暗牌 invisible_obs 直接无噪声监督）：                  │
│   1. tenpai_logits : (B, 3)      三家是否听牌 P(tenpai_o)                │
│   2. waits_logits  : (B, 3, 34)  三家对 34 张牌的待牌/点铳概率            │
│   3. opp_progress  : (B, 3)      三家手牌进度 1 - shanten/6 ∈ [0, 1]     │
│   4. opp_threat    : (B, 3)      ★三家“手牌好不好/打点威胁度” ∈ [0, 1]   │
│      (由真实暗牌的向听进度 + 听牌 + 赤宝数量 + 非振听状态综合定义)          │
│                                                                         │
│ 显式风险汇总与门控残差回注（Belief → Policy 的显式信息通道）：              │
│   • 每张牌 6 维显式风险特征 [三家各自放铳概率(3), 任意放铳概率(1),          │
│     期望威胁加权放铳(1), 最大单家待牌概率(1)] → 注入 34 个 Tile Token      │
│   • 11 维全局对手态势 [p_tenpai(3), opp_progress(3), opp_threat(3),       │
│     max_threat(1), sum_tenpai(1)] → 注入 GLOBAL Token                    │
│   • 每家 4 维自身态势 → 注入对应 OPP Token                                │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2 · 攻防态势层 (L7–L8, 2 Transformer Blocks)                       │
│                                                                         │
│ Stance Head（软态势瓶颈，而非脆弱的硬 if/else）：                           │
│   • 输出 stance_logits / stance_probs : (B, 3) = [进攻 Push, 兜牌 Pivot,  │
│     弃和 Fold]                                                           │
│   • 态势向量回注 GLOBAL Token，供顶层与全局动作头参考                       │
│   • 训练期附加轻权重结构化辅助监督（当敌家听牌/高威胁时，根据专家是否切安   │
│     全牌/低险牌/鸣牌/立直构造软引导标签，避免模式坍塌，保留端到端自由度）     │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3 · 精决策出牌层 (L9–L10, 2 Transformer Blocks + 三通路融合头)       │
│                                                                         │
│ • Discard Head（由 Stage 2 的 stance_probs 软门控混合 3 条专精通路）：      │
│     logits_discard = w_push · f_offense(h_t, h_g)                        │
│                    + w_pivot · f_pivot(h_t, h_g, risk_t)                 │
│                    + w_fold · f_defense(h_t, h_g, risk_t)                │
│ • Aka-5 残差头 (34..36)                                                  │
│ • 全局非弃牌头 (37..45: 立直/吃/碰/杠/和/流局/过，显式拼接 stance + threat) │
│ • 局部价值头 value_head (B,)                                              │
└─────────────────────────────────────────────────────────────────────────┘
```

### 规格与兼容性
- **默认满血预设（`default`）**：`d_model=384, n_heads=8, d_ff=1536, layers=(6, 2, 2)=10`，参数量约 **22M**（与 v1 20.97M 相当，单卡 4090/4090D 训练效率几乎一致）。
- **轻量部署预设（`small`）**：`d_model=256, n_heads=8, d_ff=1024, layers=(4, 1, 1)=6`，参数量约 **6.5M**，蒸馏量化成 INT8 后依然控制在 **~9 MB**，可直接无缝接入浏览器 WASM 版和 RiichiLab CPU 挂机！
- **Checkpoint 与引擎兼容**：checkpoint 写入 `"arch": "maplenet_v2"`，`load_maplenet_checkpoint()` 自动分派 `MapleNet`（v1）与 `MapleNetV2`（v2），`forward()` 输出完全超集兼容 v1（`logits / tenpai_logits / waits_logits / value`，并额外提供 `opp_progress / opp_threat / stance_logits / stance_probs`）。

---

## 六、训练与上卡执行计划（RTX 4090 / 4090D）

### 本地 CPU 准备阶段（已完成/可立即跑）
1. 拉取全部 14 天 CC BY 4.0 归档（~1.22 GB，约 3 分钟）与最新天梯 Rating：
   ```powershell
   python scripts/fetch_riichilab_logs.py --out-dir data/riichilab_raw --proxy http://127.0.0.1:7890
   ```
2. 多进程抽取带 `sample_weight`、`opp_progress`、`opp_threat`、`critical_mask` 的分片（支持增量接入 `--rule-tree runs/rule_distill/rule_tree_v1.json`）：
   ```powershell
   $env:PYTHONPATH="src"
   python scripts/extract_riichilab_dataset.py `
     --raw-dir data/riichilab_raw `
     --leaderboard data/riichilab_raw/leaderboard_full.json `
     --out-dir data/riichilab_v2_shards `
     --min-rating 1880 --min-games 50 --val-ratio 0.03 --workers 8
   ```
   *(若本地磁盘有限，也可只把 `data/riichilab_raw/*.zip` 1.22 GB 直接传上 4090 云机，在云机多核 CPU 上 15 分钟抽完分片，省上传带宽！)*

### GPU 训练阶段（单卡 RTX 4090 / 4090D，预计总计 ~6–10 GPU·h）
1. **Stage A（主训，~100k–150k steps，batch 256，AMP FP16 + `torch.compile`）**：
   - 使用 `scripts/train_bc_v2.py` 在 RiichiLab CC BY 4.0 高权数据集上端到端训练 `MapleNetV2`；
   - 可选叠加 `--teacher-ckpt runs/bc_maplenet_full_4090/bc_best_actor.pt --teacher-kl 0.05`：在冷门局面借 `bc_best` 的百万局先验防止过拟合，同时在强 Bot 高置信步完全跟随 Top AI！
2. **Stage B（规则树分歧步精修，待 `rule_tree_v1.json` 完成后）**：
   - 用 `scripts/score_rule_disagreement.py` 标注全部分片的 `rule_disagree.npy`，再以 `--rule-disagree-boost 2.0 --lr 5e-5` 做短程精修，并对照 `val_acc_hard` / `val_acc_defense` 确认净增益。
3. **Stage C（严格 OOS 终验）**：
   - `1200 局 vs Mortal v4 S42` + `1200 局 vs Mortal v3`（同种子 `seed_start=40000, seed_key=20261227`）+ `eval_belief.py` 验证 Stage-1 读牌精度。
4. **Stage D（蒸馏导出 & 冲榜）**：
   - 蒸馏至 `MapleNetV2 (small: 4+1+1 层, d=256)` → INT8 ONNX → 上线 `wss://game.riichi.dev/ws/ranked` 冲榜！
