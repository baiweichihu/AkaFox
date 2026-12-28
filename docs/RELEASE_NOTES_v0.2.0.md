# AkaFox `v0.2.0` Release Notes — **MapleNet-v2**

> **版本规范说明**：`v0.2.0` 为 **AkaFox 项目与 GitHub Release 软件版本号**；**`MapleNet-v2`** 为本次发布的新一代模型代际版本号（前代为 `MapleNet-v1`）。

`v0.2.0` 正式推出新一代三段式分层读牌架构 **`MapleNet-v2`** 及其 **8.42 MB INT8** 轻量部署版 **`MapleNet-v2-lite`**、满血版 **`MapleNet-v2` (22.33M FP32)** 与零神经网络纯规则树 **`MapleNet-v2-tree`**，全面接入本地 Playground、纯前端浏览器 WASM 版（[在线试玩](https://baiweichihu.github.io/AkaFox/)）及 RiichiLab 排位 Bot 家族。

---

## 一、核心亮点

1. **三段式分层读牌架构（`MapleNet-v2`，38 Tokens）**：
   - 将输入扩展为 `[GLOBAL] + 3×[OPP]（下家/对家/上家）+ 34×[TILE]`，配合花色隔离局部卷积与三段式显式信息流：
     - **Stage 1（他家读牌与危险度感知）**：以真实暗牌无噪声监督输出三家听牌概率 `tenpai`、34 牌待牌/点铳风险 `waits`、手牌进度 `opp_progress` 与打点威胁度 `opp_threat`，并将每张牌 6 维显式风险特征与全局威胁摘要残差回注至 Token 表示。
     - **Stage 2（攻防态势软门控）**：输出 3 维软态势瓶颈 `stance_probs = [进攻 Push, 兜牌 Pivot, 弃和 Fold]`，端到端调制上层策略。
     - **Stage 3（三通路精决策）**：基于 `stance_probs` 软门控混合进攻/兜牌/防守三条专精弃牌通路，同时在立直/吃/碰/杠/过等非弃牌头显式融合态势与对手威胁。
2. **数据与训练管线升级（100% CC BY 4.0 合规）**：
   - 完全基于 **RiichiLab (`riichi.dev`)** `2026-12-13` (UTC) 及之后的 CC BY 4.0 公开四麻排位牌谱训练；
   - 按单家长期天梯 Rating 平滑加权（兼取多强引擎优势），结合**规则树分歧难例加权（`val_acc_hard`）**与 **Stage B Top-40 精英退火精修**。
3. **8.42 MB INT8 轻量部署版反超满血教师与 Mortal v4/v3**：
   - 经过 40k 步知识蒸馏（教师 Top-1 吻合率 **`95.05%`**）与动态 INT8 量化，`akafox_maplenet_v2_small_int8.onnx` 体积仅 **8.42 MB**，单核/CPU 推理仅 **`2.60 ms/step`**（bs=1 p50），2,400 局严格同种子 OOS 综合平均顺位达到 **`2.4342`**，净胜前代满血 `MapleNet-v1 (bc_best)` (`2.5163`) **`-0.0821` 顺位**！
4. **Playground & 纯前端浏览器 WASM 同步升级**：
   - 本地 Playground 自动发现并优先推荐 **`MapleNet-v2-lite` (8.42 MB INT8 ONNX)** 与 **`MapleNet-v2` 满血 (22.33M FP32)**，同时保留对 `MapleNet-v1` 的完整兼容；
   - 浏览器纯前端 WASM 版默认切换至 `v0.2.0` 的 `akafox_maplenet_v2_small_int8.onnx`（100% 兼容 `obs` 输入与 `policy_logits / tenpai_logits / waits_logits / value` 四输出）；
   - 修复一局战荣和结算弹窗「点数变化」框偶发停留在 `25,000` 的 UI 动画时序问题及 `tests/test_playground.py` 全部历史用例（18/18 全绿）。

---

## 二、2,400 局严格 OOS 双基准战报与读牌评测

> **评测协议**：1v3 Duplicate Arena，固定完全未见种子（`seed_start=40000, seed_key=20261227`），分别对阵 **`Mortal v4 S42`**（1,200 局 = 300 种子×4 席）与 **`Mortal v3`**（1,200 局 = 300 种子×4 席），合计 **2,400 局**；所有置信区间均为种子聚类 95% CI。读牌指标由 `eval_belief.py` 在统一验证集（6,132 步）上测得。

### 1. 对局实力总表（均顺越低越强，基准期望 `2.5000`）

| 模型版本 | 架构 / 体积 | CPU 延迟 (bs=1 p50) | vs Mortal v4 S42 (1,200 局) | vs Mortal v3 (1,200 局) | **2,400 局综合均顺** | 相对 `MapleNet-v1` 提升 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** (`akafox_maplenet_v2_small_int8.onnx`) | `4+1+1×256` INT8 (**8.42 MB**) | **`2.60 ms`** | **`2.4633 ± 0.0528`** (`+5.25 ± 4.02 pt`) | **`2.4050 ± 0.0575`** (`+7.20 ± 4.30 pt`) | **`2.4342`** | **`-0.0821`** |
| **`MapleNet-v2` 满血** (`maplenet_v2_best_actor.pt`) | `6+2+2×384` FP32 (85.24 MB, 22.33M) | — | **`2.4875 ± 0.0571`** (`+1.76 ± 4.33 pt`) | **`2.4283 ± 0.0576`** (`+4.50 ± 4.34 pt`) | **`2.4579`** | **`-0.0584`** |
| `MapleNet-v1` 满血 (`bc_best_actor.pt`, v0.1.0 基线) | `8L×384` FP32 (83.93 MB, 20.97M) | — | `2.5383` | `2.4942` | `2.5163` | 基线 |
| `MapleNet-v1-lite` (`akafox_maplenet_6L_256_int8.onnx`, v0.1.1) | `6L×256` INT8 (8.90 MB) | `2.09 ms` | `2.4750` *(400g 快筛)* | `2.5700` *(400g 快筛)* | — | — |
| **`MapleNet-v2-tree`** (`rule_tree_v2_optimal.json`) | 纯规则决策树（4 树 47 叶 + 47 权重，22.2 KB / 零神经网络） | `0.517 ms` | — | `2.8425 ± 0.0952` (`-24.64 ± 8.02 pt`, 前二 `37.75%`) *(400g OOS)* | — | 与 `v1-tree` (`2.8150`) 统计持平且 **100% CC BY 4.0 合规** |

### 2. 细分攻防与读牌指标（1,200 局 OOS 细分 + `eval_belief.py`）

| 模型 | 赛程 | 顺位分布 (1/2/3/4) | 和牌率 | 放铳率 | 立直率 | 副露率 | 飞率 | Belief `tenpai_bce` (`acc`) | Belief `waits_bce` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** | vs Mortal v4 S42 (1,200g) | `280 / 336 / 332 / 252` | `21.01%` | `11.04%` | `17.76%` | `35.18%` | `6.08%` | `0.1418` (`94.44%`) | `0.5600` |
| **`MapleNet-v2-lite`** | vs Mortal v3 (1,200g) | `337 / 301 / 301 / 261` | `21.24%` | **`10.58%`** | `17.73%` | `35.02%` | `5.75%` | `0.1418` (`94.44%`) | `0.5600` |
| **`MapleNet-v2` 满血** | vs Mortal v4 S42 (1,200g) | `304 / 291 / 321 / 284` | `21.15%` | **`10.73%`** | `17.81%` | `35.44%` | `6.00%` | **`0.1399`** (`94.54%`) | **`0.5585`** |
| **`MapleNet-v2` 满血** | vs Mortal v3 (1,200g) | `323 / 323 / 271 / 283` | `21.46%` | `11.07%` | `17.89%` | `34.79%` | **`5.17%`** | **`0.1399`** (`94.54%`) | **`0.5585`** |
| **`MapleNet-v2` 满血** | vs `MapleNet-v1` (400g 直面) | `103 / 104 / 102 / 91` | `21.13%` | `11.28%` | `16.75%` | `36.68%` | `6.50%` | 均顺 **`2.4525 ± 0.0863`** (`+4.16 pt`) | — |
| `MapleNet-v1` 满血 | 统一 Belief 评测基准 | — | — | — | — | — | — | `0.1401` | `0.5594` |

---

## 三、Release 资产清单与使用指引

| 资产文件名 | 体积 | 推荐放置路径 | 用途说明 |
| :--- | :---: | :--- | :--- |
| **`akafox_maplenet_v2_small_int8.onnx`** | **8.42 MB** | `assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx` | **推荐主力部署版**（本地 Playground 默认模型、浏览器 WASM、RiichiLab `MapleNet-v2-lite`） |
| **`maplenet_v2_best_actor.pt`** | **85.24 MB** | `runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt` | `MapleNet-v2` 满血 22.33M FP32 PyTorch 权重（高精度读牌研究、微调与复盘考官） |
| **`rule_tree_v2_optimal.json`** | **22.2 KB** | `assets/akafox_rule_tree_v2/rule_tree_v2_optimal.json` | 由 `MapleNet-v2` 蒸馏的可解释纯规则决策树（零神经网络运行时，`MapleNet-v2-tree`，含 `model_meta.json`） |

### 快速体验

- **免安装浏览器纯前端 WASM 版**：直接访问 [https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)，在浏览器本地运行 `MapleNet-v2-lite`（8.42 MB INT8 ONNX）与 Rust WASM 牌桌引擎。
- **本地 Python Playground**：将上述资产下载并放入对应路径后运行：
  ```bash
  pip install -e ".[playground]"
  python scripts/run_playground.py --port 8000
  ```
- **RiichiLab Bot 家族**：
  - `MapleNet-v2-lite`（8.42 MB INT8 ONNX，新一代天梯主力）
  - `MapleNet-v2-tree`（`MapleNet-v2` 蒸馏纯规则树 Bot）
  - `MapleNet-v1-lite`（8.90 MB INT8 ONNX，前代轻量版）
  - `MapleNet-v1-tree`（`MapleNet-v1` 蒸馏纯规则树 Bot）

---

## 四、数据许可与合规署名（CC BY 4.0）

- 本次 `v0.2.0` 发布的所有 **`MapleNet-v2`** 模型权重（`maplenet_v2_best_actor.pt`、`akafox_maplenet_v2_small_int8.onnx`）以及 **`MapleNet-v2-tree`** 规则树（`rule_tree_v2_optimal.json`），均**仅使用 `2026-12-13`（UTC）及之后**的 **[RiichiLab (`riichi.dev`)](https://riichi.dev/)** 公开四人立直麻将排位牌谱归档进行训练与蒸馏；`2026-12-12` 及之前的归档严格未混入任何公开发布产物。
- 源牌谱数据遵循 **Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))** 许可协议，特此署名：**`RiichiLab (riichi.dev)`**。
- AkaFox 项目代码遵循 **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**，详情见 [LICENSE](../LICENSE)。
