<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <strong>繁體中文</strong> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  基於自研三段式分層讀牌神經網路 <strong>MapleNet-v2</strong> 的四人立直麻將 AI，以及整合對弈、MJAI 牌譜覆盤、數據統計與離線計算工具箱的互動式工作台（支援本地服務與 100% 純前端瀏覽器 WASM 運行）。
</p>

<p align="center">
  <a href="https://baiweichihu.github.io/AkaFox/"><strong>線上試玩（純前端 WASM · 免安裝）</strong></a> ·
  <a href="https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0"><strong>Release v0.2.0 模型下載</strong></a> ·
  <a href="docs/RELEASE_NOTES_v0.2.0.md"><strong>v0.2.0 發佈說明</strong></a>
</p>

<p align="center">
  <img src="docs/screenshots/zh-tw/in-game.png" alt="AkaFox Playground 局內牌桌" width="100%" />
</p>

<details open>
  <summary><strong>介面預覽</strong></summary>
  <table>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/homepage.png" alt="首頁" /><br /><sub>首頁</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/ai-analysis.png" alt="局內 AI 分析" /><br /><sub>局內 AI 分析與聽牌/待牌預測</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/replay.png" alt="歷史牌譜覆盤" /><br /><sub>歷史牌譜覆盤（整局概覽與單局評分）</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/statistics.png" alt="數據統計" /><br /><sub>數據統計與精選和牌</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/toolbox-tenpai.png" alt="工具箱 - 聽牌向聽" /><br /><sub>工具箱 · 聽牌 / 向聽計算</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/zh-tw/toolbox-score.png" alt="工具箱 - 和牌算點" /><br /><sub>工具箱 · 和牌番符點數計算</sub></td>
    </tr>
  </table>
</details>

---

## MapleNet-v2（`v0.2.0`）戰報與架構亮點

> **版本號規範**：`v0.1.0` / `v0.2.0` 專指 **AkaFox 專案與 GitHub Release 的軟體版本號**；**`MapleNet-v1`** / **`MapleNet-v2`** 專指 **MapleNet 模型代際版本號**。

### 2,400 局嚴格 OOS 雙基準實測戰報

在完全未見種子（`seed_start=40000, seed_key=20261227`）的 `libriichi` 1v3 複式評測中，分別對陣 **Mortal v4 S42**（1,200 局）與 **Mortal v3**（1,200 局），合計 **2,400 局**（95% 種子聚類信賴區間，平均順位越低越強，基準期望 `2.5000`）：

| 模型版本 | 規格與體積 | CPU 推論 (bs=1 p50) | vs Mortal v4 S42 (1,200 局) | vs Mortal v3 (1,200 局) | **2,400 局綜合均順** | Belief (`tenpai / waits BCE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** *（推薦預設主力）* | `4+1+1×256` INT8 ONNX（**8.42 MB**） | **`2.60 ms`** | **`2.4633 ± 0.0528`**（`+5.25 pt`，放銃 `11.04%`） | **`2.4050 ± 0.0575`**（`+7.20 pt`，放銃 `10.58%`） | **`2.4342`**（淨勝 v1 **`-0.0821`**！） | `0.1418 / 0.5600`（`94.44%`） |
| **`MapleNet-v2` 滿血版** | `6+2+2×384` FP32（22.33M，85.24 MB） | — | **`2.4875 ± 0.0571`**（`+1.76 pt`，放銃 `10.73%`） | **`2.4283 ± 0.0576`**（`+4.50 pt`，放銃 `11.07%`） | **`2.4579`**（淨勝 v1 `-0.0584`） | **`0.1399 / 0.5585`**（`94.54%`） |
| `MapleNet-v1` 滿血版（`bc_best`，`v0.1.0`） | `8L×384` FP32（20.97M，83.93 MB） | — | `2.5383` | `2.4942` | `2.5163` | `0.1401 / 0.5594` |
| `MapleNet-v1-lite`（`v0.1.1`） | `6L×256` INT8 ONNX（8.90 MB） | `2.09 ms` | `2.4750` *（400 局快篩）* | `2.5700` *（400 局快篩）* | — | — |

- 在 400 局直接對決中，**`MapleNet-v2` 滿血版** 以 **`2.4525 ± 0.0863`**（`+4.16 pt`）擊敗前代 **`MapleNet-v1` (`bc_best`)**；
- **`MapleNet-v2-lite`** 經 40k 步知識蒸餾（教師 Top-1 吻合率 **`95.05%`**）並動態 INT8 量化至 **8.42 MB**，CPU 單步僅 **`2.60 ms`**，反超 85 MB 滿血教師並可直接流暢運行於純前端瀏覽器 WASM 中。

### 架構與訓練方法

- **MapleNet-v2（`akafox.model_v2.MapleNetV2`）**：基於 **38 個結構化 Token**（`[GLOBAL]` + 3 個獨立 `[OPP]` 對手 Token + 34 種牌 Token）與花色隔離局部卷積的三段式分層讀牌架構：
  1. **Stage 1 · 場況與他家讀牌感知層**：直接利用真實暗牌監督預測三家 `tenpai`、34 張牌的 `waits`、`opp_progress` 與打點威脅 `opp_threat`，並將每張牌 6 維顯式放銃風險特徵與全域對手威脅殘差回注至 Token 表示。
  2. **Stage 2 · 攻防態勢軟門控層**：端到端輸出 `stance_probs = [進攻 Push, 兜牌 Pivot, 棄和 Fold]` 軟態勢瓶頸，統一引導上層策略。
  3. **Stage 3 · 三通路精決策出牌層**：透過 `stance_probs` 軟門控融合進攻 / 兜牌 / 防守三條專精切牌通路，並結合赤五殘差頭、融合威脅感知的非棄牌頭（立直/吃/碰/槓/和/過）及價值頭。
- **CC BY 4.0 訓練與難例聚焦**：僅使用 **RiichiLab (`riichi.dev`)** `2026-12-13` (UTC) 及之後的 CC BY 4.0 公開四麻排位牌譜，按單家長期天梯 Rating 平滑加權，疊加**規則樹分歧難例加權（`val_acc_hard`）**與 Stage B Top-40 精英退火精修。
- **輕量蒸餾與純規則樹**：支援蒸餾量化為 **8.42 MB INT8 ONNX（`MapleNet-v2-lite`）** 及零神經網路可解釋規則樹（`MapleNet-v1-tree` / `MapleNet-v2-tree`）。
- **RiichiLab Bot 家族**：在 [RiichiLab (`riichi.dev`)](https://riichi.dev/) 排位天梯運行的 Bot 家族包含 **`MapleNet-v2-lite`**、**`MapleNet-v2-tree`**、**`MapleNet-v1-lite`** 與 **`MapleNet-v1-tree`**。
- **可互動牌桌（`libriichi.arena.InteractiveTable`）**：本地補丁擴充的 `libriichi` 原語，支援逐決策點推進與四席獨立控座（已與 `arena.OneVsThree` 逐事件一致校驗），並已編譯為 WebAssembly 支撐純前端免安裝試玩。

---

## AkaFox Playground（本地服務 & 瀏覽器 WASM）

支援 **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** **100% 純前端瀏覽器免安裝體驗**（Rust WASM 牌桌 + ONNX Runtime Web 本地運行 8.42 MB `MapleNet-v2-lite`），同時提供完整的本地 FastAPI + WebSocket 工作台。

### 核心功能

- **人機與多 AI 對弈**：自由編排四家座位（人類玩家 / **AkaFox `MapleNet-v2-lite` & `MapleNet-v2` 滿血 & `MapleNet-v1`** / **Mortal v3 & v4 ONNX** / 內建**牌效啟發式**）。支援 **一局戰**、**東風戰** 與 **半莊戰**，預設採用天鳳原生四麻規則（含擊飛開關）。
- **雀魂風動畫牌桌**：固定 `1440×810` 等比縮放全螢幕畫布，使用 CC0 開源 SVG 牌面，配備確定性時間軸動畫（發牌、摸牌、切牌、副露、立直、鳴牌字效與多家榮和順序結算）、5 格寶牌/裡寶牌指示架、立體點棒以及帶役種/符數/點數滾動的結算彈窗。
- **局內即時 AI 分析與上帝視角**：
  - 左側工具列提供 **自動和牌**、**不吃碰槓**、**自動摸切** 與 **上帝視角**（零延遲原地翻明三家手牌）。
  - 左下角整合 **AI 分析** 開關與面板入口：開啟後手牌上方顯示絕對切牌機率；點開可查看半透明雙欄分析面板（左側為動作機率柱狀圖，右側為三家聽牌/待牌預測表及場況可信度）。
- **歷史牌譜庫、覆盤與數據統計**：
  - 完賽或中途退出（至少打完 1 小局）自動存檔；支援標準 **MJAI 牌譜校驗與匯入**、重新命名、收藏及篩選。
  - **雙段式覆盤分析面板**：**整局概覽**（預設優先採用 `MapleNet-v2-lite` 給出 S–F 綜合評級 + 全域平均初始手牌評分）與 **目前小局**（小局下拉切換、單局評級、單局初始手牌評分、可切換「本局 / 全部」的惡手清單），並支援任意決策點呼出同款 AI 分析面板。
  - **數據統計頁**：綜合評分與平均順位、順位分佈、近 10 場順位趨勢折線圖、核心指標，以及附帶完整手牌與牌譜直達連結的「精選和牌」。
- **立直麻將工具箱**：
  - **聽牌 / 向聽計算**：13/14 張牌向聽數、待牌查詢與純牌效率最優切法（支援副露）。
  - **和牌算點計算器**：自動理牌（末張固定為和牌張）、寶牌/裡寶牌指示與各類場況役種，彈出結算同款番符點數面板。
- **四語介面（i18n）與 URL 路由**：
  - 內建 **简体中文（`zh-CN`）**、**繁體中文（`zh-TW`）**、**English（羅馬音，`en`）** 與 **日本語（`ja`）**，在首頁右上角設定彈窗中一鍵切換。
  - 統一 Query 參數路由（`?view=...`、`?session=...`、`?replay=...`），完整支援瀏覽器前進/後退。

### 操作與快捷鍵

- **局內鍵盤操作** *（在局內右上角「牌桌設定」中開啟）*：
  - **切牌**：輪到自家時預設聚焦最右側可切手牌；`←` / `→` 移動焦點，`Enter` 切牌。
  - **鳴牌與特殊動作**：`H` 和了（榮和/自摸），`R` 立直，`P` 碰，`C` 吃，`K` 槓，`N` 九種九牌，`Space` 過。
  - **多候選鳴牌選擇框**：合併後的吃/碰/槓按鈕在存在多個候選組合時彈出全尺寸牌面預覽框（`←` / `→` 選擇，`Enter` 確認，`Esc` 取消）。
  - **小局結算彈窗**：`Enter` 確認並進入下一局。
- **覆盤與彈窗**：覆盤中支援 `←` / `→` 單步前後跳轉；`Esc` 關閉目前彈窗或浮層。

---

## 快速開始

### 1. 免安裝線上試玩（純前端瀏覽器 WASM）

直接訪問 **[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)**，即可在瀏覽器本地運行 `MapleNet-v2-lite`（8.42 MB INT8 ONNX）與 Rust WASM 牌桌引擎。

### 2. 安裝並啟動本地 Playground

```bash
# 可編輯安裝 Playground 依賴（需預先單獨安裝執行時依賴 libriichi）
pip install -e ".[playground]"

# 啟動本地服務（倉庫已內建建置好的前端靜態資源，開箱即用）
python scripts/run_playground.py --port 8000
```

瀏覽器開啟 `http://127.0.0.1:8000`。伺服端會自動發現 `MapleNet-v2` / `MapleNet-v1` 權重與 ONNX 模型（`runs|assets/**/*.onnx`），並按 LRU 快取惰性載入。

> **Release `v0.2.0` 預訓練資產**（[GitHub Releases `v0.2.0`](https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0)）：
> - **`akafox_maplenet_v2_small_int8.onnx`（8.42 MB，推薦預設主力）** → 放置於 `assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx`
> - **`maplenet_v2_best_actor.pt`（85.24 MB，22.33M FP32 滿血版）** → 放置於 `runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt`
> - **`rule_tree_v2_optimal.json`（零神經網路純規則樹）** → 放置於 `assets/akafox_rule_tree_v2/rule_tree_v2_optimal.json`

### 3. 訓練、評測與測試

```bash
# 執行 Python 冒煙與單元測試
python tests/test_smoke.py
python tests/test_playground.py
pytest tests/

# 使用 InteractiveTable 完整跑通一場半莊（含視角隔離與上帝視角校驗）
python scripts/smoke_interactive.py --seed 20261213

# 執行 1v3 複式評測
python scripts/eval_arena.py --champion-onnx assets/mortal4/model.onnx --num-games 20
```

### 4. 前端開發與純前端 WASM 建置

前端採用 Vite + Vanilla TypeScript，建置產物直接輸出至 `src/akafox/playground/static/`（或透過 `build:pages` 輸出至 `web/dist-pages/`）。

```bash
cd web
npm install
npm test             # Vitest 單元測試（動畫時間軸排程與四語 i18n 鍵對齊校驗）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run build:pages  # 建置純前端 WASM + MapleNet-v2-lite ONNX 靜態包 -> dist-pages/
npm run dev          # :5173 熱重載，自動代理 /api 與 /ws 至 :8000
```

---

## Playground HTTP 與 WebSocket 介面

| 介面 | 用途 |
|---|---|
| `GET /api/config` | 發現的模型清單、速度檔位、規則預設與 obs 版本 |
| `POST /api/sessions` | 建立對局（`seats`、`human_seat`、`length`、`speed`、`god_view`、`rule_set`、`rules`、`seed`） |
| `GET /api/sessions/{id}` / `DELETE /api/sessions/{id}` | 取得即時牌桌狀態或結束對局（已打完至少 1 小局時自動存檔） |
| `POST /api/sessions/{id}/action` | 送出人類動作（`{action}`、`{action, kan_tile}` 或 `{mjai}`） |
| `POST /api/sessions/{id}/settlement/ack` | 確認小局結算並恢復自動推進 |
| `PATCH /api/sessions/{id}/settings` | 切換 `god_view`、`speed` 與分析模型 `advisor_models` |
| `GET /api/sessions/{id}/timeline` / `/log` | 取得完整決策時間軸或標準 MJAI 事件陣列 |
| `WS /ws/{id}` | 每次狀態變更後的即時推送 |
| `GET /api/replays` / `POST /api/replays/import` | 列出已存檔牌譜或校驗/匯入標準 MJAI 牌譜 |
| `GET /api/replays/{id}` / `/frame` / `POST /analyze` | 牌譜中繼資訊、單步牌桌幀與 AI 考官分析報告 |
| `PATCH /api/replays/{id}` / `DELETE /api/replays/{id}` | 重新命名、收藏/取消收藏或刪除牌譜 |
| `GET /api/stats/human` | 人類玩家彙整統計、順位趨勢與精選和牌 |
| `POST /api/tools/tenpai` / `/score` | 離線 13/14 張聽牌/向聽與和牌番符點數計算 |

---

## 倉庫目錄結構

```text
AkaFox/
├── docs/
│   ├── DESIGN.md                     # 模型架構、獎勵塑形與訓練設計文件
│   ├── MAPLENET_V2_PLAN.md           # MapleNet-v2 三段式架構與難例加權方案
│   └── RELEASE_NOTES_v0.2.0.md       # v0.2.0 發佈說明與 2,400 局 OOS 完整戰報
├── src/akafox/
│   ├── features.py                   # libriichi v4 特徵常數與 Belief 目標擷取
│   ├── model.py                      # MapleNet-v1（策略/讀牌/價值）與 OracleCritic
│   ├── model_v2.py                   # MapleNet-v2（38-Token 三段式分層讀牌架構）
│   ├── rule_tree.py                  # 零神經網路可解釋蒸餾規則樹引擎
│   ├── engines.py                    # 適配 libriichi 的 MapleNet / ONNX / Mortal 引擎
│   ├── arena.py                      # 1v3 複式評測執行器與種子聚類統計
│   ├── dataset.py                    # 記憶體映射分片與串流 RiichiLab 資料集
│   └── playground/                   # FastAPI 伺服端、InteractiveTable 會話、覆盤與工具箱
│       ├── server.py                 # HTTP 與 WebSocket 介面
│       ├── session.py                # 對局狀態機與視角建構
│       ├── advisor.py                # 單模型即時策略與讀牌分析
│       ├── registry.py               # 模型自動發現（v2/v1 ONNX & PT）與 LRU 快取
│       ├── calculator.py             # 聽牌/向聽、和牌算點與初始手牌評分
│       ├── settlement.py             # 伺服端番符與點數結算明細
│       ├── replays.py                # 牌譜儲存與 replay_{import,frames,analysis,stats}.py
│       └── static/                   # 預建置前端靜態產物（掛載於 `/`）
├── scripts/
│   ├── train_bc_v2.py                # MapleNet-v2 Stage A/B 難例加權訓練入口
│   ├── prune_and_distill.py          # MapleNet-v2-lite (4+1+1×256) 知識蒸餾
│   ├── export_maplenet_onnx.py       # FP32 / FP16 / INT8 ONNX 匯出與數值校驗
│   ├── eval_arena.py                 # 1v3 複式評測命令列工具
│   ├── riichilab_bot.py              # RiichiLab 天梯 WebSocket Bot 用戶端
│   ├── smoke_interactive.py          # InteractiveTable 整局冒煙測試
│   └── run_playground.py             # Playground 服務啟動腳本
├── wasm/akafox-wasm/                 # 瀏覽器端 Rust WebAssembly 牌桌與計算核心
├── web/                              # Playground 前端（Vite + Vanilla TS + ORT Web + Vitest）
└── tests/
    ├── test_smoke.py                 # 端對端模型與訓練冒煙測試
    ├── test_playground.py            # 註冊表、分析器、會話、牌譜與 HTTP API 測試
    └── test_interactive_parity.py    # InteractiveTable 與 arena 逐事件一致校驗
```

---

## 致謝與資料合規署名

- **訓練資料署名（CC BY 4.0）**：所有公開發佈的 **`MapleNet-v2`** 模型權重（`maplenet_v2_best_actor.pt`、`akafox_maplenet_v2_small_int8.onnx`）與 **`MapleNet-v2-tree`** 規則樹（`rule_tree_v2_optimal.json`），均**僅使用 `2026-12-13`（UTC）及之後**的 **[`RiichiLab (riichi.dev)`](https://riichi.dev/)** 公開四人排位牌譜歸檔，遵循 **Creative Commons Attribution 4.0 International（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）** 授權協議，特此署名 **`RiichiLab (riichi.dev)`**。`2026-12-12` 及之前的歸檔嚴格未混入任何公開發佈權重。
- 遊戲模擬、特徵編碼與複式評測基於 [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later，作為外部執行時依賴，未包含在本倉庫內）。
- 基線評測權重使用第三方開源 Mortal 模型（`mortal3` / `mortal4`，`assets/` 已忽略）。
- 麻將牌面素材來自 [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0 公有領域）。
- 小局結算與算點器的役種/符數計算依賴 [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）。
- 介面圖示使用 [`lucide`](https://lucide.dev/)（ISC）。

## 開源協議

本專案基於 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 協議開源，詳情請參閱 [LICENSE](LICENSE)。
