<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <strong>繁體中文</strong> · <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  基於自研深度強化學習模型 <strong>MapleNet</strong> 的四人立直麻將 AI，以及整合對弈、MJAI 牌譜覆盤、數據統計與離線計算工具箱的本地互動式工作台。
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

## 架構與訓練方法

- **MapleNet（`akafox.model.MapleNet`）**：約 21M 參數的混合神經網路，輸入為 35 個結構化 Token（`[GLOBAL]` + 34 種牌）。花色隔離的局部卷積在不產生跨花色邊界洩漏的前提下擷取面子/搭子形狀，再透過 Transformer 自注意力建模長距離牌理關係（筋牌、壁牌、三色、寶牌協同及多方棄牌特徵）。
- **第一階段：多任務行為複製與讀牌建模（BC + Belief）**：基於天鳳鳳凰桌實譜（`hhim8826/tenhou-houou-mjai`）進行 46 維全動作空間監督訓練，同時聯合訓練他家聽牌狀態與待牌分佈預測頭（Belief Head），以及用於預測終局順位分數的 **全域獎勵預測器（GRP）**。
- **第二階段：非對稱強化學習微調（Asymmetric PPO）**：自博弈 PPO 引入僅在訓練期可見他家暗牌與剩餘牌山的 **Oracle Critic** 以顯著降低優勢變異數；配合基於 **GRP 勢能的獎勵塑形（PBRS）** 實現跨小局的順位信用分配，並加入 BC 先驗 KL 錨定與歷史對手池演化。
- **複式對局評測（Duplicate Arena）**：基於 `libriichi` 的自動化 1v3 複式評測，輸出按種子聚類的 95% 信賴區間以及和牌率、放銃率、立直率、副露率與順位分佈等完整指標。
- **可互動牌桌（`libriichi.arena.InteractiveTable`）**：本地補丁擴充的 `libriichi` 原語，支援逐決策點推進對局與四席獨立控座，並按需暴露上帝視角快照；已在相同種子下與 `arena.OneVsThree` 完成逐事件一致校驗。

---

## AkaFox Playground

基於 FastAPI + WebSocket 與 Vanilla TypeScript + Vite 建構的本地 Web 工作台。

### 核心功能

- **人機與多 AI 對弈**：自由編排四家座位（人類玩家 / **AkaFox MapleNet** / **Mortal v3 & v4 ONNX** / 內建**牌效啟發式**）。支援 **一局戰**、**東風戰** 與 **半莊戰**，預設採用天鳳原生四麻規則（含規則預設與擊飛開關）。
- **雀魂風動畫牌桌**：固定 `1440×810` 等比縮放全螢幕畫布，使用 CC0 開源 SVG 牌面，配備確定性時間軸動畫（發牌、摸牌、切牌、副露、立直、鳴牌字效與多家榮和順序結算）、5 格寶牌/裡寶牌指示架、立體點棒以及帶役種/符數/點數滾動的結算彈窗。
- **局內即時 AI 分析與上帝視角**：
  - 左側工具列提供 **自動和牌**、**不吃碰槓**、**自動摸切** 與 **上帝視角**（原地翻明三家手牌）。
  - 左下角整合 **AI 分析** 開關與面板入口：開啟後手牌上方顯示絕對切牌機率；點開可查看半透明雙欄分析面板（左側為動作機率柱狀圖，右側為三家聽牌/待牌預測表及場況可信度）。
- **歷史牌譜庫、覆盤與數據統計**：
  - 完賽或中途退出（至少打完 1 小局）自動存檔；支援標準 **MJAI 牌譜校驗與匯入**、重新命名、收藏及篩選。
  - **雙段式覆盤分析面板**：**整局概覽**（預設採用 MapleNet `bc_best` 的 AI 考官綜合評級 S–F + 全域平均初始手牌評分）與 **目前小局**（小局下拉切換、單局評級、單局初始手牌評分、可切換「本局 / 全部」的惡手清單），並支援任意決策點呼出同款 AI 分析面板。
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
  - **多候選鳴牌選擇框**：合併後的吃/碰/槓按鈕在存在多個候選組合時彈出全尺寸牌面預覽框（`←` / `→` 選擇，預設最左側，`Enter` 確認，`Esc` 取消；滑鼠與鍵盤均適用）。
  - **小局結算彈窗**：`Enter` 確認並進入下一局。
- **覆盤與彈窗**：覆盤中支援 `←` / `→` 單步前後跳轉；`Esc` 關閉目前彈窗或浮層。

---

## 快速開始

### 1. 安裝並啟動 Playground

```bash
# 可編輯安裝 Playground 依賴（需預先單獨安裝執行時依賴 libriichi）
pip install -e ".[playground]"

# 啟動本地服務（倉庫已內建建置好的前端靜態資源，開箱即用）
python scripts/run_playground.py --port 8000
```

瀏覽器開啟 `http://127.0.0.1:8000`。伺服端會自動發現 MapleNet 權重（`runs/**/*_actor.pt`、`ckpt_*.pt`）與 ONNX 模型（`runs|assets/**/*.onnx`），並按 LRU 快取惰性載入。

> **預訓練權重（`v0.1.0`）**：可前往 [GitHub Releases (`v0.1.0`)](https://github.com/baiweichihu/AkaFox/releases/tag/v0.1.0) 下載 `bc_best_actor.pt`，放置於 `runs/bc_maplenet_full_4090/bc_best_actor.pt`，Playground 與覆盤考官即可自動識別。

### 2. 訓練、評測與測試

```bash
# 執行 Python 冒煙與單元測試
python tests/test_smoke.py
pytest tests/

# 使用 InteractiveTable 完整跑通一場半莊（含視角隔離與上帝視角校驗）
python scripts/smoke_interactive.py --seed 20261213

# 執行 1v3 複式評測
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

單卡 RTX 2080 Ti 叢集訓練流程詳見 [scripts/cluster/README.md](scripts/cluster/README.md)。

### 3. 前端開發與測試

前端採用 Vite + Vanilla TypeScript，建置產物直接輸出至 `src/akafox/playground/static/`。

```bash
cd web
npm install
npm test             # Vitest 單元測試（動畫時間軸排程與四語 i18n 鍵對齊校驗）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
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

伺服端保障：
- **視角隔離**：未開啟 `god_view` 時，回應體直接省略他家暗牌、牌山與裡寶牌等隱藏欄位。
- **分析一致性**：AI 分析機率直接來自與實際出牌一致的合法動作遮罩 logits，MapleNet Belief Head 原樣輸出 `tenpai` / `waits`。

---

## 倉庫目錄結構

```text
AkaFox/
├── docs/
│   └── DESIGN.md                     # 模型架構、獎勵塑形與訓練設計文件
├── src/akafox/
│   ├── features.py                   # libriichi v4 特徵常數與 Belief 目標擷取
│   ├── grp.py                        # 全域獎勵預測器（GRP）與 PBRS 勢能計算
│   ├── model.py                      # MapleNet（策略/讀牌/價值）與 OracleCritic
│   ├── engines.py                    # 適配 libriichi 評測的 MapleNet / Mortal ONNX 引擎
│   ├── arena.py                      # 1v3 複式評測執行器與種子聚類統計
│   ├── dataset.py                    # 記憶體映射分片與串流 Parquet 資料集
│   ├── ppo.py                        # 自博弈取樣、GRP PBRS 與 PPO 更新器
│   └── playground/                   # FastAPI 伺服端、InteractiveTable 會話、覆盤與工具箱
│       ├── server.py                 # HTTP 與 WebSocket 介面
│       ├── session.py                # 對局狀態機與視角建構
│       ├── advisor.py                # 單模型即時策略與讀牌分析
│       ├── registry.py               # 模型自動發現與 LRU 快取
│       ├── calculator.py             # 聽牌/向聽、和牌算點與初始手牌評分
│       ├── settlement.py             # 伺服端番符與點數結算明細
│       ├── replays.py                # 牌譜儲存與 replay_{import,frames,analysis,stats}.py
│       └── static/                   # 預建置前端靜態產物（掛載於 `/`）
├── scripts/
│   ├── extract_dataset.py            # 多進程 46 維動作 + Oracle + Belief + GRP 擷取
│   ├── train_{grp,bc,ppo}.py         # GRP、第一階段 BC 與第二階段 PPO 訓練入口
│   ├── eval_arena.py                 # 1v3 複式評測命令列工具
│   ├── smoke_interactive.py          # InteractiveTable 整局冒煙測試
│   ├── run_playground.py             # Playground 服務啟動腳本
│   └── cluster/                      # 單卡 RTX 2080 Ti 訓練流程腳本
├── patches/
│   └── libriichi-interactive-table.patch  # 本地 libriichi 補丁（`third_party/` 已忽略）
├── web/                              # Playground 前端（Vite + Vanilla TS + Vitest）
│   ├── public/
│   │   ├── akafox-logo.svg           # 官方 AkaFox 品牌與頭像 SVG Logo
│   │   └── tiles/                    # CC0 SVG 麻將牌面
│   └── src/
│       ├── game/                     # 確定性牌桌動畫時間軸與單元測試
│       ├── i18n/                     # 四語介面與術語翻譯（zh-CN/zh-TW/en/ja）
│       ├── store/                    # URL Query 路由與模組化狀態管理
│       ├── styles/                   # 主題、介面動效與牌桌動效樣式表
│       └── views/                    # 首頁/建局、牌桌、覆盤、統計、工具箱與彈窗
└── tests/
    ├── test_smoke.py                 # 端對端模型與訓練冒煙測試
    ├── test_playground.py            # 註冊表、分析器、會話、牌譜與 HTTP API 測試
    └── test_interactive_parity.py    # InteractiveTable 與 arena 逐事件一致校驗
```

---

## 致謝與依賴

- 遊戲模擬、特徵編碼與複式評測基於 [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later，作為外部執行時依賴，未包含在本倉庫內）。
- 基線評測權重使用第三方開源 Mortal 模型（`mortal3` / `mortal4`，`assets/` 已忽略）。
- 麻將牌面素材來自 [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0 公有領域）。
- 小局結算與算點器的役種/符數計算依賴 [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）。
- 介面圖示使用 [`lucide`](https://lucide.dev/)（ISC）。

## 開源協議

本專案基於 **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** 協議開源，詳情請參閱 [LICENSE](LICENSE)。
