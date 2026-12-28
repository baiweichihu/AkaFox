<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <strong>日本語</strong>
</p>

<p align="center">
  独自設計の三段階階層読みニューラルネット <strong>MapleNet-v2</strong> を搭載した四人立直麻雀 AI と、対局・MJAI 牌譜検討・成績統計・オフライン計算ツールを統合したワークベンチ（ローカルサーバー＆完全ブラウザ完結 WASM 版対応）。
</p>

<p align="center">
  <a href="https://baiweichihu.github.io/AkaFox/"><strong>ブラウザで今すぐ対局（WASM・インストール不要）</strong></a> ·
  <a href="https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0"><strong>Release v0.2.0 モデル配布</strong></a> ·
  <a href="docs/RELEASE_NOTES_v0.2.0.md"><strong>v0.2.0 リリースノート</strong></a>
</p>

<p align="center">
  <img src="docs/screenshots/ja/in-game.png" alt="AkaFox Playground 対局画面" width="100%" />
</p>

<details open>
  <summary><strong>スクリーンショット</strong></summary>
  <table>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/ja/homepage.png" alt="ホーム画面" /><br /><sub>ホーム画面</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/ja/ai-analysis.png" alt="AI 解析パネル" /><br /><sub>リアルタイム AI 解析と聴牌・待ち予測</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/ja/replay.png" alt="牌譜検討画面" /><br /><sub>牌譜検討（半荘サマリーと局別評価）</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/ja/statistics.png" alt="成績統計画面" /><br /><sub>成績統計とベスト和了</sub></td>
    </tr>
    <tr>
      <td align="center" width="50%"><img src="docs/screenshots/ja/toolbox-tenpai.png" alt="ツール - 聴牌・向聴" /><br /><sub>ツール · 聴牌 / 向聴計算</sub></td>
      <td align="center" width="50%"><img src="docs/screenshots/ja/toolbox-score.png" alt="ツール - 点数計算" /><br /><sub>ツール · 役・翻・符・点数計算</sub></td>
    </tr>
  </table>
</details>

---

## MapleNet-v2（`v0.2.0`）ベンチマークとアーキテクチャ

> **バージョン表記ルール**：`v0.1.0` / `v0.2.0` は **AkaFox ソフトウェアおよび GitHub Release のバージョン**、**`MapleNet-v1`** / **`MapleNet-v2`** は **MapleNet モデルの世代バージョン** を指します。

### 2,400 半荘 OOS デュアルベンチマーク結果

完全未知シード（`seed_start=40000, seed_key=20261227`）における `libriichi` 1v3 デュプリケート評価（**Mortal v4 S42** 1,200 半荘 + **Mortal v3** 1,200 半荘、計 **2,400 半荘**、シードクラスタ 95% CI、平均順位は低いほど強く基準期待値 `2.5000`）：

| モデル | 構成・容量 | CPU 遅延 (bs=1 p50) | vs Mortal v4 S42 (1,200 半荘) | vs Mortal v3 (1,200 半荘) | **2,400 半荘 総合平均順位** | Belief (`tenpai / waits BCE`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`MapleNet-v2-lite`** *（推奨デフォルト）* | `4+1+1×256` INT8 ONNX（**8.42 MB**） | **`2.60 ms`** | **`2.4633 ± 0.0528`**（`+5.25 pt`, 放銃 `11.04%`） | **`2.4050 ± 0.0575`**（`+7.20 pt`, 放銃 `10.58%`） | **`2.4342`**（v1 比 **`-0.0821`**！） | `0.1418 / 0.5600`（`94.44%`） |
| **`MapleNet-v2` フル版** | `6+2+2×384` FP32（22.33M, 85.24 MB） | — | **`2.4875 ± 0.0571`**（`+1.76 pt`, 放銃 `10.73%`） | **`2.4283 ± 0.0576`**（`+4.50 pt`, 放銃 `11.07%`） | **`2.4579`**（v1 比 `-0.0584`） | **`0.1399 / 0.5585`**（`94.54%`） |
| `MapleNet-v1` フル版（`bc_best`, `v0.1.0`） | `8L×384` FP32（20.97M, 83.93 MB） | — | `2.5383` | `2.4942` | `2.5163` | `0.1401 / 0.5594` |
| `MapleNet-v1-lite`（`v0.1.1`） | `6L×256` INT8 ONNX（8.90 MB） | `2.09 ms` | `2.4750` *（400 半荘）* | `2.5700` *（400 半荘）* | — | — |

- 400 半荘の直接対決でも **`MapleNet-v2` フル版** は **`MapleNet-v1` (`bc_best`)** に対し平均順位 **`2.4525 ± 0.0863`**（`+4.16 pt`）を記録しました。
- **`MapleNet-v2-lite`** は 40k ステップの知識蒸留（教師 Top-1 一致率 **`95.05%`**）と動的 INT8 量子化により **8.42 MB / `2.60 ms/step`** を実現し、ブラウザ WASM 上でも高速動作します。

### アーキテクチャと学習手法

- **MapleNet-v2（`akafox.model_v2.MapleNetV2`）**：**38 個の構造化トークン**（`[GLOBAL]` + 他家専用 3 個の `[OPP]` トークン + 34 牌種トークン）とスート分離畳み込みによる三段階階層読みアーキテクチャ：
  1. **Stage 1（他家読み・危険度知覚層）**：実手牌の教師信号から他家 3 名の `tenpai`・34 牌の `waits`・進行度 `opp_progress`・打点脅威度 `opp_threat` を明示的に予測し、各牌 6 次元の放銃リスクと全体脅威サマリーをトークン表現へ残差注入します。
  2. **Stage 2（攻守姿勢ソフトゲート層）**：`stance_probs = [押し Push, 回し打ち Pivot, ベタオリ Fold]` の 3 値ソフトボトルネックを端到端で出力し、上位層を制御します。
  3. **Stage 3（三経路打牌決定層）**：`stance_probs` に基づいて攻撃・回し打ち・守備の 3 専門打牌経路をソフト混合し、赤 5 残差ヘッド・脅威統合済みの鳴き/立直ヘッド・価値ヘッドと統合します。
- **CC BY 4.0 学習と難局面重点化**：**RiichiLab (`riichi.dev`)** の **`2026-12-13` (UTC) 以降**の公開四麻段位牌譜（CC BY 4.0）のみを使用し、座席単位の長期レート重み付け・**ルール木不一致の難局面重み付け（`val_acc_hard`）**・Stage B Top-40 エリート微調整を組み合わせています。
- **軽量蒸留とゼロ NN ルール木**：**8.42 MB INT8 ONNX（`MapleNet-v2-lite`）** に加え、ニューラルネット不要で解釈可能な蒸留ルール木（`MapleNet-v1-tree` / `MapleNet-v2-tree`）を生成します。
- **RiichiLab Bot ファミリー**：[RiichiLab (`riichi.dev`)](https://riichi.dev/) のランク戦で稼働する Bot 群 — **`MapleNet-v2-lite`**・**`MapleNet-v2-tree`**・**`MapleNet-v1-lite`**・**`MapleNet-v1-tree`**。
- **InteractiveTable（`libriichi.arena.InteractiveTable`）**：1 意思決定ずつ進行し 4 席独立編成が可能なローカル拡張 `libriichi` プリミティブ（`arena.OneVsThree` とイベント一致検証済み）。WebAssembly にもコンパイルされブラウザ完結版を支えています。

---

## AkaFox Playground（ローカルサーバー & ブラウザ WASM）

**[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** から **インストール不要・完全ブラウザ完結**（Rust WASM 卓エンジン + ONNX Runtime Web で `MapleNet-v2-lite` 8.42 MB をローカル推論）で体験できるほか、ローカル FastAPI + WebSocket ワークベンチとしても動作します。

### 主な機能

- **人間・複数 AI 対局**：4 席を自由に編成可能（人間 / **AkaFox `MapleNet-v2-lite`・`MapleNet-v2` フル版・`MapleNet-v1`** / **Mortal v3・v4 ONNX** / 内蔵**牌効率ヒューリスティック**）。**一局戦**・**東風戦**・**半荘戦**に対応し、天鳳標準四麻ルール（トビ設定あり）を採用しています。
- **アニメーション付き雀魂風卓面**：`1440×810` 固定比率スケーリングの全画面キャンバスに CC0 SVG 牌面を配置。決定論的タイムラインアニメーション（配牌・ツモ・打牌・副露・立直・鳴きカットイン・ダブロン順次精算）、5 枠ドラ/裏ドラ表示、立体点棒、役・符・点数ロール付き局精算ダイアログを備えています。
- **リアルタイム AI 解析と神視点**：
  - 左端バーで **自動和了**・**鳴きなし**・**自動ツモ切り**・**神視点**（遅延ゼロで他家手牌をその場公開）を切替可能。
  - 左下の **AI 解析** トグルとパネルボタンを統合。ON 時は手牌上に絶対打牌確率を表示し、パネルを開くとアクション確率バーと他家 3 名の聴牌・待ち予測テーブルが表示されます。
- **牌譜ライブラリ・検討・成績統計**：
  - 対局完了時および途中終了時（1 局以上完了している場合）に自動保存。標準 **MJAI ログ検証・取込**、名前変更、お気に入り登録・絞り込みに対応しています。
  - **分割型検討パネル**：**半荘サマリー**（既定で `MapleNet-v2-lite` 優先による総合評価 S–F と平均配牌スコア）と **現在の局**（局切替ドロップダウン、局評価、局別配牌スコア、「この局 / 全て」切替可能な悪手リスト）を分離し、任意の局面で AI 解析パネルを開けます。
  - **成績統計ページ**：総合評価・平均順位・順位分布・直近 10 半荘の順位推移折れ線グラフ・主要指標に加え、牌譜リンク付きの「ベスト和了」を表示します。
- **立直麻雀ツール**：
  - **聴牌・向聴計算**：13/14 枚の向聴数、待ち牌表示、純粋な牌効率に基づく最適打牌候補（副露対応）。
  - **点数計算ツール**：自動理牌（最後の 1 枚を和了牌に固定）、ドラ・裏ドラ表示と各種状況役に対応し、局精算と同デザインの翻・符・点数モーダルを表示します。
- **4 言語 UI（i18n）と URL ルーティング**：
  - **简体中文（`zh-CN`）**・**繁體中文（`zh-TW`）**・**English（ローマ字、`en`）**・**日本語（`ja`）** に対応し、設定から即時切替可能。
  - 統一 Query ルーティング（`?view=...`、`?session=...`、`?replay=...`）によりブラウザの戻る/進むが機能します。

### 操作とキーボードショートカット

- **対局中キーボード操作** *（対局右上の「卓設定」で有効化）*：
  - **打牌**：手番時は既定で一番右の切れる牌にフォーカスし、`←` / `→` で移動、`Enter` で打牌します。
  - **鳴き・特殊アクション**：`H` 和了（ロン/ツモ）、`R` 立直、`P` ポン、`C` チー、`K` カン、`N` 九種九牌、`Space` パス。
  - **複数候補ピッカー**：候補が複数あるチー・ポン・カンは牌プレビュー付き選択ポップアップが開きます（`←` / `→`・`Enter`・`Esc`）。
  - **局精算ダイアログ**：`Enter` で確定して次局へ進みます。
- **検討・モーダル**：牌譜検討中は `←` / `→` で 1 手移動、`Esc` でモーダルやオーバーレイを閉じます。

---

## クイックスタート

### 1. ブラウザで今すぐ体験（インストール不要）

**[https://baiweichihu.github.io/AkaFox/](https://baiweichihu.github.io/AkaFox/)** を開くだけで、`MapleNet-v2-lite`（8.42 MB INT8 ONNX）と Rust WASM 卓エンジンがブラウザ内で動作します。

### 2. ローカル Playground のインストールと起動

```bash
# Playground 依存関係をインストール（libriichi は別途外部依存として導入済みであること）
pip install -e ".[playground]"

# ローカルサーバー起動（ビルド済みフロントエンドを同梱しているため即座に動作）
python scripts/run_playground.py --port 8000
```

ブラウザで `http://127.0.0.1:8000` を開きます。サーバーは `MapleNet-v2` / `MapleNet-v1` チェックポイントおよび ONNX モデル（`runs|assets/**/*.onnx`）を自動検出し、LRU キャッシュで遅延ロードします。

> **Release `v0.2.0` 学習済みアセット**（[GitHub Releases `v0.2.0`](https://github.com/baiweichihu/AkaFox/releases/tag/v0.2.0)）：
> - **`akafox_maplenet_v2_small_int8.onnx`（8.42 MB・推奨デフォルト）** → `assets/akafox_maplenet_v2_small_int8/akafox_maplenet_v2_small_int8.onnx` に配置
> - **`maplenet_v2_best_actor.pt`（85.24 MB・22.33M FP32 フル版）** → `runs/maplenet_v2_elite_polish/maplenet_v2_best_actor.pt` に配置
> - **`rule_tree_v2_optimal.json`（ゼロ NN 蒸留ルール木）** → `assets/akafox_rule_tree_v2/rule_tree_v2_optimal.json` に配置

### 3. 学習・評価・テスト

```bash
# Python スモークテスト・ユニットテスト
python tests/test_smoke.py
python tests/test_playground.py
pytest tests/

# InteractiveTable で半荘 1 戦を通して検証（視点分離・神視点チェック含む）
python scripts/smoke_interactive.py --seed 20261213

# 1v3 デュプリケート評価
python scripts/eval_arena.py --champion-onnx assets/mortal4/model.onnx --num-games 20
```

### 4. フロントエンド開発と静的 WASM ビルド

フロントエンドは Vite + Vanilla TypeScript 製で、`src/akafox/playground/static/`（または `build:pages` で `web/dist-pages/`）にビルドされます。

```bash
cd web
npm install
npm test             # Vitest ユニットテスト（アニメーションタイムライン & 4言語 i18n 整合性）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
npm run build:pages  # ブラウザ完結 WASM + MapleNet-v2-lite ONNX バンドル -> dist-pages/
npm run dev          # :5173 ホットリロード（/api と /ws を :8000 にプロキシ）
```

---

## Playground HTTP / WebSocket API

| エンドポイント | 用途 |
|---|---|
| `GET /api/config` | 検出済みモデル、速度、ルールプリセット、obs バージョン |
| `POST /api/sessions` | 対局作成（`seats`, `human_seat`, `length`, `speed`, `god_view`, `rule_set`, `rules`, `seed`） |
| `GET /api/sessions/{id}` / `DELETE /api/sessions/{id}` | 対局状態の取得・終了（1 局以上完了時は自動保存） |
| `POST /api/sessions/{id}/action` | 人間プレイヤーのアクション送信（`{action}`, `{action, kan_tile}`, `{mjai}`） |
| `POST /api/sessions/{id}/settlement/ack` | 局精算を確定して進行再開 |
| `PATCH /api/sessions/{id}/settings` | `god_view`, `speed`, `advisor_models` の切替 |
| `GET /api/sessions/{id}/timeline` / `/log` | 全タイムラインまたは標準 MJAI イベント配列の取得 |
| `WS /ws/{id}` | 状態更新ごとのリアルタイムプッシュ |
| `GET /api/replays` / `POST /api/replays/import` | 牌譜一覧取得、標準 MJAI ログの検証・取込 |
| `GET /api/replays/{id}` / `/frame` / `POST /analyze` | 牌譜メタ情報、局面フレーム、AI 採点レポート |
| `PATCH /api/replays/{id}` / `DELETE /api/replays/{id}` | 名前変更・お気に入り・削除 |
| `GET /api/stats/human` | 人間プレイヤー統計、順位推移、ベスト和了 |
| `POST /api/tools/tenpai` / `/score` | オフライン 13/14 枚聴牌・向聴および点数計算 |

---

## リポジトリ構成

```text
AkaFox/
├── docs/
│   ├── DESIGN.md                     # 技術設計・報酬設計・アーキテクチャメモ
│   ├── MAPLENET_V2_PLAN.md           # MapleNet-v2 三段階階層アーキテクチャ＆難局面学習設計
│   └── RELEASE_NOTES_v0.2.0.md       # v0.2.0 リリースノート＆2,400 半荘 OOS 戦績
├── src/akafox/
│   ├── features.py                   # libriichi v4 特徴量定数・Belief 教師生成
│   ├── model.py                      # MapleNet-v1（Actor/Belief/Value）と OracleCritic
│   ├── model_v2.py                   # MapleNet-v2（38-Token 三段階階層読みアーキテクチャ）
│   ├── rule_tree.py                  # ゼロ NN 蒸留ルール木推論エンジン
│   ├── engines.py                    # libriichi arena 用 MapleNet / ONNX / Mortal エンジン
│   ├── arena.py                      # 1v3 デュプリケート評価ランナーと統計集計
│   ├── dataset.py                    # mmap シャード・ストリーミング RiichiLab データセット
│   └── playground/                   # FastAPI サーバー・InteractiveTable・牌譜・ツール
│       ├── server.py                 # HTTP / WebSocket API
│       ├── session.py                # 対局ステートマシン・視点構築
│       ├── advisor.py                # 単一モデル解析・読み予測
│       ├── registry.py               # モデル自動検出（v2/v1 ONNX & PT）・LRU キャッシュ
│       ├── calculator.py             # 聴牌・点数・配牌スコア計算
│       ├── settlement.py             # 役・符・点数精算内訳計算
│       ├── replays.py                # 牌譜ストアと replay_{import,frames,analysis,stats}.py
│       └── static/                   # `/` で配信されるビルド済みフロントエンド
├── scripts/
│   ├── train_bc_v2.py                # MapleNet-v2 Stage A/B 難局面重み付け学習
│   ├── prune_and_distill.py          # MapleNet-v2-lite (4+1+1×256) 知識蒸留
│   ├── export_maplenet_onnx.py       # FP32 / FP16 / INT8 ONNX 出力・数値検証
│   ├── eval_arena.py                 # 1v3 デュプリケート評価 CLI
│   ├── riichilab_bot.py              # RiichiLab ランク戦 WebSocket Bot クライアント
│   ├── smoke_interactive.py          # InteractiveTable 半荘スモークテスト
│   └── run_playground.py             # Playground 起動スクリプト
├── wasm/akafox-wasm/                 # ブラウザ版用 Rust WebAssembly 卓・ツールコア
├── web/                              # Playground フロントエンド（Vite + Vanilla TS + ORT Web + Vitest）
└── tests/
    ├── test_smoke.py                 # E2E モデル・学習スモークテスト
    ├── test_playground.py            # レジストリ・解析・セッション・牌譜・API テスト
    └── test_interactive_parity.py    # InteractiveTable と arena のイベント一致テスト
```

---

## 依存関係とデータ帰属表記（CC BY 4.0）

- **学習データの帰属表記（CC BY 4.0）**：公開配布されるすべての **`MapleNet-v2`** 重み（`maplenet_v2_best_actor.pt`、`akafox_maplenet_v2_small_int8.onnx`）および **`MapleNet-v2-tree`** ルール木（`rule_tree_v2_optimal.json`）は、**[`RiichiLab (riichi.dev)`](https://riichi.dev/)** の **`2026-12-13`（UTC）以降** の公開四人ランク戦牌譜アーカイブのみを使用して学習・蒸留されており、**Creative Commons Attribution 4.0 International（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）** に準拠して **`RiichiLab (riichi.dev)`** に帰属表記します。`2026-12-12` 以前のアーカイブは公開重みに一切含まれていません。
- 対局シミュレーション・特徴量エンコード・評価基盤には [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later、外部ランタイム依存として本リポジトリからは除外）を使用しています。
- ベースライン評価にはサードパーティ製 Mortal 重み（`mortal3` / `mortal4`、`assets/` は除外）を使用しています。
- 牌面アセットは [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0）です。
- 役・符・点数計算には [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）を使用しています。
- UI アイコンには [`lucide`](https://lucide.dev/)（ISC）を使用しています。

## ライセンス

本プロジェクトは **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** の下で公開されています。詳細は [LICENSE](LICENSE) を参照してください。
