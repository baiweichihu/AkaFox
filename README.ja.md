<p align="center">
  <img src="web/public/akafox-logo.svg" alt="AkaFox Logo" width="144" />
</p>

<h1 align="center">AkaFox</h1>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.zh-TW.md">繁體中文</a> · <strong>日本語</strong>
</p>

<p align="center">
  独自設計の強化学習モデル <strong>MapleNet</strong> を搭載した四人立直麻雀 AI と、対局・MJAI 牌譜検討・成績統計・オフライン計算ツールを統合したローカルワークベンチ。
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

## アーキテクチャと学習手法

- **MapleNet（`akafox.model.MapleNet`）**：約 21M パラメータのハイブリッドニューラルネット。35 個の構造化トークン（`[GLOBAL]` + 34 牌種）を入力とし、スート分離型の局所畳み込みで境界リークなく面子・搭子形を抽出した上で、Transformer の自己注意でスジ・壁・三色・ドラ連携・他家河の長距離関係をモデル化します。
- **Stage 1：マルチタスク模倣学習 & 読みモデリング（BC + Belief）**：天鳳鳳凰卓の実戦譜（`hhim8826/tenhou-houou-mjai`）を用いて 46 次元アクション空間を教師あり学習すると同時に、他家の聴牌確率・待ち分布を予測する Belief ヘッドと、最終順位点を予測する **Global Reward Predictor（GRP）** を学習します。
- **Stage 2：非対称強化学習ファインチューニング（Asymmetric PPO）**：自己対局 PPO において、学習時のみ他家手牌・王牌を除く山を参照できる **Oracle Critic** で分散を削減。さらに **GRP ポテンシャル報酬シェーピング（PBRS）** により局をまたいだ順位ベースのクレジット割当を行い、BC 事前分布への KL 制約と過去対戦相手プールを併用します。
- **Duplicate Arena 評価**：`libriichi` を用いた自動 1v3 デュプリケート評価。シードクラスタ 95% 信頼区間および和了率・放銃率・立直率・副露率・順位分布を集計します。
- **InteractiveTable（`libriichi.arena.InteractiveTable`）**：ローカルパッチで拡張した `libriichi` プリミティブ。1 意思決定ずつ進行し、4 席独立編成と任意の神視点スナップショットに対応します。同一シードで `arena.OneVsThree` とイベント単位で一致することを確認済みです。

---

## AkaFox Playground

FastAPI + WebSocket と Vanilla TypeScript + Vite で構築したローカル Web ワークベンチです。

### 主な機能

- **人間・複数 AI 対局**：4 席を自由に編成可能（人間 / **AkaFox MapleNet** / **Mortal v3・v4 ONNX** / 内蔵**牌効率ヒューリスティック**）。**一局戦**・**東風戦**・**半荘戦**に対応し、天鳳標準四麻ルール（プリセット・トビ設定あり）を採用しています。
- **アニメーション付き雀魂風卓面**：`1440×810` 固定比率スケーリングの全画面キャンバスに CC0 SVG 牌面を配置。決定論的タイムラインアニメーション（配牌・ツモ・打牌・副露・立直・鳴きカットイン・ダブロン順次精算）、5 枠ドラ/裏ドラ表示、立体点棒、役・符・点数ロール付き局精算ダイアログを備えています。
- **リアルタイム AI 解析と神視点**：
  - 左端バーで **自動和了**・**鳴きなし**・**自動ツモ切り**・**神視点**（他家手牌をその場で公開）を切替可能。
  - 左下の **AI 解析** トグルとパネルボタンを統合。ON 時は手牌上に絶対打牌確率を表示し、パネルを開くと左側にアクション確率バー、右側に他家 3 名の聴牌・待ち予測テーブルと信頼度が表示されます。
- **牌譜ライブラリ・検討・成績統計**：
  - 対局完了時および途中終了時（1 局以上完了している場合）に自動保存。標準 **MJAI ログ検証・取込**、名前変更、お気に入り登録・絞り込みに対応しています。
  - **分割型検討パネル**：**半荘サマリー**（既定で MapleNet `bc_best` による総合評価 S–F と平均配牌スコア）と **現在の局**（局切替ドロップダウン、局評価、局別配牌スコア、「この局 / 全て」切替可能な悪手リスト）を分離し、任意の打牌局面で同一の AI 解析パネルを開けます。
  - **成績統計ページ**：総合評価・平均順位・順位分布・直近 10 半荘の順位推移折れ線グラフ・主要指標に加え、和了形と牌譜リンク付きの「ベスト和了」を表示します。
- **立直麻雀ツール**：
  - **聴牌・向聴計算**：13/14 枚の向聴数、待ち牌表示、純粋な牌効率に基づく最適打牌候補（副露対応）。
  - **点数計算ツール**：自動理牌（最後の 1 枚を和了牌に固定）、ドラ・裏ドラ表示と各種状況役に対応し、局精算と同デザインの翻・符・点数モーダルを表示します。
- **4 言語 UI（i18n）と URL ルーティング**：
  - **简体中文（`zh-CN`）**・**繁體中文（`zh-TW`）**・**English（ローマ字、`en`）**・**日本語（`ja`）** に対応し、ホーム右上の設定から即時に切り替え可能です。
  - 統一 Query ルーティング（`?view=...`、`?session=...`、`?replay=...`）によりブラウザの戻る/進むがそのまま機能します。

### 操作とキーボードショートカット

- **対局中キーボード操作** *（対局右上の「卓設定」で有効化）*：
  - **打牌**：手番時は既定で一番右の切れる牌にフォーカスし、`←` / `→` で移動、`Enter` で打牌します。
  - **鳴き・特殊アクション**：`H` 和了（ロン/ツモ）、`R` 立直、`P` ポン、`C` チー、`K` カン、`N` 九種九牌、`Space` パス。
  - **複数候補ピッカー**：統合されたチー・ポン・カンボタンで候補が複数ある場合、手牌サイズの牌プレビュー付き選択ポップアップが開きます（`←` / `→` で選択、初期位置は左端、`Enter` で確定、`Esc` でキャンセル。マウス・キーボード両対応）。
  - **局精算ダイアログ**：`Enter` で確定して次局へ進みます。
- **検討・モーダル**：牌譜検討中は `←` / `→` で 1 手移動、`Esc` でモーダルやオーバーレイを閉じます。

---

## クイックスタート

### 1. インストールと Playground 起動

```bash
# Playground 依存関係をインストール（libriichi は別途外部依存として導入済みであること）
pip install -e ".[playground]"

# ローカルサーバー起動（ビルド済みフロントエンドを同梱しているため即座に動作）
python scripts/run_playground.py --port 8000
```

ブラウザで `http://127.0.0.1:8000` を開きます。サーバーは MapleNet のチェックポイント（`runs/**/*_actor.pt`、`ckpt_*.pt`）と ONNX モデル（`runs|assets/**/*.onnx`）を自動検出し、LRU キャッシュで遅延ロードします。

> **学習済み重み（`v0.1.0`）**：[GitHub Releases (`v0.1.0`)](https://github.com/baiweichihu/AkaFox/releases/tag/v0.1.0) から `bc_best_actor.pt` をダウンロードし、`runs/bc_maplenet_full_4090/bc_best_actor.pt` に配置すると自動で認識されます。

### 2. 学習・評価・テスト

```bash
# Python スモークテスト・ユニットテスト
python tests/test_smoke.py
pytest tests/

# InteractiveTable で半荘 1 戦を通して検証（視点分離・神視点チェック含む）
python scripts/smoke_interactive.py --seed 20261213

# 1v3 デュプリケート評価
python scripts/eval_arena.py --champion-onnx assets/mortal3/mortal.onnx --num-games 20
```

単一 RTX 2080 Ti クラスタ向け学習スクリプトは [scripts/cluster/README.md](scripts/cluster/README.md) を参照してください。

### 3. フロントエンド開発とテスト

フロントエンドは Vite + Vanilla TypeScript 製で、`src/akafox/playground/static/` に直接ビルドされます。

```bash
cd web
npm install
npm test             # Vitest ユニットテスト（アニメーションタイムライン & 4言語 i18n 整合性）
npm run build        # tsc --noEmit && vite build -> ../src/akafox/playground/static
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

サーバー側の保証：
- **視点分離**：`god_view` が OFF の間は他家手牌・山・裏ドラ表示牌のキー自体をレスポンスから除外します。
- **解析整合性**：AI 解析の確率分布は実際の着手と同じ合法手マスク済み logits から算出し、MapleNet Belief ヘッド（`tenpai` / `waits`）をそのまま出力します。

---

## リポジトリ構成

```text
AkaFox/
├── docs/
│   └── DESIGN.md                     # 技術設計・報酬設計・アーキテクチャメモ
├── src/akafox/
│   ├── features.py                   # libriichi v4 特徴量定数・Belief 教師生成
│   ├── grp.py                        # Global Reward Predictor と PBRS ポテンシャル計算
│   ├── model.py                      # MapleNet（Actor/Belief/Value）と OracleCritic
│   ├── engines.py                    # libriichi arena 用 MapleNet / Mortal ONNX エンジン
│   ├── arena.py                      # 1v3 デュプリケート評価ランナーと統計集計
│   ├── dataset.py                    # mmap シャード・ストリーミング Parquet データセット
│   ├── ppo.py                        # 自己対局収集・GRP PBRS・PPO 更新器
│   └── playground/                   # FastAPI サーバー・InteractiveTable・牌譜・ツール
│       ├── server.py                 # HTTP / WebSocket API
│       ├── session.py                # 対局ステートマシン・視点構築
│       ├── advisor.py                # 単一モデル解析・読み予測
│       ├── registry.py               # モデル自動検出・LRU キャッシュ
│       ├── calculator.py             # 聴牌・点数・配牌スコア計算
│       ├── settlement.py             # 役・符・点数精算内訳計算
│       ├── replays.py                # 牌譜ストアと replay_{import,frames,analysis,stats}.py
│       └── static/                   # `/` で配信されるビルド済みフロントエンド
├── scripts/
│   ├── extract_dataset.py            # マルチプロセス 46 アクション + Oracle + Belief + GRP 抽出
│   ├── train_{grp,bc,ppo}.py         # GRP / Stage 1 BC / Stage 2 PPO 学習スクリプト
│   ├── eval_arena.py                 # 1v3 デュプリケート評価 CLI
│   ├── smoke_interactive.py          # InteractiveTable 半荘スモークテスト
│   ├── run_playground.py             # Playground 起動スクリプト
│   └── cluster/                      # RTX 2080 Ti 単一 GPU パイプラインスクリプト
├── patches/
│   └── libriichi-interactive-table.patch  # ローカル libriichi パッチ（`third_party/` は除外）
├── web/                              # Playground フロントエンド（Vite + Vanilla TS + Vitest）
│   ├── public/
│   │   ├── akafox-logo.svg           # 公式 AkaFox ブランド・アバター SVG ロゴ
│   │   └── tiles/                    # CC0 SVG 牌画像
│   └── src/
│       ├── game/                     # 決定論的タイムラインとテスト
│       ├── i18n/                     # 4 言語 UI・用語翻訳（zh-CN/zh-TW/en/ja）
│       ├── store/                    # Query ルーターとモジュール化ストア
│       ├── styles/                   # テーマ・モーション定義 CSS
│       └── views/                    # ホーム・対局・牌譜検討・統計・ツール・モーダル
└── tests/
    ├── test_smoke.py                 # E2E モデル・学習スモークテスト
    ├── test_playground.py            # レジストリ・解析・セッション・牌譜・API テスト
    └── test_interactive_parity.py    # InteractiveTable と arena のイベント一致テスト
```

---

## 依存関係とクレジット

- 対局シミュレーション・特徴量エンコード・評価基盤には [`libriichi`](https://github.com/Equim-chan/Mortal)（AGPL-3.0-or-later、外部ランタイム依存として本リポジトリからは除外）を使用しています。
- ベースライン評価にはサードパーティ製 Mortal 重み（`mortal3` / `mortal4`、`assets/` は除外）を使用しています。
- 牌面アセットは [`FluffyStuff/riichi-mahjong-tiles`](https://github.com/FluffyStuff/riichi-mahjong-tiles)（CC0 1.0）です。
- 役・符・点数計算には [`mahjong`](https://github.com/MahjongRepository/mahjong)（MIT）を使用しています。
- UI アイコンには [`lucide`](https://lucide.dev/)（ISC）を使用しています。

## ライセンス

本プロジェクトは **GNU Affero General Public License v3.0 or later（`AGPL-3.0-or-later`）** の下で公開されています。詳細は [LICENSE](LICENSE) を参照してください。
