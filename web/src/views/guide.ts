/** Plain README-style documentation modals (scoped to Product or Tools, 4 locales). */

import { closeOverlayAnimated } from "../components/shell";
import { h } from "../dom";
import { getLocale, type Locale, t } from "../i18n";
import { lucideEl, X } from "../icons";
import { closeGuide, ui } from "../store";

const REPO_URL = "https://github.com/baiweichihu/AkaFox";
const RELEASE_URL = "https://github.com/baiweichihu/AkaFox/releases";

interface DocBullets {
  lead: string;
  body: string;
}

interface ProductCopy {
  intro: string;
  featuresTitle: string;
  features: DocBullets[];
  rulesTitle: string;
  rulesP1: string;
  rulesP2: string;
  openingTitle: string;
  openingIntro: string;
  openingBullets: DocBullets[];
  repoTitle: string;
  repoLead: string;
  releaseLead: string;
  releaseText: string;
  releaseSuffix: string;
}

const PRODUCT_DOCS: Record<Locale, ProductCopy> = {
  "zh-CN": {
    intro:
      "AkaFox 是基于自主研发的立直麻将神经网络架构 MapleNet-v2（38-Token 三段式分层读牌架构：对手感知 → 攻防态势软门控 → 三通路出牌决策，提供 8.42 MB INT8 轻量部署版 MapleNet-v2-lite 与 22.3M 满血版）打造的本地对弈、牌谱复盘与立直麻将计算实验平台。",
    featuresTitle: "主要功能",
    features: [
      { lead: "人机与 AI 对弈", body: "：自由配置四家座位（人类玩家 / AkaFox / Mortal ONNX / 启发式），支持局内实时上帝视角、单模型分析面板与听牌读牌预测。" },
      { lead: "历史牌谱与复盘", body: "：完赛后自动存档，亦支持导入标准 MJAI 格式牌谱。可分小局单步回放、联动切换四家视角，并由 AI 考官逐手给出综合评级（S–F）、恶手清单与初始手牌评分。" },
      { lead: "工具箱", body: "：提供 13/14 张牌的向听数、听牌最优切法与待牌查询，以及支持副露和宝牌/里宝牌的和牌番符点数计算。" },
    ],
    rulesTitle: "默认规则与快捷操作",
    rulesP1:
      "采用天凤原生四麻规则（有食断、赤宝牌 5m/5p/5s 各 1 枚、双倍役满封顶为单倍、无切上满贯）。复盘模式中支持 ←/→ 单步跳转，弹窗界面均支持 Esc 关闭。",
    rulesP2:
      "局内可在右上角「牌桌设置」中开启「启用键盘操作」：轮到切牌时默认聚焦最右侧手牌，使用 ←/→ 切换选牌、Enter 切牌；动作快捷键为 H（和了）、R（立直）、P（碰）、C（吃）、K（杠）、N（九种九牌）、Space（过）；小局结算面板亦支持按 Enter 确认继续。当吃/碰/杠存在多种候选组合时，会弹出组合选择框，同样支持 ←/→ 与 Enter 确认（默认最左侧候选）或 Esc 取消。",
    openingTitle: "复盘初始手牌评分说明",
    openingIntro:
      "复盘右侧面板展示的「初始手牌评分」（0–100 分）仅针对该视角玩家每小局的 13 张起手配牌、初始宝牌指示牌与场风/自风独立计算，「整局概览」中的平均初始手牌评分为整场各小局初始手牌评分的算术平均值。单局按以下四项求和并截断至 [0, 100]：",
    openingBullets: [
      { lead: "基础向听分", body: "：计算 13 张配牌的综合向听数 s（含一般形、七对子、国士无双），得分为 max(0, 76 − 12 × s)（0 向听 76 分，1 向听 64 分，2 向听 52 分，3 向听 40 分，4 向听 28 分，5 向听 16 分，6 向听 4 分）。" },
      { lead: "有效进张效率分（最高 +14 分）", body: "：统计 34 种牌中所有能减少向听数的剩余可用枚数总和 u（扣除自身手牌与已翻宝牌指示牌），得分为 min(14, u / 56 × 14)。" },
      { lead: "打点潜力加分（两项合计最高 +22 分）", body: "：每张宝牌或赤宝牌加 4.5 分（赤五兼宝牌时叠加计算，单项上限 +18 分）；三元牌与场风/自风役牌每组对子加 3 分、暗刻加 5 分（连风牌按两份计，单项上限 +10 分）。" },
      { lead: "孤张字牌扣分（最多 −6 分）", body: "：每张既非对子/刻子也非宝牌的孤立字牌扣 1.2 分。" },
    ],
    repoTitle: "项目仓库与版本信息",
    repoLead: "GitHub 仓库：",
    releaseLead: "Release 版本：",
    releaseText: "v0.2.0 — 下载与更新日志请见 ",
    releaseSuffix: "。",
  },
  "zh-TW": {
    intro:
      "AkaFox 是基於自主研發的立直麻將神經網路架構 MapleNet-v2（38-Token 三段式分層讀牌架構：對手感知 → 攻防態勢軟門控 → 三通路出牌決策，提供 8.42 MB INT8 輕量部署版 MapleNet-v2-lite 與 22.3M 滿血版）打造的本地對弈、牌譜覆盤與立直麻將計算實驗平台。",
    featuresTitle: "主要功能",
    features: [
      { lead: "人機與 AI 對弈", body: "：自由配置四家座位（人類玩家 / AkaFox / Mortal ONNX / 啟發式），支援局內即時上帝視角、單模型分析面板與聽牌讀牌預測。" },
      { lead: "歷史牌譜與覆盤", body: "：完賽後自動存檔，亦支援匯入標準 MJAI 格式牌譜。可分小局單步回放、聯動切換四家視角，並由 AI 考官逐手給出綜合評級（S–F）、惡手清單與初始手牌評分。" },
      { lead: "工具箱", body: "：提供 13/14 張牌的向聽數、聽牌最優切法與待牌查詢，以及支援副露和寶牌/裡寶牌的和牌番符點數計算。" },
    ],
    rulesTitle: "預設規則與快捷操作",
    rulesP1:
      "採用天鳳原生四麻規則（有食斷、赤寶牌 5m/5p/5s 各 1 枚、雙倍役滿封頂為單倍、無切上滿貫）。覆盤模式中支援 ←/→ 單步跳轉，彈窗介面均支援 Esc 關閉。",
    rulesP2:
      "局內可在右上角「牌桌設定」中開啟「啟用鍵盤操作」：輪到切牌時預設聚焦最右側手牌，使用 ←/→ 切換選牌、Enter 切牌；動作快捷鍵為 H（和了）、R（立直）、P（碰）、C（吃）、K（槓）、N（九種九牌）、Space（過）；小局結算面板亦支援按 Enter 確認繼續。當吃/碰/槓存在多種候選組合時，會彈出組合選擇框，同樣支援 ←/→ 與 Enter 確認（預設最左側候選）或 Esc 取消。",
    openingTitle: "覆盤初始手牌評分說明",
    openingIntro:
      "覆盤右側面板展示的「初始手牌評分」（0–100 分）僅針對該視角玩家每小局的 13 張起手配牌、初始寶牌指示牌與場風/自風獨立計算，「整局概覽」中的平均初始手牌評分為整場各小局初始手牌評分的算術平均值。單局按以下四項求和並截斷至 [0, 100]：",
    openingBullets: [
      { lead: "基礎向聽分", body: "：計算 13 張配牌的綜合向聽數 s（含一般形、七對子、國士無雙），得分為 max(0, 76 − 12 × s)（0 向聽 76 分，1 向聽 64 分，2 向聽 52 分，3 向聽 40 分，4 向聽 28 分，5 向聽 16 分，6 向聽 4 分）。" },
      { lead: "有效進張效率分（最高 +14 分）", body: "：統計 34 種牌中所有能減少向聽數的剩餘可用枚數總和 u（扣除自身手牌與已翻寶牌指示牌），得分為 min(14, u / 56 × 14)。" },
      { lead: "打點潛力加分（兩項合計最高 +22 分）", body: "：每張寶牌或赤寶牌加 4.5 分（赤五兼寶牌時疊加計算，單項上限 +18 分）；三元牌與場風/自風役牌每組對子加 3 分、暗刻加 5 分（連風牌按兩份計，單項上限 +10 分）。" },
      { lead: "孤張字牌扣分（最多 −6 分）", body: "：每張既非對子/刻子也非寶牌的孤立字牌扣 1.2 分。" },
    ],
    repoTitle: "專案倉庫與版本資訊",
    repoLead: "GitHub 倉庫：",
    releaseLead: "Release 版本：",
    releaseText: "v0.2.0 — 下載與更新日誌請見 ",
    releaseSuffix: "。",
  },
  en: {
    intro:
      "AkaFox is a local & browser-WASM Riichi Mahjong workbench powered by MapleNet-v2 (a 38-Token 3-stage hierarchical reading architecture with opponent threat/tenpai perception, Push/Pivot/Fold soft stance gating, and 3-pathway decision heads, shipping as the 8.42 MB INT8 ONNX MapleNet-v2-lite and a 22.3M FP32 full model) for playing against AI, reviewing MJAI replays, and calculating hand efficiency and scores.",
    featuresTitle: "Key Features",
    features: [
      { lead: "Human & AI Matches", body: ": Freely configure all four seats (Human / AkaFox / Mortal ONNX / Heuristic) with live God View, single-model AI analysis overlay, and opponent wait predictions." },
      { lead: "Replay Library & Review", body: ": Completed games are saved automatically, and standard MJAI logs can be imported. Scrub step-by-step per kyoku, switch perspectives, and run AI examiner grading (S–F), blunder lists, and Haipai scores." },
      { lead: "Toolbox", body: ": 13/14-tile Tenpai & Shanten calculator with optimal discard efficiency, plus a full Yaku/Han/Fu/Point calculator supporting melds and Dora/Ura indicators." },
    ],
    rulesTitle: "Rules & Keyboard Controls",
    rulesP1:
      "Uses native 4-player Tenhou rules (Kuitan, one Aka 5 per suit, single-Yakuman cap, no Kiriage Mangan). Replays support ←/→ step navigation; Esc closes modals.",
    rulesP2:
      "Enable Keyboard Controls in in-game Table Settings: defaults to the rightmost discardable tile each turn, with ←/→ to move focus and Enter to discard; call hotkeys are H (Agari), R (Riichi), P (Pon), C (Chi), K (Kan), N (Kyuushu), and Space (Pass). Enter also confirms the kyoku settlement dialog. When Chi/Pon/Kan has multiple options, a Majsoul-style picker pops up with ←/→ + Enter (defaulting to the leftmost choice) or Esc to cancel.",
    openingTitle: "Opening Hand (Haipai) Score Formula",
    openingIntro:
      "The Haipai Score (0–100) shown in Replay Review evaluates each seat's initial 13-tile opening hand together with the initial Dora indicator, Bakaze, and Jikaze. The Match Overview shows the arithmetic mean across all kyokus. Per-kyoku score is the sum of four terms clamped to [0, 100]:",
    openingBullets: [
      { lead: "Base Shanten", body: ": Combined standard / Chiitoitsu / Kokushi shanten s gives max(0, 76 − 12 × s) (0-shanten: 76, 1: 64, 2: 52, 3: 40, 4: 28, 5: 16, 6: 4)." },
      { lead: "Ukeire Efficiency (up to +14)", body: ": Sum of remaining tiles u across all 34 types that reduce shanten (excluding own hand and flipped Dora indicator), scored as min(14, u / 56 × 14)." },
      { lead: "Value Potential (combined cap +22)", body: ": +4.5 per Dora or Aka Dora (stacks if Aka 5 is also Dora, capped at +18); +3 per Yakuhai pair and +5 per Yakuhai triplet across Dragons, Bakaze, and Jikaze (Double Wind counted twice, capped at +10)." },
      { lead: "Isolated Honor Penalty (up to −6)", body: ": −1.2 per single non-Dora honor tile." },
    ],
    repoTitle: "Repository & Releases",
    repoLead: "GitHub Repository: ",
    releaseLead: "Release: ",
    releaseText: "v0.2.0 — Downloads and changelogs are available at ",
    releaseSuffix: ".",
  },
  ja: {
    intro:
      "AkaFox は独自設計の立直麻雀ニューラルネット MapleNet-v2（38-Token 三段階階層読みアーキテクチャ：他家聴牌・危険度知覚 → 攻守姿勢ソフトゲート → 三経路打牌決定、8.42 MB INT8 軽量版 MapleNet-v2-lite および 22.3M FP32 フルモデル）を基盤とした、ローカル＆ブラウザ WASM 対局・牌譜検討・計算ツール統合プラットフォームです。",
    featuresTitle: "主な機能",
    features: [
      { lead: "人間・AI 対局", body: "：4席を自由に編成（人間 / AkaFox / Mortal ONNX / 牌効率）でき、神視点・AI 解析オーバーレイ・他家待ち予測をリアルタイム利用できます。" },
      { lead: "牌譜一覧と検討", body: "：完了した対局を自動保存し、標準 MJAI ログの取込にも対応。局ごとの1手再生、4家視点切替、AI 採点（S–F）・悪手リスト・配牌スコアを確認できます。" },
      { lead: "ツール", body: "：13/14枚の聴牌・向聴・最適打牌計算と、副露・ドラ/裏ドラ対応の翻・符・点数計算を備えています。" },
    ],
    rulesTitle: "基本ルールとキーボード操作",
    rulesP1:
      "天鳳標準四麻ルール（喰いタンあり・赤5各1枚・ダブル役満なし・切り上げ満貫なし）を採用しています。牌譜検討では ←/→ で1手移動、Esc でモーダルを閉じられます。",
    rulesP2:
      "対局中の「卓設定」で「キーボード操作」を ON にすると、打牌時はデフォルトで一番右の牌にフォーカスし ←/→ で選択・Enter で打牌できます。鳴き等のキーは H（和了）・R（立直）・P（ポン）・C（チー）・K（カン）・N（九種九牌）・Space（パス）、局精算の確定も Enter で可能です。候補が複数あるチー/ポン/カンは選択ポップアップが開き、←/→ と Enter（初期位置は左端）または Esc で操作できます。",
    openingTitle: "牌譜検討・配牌スコアの算出式",
    openingIntro:
      "検討パネルの「配牌スコア」（0–100点）は、各局の配牌13枚・初期ドラ表示牌・場風・自風のみから独立算出されます。「半荘サマリー」の平均配牌スコアは全局の算術平均です。単局は以下の4項の合計を [0, 100] に丸めて算出します：",
    openingBullets: [
      { lead: "基礎向聴点", body: "：13枚配牌の総合向聴数 s（通常形・七対子・国士無双）に対し max(0, 76 − 12 × s)（0向聴 76点、1向聴 64点、2向聴 52点、3向聴 40点、4向聴 28点、5向聴 16点、6向聴 4点）。" },
      { lead: "有効牌効率点（最大 +14 点）", body: "：向聴数を進める34種すべての残り有効枚数合計 u（自手牌とドラ表示牌を控除）に対し min(14, u / 56 × 14)。" },
      { lead: "打点ポテンシャル（合算上限 +22 点）", body: "：ドラ・赤ドラ1枚につき +4.5 点（赤5がドラ兼任なら重複加算、上限 +18 点）。三元牌・場風・自風の対子 +3 点、暗刻 +5 点（連風牌は2重カウント、上限 +10 点）。" },
      { lead: "孤立字牌ペナルティ（最大 −6 点）", body: "：対子/刻子でもドラでもない孤立字牌1枚につき −1.2 点。" },
    ],
    repoTitle: "リポジトリとリリース",
    repoLead: "GitHub リポジトリ：",
    releaseLead: "リリース版：",
    releaseText: "v0.2.0 — ダウンロードと変更履歴は ",
    releaseSuffix: " を参照してください。",
  },
};

interface ToolsCopy {
  title: string;
  intro: string;
  sec1Title: string;
  sec1: DocBullets[];
  sec2Title: string;
  sec2: DocBullets[];
}

const TOOLS_DOCS: Record<Locale, ToolsCopy> = {
  "zh-CN": {
    title: "立直麻将工具箱 · 使用说明",
    intro: "本页提供「听牌 / 何切」与「和牌算点」两项离线计算工具，均严格基于天凤四麻规则计算。",
    sec1Title: "1. 听牌与向听计算（支持 13 / 14 张）",
    sec1: [
      { lead: "输入 13 张等效牌", body: "：若已听牌，将显示「听牌」及所听的全部待牌；若尚未听牌，仅计算并显示当前向听数（如一向听、两向听）。" },
      { lead: "输入 14 张等效牌", body: "：首先判断是否已经构成和牌型（若已和牌则直接提示「已和牌」，不再给出何切）；否则仅基于理论牌效率，输出最优切法（存在并列最优时会一并列出；若切后听牌，将附带所听待牌）。" },
      { lead: "副露选择", body: "：切换添加目标为「副露」并选择「吃 / 碰 / 明杠 / 暗杠」后点击牌面即可添加，副露会自动紧贴显示在手牌右侧。选择「吃」时仅保留可作为顺子最小张的 1–7 数牌。" },
    ],
    sec2Title: "2. 和牌算点计算器",
    sec2: [
      { lead: "和牌张规则", body: "：前 13 张有效牌会自动理牌排序，最后填入的第 14 张固定孤立于最右侧作为和牌张（无需单独切换和牌张入口）。" },
      { lead: "宝牌与里宝牌", body: "：通过上方「宝牌指示」「里宝牌指示」目标按钮点选对应指示牌，各最多 5 张；点击已填入的牌可移除。" },
      { lead: "场况设置", body: "：支持配置场风、自风、本场、供托以及自摸 / 立直 / 双立直 / 一发 / 岭上 / 抢杠 / 海底 / 河底 / 天地和，自动计算役种、番符与各方应付点数。" },
    ],
  },
  "zh-TW": {
    title: "立直麻將工具箱 · 使用說明",
    intro: "本頁提供「聽牌 / 何切」與「和牌算點」兩項離線計算工具，均嚴格基於天鳳四麻規則計算。",
    sec1Title: "1. 聽牌與向聽計算（支援 13 / 14 張）",
    sec1: [
      { lead: "輸入 13 張等效牌", body: "：若已聽牌，將顯示「聽牌」及所聽的全部待牌；若尚未聽牌，僅計算並顯示目前向聽數（如一向聽、兩向聽）。" },
      { lead: "輸入 14 張等效牌", body: "：首先判斷是否已經構成和牌型（若已和牌則直接提示「已和牌」，不再給出何切）；否則僅基於理論牌效率，輸出最優切法（存在並列最優時會一併列出；若切後聽牌，將附帶所聽待牌）。" },
      { lead: "副露選擇", body: "：切換新增目標為「副露」並選擇「吃 / 碰 / 明槓 / 暗槓」後點擊牌面即可新增，副露會自動緊貼顯示在手牌右側。選擇「吃」時僅保留可作為順子最小張的 1–7 數牌。" },
    ],
    sec2Title: "2. 和牌算點計算器",
    sec2: [
      { lead: "和牌張規則", body: "：前 13 張有效牌會自動理牌排序，最後填入的第 14 張固定孤立於最右側作為和牌張（無需單獨切換和牌張入口）。" },
      { lead: "寶牌與裡寶牌", body: "：透過上方「寶牌指示」「裡寶牌指示」目標按鈕點選對應指示牌，各最多 5 張；點擊已填入的牌可移除。" },
      { lead: "場況設定", body: "：支援配置場風、自風、本場、供托以及自摸 / 立直 / 雙立直 / 一發 / 嶺上 / 搶槓 / 海底 / 河底 / 天地和，自動計算役種、番符與各方應付點數。" },
    ],
  },
  en: {
    title: "Riichi Mahjong Toolbox · Guide",
    intro: "Offline Tenpai/Shanten and Score calculators following standard 4-player Tenhou rules.",
    sec1Title: "1. Tenpai & Shanten (13 / 14 Tiles)",
    sec1: [
      { lead: "13 Effective Tiles", body: ": Lists all waits when Tenpai, or reports the current shanten count." },
      { lead: "14 Effective Tiles", body: ": Checks Agari first; otherwise outputs all efficiency-optimal discards (plus waits if Tenpai after discarding)." },
      { lead: "Melds", body: ": Switch target to Meld and pick Chi / Pon / Minkan / Ankan, then click a tile to append it next to the hand. Chi restricts the palette to 1–7 suited tiles." },
    ],
    sec2Title: "2. Score Calculator",
    sec2: [
      { lead: "Agari Tile Rule", body: ": The first 13 tiles are sorted automatically; the 14th entered tile is pinned on the right as the winning tile." },
      { lead: "Dora & Ura Indicators", body: ": Switch target to Dora Ind. or Ura Ind. (up to 5 each); click any entered tile to remove it." },
      { lead: "Hand Conditions", body: ": Configure Bakaze, Jikaze, Honba, Riichi sticks, and flags (Tsumo, Riichi, Daburu, Ippatsu, Rinshan, Chankan, Haitei, Houtei, Tenhou, Chiihou) to compute Yaku, Han, Fu, and payments." },
    ],
  },
  ja: {
    title: "立直麻雀ツール · 使い方",
    intro: "天鳳四麻ルールに準拠した「聴牌 / 何切る」と「点数計算」の2つのオフラインツールを提供します。",
    sec1Title: "1. 聴牌・向聴計算（13 / 14 枚対応）",
    sec1: [
      { lead: "13 枚入力時", body: "：聴牌していれば待ち牌一覧を表示し、未聴牌なら向聴数を表示します。" },
      { lead: "14 枚入力時", body: "：まず和了形かを判定し、未和了なら純粋な牌効率で最善の打牌候補をすべて表示します（聴牌する場合は待ち牌も表示）。" },
      { lead: "副露入力", body: "：対象を「副露」に切替え「チー / ポン / 明槓 / 暗槓」を選んで牌をクリックすると手牌右側に並びます。チー選択時は1–7の数牌のみ表示されます。" },
    ],
    sec2Title: "2. 点数計算ツール",
    sec2: [
      { lead: "和了牌ルール", body: "：最初の13枚は自動で理牌され、最後に入力した14枚目が自動的に右端の和了牌になります。" },
      { lead: "ドラ・裏ドラ表示", body: "：「ドラ表示」「裏ドラ表示」を選んで各最大5枚まで追加でき、クリックで削除できます。" },
      { lead: "状況設定", body: "：場風・自風・本場・供託およびツモ / 立直 / ダブル立直 / 一発 / 嶺上 / 槍槓 / 海底 / 河底 / 天和 / 地和を指定して役・翻・符・点数を計算します。" },
    ],
  },
};

function renderBullets(items: DocBullets[]): HTMLElement {
  return h(
    "ul",
    {},
    ...items.map((item) => h("li", {}, h("b", { text: item.lead }), item.body)),
  );
}

function productReadme(): HTMLElement {
  const doc = PRODUCT_DOCS[getLocale()];
  return h(
    "article",
    { class: "readme-doc" },
    h("h1", { text: "AkaFox Playground" }),
    h("p", { text: doc.intro }),
    h("h2", { text: doc.featuresTitle }),
    renderBullets(doc.features),
    h("h2", { text: doc.rulesTitle }),
    h("p", { text: doc.rulesP1 }),
    h("p", { text: doc.rulesP2 }),
    h("h2", { text: doc.openingTitle }),
    h("p", { text: doc.openingIntro }),
    renderBullets(doc.openingBullets),
    h("h2", { text: doc.repoTitle }),
    h(
      "ul",
      {},
      h(
        "li",
        {},
        h("b", { text: doc.repoLead }),
        h("a", {
          class: "readme-link",
          text: REPO_URL,
          attrs: { href: REPO_URL, target: "_blank", rel: "noopener noreferrer" },
        }),
      ),
      h(
        "li",
        {},
        h("b", { text: doc.releaseLead }),
        doc.releaseText,
        h("a", {
          class: "readme-link",
          text: "GitHub Releases",
          attrs: { href: RELEASE_URL, target: "_blank", rel: "noopener noreferrer" },
        }),
        doc.releaseSuffix,
      ),
    ),
  );
}

function toolsReadme(): HTMLElement {
  const doc = TOOLS_DOCS[getLocale()];
  return h(
    "article",
    { class: "readme-doc" },
    h("h1", { text: doc.title }),
    h("p", { text: doc.intro }),
    h("h2", { text: doc.sec1Title }),
    renderBullets(doc.sec1),
    h("h2", { text: doc.sec2Title }),
    renderBullets(doc.sec2),
  );
}

export function guideModal(): HTMLElement | null {
  if (!ui.guideOpen) return null;
  const isTools = ui.guideScope === "tools";
  let overlay!: HTMLElement;
  const dismiss = (): void => closeOverlayAnimated(overlay, closeGuide);

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) dismiss();
        },
      },
    },
    h(
      "div",
      { class: "modal guide-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: isTools ? t("guide.toolsTitle") : t("guide.aboutTitle") }),
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: t("common.closeEsc"),
            attrs: { type: "button", "aria-label": t("common.close") },
            on: { click: dismiss },
          },
          lucideEl(X, 16, 2),
        ),
      ),
      h("div", { class: "modal-body guide-doc-body" }, isTools ? toolsReadme() : productReadme()),
    ),
  );
  return overlay;
}
