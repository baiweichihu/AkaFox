/** Wire types mirroring `session.client_state()` and `arena.InteractiveTable`. */

export type SeatKind = "human" | "model" | "tsumogiri";
export type Status = "acting" | "waiting_human" | "settlement" | "ended";
export type RuleValue = boolean | string | number;
export type RuleMap = Record<string, RuleValue>;

export interface ModelSpec {
  model_id: string;
  label: string;
  kind: string;
  obs_version: number;
  size_mb: number;
}

export interface RuleFieldOption {
  value: RuleValue;
  label: string;
  description?: string;
}

export interface RuleField {
  key: string;
  label: string;
  kind: "bool" | "number" | "select";
  default: RuleValue;
  description?: string;
  min?: number;
  max?: number;
  step?: number;
  options?: RuleFieldOption[];
  enforced?: boolean;
}

export interface RuleSetSpec {
  id: string;
  label: string;
  description: string;
  rules: RuleMap;
}

export interface Config {
  models: ModelSpec[];
  loaded: string[];
  speeds: string[];
  seat_kinds: string[];
  obs_version: number;
  default_speed: string;
  rule_sets: RuleSetSpec[];
  rule_fields: RuleField[];
  default_rule_set: string;
  enforced_rules: string[];
}

export interface KawaItem {
  tile: string;
  is_tedashi: boolean;
  is_riichi: boolean;
  is_dora: boolean;
  called: { consumed: string[]; target: string } | null;
  kan: string[] | null;
}

export interface MeldDetail {
  type: "chi" | "pon" | "daiminkan" | "kakan" | "ankan";
  tiles: string[];
  called: string | null;
  /** Discarder relative to the caller: 1 = right, 2 = across, 3 = left. */
  from_rel: number | null;
}

export interface PlayerView {
  player_id: number;
  kawa: (KawaItem | null)[];
  fuuro: string[][];
  ankan: string[];
  /** Closed tile count, so standing hands can be drawn without revealing tiles. */
  tehai_count?: number;
  /** True when that seat is holding a freshly drawn tile (a small gap is drawn). */
  has_tsumo?: boolean;
  melds_detail?: MeldDetail[];
  riichi_declared: boolean;
  riichi_accepted: boolean;
  last_tedashi: string | null;
  riichi_sutehai: string | null;
}

export interface HiddenPlayer {
  player_id: number;
  tehai: number[];
  akas: number[];
  shanten: number;
  waits: number[];
  at_furiten: boolean;
  last_tsumo?: string | null;
}

export interface Hidden {
  players: HiddenPlayer[];
  /** Wall in real draw order (last element is the next tile to be drawn). */
  yama: string[];
  rinshan: string[];
  dora_indicators_remaining: string[];
  ura_indicators: string[];
  haipai: string[][];
}

export interface Board {
  viewer: number;
  kyoku: number;
  honba: number;
  kyotaku: number;
  bakaze: string;
  jikaze: string;
  is_all_last: boolean;
  oya: number;
  scores: number[];
  tiles_left: number;
  dora_indicators: string[];
  self_tehai: number[];
  self_akas: number[];
  self_shanten: number;
  self_waits: number[];
  self_at_furiten: boolean;
  self_can_riichi: boolean;
  players: PlayerView[];
  ended: boolean;
  tsumo_actor: number;
  self_tsumo?: string | null;
  hidden?: Hidden;
  revealed?: HiddenPlayer[];
}

export interface MjaiAction {
  type: string;
  actor?: number;
  pai?: string;
  tsumogiri?: boolean;
  consumed?: string[];
  target?: number;
  [key: string]: unknown;
}

export interface LegalAction {
  action: number;
  kind: string;
  label: string;
  mjai: MjaiAction;
}

export interface HumanTurn {
  player_id: number;
  actions: LegalAction[];
  kan_options: { tile: string; mjai: MjaiAction }[];
  can_pass: boolean;
  is_tsumogiri_only: boolean;
  /** Action indices of discards that keep the hand tenpai for riichi. */
  riichi_discards?: number[];
}

export interface TopKEntry {
  action: number;
  label: string;
  kind: string;
  p: number;
  consumed?: string[];
}

export type StanceKind = "push" | "pivot" | "fold";

export interface Stance {
  push: number;
  pivot: number;
  fold: number;
  dominant: StanceKind;
}

export interface Belief {
  tenpai: number[];
  /** (3, 34) multi-label probabilities, indexed by opponent then tile id. */
  waits: number[][];
  /** Optional MapleNet-v2 per-opponent composite threat score in [0, 1]. */
  threat?: number[];
  /** Optional MapleNet-v2 per-opponent hand progression score in [0, 1]. */
  progress?: number[];
}

export interface PolicyEval {
  model_id: string;
  label: string;
  kind: string;
  is_akafox: boolean;
  argmax: number;
  probs: number[];
  mask: boolean[];
  topk: TopKEntry[];
  belief: Belief | null;
  stance?: Stance | null;
}

export interface Consensus {
  top_action: number;
  label: string;
  p: number;
  agreement: number;
  consensus_action: number;
  divergent: { action: number; label: string; spread: number }[];
}

export interface AdvisorPayload {
  available: boolean;
  reason?: string;
  error?: string;
  player_id?: number;
  opponents?: number[];
  models?: PolicyEval[];
  consensus?: Consensus | null;
  belief?: Belief | null;
  stance?: Stance | null;
  model_id?: string;
}

export interface SeatInfo {
  player_id: number;
  kind: SeatKind;
  model_id: string | null;
  label: string;
}

export interface SettlementYaku {
  name: string;
  han: number;
}

export interface SettlementMeld {
  type: "chi" | "pon" | "daiminkan" | "kakan" | "shouminkan" | "ankan";
  tiles: string[];
  called: string | null;
  from_rel: number | null;
}

export interface SettlementWin {
  actor: number;
  target: number;
  is_tsumo: boolean;
  is_dealer: boolean;
  win_tile: string;
  closed: string[];
  melds: SettlementMeld[];
  deltas: number[];
  dora_indicators: string[];
  ura_indicators: string[];
  riichi: boolean;
  double_riichi: boolean;
  yaku: SettlementYaku[];
  fu_details?: { name: string; fu: number }[];
  han: number | null;
  fu: number | null;
  yaku_level: string;
  level_cn: string;
  points: { main: number; additional: number; total: number } | null;
  error: string | null;
}

export interface SettlementTransfer {
  from: number;
  to: number;
  amount: number;
  kind: "ron" | "tsumo" | "noten" | "nagashi" | string;
}

export interface RyukyokuHand {
  player_id: number;
  reason: "kyuushu" | "tenpai" | string;
  closed: string[];
  melds: SettlementMeld[];
}

export interface Settlement {
  id: string;
  kind: "hora" | "ryukyoku";
  kyoku: number;
  honba: number;
  kyotaku: number;
  bakaze: string;
  oya: number;
  scores_before: number[];
  scores_after: number[];
  deltas: number[];
  wins: SettlementWin[];
  ryukyoku_deltas: number[] | null;
  ryukyoku_reason?: string;
  ryukyoku_hands?: RyukyokuHand[];
  transfers?: SettlementTransfer[];
  riichi_deposits?: number[];
  pot_collected?: { actor: number; amount: number } | null;
}

export interface FinalRankEntry {
  rank: number;
  player_id: number;
  label: string;
  score: number;
  delta: number;
}

export interface FinalResult {
  rule_set: string;
  rule_set_label: string;
  length: number;
  starting_points: number;
  scores: number[];
  ranking: FinalRankEntry[];
}

export interface GameState {
  session_id: string;
  status: Status;
  paused?: boolean;
  step: number;
  /** Monotonic transition counter from the server (not bumped on settings/belief patches). */
  state_seq?: number;
  seed: number[] | null;
  length: number;
  speed: string;
  god_view: boolean;
  rule_set: string;
  rule_set_label: string;
  rules: RuleMap;
  advisor_models: string[];
  advisor_open?: boolean;
  belief_ver?: number;
  human_seat: number | null;
  seats: SeatInfo[];
  actors: number[];
  can_undo: boolean;
  can_redo: boolean;
  board: Board;
  human_turn: HumanTurn | null;
  advisor: AdvisorPayload | null;
  settlement: Settlement | null;
  final_result?: FinalResult | null;
  last_events: MjaiAction[];
}

export interface TimelineEntry {
  index: number;
  actions: Record<string, MjaiAction>;
  events: MjaiAction[];
}

export interface Timeline {
  cursor: number;
  opening: MjaiAction[];
  records: TimelineEntry[];
}

export interface ReplayAnalysisSummary {
  model_id: string;
  model_label: string;
  target_seat: number;
  rating: number;
  grade: string;
  match_rate: number;
  blunder_count: number;
  questionable_count: number;
  total_decisions: number;
}

export interface ReplaySummary {
  id: string;
  title: string;
  favorite?: boolean;
  notes: string;
  source: "playground" | "imported" | string;
  created_at: string;
  length: number;
  rule_set_label: string;
  seed: number[] | null;
  seats: SeatInfo[];
  human_seat: number | null;
  scores: number[];
  ranks: number[];
  kyoku_count: number;
  has_all_hands: boolean;
  analyses_summary?: Record<string, ReplayAnalysisSummary>;
}

export interface ReplayKyokuIndex {
  index: number;
  label: string;
  start_step: number;
  end_step: number;
  step_count: number;
  scores: number[];
  opening_hand_scores?: (number | null)[];
}

export interface ReplayDetail extends ReplaySummary {
  kyokus: ReplayKyokuIndex[];
  total_steps: number;
  final_result?: FinalResult;
  analyses?: Record<string, ReplayAnalysisReport>;
}

export interface ReplayFramePayload {
  step: number;
  total_steps: number;
  kyoku_index: number;
  kyoku_step: number;
  kyoku_total_steps: number;
  kyoku_label: string;
  actor: number | null;
  event: MjaiAction;
  board: Board;
  settlement: Settlement | null;
}

export interface ReplayDecision {
  frame_step: number;
  kyoku_index: number;
  kyoku_step: number;
  kyoku_label: string;
  turn: number;
  chosen_action: number;
  chosen_label: string;
  chosen_prob: number;
  top1_action: number;
  top1_label: string;
  top1_prob: number;
  ratio: number;
  severity: "match" | "good" | "questionable" | "blunder" | string;
  topk: TopKEntry[];
  belief: Belief | null;
  stance?: Stance | null;
}

export interface ReplayKyokuRating {
  kyoku_index: number;
  kyoku_label: string;
  start_step: number;
  total_decisions: number;
  match_count: number;
  match_rate: number;
  blunder_count: number;
  questionable_count: number;
  rating: number;
  grade: string;
}

export interface ReplayAnalysisReport {
  model_id: string;
  model_label: string;
  target_seat: number;
  total_decisions: number;
  match_count: number;
  match_rate: number;
  blunder_count: number;
  questionable_count: number;
  rating: number;
  grade: string;
  kyoku_ratings?: ReplayKyokuRating[];
  decisions: ReplayDecision[];
  key_moments: ReplayDecision[];
}

export interface RecentRankPoint {
  rank: number;
  score: number;
  title: string;
  created_at: string;
}

export interface BestWinRecord {
  replay_id?: string;
  points: number;
  is_tsumo: boolean;
  is_dealer: boolean;
  tier: string | null;
  bakaze: string;
  kyoku: number;
  title: string;
  created_at: string;
  hand?: string[];
  win_tile?: string | null;
  melds?: MeldDetail[];
}

export interface HumanStats {
  games: number;
  kyokus: number;
  rank_counts: [number, number, number, number];
  rank_rates: [number, number, number, number];
  avg_rank: number | null;
  win_count: number;
  win_rate: number;
  ron_count: number;
  ron_rate: number;
  tsumo_count: number;
  tsumo_rate: number;
  deal_in_count: number;
  deal_in_rate: number;
  open_meld_count: number;
  call_rate: number;
  riichi_count: number;
  riichi_rate: number;
  dama_win_count: number;
  dama_rate: number;
  rating: number | null;
  grade: string | null;
  analyzed_replays: number;
  analyzed_decisions: number;
  recent_ranks?: RecentRankPoint[];
  best_win?: BestWinRecord | null;
}

export interface ReplayImportPreview {
  kyoku_count: number;
  has_all_hands: boolean;
  scores: number[];
  ranks: number[];
  length: number;
  seat_names: string[];
  default_title: string;
}

export interface ToolMeld {
  type: "chi" | "pon" | "minkan" | "ankan";
  tiles: string[];
}

export interface TenpaiUkeireItem {
  tile: string;
  remaining: number;
}

export interface TenpaiDiscardOption {
  discard: string;
  shanten: number;
  shanten_label: string;
  ukeire_total: number;
  ukeire: TenpaiUkeireItem[];
}

export interface TenpaiToolResult {
  mode: "13" | "14";
  tile_count: number;
  standing_tiles: string[];
  melds: ToolMeld[];
  shanten: number;
  is_tenpai: boolean;
  is_agari: boolean;
  shanten_label: string;
  ukeire_total: number;
  ukeire: TenpaiUkeireItem[];
  discards: TenpaiDiscardOption[];
}

export interface ScoreToolResult {
  valid: boolean;
  error: string | null;
  han: number;
  fu: number;
  yaku_level: string;
  level_cn: string;
  yaku: SettlementYaku[];
  points: {
    main: number;
    additional: number;
    main_bonus: number;
    additional_bonus: number;
    kyoutaku_bonus: number;
    total: number;
  } | null;
  summary: string;
  is_dealer: boolean;
  is_tsumo: boolean;
  closed: string[];
  win_tile: string;
  melds: ToolMeld[];
  dora_indicators: string[];
  ura_indicators: string[];
}
