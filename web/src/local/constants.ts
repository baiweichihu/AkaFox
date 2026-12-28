/** Shared constants, rule presets, and MJAI helpers for the browser-local WASM runtime. */

import type { Config, ModelSpec } from "../types";

export const OBS_VERSION = 4;
export const OBS_CHANNELS = 1012;
export const NUM_TILES = 34;
export const ACTION_SPACE = 46;

export const MAPLENET_MODEL_ID = "local:akafox_maplenet_v2_small_int8";
export const MAPLENET_MODEL_FILENAME = "akafox_maplenet_v2_small_int8.onnx";
export const MAPLENET_RELEASE_MODEL_URL =
  "https://github.com/baiweichihu/AkaFox/releases/download/v0.2.0/akafox_maplenet_v2_small_int8.onnx";
export const HEURISTIC_MODEL_ID = "heuristic:tile-efficiency";

export const MAPLENET_MODEL_SPEC: ModelSpec = {
  model_id: MAPLENET_MODEL_ID,
  label: "MapleNet-v2-lite (8.42 MB INT8)",
  kind: "akafox",
  obs_version: OBS_VERSION,
  size_mb: 8.4,
};

export const HEURISTIC_MODEL_SPEC: ModelSpec = {
  model_id: HEURISTIC_MODEL_ID,
  label: "牌效启发式",
  kind: "heuristic",
  obs_version: OBS_VERSION,
  size_mb: 0.0,
};

export const STATIC_MODELS: ModelSpec[] = [MAPLENET_MODEL_SPEC, HEURISTIC_MODEL_SPEC];

export const SPEEDS: Record<string, number> = {
  instant: 0,
  fast: 160,
  normal: 700,
  slow: 1800,
};

export const THINK_DELAYS: Record<string, number> = {
  instant: 0,
  fast: 0,
  normal: 0,
  slow: 250,
};

export const DEFAULT_SPEED = "normal";

export const TENHOU_RULES = {
  starting_points: 25000,
  aka_dora: true,
  negative_points_continue: false,
};

export const STATIC_CONFIG: Config = {
  models: STATIC_MODELS,
  loaded: [],
  speeds: ["instant", "fast", "normal", "slow"],
  seat_kinds: ["human", "model", "tsumogiri"],
  obs_version: OBS_VERSION,
  default_speed: DEFAULT_SPEED,
  rule_sets: [
    {
      id: "tenhou",
      label: "天凤原生规则",
      description:
        "与训练模型对齐的天凤原生规则：25000 点起、有赤 / 食断 / 累计役满，默认可击飞；仅可切换负点续行。",
      rules: { ...TENHOU_RULES },
    },
  ],
  rule_fields: [
    {
      key: "negative_points_continue",
      label: "负点续行（无击飞）",
      kind: "bool",
      default: false,
      description: "开启后负分不结束对局；关闭则按天凤原生规则击飞终局",
      enforced: true,
    },
  ],
  default_rule_set: "tenhou",
  enforced_rules: ["negative_points_continue"],
};

export const TILE_NAMES: readonly string[] = [
  "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
  "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
  "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
  "E", "S", "W", "N", "P", "F", "C",
];

export const AKA_TILE_NAMES: readonly string[] = ["5mr", "5pr", "5sr"];

export const TILE_34: Record<string, number> = (() => {
  const map: Record<string, number> = {};
  TILE_NAMES.forEach((name, idx) => {
    map[name] = idx;
  });
  map["5mr"] = 4;
  map["5pr"] = 13;
  map["5sr"] = 22;
  return map;
})();

export const AKA_MAP: Record<string, number> = {
  "5mr": 34,
  "5pr": 35,
  "5sr": 36,
};

export const WINDS_ASCII = ["E", "S", "W", "N"] as const;

export const FRAME_EVENTS = new Set([
  "start_kyoku",
  "tsumo",
  "dahai",
  "chi",
  "pon",
  "daiminkan",
  "ankan",
  "kakan",
  "reach",
  "reach_accepted",
  "dora",
  "hora",
  "ryukyoku",
  "end_kyoku",
]);

const ACTION_KINDS: readonly string[] = [
  ...Array<string>(34).fill("discard"),
  ...Array<string>(3).fill("discard_aka"),
  "riichi",
  "chi_low",
  "chi_mid",
  "chi_high",
  "pon",
  "kan",
  "agari",
  "ryukyoku",
  "pass",
];

const ACTION_NAMES: readonly string[] = [
  "立直",
  "吃(低)",
  "吃(中)",
  "吃(高)",
  "碰",
  "杠",
  "和了",
  "九种九牌",
  "过",
];

const SUIT_CN: Record<string, string> = { m: "萬", p: "筒", s: "索" };
const HONOUR_CN: Record<string, string> = {
  E: "東",
  S: "南",
  W: "西",
  N: "北",
  P: "白",
  F: "發",
  C: "中",
};

export function tileName(action: number): string {
  if (action >= 0 && action <= 33) return TILE_NAMES[action];
  if (action >= 34 && action <= 36) return AKA_TILE_NAMES[action - 34];
  throw new Error(`not a tile action: ${action}`);
}

export function tileCn(action: number): string {
  if (action >= 0 && action <= 33) {
    const name = TILE_NAMES[action];
    return name.length === 1 ? HONOUR_CN[name] : `${name[0]}${SUIT_CN[name[1]]}`;
  }
  if (action >= 34 && action <= 36) {
    return `赤5${SUIT_CN["mps"[action - 34]]}`;
  }
  return String(action);
}

export function actionKind(action: number): string {
  return action >= 0 && action < ACTION_SPACE ? ACTION_KINDS[action] : "unknown";
}

export function actionLabel(action: number): string {
  if (action >= 0 && action <= 36) return `打 ${tileCn(action)}`;
  if (action >= 37 && action < ACTION_SPACE) return ACTION_NAMES[action - 37];
  return `action ${action}`;
}

export function softmax(logits: ArrayLike<number>): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] - max);
    exps[i] = v;
    sum += v;
  }
  if (sum <= 0 || !Number.isFinite(sum)) return exps.fill(0);
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

export function sigmoid(x: number): number {
  const c = Math.max(-40, Math.min(40, x));
  return 1 / (1 + Math.exp(-c));
}

export function round4(x: number): number {
  return Math.round(x * 10000) / 10000;
}

export function doraNext(indicator: string): string {
  const base = indicator.endsWith("r") ? indicator.slice(0, -1) : indicator;
  const winds = ["E", "S", "W", "N"];
  const wi = winds.indexOf(base);
  if (wi >= 0) return winds[(wi + 1) % 4];
  const dragons = ["P", "F", "C"];
  const di = dragons.indexOf(base);
  if (di >= 0) return dragons[(di + 1) % 3];
  const num = Number(base[0]);
  const suit = base[1];
  return `${num === 9 ? 1 : num + 1}${suit}`;
}

export function roundLabel(bakaze: string, kyoku1: number, honba: number): string {
  const wind = bakaze === "S" ? "南" : bakaze === "W" ? "西" : "東";
  return `${wind}${((kyoku1 - 1) % 4) + 1}局 ${honba}本場`;
}

export function boardKyoku0Based(bakaze: string, kyoku1: number): number {
  const offset = bakaze === "S" ? 4 : bakaze === "W" ? 8 : 0;
  return offset + ((kyoku1 - 1) % 4);
}

export function computeRanks(scores: number[]): number[] {
  const order = [0, 1, 2, 3].sort((a, b) => scores[b] - scores[a] || a - b);
  const ranks = [1, 2, 3, 4];
  order.forEach((pid, idx) => {
    ranks[pid] = idx + 1;
  });
  return ranks;
}

export function tileSortKey(tile: string): [number, number] {
  const base = tile.endsWith("r") ? tile.slice(0, -1) : tile;
  return [TILE_34[base] ?? 99, tile.endsWith("r") ? 0 : 1];
}

export function compareTiles(a: string, b: string): number {
  const [ai, ar] = tileSortKey(a);
  const [bi, br] = tileSortKey(b);
  return ai - bi || ar - br;
}

export function chiActionIndex(pai: string, consumed: string[]): number {
  const triple = [pai, ...consumed].sort(compareTiles);
  const pos = triple.findIndex((t) => t === pai);
  if (pos < 0) return 38;
  return 38 + Math.min(2, pos);
}

export function mapMjaiToAction(event: Record<string, unknown>, mask: boolean[]): number | null {
  const kind = String(event.type ?? "");
  if (kind === "dahai") {
    const pai = String(event.pai ?? "");
    const akaIdx = AKA_MAP[pai];
    if (akaIdx !== undefined && mask[akaIdx]) return akaIdx;
    const baseIdx = TILE_34[pai];
    if (baseIdx !== undefined && mask[baseIdx]) return baseIdx;
    return null;
  }
  if (kind === "reach") return mask[37] ? 37 : null;
  if (kind === "chi") {
    const pai = String(event.pai ?? "");
    const consumed = Array.isArray(event.consumed) ? event.consumed.map(String) : [];
    const idx = chiActionIndex(pai, consumed);
    return mask[idx] ? idx : null;
  }
  if (kind === "pon") return mask[41] ? 41 : null;
  if (kind === "daiminkan" || kind === "ankan" || kind === "kakan") return mask[42] ? 42 : null;
  if (kind === "hora") return mask[43] ? 43 : null;
  if (kind === "ryukyoku") return mask[44] ? 44 : null;
  if (kind === "none") return mask[45] ? 45 : null;
  return null;
}

export function gradeForRating(rating: number): string {
  if (rating >= 90) return "S";
  if (rating >= 80) return "A";
  if (rating >= 70) return "B";
  if (rating >= 60) return "C";
  if (rating >= 50) return "D";
  return "F";
}
