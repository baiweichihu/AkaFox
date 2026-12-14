/** Human-readable labels for rounds, seats and actions. */

import { actionTileName, TILE_CN } from "./tiles";
import type { Board } from "./types";

export const WINDS = ["東", "南", "西", "北"];

export function seatWind(board: Board, playerId: number): string {
  return WINDS[(playerId - board.oya + 4) % 4];
}

export function roundWind(board: Board): string {
  return board.bakaze === "S" ? "南" : "東";
}

export function roundLabel(board: Board): string {
  return `${roundWind(board)}${(board.kyoku % 4) + 1}局`;
}

export function scoreDelta(delta: number): string {
  return delta > 0 ? `+${delta}` : String(delta);
}

/** Chinese label for one action, used instead of the backend's ascii labels. */
export function actionText(kind: string, action: number, fallback: string): string {
  if (kind === "discard" || kind === "discard_aka") {
    const name = actionTileName(action);
    return name ? `打 ${TILE_CN[name]}` : fallback;
  }
  return KIND_LABELS[kind] ?? fallback;
}

export const KIND_LABELS: Record<string, string> = {
  discard: "打牌",
  discard_aka: "打赤",
  riichi: "立直",
  chi_low: "吃(低)",
  chi_mid: "吃(中)",
  chi_high: "吃(高)",
  pon: "碰",
  kan: "槓",
  agari: "和了",
  ryukyoku: "九種九牌",
  pass: "過",
};

export const SPEED_LABELS: Record<string, string> = {
  instant: "即時",
  fast: "快速",
  normal: "正常",
  slow: "慢速",
};
