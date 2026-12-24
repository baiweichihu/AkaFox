/** Human-readable labels for rounds, seats and actions (locale-aware). */

import { actionKindLabel, roundShort, speedLabel, tileLabel, windRound, windShort } from "./i18n";
import { actionTileName } from "./tiles";
import type { Board } from "./types";

export const WINDS = ["東", "南", "西", "北"];

export function seatWind(board: Board, playerId: number): string {
  return windShort((playerId - board.oya + 4) % 4);
}

export function roundWind(board: Board): string {
  return windRound(board.bakaze);
}

export function roundLabel(board: Board): string {
  return roundShort(board.bakaze, (board.kyoku % 4) + 1);
}

export function scoreDelta(delta: number): string {
  return delta > 0 ? `+${delta}` : String(delta);
}

/** Localized label for one action. */
export function actionText(kind: string, action: number, fallback: string): string {
  if (kind === "discard" || kind === "discard_aka") {
    const name = actionTileName(action);
    return name ? tileLabel(name) : fallback;
  }
  return actionKindLabel(kind) || fallback;
}

export function speedText(speed: string): string {
  return speedLabel(speed);
}

export const SPEED_LABELS: Record<string, string> = {
  instant: "即時",
  fast: "快速",
  normal: "正常",
  slow: "慢速",
};
