/** Mahjong utility toolbox and product guide mutations. */

import { api } from "../api";
import type { ToolMeld } from "../types";
import { disconnectGameSession } from "./game";
import { syncUrl } from "./router";
import { schedule, ui } from "./state";

export function openGuide(scope: "product" | "tools" = "product"): void {
  ui.guideScope = scope;
  ui.guideOpen = true;
  schedule();
}

export function closeGuide(): void {
  ui.guideOpen = false;
  schedule();
}

export function openTools(tab: "tenpai" | "score" = "tenpai"): void {
  disconnectGameSession(true);
  ui.screen = "tools";
  ui.toolTab = tab;
  ui.toolError = "";
  ui.error = "";
  syncUrl({ screen: "tools", tab });
  schedule();
}

export function setToolTab(tab: "tenpai" | "score"): void {
  if (ui.toolTab === tab) return;
  ui.toolTab = tab;
  ui.toolError = "";
  syncUrl({ screen: "tools", tab }, true);
  schedule();
}

export async function runTenpaiTool(body: {
  tiles: string[] | string;
  melds?: ToolMeld[];
  visible?: string[] | string;
}): Promise<void> {
  if (ui.toolBusy) return;
  ui.toolBusy = true;
  ui.toolError = "";
  schedule();
  try {
    ui.tenpaiResult = await api.toolTenpai(body);
    ui.toolBusy = false;
    schedule();
  } catch (error) {
    ui.toolBusy = false;
    ui.toolError = error instanceof Error ? error.message : String(error);
    schedule();
  }
}

export async function runScoreTool(body: {
  tiles: string[] | string;
  win_tile: string;
  tiles_include_win?: boolean;
  melds?: ToolMeld[];
  dora_indicators?: string[] | string;
  ura_indicators?: string[] | string;
  is_tsumo?: boolean;
  is_riichi?: boolean;
  is_daburu_riichi?: boolean;
  is_ippatsu?: boolean;
  is_rinshan?: boolean;
  is_chankan?: boolean;
  is_haitei?: boolean;
  is_houtei?: boolean;
  is_tenhou?: boolean;
  is_chiihou?: boolean;
  player_wind?: string;
  round_wind?: string;
  honba?: number;
  kyotaku?: number;
}): Promise<void> {
  if (ui.toolBusy) return;
  ui.toolBusy = true;
  ui.toolError = "";
  schedule();
  try {
    ui.scoreResult = await api.toolScore(body);
    ui.toolBusy = false;
    schedule();
  } catch (error) {
    ui.toolBusy = false;
    ui.toolError = error instanceof Error ? error.message : String(error);
    schedule();
  }
}
