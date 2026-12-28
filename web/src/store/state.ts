/** Shared UI state container and single-renderer scheduling primitives. */

import type { PresentationFrame } from "../game/timeline";
import type {
  Config,
  GameState,
  HumanStats,
  ReplayAnalysisReport,
  ReplayDetail,
  ReplayFramePayload,
  ReplayImportPreview,
  ReplaySummary,
  RuleMap,
  ScoreToolResult,
  Stance,
  TenpaiToolResult,
  TopKEntry,
} from "../types";

export type Screen = "welcome" | "setup" | "replays" | "replay" | "tools" | "stats" | "game";

export interface SetupDraft {
  seats: { kind: "human" | "model" | "tsumogiri"; model_id: string | null }[];
  humanSeat: number | null;
  length: number;
  speed: string;
  seedEnabled: boolean;
  seed: string;
  seedKey: string;
  godView: boolean;
  ruleSet: string;
  rules: RuleMap;
  advisorModels: string[];
}

import type { Locale } from "../i18n";

export interface SettingsDraft {
  speed: string;
  tsumogiriTint: boolean;
  showCalledShadow: boolean;
  keyboardEnabled: boolean;
  locale: Locale;
}

export interface CallPickerOption {
  /** Hand-size preview tiles rendered inside the sub-picker card. */
  tiles: string[];
  /** Optional short caption (e.g. 暗槓 / 加槓) for multi-kan choices. */
  caption?: string;
  action: number;
  kanTile?: string;
  mjai?: unknown;
}

export interface CallPickerState {
  kind: "chi" | "pon" | "kan";
  options: CallPickerOption[];
  focusIndex: number;
}

function readBoolPref(key: string, fallback: boolean): boolean {
  try {
    if (typeof localStorage === "undefined") return fallback;
    const raw = localStorage.getItem(key);
    if (raw === null) return fallback;
    return raw === "1" || raw === "true";
  } catch {
    return fallback;
  }
}

export function writeBoolPref(key: string, value: boolean): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(key, value ? "1" : "0");
    }
  } catch {
    /* ignore storage quota/privacy errors */
  }
}

export const ui = {
  screen: "welcome" as Screen,
  config: null as Config | null,
  state: null as GameState | null,
  /** Current timeline presentation frame for the active live game. */
  frame: null as PresentationFrame | null,
  online: false,
  note: "",
  busy: false,
  error: "",
  toast: "",
  /** 鸣き無し: never call chi/pon/kan, pass automatically. */
  muted: false,
  autoAgari: false,
  autoTsumogiri: false,
  advisorOn: false,
  advisorModels: [] as string[],
  /** Overlays. Both live inside the table instead of a permanent sidebar. */
  settingsOpen: false,
  settingsDraft: null as SettingsDraft | null,
  advisorOpen: false,
  advisorSettingsOpen: false,
  lastAdvisorDecision: null as {
    sessionId: string;
    kyoku: number;
    honba: number;
    modelId: string;
    topk: TopKEntry[];
    callOnly: boolean;
    stance?: Stance | null;
  } | null,
  lastAdvisorBelief: null as {
    sessionId: string;
    kyoku: number;
    honba: number;
    modelId: string | null;
    belief: NonNullable<GameState["advisor"]>["belief"];
    stance?: Stance | null;
  } | null,
  exitConfirmOpen: false,
  /** True only on the render frame where an overlay first opens. */
  overlayAnimate: false,
  /** Counter bumped whenever modal draft/settings content changes explicitly. */
  settingsVersion: 0,
  /** Global settings modal opened from the welcome screen's top-right settings button. */
  homeSettingsOpen: false,
  /** Model library modal opened from the setup screen's top-right settings button. */
  portalSettingsOpen: false,
  /** UI-only "choose a riichi discard" mode; nothing is sent until a tile is clicked. */
  riichiPending: false,
  /** Slim probability bar + percentage badge on the viewer's own hand. */
  showHandHints: true,
  /** Tint discards that were drawn-and-discarded (摸切) instead of kept. */
  tsumogiriTint: true,
  /** Draw called-away discards as a faint shadow instead of removing them. */
  showCalledShadow: false,
  /** Enable in-game keyboard discard selection & call hotkeys. */
  keyboardEnabled: readBoolPref("akafox.keyboardEnabled", false),
  /** Focused hand slot index (0..hand.length, where hand.length is drawn tile). */
  kbdHandIndex: null as number | null,
  /** Turn/mode key for resetting kbdHandIndex to the rightmost tile on each new turn. */
  kbdTurnKey: "",
  /** Majsoul-style sub-picker popup when chi / pon / kan has multiple options. */
  callPicker: null as CallPickerState | null,
  restoredFromUrl: false,
  replays: [] as ReplaySummary[],
  replaysLoading: false,
  humanStats: null as HumanStats | null,
  humanStatsLoading: false,
  replayDetail: null as ReplayDetail | null,
  replayFrame: null as ReplayFramePayload | null,
  replayStep: 0,
  replayViewer: 0,
  replayGodView: true,
  replayAnalysisOpen: true,
  replayAnalysis: null as ReplayAnalysisReport | null,
  replayAnalyzing: false,
  replayImportOpen: false,
  replayImportRaw: "",
  replayImportPreview: null as ReplayImportPreview | null,
  replaySettlementDismissedStep: null as number | null,
  replayFinalOpen: false,
  guideOpen: false,
  guideScope: "product" as "product" | "tools",
  toolTab: "tenpai" as "tenpai" | "score",
  toolBusy: false,
  toolError: "",
  tenpaiResult: null as TenpaiToolResult | null,
  scoreResult: null as ScoreToolResult | null,
  draft: {
    seats: [
      { kind: "human", model_id: null },
      { kind: "model", model_id: null },
      { kind: "model", model_id: null },
      { kind: "tsumogiri", model_id: null },
    ],
    humanSeat: 0,
    length: 8,
    speed: "normal",
    seedEnabled: false,
    seed: "",
    seedKey: "",
    godView: false,
    ruleSet: "",
    rules: {},
    advisorModels: [],
  } as SetupDraft,
};

let renderer: () => void = () => {};
let queued = false;
let toastTimer: number | undefined;

export function setRenderer(fn: () => void): void {
  renderer = fn;
}

/** Coalesces bursts of WebSocket frames into one animation frame. */
export function schedule(): void {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    renderer();
  });
}

export function toast(message: string): void {
  ui.toast = message;
  ui.error = "";
  if (toastTimer !== undefined) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    if (ui.toast === message) {
      ui.toast = "";
      schedule();
    }
  }, 2600);
  schedule();
}

export function fail(error: unknown): void {
  ui.error = error instanceof Error ? error.message : String(error);
  ui.busy = false;
  schedule();
}
