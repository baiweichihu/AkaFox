/** Application state plus every mutation the UI can trigger.
 *
 * Views only read `ui` and call these functions; there is a single renderer,
 * registered by `main.ts`, so nothing needs a framework or an event bus.
 */

import { api, connect, type CreateSessionBody, type SocketHandle } from "./api";
import { resetStatsAnim } from "./views/stats";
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
  RuleValue,
  ScoreToolResult,
  TenpaiToolResult,
  ToolMeld,
  TopKEntry,
} from "./types";

export type Screen = "welcome" | "setup" | "replays" | "replay" | "tools" | "stats" | "game";

interface SetupDraft {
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

export interface SettingsDraft {
  speed: string;
  tsumogiriTint: boolean;
  showCalledShadow: boolean;
}

export const ui = {
  screen: "welcome" as Screen,
  config: null as Config | null,
  state: null as GameState | null,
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
  } | null,
  lastAdvisorBelief: null as {
    sessionId: string;
    kyoku: number;
    honba: number;
    belief: NonNullable<GameState["advisor"]>["belief"];
  } | null,
  exitConfirmOpen: false,
  /** True only on the render frame where an overlay first opens. */
  overlayAnimate: false,
  /** Counter bumped whenever modal draft/settings content changes explicitly. */
  settingsVersion: 0,
  /** Model library modal opened from the portal's top-right settings button. */
  portalSettingsOpen: false,
  /** UI-only "choose a riichi discard" mode; nothing is sent until a tile is clicked. */
  riichiPending: false,
  /** Slim probability bar + percentage badge on the viewer's own hand. */
  showHandHints: true,
  /** Tint discards that were drawn-and-discarded (摸切) instead of kept. */
  tsumogiriTint: true,
  /** Draw called-away discards as a faint shadow instead of removing them. */
  showCalledShadow: false,
  restoredFromUrl: false,
  /** Monotonic counter bumped for split-phase sub-frames (e.g. dahai -> tsumo). */
  displaySeq: 0,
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
  settlementRevealId: null as string | null,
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
let socket: SocketHandle | null = null;
let toastTimer: number | undefined;
let lastAutoKey = "";
let phaseTimer: number | null = null;
let phaseQueue: GameState[] = [];
let lastDisplayedAt = 0;

const SPEED_MS: Record<string, number> = {
  instant: 0,
  fast: 160,
  normal: 700,
  slow: 1800,
};

function clearPhaseQueue(): void {
  if (phaseTimer !== null) {
    window.clearTimeout(phaseTimer);
    phaseTimer = null;
  }
  phaseQueue = [];
}

function buildPreTsumoState(state: GameState): GameState | null {
  const events = state.last_events;
  if (!events || events.length < 2) return null;
  if (state.settlement || state.final_result || state.board.ended) return null;
  let tsumoIdx = -1;
  for (let i = events.length - 1; i >= 0; i -= 1) {
    if (events[i].type === "tsumo" && typeof events[i].actor === "number") {
      tsumoIdx = i;
      break;
    }
  }
  if (tsumoIdx <= 0) return null;
  const preceding = events.slice(0, tsumoIdx);
  const trigger = [...preceding]
    .reverse()
    .find((ev) =>
      ev.type === "dahai" ||
      ev.type === "chi" ||
      ev.type === "pon" ||
      ev.type === "daiminkan" ||
      ev.type === "ankan" ||
      ev.type === "kakan",
    );
  if (!trigger) return null;

  const tsumoEv = events[tsumoIdx];
  const tsumoActor = Number(tsumoEv.actor);
  const tsumoPai = typeof tsumoEv.pai === "string" ? tsumoEv.pai : null;

  const players = state.board.players.map((p) => {
    if (p.player_id !== tsumoActor) return p;
    return {
      ...p,
      has_tsumo: false,
      tehai_count: Math.max(0, Number(p.tehai_count ?? 13) - 1),
    };
  });

  let selfTehai = state.board.self_tehai;
  let selfAkas = state.board.self_akas;
  let selfTsumo = state.board.self_tsumo;
  if (tsumoActor === state.board.viewer) {
    if (tsumoPai) {
      const idMap: Record<string, number> = {};
      const suits = ["m", "p", "s"];
      for (let s = 0; s < 3; s += 1) {
        for (let n = 1; n <= 9; n += 1) idMap[`${n}${suits[s]}`] = s * 9 + (n - 1);
        idMap[`5${suits[s]}r`] = s * 9 + 4;
      }
      ["E", "S", "W", "N", "P", "F", "C"].forEach((z, i) => {
        idMap[z] = 27 + i;
      });
      const tid = idMap[tsumoPai];
      if (tid !== undefined && selfTehai[tid] > 0) {
        selfTehai = [...selfTehai];
        selfTehai[tid] -= 1;
      }
      // Keep self_akas in sync so drawing a red 5 never turns an existing normal 5 red in the pre-frame.
      const akaIdx = tsumoPai === "5mr" ? 0 : tsumoPai === "5pr" ? 1 : tsumoPai === "5sr" ? 2 : -1;
      if (akaIdx >= 0 && selfAkas[akaIdx]) {
        selfAkas = [...selfAkas];
        selfAkas[akaIdx] = 0;
      }
    }
    selfTsumo = null;
  }

  return {
    ...state,
    status: "acting",
    actors: typeof trigger.actor === "number" ? [trigger.actor] : [],
    human_turn: null,
    advisor: null,
    last_events: preceding,
    board: {
      ...state.board,
      tiles_left: state.board.tiles_left + 1,
      players,
      self_tehai: selfTehai,
      self_akas: selfAkas,
      self_tsumo: selfTsumo,
    },
  };
}

let localGodView: boolean | null = null;
let localAdvisorEnabled: boolean | null = null;

function applyLocalGodView(state: GameState): GameState {
  if (localGodView === null) {
    localGodView = Boolean(state.god_view);
    return state;
  }
  return state.god_view === localGodView ? state : { ...state, god_view: localGodView };
}

function commitState(state: GameState, isIntermediate = false): void {
  state = applyLocalGodView(state);
  const prev = ui.state;
  if (
    prev &&
    prev.session_id === state.session_id &&
    (prev.board.kyoku !== state.board.kyoku || prev.board.honba !== state.board.honba)
  ) {
    ui.muted = false;
    ui.autoTsumogiri = false;
    ui.lastAdvisorDecision = null;
    ui.lastAdvisorBelief = null;
  }
  const liveBelief = state.advisor?.models?.[0]?.belief ?? state.advisor?.belief ?? null;
  if (liveBelief) {
    ui.lastAdvisorBelief = {
      sessionId: state.session_id,
      kyoku: state.board.kyoku,
      honba: state.board.honba,
      belief: liveBelief,
    };
  }
  const activeModel = state.advisor_models[0] ?? null;
  if (
    ui.lastAdvisorDecision &&
    (ui.lastAdvisorDecision.sessionId !== state.session_id ||
      ui.lastAdvisorDecision.kyoku !== state.board.kyoku ||
      ui.lastAdvisorDecision.honba !== state.board.honba ||
      ui.lastAdvisorDecision.modelId !== activeModel)
  ) {
    ui.lastAdvisorDecision = null;
  }
  if (!isIntermediate && state.advisor?.available && state.advisor.models?.[0]) {
    const m = state.advisor.models[0];
    const actions = state.human_turn?.actions ?? [];
    const callOnly =
      actions.length > 0 && actions.every((action) => !action.kind.startsWith("discard"));
    ui.lastAdvisorDecision = {
      sessionId: state.session_id,
      kyoku: state.board.kyoku,
      honba: state.board.honba,
      modelId: m.model_id,
      topk: m.topk,
      callOnly: callOnly && !state.human_turn?.is_tsumogiri_only,
    };
  }
  ui.state = state;
  ui.displaySeq += 1;
  ui.riichiPending = false;
  ui.advisorModels = [...state.advisor_models];
  if (localAdvisorEnabled === null) {
    localAdvisorEnabled = state.advisor_models.length > 0;
  }
  ui.advisorOn = localAdvisorEnabled;
  ui.showHandHints = localAdvisorEnabled;
  if (!localAdvisorEnabled) {
    ui.advisorOpen = false;
    ui.advisorSettingsOpen = false;
  }
  ui.busy = false;
  ui.error = "";
  lastDisplayedAt = Date.now();
  if (!isIntermediate) syncSettlementReveal(state);
  schedule();
  if (!isIntermediate) maybeAutoAct();
}

function drainPhaseQueue(): void {
  if (phaseTimer !== null || phaseQueue.length === 0) return;
  const next = phaseQueue.shift()!;
  const isIntermediate = phaseQueue.length > 0 && phaseQueue[0].step === next.step;
  commitState(next, isIntermediate);
  if (phaseQueue.length > 0) {
    const delayMs = SPEED_MS[next.speed] ?? SPEED_MS.normal;
    phaseTimer = window.setTimeout(() => {
      phaseTimer = null;
      drainPhaseQueue();
    }, delayMs);
  }
}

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

function fail(error: unknown): void {
  ui.error = error instanceof Error ? error.message : String(error);
  ui.busy = false;
  schedule();
}

let settlementRevealTimer: number | null = null;
let settlementRevealPendingId: string | null = null;

function clearSettlementReveal(): void {
  if (settlementRevealTimer !== null) {
    window.clearTimeout(settlementRevealTimer);
    settlementRevealTimer = null;
  }
  settlementRevealPendingId = null;
  ui.settlementRevealId = null;
}

function syncSettlementReveal(state: GameState): void {
  if (!state.settlement) {
    clearSettlementReveal();
    return;
  }
  const sid = state.settlement.id;
  if (ui.settlementRevealId === sid) return;
  const hasCallBanner = state.last_events.some(
    (ev) => ev.type === "hora" || ev.type === "ryukyoku",
  );
  if (!hasCallBanner || state.speed === "instant") {
    ui.settlementRevealId = sid;
    return;
  }
  if (settlementRevealPendingId === sid) return;
  if (settlementRevealTimer !== null) window.clearTimeout(settlementRevealTimer);
  const hasDiscard = state.last_events.some((ev) => ev.type === "dahai");
  const delayBySpeed: Record<string, number> = {
    fast: hasDiscard ? 1550 : 650,
    normal: hasDiscard ? 2700 : 1250,
    slow: hasDiscard ? 3600 : 1850,
  };
  const revealDelayMs = delayBySpeed[state.speed] ?? (hasDiscard ? 1900 : 1150);
  settlementRevealPendingId = sid;
  settlementRevealTimer = window.setTimeout(() => {
    settlementRevealTimer = null;
    settlementRevealPendingId = null;
    ui.settlementRevealId = sid;
    schedule();
  }, revealDelayMs);
}

function apply(state: GameState, allowStepBack = false): void {
  if (
    !allowStepBack &&
    ui.state &&
    ui.state.session_id === state.session_id &&
    state.step < ui.state.step
  ) {
    ui.busy = false;
    schedule();
    return;
  }

  const delayMs = SPEED_MS[state.speed] ?? SPEED_MS.normal;
  const bypass =
    allowStepBack ||
    delayMs <= 0 ||
    !ui.state ||
    ui.state.session_id !== state.session_id ||
    Boolean(state.settlement) ||
    Boolean(state.final_result) ||
    Boolean(state.paused);

  if (bypass) {
    clearPhaseQueue();
    commitState(state, false);
    return;
  }

  // Pure background belief update for the same step: patch belief in-place
  // without enqueueing a duplicate move frame or re-running the draw animation.
  const hasQueuedSameStep =
    phaseQueue.length > 0 && phaseQueue[phaseQueue.length - 1].step === state.step;
  if (
    ui.state &&
    ui.state.session_id === state.session_id &&
    (ui.state.step === state.step || hasQueuedSameStep) &&
    (ui.state.belief_ver ?? 0) !== (state.belief_ver ?? 0)
  ) {
    const freshBelief = state.advisor?.models?.[0]?.belief ?? state.advisor?.belief ?? null;
    if (freshBelief) {
      ui.lastAdvisorBelief = {
        sessionId: state.session_id,
        kyoku: state.board.kyoku,
        honba: state.board.honba,
        belief: freshBelief,
      };
    }
    if (ui.state.step === state.step) {
      ui.state = {
        ...ui.state,
        advisor: state.advisor,
        belief_ver: state.belief_ver,
      };
    }
    phaseQueue = phaseQueue.map((item) =>
      item.step === state.step
        ? { ...item, advisor: state.advisor, belief_ver: state.belief_ver }
        : item,
    );
    ui.busy = false;
    schedule();
    return;
  }

  // Deduplicate identical (session_id, step) pushed by both HTTP response and WS broadcast.
  const latestQueued = phaseQueue.length > 0 ? phaseQueue[phaseQueue.length - 1] : ui.state;
  if (
    latestQueued &&
    latestQueued.session_id === state.session_id &&
    latestQueued.step === state.step &&
    latestQueued.status === state.status &&
    latestQueued.paused === state.paused &&
    latestQueued.god_view === state.god_view &&
    latestQueued.speed === state.speed &&
    latestQueued.advisor_models.join(",") === state.advisor_models.join(",") &&
    (latestQueued.belief_ver ?? 0) === (state.belief_ver ?? 0)
  ) {
    return;
  }

  // Never synthesize a pre-tsumo replay frame for a same-step settings/advisor/belief update.
  const isNewStep =
    !latestQueued ||
    latestQueued.session_id !== state.session_id ||
    latestQueued.step !== state.step;
  const isPureSettingsPatch =
    !isNewStep &&
    ui.state !== null &&
    ui.state.step === state.step &&
    phaseQueue.length === 0 &&
    ui.state.board.kyoku === state.board.kyoku &&
    ui.state.board.honba === state.board.honba &&
    ui.state.status === state.status &&
    (ui.state.settlement?.id ?? null) === (state.settlement?.id ?? null) &&
    Boolean(ui.state.final_result) === Boolean(state.final_result);
  const pre = isNewStep ? buildPreTsumoState(state) : null;
  if (pre) {
    phaseQueue.push(pre, state);
  } else if (isPureSettingsPatch && ui.state) {
    // Same-step settings/advisor broadcast: patch in place without re-queueing.
    ui.state = applyLocalGodView({
      ...ui.state,
      advisor_models: state.advisor_models,
      advisor: state.advisor,
      belief_ver: state.belief_ver,
      speed: state.speed,
      paused: state.paused,
    });
    ui.advisorModels = [...state.advisor_models];
    if (localAdvisorEnabled !== null) ui.advisorOn = localAdvisorEnabled;
    ui.busy = false;
    schedule();
    return;
  } else {
    phaseQueue.push(state);
  }

  if (phaseTimer !== null) return;
  const elapsed = Date.now() - lastDisplayedAt;
  const waitMs = Math.max(0, delayMs - elapsed);
  if (waitMs > 0 && ui.state && ui.state.step !== state.step && ui.state.status !== "waiting_human") {
    phaseTimer = window.setTimeout(() => {
      phaseTimer = null;
      drainPhaseQueue();
    }, waitMs);
  } else {
    drainPhaseQueue();
  }
}

/** Auto-win and "不吃碰杠" (skip opponent chi/pon/daiminkan, never skip ron or own turn). */
function maybeAutoAct(): void {
  const state = ui.state;
  if (!state || state.status !== "waiting_human" || !state.human_turn) return;
  const { actions } = state.human_turn;

  if (ui.autoAgari) {
    const agari = actions.find((action) => action.kind === "agari");
    if (agari) {
      const hasDiscard = state.last_events.some((ev) => ev.type === "dahai");
      const fxScale = state.speed === "instant" ? 0 : state.speed === "fast" ? 0.55 : state.speed === "slow" ? 1.5 : 1;
      const waitMs = hasDiscard ? Math.round(1400 * fxScale) : 0;
      if (waitMs > 0) {
        const key = `${state.session_id}:${state.step}:agari`;
        if (lastAutoKey === key) return;
        lastAutoKey = key;
        window.setTimeout(() => {
          if (ui.state?.session_id === state.session_id && ui.state?.step === state.step && ui.autoAgari) {
            void submit(agari.action);
          }
        }, waitMs);
      } else {
        void submit(agari.action);
      }
      return;
    }
  }

  if (ui.autoTsumogiri) {
    // Always prioritize winning (tsumo/ron) over auto-tsumogiri.
    const hasAgari = actions.some((action) => action.kind === "agari");
    const isOwnDiscard = actions.some(
      (action) => action.kind === "discard" || action.kind === "discard_aka",
    );
    if (!hasAgari && isOwnDiscard) {
      const targetTile = state.board.self_tsumo;
      const discardAction =
        (targetTile
          ? actions.find((a) => (a.kind === "discard" || a.kind === "discard_aka") && a.mjai.pai === targetTile)
          : undefined) ??
        actions.find((a) => a.kind === "discard" || a.kind === "discard_aka");
      if (discardAction) {
        const hasDiscard = state.last_events.some((ev) => ev.type === "dahai");
        const fxScale = state.speed === "instant" ? 0 : state.speed === "fast" ? 0.55 : state.speed === "slow" ? 1.5 : 1;
        const waitMs = Math.round((hasDiscard ? 1350 + 960 : 960) * fxScale);
        const key = `${state.session_id}:${state.step}:tsumogiri`;
        if (lastAutoKey === key) return;
        lastAutoKey = key;
        if (waitMs > 0) {
          window.setTimeout(() => {
            if (ui.state?.session_id === state.session_id && ui.state?.step === state.step && ui.autoTsumogiri) {
              void submit(discardAction.action);
            }
          }, waitMs);
        } else {
          void submit(discardAction.action);
        }
        return;
      }
    }
  }

  if (ui.muted) {
    const hasAgari = actions.some((action) => action.kind === "agari");
    const isOwnTurn = actions.some(
      (action) => action.kind === "discard" || action.kind === "discard_aka",
    );
    const pass = actions.find((action) => action.kind === "pass");
    if (!hasAgari && !isOwnTurn && pass) {
      void submit(pass.action);
    }
  }
}

// ------------------------------------------------------------------ lifecycle

export function openSession(sessionId: string): void {
  socket?.close();
  clearPhaseQueue();
  localGodView = null;
  localAdvisorEnabled = null;
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  lastAutoKey = "";
  ui.screen = "game";
  ui.portalSettingsOpen = false;
  schedule();
  socket = connect(
    sessionId,
    (state) => apply(state),
    (online, note) => {
      ui.online = online;
      ui.note = note ?? "";
      // A server-side error frame (e.g. a crashed autoplay loop) must be visible
      // instead of only living in a tooltip.
      if (note) ui.error = note;
      schedule();
    },
  );
}

export async function createSession(): Promise<void> {
  if (ui.busy) return;
  const draft = ui.draft;
  const body: CreateSessionBody = {
    seats: draft.seats.map((seat) => ({
      kind: seat.kind,
      model_id: seat.kind === "model" ? seat.model_id : null,
    })),
    human_seat: draft.seats.some((seat) => seat.kind === "human") ? draft.humanSeat : null,
    length: draft.length,
    speed: draft.speed,
    god_view: draft.godView,
    advisor_models: draft.advisorModels,
    rule_set: "tenhou",
    rules: { negative_points_continue: Boolean(draft.rules.negative_points_continue) },
  };
  if (draft.seedEnabled && draft.seed.trim() !== "") {
    body.seed = Number(draft.seed);
    body.seed_key = draft.seedKey.trim() === "" ? 0 : Number(draft.seedKey);
  }

  ui.busy = true;
  ui.error = "";
  ui.muted = false;
  lastAutoKey = "";
  schedule();
  try {
    const state = await api.createSession(body);
    ui.restoredFromUrl = false;
    ui.busy = false;
    const url = new URL(location.href);
    url.searchParams.set("session", state.session_id);
    history.replaceState(null, "", url);
    openSession(state.session_id);
  } catch (error) {
    fail(error);
  }
}

export async function attachFromUrl(sessionId: string): Promise<void> {
  try {
    const state = await api.getSession(sessionId);
    ui.state = state;
    ui.advisorModels = [...state.advisor_models];
    ui.advisorOn = state.advisor_models.length > 0;
    ui.restoredFromUrl = true;
    openSession(sessionId);
  } catch {
    // The session is gone (server restarted); fall back to the welcome screen.
    clearSessionInUrl();
    ui.screen = "welcome";
    schedule();
  }
}

export function clearSessionInUrl(): void {
  const url = new URL(location.href);
  url.searchParams.delete("session");
  history.replaceState(null, "", url);
}

let suppressHistory = false;

export function withHistorySuppressed<T>(fn: () => T): T {
  suppressHistory = true;
  try {
    return fn();
  } finally {
    suppressHistory = false;
  }
}

function syncUrl(params: Record<string, string | null>, replace = false): void {
  if (suppressHistory) return;
  const url = new URL(location.href);
  for (const key of ["screen", "tab", "replay", "session"]) {
    url.searchParams.delete(key);
  }
  for (const [k, v] of Object.entries(params)) {
    if (v) url.searchParams.set(k, v);
  }
  const target = url.pathname + url.search + url.hash;
  if (target === location.pathname + location.search + location.hash) return;
  if (replace) history.replaceState(null, "", target);
  else history.pushState(null, "", target);
}

export function enterSetup(): void {
  ui.restoredFromUrl = false;
  ui.busy = false;
  ui.error = "";
  ui.screen = "setup";
  syncUrl({ screen: "setup" });
  schedule();
}

export function setRuleSet(ruleSet: string): void {
  const draft = ui.draft;
  draft.ruleSet = ruleSet;
  if (ruleSet !== "custom") {
    const preset = ui.config?.rule_sets.find((entry) => entry.id === ruleSet);
    if (preset) draft.rules = { ...preset.rules };
  }
  schedule();
}

export function setRuleValue(key: string, value: RuleValue, rerender = true): void {
  const draft = ui.draft;
  draft.rules = { ...draft.rules, [key]: value };
  if (rerender) schedule();
}

/** Leaves the table and returns to the welcome landing page. */
export function exitToWelcome(): void {
  const sid = ui.state?.session_id;
  if (sid) {
    void api.deleteSession(sid).catch(() => {
      /* ignore transient close errors */
    });
  }
  socket?.close();
  socket = null;
  clearPhaseQueue();
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  lastAutoKey = "";
  ui.muted = false;
  ui.autoTsumogiri = false;
  clearSettlementReveal();
  ui.screen = "welcome";
  ui.state = null;
  ui.riichiPending = false;
  ui.error = "";
  ui.settingsOpen = false;
  ui.advisorOpen = false;
  ui.exitConfirmOpen = false;
  ui.restoredFromUrl = false;
  ui.busy = false;
  syncUrl({});
  schedule();
}

/** Leaves the finished table and returns to the four-seat setup screen. */
export function backToSetup(): void {
  socket?.close();
  socket = null;
  clearPhaseQueue();
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  lastAutoKey = "";
  ui.muted = false;
  clearSettlementReveal();
  ui.screen = "setup";
  ui.state = null;
  ui.riichiPending = false;
  ui.error = "";
  ui.settingsOpen = false;
  ui.advisorOpen = false;
  ui.exitConfirmOpen = false;
  ui.restoredFromUrl = false;
  ui.busy = false;
  syncUrl({ screen: "setup" });
  schedule();
}

export function setRiichiPending(value: boolean): void {
  if (ui.riichiPending === value) return;
  ui.riichiPending = value;
  schedule();
}

// -------------------------------------------------------------------- actions

function requireId(): string {
  const id = ui.state?.session_id;
  if (!id) throw new Error("no active session");
  return id;
}

/** UI-local shortcuts: auto-win and mute-calls. */
export function setAutoAgari(value: boolean): void {
  ui.autoAgari = value;
  schedule();
  maybeAutoAct();
}

export function setAutoTsumogiri(value: boolean): void {
  ui.autoTsumogiri = value;
  schedule();
  maybeAutoAct();
}

export function setMuted(value: boolean): void {
  ui.muted = value;
  schedule();
  maybeAutoAct();
}

export function toggleSettings(): void {
  if (ui.settingsOpen) {
    void cancelSettings();
    return;
  }
  ui.advisorOpen = false;
  ui.settingsOpen = true;
  ui.settingsDraft = {
    speed: ui.state?.speed ?? "normal",
    tsumogiriTint: ui.tsumogiriTint,
    showCalledShadow: ui.showCalledShadow,
  };
  ui.settingsVersion += 1;
  schedule();
  if (ui.state && !ui.state.paused && ui.state.status !== "ended") {
    void api
      .settings(ui.state.session_id, { paused: true })
      .then((next) => {
        if (ui.state?.session_id === next.session_id) apply(next);
      })
      .catch(() => {
        /* ignore transient pause errors if session closed */
      });
  }
}

export function updateSettingsDraft(patch: Partial<SettingsDraft>): void {
  if (!ui.settingsDraft) return;
  ui.settingsDraft = { ...ui.settingsDraft, ...patch };
  ui.settingsVersion += 1;
  schedule();
}

export async function applySettings(): Promise<void> {
  const draft = ui.settingsDraft;
  if (!draft) {
    await cancelSettings();
    return;
  }
  ui.tsumogiriTint = draft.tsumogiriTint;
  ui.showCalledShadow = draft.showCalledShadow;
  ui.settingsOpen = false;
  ui.settingsDraft = null;
  ui.settingsVersion += 1;
  if (!ui.state) {
    schedule();
    return;
  }
  ui.busy = true;
  schedule();
  try {
    apply(await api.settings(requireId(), { speed: draft.speed, paused: false }));
    toast("設定已應用");
  } catch (error) {
    fail(error);
  }
}

export async function cancelSettings(): Promise<void> {
  const wasOpen = ui.settingsOpen;
  ui.settingsOpen = false;
  ui.settingsDraft = null;
  ui.settingsVersion += 1;
  if (wasOpen) schedule();
  if (ui.state?.paused) {
    try {
      const next = await api.settings(ui.state.session_id, { paused: false });
      if (ui.state?.session_id === next.session_id) apply(next);
    } catch {
      /* ignore */
    }
  }
}

export function pickDefaultAdvisorModel(): string | null {
  const models = (ui.config?.models ?? []).filter(
    (m) => m.kind !== "heuristic" && !m.model_id.startsWith("heuristic:"),
  );
  if (models.length === 0) return null;
  const aka = models.find((m) => m.kind === "akafox");
  return (aka ?? models[0]).model_id;
}

function patchAdvisorFromServer(next: GameState): void {
  if (!ui.state || ui.state.session_id !== next.session_id) return;
  const sameStep = ui.state.step === next.step;
  ui.advisorModels = [...next.advisor_models];
  if (localAdvisorEnabled !== null) {
    ui.advisorOn = localAdvisorEnabled;
  }
  ui.state = {
    ...ui.state,
    advisor_models: next.advisor_models,
    advisor: sameStep ? next.advisor : ui.state.advisor,
    belief_ver: sameStep ? next.belief_ver : ui.state.belief_ver,
  };
  schedule();
}

export function toggleAdvisorEnabled(): void {
  const nextOn = !ui.advisorOn;
  localAdvisorEnabled = nextOn;
  ui.advisorOn = nextOn;
  ui.showHandHints = nextOn;
  if (!nextOn) {
    ui.advisorOpen = false;
    ui.advisorSettingsOpen = false;
    ui.advisorModels = [];
  }
  schedule();
  if (!ui.state) return;

  const patch: { advisor_open: boolean; advisor_models: string[] } = {
    advisor_open: nextOn ? ui.advisorOpen : false,
    advisor_models: [],
  };
  if (nextOn) {
    const validCurrent = ui.state.advisor_models.filter((id) => !id.startsWith("heuristic:"));
    const target = validCurrent[0] ?? pickDefaultAdvisorModel();
    if (target) {
      patch.advisor_models = [target];
      ui.advisorModels = [target];
    }
  }
  void api
    .settings(ui.state.session_id, patch)
    .then((next) => {
      patchAdvisorFromServer(next);
    })
    .catch(() => {
      /* ignore transient errors */
    });
}

export function toggleAdvisor(): void {
  if (!ui.advisorOn) return;
  const opening = !ui.advisorOpen;
  if (opening && ui.settingsOpen) {
    void cancelSettings();
  }
  ui.exitConfirmOpen = false;
  ui.advisorOpen = opening;
  ui.advisorSettingsOpen = false;
  schedule();
  if (ui.state) {
    const patch: { advisor_open: boolean; advisor_models?: string[] } = {
      advisor_open: opening,
    };
    if (opening) {
      const validCurrent = ui.state.advisor_models.filter((id) => !id.startsWith("heuristic:"));
      if (validCurrent.length !== 1) {
        const target = validCurrent[0] ?? pickDefaultAdvisorModel();
        if (target) patch.advisor_models = [target];
      }
    }
    void api
      .settings(ui.state.session_id, patch)
      .then((next) => {
        patchAdvisorFromServer(next);
      })
      .catch(() => {
        /* ignore transient errors */
      });
  }
}

export function toggleAdvisorSettings(): void {
  ui.advisorSettingsOpen = !ui.advisorSettingsOpen;
  schedule();
}

export function setAdvisorSettingsOpen(value: boolean): void {
  if (ui.advisorSettingsOpen === value) return;
  ui.advisorSettingsOpen = value;
  schedule();
}

export function togglePortalSettings(): void {
  ui.portalSettingsOpen = !ui.portalSettingsOpen;
  schedule();
}

export function closePortalSettings(): void {
  if (!ui.portalSettingsOpen) return;
  ui.portalSettingsOpen = false;
  schedule();
}

export async function refreshModels(): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  schedule();
  try {
    const result = await api.refreshModels();
    if (ui.config) ui.config.models = result.models;
    ui.busy = false;
    toast(`已发现 ${result.models.length} 个模型`);
  } catch (error) {
    fail(error);
  }
}

export async function acknowledgeSettlement(): Promise<void> {
  if (ui.busy || !ui.state?.settlement) return;
  ui.busy = true;
  schedule();
  try {
    apply(await api.ackSettlement(requireId()));
  } catch (error) {
    fail(error);
  }
}

export function setExitConfirmOpen(value: boolean): void {
  if (ui.exitConfirmOpen === value) return;
  ui.exitConfirmOpen = value;
  schedule();
}

export async function togglePause(): Promise<void> {
  if (!ui.state || ui.busy) return;
  const target = !ui.state.paused;
  ui.busy = true;
  schedule();
  try {
    apply(await api.settings(requireId(), { paused: target }));
    toast(target ? "对局已暂停" : "对局已继续");
  } catch (error) {
    fail(error);
  }
}

export function closeOverlays(): void {
  if (!ui.settingsOpen && !ui.advisorOpen && !ui.exitConfirmOpen) return;
  if (ui.exitConfirmOpen) {
    ui.exitConfirmOpen = false;
    schedule();
    return;
  }
  if (ui.settingsOpen) {
    ui.advisorOpen = false;
    ui.advisorSettingsOpen = false;
    void cancelSettings();
    return;
  }
  if (ui.advisorSettingsOpen) {
    ui.advisorSettingsOpen = false;
    schedule();
    return;
  }
  const wasAdvisorOpen = ui.advisorOpen;
  ui.advisorOpen = false;
  schedule();
  if (wasAdvisorOpen && ui.state) {
    void api
      .settings(ui.state.session_id, { advisor_open: false })
      .then((next) => {
        if (ui.state?.session_id === next.session_id) apply(next);
      })
      .catch(() => {
        /* ignore */
      });
  }
}

export function setHandHints(value: boolean): void {
  ui.showHandHints = value;
  schedule();
}

export function setTsumogiriTint(value: boolean): void {
  ui.tsumogiriTint = value;
  schedule();
}

export function setCalledShadow(value: boolean): void {
  ui.showCalledShadow = value;
  schedule();
}

export async function submit(
  action: number,
  kanTile?: string,
  discard?: string,
  mjai?: unknown,
): Promise<void> {
  if (ui.busy) return;
  const consumedKey =
    mjai && typeof mjai === "object" && Array.isArray((mjai as { consumed?: unknown[] }).consumed)
      ? (mjai as { consumed: string[] }).consumed.join(",")
      : "";
  const key = `${ui.state?.session_id ?? ""}:${ui.state?.step ?? -1}:${action}:${kanTile ?? ""}:${discard ?? ""}:${consumedKey}`;
  if (key === lastAutoKey) return;
  lastAutoKey = key;

  ui.busy = true;
  ui.riichiPending = false;
  schedule();
  try {
    const state = await api.action(requireId(), {
      action,
      ...(kanTile === undefined ? {} : { kan_tile: kanTile }),
      ...(discard === undefined ? {} : { discard }),
      ...(mjai === undefined ? {} : { mjai }),
    });
    apply(state);
  } catch (error) {
    lastAutoKey = "";
    fail(error);
  }
}

export async function pass(): Promise<void> {
  const actions = ui.state?.human_turn?.actions ?? [];
  const action = actions.find((entry) => entry.kind === "pass");
  if (action) await submit(action.action);
}

export async function undo(): Promise<void> {
  if (ui.busy || !ui.state?.can_undo) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.undo(requireId()), true);
  } catch (error) {
    fail(error);
  }
}

export async function redo(): Promise<void> {
  if (ui.busy || !ui.state?.can_redo) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.redo(requireId()), true);
  } catch (error) {
    fail(error);
  }
}

export async function rewind(index: number): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.rewind(requireId(), index), true);
  } catch (error) {
    fail(error);
  }
}

export async function setGodView(on: boolean): Promise<void> {
  localGodView = Boolean(on);
  if (!ui.state) return;
  ui.state = { ...ui.state, god_view: localGodView };
  ui.displaySeq += 1;
  schedule();
}

export async function setSpeed(speed: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  try {
    apply(await api.settings(requireId(), { speed }));
  } catch (error) {
    fail(error);
  } finally {
    ui.busy = false;
    schedule();
  }
}

export async function setAdvisorModels(models: string[], enabled: boolean): Promise<void> {
  if (ui.busy) return;
  const filtered = enabled
    ? models.filter((id) => !id.startsWith("heuristic:")).slice(0, 1)
    : [];
  ui.advisorOn = filtered.length > 0;
  ui.advisorModels = filtered;
  ui.busy = true;
  schedule();
  try {
    apply(await api.settings(requireId(), { advisor_models: filtered }));
  } catch (error) {
    fail(error);
  }
}

export async function downloadLog(): Promise<void> {
  try {
    const data = await api.log(requireId());
    const blob = new Blob([JSON.stringify(data.events, null, 1)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `akafox-${ui.state?.session_id ?? "game"}.mjai.json`;
    anchor.click();
    URL.revokeObjectURL(url);
    toast("牌谱已导出");
  } catch (error) {
    fail(error);
  }
}

// ------------------------------------------------------------------- replays

export async function openStats(): Promise<void> {
  socket?.close();
  socket = null;
  resetStatsAnim();
  ui.screen = "stats";
  const hadCached = ui.humanStats !== null;
  const cachedJson = hadCached ? JSON.stringify(ui.humanStats) : "";
  ui.humanStatsLoading = !hadCached;
  ui.error = "";
  syncUrl({ screen: "stats" });
  schedule();
  try {
    const fresh = await api.humanStats();
    ui.humanStatsLoading = false;
    if (hadCached && JSON.stringify(fresh) === cachedJson) {
      // Data unchanged: do not replace DOM and interrupt the entrance animation.
      return;
    }
    ui.humanStats = fresh;
    if (hadCached) resetStatsAnim();
    schedule();
  } catch (error) {
    ui.humanStatsLoading = false;
    fail(error);
  }
}

export async function openReplays(): Promise<void> {
  socket?.close();
  socket = null;
  ui.screen = "replays";
  ui.replaysLoading = true;
  ui.error = "";
  ui.replayImportOpen = false;
  ui.replayImportPreview = null;
  syncUrl({ screen: "replays" });
  schedule();
  try {
    const res = await api.replaysList();
    ui.replays = res.replays;
    ui.replaysLoading = false;
    schedule();
  } catch (error) {
    ui.replaysLoading = false;
    fail(error);
  }
}

export function openReplayImport(): void {
  ui.replayImportOpen = true;
  ui.replayImportRaw = "";
  ui.replayImportPreview = null;
  ui.error = "";
  schedule();
}

export function closeReplayImport(): void {
  ui.replayImportOpen = false;
  ui.replayImportPreview = null;
  ui.error = "";
  schedule();
}

export async function validateReplayImport(raw: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  ui.error = "";
  ui.replayImportRaw = raw;
  schedule();
  try {
    const res = await api.replayValidate(raw);
    ui.replayImportPreview = res.preview;
    ui.busy = false;
    schedule();
  } catch (error) {
    ui.replayImportPreview = null;
    fail(error);
  }
}

export async function saveReplayImport(body: {
  title: string;
  notes: string;
  seat_names: string[];
  length: number;
  human_seat: number | null;
}): Promise<void> {
  if (ui.busy || !ui.replayImportRaw) return;
  ui.busy = true;
  ui.error = "";
  ui.muted = false;
  lastAutoKey = "";
  schedule();
  try {
    await api.replayImport({ raw: ui.replayImportRaw, ...body });
    ui.replayImportOpen = false;
    ui.replayImportPreview = null;
    ui.replayImportRaw = "";
    ui.busy = false;
    toast("牌谱已保存");
    await openReplays();
  } catch (error) {
    fail(error);
  }
}

export async function updateReplayMeta(
  id: string,
  patch: { title?: string; favorite?: boolean },
): Promise<void> {
  try {
    const updated = await api.replayUpdate(id, patch);
    ui.replays = ui.replays.map((item) => (item.id === id ? { ...item, ...updated } : item));
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function deleteReplay(id: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  schedule();
  try {
    await api.replayDelete(id);
    ui.replays = ui.replays.filter((r) => r.id !== id);
    ui.busy = false;
    toast("已删除牌谱");
  } catch (error) {
    fail(error);
  }
}

function matchReplayAnalysisForViewer(
  detail: ReplayDetail,
  viewer: number,
  preferredModelId?: string | null,
): ReplayAnalysisReport | null {
  const reports = Object.values(detail.analyses ?? {}).filter((r) => r.target_seat === viewer);
  if (reports.length === 0) return null;
  if (preferredModelId) {
    const exact = reports.find((r) => r.model_id === preferredModelId);
    if (exact) return exact;
  }
  return reports[0];
}

export async function openReplaySession(id: string): Promise<void> {
  socket?.close();
  socket = null;
  clearSettlementReveal();
  ui.screen = "replay";
  ui.busy = true;
  ui.error = "";
  ui.replaySettlementDismissedStep = null;
  ui.replayFinalOpen = false;
  ui.replayAnalysis = null;
  syncUrl({ replay: id });
  schedule();
  try {
    const detail = await api.replayDetail(id);
    ui.replayDetail = detail;
    ui.replayViewer = detail.human_seat ?? 0;
    ui.replayStep = 0;
    ui.replayAnalysis = matchReplayAnalysisForViewer(detail, ui.replayViewer);
    ui.replayFrame = await api.replayFrame(id, 0, ui.replayViewer);
    ui.busy = false;
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function setReplayStep(step: number): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail) return;
  const clamped = Math.max(0, Math.min(step, Math.max(0, detail.total_steps - 1)));
  ui.replayStep = clamped;
  ui.replaySettlementDismissedStep = null;
  ui.replayFinalOpen = false;
  schedule();
  try {
    ui.replayFrame = await api.replayFrame(detail.id, clamped, ui.replayViewer);
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function setReplayViewer(viewer: number): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail) return;
  const preferredModel = ui.replayAnalysis?.model_id ?? null;
  ui.replayViewer = viewer;
  ui.replayAnalysis = matchReplayAnalysisForViewer(detail, viewer, preferredModel);
  schedule();
  try {
    ui.replayFrame = await api.replayFrame(detail.id, ui.replayStep, viewer);
    schedule();
  } catch (error) {
    fail(error);
  }
}

export function toggleReplayGodView(): void {
  ui.replayGodView = !ui.replayGodView;
  schedule();
}

export function toggleReplayAnalysisPanel(): void {
  ui.replayAnalysisOpen = !ui.replayAnalysisOpen;
  schedule();
}

export function dismissReplaySettlement(step: number): void {
  ui.replaySettlementDismissedStep = step;
  schedule();
}

export function confirmReplaySettlement(): void {
  const detail = ui.replayDetail;
  const frame = ui.replayFrame;
  if (!detail || !frame) return;
  const nextIdx = frame.kyoku_index + 1;
  if (nextIdx < detail.kyokus.length) {
    void setReplayStep(detail.kyokus[nextIdx].start_step);
    return;
  }
  ui.replaySettlementDismissedStep = frame.step;
  ui.replayFinalOpen = true;
  schedule();
}

export function closeReplayFinal(): void {
  ui.replayFinalOpen = false;
  ui.replaySettlementDismissedStep = ui.replayFrame?.step ?? ui.replayStep;
  schedule();
}

export async function runReplayAnalysis(
  modelId: string,
  targetSeat: number,
  force = false,
): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail || ui.replayAnalyzing) return;
  ui.replayAnalyzing = true;
  ui.error = "";
  schedule();
  try {
    const report = await api.replayAnalyze(detail.id, modelId, targetSeat, force);
    ui.replayAnalysis = report;
    if (!detail.analyses) detail.analyses = {};
    detail.analyses[`${modelId}:${targetSeat}`] = report;
    ui.replayAnalyzing = false;
    toast(`AI 评分完成：${report.grade} (${report.rating})`);
  } catch (error) {
    ui.replayAnalyzing = false;
    fail(error);
  }
}

// ------------------------------------------------------------ tools & guide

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
  socket?.close();
  socket = null;
  clearSettlementReveal();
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
