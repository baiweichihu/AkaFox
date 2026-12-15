/** Application state plus every mutation the UI can trigger.
 *
 * Views only read `ui` and call these functions; there is a single renderer,
 * registered by `main.ts`, so nothing needs a framework or an event bus.
 */

import { api, connect, type CreateSessionBody, type SocketHandle } from "./api";
import type { Config, GameState, RuleMap, RuleValue } from "./types";

export type Screen = "welcome" | "setup" | "game";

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
  advisorOn: false,
  advisorModels: [] as string[],
  /** Overlays. Both live inside the table instead of a permanent sidebar. */
  settingsOpen: false,
  settingsDraft: null as SettingsDraft | null,
  advisorOpen: false,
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

function apply(state: GameState): void {
  ui.state = state;
  ui.riichiPending = false;
  ui.advisorModels = [...state.advisor_models];
  ui.advisorOn = state.advisor_models.length > 0;
  ui.busy = false;
  ui.error = "";
  schedule();
  maybeAutoAct();
}

/** Auto-win and mute-calls shortcuts; re-broadcast state proves it advanced. */
function maybeAutoAct(): void {
  const state = ui.state;
  if (!state || state.status !== "waiting_human" || !state.human_turn) return;
  const { actions } = state.human_turn;

  if (ui.autoAgari) {
    const agari = actions.find((action) => action.kind === "agari");
    if (agari) {
      submit(agari.action);
      return;
    }
  }

  if (ui.muted && state.board.tsumo_actor !== state.board.viewer) {
    const pass = actions.find((action) => action.kind === "pass");
    if (pass) submit(pass.action);
  }
}

// ------------------------------------------------------------------ lifecycle

export function openSession(sessionId: string): void {
  socket?.close();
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
  schedule();
  try {
    const state = await api.createSession(body);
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

export function enterSetup(): void {
  ui.screen = "setup";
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
  socket?.close();
  socket = null;
  ui.screen = "welcome";
  ui.state = null;
  ui.riichiPending = false;
  ui.error = "";
  ui.settingsOpen = false;
  ui.advisorOpen = false;
  clearSessionInUrl();
  schedule();
}

/** Leaves the finished table and returns to the four-seat setup screen. */
export function backToSetup(): void {
  socket?.close();
  socket = null;
  ui.screen = "setup";
  ui.state = null;
  ui.riichiPending = false;
  ui.error = "";
  ui.settingsOpen = false;
  ui.advisorOpen = false;
  clearSessionInUrl();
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

export function toggleAdvisor(): void {
  const opening = !ui.advisorOpen;
  if (opening && ui.settingsOpen) {
    void cancelSettings();
  }
  ui.advisorOpen = opening;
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

export function closeOverlays(): void {
  if (!ui.settingsOpen && !ui.advisorOpen) return;
  if (ui.settingsOpen) {
    ui.advisorOpen = false;
    void cancelSettings();
    return;
  }
  ui.advisorOpen = false;
  schedule();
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

export async function submit(action: number, kanTile?: string, discard?: string): Promise<void> {
  if (ui.busy) return;
  const key = `${ui.state?.step ?? -1}:${action}:${kanTile ?? ""}:${discard ?? ""}`;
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
    apply(await api.undo(requireId()));
  } catch (error) {
    fail(error);
  }
}

export async function redo(): Promise<void> {
  if (ui.busy || !ui.state?.can_redo) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.redo(requireId()));
  } catch (error) {
    fail(error);
  }
}

export async function rewind(index: number): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.rewind(requireId(), index));
  } catch (error) {
    fail(error);
  }
}

export async function setGodView(on: boolean): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  try {
    apply(await api.settings(requireId(), { god_view: on }));
  } catch (error) {
    fail(error);
  }
}

export async function setSpeed(speed: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  try {
    apply(await api.settings(requireId(), { speed }));
  } catch (error) {
    fail(error);
  }
}

export async function setAdvisorModels(models: string[], enabled: boolean): Promise<void> {
  if (ui.busy) return;
  ui.advisorOn = enabled;
  const wanted = enabled ? models.slice(0, 4) : [];
  ui.advisorModels = wanted;
  ui.busy = true;
  schedule();
  try {
    apply(await api.settings(requireId(), { advisor_models: wanted }));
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
