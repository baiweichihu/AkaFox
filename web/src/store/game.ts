/** Live game session lifecycle, WebSocket connection, timeline, and player actions. */

import { api, connect, type CreateSessionBody, type SocketHandle } from "../api";
import { tlog } from "../debug";
import { GameTimeline, type PresentationFrame, type ReceiveOptions } from "../game/timeline";
import { getLocale, setLocale, t } from "../i18n";
import { countsToTiles, TILE_NAMES } from "../tiles";
import type { GameState, LegalAction, RuleValue } from "../types";
import { clearSessionInUrl, syncUrl } from "./router";
import {
  type CallPickerOption,
  fail,
  schedule,
  type SettingsDraft,
  toast,
  ui,
  writeBoolPref,
} from "./state";

let socket: SocketHandle | null = null;
let lastAutoKey = "";
let localGodView: boolean | null = null;
let pausedBySettings = false;
let localAdvisorEnabled: boolean | null = null;

function applyLocalGodView(state: GameState): GameState {
  if (localGodView === null) {
    localGodView = Boolean(state.god_view);
    return state;
  }
  return state.god_view === localGodView ? state : { ...state, god_view: localGodView };
}

function onTimelineFrame(frame: PresentationFrame, isPatch: boolean): void {
  const prev = ui.state;
  const view = frame.viewState;
  const raw = frame.rawState;

  if (
    prev &&
    prev.session_id === view.session_id &&
    (prev.board.kyoku !== view.board.kyoku || prev.board.honba !== view.board.honba)
  ) {
    ui.muted = false;
    ui.autoTsumogiri = false;
    ui.lastAdvisorDecision = null;
    ui.lastAdvisorBelief = null;
  }

  const activeModel = raw.advisor_models[0] ?? null;
  const liveBelief = raw.advisor?.models?.[0]?.belief ?? raw.advisor?.belief ?? null;
  const liveStance = raw.advisor?.models?.[0]?.stance ?? raw.advisor?.stance ?? null;
  if (liveBelief) {
    ui.lastAdvisorBelief = {
      sessionId: raw.session_id,
      kyoku: raw.board.kyoku,
      honba: raw.board.honba,
      modelId: raw.advisor?.models?.[0]?.model_id ?? raw.advisor?.model_id ?? activeModel,
      belief: liveBelief,
      stance: liveStance,
    };
  } else if (
    ui.lastAdvisorBelief &&
    (ui.lastAdvisorBelief.sessionId !== raw.session_id ||
      ui.lastAdvisorBelief.kyoku !== raw.board.kyoku ||
      ui.lastAdvisorBelief.honba !== raw.board.honba ||
      ui.lastAdvisorBelief.modelId !== activeModel)
  ) {
    ui.lastAdvisorBelief = null;
  }

  if (
    ui.lastAdvisorDecision &&
    (ui.lastAdvisorDecision.sessionId !== raw.session_id ||
      ui.lastAdvisorDecision.kyoku !== raw.board.kyoku ||
      ui.lastAdvisorDecision.honba !== raw.board.honba ||
      ui.lastAdvisorDecision.modelId !== activeModel)
  ) {
    ui.lastAdvisorDecision = null;
  }

  if (frame.isTerminalPhase && view.advisor?.available && view.advisor.models?.[0]) {
    const m = view.advisor.models[0];
    const actions = view.human_turn?.actions ?? [];
    const callOnly =
      actions.length > 0 && actions.every((action) => !action.kind.startsWith("discard"));
    ui.lastAdvisorDecision = {
      sessionId: raw.session_id,
      kyoku: raw.board.kyoku,
      honba: raw.board.honba,
      modelId: m.model_id,
      topk: m.topk,
      callOnly: callOnly && !view.human_turn?.is_tsumogiri_only,
      stance: m.stance ?? view.advisor.stance ?? null,
    };
  }

  ui.frame = frame;
  ui.state = view;
  if (!isPatch) {
    ui.riichiPending = false;
    ui.callPicker = null;
    ui.busy = false;
    ui.error = "";
  }
  ui.advisorModels = [...raw.advisor_models];
  if (localAdvisorEnabled === null) {
    localAdvisorEnabled = raw.advisor_models.length > 0;
  }
  ui.advisorOn = localAdvisorEnabled;
  ui.showHandHints = localAdvisorEnabled;
  if (!localAdvisorEnabled) {
    ui.advisorOpen = false;
    ui.advisorSettingsOpen = false;
  }
  schedule();
}

function onTimelineIdle(frame: PresentationFrame): void {
  socket?.sendReady(frame.seq);
  maybeAutoAct();
}

const timeline = new GameTimeline({
  onFrame: onTimelineFrame,
  onIdle: onTimelineIdle,
});

function clearTimeline(): void {
  timeline.clear();
  ui.frame = null;
}

/** Closes any active game WebSocket and optionally clears the presentation timeline. */
export function disconnectGameSession(clearQueue = true): void {
  socket?.close();
  socket = null;
  if (clearQueue) clearTimeline();
  lastAutoKey = "";
}

function apply(state: GameState, opts?: ReceiveOptions): void {
  const normalized = applyLocalGodView(state);
  tlog("inbound", {
    seq: normalized.state_seq ?? normalized.step,
    step: normalized.step,
    status: normalized.status,
    events: normalized.last_events.map((ev) => ev.type),
    settlement: normalized.settlement?.id ?? null,
    belief: normalized.belief_ver ?? 0,
  });
  timeline.receive(normalized, opts);
}

/** Auto-win, auto-tsumogiri, and "不吃碰杠" — invoked only when timeline is idle. */
function maybeAutoAct(): void {
  if (!timeline.isIdle()) return;
  const state = ui.state;
  if (!state || state.status !== "waiting_human" || !state.human_turn) return;
  const { actions } = state.human_turn;

  if (ui.autoAgari) {
    const agari = actions.find((action) => action.kind === "agari");
    if (agari) {
      void submit(agari.action);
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
        void submit(discardAction.action);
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

export function openSession(sessionId: string, initialState?: GameState, instantAttach = false): void {
  socket?.close();
  clearTimeline();
  localGodView = null;
  localAdvisorEnabled = null;
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  lastAutoKey = "";
  ui.screen = "game";
  ui.portalSettingsOpen = false;
  if (initialState) {
    apply(initialState, { instant: instantAttach });
  } else {
    schedule();
  }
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
    openSession(state.session_id, state, false);
  } catch (error) {
    fail(error);
  }
}

export async function attachFromUrl(sessionId: string): Promise<void> {
  try {
    const state = await api.getSession(sessionId);
    ui.restoredFromUrl = true;
    openSession(sessionId, state, state.step > 0);
  } catch {
    // The session is gone (server restarted); fall back to the welcome screen.
    clearSessionInUrl();
    ui.screen = "welcome";
    schedule();
  }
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
  disconnectGameSession(true);
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  ui.muted = false;
  ui.autoTsumogiri = false;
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
  disconnectGameSession(true);
  ui.lastAdvisorDecision = null;
  ui.lastAdvisorBelief = null;
  ui.muted = false;
  ui.autoTsumogiri = false;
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
  if (value) ui.callPicker = null;
  schedule();
}

// -------------------------------------------------------------------- actions

function requireId(): string {
  const id = ui.state?.session_id;
  if (!id) throw new Error("no active session");
  return id;
}

/** UI-local shortcuts: auto-win, auto-tsumogiri, and mute-calls. */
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
    keyboardEnabled: ui.keyboardEnabled,
    locale: getLocale(),
  };
  ui.settingsVersion += 1;
  schedule();
  pausedBySettings = false;
  if (ui.state && !ui.state.paused && ui.state.status !== "ended") {
    pausedBySettings = true;
    void api
      .settings(ui.state.session_id, { paused: true })
      .then((next) => {
        if (ui.state?.session_id === next.session_id) apply(next);
      })
      .catch(() => {
        pausedBySettings = false;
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
  ui.keyboardEnabled = draft.keyboardEnabled;
  writeBoolPref("akafox.keyboardEnabled", draft.keyboardEnabled);
  setLocale(draft.locale);
  ui.settingsOpen = false;
  ui.settingsDraft = null;
  ui.settingsVersion += 1;
  if (!ui.state) {
    schedule();
    return;
  }
  const shouldResume = pausedBySettings;
  pausedBySettings = false;
  ui.busy = true;
  schedule();
  try {
    const patch: { speed: string; paused?: boolean } = { speed: draft.speed };
    if (shouldResume) patch.paused = false;
    apply(await api.settings(requireId(), patch));
    ui.busy = false;
    toast(t("toast.settingsApplied"));
  } catch (error) {
    fail(error);
  }
}

export async function cancelSettings(): Promise<void> {
  const wasOpen = ui.settingsOpen;
  const shouldResume = pausedBySettings;
  pausedBySettings = false;
  ui.settingsOpen = false;
  ui.settingsDraft = null;
  ui.settingsVersion += 1;
  if (wasOpen) schedule();
  if (shouldResume && ui.state?.paused) {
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
  timeline.patchLive({
    advisor_models: next.advisor_models,
    ...(sameStep ? { advisor: next.advisor, belief_ver: next.belief_ver } : {}),
  });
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

export function toggleHomeSettings(): void {
  ui.homeSettingsOpen = !ui.homeSettingsOpen;
  schedule();
}

export function closeHomeSettings(): void {
  if (!ui.homeSettingsOpen) return;
  ui.homeSettingsOpen = false;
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
    toast(t("toast.modelsFound", { n: result.models.length }));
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
    ui.busy = false;
    toast(target ? t("toast.paused") : t("toast.resumed"));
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
  ui.callPicker = null;
  schedule();
  try {
    const state = await api.action(requireId(), {
      action,
      ...(kanTile === undefined ? {} : { kan_tile: kanTile }),
      ...(discard === undefined ? {} : { discard }),
      ...(mjai === undefined ? {} : { mjai }),
    });
    apply(state, { humanSubmitted: true });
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
    apply(await api.undo(requireId()), { allowStepBack: true, instant: true });
  } catch (error) {
    fail(error);
  }
}

export async function redo(): Promise<void> {
  if (ui.busy || !ui.state?.can_redo) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.redo(requireId()), { allowStepBack: true, instant: true });
  } catch (error) {
    fail(error);
  }
}

export async function rewind(index: number): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  lastAutoKey = "";
  try {
    apply(await api.rewind(requireId(), index), { allowStepBack: true, instant: true });
  } catch (error) {
    fail(error);
  }
}

export async function setGodView(on: boolean): Promise<void> {
  localGodView = Boolean(on);
  if (!ui.state) return;
  timeline.patchLive({ god_view: localGodView });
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
    ui.busy = false;
    schedule();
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
    toast(t("toast.logExported"));
  } catch (error) {
    fail(error);
  }
}

// -------------------------------------------------- unified calls & keyboard

export interface ViewerHandSlots {
  hand: string[];
  drawn: string | null;
  slots: string[];
  playable: Map<string, LegalAction>;
  riichiAction: LegalAction | undefined;
  riichiMode: boolean;
  riichiNames: Set<string>;
  selectableIndices: number[];
}

export function getViewerHandSlots(state: GameState): ViewerHandSlots {
  const board = state.board;
  const all = countsToTiles(board.self_tehai, board.self_akas);
  const playable = new Map<string, LegalAction>();
  for (const action of state.human_turn?.actions ?? []) {
    if (action.kind !== "discard" && action.kind !== "discard_aka") continue;
    const pai = action.mjai.pai;
    if (pai) playable.set(pai, action);
  }
  const riichiAction = state.human_turn?.actions.find((action) => action.kind === "riichi");
  const riichiMode = ui.riichiPending && Boolean(riichiAction);
  const riichiNames = new Set<string>();
  if (riichiMode && riichiAction) {
    const valid = new Set(state.human_turn?.riichi_discards ?? []);
    for (const action of state.human_turn?.actions ?? []) {
      const pai = action.mjai.pai;
      if (
        pai &&
        valid.has(action.action) &&
        (action.kind === "discard" || action.kind === "discard_aka")
      ) {
        riichiNames.add(pai);
      }
    }
  }

  const viewerHasTsumo = Boolean(board.players[board.viewer]?.has_tsumo);
  const decidingDiscard =
    (playable.size > 0 || (state.human_turn === null && viewerHasTsumo)) &&
    board.tsumo_actor === board.viewer;

  let hand = all;
  let drawn: string | null = decidingDiscard ? (board.self_tsumo ?? null) : null;
  if (drawn) {
    const index = hand.indexOf(drawn);
    if (index >= 0) hand = [...hand.slice(0, index), ...hand.slice(index + 1)];
    else drawn = null;
  }

  const slots = drawn ? [...hand, drawn] : [...hand];
  const selectableIndices: number[] = [];
  if (state.human_turn) {
    slots.forEach((tile, idx) => {
      const ok = riichiMode ? riichiNames.has(tile) : playable.has(tile);
      if (ok) selectableIndices.push(idx);
    });
  }

  return { hand, drawn, slots, playable, riichiAction, riichiMode, riichiNames, selectableIndices };
}

/** Ensures `ui.kbdHandIndex` points to a valid discard slot (defaulting to rightmost on each new turn). */
export function resolveKbdHandFocus(state: GameState): number | null {
  const { selectableIndices, riichiMode } = getViewerHandSlots(state);
  if (selectableIndices.length === 0) {
    ui.kbdHandIndex = null;
    ui.kbdTurnKey = "";
    return null;
  }
  const turnKey = `${state.session_id}:${state.step}:${riichiMode ? 1 : 0}`;
  if (turnKey !== ui.kbdTurnKey || ui.kbdHandIndex === null || !selectableIndices.includes(ui.kbdHandIndex)) {
    ui.kbdTurnKey = turnKey;
    ui.kbdHandIndex = selectableIndices[selectableIndices.length - 1];
  }
  return ui.kbdHandIndex;
}

export interface GroupedCalls {
  agari: LegalAction | null;
  riichi: LegalAction | null;
  ponOptions: CallPickerOption[];
  ponActionIds: number[];
  chiOptions: CallPickerOption[];
  chiActionIds: number[];
  kanOptions: CallPickerOption[];
  kanActionIds: number[];
  ryukyoku: LegalAction | null;
  pass: LegalAction | null;
}

function tileOrderIndex(tile: string): number {
  const idx = TILE_NAMES.indexOf(tile.replace("r", ""));
  return idx >= 0 ? idx : 99;
}

function kanKindLabel(kind: string): string | undefined {
  if (kind === "ankan") return t("game.kanAnkan");
  if (kind === "kakan") return t("game.kanKakan");
  if (kind === "daiminkan") return t("game.kanDaiminkan");
  return undefined;
}

export function getGroupedCalls(state: GameState): GroupedCalls | null {
  const turn = state.human_turn;
  if (!turn) return null;
  const calls = turn.actions.filter((action) => !action.kind.startsWith("discard"));
  if (calls.length === 0) return null;

  const byKind = new Map<string, LegalAction[]>();
  for (const action of calls) {
    const list = byKind.get(action.kind) ?? [];
    list.push(action);
    byKind.set(action.kind, list);
  }

  const ponActions = (byKind.get("pon") ?? []).slice().sort((a, b) => {
    const ca = (a.mjai.consumed ?? []).join(",");
    const cb = (b.mjai.consumed ?? []).join(",");
    return ca.localeCompare(cb);
  });
  const ponOptions: CallPickerOption[] = ponActions.map((action) => ({
    tiles: [...(action.mjai.consumed ?? [])].sort((x, y) => tileOrderIndex(x) - tileOrderIndex(y)),
    action: action.action,
    mjai: action.mjai,
  }));

  const chiActions = ["chi_low", "chi_mid", "chi_high"]
    .flatMap((kind) => byKind.get(kind) ?? [])
    .sort((a, b) => {
      const ca = (a.mjai.consumed ?? []).map(tileOrderIndex).sort((x, y) => x - y);
      const cb = (b.mjai.consumed ?? []).map(tileOrderIndex).sort((x, y) => x - y);
      if ((ca[0] ?? 99) !== (cb[0] ?? 99)) return (ca[0] ?? 99) - (cb[0] ?? 99);
      if ((ca[1] ?? 99) !== (cb[1] ?? 99)) return (ca[1] ?? 99) - (cb[1] ?? 99);
      // Put red five variants in deterministic order when base tiles match.
      return (a.mjai.consumed ?? []).join(",").localeCompare((b.mjai.consumed ?? []).join(","));
    });
  const chiOptions: CallPickerOption[] = chiActions.map((action) => ({
    tiles: [...(action.mjai.consumed ?? [])].sort((x, y) => tileOrderIndex(x) - tileOrderIndex(y)),
    action: action.action,
    mjai: action.mjai,
  }));

  const kanOptions: CallPickerOption[] = [];
  const kanActionIds: number[] = [];
  if (turn.kan_options.length > 0) {
    kanActionIds.push(42);
    for (const option of turn.kan_options) {
      kanOptions.push({
        tiles: [option.tile],
        caption: kanKindLabel(option.mjai.type),
        action: 42,
        kanTile: option.tile,
      });
    }
  } else {
    const kan = byKind.get("kan");
    if (kan && kan.length > 0) {
      for (const action of kan) {
        kanActionIds.push(action.action);
        const tile = action.mjai.pai ?? action.mjai.consumed?.[0];
        kanOptions.push({
          tiles: tile ? [tile] : [],
          action: action.action,
          mjai: action.mjai,
        });
      }
    }
  }

  return {
    agari: byKind.get("agari")?.[0] ?? null,
    riichi: byKind.get("riichi")?.[0] ?? null,
    ponOptions,
    ponActionIds: ponActions.map((a) => a.action),
    chiOptions,
    chiActionIds: chiActions.map((a) => a.action),
    kanOptions,
    kanActionIds,
    ryukyoku: byKind.get("ryukyoku")?.[0] ?? null,
    pass: turn.can_pass ? (byKind.get("pass")?.[0] ?? null) : null,
  };
}

export function triggerCallGroup(kind: "chi" | "pon" | "kan", options: CallPickerOption[]): void {
  if (ui.busy || options.length === 0) return;
  if (options.length === 1) {
    const opt = options[0];
    void submit(opt.action, opt.kanTile, undefined, opt.mjai);
    return;
  }
  if (ui.callPicker?.kind === kind) {
    ui.callPicker = null;
    schedule();
    return;
  }
  ui.riichiPending = false;
  ui.callPicker = { kind, options, focusIndex: 0 };
  schedule();
}

export function closeCallPicker(): void {
  if (!ui.callPicker) return;
  ui.callPicker = null;
  schedule();
}

export function selectCallPickerIndex(index: number): void {
  if (!ui.callPicker || ui.busy) return;
  const opt = ui.callPicker.options[index];
  if (!opt) return;
  void submit(opt.action, opt.kanTile, undefined, opt.mjai);
}

export function moveCallPickerFocus(delta: number): void {
  if (!ui.callPicker || ui.callPicker.options.length === 0) return;
  const len = ui.callPicker.options.length;
  ui.callPicker = {
    ...ui.callPicker,
    focusIndex: (ui.callPicker.focusIndex + delta + len) % len,
  };
  schedule();
}

export function moveKbdHandFocus(delta: number): void {
  const state = ui.state;
  if (!state) return;
  const { selectableIndices } = getViewerHandSlots(state);
  if (selectableIndices.length === 0) return;
  const cur = resolveKbdHandFocus(state);
  const pos = cur !== null ? selectableIndices.indexOf(cur) : selectableIndices.length - 1;
  const nextPos = (pos + delta + selectableIndices.length) % selectableIndices.length;
  ui.kbdHandIndex = selectableIndices[nextPos];
  schedule();
}

export function confirmKbdHandDiscard(): void {
  const state = ui.state;
  if (!state || ui.busy) return;
  const { slots, playable, riichiAction, riichiMode, riichiNames } = getViewerHandSlots(state);
  const idx = resolveKbdHandFocus(state);
  if (idx === null) return;
  const tile = slots[idx];
  if (!tile) return;
  if (riichiMode) {
    if (riichiAction && riichiNames.has(tile)) {
      void submit(riichiAction.action, undefined, tile);
    }
    return;
  }
  const action = playable.get(tile);
  if (action) void submit(action.action);
}

export function handleGameKeydown(event: KeyboardEvent): void {
  const state = ui.state;
  if (!state) return;

  if (event.key === "Escape") {
    if (ui.exitConfirmOpen || ui.settingsOpen || ui.advisorOpen) {
      closeOverlays();
      return;
    }
    if (ui.callPicker) {
      closeCallPicker();
      return;
    }
    if (ui.riichiPending) {
      setRiichiPending(false);
    }
    return;
  }

  if (
    ui.keyboardEnabled &&
    Boolean(state.settlement) &&
    !ui.exitConfirmOpen &&
    !ui.settingsOpen &&
    !ui.advisorOpen &&
    !ui.busy &&
    !event.metaKey &&
    !event.ctrlKey &&
    !event.altKey &&
    event.key === "Enter"
  ) {
    event.preventDefault();
    void acknowledgeSettlement();
    return;
  }

  // Block gameplay keys while any modal or end-of-round overlay is visible.
  if (
    ui.exitConfirmOpen ||
    ui.settingsOpen ||
    ui.advisorOpen ||
    Boolean(state.settlement) ||
    Boolean(state.final_result) ||
    ui.busy
  ) {
    return;
  }

  if (event.metaKey || event.ctrlKey || event.altKey) return;

  // Multi-option sub-picker navigation always works via Left / Right / Enter once opened.
  if (ui.callPicker) {
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      moveCallPickerFocus(-1);
      return;
    }
    if (event.key === "ArrowRight") {
      event.preventDefault();
      moveCallPickerFocus(1);
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      selectCallPickerIndex(ui.callPicker.focusIndex);
      return;
    }
  }

  if (!ui.keyboardEnabled || !state.human_turn) return;

  if (event.key === "ArrowLeft") {
    event.preventDefault();
    moveKbdHandFocus(-1);
    return;
  }
  if (event.key === "ArrowRight") {
    event.preventDefault();
    moveKbdHandFocus(1);
    return;
  }
  if (event.key === "Enter") {
    event.preventDefault();
    confirmKbdHandDiscard();
    return;
  }

  const calls = getGroupedCalls(state);
  if (!calls) return;

  if (event.key === " " || event.code === "Space") {
    if (calls.pass) {
      event.preventDefault();
      void submit(calls.pass.action);
    }
    return;
  }

  switch (event.key.toLowerCase()) {
    case "h":
      if (calls.agari) {
        event.preventDefault();
        void submit(calls.agari.action);
      }
      break;
    case "r":
      if (calls.riichi) {
        event.preventDefault();
        setRiichiPending(!ui.riichiPending);
      }
      break;
    case "p":
      if (calls.ponOptions.length > 0) {
        event.preventDefault();
        triggerCallGroup("pon", calls.ponOptions);
      }
      break;
    case "c":
      if (calls.chiOptions.length > 0) {
        event.preventDefault();
        triggerCallGroup("chi", calls.chiOptions);
      }
      break;
    case "k":
      if (calls.kanOptions.length > 0) {
        event.preventDefault();
        triggerCallGroup("kan", calls.kanOptions);
      }
      break;
    case "n":
      if (calls.ryukyoku) {
        event.preventDefault();
        void submit(calls.ryukyoku.action);
      }
      break;
    default:
      break;
  }
}
