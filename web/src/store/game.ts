/** Live game session lifecycle, WebSocket connection, timeline, and player actions. */

import { api, connect, type CreateSessionBody, type SocketHandle } from "../api";
import { tlog } from "../debug";
import { GameTimeline, type PresentationFrame, type ReceiveOptions } from "../game/timeline";
import type { GameState, RuleValue } from "../types";
import { clearSessionInUrl, syncUrl } from "./router";
import { fail, schedule, type SettingsDraft, toast, ui } from "./state";

let socket: SocketHandle | null = null;
let lastAutoKey = "";
let localGodView: boolean | null = null;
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

  const liveBelief = raw.advisor?.models?.[0]?.belief ?? raw.advisor?.belief ?? null;
  if (liveBelief) {
    ui.lastAdvisorBelief = {
      sessionId: raw.session_id,
      kyoku: raw.board.kyoku,
      honba: raw.board.honba,
      belief: liveBelief,
    };
  }

  const activeModel = raw.advisor_models[0] ?? null;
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
    };
  }

  ui.frame = frame;
  ui.state = view;
  if (!isPatch) {
    ui.riichiPending = false;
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
    ui.busy = false;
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
    ui.busy = false;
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
    toast("牌谱已导出");
  } catch (error) {
    fail(error);
  }
}
