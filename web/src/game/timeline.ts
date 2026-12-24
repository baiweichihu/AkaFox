/** Event-driven in-game presentation timeline.
 *
 * Converts each server `GameState` transition (`last_events`) into an ordered
 * sequence of presentation phases (`deal -> discard -> call -> dora -> draw ->
 * callout -> settlement`) driven by a single timer and `motion.ts`.
 *
 * Key guarantees:
 * - Never fabricates fake GameStates (`buildPreTsumoState` is gone): earlier
 *   phases apply a small pure `ViewMask` over the real server state.
 * - `settlement` / `final_result` / `paused` never drop queued animation phases.
 * - Same-transition settings / god-view / advisor / belief patches update the
 *   presented & queued states in place without re-enqueuing or changing `frame.id`.
 * - `onIdle(seq)` fires only after every phase of the latest state finishes,
 *   driving auto-actions (autoAgari / autoTsumogiri / muted) and WS `ready`.
 */

import { tlog } from "../debug";
import { motionMs } from "../motion";
import { TILE_IDS } from "../tiles";
import type { GameState, MjaiAction } from "../types";

export type PhaseKind =
  | "deal"
  | "discard"
  | "call"
  | "stick"
  | "dora"
  | "draw"
  | "callout"
  | "window"
  | "settlement"
  | "idle";

export interface CallBurstSpec {
  actor: number | null;
  kind: "chi" | "pon" | "kan" | "riichi" | "ron" | "tsumo" | "ryukyoku";
  label: string;
}

export interface ViewMask {
  hideDraw?: { actor: number; pai: string | null };
  hideDoraCount?: number;
  hideRevealed?: boolean;
  hideSettlement?: boolean;
  hideTerminal?: boolean;
  hideActions?: boolean;
}

export interface FrameFx {
  openingDeal?: boolean;
  discardActor?: number | null;
  drawActor?: number | null;
  meldActor?: number | null;
  animateDoraFrom?: number | null;
  stickActors?: number[];
  callBursts?: CallBurstSpec[];
  settlementVisible?: boolean;
}

export interface PhaseSpec {
  phase: PhaseKind;
  durationMs: number;
  mask: ViewMask | null;
  fx: FrameFx;
  activeActors: number[];
  coreActors: number[];
  animate: boolean;
}

export interface PresentationFrame {
  /** Monotonic ID per distinct phase; same-step patches preserve `id`. */
  id: number;
  transitionKey: string;
  seq: number;
  phase: PhaseKind;
  rawState: GameState;
  viewState: GameState;
  mask: ViewMask | null;
  fx: FrameFx;
  activeActors: number[];
  coreActors: number[];
  animate: boolean;
  durationMs: number;
  /** True on the final phase of a server transition. */
  isTerminalPhase: boolean;
}

export function transitionKeyOf(state: GameState): string {
  if (typeof state.state_seq === "number") {
    return `${state.session_id}#seq:${state.state_seq}`;
  }
  return [
    state.session_id,
    state.step,
    state.board.kyoku,
    state.board.honba,
    state.settlement?.id ?? "",
    state.final_result ? 1 : 0,
    state.board.ended ? 1 : 0,
  ].join("|");
}

export function seqOf(state: GameState): number {
  return typeof state.state_seq === "number" ? state.state_seq : state.step;
}

/** Removes one tile from `(tehai, akas)` counts while keeping red-5 flags in sync. */
export function removeTileFromCounts(
  tehai: readonly number[],
  akas: readonly number[],
  pai: string | null | undefined,
): { tehai: number[]; akas: number[] } {
  const nextTehai = [...tehai];
  const nextAkas = [...akas];
  if (!pai || pai === "?") return { tehai: nextTehai, akas: nextAkas };
  const tid = TILE_IDS[pai];
  if (tid !== undefined && nextTehai[tid] > 0) {
    nextTehai[tid] -= 1;
  }
  const akaIdx = pai === "5mr" ? 0 : pai === "5pr" ? 1 : pai === "5sr" ? 2 : -1;
  if (akaIdx >= 0 && nextAkas[akaIdx] > 0) {
    nextAkas[akaIdx] = 0;
  }
  return { tehai: nextTehai, akas: nextAkas };
}

/** Pure projection: applies a phase's `ViewMask` onto a real server `GameState`. */
export function applyViewMask(state: GameState, mask: ViewMask | null): GameState {
  if (!mask) return state;

  let board = state.board;
  let boardChanged = false;

  const ensureBoard = () => {
    if (!boardChanged) {
      board = { ...board };
      boardChanged = true;
    }
  };

  if (mask.hideDraw) {
    const { actor, pai } = mask.hideDraw;
    const player = board.players[actor];
    const shouldHide =
      Boolean(player?.has_tsumo) ||
      (actor === board.viewer && Boolean(board.self_tsumo));

    if (shouldHide) {
      ensureBoard();
      board.tiles_left = board.tiles_left + 1;
      board.players = board.players.map((p) =>
        p.player_id !== actor
          ? p
          : {
              ...p,
              has_tsumo: false,
              tehai_count: Math.max(0, Number(p.tehai_count ?? 13) - 1),
            },
      );
      if (actor === board.viewer) {
        const paiToRemove = pai && pai !== "?" ? pai : board.self_tsumo;
        const nextCounts = removeTileFromCounts(board.self_tehai, board.self_akas, paiToRemove);
        board.self_tehai = nextCounts.tehai;
        board.self_akas = nextCounts.akas;
        board.self_tsumo = null;
      }
      if (board.hidden) {
        board.hidden = {
          ...board.hidden,
          players: board.hidden.players.map((hp) => {
            if (hp.player_id !== actor) return hp;
            const paiToRemove = pai && pai !== "?" ? pai : hp.last_tsumo;
            const nextCounts = removeTileFromCounts(hp.tehai, hp.akas, paiToRemove);
            return {
              ...hp,
              tehai: nextCounts.tehai,
              akas: nextCounts.akas,
              last_tsumo: null,
            };
          }),
        };
      }
    }
  }

  if (mask.hideDoraCount && mask.hideDoraCount > 0) {
    ensureBoard();
    const keep = Math.max(1, board.dora_indicators.length - mask.hideDoraCount);
    board.dora_indicators = board.dora_indicators.slice(0, keep);
  }

  if (mask.hideRevealed && board.revealed) {
    ensureBoard();
    board.revealed = undefined;
  }

  if (mask.hideTerminal && board.ended) {
    ensureBoard();
    board.ended = false;
  }

  return {
    ...state,
    board,
    human_turn: mask.hideActions ? null : state.human_turn,
    advisor: mask.hideActions ? null : state.advisor,
    settlement: mask.hideSettlement ? null : state.settlement,
    final_result: mask.hideSettlement ? null : state.final_result,
    last_events: mask.hideTerminal
      ? state.last_events.filter(
          (ev) => ev.type !== "hora" && ev.type !== "ryukyoku" && ev.type !== "end_kyoku",
        )
      : state.last_events,
  };
}

function callWindowSourceActor(state: GameState): number | null {
  for (let i = state.last_events.length - 1; i >= 0; i -= 1) {
    const ev = state.last_events[i];
    if ((ev.type === "dahai" || ev.type === "kakan") && typeof ev.actor === "number") {
      return ev.actor;
    }
    if (
      ev.type === "tsumo" ||
      ev.type === "chi" ||
      ev.type === "pon" ||
      ev.type === "daiminkan" ||
      ev.type === "ankan"
    ) {
      break;
    }
  }
  return null;
}

/** Center core active seats in steady state (keeps indicator on discarder during call windows). */
export function defaultCoreActors(state: GameState): number[] {
  if (state.settlement || state.board.ended) return [];
  const source = callWindowSourceActor(state);
  if (source !== null && state.actors.length > 0 && !state.actors.includes(source)) {
    return [source];
  }
  return [...state.actors];
}

/** Plate active seats in steady state (never leaks AI-only call responders before they act). */
export function defaultPlateActors(state: GameState): number[] {
  if (state.settlement || state.board.ended) return [];
  if (state.human_turn) return [state.board.viewer];
  const source = callWindowSourceActor(state);
  if (source !== null && state.actors.length > 0 && !state.actors.includes(source)) {
    return [source];
  }
  return [...state.actors];
}

function buildTerminalBursts(events: readonly MjaiAction[]): CallBurstSpec[] {
  const bursts: CallBurstSpec[] = [];
  const seen = new Set<string>();
  const add = (actor: number | null, kind: CallBurstSpec["kind"], label: string) => {
    const key = `${actor ?? "c"}:${kind}`;
    if (seen.has(key)) return;
    seen.add(key);
    bursts.push({ actor, kind, label });
  };
  for (const ev of events) {
    const actor = typeof ev.actor === "number" ? ev.actor : null;
    if (ev.type === "hora") {
      const target = typeof ev.target === "number" ? ev.target : null;
      if (actor !== null && (target === null || target === actor)) {
        add(actor, "tsumo", "自摸");
      } else {
        add(actor, "ron", "荣和");
      }
    } else if (ev.type === "ryukyoku") {
      add(null, "ryukyoku", "流局");
    }
  }
  return bursts;
}

function cleanMask(m: ViewMask): ViewMask | null {
  const out: ViewMask = {};
  if (m.hideDraw) out.hideDraw = m.hideDraw;
  if (m.hideDoraCount && m.hideDoraCount > 0) out.hideDoraCount = m.hideDoraCount;
  if (m.hideRevealed) out.hideRevealed = true;
  if (m.hideSettlement) out.hideSettlement = true;
  if (m.hideTerminal) out.hideTerminal = true;
  if (m.hideActions) out.hideActions = true;
  return Object.keys(out).length > 0 ? out : null;
}

/** Pure function: derives the ordered presentation phases for a server state transition. */
export function derivePhases(
  state: GameState,
  opts?: { instant?: boolean },
): PhaseSpec[] {
  const speed = opts?.instant ? "instant" : state.speed;
  const isInstant = speed === "instant";
  const viewer = state.board.viewer;

  if (isInstant) {
    return [
      {
        phase: state.settlement ? "settlement" : "idle",
        durationMs: 0,
        mask: null,
        fx: { settlementVisible: Boolean(state.settlement) },
        activeActors: defaultPlateActors(state),
        coreActors: defaultCoreActors(state),
        animate: false,
      },
    ];
  }

  const events = state.last_events ?? [];
  const dahaiIdx = events.findIndex((ev) => ev.type === "dahai" && typeof ev.actor === "number");
  const dahaiEv = dahaiIdx >= 0 ? events[dahaiIdx] : undefined;
  const callIdx = events.findIndex(
    (ev) =>
      (ev.type === "chi" ||
        ev.type === "pon" ||
        ev.type === "daiminkan" ||
        ev.type === "kakan" ||
        ev.type === "ankan") &&
      typeof ev.actor === "number",
  );
  const callEv = callIdx >= 0 ? events[callIdx] : undefined;
  const primaryActionIdx = Math.max(dahaiIdx, callIdx);

  // Only treat `start_kyoku` as an opening deal when no subsequent play action
  // (discard/call/win/draw) already happened in the same event batch.
  const startKyokuIdx = events.findIndex((ev) => ev.type === "start_kyoku");
  const hasStartKyoku =
    startKyokuIdx >= 0 &&
    primaryActionIdx < startKyokuIdx &&
    !events.some((ev, i) => i > startKyokuIdx && (ev.type === "hora" || ev.type === "ryukyoku"));

  // Only treat `tsumo` as a trailing draw if it occurs AFTER any discard/call event;
  // an earlier `tsumo` (e.g. from carry events) must never be masked out of a 13-tile hand.
  let tsumoEv: MjaiAction | undefined;
  for (let i = events.length - 1; i > primaryActionIdx; i -= 1) {
    if (events[i].type === "tsumo" && typeof events[i].actor === "number") {
      tsumoEv = events[i];
      break;
    }
  }
  const doraEvents = events.filter((ev) => ev.type === "dora");
  const terminalBursts = buildTerminalBursts(events);
  const hasTerminal = terminalBursts.length > 0 || Boolean(state.settlement);
  const reachEv = events.find((ev) => ev.type === "reach" && typeof ev.actor === "number");
  const reachAcceptedActors = events
    .filter((ev) => ev.type === "reach_accepted" && typeof ev.actor === "number")
    .map((ev) => Number(ev.actor));

  let pendingDraw: { actor: number; pai: string | null } | null = tsumoEv
    ? {
        actor: Number(tsumoEv.actor),
        pai: typeof tsumoEv.pai === "string" ? tsumoEv.pai : null,
      }
    : null;
  let remainingDoras = doraEvents.length;
  let pendingTerminal = hasTerminal;

  const phases: PhaseSpec[] = [];
  const makeMask = (hideActions: boolean): ViewMask | null =>
    cleanMask({
      hideDraw: pendingDraw ?? undefined,
      hideDoraCount: remainingDoras,
      hideRevealed: pendingTerminal,
      hideSettlement: Boolean(state.settlement),
      hideTerminal: pendingTerminal,
      hideActions,
    });

  // 1. Opening deal fan-out
  if (hasStartKyoku) {
    phases.push({
      phase: "deal",
      durationMs: motionMs(speed, "deal"),
      mask: makeMask(true),
      fx: { openingDeal: true, animateDoraFrom: 0 },
      activeActors: [],
      coreActors: [],
      animate: true,
    });
  }

  // 2. Primary table action: discard / standalone riichi / call / standalone reach_accepted
  if (dahaiEv) {
    const actor = Number(dahaiEv.actor);
    const bursts: CallBurstSpec[] = [];
    if (reachEv && Number(reachEv.actor) === actor) {
      bursts.push({ actor, kind: "riichi", label: "立直" });
    }
    phases.push({
      phase: "discard",
      durationMs: motionMs(speed, "discard"),
      mask: makeMask(true),
      fx: {
        discardActor: actor,
        ...(bursts.length ? { callBursts: bursts } : {}),
        ...(reachAcceptedActors.length ? { stickActors: reachAcceptedActors } : {}),
      },
      activeActors: [actor],
      coreActors: [actor],
      animate: true,
    });
  } else if (callEv) {
    const actor = Number(callEv.actor);
    const kind: CallBurstSpec["kind"] =
      callEv.type === "chi" ? "chi" : callEv.type === "pon" ? "pon" : "kan";
    const label = kind === "chi" ? "吃" : kind === "pon" ? "碰" : "杠";
    const hasFollowup = Boolean(pendingDraw || remainingDoras > 0 || pendingTerminal);
    phases.push({
      phase: "call",
      durationMs: motionMs(speed, "meld"),
      mask: makeMask(hasFollowup),
      fx: {
        meldActor: actor,
        callBursts: [{ actor, kind, label }],
        ...(reachAcceptedActors.length ? { stickActors: reachAcceptedActors } : {}),
      },
      activeActors: [actor],
      coreActors: [actor],
      animate: true,
    });
  } else if (reachEv) {
    const actor = Number(reachEv.actor);
    phases.push({
      phase: "callout",
      durationMs: motionMs(speed, "callFxRiichi"),
      mask: makeMask(true),
      fx: { callBursts: [{ actor, kind: "riichi", label: "立直" }] },
      activeActors: [actor],
      coreActors: [actor],
      animate: true,
    });
  } else if (reachAcceptedActors.length > 0) {
    phases.push({
      phase: "stick",
      durationMs: motionMs(speed, "stick"),
      mask: makeMask(Boolean(pendingDraw || remainingDoras > 0 || pendingTerminal)),
      fx: { stickActors: reachAcceptedActors },
      activeActors: reachAcceptedActors,
      coreActors: reachAcceptedActors,
      animate: true,
    });
  }

  // 3. Kan dora flip(s)
  if (remainingDoras > 0) {
    const animateFrom = Math.max(0, state.board.dora_indicators.length - remainingDoras);
    remainingDoras = 0;
    const actor = callEv
      ? Number(callEv.actor)
      : dahaiEv
        ? Number(dahaiEv.actor)
        : state.actors[0] ?? null;
    phases.push({
      phase: "dora",
      durationMs: motionMs(speed, "dora"),
      mask: makeMask(true),
      fx: { animateDoraFrom: animateFrom },
      activeActors: actor !== null ? [actor] : [],
      coreActors: actor !== null ? [actor] : [],
      animate: true,
    });
  }

  // 4. Draw (`tsumo`)
  if (pendingDraw) {
    const drawActor = pendingDraw.actor;
    pendingDraw = null;
    const isViewerDraw = drawActor === viewer;
    phases.push({
      phase: "draw",
      durationMs: motionMs(speed, isViewerDraw ? "draw" : "oppDraw"),
      mask: makeMask(pendingTerminal),
      fx: { drawActor },
      activeActors: [drawActor],
      coreActors: [drawActor],
      animate: true,
    });
  }

  // 5. Terminal win / draw callout (`hora` / `ryukyoku`)
  if (terminalBursts.length > 0) {
    pendingTerminal = false;
    const winActors = terminalBursts
      .map((b) => b.actor)
      .filter((a): a is number => a !== null);
    phases.push({
      phase: "callout",
      durationMs: motionMs(speed, "callFx"),
      mask: state.settlement ? { hideSettlement: true } : null,
      fx: { callBursts: terminalBursts },
      activeActors: winActors,
      coreActors: winActors,
      animate: true,
    });
  }

  // 6. Settlement modal reveal
  if (state.settlement) {
    pendingTerminal = false;
    phases.push({
      phase: "settlement",
      durationMs: 0,
      mask: null,
      fx: { settlementVisible: true },
      activeActors: [],
      coreActors: [],
      animate: true,
    });
  }

  // 7. Interactive window after a discard/kakan/reach when actions were hidden
  const last = phases[phases.length - 1];
  if (last && last.mask?.hideActions && !state.settlement) {
    phases.push({
      phase: "window",
      durationMs: 0,
      mask: null,
      fx: {},
      activeActors: defaultPlateActors(state),
      coreActors: defaultCoreActors(state),
      animate: false,
    });
  }

  // 8. Fallback when no animated event matched (e.g. end_game, empty pass)
  if (phases.length === 0) {
    phases.push({
      phase: "idle",
      durationMs: 0,
      mask: null,
      fx: { settlementVisible: Boolean(state.settlement) },
      activeActors: defaultPlateActors(state),
      coreActors: defaultCoreActors(state),
      animate: false,
    });
  }

  return phases;
}

/** Builds a single PresentationFrame for a replay step (no mask, optional single-step animation). */
export function buildReplayFrame(
  state: GameState,
  frameId: number,
  animate: boolean,
): PresentationFrame {
  const tKey = transitionKeyOf(state);
  const seq = seqOf(state);
  if (!animate) {
    return {
      id: frameId,
      transitionKey: tKey,
      seq,
      phase: state.settlement ? "settlement" : "idle",
      rawState: state,
      viewState: state,
      mask: null,
      fx: { settlementVisible: Boolean(state.settlement) },
      activeActors: defaultPlateActors(state),
      coreActors: defaultCoreActors(state),
      animate: false,
      durationMs: 0,
      isTerminalPhase: true,
    };
  }
  const specs = derivePhases(state);
  const primary = specs[0];
  return {
    id: frameId,
    transitionKey: tKey,
    seq,
    phase: primary.phase,
    rawState: state,
    viewState: state,
    mask: null,
    fx: {
      ...primary.fx,
      settlementVisible: Boolean(state.settlement),
    },
    activeActors: primary.activeActors,
    coreActors: primary.coreActors,
    animate: primary.animate,
    durationMs: 0,
    isTerminalPhase: true,
  };
}

export interface TimelineHooks {
  /** Called whenever the presented frame advances or is patched in place. */
  onFrame: (frame: PresentationFrame, isPatch: boolean) => void;
  /** Called when all queued phases have completed and the table is at rest. */
  onIdle: (frame: PresentationFrame) => void;
  setTimeout?: (fn: () => void, ms: number) => number;
  clearTimeout?: (id: number) => void;
}

export interface ReceiveOptions {
  /** Jump straight to the final phase (e.g. undo/redo/rewind/mid-game attach). */
  instant?: boolean;
  /** Allow `step` to move backward (undo/rewind). */
  allowStepBack?: boolean;
  /** Interrupt viewer's own trailing draw/call phase when the human just submitted an action. */
  humanSubmitted?: boolean;
}

/** Single-timer presentation queue for an active game session. */
export class GameTimeline {
  private current: PresentationFrame | null = null;
  private queue: PresentationFrame[] = [];
  private timer: number | null = null;
  private phaseActive = false;
  private nextFrameId = 1;
  private latestState: GameState | null = null;
  private latestTransitionKey = "";
  private readonly setT: (fn: () => void, ms: number) => number;
  private readonly clearT: (id: number) => void;

  constructor(private readonly hooks: TimelineHooks) {
    this.setT = hooks.setTimeout ?? ((fn, ms) => window.setTimeout(fn, ms));
    this.clearT = hooks.clearTimeout ?? ((id) => window.clearTimeout(id));
  }

  get presented(): PresentationFrame | null {
    return this.current;
  }

  get latest(): GameState | null {
    return this.latestState;
  }

  isIdle(): boolean {
    return !this.phaseActive && this.queue.length === 0 && this.current !== null;
  }

  clear(): void {
    this.cancelTimer();
    this.queue = [];
    this.current = null;
    this.phaseActive = false;
    this.latestState = null;
    this.latestTransitionKey = "";
  }

  /** Patches mutable live UI fields on the currently presented & queued frames without re-animating. */
  patchLive(patch: Partial<Pick<GameState, "god_view" | "speed" | "paused" | "advisor_models" | "advisor" | "belief_ver">>): void {
    if (!this.current) return;
    const applyPatch = (frame: PresentationFrame): PresentationFrame => {
      const nextRaw: GameState = { ...frame.rawState, ...patch };
      return {
        ...frame,
        rawState: nextRaw,
        viewState: applyViewMask(nextRaw, frame.mask),
      };
    };
    this.current = applyPatch(this.current);
    this.queue = this.queue.map(applyPatch);
    if (this.latestState) {
      this.latestState = { ...this.latestState, ...patch };
    }
    tlog("patch-live", { frameId: this.current.id, keys: Object.keys(patch) });
    this.hooks.onFrame(this.current, true);
  }

  receive(state: GameState, opts?: ReceiveOptions): void {
    const tKey = transitionKeyOf(state);
    const sameSession = this.latestState?.session_id === state.session_id;

    // Drop stale out-of-order steps unless explicitly rewinding.
    if (
      !opts?.allowStepBack &&
      sameSession &&
      this.latestState &&
      state.step < this.latestState.step
    ) {
      tlog("drop-stale", { got: state.step, latest: this.latestState.step });
      return;
    }

    // Same transition key: settings/advisor/belief/god_view/paused patch or HTTP+WS dedup.
    if (sameSession && tKey === this.latestTransitionKey && !opts?.allowStepBack) {
      this.patchSameTransition(state);
      return;
    }

    const isSessionSwitch = !sameSession;
    const forceInstant = Boolean(opts?.instant || opts?.allowStepBack || state.speed === "instant");

    this.latestState = state;
    this.latestTransitionKey = tKey;

    const specs = derivePhases(state, { instant: forceInstant });
    const seq = seqOf(state);
    const frames: PresentationFrame[] = specs.map((spec, idx) => ({
      id: this.nextFrameId++,
      transitionKey: tKey,
      seq,
      phase: spec.phase,
      rawState: state,
      viewState: applyViewMask(state, spec.mask),
      mask: spec.mask,
      fx: spec.fx,
      activeActors: spec.activeActors,
      coreActors: spec.coreActors,
      animate: spec.animate,
      durationMs: spec.durationMs,
      isTerminalPhase: idx === specs.length - 1,
    }));

    tlog("enqueue", {
      seq,
      step: state.step,
      phases: frames.map((f) => `${f.phase}(${f.durationMs}ms)`),
      queuedBefore: this.queue.length,
      instant: forceInstant,
    });

    if (isSessionSwitch || forceInstant) {
      this.cancelTimer();
      this.queue = frames;
      this.phaseActive = false;
      this.advance();
      return;
    }

    // If the human just submitted an action while their own draw/call phase was finishing,
    // interrupt that trailing phase immediately so human clicks feel snappy.
    if (
      opts?.humanSubmitted &&
      this.phaseActive &&
      this.queue.length === 0 &&
      this.current &&
      (this.current.phase === "draw" || this.current.phase === "call") &&
      (this.current.fx.drawActor === state.board.viewer ||
        this.current.fx.meldActor === state.board.viewer)
    ) {
      this.cancelTimer();
      this.phaseActive = false;
    }

    this.queue.push(...frames);
    if (!this.phaseActive) {
      this.advance();
    }
  }

  private patchSameTransition(next: GameState): void {
    const tKey = this.latestTransitionKey;
    const prevLatest = this.latestState;
    const samePayload =
      prevLatest &&
      prevLatest.status === next.status &&
      prevLatest.paused === next.paused &&
      prevLatest.god_view === next.god_view &&
      prevLatest.speed === next.speed &&
      prevLatest.advisor_models.join(",") === next.advisor_models.join(",") &&
      (prevLatest.belief_ver ?? 0) === (next.belief_ver ?? 0) &&
      Boolean(prevLatest.advisor) === Boolean(next.advisor);

    if (samePayload) {
      tlog("dedup", { seq: seqOf(next), step: next.step });
      return;
    }

    this.latestState = next;
    const mergeMutable = (frame: PresentationFrame): PresentationFrame => {
      if (frame.transitionKey !== tKey) return frame;
      const merged: GameState = {
        ...frame.rawState,
        speed: next.speed,
        paused: next.paused,
        god_view: next.god_view,
        advisor_models: next.advisor_models,
        advisor: next.advisor,
        belief_ver: next.belief_ver,
      };
      return {
        ...frame,
        rawState: merged,
        viewState: applyViewMask(merged, frame.mask),
      };
    };

    if (this.current) {
      this.current = mergeMutable(this.current);
    }
    this.queue = this.queue.map(mergeMutable);

    // If user switched to `instant` mid-animation, flush remaining phases immediately.
    if (next.speed === "instant" && (this.phaseActive || this.queue.length > 0)) {
      this.cancelTimer();
      this.phaseActive = false;
      const last = this.queue.length > 0 ? this.queue[this.queue.length - 1] : this.current;
      this.queue = [];
      if (last) {
        this.current = {
          ...last,
          mask: null,
          viewState: last.rawState,
          fx: { settlementVisible: Boolean(last.rawState.settlement) },
          animate: false,
          durationMs: 0,
          isTerminalPhase: true,
        };
        this.hooks.onFrame(this.current, false);
        this.hooks.onIdle(this.current);
      }
      return;
    }

    if (this.current) {
      tlog("patch-same-step", {
        seq: seqOf(next),
        frameId: this.current.id,
        belief: next.belief_ver ?? 0,
        paused: next.paused,
      });
      this.hooks.onFrame(this.current, true);
    }
  }

  private advance(): void {
    this.cancelTimer();
    let next = this.queue.shift();
    // Skip superseded 0ms interactive windows when a follow-up step is already queued.
    while (next && next.phase === "window" && next.durationMs === 0 && this.queue.length > 0) {
      next = this.queue.shift();
    }
    if (!next) {
      this.phaseActive = false;
      if (this.current) {
        tlog("idle", { seq: this.current.seq, step: this.current.rawState.step, phase: this.current.phase });
        this.hooks.onIdle(this.current);
      }
      return;
    }

    this.current = next;
    tlog("phase-start", {
      frameId: next.id,
      seq: next.seq,
      step: next.rawState.step,
      phase: next.phase,
      durationMs: next.durationMs,
      active: next.activeActors,
      remaining: this.queue.length,
    });
    this.hooks.onFrame(next, false);

    if (next.durationMs > 0) {
      this.phaseActive = true;
      this.timer = this.setT(() => {
        this.timer = null;
        this.advance();
      }, next.durationMs);
      return;
    }

    if (this.queue.length > 0) {
      this.advance();
    } else {
      this.phaseActive = false;
      tlog("idle", { seq: next.seq, step: next.rawState.step, phase: next.phase });
      this.hooks.onIdle(next);
    }
  }

  private cancelTimer(): void {
    if (this.timer !== null) {
      this.clearT(this.timer);
      this.timer = null;
    }
  }
}
