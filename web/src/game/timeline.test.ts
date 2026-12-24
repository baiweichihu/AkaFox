import { describe, expect, it } from "vitest";
import { motionMs } from "../motion";
import { TILE_IDS } from "../tiles";
import type { GameState, MjaiAction, Settlement } from "../types";
import {
  applyViewMask,
  buildReplayFrame,
  derivePhases,
  GameTimeline,
  removeTileFromCounts,
} from "./timeline";

function makeState(overrides: Partial<GameState> = {}): GameState {
  const selfTehai = new Array(34).fill(0);
  selfTehai[TILE_IDS["1m"]] = 3;
  selfTehai[TILE_IDS["2m"]] = 3;
  selfTehai[TILE_IDS["3m"]] = 3;
  selfTehai[TILE_IDS["5m"]] = 1;
  selfTehai[TILE_IDS["E"]] = 3;

  const base: GameState = {
    session_id: "sess-1",
    status: "acting",
    paused: false,
    step: 1,
    state_seq: 1,
    seed: [1, 2],
    length: 8,
    speed: "normal",
    god_view: false,
    rule_set: "tenhou",
    rule_set_label: "雀魂 / 天鳳",
    rules: {},
    advisor_models: [],
    advisor_open: false,
    belief_ver: 0,
    human_seat: 0,
    seats: [
      { player_id: 0, kind: "human", model_id: null, label: "人类" },
      { player_id: 1, kind: "model", model_id: "m1", label: "M1" },
      { player_id: 2, kind: "model", model_id: "m2", label: "M2" },
      { player_id: 3, kind: "model", model_id: "m3", label: "M3" },
    ],
    actors: [1],
    can_undo: true,
    can_redo: false,
    board: {
      viewer: 0,
      kyoku: 0,
      honba: 0,
      kyotaku: 0,
      bakaze: "E",
      jikaze: "E",
      is_all_last: false,
      oya: 0,
      scores: [25000, 25000, 25000, 25000],
      tiles_left: 50,
      dora_indicators: ["1p"],
      self_tehai: selfTehai,
      self_akas: [0, 0, 0],
      self_shanten: 1,
      self_waits: [],
      self_at_furiten: false,
      self_can_riichi: false,
      players: [0, 1, 2, 3].map((pid) => ({
        player_id: pid,
        kawa: [],
        fuuro: [],
        ankan: [],
        tehai_count: 13,
        has_tsumo: false,
        melds_detail: [],
        riichi_declared: false,
        riichi_accepted: false,
        last_tedashi: null,
        riichi_sutehai: null,
      })),
      ended: false,
      tsumo_actor: 0,
      self_tsumo: null,
    },
    human_turn: null,
    advisor: null,
    settlement: null,
    final_result: null,
    last_events: [],
  };
  return {
    ...base,
    ...overrides,
    board: {
      ...base.board,
      ...(overrides.board ?? {}),
    },
  };
}

function makeSettlement(id = "10:0", kind: "hora" | "ryukyoku" = "hora"): Settlement {
  return {
    id,
    kind,
    kyoku: 0,
    honba: 0,
    kyotaku: 0,
    bakaze: "E",
    oya: 0,
    scores_before: [25000, 25000, 25000, 25000],
    scores_after: [25000, 25000, 33000, 17000],
    deltas: [0, 0, 8000, -8000],
    wins: [],
    ryukyoku_deltas: null,
  };
}

/** Deterministic virtual timer harness for `GameTimeline`. */
function createVirtualClock() {
  let now = 0;
  let nextId = 1;
  const tasks = new Map<number, { at: number; fn: () => void }>();

  const setTimeout = (fn: () => void, ms: number): number => {
    const id = nextId++;
    tasks.set(id, { at: now + ms, fn });
    return id;
  };
  const clearTimeout = (id: number): void => {
    tasks.delete(id);
  };
  const advanceBy = (ms: number): void => {
    const target = now + ms;
    while (true) {
      let earliestId: number | null = null;
      let earliestAt = Infinity;
      for (const [id, task] of tasks) {
        if (task.at <= target && task.at < earliestAt) {
          earliestAt = task.at;
          earliestId = id;
        }
      }
      if (earliestId === null) break;
      const task = tasks.get(earliestId)!;
      tasks.delete(earliestId);
      now = task.at;
      task.fn();
    }
    now = target;
  };
  return {
    get now() {
      return now;
    },
    setTimeout,
    clearTimeout,
    advanceBy,
  };
}

describe("removeTileFromCounts & applyViewMask", () => {
  it("keeps aka5 in sync when hiding a drawn red 5 while holding normal 5", () => {
    const tehai = new Array(34).fill(0);
    tehai[TILE_IDS["5m"]] = 2; // normal 5m + drawn 5mr
    const akas = [1, 0, 0];
    const out = removeTileFromCounts(tehai, akas, "5mr");
    expect(out.tehai[TILE_IDS["5m"]]).toBe(1);
    expect(out.akas[0]).toBe(0);
  });

  it("preserves existing aka5 when hiding a drawn normal 5", () => {
    const tehai = new Array(34).fill(0);
    tehai[TILE_IDS["5m"]] = 2; // held 5mr + drawn 5m
    const akas = [1, 0, 0];
    const out = removeTileFromCounts(tehai, akas, "5m");
    expect(out.tehai[TILE_IDS["5m"]]).toBe(1);
    expect(out.akas[0]).toBe(1);
  });

  it("masks both viewer hand and god-view hidden hand on hideDraw", () => {
    const state = makeState();
    state.board.players[2].has_tsumo = true;
    state.board.players[2].tehai_count = 14;
    const oppTehai = new Array(34).fill(0);
    oppTehai[TILE_IDS["5p"]] = 2;
    state.board.hidden = {
      players: [
        {
          player_id: 2,
          tehai: oppTehai,
          akas: [0, 1, 0],
          shanten: 0,
          waits: [],
          at_furiten: false,
          last_tsumo: "5pr",
        },
      ],
      yama: [],
      rinshan: [],
      dora_indicators_remaining: [],
      ura_indicators: [],
      haipai: [],
    };

    const masked = applyViewMask(state, { hideDraw: { actor: 2, pai: "?" } });
    expect(masked.board.tiles_left).toBe(51);
    expect(masked.board.players[2].has_tsumo).toBe(false);
    expect(masked.board.players[2].tehai_count).toBe(13);
    expect(masked.board.hidden?.players[0].tehai[TILE_IDS["5p"]]).toBe(1);
    expect(masked.board.hidden?.players[0].akas[1]).toBe(0);
    expect(masked.board.hidden?.players[0].last_tsumo).toBeNull();
  });
});

describe("derivePhases", () => {
  it("splits opening deal into deal -> draw", () => {
    const state = makeState({
      step: 0,
      state_seq: 0,
      last_events: [
        { type: "start_game" },
        { type: "start_kyoku" },
        { type: "tsumo", actor: 0, pai: "5mr" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["deal", "draw"]);
    expect(phases[0].fx.openingDeal).toBe(true);
    expect(phases[0].mask?.hideDraw).toEqual({ actor: 0, pai: "5mr" });
    expect(phases[0].mask?.hideActions).toBe(true);
    expect(phases[1].fx.drawActor).toBe(0);
    expect(phases[1].durationMs).toBe(motionMs("normal", "draw"));
  });

  it("splits dahai + tsumo into discard -> draw with oppDraw for opponents", () => {
    const state = makeState({
      last_events: [
        { type: "dahai", actor: 1, pai: "9s", tsumogiri: true },
        { type: "tsumo", actor: 2, pai: "?" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["discard", "draw"]);
    expect(phases[0].durationMs).toBe(motionMs("normal", "discard"));
    expect(phases[0].activeActors).toEqual([1]);
    expect(phases[0].mask?.hideDraw).toEqual({ actor: 2, pai: "?" });
    expect(phases[1].durationMs).toBe(motionMs("normal", "oppDraw"));
    expect(phases[1].activeActors).toEqual([2]);
  });

  it("splits dahai + ryukyoku + settlement into discard -> callout -> settlement without premature reveal", () => {
    const state = makeState({
      settlement: makeSettlement("50:0", "ryukyoku"),
      last_events: [
        { type: "dahai", actor: 3, pai: "1m", tsumogiri: false },
        { type: "ryukyoku" },
        { type: "end_kyoku" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["discard", "callout", "settlement"]);
    expect(phases[0].mask?.hideRevealed).toBe(true);
    expect(phases[0].mask?.hideSettlement).toBe(true);
    expect(phases[0].mask?.hideTerminal).toBe(true);
    expect(phases[1].mask?.hideRevealed).toBeUndefined();
    expect(phases[1].mask?.hideSettlement).toBe(true);
    expect(phases[1].fx.callBursts).toEqual([{ actor: null, kind: "ryukyoku", label: "流局" }]);
    expect(phases[2].fx.settlementVisible).toBe(true);
  });

  it("groups multi-ron into a single callout phase before settlement", () => {
    const state = makeState({
      settlement: makeSettlement("30:0", "hora"),
      last_events: [
        { type: "hora", actor: 1, target: 0 },
        { type: "hora", actor: 2, target: 0 },
        { type: "end_kyoku" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["callout", "settlement"]);
    expect(phases[0].fx.callBursts).toEqual([
      { actor: 1, kind: "ron", label: "荣和" },
      { actor: 2, kind: "ron", label: "荣和" },
    ]);
  });

  it("splits ankan + dora + tsumo into call -> dora -> draw", () => {
    const state = makeState({
      board: {
        ...makeState().board,
        dora_indicators: ["1p", "7m"],
      },
      last_events: [
        { type: "ankan", actor: 0, consumed: ["E", "E", "E", "E"] },
        { type: "dora", dora_marker: "7m" },
        { type: "tsumo", actor: 0, pai: "4s" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["call", "dora", "draw"]);
    expect(phases[0].mask?.hideDoraCount).toBe(1);
    expect(phases[0].mask?.hideDraw).toEqual({ actor: 0, pai: "4s" });
    expect(phases[1].fx.animateDoraFrom).toBe(1);
    expect(phases[1].mask?.hideDraw).toEqual({ actor: 0, pai: "4s" });
    expect(phases[2].mask).toBeNull();
  });

  it("adds a trailing window phase after dahai so call buttons wait until discard lands", () => {
    const state = makeState({
      status: "waiting_human",
      actors: [0],
      human_turn: { player_id: 0, is_tsumogiri_only: false, actions: [{ action: 45, kind: "pass", label: "过", mjai: { type: "none" } }], can_pass: true, riichi_discards: [], kan_options: [] },
      last_events: [{ type: "dahai", actor: 2, pai: "5s", tsumogiri: false }],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["discard", "window"]);
    expect(phases[0].mask?.hideActions).toBe(true);
    expect(phases[0].activeActors).toEqual([2]);
    expect(phases[1].mask).toBeNull();
    expect(phases[1].activeActors).toEqual([0]);
    expect(phases[1].coreActors).toEqual([2]);
  });
});

describe("GameTimeline scheduling invariants", () => {
  it("never drops queued discard -> draw when settlement arrives early (Shimocha discard -> Toimen tsumo)", () => {
    const clock = createVirtualClock();
    const log: Array<{ at: number; phase: string; step: number }> = [];
    const idles: Array<{ at: number; seq: number }> = [];

    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        if (!isPatch) log.push({ at: clock.now, phase: f.phase, step: f.rawState.step });
      },
      onIdle: (f) => idles.push({ at: clock.now, seq: f.seq }),
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    // Step 10: Shimocha (1) discards, Toimen (2) draws
    const s10 = makeState({
      step: 10,
      state_seq: 10,
      actors: [2],
      last_events: [
        { type: "dahai", actor: 1, pai: "3m", tsumogiri: true },
        { type: "tsumo", actor: 2, pai: "?" },
      ],
    });
    tl.receive(s10);

    // Step 11 arrives 200ms later with Toimen's tsumo + settlement!
    clock.advanceBy(200);
    const s11 = makeState({
      step: 11,
      state_seq: 11,
      status: "settlement",
      actors: [],
      settlement: makeSettlement("11:0", "hora"),
      last_events: [
        { type: "hora", actor: 2, target: 2 },
        { type: "end_kyoku" },
      ],
    });
    tl.receive(s11);

    clock.advanceBy(5000);

    const dDiscard = motionMs("normal", "discard");
    const dOppDraw = motionMs("normal", "oppDraw");
    const dCallFx = motionMs("normal", "callFx");
    expect(log).toEqual([
      { at: 0, phase: "discard", step: 10 },
      { at: dDiscard, phase: "draw", step: 10 },
      { at: dDiscard + dOppDraw, phase: "callout", step: 11 },
      { at: dDiscard + dOppDraw + dCallFx, phase: "settlement", step: 11 },
    ]);
    expect(idles).toEqual([{ at: dDiscard + dOppDraw + dCallFx, seq: 11 }]);
  });

  it("same-step settings / belief / god_view updates patch in place without changing frame.id or re-queuing", () => {
    const clock = createVirtualClock();
    const events: Array<{ id: number; isPatch: boolean; godView: boolean; belief: number }> = [];
    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        events.push({
          id: f.id,
          isPatch,
          godView: f.viewState.god_view,
          belief: f.viewState.belief_ver ?? 0,
        });
      },
      onIdle: () => {},
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const s1 = makeState({
      step: 5,
      state_seq: 5,
      last_events: [
        { type: "dahai", actor: 3, pai: "7p", tsumogiri: false },
        { type: "tsumo", actor: 0, pai: "2s" },
      ],
    });
    tl.receive(s1);
    const firstId = tl.presented!.id;

    // Belief update arrives mid-discard
    clock.advanceBy(300);
    tl.receive({ ...s1, belief_ver: 2 });
    expect(tl.presented!.id).toBe(firstId);

    // God view toggled locally mid-discard
    tl.patchLive({ god_view: true });
    expect(tl.presented!.id).toBe(firstId);
    expect(tl.presented!.viewState.god_view).toBe(true);

    // Exact duplicate (HTTP + WS) is ignored
    tl.receive({ ...s1, belief_ver: 2, god_view: true });
    expect(events.length).toBe(3); // initial + belief patch + godView patch

    // Discard still finishes right on schedule, carrying god_view: true into draw!
    clock.advanceBy(motionMs("normal", "discard") - 300);
    expect(tl.presented!.phase).toBe("draw");
    expect(tl.presented!.id).toBe(firstId + 1);
    expect(tl.presented!.viewState.god_view).toBe(true);
  });

  it("advances cleanly on ackSettlement even when step number stays identical", () => {
    const clock = createVirtualClock();
    const phases: string[] = [];
    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        if (!isPatch) phases.push(f.phase);
      },
      onIdle: () => {},
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const settled = makeState({
      step: 40,
      state_seq: undefined, // test fallback transition key without state_seq too
      status: "settlement",
      settlement: makeSettlement("40:0", "hora"),
      last_events: [{ type: "hora", actor: 0, target: 0 }, { type: "end_kyoku" }],
    });
    tl.receive(settled, { instant: true });
    expect(phases).toEqual(["settlement"]);

    // ackSettlement returns same step=40, kyoku=1, settlement=null, start_kyoku+tsumo
    const nextKyoku = makeState({
      step: 40,
      state_seq: undefined,
      status: "acting",
      settlement: null,
      board: { ...settled.board, kyoku: 1 },
      last_events: [{ type: "start_kyoku" }, { type: "tsumo", actor: 1, pai: "?" }],
    });
    tl.receive(nextKyoku);
    clock.advanceBy(3000);
    expect(phases).toEqual(["settlement", "deal", "draw"]);
  });

  it("interrupts viewer's own trailing draw phase when human submits early", () => {
    const clock = createVirtualClock();
    const log: Array<{ at: number; phase: string; step: number }> = [];
    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        if (!isPatch) log.push({ at: clock.now, phase: f.phase, step: f.rawState.step });
      },
      onIdle: () => {},
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const s1 = makeState({
      step: 1,
      state_seq: 1,
      status: "waiting_human",
      actors: [0],
      last_events: [
        { type: "dahai", actor: 3, pai: "1s", tsumogiri: true },
        { type: "tsumo", actor: 0, pai: "9m" },
      ] as MjaiAction[],
    });
    tl.receive(s1);
    // Advance past discard + 200ms into viewer's draw
    const clickAt = motionMs("normal", "discard") + 200;
    clock.advanceBy(clickAt);
    expect(tl.presented?.phase).toBe("draw");

    // Human clicks a discard early!
    const s2 = makeState({
      step: 2,
      state_seq: 2,
      actors: [1],
      last_events: [
        { type: "dahai", actor: 0, pai: "9m", tsumogiri: true },
        { type: "tsumo", actor: 1, pai: "?" },
      ],
    });
    tl.receive(s2, { humanSubmitted: true });
    expect(tl.presented?.phase).toBe("discard");
    expect(tl.presented?.rawState.step).toBe(2);
    expect(log[log.length - 1]).toEqual({ at: clickAt, phase: "discard", step: 2 });
  });

  it("holds opponent deal-in ron until cross-step discard animation completes", () => {
    const clock = createVirtualClock();
    const log: Array<{ at: number; phase: string; step: number }> = [];
    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        if (!isPatch) log.push({ at: clock.now, phase: f.phase, step: f.rawState.step });
      },
      onIdle: () => {},
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    // Step 20: Toimen (2) discards dealing-in tile; Shimocha (1) can ron (AI call window)
    tl.receive(
      makeState({
        step: 20,
        state_seq: 20,
        actors: [1],
        last_events: [{ type: "dahai", actor: 2, pai: "4m", tsumogiri: false }],
      }),
    );
    // During discard, plate & core highlight ONLY discarder (2), never leaking responder (1)
    expect(tl.presented?.activeActors).toEqual([2]);

    // Step 21 arrives 300ms later with Shimocha's Ron + settlement
    clock.advanceBy(300);
    tl.receive(
      makeState({
        step: 21,
        state_seq: 21,
        status: "settlement",
        actors: [],
        settlement: makeSettlement("21:0", "hora"),
        last_events: [
          { type: "hora", actor: 1, target: 2 },
          { type: "end_kyoku" },
        ],
      }),
    );

    clock.advanceBy(4000);
    // Window phase is skipped because Step 21 is already queued; Ron waits full discard!
    const dDiscard = motionMs("normal", "discard");
    const dCallFx = motionMs("normal", "callFx");
    expect(log).toEqual([
      { at: 0, phase: "discard", step: 20 },
      { at: dDiscard, phase: "callout", step: 21 },
      { at: dDiscard + dCallFx, phase: "settlement", step: 21 },
    ]);
  });

  it("handles human merged riichi + discard + reach_accepted + tsumo in two clean phases", () => {
    const state = makeState({
      last_events: [
        { type: "reach", actor: 0 },
        { type: "dahai", actor: 0, pai: "9p", tsumogiri: false },
        { type: "reach_accepted", actor: 0 },
        { type: "tsumo", actor: 1, pai: "?" },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["discard", "draw"]);
    expect(phases[0].fx.discardActor).toBe(0);
    expect(phases[0].fx.callBursts).toEqual([{ actor: 0, kind: "riichi", label: "立直" }]);
    expect(phases[0].fx.stickActors).toEqual([0]);
    expect(phases[1].fx.drawActor).toBe(1);
  });

  it("masks final_result during callout and shows it immediately after 1-kyoku ackSettlement", () => {
    const clock = createVirtualClock();
    const seenFinal: boolean[] = [];
    const tl = new GameTimeline({
      onFrame: (f, isPatch) => {
        if (!isPatch) seenFinal.push(Boolean(f.viewState.final_result));
      },
      onIdle: () => {},
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const finalObj = {
      rule_set: "tenhou",
      rule_set_label: "雀魂 / 天鳳",
      length: 1,
      starting_points: 25000,
      scores: [25000, 26300, 23700, 25000],
      ranking: [],
    };
    tl.receive(
      makeState({
        step: 15,
        state_seq: 15,
        length: 1,
        status: "settlement",
        settlement: makeSettlement("15:0", "hora"),
        final_result: finalObj,
        last_events: [
          { type: "hora", actor: 1, target: 2 },
          { type: "end_kyoku" },
        ],
      }),
    );
    // During callout, final_result & settlement are both masked
    expect(seenFinal).toEqual([false]);
    clock.advanceBy(1800);
    expect(tl.presented?.phase).toBe("settlement");

    // User clicks ackSettlement -> settlement becomes null, final_result shown (same step=15, state_seq=16)
    tl.receive(
      makeState({
        step: 15,
        state_seq: 16,
        length: 1,
        status: "ended",
        settlement: null,
        final_result: finalObj,
        last_events: [],
      }),
    );
    expect(tl.presented?.phase).toBe("idle");
    expect(tl.presented?.viewState.final_result).toEqual(finalObj);
  });

  it("flushes active animation immediately when speed is patched to instant", () => {
    const clock = createVirtualClock();
    const idles: number[] = [];
    const tl = new GameTimeline({
      onFrame: () => {},
      onIdle: (f) => idles.push(f.seq),
      setTimeout: clock.setTimeout,
      clearTimeout: clock.clearTimeout,
    });

    const s1 = makeState({
      step: 3,
      state_seq: 3,
      last_events: [
        { type: "dahai", actor: 1, pai: "1p", tsumogiri: true },
        { type: "tsumo", actor: 2, pai: "?" },
      ],
    });
    tl.receive(s1);
    expect(tl.isIdle()).toBe(false);

    clock.advanceBy(200);
    tl.receive({ ...s1, speed: "instant" });
    expect(tl.isIdle()).toBe(true);
    expect(idles).toEqual([3]);
  });

  it("never replays deal or hides a tile if stale start_kyoku/tsumo precede dahai", () => {
    const state = makeState({
      actors: [1],
      last_events: [
        { type: "start_kyoku" },
        { type: "tsumo", actor: 0, pai: "5m" },
        { type: "dahai", actor: 0, pai: "5m", tsumogiri: true },
      ],
    });
    const phases = derivePhases(state);
    expect(phases.map((p) => p.phase)).toEqual(["discard", "window"]);
    expect(phases[0].mask?.hideDraw).toBeUndefined();
    expect(phases[0].fx.openingDeal).toBeUndefined();
  });

  it("buildReplayFrame animates single-step forward and snaps on scrub/jump", () => {
    const s = makeState({
      last_events: [{ type: "dahai", actor: 2, pai: "6s", tsumogiri: false }],
    });
    const animated = buildReplayFrame(s, 7, true);
    expect(animated.animate).toBe(true);
    expect(animated.fx.discardActor).toBe(2);

    const jumped = buildReplayFrame(s, 8, false);
    expect(jumped.animate).toBe(false);
    expect(jumped.fx.discardActor).toBeUndefined();
  });
});
