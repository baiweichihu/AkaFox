/** Browser-side GameSession mirroring `src/akafox/playground/session.py`. */

import type { CreateSessionBody } from "../api";
import type {
  AdvisorPayload,
  Belief,
  Board,
  FinalResult,
  GameState,
  HumanTurn,
  LegalAction,
  MeldDetail,
  MjaiAction,
  RuleMap,
  SeatInfo,
  SeatKind,
  Settlement,
  Status,
  Timeline,
} from "../types";
import {
  WasmInteractiveTable,
  analyze_kyoku_json,
  calc_shanten_34,
} from "../wasm-pkg/akafox_wasm";
import {
  ACTION_SPACE,
  DEFAULT_SPEED,
  HEURISTIC_MODEL_ID,
  HEURISTIC_MODEL_SPEC,
  MAPLENET_MODEL_ID,
  MAPLENET_MODEL_SPEC,
  OBS_VERSION,
  SPEEDS,
  TENHOU_RULES,
  THINK_DELAYS,
  actionKind,
  actionLabel,
} from "./constants";
import { LocalModelManager, type PlayerMeta, buildConsensus, tsumogiriAction } from "./onnx";

interface PollResult {
  status: string;
  actors: number[];
  events: MjaiAction[];
  scores?: number[];
}

function randomSeedPair(): [bigint, bigint] {
  const arr = new Uint32Array(4);
  if (typeof crypto !== "undefined" && crypto.getRandomValues) {
    crypto.getRandomValues(arr);
  } else {
    for (let i = 0; i < 4; i++) arr[i] = Math.floor(Math.random() * 0xffffffff);
  }
  const a = ((BigInt(arr[0] & 0x7fffffff) << 32n) | BigInt(arr[1])) & ((1n << 53n) - 1n);
  const b = ((BigInt(arr[2] & 0x7fffffff) << 32n) | BigInt(arr[3])) & ((1n << 53n) - 1n);
  return [a, b];
}

function resolveModelLabel(modelId: string | null): string {
  if (!modelId) return "";
  if (modelId === HEURISTIC_MODEL_ID) return HEURISTIC_MODEL_SPEC.label;
  return MAPLENET_MODEL_SPEC.label;
}

function currentKyokuSlice(events: MjaiAction[]): MjaiAction[] {
  let start = 0;
  for (let i = 0; i < events.length; i++) {
    if (events[i].type === "start_kyoku") start = i;
  }
  return events.slice(start);
}

export function buildMeldsDetail(events: MjaiAction[]): MeldDetail[][] {
  const melds: MeldDetail[][] = [[], [], [], []];
  for (const ev of currentKyokuSlice(events)) {
    const kind = ev.type;
    const actor = ev.actor;
    if (typeof actor !== "number" || actor < 0 || actor > 3) continue;
    const pai = typeof ev.pai === "string" ? ev.pai : null;
    if (kind === "chi" || kind === "pon" || kind === "daiminkan") {
      const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
      const tiles = pai ? [...consumed, pai] : consumed;
      const target = typeof ev.target === "number" ? ev.target : null;
      const from_rel = target !== null ? (target - actor + 4) % 4 : null;
      melds[actor].push({ type: kind, tiles, called: pai, from_rel });
    } else if (kind === "ankan") {
      const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
      const tiles = consumed.length === 4 ? consumed : pai ? [pai, pai, pai, pai] : [];
      const called = consumed[0] ?? pai;
      melds[actor].push({ type: "ankan", tiles, called, from_rel: null });
    } else if (kind === "kakan") {
      const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
      const tiles = pai && consumed.length ? [...consumed, pai] : pai ? [pai, pai, pai, pai] : consumed;
      const base = pai ? pai.replace(/r$/, "") : "";
      let upgraded = false;
      for (const existing of melds[actor]) {
        if (existing.type === "pon" && existing.tiles.length > 0 && existing.tiles[0].replace(/r$/, "") === base) {
          existing.type = "kakan";
          existing.tiles = pai ? [...existing.tiles, pai] : [...existing.tiles];
          upgraded = true;
          break;
        }
      }
      if (!upgraded) {
        melds[actor].push({ type: "kakan", tiles, called: pai, from_rel: null });
      }
    }
  }
  return melds;
}

export function computeKawaCalledSlots(events: MjaiAction[]): Set<number>[] {
  const counts = [0, 0, 0, 0];
  const called: Set<number>[] = [new Set(), new Set(), new Set(), new Set()];
  let lastDiscarder: number | null = null;
  for (const ev of currentKyokuSlice(events)) {
    const kind = ev.type;
    const actor = ev.actor;
    if (kind === "dahai" && typeof actor === "number" && actor >= 0 && actor < 4) {
      counts[actor] += 1;
      lastDiscarder = actor;
    } else if (kind === "chi" || kind === "pon" || kind === "daiminkan") {
      const tid = typeof ev.target === "number" ? ev.target : lastDiscarder;
      if (tid !== null && tid >= 0 && tid < 4 && counts[tid] > 0) {
        called[tid].add(counts[tid] - 1);
      }
    }
  }
  return called;
}

export function lastKyokuEvents(events: MjaiAction[]): MjaiAction[] | null {
  let end = -1;
  for (let i = events.length - 1; i >= 0; i--) {
    if (events[i].type === "end_kyoku") {
      end = i;
      break;
    }
  }
  if (end < 0) return null;
  let start = -1;
  for (let i = end - 1; i >= 0; i--) {
    if (events[i].type === "start_kyoku") {
      start = i;
      break;
    }
  }
  if (start < 0) return null;
  return events.slice(start, end + 1);
}

export function buildFinalResult(
  ruleSet: string,
  length: number,
  startingPoints: number,
  scores: number[],
  seatLabels: string[],
): FinalResult {
  const order = [0, 1, 2, 3].sort((a, b) => scores[b] - scores[a] || a - b);
  return {
    rule_set: ruleSet,
    rule_set_label: "天凤原生规则",
    length,
    starting_points: startingPoints,
    scores,
    ranking: order.map((pid, idx) => ({
      rank: idx + 1,
      player_id: pid,
      label: seatLabels[pid] || `P${pid}`,
      score: scores[pid],
      delta: scores[pid] - startingPoints,
    })),
  };
}

export class LocalGameSession {
  readonly id: string;
  readonly seats: SeatInfo[];
  readonly humanSeat: number | null;
  readonly seed: [bigint, bigint];
  readonly length: number;
  readonly ruleSet = "tenhou";
  readonly rules: RuleMap;

  speed: string;
  godView: boolean;
  paused = false;
  advisorOpen = false;
  advisorModels: string[];

  private models: LocalModelManager;
  private table!: WasmInteractiveTable;
  private result!: PollResult;
  private records: Record<number, string>[] = [];
  private redoRecords: Record<number, string>[] = [];
  private eventsLog: MjaiAction[][] = [];
  private openingEvents: MjaiAction[] = [];
  private carryEvents: MjaiAction[] = [];
  private stepEvents: MjaiAction[] = [];
  private mergedLastEvents: MjaiAction[] | null = null;
  private pendingSettlement: Settlement | null = null;
  private aiReactions = new Map<number, string>();
  private priorityCache = new Map<number, number>();
  private latestBelief: Belief | null = null;
  private beliefKey: string | null = null;
  private beliefVer = 0;
  private stateSeq = 0;
  private clientReadySeq = -1;
  private readyWaiters: Array<() => void> = [];
  private wakeWaiters: Array<() => void> = [];
  private closed = false;
  private replaySaved = false;
  private opQueue: Promise<unknown> = Promise.resolve();
  private onPushState: (state: GameState) => void;
  private onSaveReplay: (session: LocalGameSession, partial: boolean) => Promise<void>;

  constructor(
    id: string,
    body: CreateSessionBody,
    models: LocalModelManager,
    onPushState: (state: GameState) => void,
    onSaveReplay: (session: LocalGameSession, partial: boolean) => Promise<void>,
  ) {
    this.id = id;
    this.models = models;
    this.onPushState = onPushState;
    this.onSaveReplay = onSaveReplay;
    this.humanSeat = body.human_seat;
    this.length = body.length || 8;
    this.speed = body.speed in SPEEDS ? body.speed : DEFAULT_SPEED;
    this.godView = Boolean(body.god_view);
    this.rules = {
      ...TENHOU_RULES,
      negative_points_continue: Boolean(body.rules?.negative_points_continue ?? false),
    };
    this.advisorModels = (body.advisor_models ?? []).map((m) =>
      m === HEURISTIC_MODEL_ID ? HEURISTIC_MODEL_ID : MAPLENET_MODEL_ID,
    );

    if (body.seed != null && body.seed_key != null) {
      this.seed = [BigInt(body.seed), BigInt(body.seed_key)];
    } else {
      this.seed = randomSeedPair();
    }

    this.seats = body.seats.map((s, pid) => {
      const kind = s.kind as SeatKind;
      const model_id =
        kind === "model"
          ? s.model_id === HEURISTIC_MODEL_ID
            ? HEURISTIC_MODEL_ID
            : MAPLENET_MODEL_ID
          : null;
      const label =
        kind === "human"
          ? "人类"
          : kind === "tsumogiri"
            ? "摸切"
            : resolveModelLabel(model_id);
      return { player_id: pid, kind, model_id, label };
    });

    this.resetTable();
    void this.runAutoLoop();
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.opQueue.then(fn, fn);
    this.opQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  private newTable(): WasmInteractiveTable {
    const startPts = Number(this.rules.starting_points ?? 25000);
    return new WasmInteractiveTable(
      this.length,
      this.seed[0],
      this.seed[1],
      JSON.stringify([startPts, startPts, startPts, startPts]),
      Boolean(this.rules.negative_points_continue),
      true,
      Boolean(this.rules.aka_dora ?? true),
    );
  }

  private resetTable(): void {
    if (this.table) this.table.free();
    this.records = [];
    this.redoRecords = [];
    this.eventsLog = [];
    this.carryEvents = [];
    this.stepEvents = [];
    this.mergedLastEvents = null;
    this.latestBelief = null;
    this.beliefKey = null;
    this.pendingSettlement = null;
    this.replaySaved = false;
    this.stateSeq = 0;
    this.clearDecisionCache();
    this.table = this.newTable();
    this.result = JSON.parse(this.table.poll()) as PollResult;
    this.openingEvents = [...this.result.events];
  }

  private clearDecisionCache(): void {
    this.aiReactions.clear();
    this.priorityCache.clear();
  }

  get ended(): boolean {
    return this.result.status === "ended";
  }

  get actors(): number[] {
    return (this.result.actors ?? []).map(Number);
  }

  get viewer(): number {
    return this.humanSeat !== null ? this.humanSeat : 0;
  }

  private actorPriority(pid: number): number {
    const cached = this.priorityCache.get(pid);
    if (cached !== undefined) return cached;
    const meta = JSON.parse(this.table.player_meta_json(pid)) as PlayerMeta;
    const c = meta.last_cans;
    const tier =
      c.can_ron_agari || c.can_tsumo_agari
        ? 0
        : c.can_pon || c.can_daiminkan
          ? 1
          : c.can_chi
            ? 2
            : 3;
    this.priorityCache.set(pid, tier);
    return tier;
  }

  private isPass(text: string): boolean {
    try {
      return JSON.parse(text).type === "none";
    } catch {
      return false;
    }
  }

  private async aiReaction(pid: number): Promise<string> {
    const cached = this.aiReactions.get(pid);
    if (cached !== undefined) return cached;
    const seat = this.seats[pid];
    const reaction =
      seat.kind === "tsumogiri"
        ? tsumogiriAction(this.table, pid)
        : await this.models.policyAction(this.table, seat.model_id ?? MAPLENET_MODEL_ID, pid);
    this.aiReactions.set(pid, reaction);
    return reaction;
  }

  private async isHumanToAct(): Promise<boolean> {
    if (this.humanSeat === null || !this.actors.includes(this.humanSeat)) return false;
    const human = this.humanSeat;
    const tier = this.actorPriority(human);
    for (const pid of this.actors) {
      if (pid === human) continue;
      if (this.actorPriority(pid) < tier) {
        const react = await this.aiReaction(pid);
        if (!this.isPass(react)) return false;
      }
    }
    return true;
  }

  private async computeStatus(): Promise<Status> {
    if (this.pendingSettlement !== null) return "settlement";
    if (this.ended) return "ended";
    return (await this.isHumanToAct()) ? "waiting_human" : "acting";
  }

  private recordStep(reactions: Record<number, string>, result: PollResult, keepRedo: boolean): void {
    this.records.push(reactions);
    const stepEvs = [...result.events];
    let events = [...stepEvs];
    if (this.carryEvents.length > 0) {
      events = [...this.carryEvents, ...events];
      this.carryEvents = [];
    }
    this.stepEvents = stepEvs;
    this.mergedLastEvents = null;
    this.eventsLog.push(events);
    this.result = result;
    this.stateSeq += 1;
    if (!keepRedo) this.redoRecords = [];
    this.clearDecisionCache();
    this.maybeSettlement(events);
  }

  private maybeSettlement(batch: MjaiAction[]): void {
    if (!batch.some((e) => e.type === "end_kyoku")) return;
    let events: MjaiAction[] = [];
    try {
      const raw = JSON.parse(this.table.export_mjai_log());
      if (Array.isArray(raw) && raw.length > 0) events = raw;
    } catch {
      events = [];
    }
    if (events.length === 0) {
      events = [...this.openingEvents, ...this.eventsLog.flat()];
    }
    const kyokuEvents = lastKyokuEvents(events);
    if (!kyokuEvents) return;
    try {
      const payload = JSON.parse(analyze_kyoku_json(JSON.stringify(kyokuEvents))) as Settlement;
      payload.id = `${this.records.length}:${payload.kyoku ?? 0}`;
      this.latestBelief = null;
      this.beliefKey = null;
      this.pendingSettlement = payload;
    } catch (err) {
      console.error("Failed to build settlement:", err);
    }
  }

  private allEvents(): MjaiAction[] {
    return [...this.openingEvents, ...this.eventsLog.flat(), ...this.carryEvents];
  }

  exportFullMjaiEvents(): MjaiAction[] {
    try {
      const raw = JSON.parse(this.table.export_mjai_log());
      if (Array.isArray(raw) && raw.length > 0) return raw as MjaiAction[];
    } catch {
      /* fallback */
    }
    return this.allEvents();
  }

  getScores(): number[] {
    if (Array.isArray(this.result.scores) && this.result.scores.length === 4) {
      return this.result.scores.map(Number);
    }
    try {
      const snap = JSON.parse(this.table.snapshot(false, this.viewer)) as Board;
      if (Array.isArray(snap.scores) && snap.scores.length === 4) return snap.scores.map(Number);
    } catch {
      /* ignore */
    }
    return [25000, 25000, 25000, 25000];
  }

  private legalActions(humanToAct: boolean): HumanTurn | null {
    if (this.humanSeat === null || !humanToAct) return null;
    const human = this.humanSeat;
    const meta = JSON.parse(this.table.player_meta_json(human)) as PlayerMeta;
    const encoded = this.table.encode_obs(human, OBS_VERSION, false);
    let mask: boolean[];
    try {
      mask = Array.from(encoded.mask, (v) => Boolean(v));
    } finally {
      encoded.free();
    }

    const actions: LegalAction[] = [];
    const akaSuits: [string, number, number][] = [
      ["5mr", 4, 0],
      ["5pr", 13, 1],
      ["5sr", 22, 2],
    ];
    for (let idx = 0; idx < ACTION_SPACE; idx++) {
      if (!mask[idx]) continue;
      const mjai = JSON.parse(this.table.action_to_mjai(human, idx, undefined)) as MjaiAction;
      const kind = actionKind(idx);
      const label = actionLabel(idx);
      actions.push({ action: idx, kind, label, mjai });

      const consumed = mjai.consumed;
      if (
        (kind === "chi_low" || kind === "chi_mid" || kind === "chi_high" || kind === "pon") &&
        Array.isArray(consumed)
      ) {
        for (const [akaTile, fiveId, suitIdx] of akaSuits) {
          const plainTile = akaTile.slice(0, 2);
          if (!consumed.includes(akaTile) && !consumed.includes(plainTile)) continue;
          const hasAka = Boolean(meta.akas_in_hand[suitIdx]);
          const totalFive = Number(meta.tehai[fiveId] ?? 0);
          const nonAkaFive = totalFive - (hasAka ? 1 : 0);
          const cAka = consumed.filter((t) => t === akaTile).length;
          const cPlain = consumed.filter((t) => t === plainTile).length;
          let alt: string[] | null = null;
          if (cAka >= 1 && nonAkaFive >= cPlain + 1) {
            const pos = consumed.indexOf(akaTile);
            alt = [...consumed];
            alt[pos] = plainTile;
          } else if (cAka === 0 && cPlain >= 1 && hasAka) {
            const pos = consumed.indexOf(plainTile);
            alt = [...consumed];
            alt[pos] = akaTile;
          }
          if (alt) {
            actions.push({ action: idx, kind, label, mjai: { ...mjai, consumed: alt } });
          }
          break;
        }
      }
    }

    const kanOptions: { tile: string; mjai: MjaiAction }[] = [];
    if (meta.last_cans.can_kan) {
      for (const tile of [...meta.ankan_candidates, ...meta.kakan_candidates]) {
        kanOptions.push({
          tile,
          mjai: JSON.parse(this.table.action_to_mjai(human, 42, tile)) as MjaiAction,
        });
      }
    }

    const riichiDiscards: number[] = [];
    if (meta.last_cans.can_riichi) {
      for (const act of actions) {
        if (act.kind !== "discard" && act.kind !== "discard_aka") continue;
        const idx = act.action;
        const tid = idx <= 33 ? idx : idx === 34 ? 4 : idx === 35 ? 13 : idx === 36 ? 22 : -1;
        if (tid < 0 || meta.tehai[tid] <= 0) continue;
        const after = [...meta.tehai];
        after[tid] -= 1;
        try {
          if (calc_shanten_34(JSON.stringify(after), true) <= 0) {
            riichiDiscards.push(idx);
          }
        } catch {
          /* ignore */
        }
      }
    }

    return {
      player_id: human,
      actions,
      kan_options: kanOptions,
      can_pass: Boolean(meta.last_cans.can_pass),
      is_tsumogiri_only: actions.length === 1 && actions[0].kind === "discard",
      riichi_discards: riichiDiscards,
    };
  }

  private liveBeliefPayload(playerId: number): AdvisorPayload {
    const payload: AdvisorPayload = {
      available: false,
      reason: "viewer_not_deciding",
      player_id: playerId,
      opponents: [(playerId + 1) % 4, (playerId + 2) % 4, (playerId + 3) % 4],
    };
    if (
      this.advisorModels.length > 0 &&
      this.latestBelief !== null &&
      this.beliefKey !== null &&
      this.beliefKey.endsWith(`:${this.advisorModels[0]}`)
    ) {
      payload.belief = this.latestBelief;
      payload.model_id = this.advisorModels[0];
    }
    return payload;
  }

  private async advisorPayload(humanToAct: boolean): Promise<AdvisorPayload | null> {
    if (this.advisorModels.length === 0 || this.ended) return null;
    let playerId = this.viewer;
    if (this.humanSeat === null) {
      if (this.actors.length === 0) return { available: false, reason: "no_actor" };
      playerId = this.actors[0];
    } else if (!humanToAct) {
      return this.liveBeliefPayload(playerId);
    }
    if (!this.actors.includes(playerId)) {
      return this.liveBeliefPayload(playerId);
    }
    try {
      const evals = [];
      for (const mid of this.advisorModels) {
        evals.push(await this.models.evaluateOne(this.table, playerId, mid));
      }
      if (evals[0]?.belief) {
        this.latestBelief = evals[0].belief;
        this.beliefKey = `${this.records.length}:${this.advisorModels[0]}`;
        this.beliefVer += 1;
      }
      const mask = evals[0]?.mask ?? new Array<boolean>(ACTION_SPACE).fill(false);
      return {
        available: true,
        player_id: playerId,
        opponents: [(playerId + 1) % 4, (playerId + 2) % 4, (playerId + 3) % 4],
        models: evals,
        consensus: buildConsensus(evals, mask),
      };
    } catch (err) {
      return { available: false, reason: "error", error: String(err) };
    }
  }

  private async needsBeliefRefresh(): Promise<boolean> {
    if (
      !this.advisorOpen ||
      this.advisorModels.length === 0 ||
      this.ended ||
      this.pendingSettlement !== null ||
      (await this.isHumanToAct())
    ) {
      return false;
    }
    const key = `${this.records.length}:${this.advisorModels[0]}`;
    if (this.beliefKey === key) return false;
    if (this.eventsLog.length > 0 && this.latestBelief !== null) {
      const batch = this.eventsLog[this.eventsLog.length - 1];
      const infoTypes = new Set([
        "dahai",
        "chi",
        "pon",
        "daiminkan",
        "ankan",
        "kakan",
        "reach",
        "start_kyoku",
      ]);
      if (!batch.some((ev) => infoTypes.has(ev.type))) return false;
    }
    return true;
  }

  private async refreshBelief(): Promise<boolean> {
    if (this.advisorModels.length === 0 || this.ended || this.pendingSettlement !== null) return false;
    const modelId = this.advisorModels[0];
    const stepAtStart = this.records.length;
    try {
      const belief = await this.models.evaluateBelief(this.table, this.viewer, modelId);
      if (!belief) return false;
      this.latestBelief = belief;
      this.beliefKey = `${stepAtStart}:${modelId}`;
      this.beliefVer += 1;
      return true;
    } catch {
      return false;
    }
  }

  async clientState(): Promise<GameState> {
    const board = JSON.parse(this.table.snapshot(true, this.viewer)) as Board;
    const allEvs = this.allEvents();
    const meldsDetail = buildMeldsDetail(allEvs);
    const calledSlots = computeKawaCalledSlots(allEvs);
    for (let i = 0; i < board.players.length; i++) {
      const player = board.players[i];
      player.melds_detail = meldsDetail[i] ?? [];
      const calledSet = calledSlots[i] ?? new Set<number>();
      let slotIdx = 0;
      for (const item of player.kawa ?? []) {
        if (!item) continue;
        item.called = calledSet.has(slotIdx)
          ? ({ called_away: true } as unknown as { consumed: string[]; target: string })
          : null;
        slotIdx += 1;
      }
    }

    if (this.pendingSettlement !== null) {
      const revealedMeta = new Map<number, string | null>();
      if (this.pendingSettlement.kind === "ryukyoku") {
        for (const entry of this.pendingSettlement.ryukyoku_hands ?? []) {
          revealedMeta.set(entry.player_id, null);
        }
      } else if (this.pendingSettlement.kind === "hora") {
        for (const win of this.pendingSettlement.wins ?? []) {
          revealedMeta.set(win.actor, win.is_tsumo && win.win_tile ? win.win_tile : null);
        }
      }
      if (revealedMeta.size > 0 && board.hidden?.players) {
        board.revealed = board.hidden.players
          .filter((p) => revealedMeta.has(p.player_id))
          .map((p) => ({ ...p, last_tsumo: revealedMeta.get(p.player_id) ?? null }));
      }
    }

    const humanToAct = this.pendingSettlement === null && !this.ended ? await this.isHumanToAct() : false;
    const status = await this.computeStatus();
    const finalResult =
      this.ended && this.pendingSettlement === null
        ? buildFinalResult(
            this.ruleSet,
            this.length,
            Number(this.rules.starting_points ?? 25000),
            this.getScores(),
            this.seats.map((s) => s.label),
          )
        : null;

    return {
      session_id: this.id,
      status,
      step: this.records.length,
      state_seq: this.stateSeq,
      seed: [Number(this.seed[0]), Number(this.seed[1])],
      length: this.length,
      speed: this.speed,
      god_view: this.godView,
      paused: this.paused,
      rule_set: this.ruleSet,
      rule_set_label: "天凤原生规则",
      rules: { ...this.rules },
      advisor_models: [...this.advisorModels],
      advisor_open: this.advisorOpen,
      belief_ver: this.beliefVer,
      human_seat: this.humanSeat,
      seats: this.seats.map((s) => ({ ...s })),
      actors: this.actors,
      can_undo: this.records.length > 0,
      can_redo: this.redoRecords.length > 0,
      board,
      human_turn: this.pendingSettlement !== null ? null : this.legalActions(humanToAct),
      advisor: this.pendingSettlement !== null ? null : await this.advisorPayload(humanToAct),
      settlement: this.pendingSettlement,
      final_result: finalResult,
      last_events:
        this.carryEvents.length > 0
          ? [...this.carryEvents]
          : this.mergedLastEvents !== null
            ? [...this.mergedLastEvents]
            : this.eventsLog.length > 0
              ? [...this.stepEvents]
              : [...this.openingEvents],
    };
  }

  private async maybeAutoSaveOnEnd(): Promise<void> {
    if (this.ended && this.pendingSettlement === null && !this.replaySaved) {
      this.replaySaved = true;
      try {
        await this.onSaveReplay(this, false);
      } catch (err) {
        console.error("Failed to auto-save replay:", err);
      }
    }
  }

  // ------------------------------------------------------------------ commands

  getState(): Promise<GameState> {
    return this.enqueue(() => this.clientState());
  }

  submitHuman(payload: {
    action?: number;
    mjai?: unknown;
    kan_tile?: string;
    discard?: string;
  }): Promise<GameState> {
    return this.enqueue(async () => {
      if (this.humanSeat === null) throw new Error("this session has no human seat");
      if (this.ended) throw new Error("the game has already ended");
      if (!this.actors.includes(this.humanSeat)) throw new Error("it is not the human seat's turn now");
      if (!(await this.isHumanToAct())) throw new Error("a higher-priority decision is pending");

      if (payload.action === 37 && payload.discard) {
        await this.submitRiichi(payload.discard);
      } else {
        const text = this.payloadToMjai(payload);
        await this.applyHumanAction(text);
      }
      await this.maybeAutoSaveOnEnd();
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  private payloadToMjai(payload: { action?: number; mjai?: unknown; kan_tile?: string }): string {
    const human = this.humanSeat!;
    if (payload.mjai !== undefined && payload.mjai !== null) {
      return typeof payload.mjai === "string" ? payload.mjai : JSON.stringify(payload.mjai);
    }
    if (payload.action === undefined) throw new Error("payload must contain either `action` or `mjai`");
    if (payload.action < 0 || payload.action >= ACTION_SPACE) {
      throw new Error(`action out of range: ${payload.action}`);
    }
    return this.table.action_to_mjai(human, payload.action, payload.kan_tile);
  }

  private async applyHumanAction(text: string): Promise<void> {
    const human = this.humanSeat!;
    const humanTier = this.actorPriority(human);
    const humanPasses = this.isPass(text);
    const reactions: Record<number, string> = {};
    for (const pid of this.actors) {
      if (pid === human) continue;
      const tier = this.actorPriority(pid);
      if (tier < humanTier) continue;
      if (tier === humanTier || humanPasses) {
        reactions[pid] = await this.aiReaction(pid);
      }
    }
    reactions[human] = text;
    const res = JSON.parse(this.table.step(JSON.stringify(reactions))) as PollResult;
    this.recordStep(reactions, res, false);
  }

  private async submitRiichi(discard: string): Promise<void> {
    const legal = this.legalActions(true);
    if (!legal) throw new Error("riichi is not available now");
    const valid = new Set(legal.riichi_discards ?? []);
    const target = legal.actions.find(
      (a) =>
        (a.kind === "discard" || a.kind === "discard_aka") &&
        valid.has(a.action) &&
        a.mjai.pai === discard,
    );
    if (!target) throw new Error(`cannot declare riichi while discarding ${discard}`);

    await this.applyHumanAction(this.payloadToMjai({ action: 37 }));
    const reachStepEvents = [...this.stepEvents];

    const follow = this.legalActions(true);
    if (!follow) throw new Error("riichi discard is no longer available");
    const chosen = follow.actions.find(
      (a) => (a.kind === "discard" || a.kind === "discard_aka") && a.mjai.pai === discard,
    );
    if (!chosen) throw new Error(`cannot discard ${discard} after declaring riichi`);
    await this.applyHumanAction(JSON.stringify(chosen.mjai));
    this.mergedLastEvents = [...reachStepEvents, ...this.stepEvents];
  }

  ackSettlement(): Promise<GameState> {
    return this.enqueue(async () => {
      if (this.pendingSettlement !== null) {
        const settled = this.pendingSettlement;
        this.pendingSettlement = null;
        if (this.length === 1 && settled.kind === "hora") {
          const scores = settled.scores_after ?? this.getScores();
          this.result = { status: "ended", events: [], actors: [], scores };
          this.stateSeq += 1;
          this.clearDecisionCache();
        } else {
          if (this.result.status === "kyoku_end") {
            const resumed = JSON.parse(this.table.poll()) as PollResult;
            this.carryEvents.push(...resumed.events);
            this.result = resumed;
            this.clearDecisionCache();
          }
          this.stateSeq += 1;
        }
      }
      await this.maybeAutoSaveOnEnd();
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  configure(patch: {
    god_view?: boolean;
    speed?: string;
    advisor_models?: string[];
    advisor_open?: boolean;
    paused?: boolean;
  }): Promise<GameState> {
    return this.enqueue(async () => {
      if (patch.god_view !== undefined) this.godView = Boolean(patch.god_view);
      if (patch.paused !== undefined) {
        this.paused = Boolean(patch.paused);
        this.notifyReady();
      }
      if (patch.advisor_open !== undefined) this.advisorOpen = Boolean(patch.advisor_open);
      if (patch.speed !== undefined) {
        if (!(patch.speed in SPEEDS)) throw new Error(`unknown speed: ${patch.speed}`);
        this.speed = patch.speed;
        this.notifyReady();
      }
      if (patch.advisor_models !== undefined) {
        const mapped = patch.advisor_models.map((m) =>
          m === HEURISTIC_MODEL_ID ? HEURISTIC_MODEL_ID : MAPLENET_MODEL_ID,
        );
        if (JSON.stringify(mapped) !== JSON.stringify(this.advisorModels)) {
          this.latestBelief = null;
          this.beliefKey = null;
        }
        this.advisorModels = mapped;
      }
      if (await this.needsBeliefRefresh()) {
        await this.refreshBelief();
      }
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  private replayUpto(upto: number): {
    table: WasmInteractiveTable;
    result: PollResult;
    eventsLog: MjaiAction[][];
    opening: MjaiAction[];
  } {
    const table = this.newTable();
    let result = JSON.parse(table.poll()) as PollResult;
    const opening = [...result.events];
    const eventsLog: MjaiAction[][] = [];
    let carry: MjaiAction[] = [];
    for (let i = 0; i < upto; i++) {
      if (result.status === "kyoku_end") {
        const resumed = JSON.parse(table.poll()) as PollResult;
        carry.push(...resumed.events);
        result = resumed;
      }
      result = JSON.parse(table.step(JSON.stringify(this.records[i]))) as PollResult;
      eventsLog.push([...carry, ...result.events]);
      carry = [];
    }
    return { table, result, eventsLog, opening };
  }

  private rebuild(upto: number): void {
    const { table, result, eventsLog, opening } = this.replayUpto(upto);
    this.table.free();
    this.table = table;
    this.result = result;
    this.eventsLog = eventsLog;
    this.openingEvents = opening;
    this.carryEvents = [];
    this.stepEvents = eventsLog.length > 0 ? [...eventsLog[eventsLog.length - 1]] : [];
    this.mergedLastEvents = null;
    this.pendingSettlement = null;
    this.replaySaved = false;
    this.stateSeq += 1;
    this.clearDecisionCache();
    this.records = this.records.slice(0, upto);
    if (result.status === "kyoku_end") {
      this.maybeSettlement(eventsLog.length > 0 ? eventsLog[eventsLog.length - 1] : opening);
    }
  }

  private humanMustDecide(table: WasmInteractiveTable, result: PollResult): boolean {
    if (this.humanSeat === null || !(result.actors ?? []).includes(this.humanSeat)) return false;
    const meta = JSON.parse(table.player_meta_json(this.humanSeat)) as PlayerMeta;
    if (meta.self_riichi_declared && !meta.self_riichi_accepted) return false;
    if (!(meta.self_riichi_accepted || meta.self_riichi_declared)) return true;
    if (meta.last_cans.can_kan) return true;
    const encoded = table.encode_obs(this.humanSeat, OBS_VERSION, false);
    try {
      let legal = 0;
      for (let i = 0; i < encoded.mask.length; i++) if (encoded.mask[i]) legal += 1;
      return legal !== 1;
    } finally {
      encoded.free();
    }
  }

  private humanDecisionPoints(): number[] {
    if (this.humanSeat === null) return [];
    const human = this.humanSeat;
    const table = this.newTable();
    try {
      let result = JSON.parse(table.poll()) as PollResult;
      const points: number[] = [];
      for (let idx = 0; idx < this.records.length; idx++) {
        if (result.status === "kyoku_end") {
          result = JSON.parse(table.poll()) as PollResult;
        }
        if (this.humanMustDecide(table, result) && human in this.records[idx]) {
          points.push(idx);
        }
        result = JSON.parse(table.step(JSON.stringify(this.records[idx]))) as PollResult;
      }
      return points;
    } finally {
      table.free();
    }
  }

  undo(): Promise<GameState> {
    return this.enqueue(async () => {
      if (this.records.length === 0) throw new Error("nothing to undo");
      const cursor = this.records.length;
      let target = cursor - 1;
      if (this.humanSeat !== null) {
        const prior = this.humanDecisionPoints().filter((p) => p < cursor);
        if (prior.length > 0) target = prior[prior.length - 1];
      }
      const removed = this.records.slice(target);
      this.redoRecords = removed.reverse();
      this.rebuild(target);
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  redo(): Promise<GameState> {
    return this.enqueue(async () => {
      if (this.redoRecords.length === 0) throw new Error("nothing to redo");
      if (this.result.status === "kyoku_end") {
        this.pendingSettlement = null;
        const resumed = JSON.parse(this.table.poll()) as PollResult;
        this.carryEvents.push(...resumed.events);
        this.result = resumed;
      }
      const reactions = this.redoRecords.pop()!;
      const result = JSON.parse(this.table.step(JSON.stringify(reactions))) as PollResult;
      this.recordStep(reactions, result, true);
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  rewind(index: number): Promise<GameState> {
    return this.enqueue(async () => {
      const clamped = Math.max(0, Math.min(Math.floor(index), this.records.length));
      const removed = this.records.slice(clamped);
      this.redoRecords = removed.reverse();
      this.rebuild(clamped);
      const state = await this.clientState();
      this.onPushState(state);
      this.wake();
      return state;
    });
  }

  timeline(): Promise<Timeline> {
    return this.enqueue(async () => ({
      cursor: this.records.length,
      opening: [...this.openingEvents],
      records: this.records.map((rec, i) => ({
        index: i,
        actions: Object.fromEntries(
          Object.entries(rec).map(([pid, text]) => [pid, JSON.parse(text) as MjaiAction]),
        ),
        events: this.eventsLog[i] ?? [],
      })),
    }));
  }

  log(): Promise<{ events: MjaiAction[]; seed: number[] | null }> {
    return this.enqueue(async () => ({
      events: this.exportFullMjaiEvents(),
      seed: [Number(this.seed[0]), Number(this.seed[1])],
    }));
  }

  markClientReady(seq: number): void {
    if (seq > this.clientReadySeq) {
      this.clientReadySeq = seq;
    }
    this.notifyReady();
  }

  private notifyReady(): void {
    const waiters = this.readyWaiters.splice(0);
    for (const fn of waiters) fn();
  }

  private wake(): void {
    const waiters = this.wakeWaiters.splice(0);
    for (const fn of waiters) fn();
    this.notifyReady();
  }

  private waitWakeup(timeoutMs = 2000): Promise<void> {
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        resolve();
      };
      const timer = setTimeout(finish, timeoutMs);
      this.wakeWaiters.push(finish);
    });
  }

  private async waitClientReady(targetSeq: number, timeoutMs = 8000): Promise<boolean> {
    const deadline = Date.now() + timeoutMs;
    while (this.clientReadySeq < targetSeq) {
      if (this.closed || this.paused || this.ended || this.speed === "instant") return false;
      const rem = deadline - Date.now();
      if (rem <= 0) return false;
      await new Promise<void>((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(finish, rem);
        this.readyWaiters.push(finish);
      });
    }
    return true;
  }

  private forcedDiscard(): MjaiAction | null {
    if (this.humanSeat === null || this.ended) return null;
    const human = this.humanSeat;
    const meta = JSON.parse(this.table.player_meta_json(human)) as PlayerMeta;
    if (!(meta.self_riichi_accepted || meta.self_riichi_declared)) return null;
    if (meta.last_cans.can_kan) return null;
    const encoded = this.table.encode_obs(human, OBS_VERSION, false);
    let legal: number[] = [];
    try {
      for (let i = 0; i < ACTION_SPACE; i++) if (encoded.mask[i]) legal.push(i);
    } finally {
      encoded.free();
    }
    if (legal.length !== 1) return null;
    const kind = actionKind(legal[0]);
    if (kind !== "discard" && kind !== "discard_aka") return null;
    return JSON.parse(this.table.action_to_mjai(human, legal[0], undefined)) as MjaiAction;
  }

  private async runAutoLoop(): Promise<void> {
    while (!this.closed) {
      let stepSeq = -1;
      let shouldStep = false;
      let isForced = false;
      let needBelief = false;

      await this.enqueue(async () => {
        if (this.closed) return;
        if (this.ended || this.pendingSettlement !== null || this.paused) return;
        const humanToAct = await this.isHumanToAct();
        if (humanToAct) {
          if (this.forcedDiscard() !== null) {
            shouldStep = true;
            isForced = true;
            stepSeq = this.stateSeq;
          }
          return;
        }
        if (this.actors.length > 0) {
          shouldStep = true;
          stepSeq = this.stateSeq;
        }
        needBelief = await this.needsBeliefRefresh();
      });

      if (needBelief && !this.closed) {
        await this.enqueue(async () => {
          if (await this.refreshBelief()) {
            this.onPushState(await this.clientState());
          }
        });
      }

      if (!shouldStep) {
        await this.waitWakeup(1000);
        continue;
      }

      if (this.speed !== "instant") {
        await this.waitClientReady(stepSeq, 8000);
        const think = THINK_DELAYS[this.speed] ?? 0;
        if (think > 0 && !this.closed && !this.paused) {
          await new Promise((r) => setTimeout(r, think));
        }
      } else {
        // Yield a tick so RPC messages stay responsive in instant mode.
        await new Promise((r) => setTimeout(r, 0));
      }

      if (this.closed) break;

      await this.enqueue(async () => {
        if (this.closed || this.paused || this.ended || this.pendingSettlement !== null) return;
        if (isForced) {
          if (!(await this.isHumanToAct())) return;
          const forced = this.forcedDiscard();
          if (!forced) return;
          await this.applyHumanAction(JSON.stringify(forced));
        } else {
          if (await this.isHumanToAct()) return;
          const actors = this.actors;
          if (actors.length === 0) return;
          const reactions: Record<number, string> = {};
          if (this.humanSeat !== null && actors.includes(this.humanSeat)) {
            const hTier = this.actorPriority(this.humanSeat);
            for (const pid of actors) {
              if (pid !== this.humanSeat && this.actorPriority(pid) < hTier) {
                reactions[pid] = await this.aiReaction(pid);
              }
            }
          } else {
            for (const pid of actors) {
              reactions[pid] = await this.aiReaction(pid);
            }
          }
          const res = JSON.parse(this.table.step(JSON.stringify(reactions))) as PollResult;
          this.recordStep(reactions, res, false);
        }
        await this.maybeAutoSaveOnEnd();
        const state = await this.clientState();
        this.onPushState(state);
      });
    }
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.wake();
    await this.enqueue(async () => {
      if (!this.replaySaved) {
        this.replaySaved = true;
        try {
          await this.onSaveReplay(this, !this.ended);
        } catch (err) {
          console.error("Failed to save partial replay on exit:", err);
        }
      }
      if (this.table) {
        this.table.free();
      }
    });
  }
}
