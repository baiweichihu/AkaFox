/** Browser-local replay manager: IndexedDB persistence, frame stepping, AI analysis, and human stats. */

import type {
  BestWinRecord,
  Board,
  HumanStats,
  MeldDetail,
  MjaiAction,
  RecentRankPoint,
  ReplayAnalysisReport,
  ReplayAnalysisSummary,
  ReplayDecision,
  ReplayDetail,
  ReplayFramePayload,
  ReplayImportPreview,
  ReplayKyokuIndex,
  ReplayKyokuRating,
  ReplaySummary,
  SeatInfo,
  Settlement,
  TopKEntry,
} from "../types";
import {
  WasmPlayerState,
  analyze_kyoku_json,
  heuristic_evaluate_json,
  score_opening_hand_wasm,
} from "../wasm-pkg/akafox_wasm";
import {
  FRAME_EVENTS,
  HEURISTIC_MODEL_ID,
  HEURISTIC_MODEL_SPEC,
  MAPLENET_MODEL_ID,
  MAPLENET_MODEL_SPEC,
  OBS_VERSION,
  WINDS_ASCII,
  actionKind,
  actionLabel,
  boardKyoku0Based,
  computeRanks,
  doraNext,
  gradeForRating,
  mapMjaiToAction,
  round4,
  roundLabel,
  softmax,
} from "./constants";
import { LocalModelManager, type PlayerMeta, remainingFromSnapshot } from "./onnx";
import { LocalGameSession, buildFinalResult } from "./session";
import { type ReplayDb, type StoredReplay, createReplayDb } from "./storage";

interface BuiltFrame {
  step: number;
  kyoku_index: number;
  kyoku_step: number;
  kyoku_label: string;
  actor: number | null;
  event: MjaiAction;
  board: Board;
  settlement: Settlement | null;
}

function nowIso(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function makeReplayId(): string {
  const bytes = new Uint8Array(6);
  if (typeof crypto !== "undefined" && crypto.getRandomValues) {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 6; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  return `rep_${hex}`;
}

function parseRawEvents(raw: string): MjaiAction[] {
  const text = raw.trim();
  if (!text) throw new Error("请输入 MJAI 日志内容");
  if (text.startsWith("[")) {
    const parsed = JSON.parse(text);
    if (!Array.isArray(parsed)) throw new Error("JSON 根节点必须是事件数组");
    return parsed as MjaiAction[];
  }
  const events: MjaiAction[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const obj = JSON.parse(line);
    if (obj && typeof obj === "object" && !Array.isArray(obj)) {
      events.push(obj as MjaiAction);
    }
  }
  if (events.length === 0) throw new Error("未解析到任何 MJAI 事件");
  return events;
}

function validateMjaiEvents(events: MjaiAction[]): ReplayImportPreview {
  const startKyokus = events.filter((e) => e.type === "start_kyoku");
  if (startKyokus.length === 0) {
    throw new Error("牌谱中未找到任何 start_kyoku 事件");
  }
  let hasAllHands = true;
  let maxKyoku0 = 0;
  let lastScores = [25000, 25000, 25000, 25000];
  let seatNames = ["东家", "南家", "西家", "北家"];

  for (const ev of events) {
    if (ev.type === "start_game" && Array.isArray(ev.names) && ev.names.length === 4) {
      seatNames = (ev.names as unknown[]).map((n, i) => String(n || `P${i}`));
    } else if (ev.type === "start_kyoku") {
      const bakaze = String(ev.bakaze ?? "E");
      const k1 = Number(ev.kyoku ?? 1);
      maxKyoku0 = Math.max(maxKyoku0, boardKyoku0Based(bakaze, k1));
      if (Array.isArray(ev.scores) && ev.scores.length === 4) {
        lastScores = (ev.scores as unknown[]).map(Number);
      }
      const tehais = ev.tehais as unknown[][] | undefined;
      if (Array.isArray(tehais)) {
        for (const h of tehais) {
          if (Array.isArray(h) && h.some((t) => String(t) === "?")) {
            hasAllHands = false;
          }
        }
      }
    } else if (ev.type === "reach_accepted") {
      const a = Number(ev.actor ?? -1);
      if (a >= 0 && a < 4) lastScores[a] -= 1000;
    } else if ((ev.type === "hora" || ev.type === "ryukyoku") && Array.isArray(ev.deltas)) {
      const d = (ev.deltas as unknown[]).map(Number);
      if (d.length === 4) {
        for (let i = 0; i < 4; i++) lastScores[i] += d[i];
      }
    }
  }

  // Sanity-check event replay on PlayerState(0)
  const ps = new WasmPlayerState(0);
  try {
    for (const ev of events) {
      if (ev.type === "start_game" || ev.type === "end_game") continue;
      try {
        ps.update(JSON.stringify(ev));
      } catch {
        /* tolerate non-standard extensions while validating */
      }
    }
  } finally {
    ps.free();
  }

  const length = maxKyoku0 >= 4 ? 8 : startKyokus.length === 1 ? 1 : 4;
  const ranks = computeRanks(lastScores);
  return {
    kyoku_count: startKyokus.length,
    has_all_hands: hasAllHands,
    scores: lastScores,
    ranks,
    length,
    seat_names: seatNames,
    default_title: `导入牌谱 · ${startKyokus.length}局`,
  };
}

function buildReplayFrames(
  events: MjaiAction[],
  viewer = 0,
): { frames: BuiltFrame[]; kyokus: ReplayKyokuIndex[] } {
  const frames: BuiltFrame[] = [];
  const kyokus: ReplayKyokuIndex[] = [];

  let hasAllHands = true;
  for (const ev of events) {
    if (ev.type === "start_kyoku") {
      const tehais = ev.tehais as unknown[][] | undefined;
      if (Array.isArray(tehais)) {
        for (const h of tehais) {
          if (Array.isArray(h) && h.some((t) => String(t) === "?")) hasAllHands = false;
        }
      }
    }
  }

  const states: (WasmPlayerState | null)[] = [null, null, null, null];
  const freeStates = () => {
    for (let i = 0; i < 4; i++) {
      if (states[i]) {
        states[i]!.free();
        states[i] = null;
      }
    }
  };

  let bakaze = "E";
  let kyoku1 = 1;
  let honba = 0;
  let kyotaku = 0;
  let oya = 0;
  let scores = [25000, 25000, 25000, 25000];
  let doraIndicators: string[] = [];
  let tilesLeft = 70;
  let tsumoActor = 0;
  let lastTsumo: (string | null)[] = [null, null, null, null];
  let kawas: Record<string, unknown>[][] = [[], [], [], []];
  let fuuros: string[][][] = [[], [], [], []];
  let ankans: string[][] = [[], [], [], []];
  let meldsDetail: MeldDetail[][] = [[], [], [], []];
  let riichiDeclared = [false, false, false, false];
  let riichiAccepted = [false, false, false, false];
  let lastTedashi: (string | null)[] = [null, null, null, null];
  let riichiSutehai: (string | null)[] = [null, null, null, null];
  let tehaiCounts = [13, 13, 13, 13];
  let hasTsumo = [false, false, false, false];
  let pendingRiichiDiscard = [false, false, false, false];
  let lastDiscarder: number | null = null;
  let curKyokuEvents: MjaiAction[] = [];
  let curKyokuIdx = -1;
  let curStartStep = 0;
  let ryukyokuRevealedPids = new Set<number>();
  let curOpeningScores: (number | null)[] = [null, null, null, null];

  const updateStates = (evJson: string) => {
    for (let pid = 0; pid < 4; pid++) {
      if ((hasAllHands || pid === viewer) && states[pid]) {
        try {
          states[pid]!.update(evJson);
        } catch {
          /* ignore */
        }
      }
    }
  };

  const makeSnapshot = (
    endedRound: boolean,
    settlement: Settlement | null,
    ev: MjaiAction,
  ): BuiltFrame => {
    const doraSet = new Set(doraIndicators.map((d) => doraNext(d).replace(/r$/, "")));
    const playersView = [0, 1, 2, 3].map((pid) => ({
      player_id: pid,
      kawa: kawas[pid].map((item) => ({
        ...item,
        is_dora: doraSet.has(String(item.tile ?? "").replace(/r$/, "")),
      })),
      fuuro: fuuros[pid].map((m) => [...m]),
      ankan: [...ankans[pid]],
      melds_detail: meldsDetail[pid].map((m) => ({ ...m, tiles: [...m.tiles] })),
      tehai_count: tehaiCounts[pid],
      has_tsumo: hasTsumo[pid],
      riichi_declared: riichiDeclared[pid],
      riichi_accepted: riichiAccepted[pid],
      last_tedashi: lastTedashi[pid],
      riichi_sutehai: riichiSutehai[pid],
    }));

    const viewerMeta = states[viewer]
      ? (JSON.parse(states[viewer]!.meta_json()) as PlayerMeta)
      : null;

    const board: Board = {
      viewer,
      kyoku: boardKyoku0Based(bakaze, kyoku1),
      honba,
      kyotaku,
      bakaze,
      jikaze: WINDS_ASCII[(viewer - oya + 4) % 4],
      is_all_last: bakaze === "S" && kyoku1 === 4,
      oya,
      scores: [...scores],
      tiles_left: tilesLeft,
      dora_indicators: [...doraIndicators],
      self_tehai: viewerMeta ? [...viewerMeta.tehai] : new Array<number>(34).fill(0),
      self_akas: viewerMeta ? viewerMeta.akas_in_hand.map((b) => (b ? 1 : 0)) : [0, 0, 0],
      self_shanten: viewerMeta ? viewerMeta.shanten : 8,
      self_waits: viewerMeta ? [...viewerMeta.waits] : [],
      self_at_furiten: viewerMeta ? viewerMeta.at_furiten : false,
      self_can_riichi: viewerMeta ? viewerMeta.last_cans.can_riichi : false,
      players: playersView as unknown as Board["players"],
      ended: endedRound,
      tsumo_actor: tsumoActor,
      self_tsumo: hasTsumo[viewer] ? (viewerMeta?.last_self_tsumo ?? lastTsumo[viewer]) : null,
    };

    if (hasAllHands && states.every((s) => s !== null)) {
      const allHiddenPlayers = [0, 1, 2, 3].map((pid) => {
        const m = JSON.parse(states[pid]!.meta_json()) as PlayerMeta;
        return {
          player_id: pid,
          tehai: [...m.tehai],
          akas: m.akas_in_hand.map((b) => (b ? 1 : 0)),
          shanten: m.shanten,
          waits: [...m.waits],
          at_furiten: m.at_furiten,
          last_tsumo: hasTsumo[pid] ? lastTsumo[pid] : null,
        };
      });
      board.hidden = {
        players: allHiddenPlayers,
        yama: [],
        rinshan: [],
        dora_indicators_remaining: [],
        ura_indicators: [],
        haipai: [],
      };
      if (ryukyokuRevealedPids.size > 0) {
        board.revealed = allHiddenPlayers.filter((p) => ryukyokuRevealedPids.has(p.player_id));
      }
    }

    return {
      step: frames.length,
      kyoku_index: curKyokuIdx,
      kyoku_step: frames.length - curStartStep,
      kyoku_label: roundLabel(bakaze, kyoku1, honba),
      actor: typeof ev.actor === "number" ? ev.actor : null,
      event: ev,
      board,
      settlement,
    };
  };

  try {
    for (const ev of events) {
      const kind = ev.type;
      const evJson = JSON.stringify(ev);

      if (kind === "start_kyoku") {
        curKyokuIdx += 1;
        curStartStep = frames.length;
        curKyokuEvents = [ev];
        bakaze = String(ev.bakaze ?? "E");
        kyoku1 = Number(ev.kyoku ?? 1);
        honba = Number(ev.honba ?? 0);
        kyotaku = Number(ev.kyotaku ?? 0);
        oya = Number(ev.oya ?? 0);
        scores = Array.isArray(ev.scores) ? (ev.scores as unknown[]).map(Number) : [25000, 25000, 25000, 25000];
        doraIndicators = ev.dora_marker ? [String(ev.dora_marker)] : [];
        const rawTehais = (ev.tehais as string[][] | undefined) ?? [];
        const doraMarker = doraIndicators[0] ?? undefined;
        curOpeningScores = [0, 1, 2, 3].map((pid) => {
          const hand = rawTehais[pid];
          if (!Array.isArray(hand)) return null;
          try {
            const val = score_opening_hand_wasm(
              JSON.stringify(hand),
              doraMarker,
              bakaze,
              WINDS_ASCII[(pid - oya + 4) % 4],
            );
            return typeof val === "number" ? val : null;
          } catch {
            return null;
          }
        });

        tilesLeft = 70;
        tsumoActor = oya;
        lastTsumo = [null, null, null, null];
        kawas = [[], [], [], []];
        fuuros = [[], [], [], []];
        ankans = [[], [], [], []];
        meldsDetail = [[], [], [], []];
        riichiDeclared = [false, false, false, false];
        riichiAccepted = [false, false, false, false];
        lastTedashi = [null, null, null, null];
        riichiSutehai = [null, null, null, null];
        tehaiCounts = [13, 13, 13, 13];
        hasTsumo = [false, false, false, false];
        pendingRiichiDiscard = [false, false, false, false];
        lastDiscarder = null;
        ryukyokuRevealedPids = new Set();

        freeStates();
        for (let pid = 0; pid < 4; pid++) {
          if (hasAllHands || pid === viewer) {
            const ps = new WasmPlayerState(pid);
            try {
              ps.update(evJson);
            } catch {
              /* ignore */
            }
            states[pid] = ps;
          }
        }
        frames.push(makeSnapshot(false, null, ev));
        continue;
      }

      if (curKyokuIdx < 0 || !FRAME_EVENTS.has(kind)) continue;
      curKyokuEvents.push(ev);
      updateStates(evJson);

      const actor = typeof ev.actor === "number" ? ev.actor : -1;
      if (kind === "tsumo" && actor >= 0 && actor < 4) {
        tilesLeft = Math.max(0, tilesLeft - 1);
        tsumoActor = actor;
        lastTsumo[actor] = typeof ev.pai === "string" ? ev.pai : null;
        tehaiCounts[actor] += 1;
        hasTsumo[actor] = true;
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "dahai" && actor >= 0 && actor < 4) {
        const pai = String(ev.pai ?? "");
        const tsumogiri = Boolean(ev.tsumogiri);
        const isRiichi = pendingRiichiDiscard[actor];
        pendingRiichiDiscard[actor] = false;
        kawas[actor].push({
          tile: pai,
          is_tedashi: !tsumogiri,
          is_riichi: isRiichi,
          is_dora: false,
          called: null,
          kan: null,
        });
        if (!tsumogiri) lastTedashi[actor] = pai;
        if (isRiichi) riichiSutehai[actor] = pai;
        tehaiCounts[actor] = Math.max(0, tehaiCounts[actor] - 1);
        hasTsumo[actor] = false;
        lastDiscarder = actor;
        frames.push(makeSnapshot(false, null, ev));
      } else if ((kind === "chi" || kind === "pon" || kind === "daiminkan") && actor >= 0 && actor < 4) {
        const pai = String(ev.pai ?? "");
        const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
        const target = typeof ev.target === "number" ? ev.target : lastDiscarder;
        const fromRel = target !== null ? (target - actor + 4) % 4 : null;
        const tiles = [...consumed, pai];
        fuuros[actor].push(tiles);
        meldsDetail[actor].push({ type: kind, tiles, called: pai, from_rel: fromRel });
        tehaiCounts[actor] = Math.max(0, tehaiCounts[actor] - consumed.length);
        hasTsumo[actor] = false;
        tsumoActor = actor;
        if (target !== null && target >= 0 && target < 4 && kawas[target].length > 0) {
          kawas[target][kawas[target].length - 1].called = { called_away: true };
        }
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "ankan" && actor >= 0 && actor < 4) {
        const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
        const rep = consumed[0] ?? String(ev.pai ?? "");
        ankans[actor].push(rep);
        meldsDetail[actor].push({ type: "ankan", tiles: consumed, called: rep, from_rel: null });
        tehaiCounts[actor] = Math.max(0, tehaiCounts[actor] - consumed.length);
        hasTsumo[actor] = false;
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "kakan" && actor >= 0 && actor < 4) {
        const pai = String(ev.pai ?? "");
        const base = pai.replace(/r$/, "");
        for (const m of meldsDetail[actor]) {
          if (m.type === "pon" && m.tiles.length > 0 && m.tiles[0].replace(/r$/, "") === base) {
            m.type = "kakan";
            m.tiles = [...m.tiles, pai];
            break;
          }
        }
        tehaiCounts[actor] = Math.max(0, tehaiCounts[actor] - 1);
        hasTsumo[actor] = false;
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "reach" && actor >= 0 && actor < 4) {
        riichiDeclared[actor] = true;
        pendingRiichiDiscard[actor] = true;
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "reach_accepted" && actor >= 0 && actor < 4) {
        riichiAccepted[actor] = true;
        scores[actor] -= 1000;
        kyotaku += 1;
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "dora") {
        if (ev.dora_marker) doraIndicators.push(String(ev.dora_marker));
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "hora" || kind === "ryukyoku") {
        if (Array.isArray(ev.deltas) && ev.deltas.length === 4) {
          for (let i = 0; i < 4; i++) scores[i] += Number(ev.deltas[i]);
        }
        if (kind === "hora" && actor >= 0 && actor < 4) {
          ryukyokuRevealedPids.add(actor);
        }
        frames.push(makeSnapshot(false, null, ev));
      } else if (kind === "end_kyoku") {
        let settle: Settlement | null = null;
        try {
          settle = JSON.parse(analyze_kyoku_json(JSON.stringify(curKyokuEvents))) as Settlement;
          settle.id = `replay:${curKyokuIdx}`;
          if (settle.kind === "ryukyoku") {
            for (const rh of settle.ryukyoku_hands ?? []) {
              ryukyokuRevealedPids.add(rh.player_id);
            }
          }
        } catch {
          settle = null;
        }
        frames.push(makeSnapshot(true, settle, ev));
        kyokus.push({
          index: curKyokuIdx,
          label: roundLabel(bakaze, kyoku1, honba),
          start_step: curStartStep,
          end_step: frames.length - 1,
          step_count: frames.length - curStartStep,
          scores: [...scores],
          opening_hand_scores: [...curOpeningScores],
        });
      }
    }
  } finally {
    freeStates();
  }

  return { frames, kyokus };
}

function summarizeAnalyses(
  analyses?: Record<string, ReplayAnalysisReport>,
): Record<string, ReplayAnalysisSummary> | undefined {
  if (!analyses || Object.keys(analyses).length === 0) return undefined;
  const out: Record<string, ReplayAnalysisSummary> = {};
  for (const [key, rep] of Object.entries(analyses)) {
    out[key] = {
      model_id: rep.model_id,
      model_label: rep.model_label,
      target_seat: rep.target_seat,
      rating: rep.rating,
      grade: rep.grade,
      match_rate: rep.match_rate,
      blunder_count: rep.blunder_count,
      questionable_count: rep.questionable_count,
      total_decisions: rep.total_decisions,
    };
  }
  return out;
}

function toSummary(rec: StoredReplay): ReplaySummary {
  return {
    id: rec.id,
    title: rec.title,
    favorite: Boolean(rec.favorite),
    notes: rec.notes,
    source: rec.source,
    created_at: rec.created_at,
    length: rec.length,
    rule_set_label: rec.rule_set_label,
    seed: rec.seed,
    seats: rec.seats,
    human_seat: rec.human_seat,
    scores: rec.scores,
    ranks: rec.ranks,
    kyoku_count: rec.kyoku_count,
    has_all_hands: rec.has_all_hands,
    analyses_summary: summarizeAnalyses(rec.analyses),
  };
}

function buildKyokuRatings(
  decisions: ReplayDecision[],
  kyokus: ReplayKyokuIndex[],
): ReplayKyokuRating[] {
  const byKyoku = new Map<number, ReplayDecision[]>();
  for (const d of decisions) {
    const arr = byKyoku.get(d.kyoku_index) ?? [];
    arr.push(d);
    byKyoku.set(d.kyoku_index, arr);
  }
  return kyokus.map((k) => {
    const kDecs = byKyoku.get(k.index) ?? [];
    const total = kDecs.length;
    const matchCount = kDecs.filter((d) => d.severity === "match").length;
    const blunderCount = kDecs.filter((d) => d.severity === "blunder").length;
    const questionableCount = kDecs.filter((d) => d.severity === "questionable").length;
    let rating = 100.0;
    let matchRate = 1.0;
    if (total > 0) {
      const sumSqrt = kDecs.reduce(
        (acc, d) => acc + Math.sqrt(Math.max(0, Math.min(1, d.ratio))),
        0,
      );
      rating = Math.round((100 * sumSqrt) / total * 10) / 10;
      matchRate = round4(matchCount / total);
    }
    return {
      kyoku_index: k.index,
      kyoku_label: k.label,
      start_step: k.start_step,
      total_decisions: total,
      match_count: matchCount,
      match_rate: matchRate,
      blunder_count: blunderCount,
      questionable_count: questionableCount,
      rating,
      grade: gradeForRating(rating),
    };
  });
}

function winTier(points: number, isDealer: boolean): string | null {
  const base = points / (isDealer ? 1.5 : 1.0);
  if (base >= 32000) return "役满";
  if (base >= 24000) return "三倍满";
  if (base >= 16000) return "倍满";
  if (base >= 12000) return "跳满";
  if (base >= 8000) return "满贯";
  return null;
}

const SUIT_ORD: Record<string, number> = {
  m: 0, p: 1, s: 2, E: 3, S: 4, W: 5, N: 6, P: 7, F: 8, C: 9,
};
function statTileOrder(a: string, b: string): number {
  const key = (t: string): [number, number, number] => {
    if (t in SUIT_ORD) return [SUIT_ORD[t], 0, 0];
    if (t.length >= 2 && t[0] >= "0" && t[0] <= "9") {
      return [SUIT_ORD[t[1]] ?? 99, Number(t[0]), t.endsWith("r") ? 0 : 1];
    }
    return [99, 0, 0];
  };
  const ka = key(a);
  const kb = key(b);
  return ka[0] - kb[0] || ka[1] - kb[1] || ka[2] - kb[2];
}

export class LocalReplayManager {
  private db: ReplayDb = createReplayDb();
  private frameCache = new Map<string, { frames: BuiltFrame[]; kyokus: ReplayKyokuIndex[] }>();
  private models: LocalModelManager;

  constructor(models: LocalModelManager) {
    this.models = models;
  }

  async saveFromSession(session: LocalGameSession, partial: boolean): Promise<void> {
    let events = session.exportFullMjaiEvents();
    if (partial) {
      // Keep only completed kyokus (up through the last `end_kyoku`).
      let lastEnd = -1;
      for (let i = events.length - 1; i >= 0; i--) {
        if (events[i].type === "end_kyoku") {
          lastEnd = i;
          break;
        }
      }
      if (lastEnd < 0) return; // No completed kyoku -> do not save.
      events = events.slice(0, lastEnd + 1);
      if (events.length === 0 || events[events.length - 1].type !== "end_game") {
        events.push({ type: "end_game" });
      }
    }

    const startKyokus = events.filter((e) => e.type === "start_kyoku");
    if (startKyokus.length === 0) return;

    // Recompute final scores from the saved events so partial games show accurate scores.
    let scores = session.getScores();
    if (partial) {
      const preview = validateMjaiEvents(events);
      scores = preview.scores;
    }
    const ranks = computeRanks(scores);
    const id = makeReplayId();
    const record: StoredReplay = {
      id,
      title: id,
      favorite: false,
      notes: partial && !session.ended ? "中途退出（保留已完结小局）" : "",
      source: "playground",
      created_at: nowIso(),
      length: session.length,
      rule_set: session.ruleSet,
      rule_set_label: "天凤原生规则",
      seed: [Number(session.seed[0]), Number(session.seed[1])],
      seats: session.seats.map((s) => ({ ...s })),
      human_seat: session.humanSeat,
      scores,
      ranks,
      kyoku_count: startKyokus.length,
      has_all_hands: true,
      events,
      analyses: {},
    };
    await this.db.put(record);
  }

  async list(): Promise<{ replays: ReplaySummary[] }> {
    const all = await this.db.list();
    return { replays: all.map(toSummary) };
  }

  validate(raw: string): { valid: boolean; preview: ReplayImportPreview } {
    const events = parseRawEvents(raw);
    const preview = validateMjaiEvents(events);
    return { valid: true, preview };
  }

  async importReplay(body: {
    raw: string;
    title: string;
    notes?: string;
    seat_names?: string[];
    length?: number;
    human_seat?: number | null;
  }): Promise<{ replay: ReplaySummary }> {
    const events = parseRawEvents(body.raw);
    const preview = validateMjaiEvents(events);
    const names =
      body.seat_names && body.seat_names.length === 4 ? body.seat_names : preview.seat_names;
    const humanSeat = body.human_seat ?? null;
    const seats: SeatInfo[] = [0, 1, 2, 3].map((pid) => ({
      player_id: pid,
      kind: humanSeat === pid ? "human" : "model",
      model_id: null,
      label: names[pid] || `P${pid}`,
    }));
    const rec: StoredReplay = {
      id: makeReplayId(),
      title: body.title?.trim() || preview.default_title,
      favorite: false,
      notes: body.notes ?? "",
      source: "imported",
      created_at: nowIso(),
      length: body.length ?? preview.length,
      rule_set: "tenhou",
      rule_set_label: "天凤原生规则",
      seed: null,
      seats,
      human_seat: humanSeat,
      scores: preview.scores,
      ranks: preview.ranks,
      kyoku_count: preview.kyoku_count,
      has_all_hands: preview.has_all_hands,
      events,
      analyses: {},
    };
    await this.db.put(rec);
    return { replay: toSummary(rec) };
  }

  private getBuiltFrames(rec: StoredReplay, viewer: number): { frames: BuiltFrame[]; kyokus: ReplayKyokuIndex[] } {
    const key = `${rec.id}:${viewer}`;
    const cached = this.frameCache.get(key);
    if (cached) return cached;
    const built = buildReplayFrames(rec.events as MjaiAction[], viewer);
    if (this.frameCache.size > 8) {
      const oldest = this.frameCache.keys().next().value;
      if (oldest) this.frameCache.delete(oldest);
    }
    this.frameCache.set(key, built);
    return built;
  }

  async detail(id: string): Promise<ReplayDetail> {
    const rec = await this.db.get(id);
    if (!rec) throw new Error(`找不到牌谱: ${id}`);
    const viewer = rec.human_seat ?? 0;
    const { frames, kyokus } = this.getBuiltFrames(rec, viewer);
    return {
      ...toSummary(rec),
      kyokus,
      total_steps: frames.length,
      final_result: buildFinalResult(
        rec.rule_set || "tenhou",
        rec.length,
        25000,
        rec.scores,
        rec.seats.map((s) => s.label),
      ),
      analyses: rec.analyses ?? {},
    };
  }

  async frame(id: string, step: number, viewer: number): Promise<ReplayFramePayload> {
    const rec = await this.db.get(id);
    if (!rec) throw new Error(`找不到牌谱: ${id}`);
    const { frames, kyokus } = this.getBuiltFrames(rec, viewer);
    if (frames.length === 0) throw new Error("牌谱没有可展示的帧");
    const clamped = Math.max(0, Math.min(Math.floor(step), frames.length - 1));
    const f = frames[clamped];
    const kMeta = kyokus[f.kyoku_index];
    return {
      step: f.step,
      total_steps: frames.length,
      kyoku_index: f.kyoku_index,
      kyoku_step: f.kyoku_step,
      kyoku_total_steps: kMeta ? kMeta.step_count : frames.length,
      kyoku_label: f.kyoku_label,
      actor: f.actor,
      event: f.event,
      board: f.board,
      settlement: f.settlement,
    };
  }

  async analyze(
    id: string,
    modelId: string,
    targetSeat: number,
    force = false,
  ): Promise<ReplayAnalysisReport> {
    const rec = await this.db.get(id);
    if (!rec) throw new Error(`找不到牌谱: ${id}`);
    const normModelId =
      modelId === HEURISTIC_MODEL_ID ? HEURISTIC_MODEL_ID : MAPLENET_MODEL_ID;
    const cacheKey = `${normModelId}@${targetSeat}`;
    if (!force && rec.analyses?.[cacheKey]) {
      return rec.analyses[cacheKey];
    }

    const { frames, kyokus } = this.getBuiltFrames(rec, targetSeat);
    const events = rec.events as MjaiAction[];
    const eventToFrame = new Array<number>(events.length).fill(0);
    let fIdx = -1;
    for (let eIdx = 0; eIdx < events.length; eIdx++) {
      if (FRAME_EVENTS.has(events[eIdx].type) && fIdx + 1 < frames.length) {
        fIdx += 1;
      }
      eventToFrame[eIdx] = Math.max(0, fIdx);
    }

    interface Sample {
      frame_step: number;
      kyoku_index: number;
      kyoku_step: number;
      kyoku_label: string;
      turn: number;
      chosen_action: number;
      mask: boolean[];
      obs: Float32Array;
      maskU8: Uint8Array;
      tehai: number[];
      lastKawa: string | null;
      snap: Record<string, unknown>;
    }

    const samples: Sample[] = [];
    let ps: WasmPlayerState | null = null;
    let kyokuIdx = -1;
    let kyokuLabel = "";
    let turnCount = 0;

    try {
      for (let idx = 0; idx < events.length; idx++) {
        const ev = events[idx];
        const kind = ev.type;
        if (kind === "start_kyoku") {
          kyokuIdx += 1;
          kyokuLabel = roundLabel(String(ev.bakaze ?? "E"), Number(ev.kyoku ?? 1), Number(ev.honba ?? 0));
          turnCount = 0;
          if (ps) ps.free();
          ps = new WasmPlayerState(targetSeat);
          ps.update(JSON.stringify(ev));
          continue;
        }
        if (!ps || kind === "start_game" || kind === "end_game") continue;

        ps.update(JSON.stringify(ev));
        if (kind === "tsumo" && ev.actor === targetSeat) turnCount += 1;

        const meta = JSON.parse(ps.meta_json()) as PlayerMeta;
        if (!meta.last_cans.can_act) continue;

        const encoded = ps.encode_obs(OBS_VERSION, false);
        let obsCopy: Float32Array;
        let maskU8Copy: Uint8Array;
        try {
          obsCopy = new Float32Array(encoded.obs);
          maskU8Copy = new Uint8Array(encoded.mask);
        } finally {
          encoded.free();
        }
        const mask = Array.from(maskU8Copy, (v) => Boolean(v));
        const legalCount = mask.reduce((acc, ok) => acc + (ok ? 1 : 0), 0);
        if (legalCount <= 1) continue;

        let chosenAction: number | null = null;
        for (let look = idx + 1; look < events.length; look++) {
          const nxt = events[look];
          const nkind = nxt.type;
          if (nkind === "end_kyoku" || nkind === "start_kyoku") break;
          if (nxt.actor === targetSeat) {
            if (
              nkind === "dahai" ||
              nkind === "reach" ||
              nkind === "chi" ||
              nkind === "pon" ||
              nkind === "daiminkan" ||
              nkind === "ankan" ||
              nkind === "kakan" ||
              nkind === "hora" ||
              nkind === "ryukyoku"
            ) {
              chosenAction = mapMjaiToAction(nxt, mask);
              break;
            }
          } else if (nkind === "tsumo" || nkind === "chi" || nkind === "pon" || nkind === "daiminkan" || nkind === "hora") {
            if (mask[45]) chosenAction = 45;
            break;
          }
        }
        if (chosenAction === null) continue;

        const frameStep = eventToFrame[idx];
        const snap =
          normModelId === HEURISTIC_MODEL_ID
            ? (JSON.parse(ps.public_snapshot()) as Record<string, unknown>)
            : {};

        samples.push({
          frame_step: frameStep,
          kyoku_index: kyokuIdx,
          kyoku_step: frames[frameStep]?.kyoku_step ?? frameStep,
          kyoku_label: kyokuLabel,
          turn: turnCount,
          chosen_action: chosenAction,
          mask,
          obs: obsCopy,
          maskU8: maskU8Copy,
          tehai: meta.tehai,
          lastKawa: meta.last_kawa_tile,
          snap,
        });
      }
    } finally {
      if (ps) ps.free();
    }

    const probsList: number[][] = [];
    const beliefList: ({ tenpai: number[]; waits: number[][] } | null)[] = [];

    if (normModelId === HEURISTIC_MODEL_ID) {
      for (const s of samples) {
        const rem = remainingFromSnapshot(s.snap, s.tehai);
        const probs = JSON.parse(
          heuristic_evaluate_json(
            JSON.stringify(s.tehai),
            JSON.stringify(s.mask),
            JSON.stringify(rem),
            s.lastKawa ?? undefined,
          ),
        ) as number[];
        probsList.push(probs);
        beliefList.push(null);
      }
    } else {
      const BATCH = 16;
      for (let start = 0; start < samples.length; start += BATCH) {
        const chunk = samples.slice(start, start + BATCH);
        const out = await this.models.predictBatch(
          chunk.map((s) => s.obs),
          chunk.map((s) => s.maskU8),
          true,
        );
        for (let i = 0; i < chunk.length; i++) {
          probsList.push(softmax(out.logits[i]));
          beliefList.push(
            out.tenpai && out.waits
              ? { tenpai: out.tenpai[i], waits: out.waits[i] }
              : null,
          );
        }
      }
    }

    const decisions: ReplayDecision[] = [];
    let matchCount = 0;
    let blunderCount = 0;
    let questionableCount = 0;
    let ratingSum = 0;

    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      const probs = probsList[i];
      const legal = s.mask.map((ok, a) => (ok ? a : -1)).filter((a) => a >= 0);
      let top1 = legal[0] ?? 0;
      for (const a of legal) if (probs[a] > probs[top1]) top1 = a;
      const top1Prob = probs[top1] ?? 0;
      const chosenProb = probs[s.chosen_action] ?? 0;
      const ratio = top1Prob > 1e-9 ? Math.min(1, chosenProb / top1Prob) : 1;

      let severity: ReplayDecision["severity"];
      if (s.chosen_action === top1 || ratio >= 0.85) {
        severity = "match";
        matchCount += 1;
      } else if (ratio >= 0.5) {
        severity = "good";
      } else if (ratio >= 0.15) {
        severity = "questionable";
        questionableCount += 1;
      } else {
        severity = "blunder";
        blunderCount += 1;
      }
      ratingSum += Math.sqrt(Math.max(0, Math.min(1, ratio)));

      const topk: TopKEntry[] = [...legal]
        .sort((a, b) => probs[b] - probs[a])
        .slice(0, 6)
        .map((a) => ({
          action: a,
          label: actionLabel(a),
          kind: actionKind(a),
          p: round4(probs[a]),
        }));

      decisions.push({
        frame_step: s.frame_step,
        kyoku_index: s.kyoku_index,
        kyoku_step: s.kyoku_step,
        kyoku_label: s.kyoku_label,
        turn: s.turn,
        chosen_action: s.chosen_action,
        chosen_label: actionLabel(s.chosen_action),
        chosen_prob: round4(chosenProb),
        top1_action: top1,
        top1_label: actionLabel(top1),
        top1_prob: round4(top1Prob),
        ratio: round4(ratio),
        severity,
        topk,
        belief: beliefList[i],
      });
    }

    const total = decisions.length;
    const rating = total > 0 ? Math.round(((100 * ratingSum) / total) * 10) / 10 : 100.0;
    const matchRate = total > 0 ? round4(matchCount / total) : 1.0;
    const spec = normModelId === HEURISTIC_MODEL_ID ? HEURISTIC_MODEL_SPEC : MAPLENET_MODEL_SPEC;

    const report: ReplayAnalysisReport = {
      model_id: spec.model_id,
      model_label: spec.label,
      target_seat: targetSeat,
      total_decisions: total,
      match_count: matchCount,
      match_rate: matchRate,
      blunder_count: blunderCount,
      questionable_count: questionableCount,
      rating,
      grade: gradeForRating(rating),
      kyoku_ratings: buildKyokuRatings(decisions, kyokus),
      decisions,
      key_moments: decisions
        .filter((d) => d.severity === "blunder")
        .sort((a, b) => a.frame_step - b.frame_step),
    };

    rec.analyses = { ...(rec.analyses ?? {}), [cacheKey]: report };
    await this.db.put(rec);
    return report;
  }

  async update(id: string, patch: { title?: string; favorite?: boolean }): Promise<ReplaySummary> {
    const rec = await this.db.get(id);
    if (!rec) throw new Error(`找不到牌谱: ${id}`);
    if (patch.title !== undefined) rec.title = patch.title.trim() || rec.title;
    if (patch.favorite !== undefined) rec.favorite = Boolean(patch.favorite);
    await this.db.put(rec);
    return toSummary(rec);
  }

  async delete(id: string): Promise<{ deleted: boolean }> {
    const ok = await this.db.delete(id);
    for (const key of Array.from(this.frameCache.keys())) {
      if (key.startsWith(`${id}:`)) this.frameCache.delete(key);
    }
    return { deleted: ok };
  }

  async computeHumanStats(): Promise<HumanStats> {
    const all = await this.db.list();
    let games = 0;
    let kyokus = 0;
    const rankCounts: [number, number, number, number] = [0, 0, 0, 0];
    let rankSum = 0;
    let winCount = 0;
    let ronCount = 0;
    let tsumoCount = 0;
    let dealInCount = 0;
    let openMeldCount = 0;
    let riichiCount = 0;
    let damaWinCount = 0;
    let analyzedReplays = 0;
    let analyzedDecisions = 0;
    let weightedRatingSum = 0;
    const recentGames: RecentRankPoint[] = [];
    let bestWin: BestWinRecord | null = null;

    for (const data of all) {
      if ((data.source || "playground") !== "playground") continue;
      const humanSeatObj = (data.seats ?? []).find((s) => s.kind === "human");
      if (!humanSeatObj) continue;
      const pid = humanSeatObj.player_id;
      let gameRank: number | null = null;
      if (data.ranks?.length === 4) {
        const r = Number(data.ranks[pid]);
        if (r >= 1 && r <= 4) {
          rankCounts[r - 1] += 1;
          rankSum += r;
          gameRank = r;
        }
      }
      games += 1;
      if (gameRank !== null) {
        recentGames.push({
          rank: gameRank,
          score: data.scores?.length === 4 ? Number(data.scores[pid]) : 0,
          title: data.title,
          created_at: data.created_at,
        });
      }

      let inKyoku = false;
      let kOpen = false;
      let kRiichi = false;
      let kOya = 0;
      let kBakaze = "E";
      let kKyoku = 1;
      let kHand: string[] = [];
      let kMelds: MeldDetail[] = [];
      let kLastTsumo: string | null = null;
      let kLastDahai: string | null = null;

      for (const ev of data.events as MjaiAction[]) {
        const kind = ev.type;
        if (kind === "start_kyoku") {
          inKyoku = true;
          kOpen = false;
          kRiichi = false;
          kOya = Number(ev.oya ?? 0);
          kBakaze = String(ev.bakaze ?? "E");
          kKyoku = Number(ev.kyoku ?? 1);
          const tehais = ev.tehais as string[][] | undefined;
          kHand = Array.isArray(tehais?.[pid]) ? [...tehais[pid]] : [];
          kMelds = [];
          kLastTsumo = null;
          kLastDahai = null;
          kyokus += 1;
          continue;
        }
        if (!inKyoku) continue;
        const actor = ev.actor;
        if (kind === "tsumo" && actor === pid) {
          if (typeof ev.pai === "string" && ev.pai !== "?") {
            kHand.push(ev.pai);
            kLastTsumo = ev.pai;
          }
        } else if (kind === "dahai") {
          if (typeof ev.pai === "string") {
            kLastDahai = ev.pai;
            if (actor === pid) {
              const i = kHand.indexOf(ev.pai);
              if (i >= 0) kHand.splice(i, 1);
            }
          }
        } else if ((kind === "chi" || kind === "pon" || kind === "daiminkan") && actor === pid) {
          kOpen = true;
          const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
          const pai = String(ev.pai ?? "");
          for (const c of consumed) {
            const i = kHand.indexOf(c);
            if (i >= 0) kHand.splice(i, 1);
          }
          const targetWho = typeof ev.target === "number" ? ev.target : null;
          kMelds.push({
            type: kind,
            tiles: pai ? [...consumed, pai] : consumed,
            called: pai || null,
            from_rel: targetWho !== null ? (targetWho - pid + 4) % 4 : null,
          });
        } else if (kind === "ankan" && actor === pid) {
          const consumed = Array.isArray(ev.consumed) ? ev.consumed.map(String) : [];
          for (const c of consumed) {
            const i = kHand.indexOf(c);
            if (i >= 0) kHand.splice(i, 1);
          }
          kMelds.push({ type: "ankan", tiles: consumed, called: null, from_rel: null });
        } else if (kind === "kakan" && actor === pid) {
          kOpen = true;
          const pai = String(ev.pai ?? "");
          const i = kHand.indexOf(pai);
          if (i >= 0) kHand.splice(i, 1);
          const base = pai.replace(/r$/, "");
          for (const m of kMelds) {
            if (m.type === "pon" && m.tiles[0]?.replace(/r$/, "") === base) {
              m.type = "kakan";
              m.tiles = [...m.tiles, pai];
              break;
            }
          }
        } else if (kind === "reach_accepted" && actor === pid) {
          kRiichi = true;
        } else if (kind === "hora") {
          const target = ev.target;
          if (actor === pid) {
            winCount += 1;
            const isTsumo = target === pid;
            if (isTsumo) tsumoCount += 1;
            else ronCount += 1;
            if (!kOpen && !kRiichi) damaWinCount += 1;
            if (Array.isArray(ev.deltas) && ev.deltas.length === 4) {
              const pts = Number(ev.deltas[pid]);
              if (!bestWin || pts > bestWin.points) {
                const isDealer = pid === kOya;
                const winTile = isTsumo ? kLastTsumo : kLastDahai;
                const closed = [...kHand];
                if (isTsumo && winTile) {
                  const idx = closed.indexOf(winTile);
                  if (idx >= 0) closed.splice(idx, 1);
                }
                closed.sort(statTileOrder);
                bestWin = {
                  replay_id: data.id,
                  points: pts,
                  is_tsumo: isTsumo,
                  is_dealer: isDealer,
                  tier: winTier(pts, isDealer),
                  bakaze: kBakaze,
                  kyoku: kKyoku,
                  title: data.title,
                  created_at: data.created_at,
                  hand: closed,
                  win_tile: winTile,
                  melds: kMelds.map((m) => ({ ...m, tiles: [...m.tiles] })),
                };
              }
            }
          } else if (target === pid && target !== actor) {
            dealInCount += 1;
          }
        } else if (kind === "end_kyoku") {
          if (kOpen) openMeldCount += 1;
          if (kRiichi) riichiCount += 1;
          inKyoku = false;
        }
      }

      const matching = Object.values(data.analyses ?? {}).filter(
        (rep) => rep.target_seat === pid && rep.total_decisions > 0,
      );
      if (matching.length > 0) {
        const rep = matching[matching.length - 1];
        analyzedReplays += 1;
        analyzedDecisions += rep.total_decisions;
        weightedRatingSum += rep.rating * rep.total_decisions;
      }
    }

    const totalRanked = rankCounts[0] + rankCounts[1] + rankCounts[2] + rankCounts[3];
    const rate = (n: number, d: number) => (d > 0 ? round4(n / d) : 0);
    const avgRank = totalRanked > 0 ? Math.round((rankSum / totalRanked) * 100) / 100 : null;
    const rating =
      analyzedDecisions > 0
        ? Math.round((weightedRatingSum / analyzedDecisions) * 10) / 10
        : null;
    recentGames.sort((a, b) => a.created_at.localeCompare(b.created_at));

    return {
      games,
      kyokus,
      rank_counts: rankCounts,
      rank_rates: [
        rate(rankCounts[0], totalRanked),
        rate(rankCounts[1], totalRanked),
        rate(rankCounts[2], totalRanked),
        rate(rankCounts[3], totalRanked),
      ],
      avg_rank: avgRank,
      win_count: winCount,
      win_rate: rate(winCount, kyokus),
      ron_count: ronCount,
      ron_rate: rate(ronCount, kyokus),
      tsumo_count: tsumoCount,
      tsumo_rate: rate(tsumoCount, kyokus),
      deal_in_count: dealInCount,
      deal_in_rate: rate(dealInCount, kyokus),
      open_meld_count: openMeldCount,
      call_rate: rate(openMeldCount, kyokus),
      riichi_count: riichiCount,
      riichi_rate: rate(riichiCount, kyokus),
      dama_win_count: damaWinCount,
      dama_rate: rate(damaWinCount, winCount),
      rating,
      grade: rating !== null ? gradeForRating(rating) : null,
      analyzed_replays: analyzedReplays,
      analyzed_decisions: analyzedDecisions,
      recent_ranks: recentGames.slice(-20),
      best_win: bestWin,
    };
  }
}
