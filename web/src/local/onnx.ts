/** Browser-side MapleNet ONNX Runtime Web (WASM) engine + Heuristic + Advisor helpers. */

import * as ort from "onnxruntime-web/wasm";
import type { Belief, Consensus, PolicyEval, TopKEntry } from "../types";
import type { WasmInteractiveTable } from "../wasm-pkg/akafox_wasm";
import { heuristic_evaluate_json } from "../wasm-pkg/akafox_wasm";
import {
  ACTION_SPACE,
  HEURISTIC_MODEL_ID,
  HEURISTIC_MODEL_SPEC,
  MAPLENET_MODEL_FILENAME,
  MAPLENET_MODEL_ID,
  MAPLENET_MODEL_SPEC,
  MAPLENET_RELEASE_MODEL_URL,
  NUM_TILES,
  OBS_CHANNELS,
  OBS_VERSION,
  TILE_34,
  TILE_NAMES,
  actionKind,
  actionLabel,
  round4,
  sigmoid,
  softmax,
  tileName,
} from "./constants";

export interface MapleNetBatchOut {
  logits: Float32Array[];
  tenpai: number[][] | null;
  waits: number[][][] | null;
}

export class LocalModelManager {
  private sessionPromise: Promise<ort.InferenceSession> | null = null;
  private loaded = false;
  private modelUrl: string;
  private fallbackModelUrl: string;
  private ortWasmPaths: string;

  constructor(baseUrl: string) {
    const normalized = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
    this.modelUrl = new URL(`models/${MAPLENET_MODEL_FILENAME}`, normalized).href;
    this.fallbackModelUrl = MAPLENET_RELEASE_MODEL_URL;
    this.ortWasmPaths = new URL("ort/", normalized).href;
  }

  loadedIds(): string[] {
    return this.loaded ? [MAPLENET_MODEL_ID] : [];
  }

  private async fetchModelBytes(): Promise<Uint8Array> {
    const urls = [this.modelUrl, this.fallbackModelUrl];
    let lastError: Error | null = null;
    for (const url of urls) {
      try {
        const resp = await fetch(url);
        if (resp.ok) {
          return new Uint8Array(await resp.arrayBuffer());
        }
        lastError = new Error(`Failed to fetch MapleNet ONNX model (${resp.status}): ${url}`);
      } catch (err) {
        lastError = err instanceof Error ? err : new Error(String(err));
      }
    }
    throw lastError ?? new Error(`Failed to fetch MapleNet ONNX model: ${this.modelUrl}`);
  }

  async ensureMapleNet(): Promise<ort.InferenceSession> {
    if (this.sessionPromise) return this.sessionPromise;
    this.sessionPromise = (async () => {
      ort.env.wasm.wasmPaths = this.ortWasmPaths;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.proxy = false;

      const bytes = await this.fetchModelBytes();
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.loaded = true;
      return session;
    })().catch((err) => {
      this.sessionPromise = null;
      throw err;
    });
    return this.sessionPromise;
  }

  async predictBatch(
    obsList: Float32Array[],
    maskList: Uint8Array[] | null,
    returnBelief = true,
  ): Promise<MapleNetBatchOut> {
    const batch = obsList.length;
    if (batch === 0) {
      return { logits: [], tenpai: returnBelief ? [] : null, waits: returnBelief ? [] : null };
    }
    const session = await this.ensureMapleNet();
    const stride = OBS_CHANNELS * NUM_TILES;
    const flat = new Float32Array(batch * stride);
    for (let i = 0; i < batch; i++) {
      flat.set(obsList[i], i * stride);
    }
    const inputName = session.inputNames[0];
    const feeds: Record<string, ort.Tensor> = {
      [inputName]: new ort.Tensor("float32", flat, [batch, OBS_CHANNELS, NUM_TILES]),
    };

    const outputNames = session.outputNames;
    const policyName = outputNames.includes("policy_logits")
      ? "policy_logits"
      : outputNames.includes("logits")
        ? "logits"
        : outputNames[0];
    const hasBelief =
      returnBelief &&
      outputNames.includes("tenpai_logits") &&
      outputNames.includes("waits_logits");

    const fetches = hasBelief
      ? [policyName, "tenpai_logits", "waits_logits"]
      : [policyName];

    const out = await session.run(feeds, fetches);
    const rawPolicy = out[policyName].data as Float32Array;
    const logits: Float32Array[] = [];
    for (let b = 0; b < batch; b++) {
      const row = new Float32Array(ACTION_SPACE);
      const mask = maskList ? maskList[b] : null;
      const offset = b * ACTION_SPACE;
      for (let a = 0; a < ACTION_SPACE; a++) {
        row[a] = !mask || mask[a] ? rawPolicy[offset + a] : -1e9;
      }
      logits.push(row);
    }

    let tenpai: number[][] | null = null;
    let waits: number[][][] | null = null;
    if (hasBelief) {
      const rawTp = out["tenpai_logits"].data as Float32Array;
      const rawWt = out["waits_logits"].data as Float32Array;
      tenpai = [];
      waits = [];
      for (let b = 0; b < batch; b++) {
        const tpRow = [
          round4(sigmoid(rawTp[b * 3])),
          round4(sigmoid(rawTp[b * 3 + 1])),
          round4(sigmoid(rawTp[b * 3 + 2])),
        ];
        tenpai.push(tpRow);
        const wtOpp: number[][] = [];
        for (let opp = 0; opp < 3; opp++) {
          const wtRow = new Array<number>(NUM_TILES);
          const base = (b * 3 + opp) * NUM_TILES;
          for (let t = 0; t < NUM_TILES; t++) {
            wtRow[t] = round4(sigmoid(rawWt[base + t]));
          }
          wtOpp.push(wtRow);
        }
        waits.push(wtOpp);
      }
    }

    return { logits, tenpai, waits };
  }

  /** Argmax action mirroring MapleNetOnnxEngine.react_batch (with agari guard). */
  async reactOne(obs: Float32Array, mask: Uint8Array): Promise<number> {
    if (mask[43]) return 43; // rule-based agari guard
    let legalCount = 0;
    let onlyLegal = 45;
    for (let a = 0; a < ACTION_SPACE; a++) {
      if (mask[a]) {
        legalCount += 1;
        onlyLegal = a;
      }
    }
    if (legalCount <= 1) return onlyLegal;

    const { logits } = await this.predictBatch([obs], [mask], false);
    const row = logits[0];
    let bestAction = onlyLegal;
    let bestVal = -Infinity;
    for (let a = 0; a < ACTION_SPACE; a++) {
      if (mask[a] && row[a] > bestVal) {
        bestVal = row[a];
        bestAction = a;
      }
    }
    return bestAction;
  }

  async policyAction(
    table: WasmInteractiveTable,
    modelId: string,
    playerId: number,
  ): Promise<string> {
    if (modelId === HEURISTIC_MODEL_ID) {
      return heuristicPolicyAction(table, playerId);
    }

    const meta = JSON.parse(table.player_meta_json(playerId)) as PlayerMeta;
    let kanTile: string | undefined;
    const kanCands = [...meta.ankan_candidates, ...meta.kakan_candidates];
    if ((meta.last_cans.can_ankan || meta.last_cans.can_kakan) && kanCands.length > 1) {
      const encodedKan = table.encode_obs(playerId, OBS_VERSION, true);
      try {
        const kanAct = await this.reactOne(encodedKan.obs, encodedKan.mask);
        kanTile = tileName(kanAct);
      } finally {
        encodedKan.free();
      }
    }

    const encoded = table.encode_obs(playerId, OBS_VERSION, false);
    try {
      const act = await this.reactOne(encoded.obs, encoded.mask);
      return table.action_to_mjai(playerId, act, kanTile);
    } finally {
      encoded.free();
    }
  }

  async evaluateOne(
    table: WasmInteractiveTable,
    playerId: number,
    modelId: string,
    topk = 6,
  ): Promise<PolicyEval> {
    const isHeuristic = modelId === HEURISTIC_MODEL_ID;
    const spec = isHeuristic ? HEURISTIC_MODEL_SPEC : MAPLENET_MODEL_SPEC;

    let probs: number[];
    let maskBool: boolean[];
    let belief: Belief | null = null;

    if (isHeuristic) {
      const out = heuristicEvaluateTable(table, playerId);
      probs = out.probs;
      maskBool = out.mask;
    } else {
      const encoded = table.encode_obs(playerId, OBS_VERSION, false);
      try {
        const mask = encoded.mask;
        maskBool = Array.from(mask, (v) => Boolean(v));
        const res = await this.predictBatch([encoded.obs], [mask], true);
        probs = softmax(res.logits[0]);
        if (res.tenpai && res.waits) {
          belief = { tenpai: res.tenpai[0], waits: res.waits[0] };
        }
      } finally {
        encoded.free();
      }
    }

    const legal: number[] = [];
    for (let a = 0; a < ACTION_SPACE; a++) {
      if (maskBool[a]) legal.push(a);
    }
    let argmax = 0;
    if (legal.length > 0) {
      argmax = legal[0];
      for (const a of legal) {
        if (probs[a] > probs[argmax]) argmax = a;
      }
    }

    const sorted = [...legal].sort((a, b) => probs[b] - probs[a]).slice(0, topk);
    const topkEntries: TopKEntry[] = sorted.map((a) => {
      const kind = actionKind(a);
      const item: TopKEntry = {
        action: a,
        label: actionLabel(a),
        kind,
        p: round4(probs[a]),
      };
      if (kind === "chi_low" || kind === "chi_mid" || kind === "chi_high" || kind === "pon") {
        try {
          const parsed = JSON.parse(table.action_to_mjai(playerId, a, undefined));
          if (parsed && Array.isArray(parsed.consumed)) {
            item.consumed = parsed.consumed.map(String);
          }
        } catch {
          /* ignore */
        }
      }
      return item;
    });

    return {
      model_id: spec.model_id,
      label: spec.label,
      kind: spec.kind,
      is_akafox: spec.kind === "akafox",
      argmax,
      probs: probs.map(round4),
      mask: maskBool,
      topk: topkEntries,
      belief,
    };
  }

  async evaluateBelief(
    table: WasmInteractiveTable,
    playerId: number,
    modelId: string,
  ): Promise<Belief | null> {
    if (modelId === HEURISTIC_MODEL_ID) return null;
    const encoded = table.encode_obs(playerId, OBS_VERSION, false);
    try {
      const mask = encoded.mask;
      const anyLegal = mask.some((v) => v !== 0);
      const effectiveMask = anyLegal ? mask : new Uint8Array(ACTION_SPACE).fill(1);
      const res = await this.predictBatch([encoded.obs], [effectiveMask], true);
      if (res.tenpai && res.waits) {
        return { tenpai: res.tenpai[0], waits: res.waits[0] };
      }
      return null;
    } finally {
      encoded.free();
    }
  }
}

export interface PlayerMeta {
  player_id: number;
  tehai: number[];
  akas_in_hand: boolean[];
  shanten: number;
  waits: number[];
  at_furiten: boolean;
  last_self_tsumo: string | null;
  last_kawa_tile: string | null;
  ankan_candidates: string[];
  kakan_candidates: string[];
  self_riichi_declared: boolean;
  self_riichi_accepted: boolean;
  tiles_seen: number[];
  last_cans: {
    can_discard: boolean;
    can_chi_low: boolean;
    can_chi_mid: boolean;
    can_chi_high: boolean;
    can_chi: boolean;
    can_pon: boolean;
    can_daiminkan: boolean;
    can_kakan: boolean;
    can_ankan: boolean;
    can_kan: boolean;
    can_riichi: boolean;
    can_tsumo_agari: boolean;
    can_ron_agari: boolean;
    can_agari: boolean;
    can_ryukyoku: boolean;
    can_pass: boolean;
    can_act: boolean;
    target_actor: number;
  };
}

export function remainingFromSnapshot(snapshot: Record<string, unknown>, tehai: number[]): number[] {
  const seen = new Array<number>(NUM_TILES).fill(0);
  for (let i = 0; i < NUM_TILES; i++) seen[i] += Number(tehai[i] ?? 0);
  const players = (snapshot.players as Record<string, unknown>[]) ?? [];
  for (const p of players) {
    const kawa = (p.kawa as (Record<string, unknown> | null)[]) ?? [];
    for (const item of kawa) {
      if (!item || item.called !== null) continue;
      const t = item.tile;
      if (typeof t === "string" && TILE_34[t] !== undefined) seen[TILE_34[t]] += 1;
    }
    const fuuro = (p.fuuro as string[][]) ?? [];
    for (const meld of fuuro) {
      for (const t of meld ?? []) {
        if (TILE_34[t] !== undefined) seen[TILE_34[t]] += 1;
      }
    }
    const ankan = (p.ankan as string[]) ?? [];
    for (const t of ankan) {
      if (TILE_34[t] !== undefined) seen[TILE_34[t]] += 1;
    }
  }
  const doras = (snapshot.dora_indicators as string[]) ?? [];
  for (const t of doras) {
    if (TILE_34[t] !== undefined) seen[TILE_34[t]] += 1;
  }
  return seen.map((c) => Math.max(0, 4 - Math.min(4, c)));
}

export function heuristicEvaluateTable(
  table: WasmInteractiveTable,
  playerId: number,
): { probs: number[]; mask: boolean[] } {
  const meta = JSON.parse(table.player_meta_json(playerId)) as PlayerMeta;
  const encoded = table.encode_obs(playerId, OBS_VERSION, false);
  let mask: boolean[];
  try {
    mask = Array.from(encoded.mask, (v) => Boolean(v));
  } finally {
    encoded.free();
  }
  const snap = JSON.parse(table.snapshot(false, playerId)) as Record<string, unknown>;
  const remaining = remainingFromSnapshot(snap, meta.tehai);
  const probs = JSON.parse(
    heuristic_evaluate_json(
      JSON.stringify(meta.tehai),
      JSON.stringify(mask),
      JSON.stringify(remaining),
      meta.last_kawa_tile ?? undefined,
    ),
  ) as number[];
  return { probs, mask };
}

export function heuristicPolicyAction(table: WasmInteractiveTable, playerId: number): string {
  const { probs, mask } = heuristicEvaluateTable(table, playerId);
  let bestAction = ACTION_SPACE - 1;
  let bestProb = -1;
  for (let a = 0; a < ACTION_SPACE; a++) {
    if (mask[a] && probs[a] > bestProb) {
      bestProb = probs[a];
      bestAction = a;
    }
  }
  let kanTile: string | undefined;
  if (bestAction === 42) {
    const meta = JSON.parse(table.player_meta_json(playerId)) as PlayerMeta;
    const cands = [...meta.ankan_candidates, ...meta.kakan_candidates];
    if (cands.length > 0) kanTile = cands[0];
  }
  return table.action_to_mjai(playerId, bestAction, kanTile);
}

export function tsumogiriAction(table: WasmInteractiveTable, playerId: number): string {
  const meta = JSON.parse(table.player_meta_json(playerId)) as PlayerMeta;
  if (!meta.last_cans.can_discard) {
    return JSON.stringify({ type: "none" });
  }
  let pai = meta.last_self_tsumo;
  if (!pai) {
    const idx = meta.tehai.findIndex((c) => c > 0);
    pai = TILE_NAMES[Math.max(0, idx)];
  }
  return JSON.stringify({ type: "dahai", actor: playerId, pai, tsumogiri: true });
}

export function buildConsensus(
  evals: PolicyEval[],
  mask: boolean[],
  threshold = 0.15,
): Consensus | null {
  if (evals.length === 0) return null;
  const mean = new Array<number>(ACTION_SPACE).fill(0);
  const minP = new Array<number>(ACTION_SPACE).fill(Infinity);
  const maxP = new Array<number>(ACTION_SPACE).fill(-Infinity);
  const votes = new Map<number, number>();
  for (const ev of evals) {
    votes.set(ev.argmax, (votes.get(ev.argmax) ?? 0) + 1);
    for (let a = 0; a < ACTION_SPACE; a++) {
      const p = ev.probs[a] ?? 0;
      mean[a] += p / evals.length;
      if (p < minP[a]) minP[a] = p;
      if (p > maxP[a]) maxP[a] = p;
    }
  }
  const legal = mask.map((ok, a) => (ok ? a : -1)).filter((a) => a >= 0);
  let topAction = 0;
  if (legal.length > 0) {
    topAction = legal[0];
    for (const a of legal) {
      if (mean[a] > mean[topAction]) topAction = a;
    }
  }
  let bestAction = evals[0].argmax;
  let bestCount = 0;
  for (const [act, count] of votes) {
    if (count > bestCount) {
      bestAction = act;
      bestCount = count;
    }
  }
  const divergent = legal
    .map((a) => ({ action: a, spread: maxP[a] - minP[a] }))
    .filter((d) => d.spread >= threshold)
    .sort((a, b) => b.spread - a.spread)
    .slice(0, 5)
    .map((d) => ({
      action: d.action,
      label: actionLabel(d.action),
      spread: round4(d.spread),
    }));

  return {
    top_action: topAction,
    label: actionLabel(topAction),
    p: round4(mean[topAction]),
    agreement: Math.round((bestCount / evals.length) * 1000) / 1000,
    consensus_action: bestAction,
    divergent,
  };
}
