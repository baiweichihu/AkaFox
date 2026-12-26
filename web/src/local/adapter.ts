/** Main-thread RPC bridge to the browser-local WASM + ONNX Runtime Web worker. */

import type { ApiClient, CreateSessionBody, SocketHandle } from "../api";
import type {
  Config,
  GameState,
  HumanStats,
  ReplayAnalysisReport,
  ReplayDetail,
  ReplayFramePayload,
  ReplayImportPreview,
  ReplaySummary,
  ScoreToolResult,
  TenpaiToolResult,
  Timeline,
  ToolMeld,
} from "../types";
import LocalWorker from "./worker?worker";

interface RpcResponse {
  type: "rpc-res";
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

interface PushMessage {
  type: "push";
  sessionId: string;
  state: GameState;
}

type WorkerOutMessage = RpcResponse | PushMessage;

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
}

interface Subscriber {
  onState: (state: GameState) => void;
  onStatus: (online: boolean, note?: string) => void;
}

let worker: Worker | null = null;
let nextRpcId = 1;
const pending = new Map<number, PendingCall>();
const subscribers = new Map<string, Set<Subscriber>>();

function resolveAppBaseUrl(): string {
  const base = import.meta.env.BASE_URL || "./";
  return new URL(base, location.href).href;
}

function getWorker(): Worker {
  if (worker) return worker;
  worker = new LocalWorker();
  worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
    const msg = event.data;
    if (msg.type === "rpc-res") {
      const slot = pending.get(msg.id);
      if (!slot) return;
      pending.delete(msg.id);
      if (msg.ok) slot.resolve(msg.result);
      else slot.reject(new Error(msg.error || "Local WASM runtime error"));
      return;
    }
    if (msg.type === "push") {
      const set = subscribers.get(msg.sessionId);
      if (!set) return;
      for (const sub of set) {
        sub.onState(msg.state);
      }
    }
  };
  worker.onerror = (ev) => {
    const err = new Error(ev.message || "Web Worker crashed");
    for (const slot of pending.values()) slot.reject(err);
    pending.clear();
    for (const set of subscribers.values()) {
      for (const sub of set) sub.onStatus(false, err.message);
    }
  };
  return worker;
}

function call<T>(method: string, ...args: unknown[]): Promise<T> {
  const w = getWorker();
  const id = nextRpcId++;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, {
      resolve: resolve as (v: unknown) => void,
      reject,
    });
    w.postMessage({
      type: "rpc",
      id,
      baseUrl: resolveAppBaseUrl(),
      method,
      args,
    });
  });
}

export const localApi: ApiClient = {
  config: () => call<Config>("config"),
  createSession: (body: CreateSessionBody) => call<GameState>("createSession", body),
  getSession: (id: string) => call<GameState>("getSession", id),
  deleteSession: (id: string) => call<unknown>("deleteSession", id),
  refreshModels: () => call<{ models: Config["models"] }>("refreshModels"),
  action: (id, body) => call<GameState>("action", id, body),
  undo: (id) => call<GameState>("undo", id),
  redo: (id) => call<GameState>("redo", id),
  rewind: (id, index) => call<GameState>("rewind", id, index),
  ackSettlement: (id) => call<GameState>("ackSettlement", id),
  settings: (id, body) => call<GameState>("settings", id, body),
  timeline: (id) => call<Timeline>("timeline", id),
  log: (id) => call<{ events: unknown[]; seed: number[] | null }>("log", id),
  replaysList: () => call<{ replays: ReplaySummary[] }>("replaysList"),
  humanStats: () => call<HumanStats>("humanStats"),
  replayValidate: (raw) => call<{ valid: boolean; preview: ReplayImportPreview }>("replayValidate", raw),
  replayImport: (body) => call<{ replay: ReplaySummary }>("replayImport", body),
  replayDetail: (id) => call<ReplayDetail>("replayDetail", id),
  replayFrame: (id, step, viewer) => call<ReplayFramePayload>("replayFrame", id, step, viewer),
  replayAnalyze: (id, modelId, targetSeat, force = false) =>
    call<ReplayAnalysisReport>("replayAnalyze", id, modelId, targetSeat, force),
  replayUpdate: (id, body) => call<ReplaySummary>("replayUpdate", id, body),
  replayDelete: (id) => call<unknown>("replayDelete", id),
  toolTenpai: (body: { tiles: string[] | string; melds?: ToolMeld[]; visible?: string[] | string }) =>
    call<TenpaiToolResult>("toolTenpai", body),
  toolScore: (body) => call<ScoreToolResult>("toolScore", body),
};

export function localConnect(
  sessionId: string,
  onState: (state: GameState) => void,
  onStatus: (online: boolean, note?: string) => void,
): SocketHandle {
  const sub: Subscriber = { onState, onStatus };
  let set = subscribers.get(sessionId);
  if (!set) {
    set = new Set();
    subscribers.set(sessionId, set);
  }
  set.add(sub);

  let closed = false;
  queueMicrotask(() => {
    if (closed) return;
    onStatus(true);
    void call<GameState>("getSession", sessionId)
      .then((state) => {
        if (!closed) onState(state);
      })
      .catch((err) => {
        if (!closed) onStatus(false, err instanceof Error ? err.message : String(err));
      });
  });

  return {
    close: () => {
      closed = true;
      subscribers.get(sessionId)?.delete(sub);
    },
    sendReady: (seq: number) => {
      if (closed) return;
      getWorker().postMessage({ type: "ready", sessionId, seq });
    },
  };
}
