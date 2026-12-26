/** Dual-mode client: routes to FastAPI HTTP+WS (desktop) or browser-local WASM+ONNX worker (static/Pages). */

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
  ScoreToolResult,
  TenpaiToolResult,
  Timeline,
  ToolMeld,
} from "./types";

export type RuntimeMode = "server" | "local";

/**
 * Resolves whether to talk to a local Python FastAPI server (`"server"`) or run
 * the in-browser `akafox-wasm` + `onnxruntime-web` worker (`"local"`).
 *
 * Priority:
 *  1. Query override: `?runtime=local` or `?runtime=server`
 *  2. Build-time flag: `VITE_RUNTIME=static` -> `"local"`, `VITE_RUNTIME=server` -> `"server"`
 *  3. Auto host detection: static hosts (`*.github.io`, `*.pages.dev`, `*.edgeone.app`, `file:`) -> `"local"`
 */
export function detectRuntimeMode(): RuntimeMode {
  if (typeof location !== "undefined") {
    try {
      const override = new URLSearchParams(location.search).get("runtime");
      if (override === "local" || override === "static") return "local";
      if (override === "server") return "server";
    } catch {
      /* ignore malformed query */
    }
  }
  const envMode = (import.meta.env?.VITE_RUNTIME as string | undefined)?.toLowerCase();
  if (envMode === "static" || envMode === "local") return "local";
  if (envMode === "server") return "server";

  if (typeof location !== "undefined") {
    const host = location.hostname.toLowerCase();
    if (
      location.protocol === "file:" ||
      host.endsWith(".github.io") ||
      host.endsWith(".pages.dev") ||
      host.endsWith(".edgeone.app")
    ) {
      return "local";
    }
  }
  return "server";
}

export const runtimeMode: RuntimeMode = detectRuntimeMode();

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "content-type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      /* the body was not JSON, keep the status line */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

const post = <T>(path: string, body?: unknown): Promise<T> =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export interface CreateSessionBody {
  seats: { kind: string; model_id?: string | null }[];
  human_seat: number | null;
  seed?: number | null;
  seed_key?: number | null;
  length: number;
  speed: string;
  god_view: boolean;
  advisor_models: string[];
  rule_set?: string;
  rules?: RuleMap;
}

export interface ScoreToolBody {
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
}

export interface ApiClient {
  config: () => Promise<Config>;
  createSession: (body: CreateSessionBody) => Promise<GameState>;
  getSession: (id: string) => Promise<GameState>;
  deleteSession: (id: string) => Promise<unknown>;
  refreshModels: () => Promise<{ models: Config["models"] }>;
  action: (
    id: string,
    body: { action?: number; mjai?: unknown; kan_tile?: string; discard?: string },
  ) => Promise<GameState>;
  undo: (id: string) => Promise<GameState>;
  redo: (id: string) => Promise<GameState>;
  rewind: (id: string, index: number) => Promise<GameState>;
  ackSettlement: (id: string) => Promise<GameState>;
  settings: (
    id: string,
    body: {
      god_view?: boolean;
      speed?: string;
      advisor_models?: string[];
      advisor_open?: boolean;
      paused?: boolean;
    },
  ) => Promise<GameState>;
  timeline: (id: string) => Promise<Timeline>;
  log: (id: string) => Promise<{ events: unknown[]; seed: number[] | null }>;
  replaysList: () => Promise<{ replays: ReplaySummary[] }>;
  humanStats: () => Promise<HumanStats>;
  replayValidate: (raw: string) => Promise<{ valid: boolean; preview: ReplayImportPreview }>;
  replayImport: (body: {
    raw: string;
    title: string;
    notes?: string;
    seat_names?: string[];
    length?: number;
    human_seat?: number | null;
  }) => Promise<{ replay: ReplaySummary }>;
  replayDetail: (id: string) => Promise<ReplayDetail>;
  replayFrame: (id: string, step: number, viewer: number) => Promise<ReplayFramePayload>;
  replayAnalyze: (
    id: string,
    modelId: string,
    targetSeat: number,
    force?: boolean,
  ) => Promise<ReplayAnalysisReport>;
  replayUpdate: (
    id: string,
    body: { title?: string; favorite?: boolean },
  ) => Promise<ReplaySummary>;
  replayDelete: (id: string) => Promise<unknown>;
  toolTenpai: (body: {
    tiles: string[] | string;
    melds?: ToolMeld[];
    visible?: string[] | string;
  }) => Promise<TenpaiToolResult>;
  toolScore: (body: ScoreToolBody) => Promise<ScoreToolResult>;
}

const httpApi: ApiClient = {
  config: () => request<Config>("/api/config"),
  createSession: (body) => post<GameState>("/api/sessions", body),
  getSession: (id) => request<GameState>(`/api/sessions/${id}`),
  deleteSession: (id) => request<unknown>(`/api/sessions/${id}`, { method: "DELETE" }),
  refreshModels: () => post<{ models: Config["models"] }>("/api/models/refresh"),
  action: (id, body) => post<GameState>(`/api/sessions/${id}/action`, body),
  undo: (id) => post<GameState>(`/api/sessions/${id}/undo`),
  redo: (id) => post<GameState>(`/api/sessions/${id}/redo`),
  rewind: (id, index) => post<GameState>(`/api/sessions/${id}/rewind`, { index }),
  ackSettlement: (id) => post<GameState>(`/api/sessions/${id}/settlement/ack`),
  settings: (id, body) =>
    request<GameState>(`/api/sessions/${id}/settings`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  timeline: (id) => request<Timeline>(`/api/sessions/${id}/timeline`),
  log: (id) => request<{ events: unknown[]; seed: number[] | null }>(`/api/sessions/${id}/log`),
  replaysList: () => request<{ replays: ReplaySummary[] }>("/api/replays"),
  humanStats: () => request<HumanStats>("/api/stats/human"),
  replayValidate: (raw) =>
    post<{ valid: boolean; preview: ReplayImportPreview }>("/api/replays/validate", { raw }),
  replayImport: (body) => post<{ replay: ReplaySummary }>("/api/replays/import", body),
  replayDetail: (id) => request<ReplayDetail>(`/api/replays/${id}`),
  replayFrame: (id, step, viewer) =>
    request<ReplayFramePayload>(`/api/replays/${id}/frame?step=${step}&viewer=${viewer}`),
  replayAnalyze: (id, modelId, targetSeat, force = false) =>
    post<ReplayAnalysisReport>(`/api/replays/${id}/analyze`, {
      model_id: modelId,
      target_seat: targetSeat,
      force,
    }),
  replayUpdate: (id, body) =>
    request<ReplaySummary>(`/api/replays/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  replayDelete: (id) => request<unknown>(`/api/replays/${id}`, { method: "DELETE" }),
  toolTenpai: (body) => post<TenpaiToolResult>("/api/tools/tenpai", body),
  toolScore: (body) => post<ScoreToolResult>("/api/tools/score", body),
};

type LocalAdapterModule = typeof import("./local/adapter");
let localModPromise: Promise<LocalAdapterModule> | null = null;
function loadLocalAdapter(): Promise<LocalAdapterModule> {
  if (!localModPromise) localModPromise = import("./local/adapter");
  return localModPromise;
}

function makeRoutedApi(): ApiClient {
  if (runtimeMode === "server") return httpApi;
  return {
    config: async () => (await loadLocalAdapter()).localApi.config(),
    createSession: async (body) => (await loadLocalAdapter()).localApi.createSession(body),
    getSession: async (id) => (await loadLocalAdapter()).localApi.getSession(id),
    deleteSession: async (id) => (await loadLocalAdapter()).localApi.deleteSession(id),
    refreshModels: async () => (await loadLocalAdapter()).localApi.refreshModels(),
    action: async (id, body) => (await loadLocalAdapter()).localApi.action(id, body),
    undo: async (id) => (await loadLocalAdapter()).localApi.undo(id),
    redo: async (id) => (await loadLocalAdapter()).localApi.redo(id),
    rewind: async (id, index) => (await loadLocalAdapter()).localApi.rewind(id, index),
    ackSettlement: async (id) => (await loadLocalAdapter()).localApi.ackSettlement(id),
    settings: async (id, body) => (await loadLocalAdapter()).localApi.settings(id, body),
    timeline: async (id) => (await loadLocalAdapter()).localApi.timeline(id),
    log: async (id) => (await loadLocalAdapter()).localApi.log(id),
    replaysList: async () => (await loadLocalAdapter()).localApi.replaysList(),
    humanStats: async () => (await loadLocalAdapter()).localApi.humanStats(),
    replayValidate: async (raw) => (await loadLocalAdapter()).localApi.replayValidate(raw),
    replayImport: async (body) => (await loadLocalAdapter()).localApi.replayImport(body),
    replayDetail: async (id) => (await loadLocalAdapter()).localApi.replayDetail(id),
    replayFrame: async (id, step, viewer) =>
      (await loadLocalAdapter()).localApi.replayFrame(id, step, viewer),
    replayAnalyze: async (id, modelId, targetSeat, force = false) =>
      (await loadLocalAdapter()).localApi.replayAnalyze(id, modelId, targetSeat, force),
    replayUpdate: async (id, body) => (await loadLocalAdapter()).localApi.replayUpdate(id, body),
    replayDelete: async (id) => (await loadLocalAdapter()).localApi.replayDelete(id),
    toolTenpai: async (body) => (await loadLocalAdapter()).localApi.toolTenpai(body),
    toolScore: async (body) => (await loadLocalAdapter()).localApi.toolScore(body),
  };
}

export const api: ApiClient = makeRoutedApi();

export interface SocketHandle {
  close: () => void;
  sendReady: (seq: number) => void;
}

/** Connects to the state stream (WebSocket in server mode, Worker channel in local mode). */
export function connect(
  sessionId: string,
  onState: (state: GameState) => void,
  onStatus: (online: boolean, note?: string) => void,
): SocketHandle {
  if (runtimeMode === "local") {
    let inner: SocketHandle | null = null;
    let closed = false;
    let pendingReady: number | null = null;
    void loadLocalAdapter().then((mod) => {
      if (closed) return;
      inner = mod.localConnect(sessionId, onState, onStatus);
      if (pendingReady !== null) inner.sendReady(pendingReady);
    });
    return {
      close: () => {
        closed = true;
        inner?.close();
      },
      sendReady: (seq: number) => {
        pendingReady = seq;
        inner?.sendReady(seq);
      },
    };
  }

  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const url = `${protocol}://${location.host}/ws/${sessionId}`;
  let socket: WebSocket | null = null;
  let attempts = 0;
  let closed = false;
  let timer: number | undefined;
  let lastReadySeq: number | null = null;

  const flushReady = () => {
    if (lastReadySeq === null || !socket || socket.readyState !== WebSocket.OPEN) return;
    try {
      socket.send(JSON.stringify({ type: "ready", seq: lastReadySeq }));
    } catch {
      /* ignore transient socket send errors */
    }
  };

  const open = () => {
    if (closed) return;
    socket = new WebSocket(url);
    socket.onopen = () => {
      attempts = 0;
      onStatus(true);
      flushReady();
    };
    socket.onmessage = (event) => {
      try {
        const message = JSON.parse(event.data as string);
        if (message.type === "state") onState(message.data as GameState);
        else if (message.type === "error") onStatus(false, String(message.error));
      } catch {
        /* ignore malformed frames */
      }
    };
    socket.onclose = (event) => {
      if (closed) return;
      onStatus(false, event.code === 4404 ? "对局不存在" : undefined);
      if (event.code === 4404) return;
      attempts += 1;
      const delay = Math.min(4000, 250 * 2 ** Math.min(attempts, 4));
      timer = window.setTimeout(open, delay);
    };
    socket.onerror = () => socket?.close();
  };

  open();

  return {
    close: () => {
      closed = true;
      if (timer !== undefined) window.clearTimeout(timer);
      socket?.close();
    },
    sendReady: (seq: number) => {
      lastReadySeq = seq;
      flushReady();
    },
  };
}
