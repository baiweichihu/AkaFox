/** Thin HTTP + WebSocket client for the FastAPI backend. */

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

export const api = {
  config: () => request<Config>("/api/config"),
  createSession: (body: CreateSessionBody) => post<GameState>("/api/sessions", body),
  getSession: (id: string) => request<GameState>(`/api/sessions/${id}`),
  deleteSession: (id: string) => request<unknown>(`/api/sessions/${id}`, { method: "DELETE" }),
  refreshModels: () => post<{ models: Config["models"] }>("/api/models/refresh"),
  action: (id: string, body: { action?: number; mjai?: unknown; kan_tile?: string; discard?: string }) =>
    post<GameState>(`/api/sessions/${id}/action`, body),
  undo: (id: string) => post<GameState>(`/api/sessions/${id}/undo`),
  redo: (id: string) => post<GameState>(`/api/sessions/${id}/redo`),
  rewind: (id: string, index: number) => post<GameState>(`/api/sessions/${id}/rewind`, { index }),
  ackSettlement: (id: string) => post<GameState>(`/api/sessions/${id}/settlement/ack`),
  settings: (
    id: string,
    body: {
      god_view?: boolean;
      speed?: string;
      advisor_models?: string[];
      advisor_open?: boolean;
      paused?: boolean;
    },
  ) =>
    request<GameState>(`/api/sessions/${id}/settings`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  timeline: (id: string) => request<Timeline>(`/api/sessions/${id}/timeline`),
  log: (id: string) => request<{ events: unknown[]; seed: number[] | null }>(`/api/sessions/${id}/log`),
  replaysList: () => request<{ replays: ReplaySummary[] }>("/api/replays"),
  humanStats: () => request<HumanStats>("/api/stats/human"),
  replayValidate: (raw: string) =>
    post<{ valid: boolean; preview: ReplayImportPreview }>("/api/replays/validate", { raw }),
  replayImport: (body: {
    raw: string;
    title: string;
    notes?: string;
    seat_names?: string[];
    length?: number;
    human_seat?: number | null;
  }) => post<{ replay: ReplaySummary }>("/api/replays/import", body),
  replayDetail: (id: string) => request<ReplayDetail>(`/api/replays/${id}`),
  replayFrame: (id: string, step: number, viewer: number) =>
    request<ReplayFramePayload>(`/api/replays/${id}/frame?step=${step}&viewer=${viewer}`),
  replayAnalyze: (id: string, modelId: string, targetSeat: number, force = false) =>
    post<ReplayAnalysisReport>(`/api/replays/${id}/analyze`, {
      model_id: modelId,
      target_seat: targetSeat,
      force,
    }),
  replayUpdate: (id: string, body: { title?: string; favorite?: boolean }) =>
    request<ReplaySummary>(`/api/replays/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  replayDelete: (id: string) => request<unknown>(`/api/replays/${id}`, { method: "DELETE" }),
  toolTenpai: (body: { tiles: string[] | string; melds?: ToolMeld[]; visible?: string[] | string }) =>
    post<TenpaiToolResult>("/api/tools/tenpai", body),
  toolScore: (body: {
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
  }) => post<ScoreToolResult>("/api/tools/score", body),
};

export interface SocketHandle {
  close: () => void;
  sendReady: (seq: number) => void;
}

/** Connects to the state stream, reconnecting with backoff while the tab lives. */
export function connect(
  sessionId: string,
  onState: (state: GameState) => void,
  onStatus: (online: boolean, note?: string) => void,
): SocketHandle {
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
