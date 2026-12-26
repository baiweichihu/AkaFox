/** Web Worker hosting `akafox-wasm`, `onnxruntime-web`, active sessions, and IndexedDB replays. */

import type { CreateSessionBody } from "../api";
import type { GameState } from "../types";
import initWasm, {
  calculate_score_json,
  calculate_tenpai_json,
  init_tables,
} from "../wasm-pkg/akafox_wasm";
import { STATIC_CONFIG, STATIC_MODELS } from "./constants";
import { LocalModelManager } from "./onnx";
import { LocalReplayManager } from "./replays";
import { LocalGameSession } from "./session";

let readyPromise: Promise<void> | null = null;
let models!: LocalModelManager;
let replays!: LocalReplayManager;
const sessions = new Map<string, LocalGameSession>();

function ensureReady(baseUrl: string): Promise<void> {
  if (readyPromise) return readyPromise;
  readyPromise = (async () => {
    await initWasm();
    init_tables();
    models = new LocalModelManager(baseUrl);
    replays = new LocalReplayManager(models);
  })();
  return readyPromise;
}

function makeSessionId(): string {
  const bytes = new Uint8Array(6);
  if (typeof crypto !== "undefined" && crypto.getRandomValues) {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 6; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function pushState(sessionId: string, state: GameState): void {
  self.postMessage({ type: "push", sessionId, state });
}

interface RpcRequest {
  type: "rpc";
  id: number;
  baseUrl: string;
  method: string;
  args: unknown[];
}

interface ReadyMsg {
  type: "ready";
  sessionId: string;
  seq: number;
}

self.onmessage = async (event: MessageEvent<RpcRequest | ReadyMsg>) => {
  const msg = event.data;
  if (msg.type === "ready") {
    const sess = sessions.get(msg.sessionId);
    if (sess) sess.markClientReady(msg.seq);
    return;
  }
  if (msg.type !== "rpc") return;

  const { id, baseUrl, method, args } = msg;
  try {
    await ensureReady(baseUrl);
    let result: unknown;

    switch (method) {
      case "config":
        result = { ...STATIC_CONFIG, loaded: models.loadedIds() };
        break;
      case "refreshModels":
        result = { models: STATIC_MODELS };
        break;
      case "createSession": {
        const body = args[0] as CreateSessionBody;
        const sid = makeSessionId();
        const session = new LocalGameSession(
          sid,
          body,
          models,
          (state) => pushState(sid, state),
          (sess, partial) => replays.saveFromSession(sess, partial),
        );
        sessions.set(sid, session);
        result = await session.getState();
        break;
      }
      case "getSession": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.getState();
        break;
      }
      case "deleteSession": {
        const sid = String(args[0]);
        const sess = sessions.get(sid);
        if (sess) {
          sessions.delete(sid);
          await sess.close();
        }
        result = { deleted: Boolean(sess) };
        break;
      }
      case "action": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.submitHuman(args[1] as Record<string, unknown>);
        break;
      }
      case "undo": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.undo();
        break;
      }
      case "redo": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.redo();
        break;
      }
      case "rewind": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.rewind(Number(args[1]));
        break;
      }
      case "ackSettlement": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.ackSettlement();
        break;
      }
      case "settings": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.configure(args[1] as Record<string, unknown>);
        break;
      }
      case "timeline": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.timeline();
        break;
      }
      case "log": {
        const sess = sessions.get(String(args[0]));
        if (!sess) throw new Error("对局不存在");
        result = await sess.log();
        break;
      }
      case "replaysList":
        result = await replays.list();
        break;
      case "humanStats":
        result = await replays.computeHumanStats();
        break;
      case "replayValidate":
        result = replays.validate(String(args[0]));
        break;
      case "replayImport":
        result = await replays.importReplay(args[0] as Parameters<LocalReplayManager["importReplay"]>[0]);
        break;
      case "replayDetail":
        result = await replays.detail(String(args[0]));
        break;
      case "replayFrame":
        result = await replays.frame(String(args[0]), Number(args[1]), Number(args[2]));
        break;
      case "replayAnalyze":
        result = await replays.analyze(
          String(args[0]),
          String(args[1]),
          Number(args[2]),
          Boolean(args[3]),
        );
        break;
      case "replayUpdate":
        result = await replays.update(String(args[0]), args[1] as { title?: string; favorite?: boolean });
        break;
      case "replayDelete":
        result = await replays.delete(String(args[0]));
        break;
      case "toolTenpai":
        result = JSON.parse(calculate_tenpai_json(JSON.stringify(args[0])));
        break;
      case "toolScore":
        result = JSON.parse(calculate_score_json(JSON.stringify(args[0])));
        break;
      default:
        throw new Error(`Unknown local RPC method: ${method}`);
    }

    self.postMessage({ type: "rpc-res", id, ok: true, result });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: "rpc-res", id, ok: false, error: message });
  }
};
