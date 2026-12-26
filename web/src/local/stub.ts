/** Lightweight stub aliased in for desktop (FastAPI server) builds so WASM/ORT are not bundled. */

import type { ApiClient, SocketHandle } from "../api";

const fail = () => {
  throw new Error("Local WASM runtime is only included in static Pages builds (`npm run build:pages`).");
};

export const localApi: ApiClient = new Proxy({} as ApiClient, {
  get: () => fail,
});

export function localConnect(): SocketHandle {
  fail();
  return { close: () => {}, sendReady: () => {} };
}
