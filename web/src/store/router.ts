/** URL query-string routing helpers (single history source of truth). */

export function clearSessionInUrl(): void {
  const url = new URL(location.href);
  url.searchParams.delete("session");
  history.replaceState(null, "", url);
}

let suppressHistory = false;

export function withHistorySuppressed<T>(fn: () => T): T {
  suppressHistory = true;
  try {
    return fn();
  } finally {
    suppressHistory = false;
  }
}

export function syncUrl(params: Record<string, string | null>, replace = false): void {
  if (suppressHistory) return;
  const url = new URL(location.href);
  for (const key of ["screen", "tab", "replay", "session"]) {
    url.searchParams.delete(key);
  }
  for (const [k, v] of Object.entries(params)) {
    if (v) url.searchParams.set(k, v);
  }
  const target = url.pathname + url.search + url.hash;
  if (target === location.pathname + location.search + location.hash) return;
  if (replace) history.replaceState(null, "", target);
  else history.pushState(null, "", target);
}
