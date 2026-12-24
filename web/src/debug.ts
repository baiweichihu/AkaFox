/** Opt-in timeline tracing: add `?debug=timeline` to the URL.
 *
 * Every entry is printed to the console and kept in a ring buffer at
 * `window.__akafoxTimeline` so automated checks can read the exact order and
 * timing of presented phases.
 */

export interface TimelineLogEntry {
  t: number;
  kind: string;
  [key: string]: unknown;
}

const MAX_ENTRIES = 600;

function readEnabled(): boolean {
  try {
    return new URLSearchParams(location.search).get("debug") === "timeline";
  } catch {
    return false;
  }
}

const enabled = readEnabled();
const origin = typeof performance !== "undefined" ? performance.now() : Date.now();
const buffer: TimelineLogEntry[] = [];

if (enabled && typeof window !== "undefined") {
  (window as unknown as { __akafoxTimeline: TimelineLogEntry[] }).__akafoxTimeline = buffer;
}

export function timelineDebugEnabled(): boolean {
  return enabled;
}

export function tlog(kind: string, data: Record<string, unknown> = {}): void {
  if (!enabled) return;
  const now = typeof performance !== "undefined" ? performance.now() : Date.now();
  const entry: TimelineLogEntry = { t: Math.round(now - origin), kind, ...data };
  buffer.push(entry);
  if (buffer.length > MAX_ENTRIES) buffer.splice(0, buffer.length - MAX_ENTRIES);
  // eslint-disable-next-line no-console
  console.debug(`[timeline +${entry.t}ms] ${kind}`, data);
}
