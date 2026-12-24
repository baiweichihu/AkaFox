/** Single source of truth for every in-game animation duration.
 *
 * JS timers read `motionMs()`; CSS reads the `--m-*` custom properties that
 * `applyMotionVars()` writes onto the `.game` root. Never hard-code a table
 * animation duration anywhere else.
 */

export type Speed = "instant" | "fast" | "normal" | "slow";

/** Multiplier applied to every base duration for each table speed. */
export const SPEED_SCALE: Record<Speed, number> = {
  instant: 0,
  fast: 0.55,
  normal: 1,
  slow: 1.5,
};

/** Base durations (ms) at `normal` speed. */
const BASE = {
  /** Drawn tile drops into the viewer's right-hand slot. */
  draw: 620,
  /** Opponent draws a tile into their standing hand slot. */
  oppDraw: 340,
  /** Opening deal phase duration before the dealer's first draw. */
  deal: 760,
  /** Opening deal: each standing tile fades up. */
  handOpen: 720,
  /** Opening deal: stagger between neighbouring tiles. */
  handOpenStagger: 28,
  /** Opening deal: pause after the last tile before the first draw slides in. */
  handOpenTail: 380,
  /** Discard slides from the hand side into the river (snappy deceleration, no long tail). */
  discard: 640,
  /** A called meld settles into place. */
  meld: 1100,
  /** A new dora indicator flips over. */
  dora: 1000,
  /** A riichi stick slides into the center core. */
  stick: 460,
  /** Center turn indicator fades out on the departing seat. */
  edgeOut: 380,
  /** Center turn indicator fades in on the new seat. */
  edgeIn: 540,
  /** Delay before the fade-in so the fade-out reads first. */
  edgeInDelay: 260,
  /** Delay before the steady glow pulse starts on a newly lit seat. */
  edgeGlowDelay: 800,
  /** Player plate brightens when it becomes active. */
  plateActivate: 320,
  /** Terminal call / win / draw banner (荣和 自摸 流局). */
  callFx: 1800,
  /** Standalone AI riichi declaration beat before its discard arrives. */
  callFxRiichi: 950,
  /** FLIP: standing tiles slide to their new sorted positions. */
  flip: 420,
  /** FLIP: the drawn tile tucks under the hand into its sorted position. */
  flipInsert: 520,
} as const;

export type MotionKey = keyof typeof BASE;

export function normalizeSpeed(speed: string | null | undefined): Speed {
  return speed === "instant" || speed === "fast" || speed === "slow" ? speed : "normal";
}

export function speedScale(speed: string | null | undefined): number {
  return SPEED_SCALE[normalizeSpeed(speed)];
}

/** Duration of one motion beat at the given table speed. */
export function motionMs(speed: string | null | undefined, key: MotionKey): number {
  return Math.round(BASE[key] * speedScale(speed));
}

/** Scales an arbitrary base duration (ms at `normal`) to the given speed. */
export function scaledMs(speed: string | null | undefined, baseMs: number): number {
  return Math.round(baseMs * speedScale(speed));
}

const CSS_VAR: Record<MotionKey, string> = {
  draw: "--m-draw",
  oppDraw: "--m-opp-draw",
  deal: "--m-deal",
  handOpen: "--m-hand-open",
  handOpenStagger: "--m-hand-open-stagger",
  handOpenTail: "--m-hand-open-tail",
  discard: "--m-discard",
  meld: "--m-meld",
  dora: "--m-dora",
  stick: "--m-stick",
  edgeOut: "--m-edge-out",
  edgeIn: "--m-edge-in",
  edgeInDelay: "--m-edge-in-delay",
  edgeGlowDelay: "--m-edge-glow-delay",
  plateActivate: "--m-plate-activate",
  callFx: "--m-call-fx",
  callFxRiichi: "--m-call-fx-riichi",
  flip: "--m-flip",
  flipInsert: "--m-flip-insert",
};

const appliedSpeed = new WeakMap<HTMLElement, Speed>();

/** Writes every `--m-*` duration for `speed` onto `root` (no-op when unchanged). */
export function applyMotionVars(root: HTMLElement, speed: string | null | undefined): void {
  const s = normalizeSpeed(speed);
  if (appliedSpeed.get(root) === s) return;
  appliedSpeed.set(root, s);
  root.dataset.speed = s;
  for (const key of Object.keys(CSS_VAR) as MotionKey[]) {
    root.style.setProperty(CSS_VAR[key], `${motionMs(s, key)}ms`);
  }
}
