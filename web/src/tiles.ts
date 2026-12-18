/** Tile naming plus the DOM element used everywhere a tile is drawn.
 *
 * Names follow the mjai protocol: `1m`..`9m`, `1p`..`9p`, `1s`..`9s`,
 * `E S W N P F C` for honours and `5mr / 5pr / 5sr` for red fives, which is
 * exactly what `libriichi` emits.
 *
 * Faces are public-domain (CC0) vector art from
 * https://github.com/FluffyStuff/riichi-mahjong-tiles — `web/public/tiles/<name>.svg`
 * holds one cleaned file per face, rendered through `<img>` so the browser
 * caches one file per face instead of repeating path data in every tile.
 */

import { h } from "./dom";

export const TILE_NAMES: string[] = [
  ..."123456789".split("").map((n) => `${n}m`),
  ..."123456789".split("").map((n) => `${n}p`),
  ..."123456789".split("").map((n) => `${n}s`),
  ...["E", "S", "W", "N", "P", "F", "C"],
];

/** Tile id (0..33) of every named tile, red fives folded onto their normal id. */
export const TILE_IDS: Record<string, number> = Object.fromEntries([
  ...TILE_NAMES.map((name, id) => [name, id] as [string, number]),
  ["5mr", 4],
  ["5pr", 13],
  ["5sr", 22],
] as [string, number][]);

const AKAS: Record<string, string> = { "5mr": "m", "5pr": "p", "5sr": "s" };

const HONOUR_CHARS: Record<string, string> = {
  E: "東",
  S: "南",
  W: "西",
  N: "北",
  P: "白",
  F: "發",
  C: "中",
};

const SUIT_CHARS: Record<string, string> = { m: "萬", p: "筒", s: "索" };

export const TILE_CN: Record<string, string> = (() => {
  const map: Record<string, string> = {};
  for (const name of TILE_NAMES) {
    if (name.length === 1) map[name] = HONOUR_CHARS[name];
    else map[name] = name[0] + SUIT_CHARS[name[1]];
  }
  for (const [aka, suit] of Object.entries(AKAS)) map[aka] = `赤5${SUIT_CHARS[suit]}`;
  return map;
})();

export type TileSize = "hand" | "river" | "meld" | "opp" | "oppSide" | "dora" | "mini";

export interface TileOptions {
  size?: TileSize;
  /** Face-down tile. */
  back?: boolean;
  /** Dimmed (called away, or analysis tint). */
  dim?: boolean;
  /** Rotate the artwork 90° (used for the sideways riichi discard). */
  rotated?: boolean;
  /** Extra class appended to the element. */
  class?: string;
  title?: string;
  /** 0..1 probability heat, painted as a slim bar on the tile edge. */
  heat?: number;
  /** Text under the tile, e.g. "12%". */
  caption?: string;
  onClick?: (event: MouseEvent) => void;
}

function faceImage(name: string): HTMLElement | null {
  if (!(name in TILE_IDS)) return null;
  const img = document.createElement("img");
  img.className = "tile-face";
  img.src = `tiles/${name}.svg`;
  img.alt = TILE_CN[name] ?? "";
  img.draggable = false;
  img.decoding = "async";
  img.addEventListener("error", () => img.remove());
  return img;
}

/** Teal engraved back, matching the Majsoul tile back. */
function backSvg(): string {
  return (
    `<svg viewBox="0 0 40 56" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">` +
    `<rect x="1.4" y="1.4" width="37.2" height="53.2" rx="5" fill="url(#tileBack)"/>` +
    `<rect x="4.6" y="4.6" width="30.8" height="46.8" rx="3.4" fill="none" stroke="#8fe0f2" stroke-width="0.7" opacity="0.28"/>` +
    `<path d="M20 16 L27 28 L20 40 L13 28 Z" fill="none" stroke="#bfeefa" stroke-width="0.85" opacity="0.34"/>` +
    `<path d="M20 22.5 L23.6 28 L20 33.5 L16.4 28 Z" fill="#bfeefa" opacity="0.18"/>` +
    `<circle cx="20" cy="28" r="1.35" fill="#d8f4ff" opacity="0.42"/>` +
    `</svg>`
  );
}

export function tileEl(name: string, opts: TileOptions = {}): HTMLElement {
  const classes = ["tile", `sz-${opts.size ?? "river"}`];
  if (opts.back) classes.push("back");
  if (opts.dim) classes.push("dim");
  if (opts.rotated) classes.push("rotated");
  if (name in AKAS) classes.push("aka");
  if (opts.class) classes.push(opts.class);
  if (opts.onClick) classes.push("clickable");

  const node = h("div", {
    class: classes.join(" "),
    title: opts.title,
    on: opts.onClick ? { click: opts.onClick as (event: Event) => void } : undefined,
  });

  const art = h("span", { class: "tile-art" });
  if (opts.back) {
    art.innerHTML = backSvg();
  } else {
    const img = faceImage(name);
    if (img) art.append(img);
  }
  node.append(art);

  if (opts.heat !== undefined && opts.heat > 0) {
    node.append(
      h("span", {
        class: "tile-heat",
        style: {
          height: `${Math.round(Math.min(1, Math.max(0, opts.heat)) * 100)}%`,
          opacity: "0.45",
        },
      }),
    );
  }
  return opts.caption ? wrapCaption(node, opts.caption) : node;
}

function wrapCaption(node: HTMLElement, caption: string): HTMLElement {
  return h(
    "div",
    { class: "tile-slot" },
    node,
    h("span", { class: "tile-caption", text: caption }),
  );
}

/** A river slot whose box is swapped so a sideways tile never overlaps. */
export function riverSlot(tile: HTMLElement, sideways: boolean): HTMLElement {
  return h("div", { class: `river-slot${sideways ? " sideways" : ""}` }, tile);
}

/** Gradient defs referenced by `backSvg`, injected once per document. */
const SVG_DEFS =
  `<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>` +
  `<linearGradient id="tileBack" x1="0" y1="0" x2="0.35" y2="1">` +
  `<stop offset="0" stop-color="#3d94b4"/><stop offset="0.55" stop-color="#2a7396"/><stop offset="1" stop-color="#1b4d68"/>` +
  `</linearGradient>` +
  `</defs></svg>`;

/** Injects the shared SVG gradients once per document. */
export function mountTileDefs(root: HTMLElement): void {
  const holder = h("div", { class: "tile-defs" });
  holder.innerHTML = SVG_DEFS;
  root.append(holder);
}

const HONOUR_ORDER = ["E", "S", "W", "N"];
const DRAGON_ORDER = ["P", "F", "C"];

/** Tile name of a 46-dim action index in 0..36 (red fives included). */
export function actionTileName(action: number): string | null {
  if (action >= 0 && action <= 33) return TILE_NAMES[action];
  if (action >= 34 && action <= 36) return `5${"mps"[action - 34]}r`;
  return null;
}

/** The tile a dora indicator points at (m1->2m, 9m->1m, N->E, C->P). */
export function doraFromIndicator(name: string): string {
  const base = name.replace("r", "");
  if (base.length === 1) {
    const wind = HONOUR_ORDER.indexOf(base);
    if (wind >= 0) return HONOUR_ORDER[(wind + 1) % 4];
    const dragon = DRAGON_ORDER.indexOf(base);
    if (dragon >= 0) return DRAGON_ORDER[(dragon + 1) % 3];
    return base;
  }
  const num = Number(base[0]);
  const suit = base[1];
  return `${num === 9 ? 1 : num + 1}${suit}`;
}

/** Expands a 34-length count vector (plus red-five counts) into named tiles. */
export function countsToTiles(tehai: number[], akas: number[] = [0, 0, 0]): string[] {
  const out: string[] = [];
  const akaLeft = [...akas];
  for (let id = 0; id < 34; id += 1) {
    const count = tehai[id] ?? 0;
    for (let i = 0; i < count; i += 1) {
      const suit = id < 9 ? 0 : id < 18 ? 1 : id < 27 ? 2 : -1;
      if (suit >= 0 && id % 9 === 4 && (akaLeft[suit] ?? 0) > 0) {
        akaLeft[suit] -= 1;
        out.push(`5${"mps"[suit]}r`);
      } else {
        out.push(TILE_NAMES[id]);
      }
    }
  }
  return out;
}
