/** The mahjong table: seats, standing hands, rivers, melds and the centre well.
 *
 * Geometry is authored for a fixed 1440x810 canvas which `game.ts` scales to the
 * viewport, so every offset here is a plain pixel value and nothing can overlap.
 */

import { formatScore, h } from "../dom";
import { roundLabel, seatWind, WINDS } from "../format";
import { avatarMarkup, honbaStickSvg, riichiStickSvg, type SeatKind } from "../icons";
import { setRiichiPending, submit, toggleAdvisor, toggleAdvisorEnabled, ui } from "../store";
import {
  countsToTiles,
  riverSlot,
  tileEl,
  TILE_CN,
  TILE_NAMES,
} from "../tiles";
import type {
  GameState,
  HumanTurn,
  KawaItem,
  LegalAction,
  MeldDetail,
  PlayerView,
} from "../types";

const pct = (p: number): string => {
  if (!Number.isFinite(p)) return "–";
  if (p < 0.004) return "–";
  return p >= 0.1 ? `${Math.round(p * 100)}%` : `${(p * 100).toFixed(1)}%`;
};

function seatKind(state: GameState, absId: number): SeatKind {
  const seat = state.seats[absId];
  if (!seat) return "other";
  if (seat.kind === "human") return "human";
  if (seat.kind === "tsumogiri") return "tsumogiri";
  if ((seat.model_id ?? "").startsWith("heuristic:")) return "heuristic";
  return /mortal/i.test(seat.model_id ?? "") ? "mortal" : "akafox";
}

function roleLabel(state: GameState, absId: number): string {
  const seat = state.seats[absId];
  if (!seat) return "";
  if (seat.kind === "human") return "人類玩家";
  if (seat.kind === "tsumogiri") return "自動摸切";
  if ((seat.model_id ?? "").startsWith("heuristic:")) return "牌效啟發式";
  return /mortal/i.test(seat.model_id ?? "") ? "Mortal ONNX" : "MapleNet";
}

function isRoundTerminal(state: GameState): boolean {
  if (state.board.ended || state.settlement) return true;
  return state.last_events.some(
    (ev) => ev.type === "hora" || ev.type === "ryukyoku" || ev.type === "end_kyoku",
  );
}

// --------------------------------------------------------------- player badge

function plate(state: GameState, absId: number, rel: number, includeAdvisorBtn = false): HTMLElement {
  const board = state.board;
  const seat = state.seats[absId];
  const me = absId === board.viewer;
  const active = state.actors.includes(absId);
  const hasDiscardEvent = (state.last_events ?? []).some((ev) => ev.type === "dahai");
  const view = board.players[absId];
  const hidden = board.hidden?.players.find((entry) => entry.player_id === absId);
  const kind = seatKind(state, absId);
  const terminal = isRoundTerminal(state);

  const badges: HTMLElement[] = [];
  if (view?.riichi_accepted) badges.push(h("i", { class: "badge riichi", text: "立直" }));
  else if (view?.riichi_declared) badges.push(h("i", { class: "badge declared", text: "宣言" }));
  if (!terminal && state.god_view && hidden && board.hidden && !me) {
    if (hidden.shanten === 0) badges.push(h("i", { class: "badge tenpai", text: "聽牌" }));
    else badges.push(h("i", { class: "badge shanten", text: `${hidden.shanten}向` }));
    if (hidden.at_furiten) badges.push(h("i", { class: "badge furiten", text: "振聽" }));
  }

  const avatar = h("div", { class: "avatar" });
  avatar.innerHTML = avatarMarkup(kind);

  const advisorBtn =
    includeAdvisorBtn && rel === 0
      ? h(
          "div",
          { class: `plate-ai-control${ui.advisorOn ? " enabled" : ""}${ui.advisorOpen ? " open" : ""}` },
          h(
            "button",
            {
              class: `plate-ai-main${ui.advisorOpen ? " on" : ""}`,
              title: ui.advisorOn ? "打开/收起 AI 分析面板" : "请先开启右侧开关启用 AI 分析",
              attrs: {
                type: "button",
                "aria-label": "AI 分析",
                disabled: !ui.advisorOn,
              },
              on: {
                click: (event) => {
                  event.stopPropagation();
                  if (ui.advisorOn) toggleAdvisor();
                },
              },
            },
            h("span", { class: "plate-ai-glyph", text: "AI" }),
            h("span", { class: "plate-ai-label", text: "分析" }),
          ),
          h("span", { class: "plate-ai-sep" }),
          h(
            "button",
            {
              class: `plate-ai-switch${ui.advisorOn ? " on" : ""}`,
              title: ui.advisorOn ? "关闭 AI 分析与概率提示" : "开启 AI 分析与概率提示",
              attrs: {
                type: "button",
                role: "switch",
                "aria-checked": ui.advisorOn ? "true" : "false",
                "aria-label": "AI 分析总开关",
              },
              on: {
                click: (event) => {
                  event.stopPropagation();
                  toggleAdvisorEnabled();
                },
              },
            },
            h("i", { class: "plate-ai-switch-thumb" }),
          ),
        )
      : null;

  return h(
    "div",
    { class: `plate plate-${rel}${me ? " me" : ""}${active ? ` active${hasDiscardEvent ? " delay-in" : ""}` : ""}` },
    h("div", { class: "avatar-frame" }, avatar, badges.length ? h("div", { class: "avatar-badges" }, ...badges) : null),
    h(
      "div",
      { class: "plate-meta" },
      h(
        "div",
        { class: "plate-name" },
        h("span", { text: seat?.label ?? `P${absId}` }),
        h("em", { text: roleLabel(state, absId) }),
      ),
      h(
        "div",
        { class: "plate-score" },
        h("b", { text: formatScore(board.scores[absId]) }),
        h("i", { class: `wind wind-${seatWind(board, absId)}`, text: seatWind(board, absId) }),
      ),
    ),
    advisorBtn,
  );
}

// ------------------------------------------------------------- standing hands

function standingTile(name: string | null, rel: number, waits: Set<number>, gapBefore: boolean): HTMLElement {
  const side = rel === 1 || rel === 3;
  const rotClass = rel === 1 ? "sideways-right" : rel === 3 ? "sideways-left" : "";
  const slot = h("div", {
    class: `stand-slot side-${rel}${gapBefore ? " gap" : ""}${side ? " narrow" : ""}`,
  });
  if (name === null) {
    slot.append(tileEl("", { back: true, size: "opp", class: rotClass, rotated: side }));
  } else {
    const id = TILE_NAMES.indexOf(name.replace("r", ""));
    slot.append(
      tileEl(name, {
        size: "opp",
        class: [rotClass, waits.has(id) ? "waiting" : ""].filter(Boolean).join(" "),
        rotated: side,
      }),
    );
  }
  return slot;
}

function standingHand(state: GameState, absId: number, rel: number): HTMLElement | null {
  if (rel === 0) return null;
  const player = state.board.players[absId];
  if (!player) return null;

  const hidden = state.board.hidden?.players.find((entry) => entry.player_id === absId);
  const revealed = state.board.revealed?.find((entry) => entry.player_id === absId);
  const reveal = (state.god_view && hidden ? hidden : null) ?? revealed ?? null;
  const tiles = reveal ? countsToTiles(reveal.tehai, reveal.akas) : [];
  const waits = new Set(reveal?.waits ?? []);

  const count = reveal ? tiles.length : Number(player.tehai_count ?? 13);
  const hasTsumo = Boolean(player.has_tsumo);
  const slots: HTMLElement[] = [];

  if (reveal) {
    let handTiles = [...tiles];
    let drawnTile: string | null = null;
    if (hasTsumo) {
      if (reveal.last_tsumo !== undefined) {
        if (typeof reveal.last_tsumo === "string") {
          const idx = handTiles.indexOf(reveal.last_tsumo);
          if (idx >= 0) {
            handTiles.splice(idx, 1);
            drawnTile = reveal.last_tsumo;
          }
        }
      } else if (handTiles.length > 0) {
        drawnTile = handTiles.pop() ?? null;
      }
    }
    for (const tile of handTiles) {
      slots.push(standingTile(tile, rel, waits, false));
    }
    if (drawnTile !== null) {
      slots.push(standingTile(drawnTile, rel, waits, true));
    }
  } else {
    for (let index = 0; index < count; index += 1) {
      const isLast = index === count - 1;
      slots.push(standingTile(null, rel, waits, hasTsumo && isLast));
    }
  }

  return h("div", { class: `stand stand-${rel}` }, ...slots);
}

// --------------------------------------------------------------------- melds

interface MeldPiece {
  tile: string;
  sideways: boolean;
  back?: boolean;
}

function arrangeMeld(tiles: string[], called: string | null, fromRel: number | null): MeldPiece[] {
  const sorted = [...tiles].sort(
    (a, b) => (TILE_NAMES.indexOf(a.replace("r", "")) ?? 0) - (TILE_NAMES.indexOf(b.replace("r", "")) ?? 0),
  );
  if (!called) return sorted.map((tile) => ({ tile, sideways: false }));
  const slot = fromRel === 3 ? 0 : fromRel === 2 ? 1 : fromRel === 1 ? 2 : 0;
  const index = sorted.indexOf(called);
  if (index >= 0) sorted.splice(index, 1);
  sorted.splice(Math.min(slot, sorted.length), 0, called);
  return sorted.map((tile, position) => ({ tile, sideways: position === slot }));
}

function meldPieces(detail: MeldDetail | undefined, fallback: string[], hidden: boolean): MeldPiece[] {
  if (!detail) {
    if (hidden) {
      return [0, 1, 2, 3].map((index) => ({
        tile: fallback[0] ?? "1m",
        sideways: false,
        back: index === 0 || index === 3,
      }));
    }
    return fallback.map((tile) => ({ tile, sideways: false }));
  }
  if (detail.type === "ankan") {
    const tile = detail.tiles[0] ?? "1m";
    return [
      { tile, sideways: false, back: true },
      { tile, sideways: false },
      { tile, sideways: false },
      { tile, sideways: false, back: true },
    ];
  }
  return arrangeMeld(detail.tiles, detail.called, detail.from_rel);
}

/** Kakan stacks two sideways tiles vertically ("横着的一张上面再横一张") at the original pon slot. */
export function buildMeldNode(
  entry: {
    type: string;
    tiles: string[];
    called?: string | null;
    from_rel?: number | null;
  },
  size: "meld" | "river" | "hand" = "meld",
): HTMLElement {
  const kind = entry.type;
  if (kind === "ankan") {
    const base = entry.tiles[0] ?? "1m";
    const sorted = [...entry.tiles].sort(
      (a, b) => (TILE_NAMES.indexOf(a.replace("r", "")) ?? 0) - (TILE_NAMES.indexOf(b.replace("r", "")) ?? 0),
    );
    const faces = sorted.length === 4 ? sorted : [base, base, base, base];
    return h(
      "div",
      { class: `meld-group meld meld-${kind} meld-sz-${size}` },
      tileEl(faces[0], { size, back: true }),
      tileEl(faces[1], { size }),
      tileEl(faces[2], { size }),
      tileEl(faces[3], { size, back: true }),
    );
  }

  if (kind === "kakan") {
    const sorted = [...entry.tiles].sort(
      (a, b) => (TILE_NAMES.indexOf(a.replace("r", "")) ?? 0) - (TILE_NAMES.indexOf(b.replace("r", "")) ?? 0),
    );
    const base = sorted[0] ?? "1m";
    const all4 = sorted.length >= 4 ? sorted.slice(0, 4) : [base, base, base, base];
    const fromRel = entry.from_rel ?? 3;
    const slot = fromRel === 3 ? 0 : fromRel === 2 ? 1 : fromRel === 1 ? 2 : 0;
    const bottomTile = entry.called ?? all4[0];
    const rest = [...all4];
    const bIdx = rest.indexOf(bottomTile);
    if (bIdx >= 0) rest.splice(bIdx, 1);
    const topTile = rest.pop() ?? bottomTile;

    const nodes: HTMLElement[] = [];
    let uprightIdx = 0;
    for (let pos = 0; pos < 3; pos += 1) {
      if (pos === slot) {
        nodes.push(
          h(
            "span",
            { class: `kan-stack kan-sz-${size}` },
            tileEl(topTile, { size, rotated: true, class: "stack-top" }),
            tileEl(bottomTile, { size, rotated: true, class: "stack-base" }),
          ),
        );
      } else {
        nodes.push(tileEl(rest[uprightIdx] ?? base, { size }));
        uprightIdx += 1;
      }
    }
    return h("div", { class: `meld-group meld meld-kakan meld-sz-${size}` }, ...nodes);
  }

  const pieces = arrangeMeld(entry.tiles, entry.called ?? null, entry.from_rel ?? null);
  return h(
    "div",
    { class: `meld-group meld meld-${kind} meld-sz-${size}` },
    ...pieces.map((piece) =>
      tileEl(piece.tile, {
        size,
        back: piece.back,
        rotated: piece.sideways,
        class: piece.sideways ? "meld-called" : "",
      }),
    ),
  );
}

function meldGroup(pieces: MeldPiece[], kind: string): HTMLElement {
  return h(
    "div",
    { class: `meld meld-${kind}` },
    ...pieces.map((piece) =>
      tileEl(piece.tile, {
        size: "meld",
        back: piece.back,
        rotated: piece.sideways,
        class: piece.sideways ? "meld-called" : "",
      }),
    ),
  );
}

function meldsOf(state: GameState, absId: number, rel: number): HTMLElement | null {
  const player: PlayerView | undefined = state.board.players[absId];
  if (!player) return null;
  const detail = player.melds_detail ?? [];
  const groups: HTMLElement[] = [];

  const meldKey = `${state.session_id}:${state.board.kyoku}:${state.board.honba}:${absId}`;
  const prevMeldCount = prevMeldCounts.get(meldKey) ?? 0;
  prevMeldCounts.set(meldKey, detail.length);

  detail.forEach((entry, idx) => {
    const node = buildMeldNode(entry, rel === 0 ? "hand" : "meld");
    if (idx >= prevMeldCount) node.classList.add("is-new");
    groups.push(node);
  });

  if (groups.length === 0) {
    player.fuuro.forEach((set) => groups.push(meldGroup(meldPieces(undefined, set, false), "fuuro")));
    player.ankan.forEach((tile) =>
      groups.push(meldGroup(meldPieces({ type: "ankan", tiles: [tile], called: null, from_rel: null }, [tile], true), "ankan")),
    );
  }
  if (groups.length === 0) return null;
  return h("div", { class: `melds melds-${rel}` }, ...groups);
}

// -------------------------------------------------------------------- rivers

interface RiverCell {
  tile: string;
  riichi: boolean;
  tsumogiri: boolean;
  called: boolean;
}

function riverCells(player: PlayerView | undefined): RiverCell[] {
  const items = (player?.kawa ?? []).filter((item): item is KawaItem => Boolean(item));
  const cells: RiverCell[] = [];
  let carryRiichi = false;
  for (const item of items) {
    if (item.called) {
      if (item.is_riichi) carryRiichi = true;
      // Called tiles are physically removed from the river in a real game.
      if (ui.showCalledShadow) {
        cells.push({ tile: item.tile, riichi: false, tsumogiri: !item.is_tedashi, called: true });
      }
      continue;
    }
    const riichi = item.is_riichi || carryRiichi;
    carryRiichi = false;
    cells.push({ tile: item.tile, riichi, tsumogiri: !item.is_tedashi, called: false });
  }
  return cells;
}

function river(state: GameState, absId: number, rel: number): HTMLElement {
  const cells = riverCells(state.board.players[absId]);
  const rKey = `${state.session_id}:${state.board.kyoku}:${state.board.honba}:${absId}`;
  const prevLen = prevRiverLens.get(rKey) ?? 0;
  const hasNewDrop = cells.length > prevLen;
  prevRiverLens.set(rKey, cells.length);

  const rows: HTMLElement[] = [];
  for (let index = 0; index < Math.max(cells.length, 1); index += 6) {
    const slice = cells.slice(index, index + 6);
    rows.push(
      h(
        "div",
        { class: "river-row" },
        ...slice.map((cell, offset) => {
          const isLastDrop = hasNewDrop && index + offset === cells.length - 1;
          const classes = ["river-tile"];
          if (cell.riichi) classes.push("riichi");
          if (cell.tsumogiri && ui.tsumogiriTint) classes.push("tsumogiri");
          if (cell.called) classes.push("called");
          const slotNode = riverSlot(
            tileEl(cell.tile, {
              size: "river",
              rotated: cell.riichi,
              class: classes.slice(1).join(" "),
            }),
            cell.riichi,
          );
          if (isLastDrop) slotNode.classList.add("last-drop");
          return slotNode;
        }),
        ...(slice.length === 0 ? [h("span", { class: "river-empty" })] : []),
      ),
    );
  }
  return h("div", { class: `river river-${rel}` }, ...rows);
}

// ---------------------------------------------------------------------- core

function coreActiveRelSeats(state: GameState): Set<number> {
  const viewer = state.board.viewer;
  if (state.settlement || state.board.ended) return new Set();

  // During a call response window (e.g. after someone discards a tile or declares
  // kakan and another seat can chi/pon/kan/ron), keep the center indicator on the
  // player who threw the discard / declared the kakan rather than the responders.
  let sourceActor: number | null = null;
  for (let i = state.last_events.length - 1; i >= 0; i -= 1) {
    const ev = state.last_events[i];
    if ((ev.type === "dahai" || ev.type === "kakan") && typeof ev.actor === "number") {
      sourceActor = ev.actor;
      break;
    }
    if (ev.type === "tsumo" || ev.type === "chi" || ev.type === "pon" || ev.type === "daiminkan" || ev.type === "ankan") {
      break;
    }
  }
  if (sourceActor !== null && state.actors.length > 0 && !state.actors.includes(sourceActor)) {
    return new Set([(sourceActor - viewer + 4) % 4]);
  }
  return new Set(state.actors.map((pid) => (pid - viewer + 4) % 4));
}

function core(state: GameState): HTMLElement {
  const board = state.board;
  const abs = (rel: number) => (board.viewer + rel) % 4;
  const active = coreActiveRelSeats(state);

  const scores = [0, 1, 2, 3].map((rel) =>
    h("span", {
      class: `core-score s-${rel}`,
      text: formatScore(board.scores[abs(rel)]),
    }),
  );

  const winds = [0, 1, 2, 3].map((rel) => {
    const absId = abs(rel);
    const wind = seatWind(board, absId);
    return h("span", {
      class: `core-wind w-${rel}${absId === board.oya ? " oya" : ""}${wind === WINDS[0] ? " east" : ""}`,
      text: wind,
      title: absId === board.oya ? "親家" : "子家",
    });
  });

  const edgeKyokuKey = `${state.session_id}:${board.kyoku}:${board.honba}`;
  const prevActive = edgeKyokuKey === prevActiveEdgeKey ? prevActiveEdgeSet : new Set<number>();
  const activeChanged =
    prevActive.size !== active.size || [...active].some((rel) => !prevActive.has(rel));
  prevActiveEdgeKey = edgeKyokuKey;
  prevActiveEdgeSet = new Set(active);

  const edges = [0, 1, 2, 3].map((rel) => {
    const isLive = active.has(rel);
    const wasLive = prevActive.has(rel);
    const cls = ["core-edge", `e-${rel}`];
    if (isLive) {
      cls.push("live");
      if (activeChanged && !wasLive) cls.push("fade-in");
    } else if (activeChanged && wasLive) {
      cls.push("fade-out");
    }
    return h("span", { class: cls.join(" ") });
  });

  const sticks = [0, 1, 2, 3]
    .filter((rel) => board.players[abs(rel)]?.riichi_accepted)
    .map((rel) => {
      const stickKey = `${state.session_id}:${board.kyoku}:${board.honba}:${rel}`;
      const isNewStick = !seenRiichiSticks.has(stickKey);
      if (isNewStick) seenRiichiSticks.add(stickKey);
      const node = h("span", { class: `core-stick k-${rel}${isNewStick ? " is-new" : ""}` });
      node.innerHTML = riichiStickSvg(40);
      return node;
    });

  return h(
    "div",
    { class: "core" },
    ...edges,
    h(
      "div",
      { class: "core-centre" },
      h("b", { class: "core-round", text: roundLabel(board) }),
      h("span", { class: "core-left", text: `余 ${board.tiles_left}` }),
    ),
    ...scores,
    ...winds,
    ...sticks,
  );
}

const seenRiichiSticks = new Set<string>();
const prevRiverLens = new Map<string, number>();
const prevMeldCounts = new Map<string, number>();
let prevActiveEdgeKey = "";
let prevActiveEdgeSet = new Set<number>();
let prevDoraKey = "";
let prevDoraCount = 0;
let lastDrawnKey = "";
let lastOpeningKyokuKey = "";
let prevHandKyokuKey = "";
let prevHandSortStep = "";
let prevHandTiles: string[] = [];
let prevHandRects: { tile: string; left: number }[] = [];
let prevLastDrawnTile: string | null = null;

// ------------------------------------------------------------------- top HUD

function hud(state: GameState): HTMLElement {
  const board = state.board;
  const indicators = board.dora_indicators;
  const doraKey = `${state.session_id}:${board.kyoku}:${board.honba}`;
  if (doraKey !== prevDoraKey) {
    prevDoraKey = doraKey;
    prevDoraCount = 0;
  }
  const prevShown = prevDoraCount;
  prevDoraCount = indicators.length;

  const slots: HTMLElement[] = [];
  for (let index = 0; index < 5; index += 1) {
    const indicator = indicators[index];
    if (indicator) {
      const isNewDora = index >= prevShown;
      slots.push(
        tileEl(indicator, {
          size: "dora",
          class: isNewDora ? "is-new" : "",
        }),
      );
    } else {
      slots.push(tileEl("", { size: "dora", back: true, class: "dora-empty" }));
    }
  }

  const riichi = h("span", { class: "hud-stick" });
  riichi.innerHTML = riichiStickSvg(30);
  riichi.append(h("b", { text: `×${board.kyotaku}` }));

  const honba = h("span", { class: "hud-stick" });
  honba.innerHTML = honbaStickSvg(30);
  honba.append(h("b", { text: `×${board.honba}` }));

  return h(
    "div",
    { class: "hud" },
    h("div", { class: "hud-dora" }, ...slots),
    h("div", { class: "hud-sticks" }, riichi, honba),
    h(
      "div",
      { class: "hud-mode" },
      h("span", { text: state.length === 1 ? "一局戦" : state.length === 4 ? "四人東風" : "四人半庄" }),
      board.is_all_last ? h("i", { class: "hud-alllast", text: "All Last" }) : null,
    ),
  );
}

// --------------------------------------------------------------------- hand

function discardMap(turn: HumanTurn | null): Map<string, LegalAction> {
  const map = new Map<string, LegalAction>();
  for (const action of turn?.actions ?? []) {
    if (action.kind !== "discard" && action.kind !== "discard_aka") continue;
    const pai = action.mjai.pai;
    if (pai) map.set(pai, action);
  }
  return map;
}

function waitsLine(state: GameState): string {
  const board = state.board;
  if (board.self_waits.length === 0) return `${board.self_shanten} 向聽`;
  const waits = board.self_waits.map((id) => TILE_CN[TILE_NAMES[id]] ?? "").join(" ");
  return `聽牌 · 待 ${waits}`;
}

export function handView(state: GameState): HTMLElement {
  const board = state.board;
  const all = countsToTiles(board.self_tehai, board.self_akas);
  const playable = discardMap(state.human_turn);
  const callOnly = Boolean(state.human_turn) && playable.size === 0;
  const riichiAction = state.human_turn?.actions.find((action) => action.kind === "riichi");
  const riichiMode = ui.riichiPending && Boolean(riichiAction);
  const riichiNames = new Set<string>();
  if (riichiMode && riichiAction) {
    const valid = new Set(state.human_turn?.riichi_discards ?? []);
    for (const action of state.human_turn?.actions ?? []) {
      const pai = action.mjai.pai;
      if (
        pai &&
        valid.has(action.action) &&
        (action.kind === "discard" || action.kind === "discard_aka")
      ) {
        riichiNames.add(pai);
      }
    }
  }

  // `self_tsumo` keeps the last tile this seat drew even after it was
  // discarded, and `tsumo_actor` also points here right after the previous
  // player discards. Only detach the tile when this seat is really deciding
  // which tile to discard right now; a call/pass prompt keeps the hand sorted.
  const viewerHasTsumo = Boolean(board.players[board.viewer]?.has_tsumo);
  const decidingDiscard =
    (playable.size > 0 || (state.human_turn === null && viewerHasTsumo)) &&
    board.tsumo_actor === board.viewer;

  let hand = all;
  let drawn: string | null = decidingDiscard ? (board.self_tsumo ?? null) : null;
  if (drawn) {
    const index = hand.indexOf(drawn);
    if (index >= 0) hand = [...hand.slice(0, index), ...hand.slice(index + 1)];
    else drawn = null;
  }

  const primary = state.advisor?.available ? state.advisor.models?.[0] : undefined;

  const renderTile = (name: string, isDrawn: boolean): HTMLElement => {
    const action = playable.get(name);
    const probability = action && primary ? primary.probs[action.action] : undefined;
    const showHints = Boolean(action) && !riichiMode && ui.advisorOn && probability !== undefined;
    const riichiOk = riichiMode && riichiNames.has(name);
    const riichiOff = riichiMode && !riichiOk;
    const classes = [
      isDrawn ? "drawn" : "",
      action ? "playable" : "",
      riichiOk ? "riichi-ok" : "",
      riichiOff ? "riichi-off" : "",
    ]
      .filter(Boolean)
      .join(" ");
    const onClick = riichiMode
      ? riichiOk && riichiAction && !ui.busy
        ? () => void submit(riichiAction.action, undefined, name)
        : undefined
      : action && !ui.busy
        ? () => void submit(action.action)
        : undefined;
    return tileEl(name, {
      size: "hand",
      class: classes,
      heat: showHints ? probability : undefined,
      caption: showHints ? pct(probability as number) : undefined,
      onClick,
    });
  };

  const openingKey = `${state.session_id}:${board.kyoku}:${board.honba}`;
  const isOpening = openingKey !== lastOpeningKyokuKey && board.tiles_left >= 68;
  if (openingKey !== lastOpeningKyokuKey) lastOpeningKyokuKey = openingKey;

  const terminal = isRoundTerminal(state);
  const handNodes = hand.map((tile, idx) => {
    const el = renderTile(tile, false);
    if (isOpening) el.style.animationDelay = `${idx * 28}ms`;
    return el;
  });

  const drawKey = drawn ? `${openingKey}:${state.step}:${drawn}` : "";
  const shouldAnimateDraw = Boolean(drawn && !terminal && drawKey !== lastDrawnKey);
  if (drawn && !terminal) lastDrawnKey = drawKey;
  else if (!drawn) lastDrawnKey = "";

  const drawnNode = drawn ? renderTile(drawn, shouldAnimateDraw) : null;
  if (drawnNode && shouldAnimateDraw && isOpening) {
    // Wait until opening hand deal finishes fanning out before sliding in the first draw.
    drawnNode.style.animationDelay = `${handNodes.length * 28 + 380}ms`;
  }

  const drawnSlot = h(
    "div",
    { class: `hand-drawn-slot${drawn ? "" : " empty"}` },
    drawnNode,
  );

  const handBox = h(
    "div",
    { class: `hand${riichiMode ? " riichi-select" : ""}${isOpening ? " hand-opening" : ""}` },
    ...handNodes,
    drawnSlot,
  );

  // FLIP animation when the standing hand rearranges on a new step (chi/pon gap close or draw-1/discard-1 insert).
  const sortKey = `${openingKey}:${state.step}`;
  const shouldFlip =
    !isOpening &&
    !terminal &&
    prevHandKyokuKey === openingKey &&
    prevHandSortStep !== sortKey &&
    prevHandTiles.length > 0 &&
    (hand.length !== prevHandTiles.length || hand.some((t, i) => t !== prevHandTiles[i]));
  const prevSnapshot = shouldFlip ? [...prevHandRects] : null;
  const prevDrawnTile = prevLastDrawnTile;
  prevHandKyokuKey = openingKey;
  prevHandSortStep = sortKey;
  prevHandTiles = [...hand];
  prevLastDrawnTile = drawn;

  requestAnimationFrame(() => {
    const curRects: { tile: string; left: number }[] = handNodes.map((node, i) => ({
      tile: hand[i],
      left: node.getBoundingClientRect().left,
    }));
    prevHandRects = curRects;
    if (!prevSnapshot || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    if (state.speed === "instant") return;
    const fxScale = state.speed === "fast" ? 0.55 : state.speed === "slow" ? 1.5 : 1;
    const dur = Math.round(420 * fxScale);

    // Preserve left-to-right relative order when matching tiles so groups slide smoothly together.
    const prevMatched = new Map<number, number>();
    let searchFrom = 0;
    for (let i = 0; i < hand.length; i += 1) {
      const tile = hand[i];
      let found = -1;
      for (let p = searchFrom; p < prevSnapshot.length; p += 1) {
        if (prevSnapshot[p].tile === tile) {
          found = p;
          break;
        }
      }
      if (found >= 0) {
        prevMatched.set(i, found);
        searchFrom = found + 1;
      }
    }

    handNodes.forEach((node, idx) => {
      const tile = hand[idx];
      const curLeft = curRects[idx].left;
      const matchedPrevIdx = prevMatched.get(idx);
      if (matchedPrevIdx !== undefined) {
        const dx = prevSnapshot[matchedPrevIdx].left - curLeft;
        if (Math.abs(dx) > 2) {
          node.style.zIndex = "1";
          node.animate(
            [{ transform: `translateX(${dx}px)` }, { transform: "translateX(0)" }],
            { duration: dur, easing: "cubic-bezier(0.22, 1, 0.36, 1)" },
          );
        }
      } else if (prevDrawnTile === tile) {
        // Newly inserted tile from the right drawn slot slides UNDER existing tiles into place.
        const drawnSlotLeft = drawnSlot.getBoundingClientRect().left;
        const dx = drawnSlotLeft - curLeft;
        if (Math.abs(dx) > 2) {
          node.style.position = "relative";
          node.style.zIndex = "0";
          node.animate(
            [
              { transform: `translateX(${dx}px) translateY(8px)`, opacity: 0.85 },
              { transform: "translateX(0) translateY(0)", opacity: 1 },
            ],
            { duration: Math.round(520 * fxScale), easing: "cubic-bezier(0.16, 1, 0.3, 1)" },
          );
        }
      }
    });
  });

  return h(
    "div",
    { class: "hand-area" },
    h(
      "div",
      { class: "hand-meta" },
      !terminal && board.self_at_furiten ? h("i", { class: "badge furiten", text: "振聽" }) : null,
      h("span", { class: "hand-waits", text: waitsLine(state) }),
      riichiMode
        ? h("i", {
            class: "badge call-note riichi-note",
            text: "立直宣言中 · 选择要打出的牌（再点立直取消）",
          })
        : null,
      callOnly
        ? h("i", {
            class: "badge call-note",
            text: "鸣牌决策中 · 切牌不可用",
            title: "当前只能选择吃、碰、杠、和了或过；切牌不是合法动作，AI 参谋只评估鸣牌相关概率",
          })
        : null,
    ),
    handBox,
  );
}

// ------------------------------------------------------------ action buttons

function miniTile(name: string): HTMLElement {
  return tileEl(name, { size: "mini" });
}

export function actionButtons(state: GameState): HTMLElement | null {
  const turn = state.human_turn;
  if (!turn) return null;

  const calls = turn.actions.filter((action) => !action.kind.startsWith("discard"));
  if (calls.length === 0) return null;

  const byKind = new Map<string, LegalAction[]>();
  for (const action of calls) {
    const list = byKind.get(action.kind) ?? [];
    list.push(action);
    byKind.set(action.kind, list);
  }

  const primary = state.advisor?.available ? state.advisor.models?.[0] : undefined;

  const button = (
    text: string,
    cls: string,
    onClick: () => void,
    preview?: string[],
    scoreAction?: number,
  ): HTMLElement => {
    const probability = scoreAction !== undefined && primary ? primary.probs[scoreAction] : undefined;
    return h(
      "button",
      {
        class: `call ${cls}`,
        attrs: { disabled: ui.busy },
        on: { click: onClick },
      },
      h("span", { class: "call-label", text }),
      probability !== undefined ? h("span", { class: "call-score", text: pct(probability) }) : null,
      preview && preview.length
        ? h("span", { class: "call-preview" }, ...preview.map(miniTile))
        : null,
    );
  };

  const buttons: HTMLElement[] = [];

  const agari = byKind.get("agari");
  if (agari) buttons.push(button("和了", "win", () => void submit(agari[0].action), undefined, agari[0].action));

  const riichi = byKind.get("riichi");
  if (riichi)
    buttons.push(
      button(
        "立直",
        `riichi${ui.riichiPending ? " on" : ""}`,
        () => setRiichiPending(!ui.riichiPending),
        undefined,
        riichi[0].action,
      ),
    );

  for (const action of byKind.get("pon") ?? []) {
    buttons.push(
      button(
        "碰",
        "pon",
        () => void submit(action.action, undefined, undefined, action.mjai),
        action.mjai.consumed ?? [],
        action.action,
      ),
    );
  }

  const chiActions = ["chi_low", "chi_mid", "chi_high"]
    .flatMap((kind) => byKind.get(kind) ?? [])
    .sort((a, b) => {
      const ca = (a.mjai.consumed ?? []).map((t) => TILE_NAMES.indexOf(t.replace("r", ""))).sort((x, y) => x - y);
      const cb = (b.mjai.consumed ?? []).map((t) => TILE_NAMES.indexOf(t.replace("r", ""))).sort((x, y) => x - y);
      if ((ca[0] ?? 99) !== (cb[0] ?? 99)) return (ca[0] ?? 99) - (cb[0] ?? 99);
      return (ca[1] ?? 99) - (cb[1] ?? 99);
    });
  for (const action of chiActions) {
    buttons.push(
      button(
        "吃",
        "chi",
        () => void submit(action.action, undefined, undefined, action.mjai),
        action.mjai.consumed ?? [],
        action.action,
      ),
    );
  }

  if (turn.kan_options.length > 0) {
    for (const option of turn.kan_options) {
      buttons.push(button("槓", "kan", () => void submit(42, option.tile), [option.tile], 42));
    }
  } else {
    const kan = byKind.get("kan");
    if (kan) {
      const previewTile = kan[0].mjai.pai ? [kan[0].mjai.pai] : (kan[0].mjai.consumed ?? []).slice(0, 1);
      buttons.push(
        button("槓", "kan", () => void submit(kan[0].action), previewTile.length ? previewTile : undefined, kan[0].action),
      );
    }
  }

  const ryukyoku = byKind.get("ryukyoku");
  if (ryukyoku)
    buttons.push(
      button("九種九牌", "muted", () => void submit(ryukyoku[0].action), undefined, ryukyoku[0].action),
    );

  const pass = byKind.get("pass");
  if (pass && turn.can_pass)
    buttons.push(button("過", "pass", () => void submit(pass[0].action), undefined, pass[0].action));

  return h("div", { class: "calls" }, ...buttons);
}

// -------------------------------------------------------------- call effects

interface CallBurst {
  actor: number | null;
  kind: "chi" | "pon" | "kan" | "riichi" | "ron" | "tsumo" | "ryukyoku";
  label: string;
}

function callBurstSvg(kind: CallBurst["kind"]): string {
  const palette: Record<CallBurst["kind"], [string, string, string]> = {
    chi: ["#4ae0a6", "#137a57", "rgba(74, 224, 166, 0.55)"],
    pon: ["#5ec8ff", "#155f99", "rgba(94, 200, 255, 0.55)"],
    kan: ["#f7ba4a", "#9e5310", "rgba(247, 186, 74, 0.6)"],
    riichi: ["#d39dff", "#5b24a6", "rgba(199, 134, 255, 0.65)"],
    ron: ["#ff6b57", "#991b14", "rgba(255, 92, 72, 0.72)"],
    tsumo: ["#ffe074", "#b56a0e", "rgba(255, 212, 82, 0.75)"],
    ryukyoku: ["#b7c9db", "#3a4b5e", "rgba(183, 201, 219, 0.45)"],
  };
  const [light, deep, glow] = palette[kind];
  const gid = `fx-${kind}`;
  return `<svg class="call-fx-svg" viewBox="0 0 220 120" aria-hidden="true">
    <defs>
      <radialGradient id="${gid}-glow" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="${glow}"/>
        <stop offset="62%" stop-color="${deep}" stop-opacity="0.32"/>
        <stop offset="100%" stop-color="${deep}" stop-opacity="0"/>
      </radialGradient>
      <linearGradient id="${gid}-rim" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="${light}"/>
        <stop offset="50%" stop-color="#ffffff" stop-opacity="0.9"/>
        <stop offset="100%" stop-color="${deep}"/>
      </linearGradient>
    </defs>
    <ellipse cx="110" cy="60" rx="102" ry="48" fill="url(#${gid}-glow)"/>
    <path d="M18 60 L54 20 L166 20 L202 60 L166 100 L54 100 Z" fill="rgba(10, 14, 20, 0.76)" stroke="url(#${gid}-rim)" stroke-width="2.4"/>
    <path d="M32 60 L60 28 L160 28 L188 60 L160 92 L60 92 Z" fill="none" stroke="${light}" stroke-opacity="0.45" stroke-width="1"/>
    <path d="M6 60 L34 60 M186 60 L214 60 M110 6 L110 18 M110 102 L110 114" stroke="${light}" stroke-opacity="0.72" stroke-width="1.6" stroke-linecap="round"/>
  </svg>`;
}

function extractCallBursts(state: GameState): CallBurst[] {
  const bursts: CallBurst[] = [];
  const seen = new Set<string>();
  const add = (actor: number | null, kind: CallBurst["kind"], label: string) => {
    const key = `${actor ?? "c"}:${kind}`;
    if (seen.has(key)) return;
    seen.add(key);
    bursts.push({ actor, kind, label });
  };

  for (const ev of state.last_events) {
    const actor = typeof ev.actor === "number" ? ev.actor : null;
    switch (ev.type) {
      case "hora": {
        const target = typeof ev.target === "number" ? ev.target : null;
        if (actor !== null && (target === null || target === actor)) {
          add(actor, "tsumo", "自摸");
        } else {
          add(actor, "ron", "荣和");
        }
        break;
      }
      case "chi":
        add(actor, "chi", "吃");
        break;
      case "pon":
        add(actor, "pon", "碰");
        break;
      case "daiminkan":
      case "kakan":
      case "ankan":
        add(actor, "kan", "杠");
        break;
      case "reach":
        add(actor, "riichi", "立直");
        break;
      case "ryukyoku":
        add(actor, "ryukyoku", "流局");
        break;
      default:
        break;
    }
  }
  return bursts;
}

let lastCallFxKey = "";

export function callEffects(state: GameState): HTMLElement[] {
  const key = `${state.session_id}:${state.step}`;
  const bursts = extractCallBursts(state);
  if (bursts.length === 0) {
    lastCallFxKey = key;
    return [];
  }
  // Avoid replaying the previous action's call burst when UI toggles re-render the same step.
  if (key === lastCallFxKey) return [];
  lastCallFxKey = key;

  const viewer = state.board.viewer;
  const hasDiscardEvent = (state.last_events ?? []).some((ev) => ev.type === "dahai");
  return bursts.map((burst) => {
    const pos = burst.actor !== null ? String((burst.actor - viewer + 4) % 4) : "center";
    const crest = h("div", { class: "call-fx-crest" });
    crest.innerHTML = callBurstSvg(burst.kind);
    const node = h(
      "div",
      { class: `call-fx fx-${burst.kind} fx-pos-${pos}${burst.label.length > 1 ? " two-char" : ""}` },
      crest,
      h("span", { class: "call-fx-text", text: burst.label }),
    );
    if ((burst.kind === "ryukyoku" || burst.kind === "ron") && hasDiscardEvent) {
      // Wait for the full discard drop animation (1350ms) before presenting draw/ron banner.
      node.style.animationDelay = "calc(1400ms * var(--fx-scale))";
    }
    return node;
  });
}

// ------------------------------------------------------------------- surface

export interface TableViewOptions {
  omitCallFx?: boolean;
  includeAdvisorBtn?: boolean;
}

export function tableView(state: GameState, opts?: TableViewOptions): HTMLElement {
  const viewer = state.board.viewer;
  const abs = (rel: number) => (viewer + rel) % 4;

  return h(
    "div",
    { class: "surface" },
    hud(state),
    ...([1, 2, 3].map((rel) => standingHand(state, abs(rel), rel))),
    ...([0, 1, 2, 3].map((rel) => plate(state, abs(rel), rel, Boolean(opts?.includeAdvisorBtn)))),
    ...([0, 1, 2, 3].map((rel) => meldsOf(state, abs(rel), rel))),
    ...([0, 1, 2, 3].map((rel) => river(state, abs(rel), rel))),
    core(state),
    handView(state),
    actionButtons(state),
    ...(opts?.omitCallFx ? [] : callEffects(state)),
  );
}
