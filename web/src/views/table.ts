/** The mahjong table: seats, standing hands, rivers, melds and the centre well.
 *
 * Geometry is authored for a fixed 1440x810 canvas which `game.ts` scales to the
 * viewport, so every offset here is a plain pixel value and nothing can overlap.
 */

import { formatScore, h } from "../dom";
import { roundLabel, seatWind } from "../format";
import type { CallBurstSpec, PresentationFrame } from "../game/timeline";
import { callBurstLabel, seatNameLabel, t, tileLabel } from "../i18n";
import { avatarMarkup, honbaStickSvg, riichiStickSvg, type SeatKind } from "../icons";
import { motionMs } from "../motion";
import {
  closeCallPicker,
  getGroupedCalls,
  getViewerHandSlots,
  resolveKbdHandFocus,
  selectCallPickerIndex,
  setRiichiPending,
  submit,
  toggleAdvisor,
  toggleAdvisorEnabled,
  triggerCallGroup,
  ui,
} from "../store";
import {
  countsToTiles,
  riverSlot,
  tileEl,
  TILE_NAMES,
} from "../tiles";
import type {
  GameState,
  KawaItem,
  MeldDetail,
  PlayerView,
} from "../types";

/** Explicit, session-scoped animation memory for a single table mount.
 *
 * Live play and replay each own their own `TableAnimState` instance, so the
 * two can never bleed DOM measurements or edge highlights into each other.
 */
export class TableAnimState {
  sessionKey = "";
  lastRenderedFrameId = 0;
  activeEdgeKyokuKey = "";
  prevActiveEdgeSet = new Set<number>();
  handKyokuKey = "";
  handSortFrameId = 0;
  prevHandTiles: string[] = [];
  prevHandRects: { tile: string; left: number }[] = [];
  prevLastDrawnTile: string | null = null;

  reset(sessionKey = ""): void {
    this.sessionKey = sessionKey;
    this.lastRenderedFrameId = 0;
    this.activeEdgeKyokuKey = "";
    this.prevActiveEdgeSet.clear();
    this.handKyokuKey = "";
    this.handSortFrameId = 0;
    this.prevHandTiles = [];
    this.prevHandRects = [];
    this.prevLastDrawnTile = null;
  }

  syncSession(sessionKey: string): void {
    if (this.sessionKey !== sessionKey) {
      this.reset(sessionKey);
    }
  }
}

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
  if (seat.kind === "human") return t("game.roleHuman");
  if (seat.kind === "tsumogiri") return t("game.roleTsumogiri");
  if ((seat.model_id ?? "").startsWith("heuristic:")) return t("game.roleHeuristic");
  return /mortal/i.test(seat.model_id ?? "") ? "Mortal ONNX" : "MapleNet";
}

function isRoundTerminal(state: GameState): boolean {
  if (state.board.ended || state.settlement) return true;
  return state.last_events.some(
    (ev) => ev.type === "hora" || ev.type === "ryukyoku" || ev.type === "end_kyoku",
  );
}

// --------------------------------------------------------------- player badge

function plate(
  state: GameState,
  absId: number,
  rel: number,
  includeAdvisorBtn = false,
  frame?: PresentationFrame | null,
): HTMLElement {
  const board = state.board;
  const seat = state.seats[absId];
  const me = absId === board.viewer;
  const active = frame ? frame.activeActors.includes(absId) : state.actors.includes(absId);
  const view = board.players[absId];
  const hidden = board.hidden?.players.find((entry) => entry.player_id === absId);
  const kind = seatKind(state, absId);
  const terminal = isRoundTerminal(state);

  const badges: HTMLElement[] = [];
  if (view?.riichi_accepted) badges.push(h("i", { class: "badge riichi", text: t("game.badgeRiichi") }));
  else if (view?.riichi_declared) badges.push(h("i", { class: "badge declared", text: t("game.badgeDeclared") }));
  if (!terminal && state.god_view && hidden && board.hidden && !me) {
    if (hidden.shanten === 0) badges.push(h("i", { class: "badge tenpai", text: t("game.badgeTenpai") }));
    else badges.push(h("i", { class: "badge shanten", text: t("game.badgeShanten", { n: hidden.shanten }) }));
    if (hidden.at_furiten) badges.push(h("i", { class: "badge furiten", text: t("game.badgeFuriten") }));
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
              title: ui.advisorOn ? t("game.aiOpenTip") : t("game.aiNeedSwitchTip"),
              attrs: {
                type: "button",
                "aria-label": t("game.aiAria"),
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
            h("span", { class: "plate-ai-label", text: t("game.aiLabel") }),
          ),
          h("span", { class: "plate-ai-sep" }),
          h(
            "button",
            {
              class: `plate-ai-switch${ui.advisorOn ? " on" : ""}`,
              title: ui.advisorOn ? t("game.aiSwitchOnTip") : t("game.aiSwitchOffTip"),
              attrs: {
                type: "button",
                role: "switch",
                "aria-checked": ui.advisorOn ? "true" : "false",
                "aria-label": t("game.aiSwitchAria"),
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
    { class: `plate plate-${rel}${me ? " me" : ""}${active ? " active" : ""}` },
    h("div", { class: "avatar-frame" }, avatar, badges.length ? h("div", { class: "avatar-badges" }, ...badges) : null),
    h(
      "div",
      { class: "plate-meta" },
      h(
        "div",
        { class: "plate-name" },
        h("span", { text: seatNameLabel(seat?.label ?? `P${absId}`) }),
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

function standingTile(
  name: string | null,
  rel: number,
  waits: Set<number>,
  gapBefore: boolean,
  animateDraw = false,
): HTMLElement {
  const side = rel === 1 || rel === 3;
  const rotClass = rel === 1 ? "sideways-right" : rel === 3 ? "sideways-left" : "";
  const slot = h("div", {
    class: `stand-slot side-${rel}${gapBefore ? " gap" : ""}${side ? " narrow" : ""}${animateDraw ? " is-drawn" : ""}`,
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

function standingHand(
  state: GameState,
  absId: number,
  rel: number,
  frame?: PresentationFrame | null,
  isFreshFrame = false,
): HTMLElement | null {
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
  const animateDraw = Boolean(
    hasTsumo && frame && isFreshFrame && frame.animate && frame.fx.drawActor === absId,
  );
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
      slots.push(standingTile(tile, rel, waits, false, false));
    }
    if (drawnTile !== null) {
      slots.push(standingTile(drawnTile, rel, waits, true, animateDraw));
    }
  } else {
    for (let index = 0; index < count; index += 1) {
      const isLast = index === count - 1;
      slots.push(standingTile(null, rel, waits, hasTsumo && isLast, animateDraw && isLast));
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

function meldsOf(
  state: GameState,
  absId: number,
  rel: number,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
): HTMLElement | null {
  const player: PlayerView | undefined = state.board.players[absId];
  if (!player) return null;
  const detail = player.melds_detail ?? [];
  const groups: HTMLElement[] = [];

  const animateLastMeld = Boolean(
    frame && isFreshFrame && frame.animate && frame.fx.meldActor === absId,
  );

  detail.forEach((entry, idx) => {
    const node = buildMeldNode(entry, rel === 0 ? "hand" : "meld");
    if (animateLastMeld && idx === detail.length - 1) node.classList.add("is-new");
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

function river(
  state: GameState,
  absId: number,
  rel: number,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
): HTMLElement {
  const cells = riverCells(state.board.players[absId]);
  const hasNewDrop = Boolean(
    frame && isFreshFrame && frame.animate && frame.fx.discardActor === absId && cells.length > 0,
  );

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

function core(
  state: GameState,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
  anim: TableAnimState,
): HTMLElement {
  const board = state.board;
  const abs = (rel: number) => (board.viewer + rel) % 4;
  const active = new Set(
    (frame ? frame.coreActors : state.actors).map((pid) => (pid - board.viewer + 4) % 4),
  );

  const scores = [0, 1, 2, 3].map((rel) =>
    h("span", {
      class: `core-score s-${rel}`,
      text: formatScore(board.scores[abs(rel)]),
    }),
  );

  const winds = [0, 1, 2, 3].map((rel) => {
    const absId = abs(rel);
    const wind = seatWind(board, absId);
    const isEast = absId === board.oya;
    return h("span", {
      class: `core-wind w-${rel}${isEast ? " oya east" : ""}`,
      text: wind,
      title: isEast ? t("stats.dealer") : t("stats.nonDealer"),
    });
  });

  const edgeKyokuKey = `${state.session_id}:${board.kyoku}:${board.honba}`;
  const prevActive =
    edgeKyokuKey === anim.activeEdgeKyokuKey ? anim.prevActiveEdgeSet : new Set<number>();
  const canAnimateEdge = Boolean(frame && isFreshFrame && frame.animate);
  const activeChanged =
    canAnimateEdge &&
    (prevActive.size !== active.size || [...active].some((rel) => !prevActive.has(rel)));
  if (isFreshFrame || edgeKyokuKey !== anim.activeEdgeKyokuKey) {
    anim.activeEdgeKyokuKey = edgeKyokuKey;
    anim.prevActiveEdgeSet = new Set(active);
  }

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

  const stickSet = new Set(frame?.fx.stickActors ?? []);
  const sticks = [0, 1, 2, 3]
    .filter((rel) => board.players[abs(rel)]?.riichi_accepted)
    .map((rel) => {
      const absId = abs(rel);
      const isNewStick = Boolean(frame && isFreshFrame && frame.animate && stickSet.has(absId));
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
      h("span", { class: "core-left", text: t("game.leftTiles", { n: board.tiles_left }) }),
    ),
    ...scores,
    ...winds,
    ...sticks,
  );
}

// ------------------------------------------------------------------- top HUD

function hud(
  state: GameState,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
): HTMLElement {
  const board = state.board;
  const indicators = board.dora_indicators;
  const animateDoraFrom =
    frame &&
    isFreshFrame &&
    frame.animate &&
    frame.fx.animateDoraFrom !== undefined &&
    frame.fx.animateDoraFrom !== null
      ? frame.fx.animateDoraFrom
      : Infinity;

  const slots: HTMLElement[] = [];
  for (let index = 0; index < 5; index += 1) {
    const indicator = indicators[index];
    if (indicator) {
      const isNewDora = index >= animateDoraFrom;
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
      h("span", {
        text:
          state.length === 1
            ? t("length.hud1")
            : state.length === 4
              ? t("length.hud4")
              : t("length.hud8"),
      }),
      board.is_all_last ? h("i", { class: "hud-alllast", text: "All Last" }) : null,
    ),
  );
}

// --------------------------------------------------------------------- hand

function waitsLine(state: GameState): string {
  const board = state.board;
  if (board.self_waits.length === 0) return t("game.shantenLine", { n: board.self_shanten });
  const waits = board.self_waits.map((id) => tileLabel(TILE_NAMES[id])).join(" ");
  return t("game.tenpaiLine", { waits });
}

export function handView(
  state: GameState,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
  anim: TableAnimState,
): HTMLElement {
  const board = state.board;
  const { hand, drawn, playable, riichiAction, riichiMode, riichiNames } = getViewerHandSlots(state);
  const callOnly = Boolean(state.human_turn) && playable.size === 0;
  const kbdFocusSlot =
    ui.screen === "game" && ui.keyboardEnabled && !ui.callPicker && state.human_turn
      ? resolveKbdHandFocus(state)
      : null;

  const primary = state.advisor?.available ? state.advisor.models?.[0] : undefined;

  const renderTile = (name: string, slotIdx: number, isDrawn: boolean, animateDraw: boolean): HTMLElement => {
    const action = playable.get(name);
    const probability = action && primary ? primary.probs[action.action] : undefined;
    const showHints = Boolean(action) && !riichiMode && ui.advisorOn && probability !== undefined;
    const riichiOk = riichiMode && riichiNames.has(name);
    const riichiOff = riichiMode && !riichiOk;
    const kbdFocused = kbdFocusSlot === slotIdx;
    const classes = [
      isDrawn ? "drawn" : "",
      animateDraw ? "draw-in" : "",
      action ? "playable" : "",
      riichiOk ? "riichi-ok" : "",
      riichiOff ? "riichi-off" : "",
      kbdFocused ? "kbd-focus" : "",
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
  const isOpening = Boolean(frame && isFreshFrame && frame.animate && frame.fx.openingDeal);

  const terminal = isRoundTerminal(state);
  const handNodes = hand.map((tile, idx) => {
    const el = renderTile(tile, idx, false, false);
    if (isOpening) el.style.animationDelay = `${idx * motionMs(state.speed, "handOpenStagger")}ms`;
    return el;
  });

  const shouldAnimateDraw = Boolean(
    drawn && !terminal && frame && isFreshFrame && frame.animate && frame.fx.drawActor === board.viewer,
  );

  const drawnNode = drawn ? renderTile(drawn, hand.length, true, shouldAnimateDraw) : null;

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

  // FLIP animation when the standing hand rearranges on a fresh animated frame.
  const frameId = frame?.id ?? 0;
  const shouldFlip =
    Boolean(frame && isFreshFrame && frame.animate) &&
    !isOpening &&
    !terminal &&
    anim.handKyokuKey === openingKey &&
    anim.handSortFrameId !== frameId &&
    anim.prevHandTiles.length > 0 &&
    (hand.length !== anim.prevHandTiles.length || hand.some((t, i) => t !== anim.prevHandTiles[i]));
  const prevSnapshot = shouldFlip ? [...anim.prevHandRects] : null;
  const prevDrawnTile = anim.prevLastDrawnTile;
  if (isFreshFrame || anim.handKyokuKey !== openingKey) {
    anim.handKyokuKey = openingKey;
    anim.handSortFrameId = frameId;
    anim.prevHandTiles = [...hand];
    anim.prevLastDrawnTile = drawn;
  }

  requestAnimationFrame(() => {
    const curRects: { tile: string; left: number }[] = handNodes.map((node, i) => ({
      tile: hand[i],
      left: node.getBoundingClientRect().left,
    }));
    anim.prevHandRects = curRects;
    if (!prevSnapshot || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    if (state.speed === "instant") return;
    const dur = motionMs(state.speed, "flip");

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
            { duration: motionMs(state.speed, "flipInsert"), easing: "cubic-bezier(0.16, 1, 0.3, 1)" },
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
      !terminal && board.self_at_furiten ? h("i", { class: "badge furiten", text: t("game.badgeFuriten") }) : null,
      h("span", { class: "hand-waits", text: waitsLine(state) }),
      riichiMode
        ? h("i", {
            class: "badge call-note riichi-note",
            text: t("game.riichiNote"),
          })
        : null,
      callOnly
        ? h("i", {
            class: "badge call-note",
            text: t("game.callOnlyNote"),
            title: t("game.callOnlyTip"),
          })
        : null,
    ),
    handBox,
  );
}

// ------------------------------------------------------------ action buttons

function sumActionProb(
  primary: NonNullable<GameState["advisor"]>["models"] extends (infer M)[] | undefined ? M | undefined : never,
  actionIds: number[],
): number | undefined {
  if (!primary || actionIds.length === 0) return undefined;
  const unique = Array.from(new Set(actionIds));
  let total = 0;
  let found = false;
  for (const id of unique) {
    const p = primary.probs[id];
    if (typeof p === "number") {
      total += p;
      found = true;
    }
  }
  return found ? Math.min(1, total) : undefined;
}

function pickerTitle(kind: "chi" | "pon" | "kan"): string {
  if (kind === "chi") return t("game.pickerChi");
  if (kind === "pon") return t("game.pickerPon");
  return t("game.pickerKan");
}

function callPickerPopover(): HTMLElement | null {
  const picker = ui.callPicker;
  if (!picker || picker.options.length === 0) return null;

  return h(
    "div",
    { class: "call-picker" },
    h(
      "div",
      { class: "call-picker-head" },
      h("span", { class: "call-picker-title", text: pickerTitle(picker.kind) }),
      h("button", {
        class: "call-picker-close",
        text: "×",
        title: t("game.pickerCancel"),
        attrs: { type: "button", "aria-label": t("common.cancel") },
        on: { click: () => closeCallPicker() },
      }),
    ),
    h(
      "div",
      { class: "call-picker-options" },
      ...picker.options.map((opt, idx) =>
        h(
          "button",
          {
            class: `call-picker-item${idx === picker.focusIndex ? " kbd-focus" : ""}`,
            attrs: { type: "button", disabled: ui.busy },
            on: { click: () => selectCallPickerIndex(idx) },
          },
          h(
            "div",
            { class: "call-picker-tiles" },
            ...opt.tiles.map((t) => tileEl(t, { size: "hand" })),
          ),
          opt.caption ? h("span", { class: "call-picker-cap", text: opt.caption }) : null,
        ),
      ),
    ),
  );
}

export function actionButtons(state: GameState): HTMLElement | null {
  const grouped = getGroupedCalls(state);
  if (!grouped) return null;

  const primary = state.advisor?.available ? state.advisor.models?.[0] : undefined;
  const showKbd = ui.keyboardEnabled;

  const button = (
    text: string,
    cls: string,
    onClick: () => void,
    hotkey: string,
    scoreActionIds?: number[],
  ): HTMLElement => {
    const probability = scoreActionIds ? sumActionProb(primary, scoreActionIds) : undefined;
    return h(
      "button",
      {
        class: `call ${cls}`,
        attrs: { type: "button", disabled: ui.busy },
        on: { click: onClick },
      },
      h("span", { class: "call-label", text }),
      probability !== undefined ? h("span", { class: "call-score", text: pct(probability) }) : null,
      showKbd ? h("kbd", { class: "call-kbd", text: hotkey }) : null,
    );
  };

  const buttons: HTMLElement[] = [];

  if (grouped.agari) {
    const a = grouped.agari;
    buttons.push(button(t("game.callWin"), "win", () => void submit(a.action), "H", [a.action]));
  }

  if (grouped.riichi) {
    const r = grouped.riichi;
    buttons.push(
      button(
        t("game.callRiichi"),
        `riichi${ui.riichiPending ? " on" : ""}`,
        () => setRiichiPending(!ui.riichiPending),
        "R",
        [r.action],
      ),
    );
  }

  if (grouped.ponOptions.length > 0) {
    const active = ui.callPicker?.kind === "pon";
    buttons.push(
      button(
        t("game.callPon"),
        `pon${active ? " on" : ""}`,
        () => triggerCallGroup("pon", grouped.ponOptions),
        "P",
        grouped.ponActionIds,
      ),
    );
  }

  if (grouped.chiOptions.length > 0) {
    const active = ui.callPicker?.kind === "chi";
    buttons.push(
      button(
        t("game.callChi"),
        `chi${active ? " on" : ""}`,
        () => triggerCallGroup("chi", grouped.chiOptions),
        "C",
        grouped.chiActionIds,
      ),
    );
  }

  if (grouped.kanOptions.length > 0) {
    const active = ui.callPicker?.kind === "kan";
    buttons.push(
      button(
        t("game.callKan"),
        `kan${active ? " on" : ""}`,
        () => triggerCallGroup("kan", grouped.kanOptions),
        "K",
        grouped.kanActionIds,
      ),
    );
  }

  if (grouped.ryukyoku) {
    const n = grouped.ryukyoku;
    buttons.push(button(t("game.callKyushu"), "muted", () => void submit(n.action), "N", [n.action]));
  }

  if (grouped.pass) {
    const p = grouped.pass;
    buttons.push(button(t("game.callPass"), "pass", () => void submit(p.action), "Space", [p.action]));
  }

  return h("div", { class: "calls-wrap" }, callPickerPopover(), h("div", { class: "calls" }, ...buttons));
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

export function callEffects(state: GameState, frame?: PresentationFrame | null): HTMLElement[] {
  if (!frame || !frame.animate || !frame.fx.callBursts || frame.fx.callBursts.length === 0) {
    return [];
  }
  const bursts: CallBurstSpec[] = frame.fx.callBursts;
  const viewer = state.board.viewer;
  return bursts.map((burst) => {
    const pos = burst.actor !== null ? String((burst.actor - viewer + 4) % 4) : "center";
    const crest = h("div", { class: "call-fx-crest" });
    crest.innerHTML = callBurstSvg(burst.kind);
    const label = callBurstLabel(burst.kind);
    const sizeCls = label.length >= 3 ? " long-label" : label.length > 1 ? " two-char" : "";
    return h(
      "div",
      { class: `call-fx fx-${burst.kind} fx-pos-${pos}${sizeCls}` },
      crest,
      h("span", { class: "call-fx-text", text: label }),
    );
  });
}

// ------------------------------------------------------------------- surface

export interface TableViewOptions {
  omitCallFx?: boolean;
  includeAdvisorBtn?: boolean;
  frame?: PresentationFrame | null;
  anim?: TableAnimState;
  isFreshFrame?: boolean;
}

function estimateViewerMeldsWidth(state: GameState): number {
  const player = state.board.players[state.board.viewer];
  if (!player) return 0;
  const detail = player.melds_detail ?? [];
  if (detail.length === 0) return 0;
  let width = 0;
  for (const m of detail) {
    if (m.type === "ankan") width += 4 * 48 + 3 * 2;
    else if (m.type === "daiminkan") width += 3 * 48 + 68 + 3 * 2;
    else width += 2 * 48 + 68 + 2 * 2;
  }
  width += Math.max(0, detail.length - 1) * 4;
  return width;
}

export function tableView(state: GameState, opts?: TableViewOptions): HTMLElement {
  const viewer = state.board.viewer;
  const abs = (rel: number) => (viewer + rel) % 4;
  const frame = opts?.frame ?? null;
  const anim = opts?.anim ?? new TableAnimState();
  const fresh = Boolean(opts?.isFreshFrame);

  const handEl = handView(state, frame, fresh, anim);
  const meldsWidth = estimateViewerMeldsWidth(state);
  if (meldsWidth > 0) {
    // Center the viewer's hand cleanly between the right edge of the left AI control
    // (or player plate) and the left edge of the right-anchored melds so they never overlap.
    const leftBound = opts?.includeAdvisorBtn ? 356 : 256;
    const rightBound = 1440 - 18 - meldsWidth - 16;
    const centerX = Math.round((leftBound + rightBound) / 2);
    handEl.style.left = `${centerX}px`;
  }

  return h(
    "div",
    { class: "surface" },
    hud(state, frame, fresh),
    ...([1, 2, 3].map((rel) => standingHand(state, abs(rel), rel, frame, fresh))),
    ...([0, 1, 2, 3].map((rel) => plate(state, abs(rel), rel, Boolean(opts?.includeAdvisorBtn), frame))),
    ...([0, 1, 2, 3].map((rel) => meldsOf(state, abs(rel), rel, frame, fresh))),
    ...([0, 1, 2, 3].map((rel) => river(state, abs(rel), rel, frame, fresh))),
    core(state, frame, fresh, anim),
    handEl,
    actionButtons(state),
    ...(opts?.omitCallFx ? [] : callEffects(state, frame)),
  );
}
