/** Per-kyoku settlement modal (single-win, sequential multi-win, and ryukyoku). */

import { formatScore, h } from "../../dom";
import { scoreDelta } from "../../format";
import { fuLabel, levelLabel, roundShort, seatNameLabel, t, tileLabel, windShort, yakuLabel } from "../../i18n";
import { acknowledgeSettlement, ui } from "../../store";
import { tileEl, TILE_IDS } from "../../tiles";
import type { GameState, RyukyokuHand, Settlement, SettlementWin } from "../../types";
import { buildMeldNode } from "../table";

function settleHand(win: SettlementWin): HTMLElement {
  const closed = [...(win.closed ?? [])];
  let winTile = win.win_tile;
  let rest = closed;
  const last = rest[rest.length - 1];
  if (last === winTile) rest = rest.slice(0, -1);
  else {
    const index = rest.lastIndexOf(winTile);
    if (index >= 0) rest.splice(index, 1);
    else winTile = last ?? "";
  }
  rest.sort((a, b) => (TILE_IDS[a] ?? 99) - (TILE_IDS[b] ?? 99));

  const nodes: HTMLElement[] = rest.map((name) =>
    tileEl(name, { size: "river", title: tileLabel(name) }),
  );
  if (winTile) {
    nodes.push(h("span", { class: "settle-gap" }));
    nodes.push(tileEl(winTile, { size: "river", class: "settle-win-tile", title: tileLabel(winTile) }));
  }
  for (const meld of win.melds ?? []) {
    const group = buildMeldNode(meld, "river");
    group.classList.add("settle-meld");
    nodes.push(group);
  }
  return h("div", { class: "settle-hand" }, ...nodes);
}

function settlePointsText(win: SettlementWin): string {
  const p = win.points;
  if (!p) return "";
  return `${p.total}${t("common.ptsUnit")}`;
}

function doraSlotsPanel(win: SettlementWin): HTMLElement {
  const buildSlots = (label: string, indicators: string[]): HTMLElement => {
    const tiles: HTMLElement[] = [];
    for (let i = 0; i < 5; i += 1) {
      const tile = indicators[i];
      tiles.push(
        tile
          ? tileEl(tile, { size: "river", title: tileLabel(tile) })
          : tileEl("", { size: "river", back: true }),
      );
    }
    return h(
      "div",
      { class: "settle-dora-slot-row" },
      h("span", { class: "settle-dora-slot-label", text: label }),
      h("div", { class: "settle-dora-slot-tiles" }, ...tiles),
    );
  };

  return h(
    "div",
    { class: "settle-dora-slots" },
    buildSlots(t("settle.dora"), win.dora_indicators ?? []),
    buildSlots(t("settle.ura"), win.ura_indicators ?? []),
  );
}

function settleWinTopBanner(state: GameState, settlement: Settlement, win: SettlementWin): HTMLElement {
  const winner = state.seats[win.actor];
  const target = state.seats[win.target];
  const wind = windShort((win.actor - settlement.oya + 4) % 4);
  return h(
    "div",
    { class: "settle-top-banner" },
    h(
      "header",
      { class: "settle-win-head" },
      h("span", { class: `settle-wind wind-${wind}`, text: wind }),
      h("b", { class: "settle-name", text: seatNameLabel(winner?.label ?? `P${win.actor}`) }),
      h("span", {
        class: "settle-method",
        text: win.is_tsumo
          ? t("settle.tsumo")
          : t("settle.ronFrom", { name: seatNameLabel(target?.label ?? `P${win.target}`) }),
      }),
    ),
    h(
      "div",
      { class: "settle-top-main" },
      h("div", { class: "settle-top-hand" }, settleHand(win)),
      doraSlotsPanel(win),
    ),
  );
}

let lastAnimatedSettlementId = "";

function rollScoreNumber(el: HTMLElement, fromVal: number, toVal: number, delayMs: number, durationMs = 1250): void {
  if (fromVal === toVal || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
    el.textContent = formatScore(toVal);
    return;
  }
  el.textContent = formatScore(fromVal);
  let finished = false;
  const finish = (): void => {
    if (finished) return;
    finished = true;
    if (el.isConnected) el.textContent = formatScore(toVal);
  };
  window.setTimeout(() => {
    if (!el.isConnected) {
      finished = true;
      return;
    }
    let start: number | null = null;
    const tick = (now: number): void => {
      if (finished || !el.isConnected) return;
      if (start === null) start = now;
      const t = Math.max(0, Math.min(1, (now - start) / durationMs));
      const eased = 1 - Math.pow(1 - t, 3);
      const current = Math.round((fromVal + (toVal - fromVal) * eased) / 100) * 100;
      el.textContent = formatScore(t >= 1 ? toVal : current);
      if (t < 1) requestAnimationFrame(tick);
      else finished = true;
    };
    requestAnimationFrame(tick);
  }, delayMs);
  // Guarantee convergence to `toVal` even if rAF is throttled in a background tab.
  window.setTimeout(finish, delayMs + durationMs + 160);
}

function settleWinSpecs(
  win: SettlementWin,
  seq: boolean,
  baseDelayMs = 0,
): { el: HTMLElement; scoreDelayMs: number; totalEndMs: number } {
  const yaku = win.yaku ?? [];
  const fuDetails = (win.fu_details ?? []).slice().sort((a, b) => b.fu - a.fu);
  const yakuStart = baseDelayMs + 260;
  const yakuStep = 340;
  const afterYakuMs = yakuStart + yaku.length * yakuStep + (yaku.length ? 900 : 0) + 180;
  const fuStep = 300;
  const afterFuMs = afterYakuMs + fuDetails.length * fuStep + (fuDetails.length ? 900 : 0) + 190;

  const yakuTable = yaku.length
    ? h(
        "table",
        { class: "settle-spec-table" },
        h(
          "tbody",
          {},
          ...yaku.map((entry, idx) =>
            h(
              "tr",
              {
                class: `${entry.han >= 13 ? "yakuman" : ""}${seq ? " settle-seq-row" : ""}`.trim(),
                style: seq ? { ["--seq-delay" as string]: `${yakuStart + idx * yakuStep}ms` } : undefined,
              },
              h("td", { class: "settle-spec-name", text: yakuLabel(entry.name) }),
              h("td", {
                class: "settle-spec-val",
                text:
                  entry.han >= 13 && entry.han % 13 === 0
                    ? entry.han === 13
                      ? t("settle.yakumanSingle")
                      : t("settle.yakumanCount", { n: entry.han / 13 })
                    : `${entry.han}${t("common.hanUnit")}`,
              }),
            ),
          ),
        ),
      )
    : win.error
      ? h("p", { class: "hint", text: t("settle.parseFail") })
      : null;

  const fuTable = fuDetails.length
    ? h(
        "table",
        { class: "settle-spec-table fu-table" },
        h(
          "tbody",
          {},
          ...fuDetails.map((entry, idx) =>
            h(
              "tr",
              {
                class: seq ? "settle-seq-row" : "",
                style: seq ? { ["--seq-delay" as string]: `${afterYakuMs + idx * fuStep}ms` } : undefined,
              },
              h("td", { class: "settle-spec-name", text: fuLabel(entry.name) }),
              h("td", { class: "settle-spec-val", text: `${entry.fu}${t("common.fuUnit")}` }),
            ),
          ),
        ),
      )
    : null;

  const totalParts: string[] = [];
  if (win.han !== null) totalParts.push(`${win.han}${t("common.hanUnit")}`);
  if (win.fu) totalParts.push(`${win.fu}${t("common.fuUnit")}`);

  const el = h(
    "section",
    { class: "settle-win" },
    h(
      "div",
      { class: "settle-win-spec-wrap" },
      yakuTable ? h("div", { class: "settle-spec-box" }, h("div", { class: "settle-spec-label", text: t("settle.yaku") }), yakuTable) : null,
      fuTable ? h("div", { class: "settle-spec-box" }, h("div", { class: "settle-spec-label", text: t("settle.fu") }), fuTable) : null,
    ),
    h(
      "div",
      {
        class: `settle-total settle-total-literary${seq ? " settle-seq-total" : ""}`,
        style: seq ? { ["--seq-delay" as string]: `${afterFuMs}ms` } : undefined,
      },
      h("span", { class: "settle-han", text: totalParts.join(" · ") || "—" }),
      win.level_cn ? h("span", { class: "settle-level", text: levelLabel(win.level_cn) }) : null,
      h("b", { class: "settle-points", text: settlePointsText(win) }),
    ),
  );
  const scoreDelayMs = baseDelayMs === 0 ? Math.min(afterFuMs + 240, 2600) : afterFuMs + 280;
  return { el, scoreDelayMs, totalEndMs: scoreDelayMs + 1300 };
}

interface TransferSpec {
  d: string;
  lx: number;
  ly: number;
  amount: number;
  kind: string;
}

/** Coordinates in a 580x276 diagram matching the 4 cross cards (rel 0=bottom,1=right,2=top,3=left). */
function transferEdgeGeometry(
  fromRel: number,
  toRel: number,
  amount: number,
  kind: string,
  hasBothOpposite: boolean,
): TransferSpec {
  type CurveDef = { x1: number; y1: number; cx: number; cy: number; x2: number; y2: number; t?: number };
  const key = `${fromRel}->${toRel}`;
  const table: Record<string, CurveDef> = {
    "3->0": { x1: 112, y1: 172, cx: 146, cy: 218, x2: 210, y2: 230 },
    "0->3": { x1: 210, y1: 236, cx: 142, cy: 224, x2: 104, y2: 172 },
    "1->0": { x1: 468, y1: 172, cx: 434, cy: 218, x2: 370, y2: 230 },
    "0->1": { x1: 370, y1: 236, cx: 438, cy: 224, x2: 476, y2: 172 },
    "3->2": { x1: 112, y1: 104, cx: 146, cy: 58, x2: 210, y2: 46 },
    "2->3": { x1: 210, y1: 40, cx: 142, cy: 52, x2: 104, y2: 104 },
    "1->2": { x1: 468, y1: 104, cx: 434, cy: 58, x2: 370, y2: 46 },
    "2->1": { x1: 370, y1: 40, cx: 438, cy: 52, x2: 476, y2: 104 },
    "2->0": hasBothOpposite
      ? { x1: 274, y1: 71, cx: 242, cy: 138, x2: 274, y2: 205, t: 0.42 }
      : { x1: 290, y1: 71, cx: 290, cy: 138, x2: 290, y2: 205 },
    "0->2": hasBothOpposite
      ? { x1: 306, y1: 205, cx: 338, cy: 138, x2: 306, y2: 71, t: 0.58 }
      : { x1: 290, y1: 205, cx: 290, cy: 138, x2: 290, y2: 71 },
    "3->1": hasBothOpposite
      ? { x1: 164, y1: 126, cx: 290, cy: 96, x2: 416, y2: 126, t: 0.62 }
      : { x1: 164, y1: 138, cx: 290, cy: 138, x2: 416, y2: 138 },
    "1->3": hasBothOpposite
      ? { x1: 416, y1: 150, cx: 290, cy: 180, x2: 164, y2: 150, t: 0.38 }
      : { x1: 416, y1: 138, cx: 290, cy: 138, x2: 164, y2: 138 },
  };
  const c = table[key] ?? { x1: 290, y1: 138, cx: 290, cy: 138, x2: 290, y2: 138 };
  const t = c.t ?? 0.5;
  const mt = 1 - t;
  const lx = mt * mt * c.x1 + 2 * mt * t * c.cx + t * t * c.x2;
  const ly = mt * mt * c.y1 + 2 * mt * t * c.cy + t * t * c.y2;
  return {
    d: `M ${c.x1} ${c.y1} Q ${c.cx} ${c.cy} ${c.x2} ${c.y2}`,
    lx,
    ly,
    amount,
    kind,
  };
}

function settleScores(
  state: GameState,
  settlement: Settlement,
  scoreDelayMs = 200,
  seq = false,
  singleWin?: SettlementWin,
  runningBefore?: number[],
): HTMLElement {
  const viewer = state.board.viewer;
  const before = runningBefore ?? settlement.scores_before ?? [];
  const after = singleWin
    ? before.map((val, pid) => val + (singleWin.deltas?.[pid] ?? 0))
    : (settlement.scores_after ?? []);
  const riichiDeposits = singleWin ? [0, 0, 0, 0] : (settlement.riichi_deposits ?? [0, 0, 0, 0]);
  const winners = new Set(singleWin ? [singleWin.actor] : (settlement.wins ?? []).map((win) => win.actor));
  const rawTransfers = (settlement.transfers ?? []).filter(
    (entry) => entry.amount > 0 && (!singleWin || entry.to === singleWin.actor),
  );

  const grouped = new Map<string, { from: number; to: number; amount: number; kind: string }>();
  for (const t of rawTransfers) {
    const k = `${t.from}->${t.to}`;
    const prev = grouped.get(k);
    if (prev) prev.amount += t.amount;
    else grouped.set(k, { ...t });
  }
  const transfers = [...grouped.values()];

  const relOf = (actor: number): number => (actor - viewer + 4) % 4;
  const hasVert = transfers.some((t) => {
    const a = relOf(t.from);
    const b = relOf(t.to);
    return (a === 0 && b === 2) || (a === 2 && b === 0);
  });
  const hasHoriz = transfers.some((t) => {
    const a = relOf(t.from);
    const b = relOf(t.to);
    return (a === 1 && b === 3) || (a === 3 && b === 1);
  });
  const hasBothOpposite = hasVert && hasHoriz;

  const edges = transfers.map((t) =>
    transferEdgeGeometry(relOf(t.from), relOf(t.to), t.amount, t.kind, hasBothOpposite),
  );

  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.setAttribute("class", "settle-arrows");
  svg.setAttribute("viewBox", "0 0 580 276");
  svg.setAttribute("aria-hidden", "true");

  const defs = document.createElementNS(svgNs, "defs");
  const marker = document.createElementNS(svgNs, "marker");
  marker.setAttribute("markerWidth", "9");
  marker.setAttribute("markerHeight", "9");
  marker.setAttribute("refX", "7.5");
  marker.setAttribute("refY", "4.5");
  marker.setAttribute("orient", "auto");
  const arrowPoly = document.createElementNS(svgNs, "path");
  arrowPoly.setAttribute("d", "M 0 1 L 8 4.5 L 0 8 L 2 4.5 Z");
  arrowPoly.setAttribute("fill", "#f4c259");
  arrowPoly.setAttribute("class", "settle-marker-head");
  const markerId = singleWin ? `settle-arrowhead-${singleWin.actor}` : "settle-arrowhead";
  marker.setAttribute("id", markerId);
  marker.appendChild(arrowPoly);
  defs.appendChild(marker);
  svg.appendChild(defs);

  for (const edge of edges) {
    const path = document.createElementNS(svgNs, "path");
    path.setAttribute("d", edge.d);
    path.setAttribute("pathLength", "1");
    path.setAttribute("class", `settle-arrow-path kind-${edge.kind}`);
    path.setAttribute("marker-end", `url(#${markerId})`);
    svg.appendChild(path);

    const text = formatScore(edge.amount);
    const pillW = Math.max(46, text.length * 8 + 16);
    const rect = document.createElementNS(svgNs, "rect");
    rect.setAttribute("x", String(edge.lx - pillW / 2));
    rect.setAttribute("y", String(edge.ly - 11));
    rect.setAttribute("width", String(pillW));
    rect.setAttribute("height", "22");
    rect.setAttribute("rx", "11");
    rect.setAttribute("class", "settle-arrow-pill");
    svg.appendChild(rect);

    const label = document.createElementNS(svgNs, "text");
    label.setAttribute("x", String(edge.lx));
    label.setAttribute("y", String(edge.ly + 4));
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("class", "settle-arrow-text");
    label.textContent = text;
    svg.appendChild(label);
  }

  const pot = settlement.pot_collected;
  const showPot = Boolean(pot && pot.amount > 0 && (!singleWin || pot.actor === singleWin.actor));
  const potBadge =
    showPot && pot
      ? h(
          "div",
          { class: `settle-pot pos-${relOf(pot.actor)}` },
          h("span", { class: "settle-pot-label", text: t("settle.potLabel") }),
          h("b", { text: `+${formatScore(pot.amount)}` }),
        )
      : null;

  const cards = [0, 1, 2, 3].map((rel) => {
    const actor = (viewer + rel) % 4;
    const delta = (after[actor] ?? 0) - (before[actor] ?? 0);
    const dir = delta > 0 ? "up" : delta < 0 ? "down" : "flat";
    const wind = windShort((actor - settlement.oya + 4) % 4);
    const deposit = riichiDeposits[actor] ?? 0;

    const scoreNumEl = h("b", { text: formatScore(seq && delta !== 0 ? (before[actor] ?? 0) : (after[actor] ?? 0)) });
    if (seq && delta !== 0) {
      rollScoreNumber(scoreNumEl, before[actor] ?? 0, after[actor] ?? 0, scoreDelayMs, 1250);
    }

    return h(
      "div",
      { class: `settle-card pos-${rel} ${dir}${winners.has(actor) ? " winner" : ""}` },
      h(
        "div",
        { class: "settle-card-score" },
        scoreNumEl,
        h("span", { text: t("common.ptsUnit") }),
      ),
      h(
        "div",
        { class: "settle-card-meta" },
        h("span", { class: `settle-wind wind-${wind}`, text: wind }),
        h("span", { class: "settle-name", text: seatNameLabel(state.seats[actor]?.label ?? `P${actor}`) }),
        h("span", { class: "settle-card-delta", text: delta === 0 ? "±0" : scoreDelta(delta) }),
      ),
      deposit > 0 ? h("span", { class: "settle-card-riichi", text: t("settle.riichiDeposit") }) : null,
    );
  });

  return h(
    "div",
    {
      class: `settle-graph${seq ? " seq-active" : ""}`,
      style: seq ? { ["--seq-delay" as string]: `${scoreDelayMs}ms` } : undefined,
    },
    svg,
    potBadge,
    ...cards,
    edges.length === 0 && !potBadge
      ? h("div", { class: "settle-no-transfer", text: t("settle.noTransfer") })
      : null,
  );
}

export interface SettlementModalOptions {
  onAck?: () => void;
  onClose?: () => void;
  ackLabel?: string;
  hint?: string;
  replay?: boolean;
}

function settleRyukyokuHands(state: GameState, settlement: Settlement): HTMLElement | null {
  const revealed: RyukyokuHand[] = settlement.ryukyoku_hands ?? [];
  if (revealed.length === 0) return null;
  return h(
    "div",
    { class: "settle-ryukyoku-list" },
    ...revealed.map((entry) => {
      const seat = state.seats[entry.player_id];
      const wind = windShort((entry.player_id - settlement.oya + 4) % 4);
      const sorted = [...(entry.closed ?? [])].sort((a, b) => (TILE_IDS[a] ?? 99) - (TILE_IDS[b] ?? 99));
      const tag = entry.reason === "kyuushu" ? t("settle.kyuushu") : t("settle.tenpai");
      return h(
        "div",
        { class: "settle-ryukyoku-row" },
        h(
          "div",
          { class: "settle-win-head" },
          h("span", { class: `settle-wind wind-${wind}`, text: wind }),
          h("b", { class: "settle-name", text: seatNameLabel(seat?.label ?? `P${entry.player_id}`) }),
          h("span", { class: "badge call-note", text: tag }),
        ),
        h(
          "div",
          { class: "settle-hand" },
          ...sorted.map((name) => tileEl(name, { size: "river", title: tileLabel(name) })),
          ...(entry.melds ?? []).map((meld) => {
            const g = buildMeldNode(meld, "river");
            g.classList.add("settle-meld");
            return g;
          }),
        ),
      );
    }),
  );
}

export function settlementModal(
  state: GameState,
  onAckOrOpts?: (() => void) | SettlementModalOptions,
): HTMLElement | null {
  const opts: SettlementModalOptions =
    typeof onAckOrOpts === "function" ? { onAck: onAckOrOpts } : (onAckOrOpts ?? {});
  const onAck = opts.onAck;
  const onClose = opts.onClose;
  const settlement = state.settlement;
  if (!settlement) return null;
  const round = roundShort(settlement.bakaze, ((settlement.kyoku - 1) % 4) + 1);
  const isHora = settlement.kind === "hora" && (settlement.wins?.length ?? 0) > 0;
  const kindText = !isHora
    ? t("settle.kindDraw")
    : settlement.wins.length > 1
      ? t("settle.multiWin", { n: settlement.wins.length })
      : settlement.wins[0].is_tsumo
        ? t("settle.tsumo")
        : t("settle.kindRon");
  const anyDelta = (settlement.deltas ?? []).some((value) => value !== 0);

  const animKey = `${state.session_id}:${settlement.id}`;
  const seq = !opts.replay && state.speed !== "instant" && animKey !== lastAnimatedSettlementId;
  if (seq) lastAnimatedSettlementId = animKey;

  return h(
    "div",
    {
      class: `overlay settlement-overlay${opts.replay ? " replay-overlay" : ""}${seq ? " modal-enter" : ""}`,
      on: onClose
        ? {
            click: (event) => {
              if (event.target === event.currentTarget) onClose();
            },
          }
        : undefined,
    },
    h(
      "div",
      { class: "modal settlement-modal" },
      h(
        "header",
        { class: "settle-head" },
        h(
          "div",
          { class: "settle-title" },
          h("span", { class: "settle-round", text: round }),
          h("span", {
            class: "settle-meta",
            text: `${t("settle.honba", { n: settlement.honba })}${settlement.kyotaku ? ` · ${t("settle.kyotaku", { n: settlement.kyotaku })}` : ""}`,
          }),
        ),
        h(
          "div",
          { class: "row" },
          h("b", { class: `settle-kind ${isHora ? "hora" : "ryukyoku"}`, text: kindText }),
          onClose
            ? h("button", {
                class: "icon-btn",
                text: "×",
                title: t("settle.hideTip"),
                on: { click: onClose },
              })
            : null,
        ),
      ),
      h(
        "div",
        { class: "modal-body settle-body" },
        isHora
          ? settlement.wins.length === 1
            ? (() => {
                const spec = settleWinSpecs(settlement.wins[0], seq);
                return h(
                  "div",
                  {},
                  settleWinTopBanner(state, settlement, settlement.wins[0]),
                  h(
                    "div",
                    { class: "settle-split" },
                    h("div", { class: "settle-split-left" }, spec.el),
                    h(
                      "div",
                      { class: "settle-split-right" },
                      h("div", { class: "settle-section-title", text: t("settle.scoreChanges") }),
                      settleScores(state, settlement, spec.scoreDelayMs, seq),
                    ),
                  ),
                );
              })()
            : (() => {
                let cursorMs = 0;
                let runningScores = [...(settlement.scores_before ?? [25000, 25000, 25000, 25000])];
                const winCards = settlement.wins.map((win) => {
                  const spec = settleWinSpecs(win, seq, cursorMs);
                  const beforeSnap = [...runningScores];
                  runningScores = beforeSnap.map((val, pid) => val + (win.deltas?.[pid] ?? 0));
                  const scoresEl = settleScores(state, settlement, spec.scoreDelayMs, seq, win, beforeSnap);
                  cursorMs = spec.totalEndMs + 260;
                  return h(
                    "div",
                    { class: "settle-multi-win-card" },
                    settleWinTopBanner(state, settlement, win),
                    h(
                      "div",
                      { class: "settle-split" },
                      h("div", { class: "settle-split-left" }, spec.el),
                      h(
                        "div",
                        { class: "settle-split-right" },
                        h("div", { class: "settle-section-title", text: t("settle.scoreChanges") }),
                        scoresEl,
                      ),
                    ),
                  );
                });
                return h("div", { class: "settle-multi-wins" }, ...winCards);
              })()
          : h(
              "div",
              {},
              h(
                "div",
                { class: "settle-draw" },
                h("b", { text: settlement.ryukyoku_reason === "kyuushu" ? t("settle.kyuushuTitle") : t("settle.exhaustiveTitle") }),
                h("span", {
                  class: "muted",
                  text:
                    settlement.ryukyoku_reason === "kyuushu"
                      ? t("settle.kyuushuSub")
                      : anyDelta
                        ? t("settle.notenSub")
                        : t("settle.noDeltaSub"),
                }),
              ),
              settleRyukyokuHands(state, settlement),
              h("div", { class: "settle-section-title", text: t("settle.scoreChanges") }),
              settleScores(state, settlement),
            ),
      ),
      h(
        "footer",
        { class: "settle-foot" },
        h("span", {
          class: "muted",
          text: opts.hint ?? (state.board.ended ? t("settle.hintEnded") : t("settle.hintNext")),
        }),
        h(
          "button",
          {
            class: "btn primary big settle-ok",
            attrs: { type: "button", disabled: ui.busy && !onAck },
            on: { click: () => (onAck ? onAck() : void acknowledgeSettlement()) },
          },
          h("span", { text: ui.busy && !onAck ? t("settle.confirming") : (opts.ackLabel ?? t("settle.ok")) }),
          !onAck && ui.keyboardEnabled
            ? h("kbd", { class: "settle-ok-kbd", text: "Enter" })
            : null,
        ),
      ),
    ),
  );
}
