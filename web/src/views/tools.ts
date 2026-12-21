/** Welcome-hub calculation workbench: Tenpai / Shanten (13 & 14 tiles) and Score estimator. */

import { closeOverlayAnimated, cornerHelpBtn, pageHeader } from "../components/shell";
import { formatScore, h } from "../dom";
import { Calculator, lucideEl, trashIconSvg, X } from "../icons";
import { exitToWelcome, openGuide, runScoreTool, runTenpaiTool, schedule, setToolTab, ui } from "../store";
import { tileEl, TILE_CN } from "../tiles";
import type { ScoreToolResult, ToolMeld } from "../types";
import { buildMeldNode } from "./table";

const PALETTE_GROUPS: { id: "m" | "p" | "s" | "z"; label: string; tiles: string[] }[] = [
  { id: "m", label: "萬子", tiles: ["1m", "2m", "3m", "4m", "5mr", "5m", "6m", "7m", "8m", "9m"] },
  { id: "p", label: "筒子", tiles: ["1p", "2p", "3p", "4p", "5pr", "5p", "6p", "7p", "8p", "9p"] },
  { id: "s", label: "索子", tiles: ["1s", "2s", "3s", "4s", "5sr", "5s", "6s", "7s", "8s", "9s"] },
  { id: "z", label: "字牌", tiles: ["E", "S", "W", "N", "P", "F", "C"] },
];

const TILE_ORDER = new Map<string, number>();
[
  "1m", "2m", "3m", "4m", "5mr", "5m", "6m", "7m", "8m", "9m",
  "1p", "2p", "3p", "4p", "5pr", "5p", "6p", "7p", "8p", "9p",
  "1s", "2s", "3s", "4s", "5sr", "5s", "6s", "7s", "8s", "9s",
  "E", "S", "W", "N", "P", "F", "C",
].forEach((t, idx) => TILE_ORDER.set(t, idx));

function sortTiles(list: string[]): string[] {
  return [...list].sort((a, b) => (TILE_ORDER.get(a) ?? 99) - (TILE_ORDER.get(b) ?? 99));
}

function baseTile(tile: string): string {
  return tile.endsWith("r") ? tile.slice(0, -1) : tile;
}

type TargetSlot = "hand" | "meld" | "dora" | "ura";

interface ToolWorkbenchDraft {
  target: TargetSlot;
  meldKind: ToolMeld["type"];
  tenpaiTiles: string[];
  tenpaiMelds: ToolMeld[];
  scoreClosed: string[];
  scoreWinTile: string | null;
  scoreMelds: ToolMeld[];
  scoreDora: string[];
  scoreUra: string[];
  isTsumo: boolean;
  isRiichi: boolean;
  isDaburu: boolean;
  isIppatsu: boolean;
  isRinshan: boolean;
  isChankan: boolean;
  isHaitei: boolean;
  isHoutei: boolean;
  isTenhou: boolean;
  isChiihou: boolean;
  playerWind: "E" | "S" | "W" | "N";
  roundWind: "E" | "S" | "W" | "N";
  honba: number;
  kyotaku: number;
}

const draft: ToolWorkbenchDraft = {
  target: "hand",
  meldKind: "pon",
  tenpaiTiles: [],
  tenpaiMelds: [],
  scoreClosed: [],
  scoreWinTile: null,
  scoreMelds: [],
  scoreDora: [],
  scoreUra: [],
  isTsumo: false,
  isRiichi: false,
  isDaburu: false,
  isIppatsu: false,
  isRinshan: false,
  isChankan: false,
  isHaitei: false,
  isHoutei: false,
  isTenhou: false,
  isChiihou: false,
  playerWind: "E",
  roundWind: "E",
  honba: 0,
  kyotaku: 0,
};

function resetScoreOptions(): void {
  draft.isTsumo = false;
  draft.isRiichi = false;
  draft.isDaburu = false;
  draft.isIppatsu = false;
  draft.isRinshan = false;
  draft.isChankan = false;
  draft.isHaitei = false;
  draft.isHoutei = false;
  draft.isTenhou = false;
  draft.isChiihou = false;
  draft.playerWind = "E";
  draft.roundWind = "E";
  draft.honba = 0;
  draft.kyotaku = 0;
}

function sanitizeScoreFlags(): void {
  const hasOpenMeld = draft.scoreMelds.some((m) => m.type !== "ankan");
  const hasAnyMeld = draft.scoreMelds.length > 0;
  const hasKan = draft.scoreMelds.some((m) => m.type === "minkan" || m.type === "ankan");

  if (hasOpenMeld) {
    draft.isRiichi = false;
    draft.isDaburu = false;
  }
  if (hasAnyMeld) {
    draft.isTenhou = false;
    draft.isChiihou = false;
  }
  if (!hasKan) {
    draft.isRinshan = false;
  }
  if (draft.isTsumo) {
    draft.isChankan = false;
    draft.isHoutei = false;
  } else {
    draft.isRinshan = false;
    draft.isHaitei = false;
    draft.isTenhou = false;
    draft.isChiihou = false;
  }
  if (draft.isRinshan) {
    draft.isHaitei = false;
    draft.isIppatsu = false;
  }
  if (!draft.isRiichi && !draft.isDaburu) {
    draft.isIppatsu = false;
  }
  if (draft.playerWind !== "E") {
    draft.isTenhou = false;
  } else {
    draft.isChiihou = false;
  }
  if (draft.isTenhou || draft.isChiihou) {
    draft.isRiichi = false;
    draft.isDaburu = false;
    draft.isIppatsu = false;
    draft.isHaitei = false;
  }
}

function allUsedTiles(tab: "tenpai" | "score"): string[] {
  if (tab === "tenpai") {
    return [...draft.tenpaiTiles, ...draft.tenpaiMelds.flatMap((m) => m.tiles)];
  }
  return [
    ...draft.scoreClosed,
    ...(draft.scoreWinTile ? [draft.scoreWinTile] : []),
    ...draft.scoreMelds.flatMap((m) => m.tiles),
    ...draft.scoreDora,
    ...draft.scoreUra,
  ];
}

function effectiveHandCount(tab: "tenpai" | "score"): number {
  if (tab === "tenpai") {
    return draft.tenpaiTiles.length + draft.tenpaiMelds.length * 3;
  }
  return draft.scoreClosed.length + (draft.scoreWinTile ? 1 : 0) + draft.scoreMelds.length * 3;
}

function canAddSingleTile(tab: "tenpai" | "score", tile: string): boolean {
  if (draft.target === "hand" && effectiveHandCount(tab) >= 14) return false;
  const used = allUsedTiles(tab);
  const b = baseTile(tile);
  if (used.filter((t) => baseTile(t) === b).length >= 4) return false;
  if (tile.endsWith("r") && used.includes(tile)) return false;
  return true;
}

function buildMeldTiles(kind: ToolMeld["type"], tile: string): string[] {
  const b = baseTile(tile);
  if (kind === "chi") {
    const suit = b[1];
    const n = Number(b[0]);
    return [tile, `${n + 1}${suit}`, `${n + 2}${suit}`];
  }
  if (kind === "pon") {
    return [tile, b, b];
  }
  return tile.endsWith("r") ? [tile, b, b, b] : [b, b, b, b];
}

function hasMeldRoom(tab: "tenpai" | "score"): boolean {
  const melds = tab === "tenpai" ? draft.tenpaiMelds : draft.scoreMelds;
  if (melds.length >= 4) return false;
  return effectiveHandCount(tab) + 3 <= 14;
}

function canAddMeld(tab: "tenpai" | "score", tile: string): boolean {
  if (!hasMeldRoom(tab)) return false;
  const candidate = buildMeldTiles(draft.meldKind, tile);
  const combined = [...allUsedTiles(tab), ...candidate];
  const counts = new Map<string, number>();
  for (const t of combined) {
    const b = baseTile(t);
    const next = (counts.get(b) ?? 0) + 1;
    if (next > 4) return false;
    counts.set(b, next);
  }
  for (const r of ["5mr", "5pr", "5sr"]) {
    if (combined.filter((t) => t === r).length > 1) return false;
  }
  return true;
}

function addMeldFromTile(tab: "tenpai" | "score", tile: string): void {
  if (!canAddMeld(tab, tile)) return;
  const melds = tab === "tenpai" ? draft.tenpaiMelds : draft.scoreMelds;
  melds.push({ type: draft.meldKind, tiles: buildMeldTiles(draft.meldKind, tile) });
  if (tab === "score") sanitizeScoreFlags();
  schedule();
}

function handlePalettePick(tile: string): void {
  const tab = ui.toolTab;
  if (draft.target === "meld") {
    addMeldFromTile(tab, tile);
    return;
  }
  if (!canAddSingleTile(tab, tile)) return;

  if (tab === "tenpai") {
    const maxStanding = 14 - draft.tenpaiMelds.length * 3;
    if (draft.tenpaiTiles.length >= maxStanding) return;
    draft.tenpaiTiles = sortTiles([...draft.tenpaiTiles, tile]);
    schedule();
    return;
  }

  if (draft.target === "dora") {
    if (draft.scoreDora.length < 5) draft.scoreDora.push(tile);
    schedule();
    return;
  }
  if (draft.target === "ura") {
    if (draft.scoreUra.length < 5) draft.scoreUra.push(tile);
    schedule();
    return;
  }

  const maxStanding = 14 - draft.scoreMelds.length * 3;
  const currentTotal = draft.scoreClosed.length + (draft.scoreWinTile ? 1 : 0);
  if (currentTotal >= maxStanding) return;
  if (draft.scoreWinTile !== null) {
    draft.scoreClosed = sortTiles([...draft.scoreClosed, draft.scoreWinTile]);
  }
  draft.scoreWinTile = tile;
  schedule();
}

function meldDisplayNode(meld: ToolMeld, onRemove: () => void): HTMLElement {
  const node = buildMeldNode(
    {
      type: meld.type === "minkan" ? "daiminkan" : meld.type,
      tiles: meld.tiles,
      called: meld.tiles[0] ?? null,
      from_rel: 3,
    },
    "hand",
  );
  node.classList.add("tool-meld-clickable");
  node.title = "点击移除此副露";
  node.addEventListener("click", onRemove);
  return node;
}

function tilePalette(): HTMLElement {
  const tab = ui.toolTab;
  const targetOptions: { id: TargetSlot; label: string }[] =
    tab === "tenpai"
      ? [
          { id: "hand", label: "手牌" },
          { id: "meld", label: "副露" },
        ]
      : [
          { id: "hand", label: "手牌" },
          { id: "meld", label: "副露" },
          { id: "dora", label: "宝牌指示 (≤5)" },
          { id: "ura", label: "里宝牌指示 (≤5)" },
        ];

  if (!targetOptions.some((o) => o.id === draft.target)) draft.target = "hand";

  const isChiMode = draft.target === "meld" && draft.meldKind === "chi";
  const roomForMeld = draft.target !== "meld" || hasMeldRoom(tab);

  const meldBar =
    draft.target === "meld"
      ? h(
          "div",
          { class: "row tool-meld-bar" },
          h("span", { class: "muted", text: "类型：" }),
          ...(
            [
              { type: "pon", label: "碰" },
              { type: "chi", label: "吃" },
              { type: "minkan", label: "明杠" },
              { type: "ankan", label: "暗杠" },
            ] as const
          ).map((m) =>
            h("button", {
              class: `chip-btn${draft.meldKind === m.type ? " on" : ""}`,
              text: m.label,
              on: {
                click: () => {
                  draft.meldKind = m.type;
                  schedule();
                },
              },
            }),
          ),
          !roomForMeld
            ? h("span", { class: "hint", text: "当前手牌剩余空位不足 3 张，请先移除部分手牌再添加副露" })
            : null,
        )
      : null;

  const visibleGroups = isChiMode
    ? PALETTE_GROUPS.filter((g) => g.id !== "z")
    : PALETTE_GROUPS;

  return h(
    "div",
    { class: "tool-palette-card" },
    h(
      "div",
      { class: "row tool-targets" },
      ...targetOptions.map((opt) =>
        h("button", {
          class: `chip-btn${draft.target === opt.id ? " on" : ""}`,
          text: opt.label,
          on: {
            click: () => {
              draft.target = opt.id;
              schedule();
            },
          },
        }),
      ),
    ),
    meldBar,
    h(
      "div",
      { class: "tool-palette-rows" },
      ...visibleGroups.map((group) => {
        const tiles = isChiMode
          ? group.tiles.filter((t) => {
              const n = Number(baseTile(t)[0]);
              return n >= 1 && n <= 7;
            })
          : group.tiles;
        return h(
          "div",
          { class: "palette-row" },
          h("span", { class: "palette-label", text: group.label }),
          h(
            "div",
            { class: "palette-tiles" },
            ...tiles.map((tile) => {
              const disabled =
                draft.target === "meld" ? !canAddMeld(tab, tile) : !canAddSingleTile(tab, tile);
              return h(
                "button",
                {
                  class: `palette-tile-btn${disabled ? " maxed" : ""}`,
                  attrs: { disabled, type: "button" },
                  title: disabled ? "已达上限或手牌空间不足" : `点击添加 ${TILE_CN[tile] ?? tile}`,
                  on: { click: () => handlePalettePick(tile) },
                },
                tileEl(tile, { size: "hand" }),
              );
            }),
          ),
        );
      }),
    ),
  );
}

function clearIconBtn(title: string, onClick: () => void, disabled = false): HTMLElement {
  const btn = h("button", {
    class: "sq-btn tiny",
    title,
    attrs: { "aria-label": title, type: "button", disabled },
    on: { click: onClick },
  });
  btn.innerHTML = trashIconSvg(15);
  return btn;
}

let scoreModalOpen = false;
let lastScoreResultRef: ScoreToolResult | null = null;

function buildDoraSlotsRow(label: string, indicators: string[]): HTMLElement {
  const slots: HTMLElement[] = [];
  for (let i = 0; i < 5; i += 1) {
    const t = indicators[i];
    slots.push(t ? tileEl(t, { size: "mini", title: TILE_CN[t] ?? t }) : tileEl("", { size: "mini", back: true }));
  }
  return h(
    "div",
    { class: "settle-dora-slot-row" },
    h("span", { class: "settle-dora-slot-label", text: label }),
    h("div", { class: "settle-dora-slot-tiles" }, ...slots),
  );
}

function scoreResultModal(res: ScoreToolResult): HTMLElement {
  let overlay!: HTMLElement;
  const dismiss = (): void =>
    closeOverlayAnimated(overlay, () => {
      scoreModalOpen = false;
      schedule();
    });

  const paymentLine = res.points
    ? res.is_tsumo
      ? res.is_dealer
        ? `亲家自摸：三家各付 ${formatScore(res.points.main + res.points.main_bonus)} 点`
        : `子家自摸：亲家付 ${formatScore(res.points.main + res.points.main_bonus)} / 闲家各付 ${formatScore(res.points.additional + res.points.additional_bonus)} 点`
      : `${res.is_dealer ? "亲家" : "子家"}荣和：放铳家支付 ${formatScore(res.points.main + res.points.main_bonus)} 点`
    : "";

  const closedTiles = res.closed ?? [];
  const handBanner = h(
    "div",
    { class: "settle-top-banner" },
    h(
      "div",
      { class: "settle-top-main" },
      h(
        "div",
        { class: "settle-top-hand" },
        h(
          "div",
          { class: "ui-best-win-hand" },
          h("div", { class: "ui-best-win-closed" }, ...closedTiles.map((t) => tileEl(t, { size: "hand" }))),
          res.melds?.length
            ? h(
                "div",
                { class: "ui-best-win-melds" },
                ...res.melds.map((m) =>
                  buildMeldNode(
                    {
                      type: m.type === "minkan" ? "daiminkan" : m.type,
                      tiles: m.tiles,
                      called: m.tiles[0] ?? null,
                      from_rel: 3,
                    },
                    "hand",
                  ),
                ),
              )
            : null,
          res.win_tile ? h("div", { class: "ui-best-win-win" }, tileEl(res.win_tile, { size: "hand" })) : null,
        ),
      ),
      h(
        "div",
        { class: "settle-dora-slots" },
        buildDoraSlotsRow("宝牌指示", res.dora_indicators ?? []),
        buildDoraSlotsRow("里宝牌指示", res.ura_indicators ?? []),
      ),
    ),
  );

  const yakuRows = (res.yaku ?? []).map((y) =>
    h(
      "tr",
      { class: y.han >= 13 ? "yakuman" : "" },
      h("td", { text: y.name }),
      h("td", { class: "settle-spec-val", text: `${y.han} 番` }),
    ),
  );

  overlay = h(
    "div",
    {
      class: "overlay modal-enter tool-score-overlay",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) dismiss();
        },
      },
    },
    h(
      "div",
      { class: "modal settlement-modal tool-score-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: `${res.is_dealer ? "亲家" : "子家"} · ${res.is_tsumo ? "自摸" : "荣和"}算点结果` }),
        res.level_cn ? h("span", { class: "ui-badge accent", text: res.level_cn }) : null,
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: "关闭 (Esc)",
            attrs: { type: "button", "aria-label": "关闭" },
            on: { click: dismiss },
          },
          lucideEl(X, 16, 2),
        ),
      ),
      h(
        "div",
        { class: "modal-body" },
        handBanner,
        h(
          "div",
          { class: "settle-spec-box" },
          h("div", { class: "settle-spec-label", text: "役种" }),
          h("table", { class: "settle-spec-table" }, h("tbody", {}, ...yakuRows)),
        ),
        h(
          "div",
          { class: "settle-total-literary tool-score-total-row" },
          h(
            "div",
            { style: { display: "flex", alignItems: "baseline", gap: "12px", flexWrap: "wrap" } },
            h("span", { class: "settle-han", text: `${res.han} 番 ${res.fu} 符` }),
            res.level_cn ? h("span", { class: "ui-badge accent", text: res.level_cn }) : null,
          ),
          res.points
            ? h(
                "div",
                { class: "tool-score-points-col" },
                h("span", { class: "settle-points", text: `${formatScore(res.points.total)} 点` }),
                paymentLine ? h("span", { class: "hint", text: paymentLine }) : null,
              )
            : null,
        ),
      ),
    ),
  );
  return overlay;
}

export function closeToolScoreModal(): void {
  scoreModalOpen = false;
  schedule();
}

export function isToolScoreModalOpen(): boolean {
  return ui.screen === "tools" && ui.toolTab === "score" && scoreModalOpen && Boolean(ui.scoreResult?.valid);
}

// ---------------------------------------------------------------- tenpai tab

function tenpaiWorkspace(): HTMLElement {
  const effectiveCount = draft.tenpaiTiles.length + draft.tenpaiMelds.length * 3;
  const validLen = effectiveCount === 13 || effectiveCount === 14;
  const res = ui.tenpaiResult;

  const resultView = res
    ? h(
        "div",
        { class: "tool-result-card" },
        h(
          "div",
          { class: "tool-result-head" },
          h("span", {
            class: `tool-status-badge${res.is_agari ? " win" : res.is_tenpai ? " tenpai" : ""}`,
            text: res.is_agari ? "已和牌" : res.shanten_label,
          }),
        ),
        res.mode === "13"
          ? res.is_tenpai
            ? res.ukeire.length > 0
              ? h(
                  "div",
                  { class: "tool-ukeire-grid" },
                  ...res.ukeire.map((item) =>
                    h(
                      "div",
                      { class: "ukeire-chip" },
                      tileEl(item.tile, { size: "river" }),
                      h("span", { text: TILE_CN[item.tile] ?? item.tile }),
                    ),
                  ),
                )
              : h("p", { class: "hint", text: "无有效待牌（已在手牌或副露中用尽）。" })
            : null
          : !res.is_agari
            ? h(
                "div",
                { class: "tool-discard-list" },
                ...res.discards.map((opt) =>
                  h(
                    "div",
                    { class: "tool-discard-row best" },
                    h(
                      "div",
                      { class: "discard-tile-col" },
                      h("span", { class: "muted", text: "切" }),
                      tileEl(opt.discard, { size: "river" }),
                    ),
                    h(
                      "div",
                      { class: "discard-meta-col" },
                      h("span", {
                        class: `sev-badge ${opt.shanten === 0 ? "sev-match" : "sev-good"}`,
                        text: opt.shanten_label,
                      }),
                      opt.shanten === 0 && opt.ukeire.length > 0
                        ? h(
                            "div",
                            { class: "discard-waits-strip" },
                            ...opt.ukeire.map((u) =>
                              h(
                                "span",
                                { class: "wait-chip", title: TILE_CN[u.tile] ?? u.tile },
                                tileEl(u.tile, { size: "mini" }),
                                h("em", { text: TILE_CN[u.tile] ?? u.tile }),
                              ),
                            ),
                          )
                        : null,
                    ),
                  ),
                ),
              )
            : null,
      )
    : h("p", { class: "hint", text: "输入 13 张计算听牌或向听数；输入 14 张优先判断是否已和牌，未和牌时输出所有最优切牌。" });

  return h(
    "div",
    { class: "tool-pane" },
    h(
      "div",
      { class: "tool-hand-box" },
      h(
        "div",
        { class: "row tool-hand-head" },
        h("b", { text: `当前手牌（等效 ${effectiveCount} / 13–14 张）` }),
        clearIconBtn(
          "清空手牌",
          () => {
            draft.tenpaiTiles = [];
            draft.tenpaiMelds = [];
            ui.tenpaiResult = null;
            schedule();
          },
          draft.tenpaiTiles.length === 0 && draft.tenpaiMelds.length === 0,
        ),
      ),
      h(
        "div",
        { class: "tool-hand-row" },
        ...draft.tenpaiTiles.map((tile, idx) =>
          h(
            "button",
            {
              class: "tool-hand-btn",
              title: `点击移除 ${TILE_CN[tile] ?? tile}`,
              on: {
                click: () => {
                  draft.tenpaiTiles.splice(idx, 1);
                  schedule();
                },
              },
            },
            tileEl(tile, { size: "hand" }),
          ),
        ),
        draft.tenpaiTiles.length === 0 && draft.tenpaiMelds.length === 0
          ? h("span", { class: "hint tool-hand-empty", text: "从下方点选牌面" })
          : null,
        draft.tenpaiMelds.length > 0
          ? h(
              "div",
              { class: "tool-melds-inline" },
              ...draft.tenpaiMelds.map((meld, idx) =>
                meldDisplayNode(meld, () => {
                  draft.tenpaiMelds.splice(idx, 1);
                  schedule();
                }),
              ),
            )
          : null,
      ),
      h(
        "div",
        { class: "row tool-calc-actions" },
        h(
          "button",
          {
            class: "ui-btn primary tool-score-calc-btn",
            title: ui.toolBusy ? "计算中…" : effectiveCount === 14 ? "分析 14 张最优切牌" : "计算听牌 / 向听数",
            attrs: {
              type: "button",
              "aria-label": effectiveCount === 14 ? "分析 14 张最优切牌" : "计算听牌 / 向听数",
              disabled: ui.toolBusy || !validLen,
            },
            on: {
              click: () =>
                void runTenpaiTool({
                  tiles: draft.tenpaiTiles,
                  melds: draft.tenpaiMelds,
                }),
            },
          },
          lucideEl(Calculator, 22, 2),
        ),
        !validLen
          ? h("span", { class: "hint", text: `请凑足 13 张或 14 张（当前 ${effectiveCount} 张）` })
          : null,
      ),
    ),
    ui.toolError ? h("div", { class: "ui-alert", text: ui.toolError }) : null,
    resultView,
    tilePalette(),
  );
}

// ----------------------------------------------------------------- score tab

function scoreWorkspace(): HTMLElement {
  sanitizeScoreFlags();
  const meldTilesCount = draft.scoreMelds.length * 3;
  const standingTotal = draft.scoreClosed.length + (draft.scoreWinTile ? 1 : 0);
  const effectiveTotal = standingTotal + meldTilesCount;
  const ready14 = effectiveTotal === 14 && draft.scoreWinTile !== null;
  const hasOpenMeld = draft.scoreMelds.some((m) => m.type !== "ankan");
  const hasAnyMeld = draft.scoreMelds.length > 0;
  const hasKan = draft.scoreMelds.some((m) => m.type === "minkan" || m.type === "ankan");
  const res = ui.scoreResult;
  if (res && res !== lastScoreResultRef) {
    lastScoreResultRef = res;
    if (res.valid) scoreModalOpen = true;
  }
  const hasAnyScoreTile =
    draft.scoreClosed.length > 0 ||
    draft.scoreWinTile !== null ||
    draft.scoreMelds.length > 0 ||
    draft.scoreDora.length > 0 ||
    draft.scoreUra.length > 0;

  const flagToggle = (label: string, value: boolean, onToggle: () => void, disabled = false): HTMLElement =>
    h("button", {
      class: `chip-btn${value && !disabled ? " on" : ""}`,
      text: label,
      attrs: { disabled },
      on: {
        click: () => {
          if (disabled) return;
          onToggle();
          sanitizeScoreFlags();
          schedule();
        },
      },
    });

  const windSelect = (label: string, val: string, onSet: (v: "E" | "S" | "W" | "N") => void): HTMLElement => {
    const sel = h("select", {
      class: "input",
      on: {
        change: (e) => {
          onSet((e.target as HTMLSelectElement).value as "E" | "S" | "W" | "N");
          sanitizeScoreFlags();
          schedule();
        },
      },
    }) as HTMLSelectElement;
    for (const w of [
      { v: "E", t: "东" },
      { v: "S", t: "南" },
      { v: "W", t: "西" },
      { v: "N", t: "北" },
    ]) {
      const o = h("option", { text: w.t }) as HTMLOptionElement;
      o.value = w.v;
      if (w.v === val) o.selected = true;
      sel.append(o);
    }
    return h("label", { class: "tool-inline-field" }, h("span", { text: label }), sel);
  };

  const numInput = (label: string, val: number, onSet: (v: number) => void): HTMLElement => {
    const inp = h("input", {
      class: "input tool-num-input",
      attrs: { type: "number", min: "0", max: "20", value: String(val) },
      on: { change: (e) => { onSet(Math.max(0, Number((e.target as HTMLInputElement).value) || 0)); schedule(); } },
    }) as HTMLInputElement;
    inp.value = String(val);
    return h("label", { class: "tool-inline-field" }, h("span", { text: label }), inp);
  };

  const errorInline =
    res && !res.valid
      ? h("div", { class: "ui-alert", text: res.error || "未能构成有效和牌" })
      : null;

  // When < 14 tiles, show all entered standing tiles uniformly (sorted except no yellow highlight yet).
  const displaySorted = ready14 ? draft.scoreClosed : sortTiles([...draft.scoreClosed, ...(draft.scoreWinTile ? [draft.scoreWinTile] : [])]);

  return h(
    "div",
    { class: "tool-pane" },
    h(
      "div",
      { class: "tool-hand-box" },
      h(
        "div",
        { class: "row tool-hand-head" },
        h("b", { text: `和牌牌型（等效 ${effectiveTotal} / 14 张）` }),
        clearIconBtn(
          "清空手牌与条件",
          () => {
            draft.scoreClosed = [];
            draft.scoreWinTile = null;
            draft.scoreMelds = [];
            draft.scoreDora = [];
            draft.scoreUra = [];
            resetScoreOptions();
            ui.scoreResult = null;
            lastScoreResultRef = null;
            scoreModalOpen = false;
            schedule();
          },
          !hasAnyScoreTile,
        ),
      ),
      h(
        "div",
        { class: "tool-hand-row" },
        ...(ready14
          ? [
              ...draft.scoreClosed.map((tile, idx) =>
                h(
                  "button",
                  {
                    class: "tool-hand-btn",
                    title: `点击移除 ${TILE_CN[tile] ?? tile}`,
                    on: {
                      click: () => {
                        draft.scoreClosed.splice(idx, 1);
                        schedule();
                      },
                    },
                  },
                  tileEl(tile, { size: "hand" }),
                ),
              ),
              draft.scoreWinTile
                ? h(
                    "button",
                    {
                      class: "tool-hand-btn win-marked",
                      title: `和牌张：${TILE_CN[draft.scoreWinTile] ?? draft.scoreWinTile}（点击移除）`,
                      on: {
                        click: () => {
                          draft.scoreWinTile = draft.scoreClosed.pop() ?? null;
                          schedule();
                        },
                      },
                    },
                    tileEl(draft.scoreWinTile, { size: "hand" }),
                    h("span", { class: "win-tag", text: "和" }),
                  )
                : null,
            ]
          : displaySorted.map((tile) =>
              h(
                "button",
                {
                  class: "tool-hand-btn",
                  title: `点击移除 ${TILE_CN[tile] ?? tile}`,
                  on: {
                    click: () => {
                      if (draft.scoreWinTile === tile) {
                        draft.scoreWinTile = draft.scoreClosed.pop() ?? null;
                      } else {
                        const idx = draft.scoreClosed.indexOf(tile);
                        if (idx >= 0) draft.scoreClosed.splice(idx, 1);
                      }
                      schedule();
                    },
                  },
                },
                tileEl(tile, { size: "hand" }),
              ),
            )),
        standingTotal === 0 && draft.scoreMelds.length === 0
          ? h("span", { class: "hint tool-hand-empty", text: "从下方点选牌面" })
          : null,
        draft.scoreMelds.length > 0
          ? h(
              "div",
              { class: "tool-melds-inline" },
              ...draft.scoreMelds.map((meld, idx) =>
                meldDisplayNode(meld, () => {
                  draft.scoreMelds.splice(idx, 1);
                  sanitizeScoreFlags();
                  schedule();
                }),
              ),
            )
          : null,
      ),
      h(
        "div",
        { class: "tool-indicators-row" },
        h(
          "div",
          { class: "tool-substrip" },
          h("span", { class: "muted", text: "宝牌指示：" }),
          draft.scoreDora.length === 0
            ? h("span", { class: "hint", text: "无（下方选「宝牌指示」后点选）" })
            : null,
          ...draft.scoreDora.map((t, i) =>
            h(
              "button",
              {
                class: "tool-mini-btn",
                title: "点击移除",
                on: {
                  click: () => {
                    draft.scoreDora.splice(i, 1);
                    schedule();
                  },
                },
              },
              tileEl(t, { size: "dora" }),
            ),
          ),
        ),
        h(
          "div",
          { class: "tool-substrip" },
          h("span", { class: "muted", text: "里宝牌指示：" }),
          draft.scoreUra.length === 0
            ? h("span", { class: "hint", text: "无（下方选「里宝牌指示」后点选）" })
            : null,
          ...draft.scoreUra.map((t, i) =>
            h(
              "button",
              {
                class: "tool-mini-btn",
                title: "点击移除",
                on: {
                  click: () => {
                    draft.scoreUra.splice(i, 1);
                    schedule();
                  },
                },
              },
              tileEl(t, { size: "dora" }),
            ),
          ),
        ),
      ),
      h(
        "div",
        { class: "tool-options-grid" },
        h(
          "div",
          { class: "row" },
          windSelect("场风", draft.roundWind, (v) => {
            draft.roundWind = v;
          }),
          windSelect("自风", draft.playerWind, (v) => {
            draft.playerWind = v;
          }),
          numInput("本场", draft.honba, (v) => {
            draft.honba = v;
          }),
          numInput("供托", draft.kyotaku, (v) => {
            draft.kyotaku = v;
          }),
        ),
        h(
          "div",
          { class: "chips" },
          flagToggle("自摸", draft.isTsumo, () => {
            draft.isTsumo = !draft.isTsumo;
          }),
          flagToggle("立直", draft.isRiichi, () => {
            draft.isRiichi = !draft.isRiichi;
            if (!draft.isRiichi) draft.isDaburu = false;
          }, hasOpenMeld || draft.isTenhou || draft.isChiihou),
          flagToggle("双立直", draft.isDaburu, () => {
            draft.isDaburu = !draft.isDaburu;
            if (draft.isDaburu) draft.isRiichi = true;
          }, hasOpenMeld || draft.isTenhou || draft.isChiihou),
          flagToggle("一发", draft.isIppatsu, () => {
            draft.isIppatsu = !draft.isIppatsu;
          }, (!draft.isRiichi && !draft.isDaburu) || draft.isRinshan),
          flagToggle("岭上开花", draft.isRinshan, () => {
            draft.isRinshan = !draft.isRinshan;
          }, !hasKan || !draft.isTsumo),
          flagToggle("抢杠", draft.isChankan, () => {
            draft.isChankan = !draft.isChankan;
          }, draft.isTsumo),
          flagToggle("海底摸月", draft.isHaitei, () => {
            draft.isHaitei = !draft.isHaitei;
          }, !draft.isTsumo || draft.isRinshan || draft.isTenhou || draft.isChiihou),
          flagToggle("河底捞鱼", draft.isHoutei, () => {
            draft.isHoutei = !draft.isHoutei;
          }, draft.isTsumo || draft.isChankan),
          flagToggle("天和", draft.isTenhou, () => {
            draft.isTenhou = !draft.isTenhou;
          }, hasAnyMeld || !draft.isTsumo || draft.playerWind !== "E"),
          flagToggle("地和", draft.isChiihou, () => {
            draft.isChiihou = !draft.isChiihou;
          }, hasAnyMeld || !draft.isTsumo || draft.playerWind === "E"),
        ),
      ),
      h(
        "div",
        { class: "row tool-calc-actions" },
        h(
          "button",
          {
            class: "ui-btn primary tool-score-calc-btn",
            title: ui.toolBusy ? "算点中…" : "计算番符与点数",
            attrs: { type: "button", "aria-label": "计算番符与点数", disabled: ui.toolBusy || !ready14 },
            on: {
              click: () => {
                if (!draft.scoreWinTile) return;
                sanitizeScoreFlags();
                void runScoreTool({
                  tiles: draft.scoreClosed,
                  win_tile: draft.scoreWinTile,
                  tiles_include_win: false,
                  melds: draft.scoreMelds,
                  dora_indicators: draft.scoreDora,
                  ura_indicators: draft.scoreUra,
                  is_tsumo: draft.isTsumo,
                  is_riichi: draft.isRiichi,
                  is_daburu_riichi: draft.isDaburu,
                  is_ippatsu: draft.isIppatsu,
                  is_rinshan: draft.isRinshan,
                  is_chankan: draft.isChankan,
                  is_haitei: draft.isHaitei,
                  is_houtei: draft.isHoutei,
                  is_tenhou: draft.isTenhou,
                  is_chiihou: draft.isChiihou,
                  player_wind: draft.playerWind,
                  round_wind: draft.roundWind,
                  honba: draft.honba,
                  kyotaku: draft.kyotaku,
                });
              },
            },
          },
          lucideEl(Calculator, 22, 2),
        ),
        !ready14
          ? h("span", { class: "hint", text: `需要合计 14 张等效牌（当前 ${effectiveTotal} 张）` })
          : null,
      ),
    ),
    ui.toolError ? h("div", { class: "ui-alert", text: ui.toolError }) : null,
    errorInline,
    tilePalette(),
    scoreModalOpen && res?.valid ? scoreResultModal(res) : null,
  );
}

let lastRenderedToolTab: string | null = null;

export function toolsView(): HTMLElement {
  const tabChanged = lastRenderedToolTab !== null && lastRenderedToolTab !== ui.toolTab;
  lastRenderedToolTab = ui.toolTab;

  const tabs = h(
    "div",
    { class: "ui-tabs" },
    h("button", {
      class: `ui-tab${ui.toolTab === "tenpai" ? " on" : ""}`,
      text: "听牌 / 向听",
      attrs: { type: "button" },
      on: { click: () => setToolTab("tenpai") },
    }),
    h("button", {
      class: `ui-tab${ui.toolTab === "score" ? " on" : ""}`,
      text: "和牌算点",
      attrs: { type: "button" },
      on: { click: () => setToolTab("score") },
    }),
  );

  const workspace = ui.toolTab === "tenpai" ? tenpaiWorkspace() : scoreWorkspace();
  if (tabChanged) workspace.classList.add("ui-content-enter");

  return h(
    "div",
    { class: "ui-page" },
    pageHeader({
      title: "工具箱",
      onBack: () => exitToWelcome(),
      center: tabs,
      right: [cornerHelpBtn(() => openGuide("tools"), "工具箱说明")],
    }),
    h(
      "main",
      { class: "ui-container ui-tools-container" },
      workspace,
    ),
  );
}
