/** Welcome-hub calculation workbench: Tenpai / Shanten (13 & 14 tiles) and Score estimator. */

import { closeOverlayAnimated, cornerHelpBtn, pageHeader } from "../components/shell";
import { formatScore, h } from "../dom";
import {
  calcErrorLabel,
  levelLabel,
  type MessageKey,
  shantenLabel,
  t,
  tileLabel,
  windShort,
  yakuLabel,
} from "../i18n";
import { Calculator, lucideEl, trashIconSvg, X } from "../icons";
import { exitToWelcome, openGuide, runScoreTool, runTenpaiTool, schedule, setToolTab, ui } from "../store";
import { tileEl } from "../tiles";
import type { ScoreToolResult, ToolMeld } from "../types";
import { buildMeldNode } from "./table";

const PALETTE_GROUPS: { id: "m" | "p" | "s" | "z"; labelKey: MessageKey; tiles: string[] }[] = [
  { id: "m", labelKey: "tools.suitM", tiles: ["1m", "2m", "3m", "4m", "5mr", "5m", "6m", "7m", "8m", "9m"] },
  { id: "p", labelKey: "tools.suitP", tiles: ["1p", "2p", "3p", "4p", "5pr", "5p", "6p", "7p", "8p", "9p"] },
  { id: "s", labelKey: "tools.suitS", tiles: ["1s", "2s", "3s", "4s", "5sr", "5s", "6s", "7s", "8s", "9s"] },
  { id: "z", labelKey: "tools.suitZ", tiles: ["E", "S", "W", "N", "P", "F", "C"] },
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
  node.title = t("tools.removeMeldTip");
  node.addEventListener("click", onRemove);
  return node;
}

function tilePalette(): HTMLElement {
  const tab = ui.toolTab;
  const targetOptions: { id: TargetSlot; label: string }[] =
    tab === "tenpai"
      ? [
          { id: "hand", label: t("tools.targetHand") },
          { id: "meld", label: t("tools.targetMeld") },
        ]
      : [
          { id: "hand", label: t("tools.targetHand") },
          { id: "meld", label: t("tools.targetMeld") },
          { id: "dora", label: t("tools.targetDora") },
          { id: "ura", label: t("tools.targetUra") },
        ];

  if (!targetOptions.some((o) => o.id === draft.target)) draft.target = "hand";

  const isChiMode = draft.target === "meld" && draft.meldKind === "chi";
  const roomForMeld = draft.target !== "meld" || hasMeldRoom(tab);

  const meldBar =
    draft.target === "meld"
      ? h(
          "div",
          { class: "row tool-meld-bar" },
          h("span", { class: "muted", text: t("tools.meldType") }),
          ...(
            [
              { type: "pon", label: t("tools.meldPon") },
              { type: "chi", label: t("tools.meldChi") },
              { type: "minkan", label: t("tools.meldMinkan") },
              { type: "ankan", label: t("tools.meldAnkan") },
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
            ? h("span", { class: "hint", text: t("tools.noMeldRoom") })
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
          h("span", { class: "palette-label", text: t(group.labelKey) }),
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
                  title: disabled ? t("tools.tileMaxedTip") : t("tools.tileAddTip", { tile: tileLabel(tile) }),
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
    const tName = indicators[i];
    slots.push(tName ? tileEl(tName, { size: "mini", title: tileLabel(tName) }) : tileEl("", { size: "mini", back: true }));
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

  const roleText = res.is_dealer ? t("stats.dealer") : t("stats.nonDealer");
  const methodText = res.is_tsumo ? t("stats.tsumo") : t("stats.ron");
  const paymentLine = res.points
    ? res.is_tsumo
      ? res.is_dealer
        ? t("tools.payDealerTsumo", { all: formatScore(res.points.main + res.points.main_bonus) })
        : t("tools.payChildTsumo", {
            dealer: formatScore(res.points.main + res.points.main_bonus),
            child: formatScore(res.points.additional + res.points.additional_bonus),
          })
      : t("tools.payRon", {
          role: roleText,
          pts: formatScore(res.points.main + res.points.main_bonus),
        })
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
        buildDoraSlotsRow(t("settle.dora"), res.dora_indicators ?? []),
        buildDoraSlotsRow(t("settle.ura"), res.ura_indicators ?? []),
      ),
    ),
  );

  const yakuRows = (res.yaku ?? []).map((y) =>
    h(
      "tr",
      { class: y.han >= 13 ? "yakuman" : "" },
      h("td", { text: yakuLabel(y.name) }),
      h("td", { class: "settle-spec-val", text: `${y.han}${t("common.hanUnit")}` }),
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
        h("h3", { text: t("tools.scoreModalTitle", { role: roleText, method: methodText }) }),
        res.level_cn ? h("span", { class: "ui-badge accent", text: levelLabel(res.level_cn) }) : null,
        h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: t("common.closeEsc"),
            attrs: { type: "button", "aria-label": t("common.close") },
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
          h("div", { class: "settle-spec-label", text: t("settle.yaku") }),
          h("table", { class: "settle-spec-table" }, h("tbody", {}, ...yakuRows)),
        ),
        h(
          "div",
          { class: "settle-total-literary tool-score-total-row" },
          h(
            "div",
            { style: { display: "flex", alignItems: "baseline", gap: "12px", flexWrap: "wrap" } },
            h("span", { class: "settle-han", text: `${res.han}${t("common.hanUnit")} ${res.fu}${t("common.fuUnit")}` }),
            res.level_cn ? h("span", { class: "ui-badge accent", text: levelLabel(res.level_cn) }) : null,
          ),
          res.points
            ? h(
                "div",
                { class: "tool-score-points-col" },
                h("span", { class: "settle-points", text: `${formatScore(res.points.total)}${t("common.ptsUnit")}` }),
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
            text: res.is_agari ? t("tools.alreadyAgari") : shantenLabel(res.shanten_label),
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
                      h("span", { text: tileLabel(item.tile) }),
                    ),
                  ),
                )
              : h("p", { class: "hint", text: t("tools.noEffectiveWaits") })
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
                      h("span", { class: "muted", text: t("tools.discardPrefix") }),
                      tileEl(opt.discard, { size: "river" }),
                    ),
                    h(
                      "div",
                      { class: "discard-meta-col" },
                      h("span", {
                        class: `sev-badge ${opt.shanten === 0 ? "sev-match" : "sev-good"}`,
                        text: shantenLabel(opt.shanten_label),
                      }),
                      opt.shanten === 0 && opt.ukeire.length > 0
                        ? h(
                            "div",
                            { class: "discard-waits-strip" },
                            ...opt.ukeire.map((u) =>
                              h(
                                "span",
                                { class: "wait-chip", title: tileLabel(u.tile) },
                                tileEl(u.tile, { size: "mini" }),
                                h("em", { text: tileLabel(u.tile) }),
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
    : h("p", { class: "hint", text: t("tools.tenpaiHint") });

  return h(
    "div",
    { class: "tool-pane" },
    h(
      "div",
      { class: "tool-hand-box" },
      h(
        "div",
        { class: "row tool-hand-head" },
        h("b", { text: t("tools.tenpaiHead", { n: effectiveCount }) }),
        clearIconBtn(
          t("tools.clearHand"),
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
              title: t("tools.tileRemoveTip", { tile: tileLabel(tile) }),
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
          ? h("span", { class: "hint tool-hand-empty", text: t("tools.handEmpty") })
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
            title: ui.toolBusy
              ? t("tools.calculating")
              : effectiveCount === 14
                ? t("tools.calc14Tip")
                : t("tools.calc13Tip"),
            attrs: {
              type: "button",
              "aria-label": effectiveCount === 14 ? t("tools.calc14Tip") : t("tools.calc13Tip"),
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
          ? h("span", { class: "hint", text: t("tools.need1314", { n: effectiveCount }) })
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
    for (const w of ["E", "S", "W", "N"] as const) {
      const o = h("option", { text: windShort(w) }) as HTMLOptionElement;
      o.value = w;
      if (w === val) o.selected = true;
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
      ? h("div", { class: "ui-alert", text: res.error ? calcErrorLabel(res.error) : t("tools.invalidWin") })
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
        h("b", { text: t("tools.scoreHead", { n: effectiveTotal }) }),
        clearIconBtn(
          t("tools.clearScore"),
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
                    title: t("tools.tileRemoveTip", { tile: tileLabel(tile) }),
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
                      title: t("tools.winTileTip", { tile: tileLabel(draft.scoreWinTile) }),
                      on: {
                        click: () => {
                          draft.scoreWinTile = draft.scoreClosed.pop() ?? null;
                          schedule();
                        },
                      },
                    },
                    tileEl(draft.scoreWinTile, { size: "hand" }),
                    h("span", { class: "win-tag", text: t("tools.winTag") }),
                  )
                : null,
            ]
          : displaySorted.map((tile) =>
              h(
                "button",
                {
                  class: "tool-hand-btn",
                  title: t("tools.tileRemoveTip", { tile: tileLabel(tile) }),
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
          ? h("span", { class: "hint tool-hand-empty", text: t("tools.handEmpty") })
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
          h("span", { class: "muted", text: t("tools.doraLabel") }),
          draft.scoreDora.length === 0
            ? h("span", { class: "hint", text: t("tools.doraEmpty") })
            : null,
          ...draft.scoreDora.map((tile, i) =>
            h(
              "button",
              {
                class: "tool-mini-btn",
                title: t("tools.clickRemove"),
                on: {
                  click: () => {
                    draft.scoreDora.splice(i, 1);
                    schedule();
                  },
                },
              },
              tileEl(tile, { size: "dora" }),
            ),
          ),
        ),
        h(
          "div",
          { class: "tool-substrip" },
          h("span", { class: "muted", text: t("tools.uraLabel") }),
          draft.scoreUra.length === 0
            ? h("span", { class: "hint", text: t("tools.uraEmpty") })
            : null,
          ...draft.scoreUra.map((tile, i) =>
            h(
              "button",
              {
                class: "tool-mini-btn",
                title: t("tools.clickRemove"),
                on: {
                  click: () => {
                    draft.scoreUra.splice(i, 1);
                    schedule();
                  },
                },
              },
              tileEl(tile, { size: "dora" }),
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
          windSelect(t("tools.roundWind"), draft.roundWind, (v) => {
            draft.roundWind = v;
          }),
          windSelect(t("tools.seatWind"), draft.playerWind, (v) => {
            draft.playerWind = v;
          }),
          numInput(t("tools.honba"), draft.honba, (v) => {
            draft.honba = v;
          }),
          numInput(t("tools.kyotaku"), draft.kyotaku, (v) => {
            draft.kyotaku = v;
          }),
        ),
        h(
          "div",
          { class: "chips" },
          flagToggle(t("tools.flagTsumo"), draft.isTsumo, () => {
            draft.isTsumo = !draft.isTsumo;
          }),
          flagToggle(t("tools.flagRiichi"), draft.isRiichi, () => {
            draft.isRiichi = !draft.isRiichi;
            if (!draft.isRiichi) draft.isDaburu = false;
          }, hasOpenMeld || draft.isTenhou || draft.isChiihou),
          flagToggle(t("tools.flagDaburu"), draft.isDaburu, () => {
            draft.isDaburu = !draft.isDaburu;
            if (draft.isDaburu) draft.isRiichi = true;
          }, hasOpenMeld || draft.isTenhou || draft.isChiihou),
          flagToggle(t("tools.flagIppatsu"), draft.isIppatsu, () => {
            draft.isIppatsu = !draft.isIppatsu;
          }, (!draft.isRiichi && !draft.isDaburu) || draft.isRinshan),
          flagToggle(t("tools.flagRinshan"), draft.isRinshan, () => {
            draft.isRinshan = !draft.isRinshan;
          }, !hasKan || !draft.isTsumo),
          flagToggle(t("tools.flagChankan"), draft.isChankan, () => {
            draft.isChankan = !draft.isChankan;
          }, draft.isTsumo),
          flagToggle(t("tools.flagHaitei"), draft.isHaitei, () => {
            draft.isHaitei = !draft.isHaitei;
          }, !draft.isTsumo || draft.isRinshan || draft.isTenhou || draft.isChiihou),
          flagToggle(t("tools.flagHoutei"), draft.isHoutei, () => {
            draft.isHoutei = !draft.isHoutei;
          }, draft.isTsumo || draft.isChankan),
          flagToggle(t("tools.flagTenhou"), draft.isTenhou, () => {
            draft.isTenhou = !draft.isTenhou;
          }, hasAnyMeld || !draft.isTsumo || draft.playerWind !== "E"),
          flagToggle(t("tools.flagChiihou"), draft.isChiihou, () => {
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
            title: ui.toolBusy ? t("tools.scoring") : t("tools.calcScoreTip"),
            attrs: { type: "button", "aria-label": t("tools.calcScoreTip"), disabled: ui.toolBusy || !ready14 },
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
          ? h("span", { class: "hint", text: t("tools.need14", { n: effectiveTotal }) })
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
      text: t("tools.tabTenpai"),
      attrs: { type: "button" },
      on: { click: () => setToolTab("tenpai") },
    }),
    h("button", {
      class: `ui-tab${ui.toolTab === "score" ? " on" : ""}`,
      text: t("tools.tabScore"),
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
      title: t("tools.title"),
      onBack: () => exitToWelcome(),
      center: tabs,
      right: [cornerHelpBtn(() => openGuide("tools"), t("tools.helpTip"))],
    }),
    h(
      "main",
      { class: "ui-container ui-tools-container" },
      workspace,
    ),
  );
}
