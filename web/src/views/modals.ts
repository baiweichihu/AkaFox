/** Overlays: the unified settings modal and the translucent AI advisor card.
 *
 * Both float above the table (outside the scaled canvas) so text stays at its
 * natural size, and both are dismissed by clicking the backdrop or `Esc`.
 */

import { closeOverlayAnimated } from "../components/shell";
import { formatScore, h } from "../dom";
import { scoreDelta, seatWind, SPEED_LABELS, WINDS } from "../format";
import { arrowLeftIconSvg, gearIconSvg, riichiStickSvg } from "../icons";
import { actionTileName, tileEl, TILE_CN, TILE_IDS, TILE_NAMES } from "../tiles";
import {
  acknowledgeSettlement,
  applySettings,
  backToSetup,
  cancelSettings,
  closeOverlays,
  closePortalSettings,
  createSession,
  downloadLog,
  exitToWelcome,
  openReplays,
  refreshModels,
  schedule,
  setAdvisorModels,
  setAdvisorSettingsOpen,
  setExitConfirmOpen,
  setRuleValue,
  toast,
  toggleAdvisor,
  toggleAdvisorSettings,
  ui,
  updateSettingsDraft,
} from "../store";
import type { GameState, Hidden, PolicyEval, RyukyokuHand, Settlement, SettlementWin } from "../types";
import { buildMeldNode } from "./table";



function backdrop(children: HTMLElement, extra = ""): HTMLElement {
  return h(
    "div",
    {
      class: `overlay ${extra}${ui.overlayAnimate ? " modal-enter" : ""}`.trim(),
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) closeOverlays();
        },
      },
    },
    children,
  );
}

function switchRow(label: string, checked: boolean, onChange: (value: boolean) => void): HTMLElement {
  return h(
    "label",
    { class: "row-switch" },
    h("span", { text: label }),
    h(
      "span",
      { class: `flip${checked ? " on" : ""}` },
      h("input", {
        attrs: { type: "checkbox", checked },
        on: { change: (event) => onChange((event.target as HTMLInputElement).checked) },
      }),
      h("i"),
    ),
  );
}

function segmented(
  options: { value: string; label: string }[],
  current: string,
  onPick: (value: string) => void,
): HTMLElement {
  return h(
    "div",
    { class: "segmented" },
    ...options.map((option) =>
      h("button", {
        class: `seg${option.value === current ? " on" : ""}`,
        text: option.label,
        attrs: { disabled: ui.busy },
        on: { click: () => onPick(option.value) },
      }),
    ),
  );
}

function section(title: string, ...body: (Node | null | false)[]): HTMLElement {
  return h(
    "section",
    { class: "modal-section" },
    h("h4", { text: title }),
    ...body,
  );
}

// ------------------------------------------------------------------ settings

function wallView(hidden: Hidden): HTMLElement {
  const next = hidden.yama.slice(0, 24);
  const row = (label: string, tiles: string[], extra?: string): HTMLElement =>
    h(
      "div",
      { class: "wall-row" },
      h("span", { class: "wall-label", text: label }),
      ...tiles.map((tile) => tileEl(tile, { size: "mini", class: extra })),
    );

  return h(
    "div",
    { class: "wall" },
    h(
      "div",
      { class: "wall-head" },
      h("span", { text: "牌山（按摸牌順序）" }),
      h("b", { text: `${hidden.yama.length} 枚` }),
    ),
    h("div", { class: "wall-strip" }, ...next.map((tile) => tileEl(tile, { size: "mini" })), hidden.yama.length > next.length ? h("span", { class: "muted", text: "…" }) : null),
    row("嶺上", hidden.rinshan, "rinshan"),
    row("裡寶牌", hidden.ura_indicators, "ura"),
    row("未翻寶牌", hidden.dora_indicators_remaining, "dim"),
  );
}

export function settingsModal(state: GameState): HTMLElement {
  const speeds = (ui.config?.speeds ?? Object.keys(SPEED_LABELS)).map((speed) => ({
    value: speed,
    label: SPEED_LABELS[speed] ?? speed,
  }));
  const seed = state.seed ? `${state.seed[0]} / ${state.seed[1]}` : "隨機";
  const draft = ui.settingsDraft ?? {
    speed: state.speed,
    tsumogiriTint: ui.tsumogiriTint,
    showCalledShadow: ui.showCalledShadow,
  };

  const stick = h("span", { class: "modal-stick" });
  stick.innerHTML = riichiStickSvg(40);

  return backdrop(
    h(
      "div",
      { class: "modal settings-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "牌桌設定" }),
        state.paused ? h("span", { class: "badge call-note", text: "AI 已暫停" }) : null,
        h("button", {
          class: "icon-btn",
          text: "×",
          title: "取消並關閉 (Esc)",
          on: { click: () => void cancelSettings() },
        }),
      ),
      h(
        "div",
        { class: "modal-body" },
        section(
          "對局控制",
          h(
            "div",
            { class: "row" },
            h("span", { text: "規則" }),
            h("span", { class: "muted", text: state.rule_set_label }),
            state.rules.negative_points_continue
              ? h("span", { class: "badge call-note", text: "負點續行" })
              : null,
          ),
          h(
            "div",
            { class: "row" },
            h("span", { text: "AI 出牌速度" }),
            segmented(speeds, draft.speed, (value) => updateSettingsDraft({ speed: value })),
          ),
          switchRow("區分摸切 / 手切", draft.tsumogiriTint, (value) =>
            updateSettingsDraft({ tsumogiriTint: value }),
          ),
          switchRow("顯示被鳴走牌陰影", draft.showCalledShadow, (value) =>
            updateSettingsDraft({ showCalledShadow: value }),
          ),
        ),
        section(
          "牌譜與種子",
          h(
            "div",
            { class: "row" },
            h("span", { class: "muted", text: "牌山種子" }),
            h("code", {
              class: "seed",
              text: seed,
              title: "點擊複製",
              on: {
                click: () => {
                  void navigator.clipboard?.writeText(seed);
                  toast("已複製種子");
                },
              },
            }),
            h("button", { class: "btn small", text: "導出 MJAI", on: { click: () => void downloadLog() } }),
          ),
        ),
        state.god_view && state.board.hidden
          ? section("牌山透視", wallView(state.board.hidden))
          : null,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        stick,
        h("span", { class: "muted", text: "會話 " }),
        h("code", { class: "seed", text: state.session_id }),
        h(
          "div",
          { class: "modal-foot-actions" },
          h("button", {
            class: "btn small ghost",
            text: "取消",
            on: { click: () => void cancelSettings() },
          }),
          h("button", {
            class: "btn small primary",
            text: "確認應用",
            attrs: { disabled: ui.busy },
            on: { click: () => void applySettings() },
          }),
        ),
      ),
    ),
  );
}

// ------------------------------------------------------------------- advisor

function modelKindText(kind: string): string {
  if (kind === "akafox") return "AkaFox";
  if (kind === "heuristic") return "启发式";
  return "Mortal";
}

function modelKindClass(kind: string): string {
  if (kind === "akafox") return "akafox";
  if (kind === "heuristic") return "heuristic";
  return "mortal";
}

// ---------------------------------------------------------------- portal settings

function portalSelect(
  options: { value: string; label: string }[],
  value: string,
  onChange: (value: string) => void,
): HTMLSelectElement {
  const select = h("select", {
    class: "input",
    on: {
      change: (event) => onChange((event.target as HTMLSelectElement).value),
    },
  });
  for (const option of options) {
    const el = h("option", { text: option.label });
    el.value = option.value;
    if (option.value === value) el.selected = true;
    select.append(el);
  }
  return select;
}

interface PortalSettingsDraft {
  negativeContinue: boolean;
  length: number;
  speed: string;
  godView: boolean;
  seedEnabled: boolean;
  seed: string;
  seedKey: string;
}

let portalDraft: PortalSettingsDraft | null = null;

function ensurePortalDraft(): PortalSettingsDraft {
  if (!portalDraft) {
    portalDraft = {
      negativeContinue: Boolean(ui.draft.rules.negative_points_continue),
      length: ui.draft.length,
      speed: ui.draft.speed,
      godView: ui.draft.godView,
      seedEnabled: ui.draft.seedEnabled,
      seed: ui.draft.seed,
      seedKey: ui.draft.seedKey,
    };
  }
  return portalDraft;
}

export function discardPortalSettingsDraft(): void {
  portalDraft = null;
}

export function portalSettingsModal(): HTMLElement {
  const models = ui.config?.models ?? [];
  const draft = ensurePortalDraft();
  let overlay!: HTMLElement;
  const closeDiscard = () =>
    closeOverlayAnimated(overlay, () => {
      portalDraft = null;
      closePortalSettings();
    });
  const confirmSave = () =>
    closeOverlayAnimated(overlay, () => {
      setRuleValue("negative_points_continue", draft.negativeContinue);
      ui.draft.length = draft.length;
      ui.draft.speed = draft.speed;
      ui.draft.godView = draft.godView;
      ui.draft.seedEnabled = draft.seedEnabled;
      ui.draft.seed = draft.seed;
      ui.draft.seedKey = draft.seedKey;
      portalDraft = null;
      closePortalSettings();
    });
  const negativeContinue = draft.negativeContinue;

  overlay = h(
    "div",
    {
      class: `overlay portal-settings-overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) closeDiscard();
        },
      },
    },
    h(
      "div",
      { class: "modal settings-modal portal-settings-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "设置" }),
        h("button", { class: "icon-btn", text: "×", title: "关闭 (Esc)", on: { click: closeDiscard } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        section(
          "规则",
          h("p", {
            class: "hint",
            text: "锁定为与模型训练一致的原生天凤规则（25000 点起始 · 有赤宝牌 · 有食断 · 累计役满），确保 AI 判断不失真。",
          }),
          switchRow("负点续行（无击飞）", negativeContinue, (value) => {
            draft.negativeContinue = value;
            schedule();
          }),
        ),
        section(
          "对局设置",
          h(
            "div",
            { class: "row" },
            h(
              "label",
              { class: "field" },
              h("span", { text: "局制" }),
              portalSelect(
                [
                  { value: "8", label: "半庄（東南戦）" },
                  { value: "4", label: "東風戦" },
                  { value: "1", label: "一局" },
                ],
                String(draft.length),
                (value) => {
                  draft.length = Number(value);
                },
              ),
            ),
            h(
              "label",
              { class: "field" },
              h("span", { text: "AI 速度" }),
              portalSelect(
                (ui.config?.speeds ?? ["instant", "fast", "normal", "slow"]).map((speed) => ({
                  value: speed,
                  label:
                    { instant: "即時", fast: "快速", normal: "正常", slow: "慢速" }[speed] ?? speed,
                })),
                draft.speed,
                (value) => {
                  draft.speed = value;
                },
              ),
            ),
          ),
          h(
            "div",
            { class: "row" },
            h(
              "label",
              { class: "field checkbox" },
              h("input", {
                attrs: { type: "checkbox", checked: draft.godView },
                on: {
                  change: (event) => {
                    draft.godView = (event.target as HTMLInputElement).checked;
                  },
                },
              }),
              h("span", { text: "开局即开启上帝视角" }),
            ),
          ),
        ),
        section(
          "牌山种子",
          h(
            "div",
            { class: "row" },
            h(
              "label",
              { class: "field checkbox" },
              h("input", {
                attrs: { type: "checkbox", checked: draft.seedEnabled },
                on: {
                  change: (event) => {
                    draft.seedEnabled = (event.target as HTMLInputElement).checked;
                    schedule();
                  },
                },
              }),
              h("span", { text: "固定种子（复现同一牌山）" }),
            ),
            h(
              "label",
              { class: "field" },
              h("span", { text: "seed" }),
              h("input", {
                class: "input narrow",
                attrs: {
                  type: "text",
                  value: draft.seed,
                  placeholder: "留空则随机",
                  disabled: !draft.seedEnabled,
                },
                on: {
                  input: (event) => {
                    draft.seed = (event.target as HTMLInputElement).value;
                  },
                },
              }),
            ),
            h(
              "label",
              { class: "field" },
              h("span", { text: "seed_key" }),
              h("input", {
                class: "input narrow",
                attrs: {
                  type: "text",
                  value: draft.seedKey,
                  placeholder: "0",
                  disabled: !draft.seedEnabled,
                },
                on: {
                  input: (event) => {
                    draft.seedKey = (event.target as HTMLInputElement).value;
                  },
                },
              }),
            ),
          ),
        ),
        section(
          "模型库",
          h(
            "div",
            { class: "row" },
            h("span", { class: "muted", text: `已发现 ${models.length} 个模型 · 新权重放入 runs/ 或 assets/ 后重新扫描即可` }),
            h("button", {
              class: "btn small",
              text: ui.busy ? "扫描中…" : "重新扫描",
              attrs: { disabled: ui.busy },
              on: { click: () => void refreshModels() },
            }),
          ),
          models.length === 0
            ? h("p", { class: "hint", text: "runs/ 与 assets/ 下没有找到可落座的权重。" })
            : h(
                "ul",
                { class: "model-list" },
                ...models.map((model) =>
                  h(
                    "li",
                    { title: `${model.model_id} · obs v${model.obs_version}` },
                    h("span", {
                      class: "badge " + modelKindClass(model.kind),
                      text: modelKindText(model.kind),
                    }),
                    h("span", { class: "model-label", text: model.label }),
                    h("span", { class: "model-size", text: `${model.size_mb} MB` }),
                  ),
                ),
              ),
        ),
        section(
          "操作提示",
          h("p", {
            class: "hint",
            text: "座次中每個模型席位可在「座次」里自由選擇權重；點擊右上角按鈕可打開牌桌設定。",
          }),
        ),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "ui-btn sm ghost", text: "取消", attrs: { type: "button" }, on: { click: closeDiscard } }),
        h("button", { class: "ui-btn sm primary", text: "确认", attrs: { type: "button" }, on: { click: confirmSave } }),
      ),
    ),
  );
  return overlay;
}

// ---------------------------------------------------------------- settlement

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
    tileEl(name, { size: "river", title: TILE_CN[name] ?? name }),
  );
  if (winTile) {
    nodes.push(h("span", { class: "settle-gap" }));
    nodes.push(tileEl(winTile, { size: "river", class: "settle-win-tile", title: TILE_CN[winTile] ?? winTile }));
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
  return `${p.total}点`;
}

function doraSlotsPanel(win: SettlementWin): HTMLElement {
  const buildSlots = (label: string, indicators: string[]): HTMLElement => {
    const tiles: HTMLElement[] = [];
    for (let i = 0; i < 5; i += 1) {
      const tile = indicators[i];
      tiles.push(
        tile
          ? tileEl(tile, { size: "river", title: TILE_CN[tile] ?? tile })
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
    buildSlots("宝牌指示", win.dora_indicators ?? []),
    buildSlots("里宝牌指示", win.ura_indicators ?? []),
  );
}

function settleWinTopBanner(state: GameState, settlement: Settlement, win: SettlementWin): HTMLElement {
  const winner = state.seats[win.actor];
  const target = state.seats[win.target];
  const wind = WINDS[(win.actor - settlement.oya + 4) % 4];
  return h(
    "div",
    { class: "settle-top-banner" },
    h(
      "header",
      { class: "settle-win-head" },
      h("span", { class: `settle-wind wind-${wind}`, text: wind }),
      h("b", { class: "settle-name", text: winner?.label ?? `P${win.actor}` }),
      h("span", {
        class: "settle-method",
        text: win.is_tsumo ? "自摸" : `荣和 ← ${target?.label ?? `P${win.target}`}`,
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
  window.setTimeout(() => {
    const start = performance.now();
    const tick = (now: number): void => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      const current = Math.round((fromVal + (toVal - fromVal) * eased) / 100) * 100;
      el.textContent = formatScore(t >= 1 ? toVal : current);
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }, delayMs);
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
              h("td", { class: "settle-spec-name", text: entry.name }),
              h("td", {
                class: "settle-spec-val",
                text:
                  entry.han >= 13 && entry.han % 13 === 0
                    ? entry.han === 13
                      ? "役满"
                      : `${entry.han / 13}倍役满`
                    : `${entry.han} 番`,
              }),
            ),
          ),
        ),
      )
    : win.error
      ? h("p", { class: "hint", text: "牌型解析失败，点数以引擎结算为准。" })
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
              h("td", { class: "settle-spec-name", text: entry.name }),
              h("td", { class: "settle-spec-val", text: `${entry.fu} 符` }),
            ),
          ),
        ),
      )
    : null;

  const totalParts: string[] = [];
  if (win.han !== null) totalParts.push(`${win.han} 番`);
  if (win.fu) totalParts.push(`${win.fu} 符`);

  const el = h(
    "section",
    { class: "settle-win" },
    h(
      "div",
      { class: "settle-win-spec-wrap" },
      yakuTable ? h("div", { class: "settle-spec-box" }, h("div", { class: "settle-spec-label", text: "役种" }), yakuTable) : null,
      fuTable ? h("div", { class: "settle-spec-box" }, h("div", { class: "settle-spec-label", text: "符数" }), fuTable) : null,
    ),
    h(
      "div",
      {
        class: `settle-total settle-total-literary${seq ? " settle-seq-total" : ""}`,
        style: seq ? { ["--seq-delay" as string]: `${afterFuMs}ms` } : undefined,
      },
      h("span", { class: "settle-han", text: totalParts.join(" · ") || "—" }),
      win.level_cn ? h("span", { class: "settle-level", text: win.level_cn }) : null,
      h("b", { class: "settle-points", text: settlePointsText(win) }),
    ),
  );
  const scoreDelayMs = afterFuMs + 280;
  return { el, scoreDelayMs, totalEndMs: scoreDelayMs + 1300 };
}

function settleWin(state: GameState, settlement: Settlement, win: SettlementWin, seq = false): HTMLElement {
  return h(
    "div",
    {},
    settleWinTopBanner(state, settlement, win),
    settleWinSpecs(win, seq).el,
  );
}
void settleWin;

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
  // Exact inner-edge anchor points & control curves for every ordered (fromRel, toRel) pair.
  type CurveDef = { x1: number; y1: number; cx: number; cy: number; x2: number; y2: number; t?: number };
  const key = `${fromRel}->${toRel}`;
  const table: Record<string, CurveDef> = {
    // Adjacent pairs (curve neatly through their shared inner corner)
    "3->0": { x1: 112, y1: 172, cx: 146, cy: 218, x2: 210, y2: 230 },
    "0->3": { x1: 210, y1: 236, cx: 142, cy: 224, x2: 104, y2: 172 },
    "1->0": { x1: 468, y1: 172, cx: 434, cy: 218, x2: 370, y2: 230 },
    "0->1": { x1: 370, y1: 236, cx: 438, cy: 224, x2: 476, y2: 172 },
    "3->2": { x1: 112, y1: 104, cx: 146, cy: 58, x2: 210, y2: 46 },
    "2->3": { x1: 210, y1: 40, cx: 142, cy: 52, x2: 104, y2: 104 },
    "1->2": { x1: 468, y1: 104, cx: 434, cy: 58, x2: 370, y2: 46 },
    "2->1": { x1: 370, y1: 40, cx: 438, cy: 52, x2: 476, y2: 104 },
    // Opposite pairs (vertical 2<->0, horizontal 3<->1)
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

  // Merge multiple transfers sharing the same (from, to) pair just in case.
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
  marker.setAttribute("id", "settle-arrowhead");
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
          h("span", { class: "settle-pot-label", text: "供托" }),
          h("b", { text: `+${formatScore(pot.amount)}` }),
        )
      : null;

  const cards = [0, 1, 2, 3].map((rel) => {
    const actor = (viewer + rel) % 4;
    const delta = (after[actor] ?? 0) - (before[actor] ?? 0);
    const dir = delta > 0 ? "up" : delta < 0 ? "down" : "flat";
    const wind = WINDS[(actor - settlement.oya + 4) % 4];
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
        h("span", { text: "点" }),
      ),
      h(
        "div",
        { class: "settle-card-meta" },
        h("span", { class: `settle-wind wind-${wind}`, text: wind }),
        h("span", { class: "settle-name", text: state.seats[actor]?.label ?? `P${actor}` }),
        h("span", { class: "settle-card-delta", text: delta === 0 ? "±0" : scoreDelta(delta) }),
      ),
      deposit > 0 ? h("span", { class: "settle-card-riichi", text: "立直棒 -1,000" }) : null,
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
      ? h("div", { class: "settle-no-transfer", text: "本局無點數轉移" })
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
      const wind = WINDS[(entry.player_id - settlement.oya + 4) % 4];
      const sorted = [...(entry.closed ?? [])].sort((a, b) => (TILE_IDS[a] ?? 99) - (TILE_IDS[b] ?? 99));
      const tag = entry.reason === "kyuushu" ? "九種九牌" : "聽牌";
      return h(
        "div",
        { class: "settle-ryukyoku-row" },
        h(
          "div",
          { class: "settle-win-head" },
          h("span", { class: `settle-wind wind-${wind}`, text: wind }),
          h("b", { class: "settle-name", text: seat?.label ?? `P${entry.player_id}` }),
          h("span", { class: "badge call-note", text: tag }),
        ),
        h(
          "div",
          { class: "settle-hand" },
          ...sorted.map((name) => tileEl(name, { size: "river", title: TILE_CN[name] ?? name })),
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
  const roundWind = settlement.bakaze === "S" ? "南" : settlement.bakaze === "W" ? "西" : "東";
  const round = `${roundWind}${((settlement.kyoku - 1) % 4) + 1}局`;
  const isHora = settlement.kind === "hora" && (settlement.wins?.length ?? 0) > 0;
  const kindText = !isHora
    ? "流局"
    : settlement.wins.length > 1
      ? `${settlement.wins.length} 家和了`
      : settlement.wins[0].is_tsumo
        ? "自摸"
        : "榮和";
  const anyDelta = (settlement.deltas ?? []).some((value) => value !== 0);

  const seq = settlement.id !== lastAnimatedSettlementId;
  if (seq) lastAnimatedSettlementId = settlement.id;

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
            text: `${settlement.honba} 本場${settlement.kyotaku ? ` · 供托 ${settlement.kyotaku}` : ""}`,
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
                title: "暂收弹窗查看牌桌",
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
                      h("div", { class: "settle-section-title", text: "点数变化" }),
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
                        h("div", { class: "settle-section-title", text: "点数变化" }),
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
                h("b", { text: settlement.ryukyoku_reason === "kyuushu" ? "九种九牌流局" : "荒牌流局" }),
                h("span", {
                  class: "muted",
                  text:
                    settlement.ryukyoku_reason === "kyuushu"
                      ? "中途流局 · 本场数 +1"
                      : anyDelta
                        ? "听牌罚符已结算"
                        : "各家点数不变",
                }),
              ),
              settleRyukyokuHands(state, settlement),
              h("div", { class: "settle-section-title", text: "点数变化" }),
              settleScores(state, settlement),
            ),
      ),
      h(
        "footer",
        { class: "settle-foot" },
        h("span", {
          class: "muted",
          text: opts.hint ?? (state.board.ended ? "對局已結束" : "點擊確定繼續下一局"),
        }),
        h("button", {
          class: "btn primary big settle-ok",
          text: ui.busy && !onAck ? "確認中…" : (opts.ackLabel ?? "確定"),
          attrs: { disabled: ui.busy && !onAck },
          on: { click: () => (onAck ? onAck() : void acknowledgeSettlement()) },
        }),
      ),
    ),
  );
}

export interface FinalModalOptions {
  replay?: boolean;
  onClose?: () => void;
  onReplayAgain?: () => void;
}

export function finalModal(state: GameState, opts?: FinalModalOptions): HTMLElement | null {
  const result = state.final_result;
  if (!result || (state.settlement && !opts?.replay)) return null;
  const round = result.length === 1 ? "一局戦" : result.length === 4 ? "東風戦" : "半庄戦";
  return h(
    "div",
    {
      class: `overlay final-overlay${opts?.replay ? " replay-overlay" : ""}${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: opts?.onClose
        ? {
            click: (event) => {
              if (event.target === event.currentTarget) opts.onClose?.();
            },
          }
        : undefined,
    },
    h(
      "div",
      { class: "modal final-modal" },
      h(
        "header",
        { class: "settle-head" },
        h(
          "div",
          { class: "settle-title" },
          h("span", { class: "settle-round", text: "終局結算" }),
          h("span", { class: "settle-meta", text: `${result.rule_set_label} · ${round}` }),
        ),
        h(
          "div",
          { class: "row" },
          h("b", { class: "settle-kind hora", text: "對局結束" }),
          opts?.onClose
            ? h("button", {
                class: "icon-btn",
                text: "×",
                title: "暂收弹窗查看牌桌",
                on: { click: () => opts.onClose?.() },
              })
            : null,
        ),
      ),
      h(
        "div",
        { class: "modal-body settle-body" },
        h(
          "div",
          { class: "final-list" },
          ...result.ranking.map((entry) => {
            const dir = entry.delta > 0 ? "up" : entry.delta < 0 ? "down" : "flat";
            const medal =
              entry.rank === 1 ? "gold" : entry.rank === 2 ? "silver" : entry.rank === 3 ? "bronze" : "";
            const seat = state.seats[entry.player_id];
            return h(
              "div",
              { class: `final-row rank-${entry.rank} ${dir}` },
              h("span", { class: `final-rank ${medal}`, text: `${entry.rank} 位` }),
              h(
                "div",
                { class: "final-seat" },
                h("b", { class: "final-name", text: entry.label }),
                h("span", {
                  class: "final-role",
                  text:
                    seat?.kind === "human"
                      ? "人類玩家"
                      : seat?.kind === "tsumogiri"
                        ? "自動摸切"
                        : (seat?.model_id ?? "").startsWith("heuristic:")
                          ? "牌效啟發式"
                          : "AI 模型",
                }),
              ),
              h("span", {
                class: "final-delta",
                text: `${entry.delta > 0 ? "+" : ""}${entry.delta}`,
              }),
              h("b", { class: "final-score", text: formatScore(entry.score) }),
            );
          }),
        ),
      ),
      h(
        "footer",
        { class: "settle-foot" },
        h("span", { class: "muted", text: `起點 ${formatScore(result.starting_points)} 點` }),
        opts?.replay
          ? h(
              "div",
              { class: "final-actions" },
              h("button", {
                class: "btn small",
                text: "返回列表",
                on: { click: () => void openReplays() },
              }),
              opts.onReplayAgain
                ? h("button", {
                    class: "btn small",
                    text: "从头回顾",
                    on: { click: () => opts.onReplayAgain?.() },
                  })
                : null,
              h("button", {
                class: "btn primary",
                text: "查看牌局",
                on: { click: () => opts.onClose?.() },
              }),
            )
          : h(
              "div",
              { class: "final-actions" },
              h("button", {
                class: "btn small",
                text: "歷史牌譜",
                on: { click: () => void openReplays() },
              }),
              h("button", {
                class: "btn small",
                text: "返回設置",
                on: { click: () => backToSetup() },
              }),
              h("button", {
                class: "btn primary",
                text: ui.busy ? "建局中…" : "再來一局",
                attrs: { disabled: ui.busy },
                on: { click: () => void createSession() },
              }),
            ),
      ),
    ),
  );
}

const TENPAI_HIGHLIGHT_THRESHOLD = 0.5;
const BELIEF_MIN_WAIT_PROB = 0.1;
const LN_34 = Math.log(34);

/** Per-opponent, per-board-state wait distribution concentration (0..1). */
function computeBeliefConfidence(waits: number[]): { score: number; level: "high" | "mid" | "low"; label: string } {
  let sum = 0;
  for (const w of waits) {
    if (w > 0) sum += w;
  }
  if (sum <= 1e-6) {
    return { score: 0, level: "low", label: "低" };
  }
  let entropy = 0;
  for (const w of waits) {
    if (w > 0) {
      const p = w / sum;
      entropy -= p * Math.log(p);
    }
  }
  const score = Math.max(0, Math.min(1, 1 - entropy / LN_34));
  if (score >= 0.55) return { score, level: "high", label: "高" };
  if (score >= 0.3) return { score, level: "mid", label: "中" };
  return { score, level: "low", label: "低" };
}

function advisorBarRow(
  iconOrLabel: HTMLElement,
  prob: number,
  variant: "decision" | "belief" = "decision",
): HTMLElement {
  // Strictly absolute probability (e.g. 0.40 -> 40% bar width).
  const widthPct = Math.max(prob > 0 ? 1 : 0, Math.min(100, prob * 100));
  return h(
    "div",
    { class: `adv-hbar-row ${variant}` },
    h("div", { class: "adv-hbar-key" }, iconOrLabel),
    h("div", { class: "adv-hbar-track" }, h("i", { style: { width: `${widthPct}%` } })),
    h("span", { class: "adv-hbar-val", text: `${(prob * 100).toFixed(1)}%` }),
  );
}

function advisorActionKey(
  action: number,
  kind: string,
  label: string,
  consumed?: string[],
): HTMLElement {
  const tile = actionTileName(action);
  if (tile && (kind === "discard" || kind === "discard_aka")) {
    return h("span", { class: "adv-key-tile" }, tileEl(tile, { size: "river" }));
  }
  if (kind === "chi_low" || kind === "chi_mid" || kind === "chi_high") {
    return h(
      "span",
      { class: "adv-key-chi" },
      h("span", { class: "adv-key-label", text: "吃" }),
      ...(consumed && consumed.length
        ? consumed.map((t) => tileEl(t, { size: "mini" }))
        : []),
    );
  }
  return h("span", { class: "adv-key-label", text: label });
}

export function advisorOverlay(state: GameState): HTMLElement {
  const payload = state.advisor;
  const availableModels = (ui.config?.models ?? []).filter(
    (m) => m.kind !== "heuristic" && !m.model_id.startsWith("heuristic:"),
  );
  const selectedModelId = state.advisor_models.find((id) => !id.startsWith("heuristic:")) ?? null;
  const selectedModelLabel =
    availableModels.find((m) => m.model_id === selectedModelId)?.label ??
    payload?.models?.[0]?.label ??
    (selectedModelId ? selectedModelId : "未选择模型");

  const primaryModel: PolicyEval | null =
    payload?.available && payload.models?.length ? payload.models[0] : null;

  const backBtn = h("button", {
    class: "sq-btn adv-top-btn",
    title: "返回牌桌 (Esc)",
    attrs: { "aria-label": "返回" },
    on: { click: () => toggleAdvisor() },
  });
  backBtn.innerHTML = arrowLeftIconSvg(18);

  const gearBtn = h("button", {
    class: `sq-btn adv-top-btn${ui.advisorSettingsOpen ? " on" : ""}`,
    title: "切换分析模型",
    attrs: { "aria-label": "设置" },
    on: { click: () => toggleAdvisorSettings() },
  });
  gearBtn.innerHTML = gearIconSvg(18);

  const modelPopover = ui.advisorSettingsOpen
    ? h(
        "div",
        { class: "adv-model-popover" },
        h("div", { class: "adv-popover-title", text: "选择参谋模型（单选）" }),
        availableModels.length === 0
          ? h("p", { class: "hint", text: "暂无可用的非启发式模型" })
          : h(
              "div",
              { class: "adv-model-list" },
              ...availableModels.map((model) => {
                const active = model.model_id === selectedModelId;
                return h(
                  "button",
                  {
                    class: `adv-model-item${active ? " active" : ""}`,
                    attrs: { disabled: ui.busy },
                    on: {
                      click: () => {
                        setAdvisorSettingsOpen(false);
                        if (!active) void setAdvisorModels([model.model_id], true);
                      },
                    },
                  },
                  h("span", { class: "adv-radio" }),
                  h("span", { class: "adv-model-name", text: model.label }),
                  h("em", {
                    class: "adv-model-kind",
                    text: model.kind === "akafox" ? "含听牌" : "仅决策",
                  }),
                );
              }),
            ),
      )
    : null;

  // Left half: descending absolute-probability horizontal bars.
  // Keep showing the viewer's previous decision in the same kyoku when not deciding.
  const actions = state.human_turn?.actions ?? [];
  const liveCallOnly =
    actions.length > 0 &&
    actions.every((action) => !action.kind.startsWith("discard")) &&
    !state.human_turn?.is_tsumogiri_only;
  const cached =
    ui.lastAdvisorDecision &&
    ui.lastAdvisorDecision.sessionId === state.session_id &&
    ui.lastAdvisorDecision.kyoku === state.board.kyoku &&
    ui.lastAdvisorDecision.honba === state.board.honba &&
    ui.lastAdvisorDecision.modelId === selectedModelId
      ? ui.lastAdvisorDecision
      : null;

  const isStaleDecision = !primaryModel && Boolean(cached);
  const displayTopk = primaryModel?.topk ?? cached?.topk ?? null;
  const showCallOnly = primaryModel ? liveCallOnly : Boolean(cached?.callOnly);

  let leftContent: HTMLElement;
  if (availableModels.length === 0) {
    leftContent = h("p", { class: "adv-empty", text: "暂无可用的 AI 模型（牌效启发式不可用于分析面板）。" });
  } else if (displayTopk && displayTopk.length > 0) {
    const sorted = [...displayTopk].sort((a, b) => b.p - a.p);
    leftContent = h(
      "div",
      { class: "adv-hbar-list" },
      ...sorted.map((entry) =>
        advisorBarRow(
          advisorActionKey(entry.action, entry.kind, entry.label, entry.consumed),
          entry.p,
          "decision",
        ),
      ),
    );
  } else if (!payload) {
    leftContent = h("p", {
      class: "adv-empty",
      text: state.status === "ended" ? "对局已结束" : "正在加载模型推理…",
    });
  } else {
    const reason = payload.error
      ? `推理失败：${payload.error}`
      : "等待本局首个自家决策…";
    leftContent = h("p", { class: "adv-empty", text: reason });
  }

  // Right half: live-updated 3-row table with >=10% waits and horizontal scroll (5 visible cols).
  // Keep showing the previous belief result while a new update is computing (no loading flash).
  const viewer = state.board.viewer;
  const selectedSpec = availableModels.find((m) => m.model_id === selectedModelId);
  const supportsBelief = !selectedSpec || selectedSpec.kind === "akafox";
  const cachedBelief =
    ui.lastAdvisorBelief &&
    ui.lastAdvisorBelief.sessionId === state.session_id &&
    ui.lastAdvisorBelief.kyoku === state.board.kyoku &&
    ui.lastAdvisorBelief.honba === state.board.honba
      ? ui.lastAdvisorBelief.belief
      : null;
  const belief = supportsBelief
    ? (primaryModel?.belief ?? payload?.belief ?? cachedBelief ?? null)
    : null;
  let rightContent: HTMLElement;
  if (!supportsBelief) {
    rightContent = h(
      "div",
      { class: "adv-table-wrap" },
      h("p", { class: "adv-empty", text: "当前模型不支持听牌概率预测（可切换至 AkaFox 模型）。" }),
    );
  } else if (!belief) {
    rightContent = h("div", { class: "adv-table-wrap" });
  } else {
    const relLabels = ["", "下家", "对家", "上家"];
    const rows = [0, 1, 2].map((idx) => {
      const oppPid = (viewer + idx + 1) % 4;
      const seat = state.seats[oppPid];
      const wind = seatWind(state.board, oppPid);
      const tenpaiProb = Number(belief.tenpai[idx] ?? 0);
      const isHot = tenpaiProb >= TENPAI_HIGHLIGHT_THRESHOLD;
      const rawWaits = (belief.waits[idx] ?? []).map((p) => Number(p));
      const conf = computeBeliefConfidence(rawWaits);
      const waits = rawWaits
        .map((p, tileId) => ({ tileId, p }))
        .filter((item) => item.p >= BELIEF_MIN_WAIT_PROB)
        .sort((a, b) => b.p - a.p);

      return h(
        "div",
        { class: `adv-bt-row${isHot ? " hot" : ""}${conf.level === "low" ? " low-conf" : ""}` },
        h(
          "div",
          { class: "adv-bt-seat" },
          h(
            "div",
            { class: "adv-opp-name" },
            h("i", { class: `wind wind-${wind}`, text: wind }),
            h("span", { class: "adv-seat-text", text: seat?.label ?? `P${oppPid}` }),
          ),
          h(
            "div",
            { class: "adv-bt-seat-meta" },
            h("em", { text: relLabels[idx + 1] }),
            h("span", {
              class: `adv-tenpai-pill${isHot ? " hot" : ""}`,
              text: `${(tenpaiProb * 100).toFixed(0)}%`,
            }),
          ),
          h(
            "div",
            { class: "adv-bt-conf-row" },
            h("span", {
              class: `adv-conf-pill ${conf.level}`,
              title: "基于待牌概率分布集中度计算的参考价值（高：收敛尖锐 / 低：分布过于分散）",
              text: `可信 ${conf.label} ${Math.round(conf.score * 100)}%`,
            }),
          ),
        ),
        h(
          "div",
          { class: "adv-bt-scroll" },
          ...(waits.length > 0
            ? waits.map((w) => {
                const probCls =
                  w.p >= 0.5 ? "adv-bt-prob high" : w.p >= 0.25 ? "adv-bt-prob mid" : "adv-bt-prob";
                return h(
                  "div",
                  { class: "adv-bt-cell" },
                  tileEl(TILE_NAMES[w.tileId], { size: "river" }),
                  h("span", { class: probCls, text: `${(w.p * 100).toFixed(0)}%` }),
                );
              })
            : [h("span", { class: "adv-bt-none", text: "无显著待牌" })]),
        ),
      );
    });
    rightContent = h("div", { class: "adv-belief-table" }, ...rows);
  }

  return h(
    "div",
    {
      class: `adv-sheet-overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (ui.advisorSettingsOpen && !(event.target as HTMLElement).closest(".adv-settings-wrap")) {
            setAdvisorSettingsOpen(false);
          }
        },
      },
    },
    h(
      "header",
      { class: "adv-sheet-top" },
      backBtn,
      h(
        "div",
        { class: "adv-sheet-title" },
        h("b", { text: "AI 分析" }),
        h("span", { text: selectedModelLabel }),
      ),
      h("div", { class: "adv-settings-wrap" }, gearBtn, modelPopover),
    ),
    h(
      "div",
      { class: "adv-sheet-body" },
      h(
        "section",
        { class: "adv-pane adv-pane-left" },
        h(
          "div",
          { class: "adv-pane-head" },
          h("h4", { text: "决策概率" }),
          h(
            "div",
            { class: "adv-pane-notes" },
            isStaleDecision ? h("span", { class: "adv-pane-note", text: "上一手" }) : null,
            showCallOnly ? h("span", { class: "adv-pane-note", text: "鸣牌决策" }) : null,
          ),
        ),
        leftContent,
      ),
      h("div", { class: "adv-divider" }),
      h(
        "section",
        { class: "adv-pane adv-pane-right" },
        h(
          "div",
          { class: "adv-pane-head" },
          h("h4", { text: "听牌分析" }),
          h("span", { class: "adv-pane-note", text: "待牌 ≥10% · 听牌 ≥50% 高亮" }),
        ),
        rightContent,
      ),
    ),
  );
}

export function exitConfirmModal(): HTMLElement {
  return h(
    "div",
    {
      class: `overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) setExitConfirmOpen(false);
        },
      },
    },
    h(
      "div",
      { class: "modal", style: { width: "380px", maxWidth: "calc(100vw - 32px)" } },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "退出对局" }),
        h("button", { class: "icon-btn", text: "×", title: "关闭 (Esc)", on: { click: () => setExitConfirmOpen(false) } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        h("p", {
          style: { margin: "0", lineHeight: "1.6", fontSize: "13.5px" },
          text: "确认退出当前对局并返回首页吗？未正常结束的对局不会被保存到历史牌谱。",
        }),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "btn", text: "取消", on: { click: () => setExitConfirmOpen(false) } }),
        h("button", { class: "btn danger", text: "确认退出", on: { click: () => exitToWelcome() } }),
      ),
    ),
  );
}
