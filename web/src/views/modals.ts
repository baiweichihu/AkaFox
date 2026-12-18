/** Overlays: the unified settings modal and the translucent AI advisor card.
 *
 * Both float above the table (outside the scaled canvas) so text stays at its
 * natural size, and both are dismissed by clicking the backdrop or `Esc`.
 */

import { formatScore, h } from "../dom";
import { actionText, scoreDelta, seatWind, SPEED_LABELS, WINDS } from "../format";
import { riichiStickSvg } from "../icons";
import { tileEl, TILE_CN, TILE_IDS, TILE_NAMES } from "../tiles";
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
  setExitConfirmOpen,
  setRuleValue,
  toast,
  ui,
  updateSettingsDraft,
} from "../store";
import type { GameState, Hidden, PolicyEval, RyukyokuHand, Settlement, SettlementWin } from "../types";
import { buildMeldNode } from "./table";

const pct = (p: number): string => `${Math.round(p * 100)}%`;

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

function pickDefaultModels(state: GameState): string[] {
  const seats = state.seats
    .filter((seat) => seat.kind === "model" && seat.model_id)
    .map((seat) => seat.model_id as string);
  const unique = [...new Set(seats)];
  if (unique.length) return unique.slice(0, 2);
  return (ui.config?.models ?? []).slice(0, 2).map((model) => model.model_id);
}

function modelChips(state: GameState): HTMLElement {
  const selected = new Set(state.advisor_models);
  const chips = (ui.config?.models ?? []).map((model) => {
    const active = selected.has(model.model_id);
    return h(
      "button",
      {
        class: `chip-btn${active ? " on" : ""}${model.kind === "akafox" ? " akafox" : model.kind === "heuristic" ? " heuristic" : ""}`,
        title: `${model.model_id}\nobs v${model.obs_version} · ${model.size_mb} MB`,
        text: model.label,
        on: {
          click: () => {
            const next = new Set(selected);
            if (next.has(model.model_id)) next.delete(model.model_id);
            else if (next.size >= 4) {
              toast("最多同時對比 4 個模型");
              return;
            } else next.add(model.model_id);
            void setAdvisorModels([...next], next.size > 0);
          },
        },
      },
      active ? h("span", { class: "chip-x", text: "×" }) : null,
    );
  });
  return h("div", { class: "chips" }, ...chips);
}

function barRow(label: string, probability: number, top: number): HTMLElement {
  const width = top > 0 ? Math.max(2, (probability / top) * 100) : 0;
  return h(
    "div",
    { class: "bar-row" },
    h("span", { class: "bar-label", text: label }),
    h("div", { class: "bar" }, h("i", { style: { width: `${width}%` } })),
    h("span", { class: "bar-p", text: pct(probability) }),
  );
}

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

function modelCard(evaluation: PolicyEval): HTMLElement {
  const top = evaluation.topk[0]?.p ?? 0;
  return h(
    "div",
    { class: "adv-card" },
    h(
      "header",
      { class: "adv-head" },
      h("span", { class: "adv-name", text: evaluation.label }),
      h("span", {
        class: `badge ${modelKindClass(evaluation.kind ?? (evaluation.is_akafox ? "akafox" : "mortal"))}`,
        text: modelKindText(evaluation.kind ?? (evaluation.is_akafox ? "akafox" : "mortal")),
      }),
      h("span", {
        class: "adv-argmax",
        text: evaluation.topk[0]
          ? `→ ${actionText(evaluation.topk[0].kind, evaluation.topk[0].action, evaluation.topk[0].label)}`
          : "",
      }),
    ),
    h(
      "div",
      { class: "bars" },
      ...evaluation.topk.map((entry) =>
        barRow(actionText(entry.kind, entry.action, entry.label), entry.p, top),
      ),
    ),
  );
}

function beliefBlock(state: GameState, evaluation: PolicyEval): HTMLElement | null {
  const belief = evaluation.belief;
  const opponents = state.advisor?.opponents;
  if (!belief || !opponents) return null;
  const hidden = state.board.hidden;

  const rows = opponents.map((absId, index) => {
    const seat = state.seats[absId];
    const tenpai = belief.tenpai[index] ?? 0;
    const waits = belief.waits[index] ?? [];
    const truth = hidden?.players.find((entry) => entry.player_id === absId);
    const truthWaits = new Set(truth?.waits ?? []);
    const top = waits
      .map((probability, id) => ({ probability, id }))
      .filter((entry) => entry.probability >= 0.12)
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 5);

    return h(
      "div",
      { class: "belief-row" },
      h(
        "div",
        { class: "belief-head" },
        h("span", { class: `wind wind-${seatWind(state.board, absId)}`, text: seatWind(state.board, absId) }),
        h("span", { class: "belief-name", text: seat?.label ?? `P${absId}` }),
        h("span", { class: `belief-tenpai${tenpai >= 0.5 ? " hot" : ""}`, text: `聽牌 ${pct(tenpai)}` }),
        truth
          ? h("span", {
              class: `belief-truth ${truth.shanten === 0 ? " yes" : " no"}`,
              text: truth.shanten === 0 ? "真實：聽牌" : `真實：${truth.shanten} 向聽`,
            })
          : null,
      ),
      h(
        "div",
        { class: "belief-waits" },
        ...(top.length
          ? top.map((entry) =>
              h(
                "span",
                {
                  class: `wait-chip${truthWaits.has(entry.id) ? " hit" : ""}`,
                  title: truthWaits.has(entry.id) ? "命中真實待牌" : "預測待牌",
                },
                tileEl(TILE_NAMES[entry.id], { size: "mini" }),
                h("em", { text: pct(entry.probability) }),
              ),
            )
          : [h("span", { class: "muted", text: "無明顯待牌" })]),
      ),
    );
  });

  return h(
    "div",
    { class: "belief" },
    h("div", { class: "belief-title", text: `讀牌（${evaluation.label}）${hidden ? " · 已對照真實牌型" : ""}` }),
    ...rows,
  );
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

export function portalSettingsModal(): HTMLElement {
  const models = ui.config?.models ?? [];
  const draft = ui.draft;
  const close = () => closePortalSettings();
  const negativeContinue = Boolean(draft.rules.negative_points_continue);

  return h(
    "div",
    {
      class: `overlay portal-settings-overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) close();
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
        h("button", { class: "icon-btn", text: "×", title: "关闭 (Esc)", on: { click: close } }),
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
          switchRow("负点续行（无击飞）", negativeContinue, (value) =>
            setRuleValue("negative_points_continue", value),
          ),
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
    ),
  );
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

function settleWin(state: GameState, settlement: Settlement, win: SettlementWin): HTMLElement {
  const winner = state.seats[win.actor];
  const target = state.seats[win.target];
  const wind = WINDS[(win.actor - settlement.oya + 4) % 4];
  const yaku = win.yaku ?? [];

  const yakuRow = yaku.length
    ? h(
        "div",
        { class: "settle-yaku" },
        ...yaku.map((entry) =>
          h(
            "span",
            { class: `settle-yaku-chip${entry.han >= 13 ? " yakuman" : ""}` },
            h("b", { text: entry.name }),
            h("em", {
              text:
                entry.han >= 13 && entry.han % 13 === 0
                  ? entry.han === 13
                    ? "役满"
                    : `${entry.han / 13}倍役满`
                  : `${entry.han}番`,
            }),
          ),
        ),
      )
    : win.error
      ? h("p", { class: "hint", text: "牌型解析失败，点数以引擎结算为准。" })
      : null;

  const totalParts: string[] = [];
  if (win.han !== null) totalParts.push(`${win.han} 番`);
  if (win.fu) totalParts.push(`${win.fu} 符`);

  const doraRow =
    win.dora_indicators?.length || win.ura_indicators?.length
      ? h(
          "div",
          { class: "settle-dora" },
          win.dora_indicators?.length
            ? h(
                "span",
                { class: "settle-dora-group" },
                h("em", { text: "宝牌指示" }),
                ...win.dora_indicators.map((tile) =>
                  tileEl(tile, { size: "mini", title: TILE_CN[tile] ?? tile }),
                ),
              )
            : null,
          win.ura_indicators?.length
            ? h(
                "span",
                { class: "settle-dora-group" },
                h("em", { text: "里宝牌指示" }),
                ...win.ura_indicators.map((tile) =>
                  tileEl(tile, { size: "mini", title: TILE_CN[tile] ?? tile }),
                ),
              )
            : null,
        )
      : null;

  return h(
    "section",
    { class: "settle-win" },
    h(
      "header",
      { class: "settle-win-head" },
      h("span", { class: `settle-wind wind-${wind}`, text: wind }),
      h("b", { class: "settle-name", text: winner?.label ?? `P${win.actor}` }),
      h("span", {
        class: "settle-method",
        text: win.is_tsumo ? "自摸" : `榮和 ← ${target?.label ?? `P${win.target}`}`,
      }),
    ),
    settleHand(win),
    yakuRow,
    h(
      "div",
      { class: "settle-total" },
      h("span", { class: "settle-han", text: totalParts.join(" · ") || "—" }),
      win.level_cn ? h("span", { class: "settle-level", text: win.level_cn }) : null,
      h("b", { class: "settle-points", text: settlePointsText(win) }),
    ),
    doraRow,
  );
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

function settleScores(state: GameState, settlement: Settlement): HTMLElement {
  const viewer = state.board.viewer;
  const before = settlement.scores_before ?? [];
  const after = settlement.scores_after ?? [];
  const riichiDeposits = settlement.riichi_deposits ?? [0, 0, 0, 0];
  const winners = new Set((settlement.wins ?? []).map((win) => win.actor));
  const rawTransfers = (settlement.transfers ?? []).filter((entry) => entry.amount > 0);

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
  marker.appendChild(arrowPoly);
  defs.appendChild(marker);
  svg.appendChild(defs);

  for (const edge of edges) {
    const path = document.createElementNS(svgNs, "path");
    path.setAttribute("d", edge.d);
    path.setAttribute("class", `settle-arrow-path kind-${edge.kind}`);
    path.setAttribute("marker-end", "url(#settle-arrowhead)");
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
  const potBadge =
    pot && pot.amount > 0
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

    return h(
      "div",
      { class: `settle-card pos-${rel} ${dir}${winners.has(actor) ? " winner" : ""}` },
      h(
        "div",
        { class: "settle-card-score" },
        h("b", { text: formatScore(after[actor] ?? 0) }),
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
    { class: "settle-graph" },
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

  return h(
    "div",
    {
      class: `overlay settlement-overlay${opts.replay ? " replay-overlay" : ""}${ui.overlayAnimate ? " modal-enter" : ""}`,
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
        ...(isHora
          ? settlement.wins.map((win) => settleWin(state, settlement, win))
          : [
              h(
                "div",
                { class: "settle-draw" },
                h("b", { text: settlement.ryukyoku_reason === "kyuushu" ? "九種九牌流局" : "荒牌流局" }),
                h("span", {
                  class: "muted",
                  text:
                    settlement.ryukyoku_reason === "kyuushu"
                      ? "中途流局 · 本場數 +1"
                      : anyDelta
                        ? "聽牌罰符已結算"
                        : "各家點數不變",
                }),
              ),
              settleRyukyokuHands(state, settlement),
            ]),
        h("div", { class: "settle-section-title", text: "點數變化" }),
        settleScores(state, settlement),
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
  const round = result.length === 4 ? "東風戦" : "半庄戦";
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

export function advisorOverlay(state: GameState): HTMLElement {
  const payload = state.advisor;
  const enabled = state.advisor_models.length > 0;
  const body: (Node | null)[] = [];

  body.push(
    h(
      "div",
      { class: "adv-top" },
      switchRow("啟用多模型推理", enabled, (value) =>
        void setAdvisorModels(value ? pickDefaultModels(state) : [], value),
      ),
      enabled ? modelChips(state) : null,
    ),
  );

  if (!enabled) {
    body.push(h("p", { class: "hint", text: "勾選 2–4 個模型，對同一局面並發推理並比較概率。" }));
  } else if (!payload) {
    body.push(
      h("p", { class: "hint", text: state.status === "ended" ? "對局已結束" : "等待局面資料…" }),
    );
  } else if (!payload.available) {
    const reason =
      payload.reason === "viewer_not_deciding"
        ? "輪到主視角（或觀戰時當前決策者）操作時才會計算"
        : payload.error
          ? `推理失敗：${payload.error}`
          : "暫無資料";
    body.push(h("p", { class: "hint", text: reason }));
  } else {
    const models = payload.models ?? [];
    const actions = state.human_turn?.actions ?? [];
    const callOnly =
      actions.length > 0 && actions.every((action) => !action.kind.startsWith("discard"));
    if (callOnly && !state.human_turn?.is_tsumogiri_only) {
      body.push(
        h("p", {
          class: "hint",
          text: "当前为鸣牌决策（吃 / 碰 / 杠 / 和了 / 过）：切牌不是合法动作，因此参谋只评估鸣牌相关概率。",
        }),
      );
    }
    body.push(h("div", { class: "adv-grid" }, ...models.map(modelCard)));

    const consensus = payload.consensus;
    if (consensus) {
      body.push(
        h(
          "div",
          { class: "consensus" },
          h(
            "div",
            { class: "consensus-head" },
            h("span", { text: "共識" }),
            h("b", { text: consensus.label }),
            h("span", { class: "muted", text: `${pct(consensus.p)} · 一致度 ${pct(consensus.agreement)}` }),
          ),
          consensus.divergent.length
            ? h(
                "div",
                { class: "divergent" },
                h("span", { class: "muted", text: "分歧最大" }),
                ...consensus.divergent.map((entry) =>
                  h("span", { class: "chip", text: `${entry.label} ±${Math.round(entry.spread * 100)}%` }),
                ),
              )
            : null,
        ),
      );
    }

    const withBelief = models.find((model) => model.belief);
    if (withBelief) {
      const block = beliefBlock(state, withBelief);
      if (block) body.push(block);
    }
  }

  return backdrop(
    h(
      "div",
      { class: "modal advisor-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "AI 決策參謀" }),
        h("span", { class: "muted", text: enabled ? `${state.advisor_models.length} 個模型` : "未啟用" }),
        h("button", { class: "icon-btn", text: "×", title: "關閉 (Esc)", on: { click: closeOverlays } }),
      ),
      h("div", { class: "modal-body advisor-body" }, ...body),
    ),
    "advisor-overlay",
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
