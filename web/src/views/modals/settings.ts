/** In-game table settings modal and portal pre-game settings modal. */

import { closeOverlayAnimated } from "../../components/shell";
import { h } from "../../dom";
import { SPEED_LABELS } from "../../format";
import { riichiStickSvg } from "../../icons";
import {
  applySettings,
  cancelSettings,
  closePortalSettings,
  downloadLog,
  refreshModels,
  schedule,
  setRuleValue,
  toast,
  ui,
  updateSettingsDraft,
} from "../../store";
import { tileEl } from "../../tiles";
import type { GameState, Hidden } from "../../types";
import { backdrop, modelKindClass, modelKindText, section, segmented, switchRow } from "./shared";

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
    h(
      "div",
      { class: "wall-strip" },
      ...next.map((tile) => tileEl(tile, { size: "mini" })),
      hidden.yama.length > next.length ? h("span", { class: "muted", text: "…" }) : null,
    ),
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
    keyboardEnabled: ui.keyboardEnabled,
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
          switchRow("啟用鍵盤操作（←/→ 選牌、Enter 切牌、字母鍵鳴牌）", draft.keyboardEnabled, (value) =>
            updateSettingsDraft({ keyboardEnabled: value }),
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
