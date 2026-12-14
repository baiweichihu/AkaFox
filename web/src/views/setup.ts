/** Pre-game screen: four seats, rules and seed. */

import { h } from "../dom";
import { createSession, enterSetup, exitToWelcome, schedule, togglePortalSettings, ui } from "../store";
import type { ModelSpec } from "../types";
import { WINDS } from "../format";
import { portalSettingsModal } from "./modals";

function selectEl(
  options: { value: string; label: string }[],
  value: string,
  onChange: (value: string) => void,
  disabled = false,
): HTMLSelectElement {
  const node = h("select", {
    class: "input",
    on: {
      change: (event) => onChange((event.target as HTMLSelectElement).value),
    },
  });
  for (const option of options) {
    const el = h("option", { text: option.label });
    el.value = option.value;
    if (option.value === value) el.selected = true;
    node.append(el);
  }
  node.disabled = disabled;
  return node;
}

function defaultModel(models: ModelSpec[], kind: string, used: Set<string>): string | null {
  const candidates = models.filter((model) => model.kind === kind && !used.has(model.model_id));
  if (candidates.length === 0) return models.find((model) => !used.has(model.model_id))?.model_id ?? null;
  // Prefer the flagship checkpoints when several are available.
  const preferred = candidates.find((model) => /bc_best|iter_0100|mortal/.test(model.model_id));
  return (preferred ?? candidates[0]).model_id;
}

function seedDefaults(): void {
  const models = ui.config?.models ?? [];
  const used = new Set<string>();
  for (const seat of ui.draft.seats) {
    if (seat.kind !== "model") continue;
    if (seat.model_id && models.some((model) => model.model_id === seat.model_id)) {
      used.add(seat.model_id);
      continue;
    }
    const kind = used.size === 0 ? "akafox" : "mortal";
    seat.model_id = defaultModel(models, kind, used);
    if (seat.model_id) used.add(seat.model_id);
  }
  ui.draft.speed = ui.config?.default_speed ?? "normal";
}

export function welcomeView(): HTMLElement {
  return h(
    "div",
    { class: "welcome" },
    h(
      "div",
      { class: "welcome-inner" },
      h(
        "div",
        { class: "welcome-brand" },
        h("span", { class: "brand-mark" }),
        "AkaFox",
        h("em", { text: "Playground" }),
      ),
      h("p", { class: "welcome-tagline", text: "四席自由编排 · 人类下场 · 上帝视角 · 多模型参谋" }),
      h("button", {
        class: "btn primary big welcome-enter",
        text: "进入 Playground",
        on: { click: () => enterSetup() },
      }),
    ),
  );
}

export function setupView(): HTMLElement {
  if (ui.draft.seats.every((seat) => seat.kind !== "model" || seat.model_id === null)) {
    seedDefaults();
  }
  const models = ui.config?.models ?? [];
  const draft = ui.draft;

  const seatCards = draft.seats.map((seat, index) => {
    const kindSelect = selectEl(
      [
        { value: "human", label: "人类" },
        { value: "model", label: "模型" },
        { value: "tsumogiri", label: "摸切" },
      ],
      seat.kind,
      (value) => {
        seat.kind = value as typeof seat.kind;
        if (value === "human") {
          // Only one human seat: the rest fall back to an AI.
          draft.seats.forEach((other, otherIndex) => {
            if (otherIndex !== index && other.kind === "human") {
              other.kind = other.model_id ? "model" : "tsumogiri";
            }
          });
          draft.humanSeat = index;
        }
        if (value === "model" && !seat.model_id) {
          seat.model_id = defaultModel(models, "akafox", new Set());
        }
        if (draft.seats.some((entry) => entry.kind === "human")) {
          draft.humanSeat = draft.seats.findIndex((entry) => entry.kind === "human");
        }
        schedule();
      },
      models.length === 0 && seat.kind === "model",
    );

    const modelSelect =
      seat.kind === "model"
        ? selectEl(
            models.map((model) => ({
              value: model.model_id,
              label: `${model.label} · ${model.kind === "akafox" ? "AkaFox" : "Mortal"}`,
            })),
            seat.model_id ?? "",
            (value) => {
              seat.model_id = value;
            },
          )
        : h("div", { class: "hint", text: seat.kind === "human" ? "你亲自下场操作" : "永远摸切不鸣牌" });

    return h(
      "div",
      { class: "seat-card" },
      h("div", { class: "seat-wind", text: WINDS[index] }),
      h("div", { class: "seat-body" }, kindSelect, modelSelect),
    );
  });

  return h(
    "div",
    { class: "setup" },
    h(
      "button",
      {
        class: "portal-back-btn",
        title: "返回欢迎页",
        attrs: { "aria-label": "返回" },
        on: { click: () => exitToWelcome() },
      },
      h("span", { class: "portal-back-icon", text: "←" }),
      h("span", { text: "返回" }),
    ),
    h(
      "button",
      {
        class: "portal-settings-btn",
        title: "设置 · 模型库",
        attrs: { "aria-label": "设置" },
        on: { click: () => togglePortalSettings() },
      },
      h("span", { class: "portal-settings-icon", text: "⚙" }),
      h("span", { text: "设置" }),
    ),
    h(
      "div",
      { class: "setup-card" },
      h("div", { class: "brand" }, h("span", { class: "brand-mark" }), "AkaFox ", h("em", { text: "Playground" })),
      h("p", { class: "sub", text: "四席自由编排 · 人类下场 · 上帝视角 · 多模型参谋" }),

      h("h2", { text: "座次" }),
      h("div", { class: "seat-grid" }, ...seatCards),

      h("h2", { text: "对局设置" }),
      h(
        "div",
        { class: "settings-row" },
        h(
          "label",
          { class: "field" },
          h("span", { text: "规则" }),
          selectEl(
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
          selectEl(
            (ui.config?.speeds ?? ["instant", "fast", "normal", "slow"]).map((speed) => ({
              value: speed,
              label: { instant: "即時", fast: "快速", normal: "正常", slow: "慢速" }[speed] ?? speed,
            })),
            draft.speed,
            (value) => {
              draft.speed = value;
            },
          ),
        ),
        h(
          "label",
          { class: "field checkbox" },
          h("input", {
            attrs: { type: "checkbox", checked: draft.negativePointsContinue },
            on: {
              change: (event) => {
                draft.negativePointsContinue = (event.target as HTMLInputElement).checked;
              },
            },
          }),
          h("span", { text: "负点续行（负分不结束对局）" }),
        ),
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

      h("h2", { text: "牌山种子" }),
      h(
        "div",
        { class: "settings-row" },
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

      ui.error ? h("div", { class: "alert", text: ui.error }) : null,
      h(
        "div",
        { class: "setup-actions" },
        h("button", {
          class: "btn primary big",
          text: ui.busy ? "建局中…" : "开始对局",
          attrs: { disabled: ui.busy },
          on: { click: () => void createSession() },
        }),
        ui.restoredFromUrl ? h("span", { class: "hint", text: "上一局已失效，请重新建局" }) : null,
      ),
    ),
    ui.portalSettingsOpen ? portalSettingsModal() : null,
  );
}
