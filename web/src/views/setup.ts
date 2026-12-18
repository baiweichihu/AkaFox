/** Pre-game screen: four seats, rules and seed. */

import { h } from "../dom";
import { WINDS } from "../format";
import { gearIconSvg, helpIconSvg } from "../icons";
import {
  createSession,
  enterSetup,
  exitToWelcome,
  openGuide,
  openReplays,
  openStats,
  openTools,
  schedule,
  togglePortalSettings,
  ui,
} from "../store";
import type { ModelSpec } from "../types";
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

function ensureRuleDefaults(): void {
  if (ui.draft.ruleSet) return;
  ui.draft.ruleSet = ui.config?.default_rule_set ?? "tenhou";
  const preset = ui.config?.rule_sets.find((entry) => entry.id === ui.draft.ruleSet);
  ui.draft.rules = {
    negative_points_continue: Boolean(preset?.rules.negative_points_continue),
  };
}

export function welcomeView(): HTMLElement {
  const helpBtn = h("button", {
    class: "sq-btn portal-top-icon",
    title: "关于与使用说明",
    attrs: { "aria-label": "说明" },
    on: { click: () => openGuide("product") },
  });
  helpBtn.innerHTML = helpIconSvg(19);

  return h(
    "div",
    { class: "welcome" },
    helpBtn,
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
      h("p", { class: "welcome-tagline", text: "立直麻将对局实验室 · 人机对弈 · 上帝视角 · 复盘评分" }),
      h(
        "div",
        { class: "welcome-hub welcome-hub-4" },
        h(
          "button",
          { class: "hub-card primary", on: { click: () => enterSetup() } },
          h("span", { class: "hub-title", text: "开始新对局" }),
          h("span", { class: "hub-desc", text: "自由编排四家人类 / AkaFox / Mortal / 启发式座位，实局切磋与实时参谋。" }),
        ),
        h(
          "button",
          { class: "hub-card", on: { click: () => void openReplays() } },
          h("span", { class: "hub-title", text: "历史牌谱与复盘" }),
          h("span", { class: "hub-desc", text: "自动记录完赛牌谱或导入 MJAI 牌谱，逐手对比 AI 决策并生成综合评分。" }),
        ),
        h(
          "button",
          { class: "hub-card", on: { click: () => void openStats() } },
          h("span", { class: "hub-title", text: "数据统计" }),
          h("span", { class: "hub-desc", text: "汇总本地完赛人类对局的和了、荣和、自摸、立直、副露、默听、顺位与评分。" }),
        ),
        h(
          "button",
          { class: "hub-card", on: { click: () => openTools("tenpai") } },
          h("span", { class: "hub-title", text: "实用工具箱" }),
          h("span", { class: "hub-desc", text: "13/14 张听牌与向听数计算、含副露与宝牌的和牌番符算点。" }),
        ),
      ),
    ),
  );
}

export function setupView(): HTMLElement {
  if (ui.draft.seats.every((seat) => seat.kind !== "model" || seat.model_id === null)) {
    seedDefaults();
  }
  ensureRuleDefaults();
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
              label: `${model.label} · ${
                model.kind === "akafox" ? "AkaFox" : model.kind === "heuristic" ? "启发式" : "Mortal"
              }`,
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

  const setupSettingsBtn = h("button", {
    class: "sq-btn portal-top-icon",
    title: "设置 · 规则 · 对局",
    attrs: { "aria-label": "设置" },
    on: { click: () => togglePortalSettings() },
  });
  setupSettingsBtn.innerHTML = gearIconSvg(18);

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
    setupSettingsBtn,
    h(
      "div",
      { class: "setup-card" },
      h("div", { class: "brand" }, h("span", { class: "brand-mark" }), "AkaFox ", h("em", { text: "Playground" })),
      h("p", { class: "sub", text: "四席自由编排 · 人类下场 · 上帝视角 · 多模型参谋" }),
      h("p", { class: "hint", text: "规则、对局设置与模型库请在右上角「设置」中调整。" }),

      h("h2", { text: "座次" }),
      h("div", { class: "seat-grid" }, ...seatCards),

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
