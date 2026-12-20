/** Welcome hub (1-B) and Cross-table Setup screen (2-A). */

import { cornerHelpBtn, cornerSettingsBtn, pageHeader } from "../components/shell";
import { h } from "../dom";
import { WINDS } from "../format";
import {
  ArrowRight,
  BarChart3,
  Bot,
  Box,
  Calculator,
  History,
  lucideEl,
  Play,
  Swords,
  User,
} from "../icons";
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
    class: "ui-select",
    style: { width: "100%" },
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

// ------------------------------------------------------------------ 1-B Welcome

export function welcomeView(): HTMLElement {
  const heroIcon = h("span", { class: "ui-hub-hero-icon" });
  heroIcon.append(lucideEl(Swords, 22, 1.9));

  const heroArrow = h("span", { class: "ui-hub-hero-arrow" });
  heroArrow.append(lucideEl(ArrowRight, 20, 2));

  const tile = (
    icon: typeof History,
    title: string,
    desc: string,
    onClick: () => void,
  ): HTMLElement => {
    const iconBox = h("span", { class: "ui-hub-tile-icon" });
    iconBox.append(lucideEl(icon, 17, 1.9));
    return h(
      "button",
      { class: "ui-hub-tile", attrs: { type: "button" }, on: { click: onClick } },
      iconBox,
      h("span", { class: "ui-hub-tile-title", text: title }),
      h("span", { class: "ui-hub-tile-desc", text: desc }),
    );
  };

  return h(
    "div",
    { class: "ui-page" },
    pageHeader({
      borderless: true,
      right: [cornerHelpBtn(() => openGuide("product"), "关于与使用说明")],
    }),
    h(
      "main",
      { class: "ui-welcome-body" },
      h(
        "div",
        { class: "ui-welcome-inner" },
        h(
          "div",
          { class: "ui-brand" },
          h(
            "div",
            { class: "ui-brand-row" },
            h("span", { class: "ui-brand-dot" }),
            "AkaFox",
            h("em", { text: "Playground" }),
          ),
          h("p", { class: "ui-brand-tagline", text: "立直麻将对弈实验室 · 复盘评分 · 计算工具" }),
        ),
        h(
          "div",
          { class: "ui-hub" },
          h(
            "button",
            { class: "ui-hub-hero", attrs: { type: "button" }, on: { click: () => enterSetup() } },
            h(
              "div",
              { class: "ui-hub-hero-left" },
              heroIcon,
              h(
                "div",
                {},
                h("span", { class: "ui-hub-hero-title", text: "开始新对局" }),
                h("span", { class: "ui-hub-hero-desc", text: "四席自由编排 · 人机对弈 · 实时 AI 分析与上帝视角" }),
              ),
            ),
            heroArrow,
          ),
          h(
            "div",
            { class: "ui-hub-grid" },
            tile(History, "历史牌谱", "自动存档与 MJAI 导入，逐手复盘并生成 S–F 评分。", () => void openReplays()),
            tile(BarChart3, "数据统计", "本地人类对局的和了、放铳、立直、默听与顺位。", () => void openStats()),
            tile(Calculator, "实用工具箱", "13/14 张听牌向听计算，含副露与宝牌番符算点。", () => openTools("tenpai")),
          ),
        ),
      ),
    ),
  );
}

// ------------------------------------------------------------------ 2-A Setup

const SEAT_REL_LABEL = ["自家", "下家", "对家", "上家"];

export function setupView(): HTMLElement {
  if (ui.draft.seats.every((seat) => seat.kind !== "model" || seat.model_id === null)) {
    seedDefaults();
  }
  ensureRuleDefaults();
  const models = ui.config?.models ?? [];
  const draft = ui.draft;

  const seatCards = draft.seats.map((seat, index) => {
    const kindIcon = seat.kind === "human" ? User : seat.kind === "model" ? Bot : Box;
    const badgeIcon = h("span", {
      style: { display: "inline-flex", color: "var(--ui-fg-subtle)" },
    });
    badgeIcon.append(lucideEl(kindIcon, 15, 1.9));

    const setKind = (value: "human" | "model" | "tsumogiri"): void => {
      seat.kind = value;
      if (value === "human") {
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
    };

    const seg = h(
      "div",
      { class: "ui-seat-seg" },
      ...(
        [
          { value: "human", label: "人类" },
          { value: "model", label: "模型" },
          { value: "tsumogiri", label: "摸切" },
        ] as const
      ).map((opt) =>
        h("button", {
          class: seat.kind === opt.value ? "on" : "",
          text: opt.label,
          attrs: {
            type: "button",
            disabled: opt.value === "model" && models.length === 0 && seat.kind !== "model",
          },
          on: { click: () => setKind(opt.value) },
        }),
      ),
    );

    const modelRow =
      seat.kind === "model"
        ? selectEl(
            models.map((model) => ({
              value: model.model_id,
              label: `${model.label} · ${
                model.kind === "akafox"
                  ? "AkaFox"
                  : model.kind === "heuristic"
                    ? "启发式"
                    : model.kind === "other"
                      ? "导入"
                      : "Mortal"
              }`,
            })),
            seat.model_id ?? "",
            (value) => {
              seat.model_id = value;
            },
          )
        : h(
            "div",
            { class: "ui-seat-note" },
            lucideEl(seat.kind === "human" ? User : Box, 14, 1.8),
            h("span", { text: seat.kind === "human" ? "你亲自下场操作" : "永远摸切不鸣牌" }),
          );

    return h(
      "div",
      { class: `ui-seat-card ui-seat-pos-${index}${seat.kind === "human" ? " is-human" : ""}` },
      h(
        "div",
        { class: "ui-seat-head" },
        h(
          "div",
          { class: "ui-seat-wind-wrap" },
          h("span", { class: "ui-seat-wind", text: WINDS[index] }),
          h("span", { class: "ui-seat-rel", text: SEAT_REL_LABEL[index] }),
        ),
        badgeIcon,
      ),
      seg,
      modelRow,
    );
  });

  const startBtn = h(
    "button",
    {
      class: "ui-btn primary lg",
      attrs: { type: "button", disabled: ui.busy },
      on: { click: () => void createSession() },
    },
    lucideEl(Play, 16, 2),
    h("span", { text: ui.busy ? "建局中…" : "开始对局" }),
  );

  return h(
    "div",
    { class: "ui-page" },
    pageHeader({
      title: "开始新对局",
      onBack: () => exitToWelcome(),
      right: [cornerSettingsBtn(() => togglePortalSettings(), "规则与对局设置")],
    }),
    h(
      "main",
      { class: "ui-setup-body" },
      h(
        "div",
        { class: "ui-setup-cross" },
        ...seatCards,
        h(
          "div",
          { class: "ui-setup-center" },
          startBtn,
          ui.restoredFromUrl ? h("span", { class: "ui-setup-hint", text: "上一局已失效，请重新建局" }) : null,
        ),
      ),
      ui.error ? h("div", { class: "ui-alert", text: ui.error }) : null,
      h("p", { class: "ui-setup-hint", text: "规则、对局速度与模型库请在右上角设置中调整" }),
    ),
    ui.portalSettingsOpen ? portalSettingsModal() : null,
  );
}
