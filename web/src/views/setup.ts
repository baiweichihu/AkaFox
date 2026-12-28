/** Welcome hub (1-B) and Cross-table Setup screen (2-A). */

import { cornerHelpBtn, cornerSettingsBtn, pageHeader } from "../components/shell";
import { h } from "../dom";
import { seatNameLabel, t, windShort } from "../i18n";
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
  toggleHomeSettings,
  togglePortalSettings,
  ui,
} from "../store";
import type { ModelSpec } from "../types";
import { homeSettingsModal, portalSettingsModal } from "./modals";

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
  if (candidates.length > 0) {
    const preferred =
      candidates.find((model) => /maplenet_v2_small_int8/i.test(model.model_id)) ??
      candidates.find((model) => /maplenet_v2/i.test(model.model_id)) ??
      candidates.find((model) => /akafox_maplenet|bc_best|iter_0100|mortal/i.test(model.model_id));
    return (preferred ?? candidates[0]).model_id;
  }
  const unusedNeural = models.find((model) => model.kind !== "heuristic" && !used.has(model.model_id));
  if (unusedNeural) return unusedNeural.model_id;
  const fallback =
    models.find((model) => model.kind === "akafox") ??
    models.find((model) => model.kind !== "heuristic") ??
    models[0];
  return fallback?.model_id ?? null;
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
      right: [
        cornerSettingsBtn(() => toggleHomeSettings(), t("common.settings")),
        cornerHelpBtn(() => openGuide("product"), t("welcome.about")),
      ],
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
            h("img", {
              class: "ui-brand-logo",
              attrs: { src: `${import.meta.env.BASE_URL}akafox-logo.svg`, alt: "AkaFox", draggable: "false" },
            }),
            "AkaFox",
            h("em", { text: "Playground" }),
          ),
          h("p", { class: "ui-brand-tagline", text: t("welcome.tagline") }),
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
                h("span", { class: "ui-hub-hero-title", text: t("welcome.startHero") }),
                h("span", { class: "ui-hub-hero-desc", text: t("welcome.startHeroDesc") }),
              ),
            ),
            heroArrow,
          ),
          h(
            "div",
            { class: "ui-hub-grid" },
            tile(History, t("welcome.replaysTitle"), t("welcome.replaysDesc"), () => void openReplays()),
            tile(BarChart3, t("welcome.statsTitle"), t("welcome.statsDesc"), () => void openStats()),
            tile(Calculator, t("welcome.toolsTitle"), t("welcome.toolsDesc"), () => openTools("tenpai")),
          ),
        ),
      ),
    ),
    ui.homeSettingsOpen ? homeSettingsModal() : null,
  );
}

// ------------------------------------------------------------------ 2-A Setup

const SEAT_REL_KEYS = ["setup.rel0", "setup.rel1", "setup.rel2", "setup.rel3"] as const;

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
          { value: "human", label: t("setup.kindHuman") },
          { value: "model", label: t("setup.kindModel") },
          { value: "tsumogiri", label: t("setup.kindTsumogiri") },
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
              label: `${seatNameLabel(model.label)} · ${
                model.kind === "akafox"
                  ? t("setup.kindAkafox")
                  : model.kind === "heuristic"
                    ? t("setup.kindHeuristic")
                    : model.kind === "other"
                      ? t("setup.kindOther")
                      : t("setup.kindMortal")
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
            h("span", { text: seat.kind === "human" ? t("setup.noteHuman") : t("setup.noteTsumogiri") }),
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
          h("span", { class: "ui-seat-wind", text: windShort(index) }),
          h("span", { class: "ui-seat-rel", text: t(SEAT_REL_KEYS[index]) }),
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
    h("span", { text: ui.busy ? t("setup.creating") : t("setup.startBtn") }),
  );

  return h(
    "div",
    { class: "ui-page" },
    pageHeader({
      title: t("setup.title"),
      onBack: () => exitToWelcome(),
      right: [cornerSettingsBtn(() => togglePortalSettings(), t("setup.settingsTitle"))],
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
          ui.restoredFromUrl ? h("span", { class: "ui-setup-hint", text: t("setup.expiredHint") }) : null,
        ),
      ),
      ui.error ? h("div", { class: "ui-alert", text: ui.error }) : null,
      h("p", { class: "ui-setup-hint", text: t("setup.footerHint") }),
    ),
    ui.portalSettingsOpen ? portalSettingsModal() : null,
  );
}
