/** In-game table settings modal and portal pre-game settings modal. */

import { closeOverlayAnimated } from "../../components/shell";
import { h } from "../../dom";
import {
  getLocale,
  type Locale,
  LOCALE_OPTIONS,
  ruleSetLabel,
  seatNameLabel,
  setLocale,
  speedLabel,
  t,
} from "../../i18n";
import { riichiStickSvg } from "../../icons";
import {
  applySettings,
  cancelSettings,
  closeHomeSettings,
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
      h("span", { text: t("settings.wallOrder") }),
      h("b", { text: `${hidden.yama.length}${t("common.tilesUnit")}` }),
    ),
    h(
      "div",
      { class: "wall-strip" },
      ...next.map((tile) => tileEl(tile, { size: "mini" })),
      hidden.yama.length > next.length ? h("span", { class: "muted", text: "…" }) : null,
    ),
    row(t("settings.wallRinshan"), hidden.rinshan, "rinshan"),
    row(t("settings.wallUra"), hidden.ura_indicators, "ura"),
    row(t("settings.wallRemDora"), hidden.dora_indicators_remaining, "dim"),
  );
}

export function settingsModal(state: GameState): HTMLElement {
  const speeds = (ui.config?.speeds ?? ["instant", "fast", "normal", "slow"]).map((speed) => ({
    value: speed,
    label: speedLabel(speed),
  }));
  const seed = state.seed ? `${state.seed[0]} / ${state.seed[1]}` : t("settings.seedRandom");
  const draft = ui.settingsDraft ?? {
    speed: state.speed,
    tsumogiriTint: ui.tsumogiriTint,
    showCalledShadow: ui.showCalledShadow,
    keyboardEnabled: ui.keyboardEnabled,
    locale: getLocale(),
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
        h("h3", { text: t("settings.tableTitle") }),
        state.paused ? h("span", { class: "badge call-note", text: t("settings.aiPaused") }) : null,
        h("button", {
          class: "icon-btn",
          text: "×",
          title: t("settings.cancelClose"),
          on: { click: () => void cancelSettings() },
        }),
      ),
      h(
        "div",
        { class: "modal-body" },
        section(
          t("settings.secControl"),
          h(
            "div",
            { class: "row" },
            h("span", { text: t("settings.rule") }),
            h("span", { class: "muted", text: ruleSetLabel(state.rule_set_label) }),
            state.rules.negative_points_continue
              ? h("span", { class: "badge call-note", text: t("settings.negContinueBadge") })
              : null,
          ),
          h(
            "div",
            { class: "row" },
            h("span", { text: t("settings.aiSpeed") }),
            segmented(speeds, draft.speed, (value) => updateSettingsDraft({ speed: value })),
          ),
          switchRow(t("settings.tsumogiriTint"), draft.tsumogiriTint, (value) =>
            updateSettingsDraft({ tsumogiriTint: value }),
          ),
          switchRow(t("settings.calledShadow"), draft.showCalledShadow, (value) =>
            updateSettingsDraft({ showCalledShadow: value }),
          ),
          switchRow(t("settings.keyboard"), draft.keyboardEnabled, (value) =>
            updateSettingsDraft({ keyboardEnabled: value }),
          ),
          h(
            "div",
            { class: "row" },
            h("span", { text: t("common.language") }),
            segmented(
              LOCALE_OPTIONS.map((o) => ({ value: o.value, label: o.label })),
              draft.locale,
              (value) => updateSettingsDraft({ locale: value as Locale }),
            ),
          ),
        ),
        section(
          t("settings.secLogSeed"),
          h(
            "div",
            { class: "row" },
            h("span", { class: "muted", text: t("settings.wallSeed") }),
            h("code", {
              class: "seed",
              text: seed,
              title: t("settings.clickCopy"),
              on: {
                click: () => {
                  void navigator.clipboard?.writeText(seed);
                  toast(t("toast.seedCopied"));
                },
              },
            }),
            h("button", { class: "btn small", text: t("settings.exportMjai"), on: { click: () => void downloadLog() } }),
          ),
        ),
        state.god_view && state.board.hidden
          ? section(t("settings.secWall"), wallView(state.board.hidden))
          : null,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        stick,
        h("span", { class: "muted", text: t("settings.session") }),
        h("code", { class: "seed", text: state.session_id }),
        h(
          "div",
          { class: "modal-foot-actions" },
          h("button", {
            class: "btn small ghost",
            text: t("common.cancel"),
            on: { click: () => void cancelSettings() },
          }),
          h("button", {
            class: "btn small primary",
            text: t("settings.apply"),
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

let homeLocaleDraft: Locale | null = null;

export function discardHomeSettingsDraft(): void {
  homeLocaleDraft = null;
}

export function homeSettingsModal(): HTMLElement {
  if (!homeLocaleDraft) homeLocaleDraft = getLocale();
  let overlay!: HTMLElement;
  const closeDiscard = () =>
    closeOverlayAnimated(overlay, () => {
      homeLocaleDraft = null;
      closeHomeSettings();
    });
  const confirmSave = () =>
    closeOverlayAnimated(overlay, () => {
      if (homeLocaleDraft) setLocale(homeLocaleDraft);
      homeLocaleDraft = null;
      closeHomeSettings();
    });

  overlay = h(
    "div",
    {
      class: `overlay home-settings-overlay${ui.overlayAnimate ? " modal-enter" : ""}`,
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) closeDiscard();
        },
      },
    },
    h(
      "div",
      { class: "modal settings-modal", style: { width: "460px", maxWidth: "calc(100vw - 32px)" } },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: t("settings.portalTitle") }),
        h("button", { class: "icon-btn", text: "×", title: t("common.closeEsc"), on: { click: closeDiscard } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        section(
          t("common.language"),
          h(
            "div",
            { class: "row" },
            segmented(
              LOCALE_OPTIONS.map((o) => ({ value: o.value, label: o.label })),
              homeLocaleDraft,
              (value) => {
                homeLocaleDraft = value as Locale;
                schedule();
              },
            ),
          ),
        ),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "ui-btn sm ghost", text: t("common.cancel"), attrs: { type: "button" }, on: { click: closeDiscard } }),
        h("button", { class: "ui-btn sm primary", text: t("common.confirm"), attrs: { type: "button" }, on: { click: confirmSave } }),
      ),
    ),
  );
  return overlay;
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
        h("h3", { text: t("settings.portalTitle") }),
        h("button", { class: "icon-btn", text: "×", title: t("common.closeEsc"), on: { click: closeDiscard } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        section(
          t("settings.secRule"),
          h("p", {
            class: "hint",
            text: t("settings.ruleLockedHint"),
          }),
          switchRow(t("settings.negContinueSwitch"), negativeContinue, (value) => {
            draft.negativeContinue = value;
            schedule();
          }),
        ),
        section(
          t("settings.secGame"),
          h(
            "div",
            { class: "row" },
            h(
              "label",
              { class: "field" },
              h("span", { text: t("settings.length") }),
              portalSelect(
                [
                  { value: "8", label: t("length.8Full") },
                  { value: "4", label: t("length.4Full") },
                  { value: "1", label: t("length.1") },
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
              h("span", { text: t("settings.speed") }),
              portalSelect(
                (ui.config?.speeds ?? ["instant", "fast", "normal", "slow"]).map((speed) => ({
                  value: speed,
                  label: speedLabel(speed),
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
              h("span", { text: t("settings.initGodView") }),
            ),
          ),
        ),
        section(
          t("settings.secSeed"),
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
              h("span", { text: t("settings.fixSeed") }),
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
                  placeholder: t("settings.seedPlaceholder"),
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
          t("settings.secModels"),
          h(
            "div",
            { class: "row" },
            h("span", { class: "muted", text: t("settings.modelsHint", { n: models.length }) }),
            h("button", {
              class: "btn small",
              text: ui.busy ? t("settings.scanning") : t("settings.rescan"),
              attrs: { disabled: ui.busy },
              on: { click: () => void refreshModels() },
            }),
          ),
          models.length === 0
            ? h("p", { class: "hint", text: t("settings.noModels") })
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
                    h("span", { class: "model-label", text: seatNameLabel(model.label) }),
                    h("span", { class: "model-size", text: `${model.size_mb} MB` }),
                  ),
                ),
              ),
        ),
        section(
          t("settings.secTips"),
          h("p", {
            class: "hint",
            text: t("settings.portalTips"),
          }),
        ),
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", { class: "ui-btn sm ghost", text: t("common.cancel"), attrs: { type: "button" }, on: { click: closeDiscard } }),
        h("button", { class: "ui-btn sm primary", text: t("common.confirm"), attrs: { type: "button" }, on: { click: confirmSave } }),
      ),
    ),
  );
  return overlay;
}
