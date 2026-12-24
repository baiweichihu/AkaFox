/** Translucent AI analysis overlay (decision probabilities + opponent wait belief table). */

import { h } from "../../dom";
import { seatWind } from "../../format";
import { actionKindLabel, backendActionLabel, seatNameLabel, t } from "../../i18n";
import { arrowLeftIconSvg, gearIconSvg } from "../../icons";
import {
  setAdvisorModels,
  setAdvisorSettingsOpen,
  toggleAdvisor,
  toggleAdvisorSettings,
  ui,
} from "../../store";
import { actionTileName, tileEl, TILE_NAMES } from "../../tiles";
import type { GameState, PolicyEval } from "../../types";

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
    return { score: 0, level: "low", label: t("advisor.confLow") };
  }
  let entropy = 0;
  for (const w of waits) {
    if (w > 0) {
      const p = w / sum;
      entropy -= p * Math.log(p);
    }
  }
  const score = Math.max(0, Math.min(1, 1 - entropy / LN_34));
  if (score >= 0.55) return { score, level: "high", label: t("advisor.confHigh") };
  if (score >= 0.3) return { score, level: "mid", label: t("advisor.confMid") };
  return { score, level: "low", label: t("advisor.confLow") };
}

function advisorBarRow(
  iconOrLabel: HTMLElement,
  prob: number,
  variant: "decision" | "belief" = "decision",
): HTMLElement {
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
      h("span", { class: "adv-key-label", text: t("game.callChi") }),
      ...(consumed && consumed.length
        ? consumed.map((tName) => tileEl(tName, { size: "mini" }))
        : []),
    );
  }
  const locText = actionKindLabel(kind) !== kind ? actionKindLabel(kind) : backendActionLabel(label);
  return h("span", { class: "adv-key-label", text: locText });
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
    (selectedModelId ? selectedModelId : t("advisor.noModel"));

  const primaryModel: PolicyEval | null =
    payload?.available && payload.models?.length ? payload.models[0] : null;

  const backBtn = h("button", {
    class: "sq-btn adv-top-btn",
    title: t("advisor.backTable"),
    attrs: { "aria-label": t("common.back") },
    on: { click: () => toggleAdvisor() },
  });
  backBtn.innerHTML = arrowLeftIconSvg(18);

  const gearBtn = h("button", {
    class: `sq-btn adv-top-btn${ui.advisorSettingsOpen ? " on" : ""}`,
    title: t("advisor.switchModel"),
    attrs: { "aria-label": t("common.settings") },
    on: { click: () => toggleAdvisorSettings() },
  });
  gearBtn.innerHTML = gearIconSvg(18);

  const modelPopover = ui.advisorSettingsOpen
    ? h(
        "div",
        { class: "adv-model-popover" },
        h("div", { class: "adv-popover-title", text: t("advisor.pickModelTitle") }),
        availableModels.length === 0
          ? h("p", { class: "hint", text: t("advisor.noNonHeuristic") })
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
                  h("span", { class: "adv-model-name", text: seatNameLabel(model.label) }),
                  h("em", {
                    class: "adv-model-kind",
                    text: model.kind === "akafox" ? t("advisor.withBelief") : t("advisor.policyOnly"),
                  }),
                );
              }),
            ),
      )
    : null;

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
    leftContent = h("p", { class: "adv-empty", text: t("advisor.noModelsBody") });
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
      text: state.status === "ended" ? t("advisor.gameEnded") : t("advisor.loading"),
    });
  } else {
    const reason = payload.error
      ? t("advisor.inferFailed", { err: payload.error })
      : t("advisor.waitFirstTurn");
    leftContent = h("p", { class: "adv-empty", text: reason });
  }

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
      h("p", { class: "adv-empty", text: t("advisor.noBeliefModel") }),
    );
  } else if (!belief) {
    rightContent = h("div", { class: "adv-table-wrap" });
  } else {
    const relLabels = ["", t("setup.rel1"), t("setup.rel2"), t("setup.rel3")];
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
            h("span", { class: "adv-seat-text", text: seatNameLabel(seat?.label ?? `P${oppPid}`) }),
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
              title: t("advisor.confTip"),
              text: t("advisor.confBadge", { level: conf.label, pct: Math.round(conf.score * 100) }),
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
            : [h("span", { class: "adv-bt-none", text: t("advisor.noWaits") })]),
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
        h("b", { text: t("advisor.title") }),
        h("span", { text: seatNameLabel(selectedModelLabel) }),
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
          h("h4", { text: t("advisor.leftTitle") }),
          h(
            "div",
            { class: "adv-pane-notes" },
            isStaleDecision ? h("span", { class: "adv-pane-note", text: t("advisor.staleNote") }) : null,
            showCallOnly ? h("span", { class: "adv-pane-note", text: t("advisor.callOnlyNote") }) : null,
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
          h("h4", { text: t("advisor.rightTitle") }),
          h("span", { class: "adv-pane-note", text: t("advisor.rightNote") }),
        ),
        rightContent,
      ),
    ),
  );
}
