/** Replay playback table view with isolated TableAnimState and bottom control dock. */

import { h } from "../../dom";
import { buildReplayFrame } from "../../game/timeline";
import { kyokuLabel, t } from "../../i18n";
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Eye,
  lucideEl,
  PanelRight,
  SkipBack,
  SkipForward,
  Zap,
} from "../../icons";
import { applyMotionVars } from "../../motion";
import {
  closeReplayFinal,
  confirmReplaySettlement,
  dismissReplaySettlement,
  openReplays,
  setReplayStep,
  toggleReplayAnalysisPanel,
  toggleReplayGodView,
  ui,
} from "../../store";
import type { GameState } from "../../types";
import { advisorOverlay, finalModal, settlementModal } from "../modals";
import { TableAnimState, tableView } from "../table";
import { replayAnalysisPanel } from "./analysis";

const replayAnim = new TableAnimState();
const replayNav = { key: "", step: -1, frameId: 0, animate: false };

export function replayView(): HTMLElement {
  const detail = ui.replayDetail;
  const frame = ui.replayFrame;
  if (!detail || !frame) {
    return h(
      "div",
      { class: "replays-page" },
      h("p", { class: "hint", text: ui.error || t("replay.loading") }),
      h("button", { class: "btn small", text: t("final.backList"), on: { click: () => void openReplays() } }),
    );
  }

  // Reserve space for the right analysis drawer and bottom dock so the hand and rivers are never obscured.
  const panelReserve = ui.replayAnalysisOpen ? 386 : 0;
  const availW = Math.max(320, window.innerWidth - panelReserve - 40);
  const availH = Math.max(240, window.innerHeight - 76);
  const scale = Math.max(0.2, Math.min(availW / 1440, availH / 810));
  const centerX = (window.innerWidth - panelReserve) / 2;
  const centerY = (window.innerHeight - 54) / 2;

  const replayReport =
    ui.replayAnalysis && ui.replayAnalysis.target_seat === ui.replayViewer
      ? ui.replayAnalysis
      : null;
  const replayDecision = replayReport?.decisions.find((d) => d.frame_step === ui.replayStep) ?? null;
  const replayAdvisor: GameState["advisor"] =
    replayReport && replayDecision
      ? {
          available: true,
          models: [
            {
              model_id: replayReport.model_id,
              label: replayReport.model_label,
              kind: replayDecision.belief ? "akafox" : "mortal",
              is_akafox: Boolean(replayDecision.belief),
              argmax: replayDecision.topk[0]?.action ?? 0,
              topk: replayDecision.topk,
              probs: [],
              mask: [],
              belief: replayDecision.belief ?? null,
              stance: replayDecision.stance ?? null,
            },
          ],
          belief: replayDecision.belief ?? null,
          stance: replayDecision.stance ?? null,
        }
      : {
          available: false,
          error: replayReport ? t("advisor.replayNotChoice") : t("advisor.replayNeedAnalysis"),
          models: [],
        };

  const syntheticState: GameState = {
    session_id: detail.id,
    status: "acting",
    step: frame.step,
    seed: detail.seed,
    length: detail.length,
    speed: "normal",
    god_view: ui.replayGodView,
    rule_set: "tenhou",
    rule_set_label: detail.rule_set_label,
    rules: { negative_points_continue: false },
    advisor_models: replayReport ? [replayReport.model_id] : [],
    human_seat: ui.replayViewer,
    seats: detail.seats,
    actors: frame.actor !== null && frame.actor !== undefined ? [frame.actor] : [],
    can_undo: false,
    can_redo: false,
    board: {
      ...frame.board,
      hidden: ui.replayGodView ? frame.board.hidden : undefined,
    },
    human_turn: null,
    advisor: replayAdvisor,
    settlement: frame.settlement,
    final_result: detail.final_result ?? null,
    last_events: [frame.event],
  };

  const replayKey = `${detail.id}:${ui.replayViewer}`;
  if (replayNav.key !== replayKey) {
    replayAnim.reset(replayKey);
    replayNav.key = replayKey;
    replayNav.step = frame.step;
    replayNav.frameId += 1;
    replayNav.animate = false;
  } else if (replayNav.step !== frame.step) {
    const isSingleForward = frame.step === replayNav.step + 1;
    if (!isSingleForward && frame.step === 0) {
      replayAnim.reset(replayKey);
    }
    replayNav.step = frame.step;
    replayNav.frameId += 1;
    replayNav.animate = isSingleForward;
  }

  const isFreshReplayFrame = replayNav.frameId !== replayAnim.lastRenderedFrameId;
  const replayPresFrame = buildReplayFrame(syntheticState, replayNav.frameId, replayNav.animate);
  const tableEl = h(
    "div",
    { class: "table" },
    tableView(syntheticState, {
      includeAdvisorBtn: true,
      frame: replayPresFrame,
      anim: replayAnim,
      isFreshFrame: isFreshReplayFrame,
    }),
  );
  replayAnim.lastRenderedFrameId = replayNav.frameId;
  tableEl.style.left = `${centerX}px`;
  tableEl.style.top = `${centerY}px`;
  tableEl.style.transform = `translate(-50%, -50%) scale(${scale})`;

  const kyokus = detail.kyokus;
  const curKyokuIdx = frame.kyoku_index;
  const curKyoku = kyokus[curKyokuIdx];
  const kStart = curKyoku?.start_step ?? 0;
  const kTotal =
    frame.kyoku_total_steps ??
    curKyoku?.step_count ??
    (curKyoku ? curKyoku.end_step - curKyoku.start_step + 1 : detail.total_steps);
  const kMax = Math.max(0, kTotal - 1);
  const kStep = frame.kyoku_step ?? Math.max(0, frame.step - kStart);

  const prevKyokuStep = curKyokuIdx > 0 ? kyokus[curKyokuIdx - 1].start_step : 0;
  const nextKyokuStep =
    curKyokuIdx + 1 < kyokus.length ? kyokus[curKyokuIdx + 1].start_step : detail.total_steps - 1;

  const report =
    ui.replayAnalysis && ui.replayAnalysis.target_seat === ui.replayViewer
      ? ui.replayAnalysis
      : null;
  const blunders = report
    ? report.decisions
        .filter((d) => d.severity === "blunder")
        .slice()
        .sort((a, b) => a.frame_step - b.frame_step)
    : [];
  const nextBlunder =
    blunders.find((d) => d.frame_step > ui.replayStep) ?? blunders[0] ?? null;

  const slider = h("input", {
    class: "slider",
    attrs: {
      type: "range",
      min: "0",
      max: String(kMax),
      value: String(kStep),
    },
    on: {
      change: (event) => void setReplayStep(kStart + Number((event.target as HTMLInputElement).value)),
    },
  }) as HTMLInputElement;
  slider.value = String(kStep);

  const hasNextKyoku = curKyokuIdx + 1 < kyokus.length;
  const settleOverlay =
    ui.replayFinalOpen && detail.final_result
      ? finalModal(syntheticState, {
          replay: true,
          onClose: closeReplayFinal,
          onReplayAgain: () => void setReplayStep(0),
        })
      : frame.settlement && ui.replaySettlementDismissedStep !== frame.step
        ? settlementModal(syntheticState, {
            replay: true,
            ackLabel: t("settle.ok"),
            hint: hasNextKyoku ? t("replay.hintNextKyoku") : t("replay.hintFinalRank"),
            onAck: confirmReplaySettlement,
            onClose: () => dismissReplaySettlement(frame.step),
          })
        : null;

  const goBackFromReplay = (): void => {
    if (history.state && (history.state as { from?: string }).from === "stats") {
      history.back();
      return;
    }
    void openReplays();
  };

  const root = h(
    "div",
    { class: "game replay-mode" },
    h("div", { class: "rail" }),
    tableEl,
    h(
      "div",
      { class: `ui-replay-dock${ui.replayAnalysisOpen ? " with-panel" : ""}` },
      h(
        "button",
        {
          class: "ui-dock-btn",
          title: t("common.back"),
          attrs: { type: "button", "aria-label": t("common.back") },
          on: { click: goBackFromReplay },
        },
        lucideEl(ArrowLeft, 16, 2),
      ),
      h("span", { class: "ui-dock-sep" }),
      h(
        "button",
        {
          class: "ui-dock-btn",
          title: t("replay.prevKyoku"),
          attrs: { type: "button", "aria-label": t("replay.prevKyoku"), disabled: curKyokuIdx <= 0 },
          on: { click: () => void setReplayStep(prevKyokuStep) },
        },
        lucideEl(SkipBack, 15, 1.9),
      ),
      h(
        "button",
        {
          class: "ui-dock-btn",
          title: t("replay.prevStep"),
          attrs: { type: "button", "aria-label": t("replay.prevStepAria"), disabled: frame.step <= 0 },
          on: { click: () => void setReplayStep(frame.step - 1) },
        },
        lucideEl(ChevronLeft, 17, 2),
      ),
      h(
        "div",
        { class: "ui-dock-slider-wrap" },
        slider,
        h("span", { class: "ui-dock-step", text: `${kyokuLabel(frame.kyoku_label)} · ${kStep}/${kMax}` }),
      ),
      h(
        "button",
        {
          class: "ui-dock-btn",
          title: t("replay.nextStep"),
          attrs: { type: "button", "aria-label": t("replay.nextStepAria"), disabled: frame.step >= detail.total_steps - 1 },
          on: { click: () => void setReplayStep(frame.step + 1) },
        },
        lucideEl(ChevronRight, 17, 2),
      ),
      h(
        "button",
        {
          class: "ui-dock-btn",
          title: t("replay.nextKyoku"),
          attrs: { type: "button", "aria-label": t("replay.nextKyoku"), disabled: curKyokuIdx + 1 >= kyokus.length },
          on: { click: () => void setReplayStep(nextKyokuStep) },
        },
        lucideEl(SkipForward, 15, 1.9),
      ),
      h("span", { class: "ui-dock-sep" }),
      nextBlunder
        ? h(
            "button",
            {
              class: "ui-dock-btn active",
              title: t("replay.nextBlunder"),
              attrs: { type: "button", "aria-label": t("replay.nextBlunderAria") },
              on: { click: () => void setReplayStep(nextBlunder.frame_step) },
            },
            lucideEl(Zap, 15, 1.9),
          )
        : null,
      h(
        "button",
        {
          class: `ui-dock-btn${ui.replayGodView ? " active" : ""}`,
          title: t("replay.godView"),
          attrs: { type: "button", "aria-label": t("replay.godViewAria") },
          on: { click: toggleReplayGodView },
        },
        lucideEl(Eye, 15, 1.9),
      ),
      h(
        "button",
        {
          class: `ui-dock-btn${ui.replayAnalysisOpen ? " active" : ""}`,
          title: t("replay.togglePanel"),
          attrs: { type: "button", "aria-label": t("replay.panelAria") },
          on: { click: toggleReplayAnalysisPanel },
        },
        lucideEl(PanelRight, 15, 1.9),
      ),
    ),
    replayAnalysisPanel(detail),
    ui.advisorOn && ui.advisorOpen ? advisorOverlay(syntheticState) : null,
    settleOverlay,
  );
  applyMotionVars(root, "normal");
  return root;
}
