/** End-of-game final ranking modal. */

import { formatScore, h } from "../../dom";
import { ruleSetLabel, seatNameLabel, t } from "../../i18n";
import { backToSetup, createSession, openReplays, ui } from "../../store";
import type { GameState } from "../../types";

export interface FinalModalOptions {
  replay?: boolean;
  onClose?: () => void;
  onReplayAgain?: () => void;
}

export function finalModal(state: GameState, opts?: FinalModalOptions): HTMLElement | null {
  const result = state.final_result;
  if (!result || (state.settlement && !opts?.replay)) return null;
  const round =
    result.length === 1 ? t("length.1Full") : result.length === 4 ? t("length.4Full") : t("length.8Short");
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
          h("span", { class: "settle-round", text: t("final.title") }),
          h("span", { class: "settle-meta", text: `${ruleSetLabel(result.rule_set_label)} · ${round}` }),
        ),
        h(
          "div",
          { class: "row" },
          h("b", { class: "settle-kind hora", text: t("final.ended") }),
          opts?.onClose
            ? h("button", {
                class: "icon-btn",
                text: "×",
                title: t("settle.hideTip"),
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
              h("span", { class: `final-rank ${medal}`, text: t("final.rank", { n: entry.rank }) }),
              h(
                "div",
                { class: "final-seat" },
                h("b", { class: "final-name", text: seatNameLabel(entry.label) }),
                h("span", {
                  class: "final-role",
                  text:
                    seat?.kind === "human"
                      ? t("game.roleHuman")
                      : seat?.kind === "tsumogiri"
                        ? t("game.roleTsumogiri")
                        : (seat?.model_id ?? "").startsWith("heuristic:")
                          ? t("game.roleHeuristic")
                          : t("game.roleAI"),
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
        h("span", { class: "muted", text: t("final.startPts", { pts: formatScore(result.starting_points) }) }),
        opts?.replay
          ? h(
              "div",
              { class: "final-actions" },
              h("button", {
                class: "btn small",
                text: t("final.backList"),
                on: { click: () => void openReplays() },
              }),
              opts.onReplayAgain
                ? h("button", {
                    class: "btn small",
                    text: t("final.replayStart"),
                    on: { click: () => opts.onReplayAgain?.() },
                  })
                : null,
              h("button", {
                class: "btn primary",
                text: t("final.viewTable"),
                on: { click: () => opts.onClose?.() },
              }),
            )
          : h(
              "div",
              { class: "final-actions" },
              h("button", {
                class: "btn small",
                text: t("final.replays"),
                on: { click: () => void openReplays() },
              }),
              h("button", {
                class: "btn small",
                text: t("final.backSetup"),
                on: { click: () => backToSetup() },
              }),
              h("button", {
                class: "btn primary",
                text: ui.busy ? t("setup.creating") : t("final.playAgain"),
                attrs: { disabled: ui.busy },
                on: { click: () => void createSession() },
              }),
            ),
      ),
    ),
  );
}
