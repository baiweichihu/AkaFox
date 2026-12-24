/** End-of-game final ranking modal. */

import { formatScore, h } from "../../dom";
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
  const round = result.length === 1 ? "一局戦" : result.length === 4 ? "東風戦" : "半庄戦";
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
