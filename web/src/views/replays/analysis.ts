/** Replay right-hand AI review panel (split into Game Overview and Current Kyoku sections). */

import { h } from "../../dom";
import { WINDS } from "../../format";
import {
  runReplayAnalysis,
  schedule,
  setReplayStep,
  setReplayViewer,
  toggleReplayAnalysisPanel,
  ui,
} from "../../store";
import type {
  ReplayAnalysisReport,
  ReplayDecision,
  ReplayDetail,
  ReplayKyokuRating,
} from "../../types";

const pct = (p: number): string => `${Math.round(p * 100)}%`;

const SEVERITY_LABEL: Record<string, string> = {
  match: "一致",
  good: "佳手",
  questionable: "疑问手",
  blunder: "恶手",
};

function severityBadge(severity: string): HTMLElement {
  return h("span", {
    class: `sev-badge sev-${severity}`,
    text: SEVERITY_LABEL[severity] ?? severity,
  });
}

function decisionKyokuStep(decision: ReplayDecision, detail: ReplayDetail): number {
  if (typeof decision.kyoku_step === "number") return decision.kyoku_step;
  const kStart = detail.kyokus[decision.kyoku_index]?.start_step ?? 0;
  return Math.max(0, decision.frame_step - kStart);
}

function averageOpeningScore(detail: ReplayDetail, viewer: number): number | null {
  let sum = 0;
  let count = 0;
  for (const k of detail.kyokus) {
    const val = k.opening_hand_scores?.[viewer];
    if (typeof val === "number" && Number.isFinite(val)) {
      sum += val;
      count += 1;
    }
  }
  return count > 0 ? Math.round((sum / count) * 10) / 10 : null;
}

let kyokuDropdownOpen = false;
let savedReplayPanelScrollTop = 0;
let blunderScope: "kyoku" | "all" = "kyoku";
let lastReplayPanelId = "";

function kyokuDropdownWidget(
  detail: ReplayDetail,
  ratingMap: Map<number, ReplayKyokuRating>,
  curKyokuIdx: number,
): HTMLElement | null {
  if (detail.kyokus.length === 0) return null;
  const cur = detail.kyokus[curKyokuIdx] ?? detail.kyokus[0];

  const deltaSummaryLines = (kIdx: number): HTMLElement[] => {
    const startScores =
      kIdx === 0
        ? [25000, 25000, 25000, 25000]
        : (detail.kyokus[kIdx - 1]?.scores ?? [25000, 25000, 25000, 25000]);
    const endScores = detail.kyokus[kIdx]?.scores ?? detail.scores ?? [];
    if (startScores.length !== 4 || endScores.length !== 4) return [];
    const changes = [0, 1, 2, 3]
      .map((pid) => ({
        pid,
        label: detail.seats[pid]?.label ?? `P${pid}`,
        delta: (endScores[pid] ?? 0) - (startScores[pid] ?? 0),
      }))
      .filter((c) => c.delta !== 0)
      .sort((a, b) => b.delta - a.delta);
    if (changes.length === 0) {
      return [h("div", { class: "ui-kd-settle-row muted", text: "流局 · 无点数变化" })];
    }
    return changes.map((c) =>
      h(
        "div",
        { class: "ui-kd-settle-row" },
        h("span", { class: "ui-kd-name", text: c.label }),
        h("span", {
          class: `ui-kd-pts ${c.delta > 0 ? "win" : "loss"}`,
          text: `${c.delta > 0 ? "+" : ""}${c.delta}`,
        }),
      ),
    );
  };

  const trigger = h(
    "button",
    {
      class: `ui-kd-trigger${kyokuDropdownOpen ? " open" : ""}`,
      attrs: { type: "button" },
      on: {
        click: () => {
          kyokuDropdownOpen = !kyokuDropdownOpen;
          schedule();
        },
      },
    },
    h("span", { class: "ui-kd-cur-label", text: cur.label }),
    h("span", { class: "ui-kd-caret", text: kyokuDropdownOpen ? "▲" : "▼" }),
  );

  const menu = kyokuDropdownOpen
    ? h(
        "div",
        { class: "ui-kd-menu" },
        ...detail.kyokus.map((k) => {
          const r = ratingMap.get(k.index);
          return h(
            "button",
            {
              class: `ui-kd-item${k.index === curKyokuIdx ? " active" : ""}`,
              attrs: { type: "button" },
              on: {
                click: () => {
                  kyokuDropdownOpen = false;
                  void setReplayStep(k.start_step);
                },
              },
            },
            h(
              "div",
              { class: "ui-kd-item-head" },
              h("b", { text: k.label }),
              r
                ? h("span", {
                    class: `ui-badge${r.total_decisions > 0 ? ` grade-${r.grade.toLowerCase()}` : ""}`,
                    text: r.total_decisions > 0 ? `${r.grade} · ${r.rating}分 · 恶手${r.blunder_count}` : "—",
                  })
                : null,
            ),
            h("div", { class: "ui-kd-settle-list" }, ...deltaSummaryLines(k.index)),
          );
        }),
      )
    : null;

  return h("div", { class: "ui-kd-wrap" }, trigger, menu);
}

export function replayAnalysisPanel(detail: ReplayDetail): HTMLElement | null {
  if (!ui.replayAnalysisOpen) return null;
  if (lastReplayPanelId !== detail.id) {
    lastReplayPanelId = detail.id;
    blunderScope = "kyoku";
    kyokuDropdownOpen = false;
    savedReplayPanelScrollTop = 0;
  }

  const models = ui.config?.models ?? [];
  const report: ReplayAnalysisReport | null =
    ui.replayAnalysis && ui.replayAnalysis.target_seat === ui.replayViewer
      ? ui.replayAnalysis
      : null;

  // Prefer MapleNet bc_best by default for human replay analysis.
  const defaultModelId =
    report?.model_id ??
    models.find((m) => /bc_best/i.test(m.model_id))?.model_id ??
    models.find((m) => m.kind === "akafox")?.model_id ??
    models.find((m) => m.kind === "mortal")?.model_id ??
    models[0]?.model_id ??
    "";

  const modelSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (const m of models) {
    const opt = h("option", { text: m.label }) as HTMLOptionElement;
    opt.value = m.model_id;
    if (m.model_id === defaultModelId) opt.selected = true;
    modelSelect.append(opt);
  }

  const viewerName = `${WINDS[ui.replayViewer]} · ${detail.seats[ui.replayViewer]?.label ?? `P${ui.replayViewer}`}`;
  const viewerSeat = detail.seats[ui.replayViewer];
  const isHumanViewer = viewerSeat?.kind === "human";

  const seatPills = h(
    "div",
    { class: "replay-seat-tabs" },
    ...[0, 1, 2, 3].map((pid) => {
      const label = detail.seats[pid]?.label ?? `P${pid}`;
      return h("button", {
        class: `seat-tab${pid === ui.replayViewer ? " active" : ""}`,
        text: `${WINDS[pid]} · ${label}`,
        on: {
          click: () => {
            if (pid !== ui.replayViewer) void setReplayViewer(pid);
          },
        },
      });
    }),
  );

  const curKyokuIdx = ui.replayFrame?.kyoku_index ?? 0;
  const curKyokuMeta = detail.kyokus[curKyokuIdx];
  const avgOpening = averageOpeningScore(detail, ui.replayViewer);
  const curOpening = curKyokuMeta?.opening_hand_scores?.[ui.replayViewer] ?? null;

  const ratingMap = new Map<number, ReplayKyokuRating>();
  for (const r of report?.kyoku_ratings ?? []) {
    ratingMap.set(r.kyoku_index, r);
  }
  const curKyokuRating = isHumanViewer ? (ratingMap.get(curKyokuIdx) ?? null) : null;

  const allBlunders = report
    ? report.decisions
        .filter((d) => d.severity === "blunder")
        .slice()
        .sort((a, b) => a.frame_step - b.frame_step)
    : [];
  const kyokuBlunders = allBlunders.filter((d) => d.kyoku_index === curKyokuIdx);
  const visibleBlunders = blunderScope === "kyoku" ? kyokuBlunders : allBlunders;

  // ------------------------------------------------------- Section 1: Game Overview
  const gameSection = h(
    "section",
    { class: "ui-rp-section" },
    h("div", { class: "ui-rp-section-title", text: "整局概览" }),
    isHumanViewer
      ? h(
          "div",
          { class: "row" },
          modelSelect,
          h("button", {
            class: "btn small primary",
            text: ui.replayAnalyzing ? "分析中…" : report ? "切换考官" : "分析当前视角",
            attrs: { disabled: ui.replayAnalyzing || models.length === 0 },
            on: {
              click: () => void runReplayAnalysis(modelSelect.value, ui.replayViewer, false),
            },
          }),
        )
      : null,
    isHumanViewer && report
      ? h(
          "div",
          { class: "ui-rp-summary" },
          h("div", { class: `ui-rp-grade grade-${report.grade.toLowerCase()}`, text: report.grade }),
          h(
            "div",
            { class: "ui-rp-metrics" },
            h("span", {}, h("b", { text: `${report.rating}` }), " / 100"),
            h("span", {}, "一致率 ", h("b", { text: `${Math.round(report.match_rate * 100)}%` })),
            h("span", {}, "恶手 ", h("b", { text: String(report.blunder_count) })),
            avgOpening !== null
              ? h("span", {}, "平均初始手牌 ", h("b", { class: "ui-opening-inline", text: avgOpening.toFixed(1) }))
              : null,
          ),
        )
      : h(
          "div",
          { class: "ui-kyoku-card" },
          h("div", {
            class: "ui-kyoku-hint",
            text: isHumanViewer ? "选择考官模型并点击分析。" : "非人类视角不提供 AI 复盘评分",
          }),
          avgOpening !== null
            ? h(
                "div",
                { class: "ui-kyoku-stat-row" },
                h("span", { class: "ui-kyoku-stat-label", text: "平均初始手牌评分" }),
                h("b", { class: "ui-opening-hand-score", text: avgOpening.toFixed(1) }),
              )
            : null,
        ),
  );

  // ------------------------------------------------------- Section 2: Current Kyoku
  const hasKyokuMetrics = Boolean(curKyokuRating) || curOpening !== null;
  const kyokuSection = h(
    "section",
    { class: "ui-rp-section" },
    h("div", { class: "ui-rp-section-title", text: "当前小局" }),
    kyokuDropdownWidget(detail, ratingMap, curKyokuIdx),
    hasKyokuMetrics
      ? h(
          "div",
          { class: "ui-kyoku-card" },
          curKyokuRating
            ? h(
                "div",
                { class: "ui-kyoku-stat-row" },
                h("span", { class: "ui-kyoku-stat-label", text: "本局评分" }),
                curKyokuRating.total_decisions > 0
                  ? h(
                      "span",
                      { class: "ui-kyoku-stat-val" },
                      h("b", { text: `${curKyokuRating.rating}` }),
                      ` (${curKyokuRating.grade}) · 恶手 ${curKyokuRating.blunder_count}`,
                    )
                  : h("span", { class: "ui-kyoku-stat-val muted", text: "无多选决策" }),
              )
            : null,
          curOpening !== null
            ? h(
                "div",
                {
                  class: "ui-kyoku-stat-row",
                  title: "详见右上角「关于」文档中的初始手牌评分计算规则",
                },
                h("span", { class: "ui-kyoku-stat-label", text: "初始手牌评分" }),
                h("b", { class: "ui-opening-hand-score", text: curOpening.toFixed(1) }),
              )
            : null,
        )
      : null,
  );

  // ------------------------------------------------------- Section 3: Blunders List
  const blundersSection =
    isHumanViewer && report
      ? h(
          "section",
          { class: "ui-rp-section moment-list" },
          h(
            "div",
            { class: "ui-blunder-head" },
            h("span", { class: "ui-rp-section-title", text: "恶手清单" }),
            h(
              "div",
              { class: "ui-scope-tabs" },
              h("button", {
                class: `ui-scope-tab${blunderScope === "kyoku" ? " active" : ""}`,
                text: `本局 ${kyokuBlunders.length}`,
                attrs: { type: "button" },
                on: {
                  click: () => {
                    if (blunderScope !== "kyoku") {
                      blunderScope = "kyoku";
                      schedule();
                    }
                  },
                },
              }),
              h("button", {
                class: `ui-scope-tab${blunderScope === "all" ? " active" : ""}`,
                text: `全部 ${allBlunders.length}`,
                attrs: { type: "button" },
                on: {
                  click: () => {
                    if (blunderScope !== "all") {
                      blunderScope = "all";
                      schedule();
                    }
                  },
                },
              }),
            ),
          ),
          ...(visibleBlunders.length === 0
            ? [
                h("p", {
                  class: "hint",
                  text: blunderScope === "kyoku" ? "本小局没有恶手。" : "本场没有恶手。",
                }),
              ]
            : visibleBlunders.map((m) =>
                h(
                  "button",
                  {
                    class: `moment-item${m.frame_step === ui.replayStep ? " active" : ""}`,
                    on: { click: () => void setReplayStep(m.frame_step) },
                  },
                  h(
                    "div",
                    { class: "moment-top" },
                    h("span", { text: `${m.kyoku_label} · 第 ${decisionKyokuStep(m, detail)} 步` }),
                    severityBadge(m.severity),
                  ),
                  h("div", {
                    class: "moment-sub",
                    text: `实际 ${m.chosen_label} (${pct(m.chosen_prob)}) vs AI ${m.top1_label} (${pct(m.top1_prob)})`,
                  }),
                ),
              )),
        )
      : null;

  const panelBody = h(
    "div",
    {
      class: "replay-panel-body",
      on: {
        scroll: (event) => {
          savedReplayPanelScrollTop = (event.currentTarget as HTMLElement).scrollTop;
        },
      },
    },
    seatPills,
    gameSection,
    kyokuSection,
    blundersSection,
  );
  if (savedReplayPanelScrollTop > 0) {
    requestAnimationFrame(() => {
      panelBody.scrollTop = savedReplayPanelScrollTop;
    });
  }
  return h(
    "aside",
    { class: "replay-panel" },
    h(
      "header",
      { class: "replay-panel-head" },
      h("h3", { text: `AI 复盘评分 · ${viewerName}` }),
      h("button", { class: "icon-btn", text: "×", title: "收起分析面板", on: { click: toggleReplayAnalysisPanel } }),
    ),
    panelBody,
  );
}
