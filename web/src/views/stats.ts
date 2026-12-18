/** Local Playground human player statistics view. */

import { h } from "../dom";
import { exitToWelcome, openStats, ui } from "../store";

const pct = (value: number): string => `${(value * 100).toFixed(1)}%`;

function statCard(label: string, value: string, sub?: string): HTMLElement {
  return h(
    "div",
    { class: "stat-card" },
    h("span", { class: "stat-label", text: label }),
    h("b", { class: "stat-value", text: value }),
    sub ? h("span", { class: "stat-sub", text: sub }) : null,
  );
}

export function statsView(): HTMLElement {
  const s = ui.humanStats;
  const body = ui.humanStatsLoading
    ? h("p", { class: "hint", text: "正在统计本地对局数据…" })
    : !s || s.games === 0
      ? h(
          "div",
          { class: "setup-card stats-empty" },
          h("p", {
            class: "hint",
            text: "暂无本地完赛的人类对局记录。完整打完一局包含人类座位的对局后，这里会自动累计战绩与评分。",
          }),
        )
      : h(
          "div",
          { class: "stats-content" },
          h(
            "section",
            { class: "stats-hero" },
            h(
              "div",
              { class: "stats-grade-box" },
              h("div", {
                class: `rating-grade${s.grade ? ` grade-${s.grade.toLowerCase()}` : " grade-empty"}`,
                text: s.grade ?? "—",
              }),
              h(
                "div",
                { class: "stats-grade-meta" },
                h("span", { class: "stat-label", text: "已分析牌谱综合评分" }),
                h("b", {
                  class: "stats-rating-num",
                  text: s.rating !== null ? `${s.rating} / 100` : "—",
                }),
                h("span", {
                  class: "stat-sub",
                  text:
                    s.analyzed_replays > 0
                      ? `基于 ${s.analyzed_replays} 场已复盘对局 · ${s.analyzed_decisions} 次决策加权`
                      : "前往「历史牌谱与复盘」运行 AI 评分后自动汇总",
                }),
              ),
            ),
            h(
              "div",
              { class: "stats-rank-summary" },
              statCard("完赛半庄/东风", String(s.games), `共 ${s.kyokus} 小局`),
              statCard("平均顺位", s.avg_rank !== null ? s.avg_rank.toFixed(2) : "—"),
            ),
          ),
          h(
            "section",
            { class: "stats-section" },
            h("h3", { class: "stats-section-title", text: "顺位分布" }),
            h(
              "div",
              { class: "stats-rank-bar" },
              ...([0, 1, 2, 3] as const).map((idx) => {
                const rate = s.rank_rates[idx] ?? 0;
                const count = s.rank_counts[idx] ?? 0;
                return h(
                  "div",
                  { class: `rank-row rank-${idx + 1}` },
                  h("span", { class: "rank-row-label", text: `${idx + 1}位` }),
                  h(
                    "div",
                    { class: "rank-row-track" },
                    h("i", { style: { width: `${Math.max(rate * 100, count > 0 ? 2 : 0)}%` } }),
                  ),
                  h("span", { class: "rank-row-val", text: `${pct(rate)} (${count})` }),
                );
              }),
            ),
          ),
          h(
            "section",
            { class: "stats-section" },
            h("h3", { class: "stats-section-title", text: "核心率值" }),
            h(
              "div",
              { class: "stats-grid" },
              statCard("和了率", pct(s.win_rate), `${s.win_count} / ${s.kyokus} 局`),
              statCard("荣和率", pct(s.ron_rate), `${s.ron_count} / ${s.kyokus} 局`),
              statCard("自摸率", pct(s.tsumo_rate), `${s.tsumo_count} / ${s.kyokus} 局`),
              statCard("放铳率", pct(s.deal_in_rate), `${s.deal_in_count} / ${s.kyokus} 局`),
              statCard("立直率", pct(s.riichi_rate), `${s.riichi_count} / ${s.kyokus} 局`),
              statCard("副露率", pct(s.call_rate), `${s.open_meld_count} / ${s.kyokus} 局`),
              statCard("默听率", pct(s.dama_rate), `${s.dama_win_count} / ${s.win_count} 和牌`),
            ),
          ),
        );

  return h(
    "div",
    { class: "replays-page stats-page" },
    h(
      "div",
      { class: "replays-shell stats-shell" },
      h(
        "header",
        { class: "replays-header" },
        h(
          "div",
          { class: "replays-header-left" },
          h("button", { class: "btn small", text: "← 返回首页", on: { click: () => exitToWelcome() } }),
          h("h1", { text: "数据统计" }),
        ),
        h(
          "div",
          { class: "replays-actions" },
          h("button", {
            class: "btn small",
            text: "刷新",
            on: { click: () => void openStats() },
          }),
        ),
      ),
      ui.error ? h("div", { class: "alert", text: ui.error }) : null,
      body,
    ),
  );
}
