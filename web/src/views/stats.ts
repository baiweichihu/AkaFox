/** Local Playground human player statistics view (4-A shadcn Bento dashboard). */

import { pageHeader, skeletonBento } from "../components/shell";
import { formatScore, h } from "../dom";
import { levelLabel, roundShort, t } from "../i18n";
import { BarChart3, ExternalLink, lucideEl, RefreshCw, Sparkles, TrendingUp, Trophy } from "../icons";
import { exitToWelcome, openReplaySession, openStats, ui } from "../store";
import { tileEl } from "../tiles";
import type { BestWinRecord, RecentRankPoint } from "../types";
import { buildMeldNode } from "./table";

const pct = (value: number): string => `${(value * 100).toFixed(1)}%`;

function rateCell(label: string, value: string, sub: string): HTMLElement {
  return h(
    "div",
    { class: "ui-rate-cell" },
    h("span", { class: "ui-kpi-label", text: label }),
    h("b", { class: "ui-kpi-value", text: value }),
    h("span", { class: "ui-kpi-sub", text: sub }),
  );
}

const prefersReducedMotion = (): boolean =>
  typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

const easeOutCubic = (t: number): number => 1 - Math.pow(1 - t, 3);

function animateNumber(el: HTMLElement, target: number, decimals: number, duration = 680): void {
  if (prefersReducedMotion()) {
    el.textContent = decimals > 0 ? target.toFixed(decimals) : String(Math.round(target));
    return;
  }
  const start = performance.now();
  const tick = (now: number): void => {
    const raw = Math.min(1, (now - start) / duration);
    const val = target * easeOutCubic(raw);
    el.textContent = decimals > 0 ? val.toFixed(decimals) : String(Math.round(val));
    if (raw < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function drawRankTrendChart(canvas: HTMLCanvasElement, points: RecentRankPoint[], animate = true): void {
  const renderFrame = (progress: number): void => {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(260, Math.round(rect.width || 480));
    const height = Math.max(160, Math.round(rect.height || 180));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const padL = 38;
    const padR = 18;
    const padT = 18;
    const padB = 28;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const yFor = (rank: number): number => padT + ((rank - 1) / 3) * plotH;

    // Horizontal grid lines for ranks 1..4 (top to bottom)
    ctx.font = '11px "Inter", "Segoe UI", system-ui, sans-serif';
    ctx.textBaseline = "middle";
    for (let r = 1; r <= 4; r += 1) {
      const y = yFor(r);
      ctx.strokeStyle = "rgba(186, 230, 245, 0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(width - padR, y);
      ctx.stroke();

      ctx.fillStyle = "#9ebbc8";
      ctx.textAlign = "right";
      ctx.fillText(t("stats.rankLabel", { n: r }), padL - 8, y);
    }

    if (points.length === 0) return;

    const xFor = (idx: number): number =>
      points.length === 1 ? padL + plotW / 2 : padL + (idx / (points.length - 1)) * plotW;

    // Reveal line & area smoothly from left to right
    const revealW = plotW * progress;
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL - 8, 0, revealW + 16, height);
    ctx.clip();

    // Area gradient under the line
    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, "rgba(224, 82, 61, 0.28)");
    grad.addColorStop(1, "rgba(224, 82, 61, 0.0)");

    ctx.beginPath();
    points.forEach((pt, idx) => {
      const x = xFor(idx);
      const y = yFor(pt.rank);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(xFor(points.length - 1), padT + plotH);
    ctx.lineTo(xFor(0), padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Line stroke
    ctx.beginPath();
    points.forEach((pt, idx) => {
      const x = xFor(idx);
      const y = yFor(pt.rank);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#e0523d";
    ctx.lineWidth = 2.2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.stroke();
    ctx.restore();

    // Data points & x-axis labels ease in as the reveal sweeps past them
    points.forEach((pt, idx) => {
      const x = xFor(idx);
      const y = yFor(pt.rank);
      const frac = points.length <= 1 ? 0 : idx / (points.length - 1);
      const dotAlpha = Math.max(0, Math.min(1, (progress - frac * 0.85) / 0.18));
      if (dotAlpha <= 0) return;

      ctx.save();
      ctx.globalAlpha = dotAlpha;
      const radius = 3.2 + dotAlpha * 1.0;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = pt.rank === 1 ? "#ffb8ac" : "#e0523d";
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#08161f";
      ctx.stroke();

      const shortDate = pt.created_at ? pt.created_at.slice(5, 10) : `#${idx + 1}`;
      if (points.length <= 6 || idx === 0 || idx === points.length - 1 || idx % 2 === 0) {
        ctx.fillStyle = "#6f90a0";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(shortDate, x, padT + plotH + 8);
      }
      ctx.restore();
    });
  };

  if (!animate || prefersReducedMotion()) {
    requestAnimationFrame(() => renderFrame(1));
    return;
  }

  // Draw initial grid cleanly; animate sweep only when card enters viewport.
  requestAnimationFrame(() => renderFrame(0));
  const trigger = (): void => {
    const duration = 1080;
    const start = performance.now() + 140;
    const tick = (now: number): void => {
      if (now < start) {
        renderFrame(0);
        requestAnimationFrame(tick);
        return;
      }
      const raw = Math.min(1, (now - start) / duration);
      renderFrame(easeOutCubic(raw));
      if (raw < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };
  (canvas as HTMLCanvasElement & { __startChartAnim?: () => void }).__startChartAnim = trigger;
}

function observeStatsReveal(container: HTMLElement, scrollRoot: HTMLElement): void {
  const targets = Array.from(container.querySelectorAll<HTMLElement>("[data-reveal]"));
  if (targets.length === 0) return;

  const activate = (el: HTMLElement): void => {
    if (el.classList.contains("is-revealed")) return;
    el.classList.add("is-revealed");
    const canvas = el.querySelector<HTMLCanvasElement & { __startChartAnim?: () => void }>("canvas");
    if (canvas?.__startChartAnim) {
      canvas.__startChartAnim();
      canvas.__startChartAnim = undefined;
    }
    el.querySelectorAll<HTMLElement & { __startCount?: () => void }>("[data-count-target]").forEach((n) => {
      if (n.__startCount) {
        n.__startCount();
        n.__startCount = undefined;
      }
    });
  };

  if (prefersReducedMotion() || typeof IntersectionObserver === "undefined") {
    targets.forEach(activate);
    return;
  }

  const rootRect = scrollRoot.getBoundingClientRect();
  const pending: HTMLElement[] = [];
  for (const el of targets) {
    const r = el.getBoundingClientRect();
    const visibleNow = r.top < rootRect.bottom - 12 && r.bottom > rootRect.top + 12;
    if (visibleNow) activate(el);
    else pending.push(el);
  }
  if (pending.length === 0) return;

  const io = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        activate(entry.target as HTMLElement);
        io.unobserve(entry.target);
      }
    },
    { root: scrollRoot, threshold: 0.14 },
  );
  pending.forEach((el) => io.observe(el));
}

let lastStatsAnimSig = "";

export function resetStatsAnim(): void {
  lastStatsAnimSig = "";
}

function bestWinCard(best: BestWinRecord | null | undefined, revealLater: boolean): HTMLElement {
  const handRow =
    best && (best.hand?.length || best.win_tile || best.melds?.length)
      ? h(
          "div",
          { class: "ui-best-win-hand" },
          h(
            "div",
            { class: "ui-best-win-closed" },
            ...(best.hand ?? []).map((t) => tileEl(t, { size: "hand" })),
          ),
          best.melds?.length
            ? h(
                "div",
                { class: "ui-best-win-melds" },
                ...best.melds.map((m) => buildMeldNode(m, "hand")),
              )
            : null,
          best.win_tile
            ? h(
                "div",
                { class: "ui-best-win-win" },
                tileEl(best.win_tile, { size: "hand" }),
              )
            : null,
        )
      : null;

  const linkBtn =
    best?.replay_id
      ? h(
          "button",
          {
            class: "ui-icon-btn",
            style: { width: "30px", height: "30px" },
            title: t("stats.viewReplay"),
            attrs: { type: "button", "aria-label": t("stats.viewReplay") },
            on: {
              click: () => {
                void openReplaySession(best.replay_id!);
              },
            },
          },
          lucideEl(ExternalLink, 15, 1.9),
        )
      : null;

  return h(
    "div",
    { class: "ui-card", attrs: revealLater ? { "data-reveal": "" } : undefined },
    h(
      "div",
      { class: "ui-card-head-row" },
      h("h3", { class: "ui-section-title", style: { margin: "0" } }, lucideEl(Sparkles, 15, 1.9), h("span", { text: t("stats.bestWin") })),
      linkBtn,
    ),
    !best
      ? h("div", { class: "ui-kpi-sub", text: t("stats.bestWinEmpty") })
      : h(
          "div",
          { class: "ui-best-win-body" },
          h(
            "div",
            { class: "ui-best-win-score" },
            h("span", { class: "ui-best-win-pts", text: `${formatScore(best.points)}${t("common.ptsUnit")}` }),
            best.tier ? h("span", { class: "ui-badge accent", text: levelLabel(best.tier) }) : null,
            h("span", {
              class: "ui-badge",
              text: `${best.is_dealer ? t("stats.dealer") : t("stats.nonDealer")} · ${best.is_tsumo ? t("stats.tsumo") : t("stats.ron")}`,
            }),
          ),
          handRow,
          h("div", {
            class: "ui-best-win-meta",
            text: `${roundShort(best.bakaze, best.kyoku)}${best.title ? ` · ${best.title}` : ""}${best.created_at ? ` · ${best.created_at.replace("T", " ").slice(0, 16)}` : ""}`,
          }),
        ),
  );
}

function trendCard(points: RecentRankPoint[], animate: boolean): HTMLElement {
  const canvas = h("canvas", { class: "ui-trend-canvas" }) as HTMLCanvasElement;
  if (points.length > 0) drawRankTrendChart(canvas, points, animate);
  return h(
    "div",
    { class: "ui-card", attrs: animate ? { "data-reveal": "" } : undefined },
    h("h3", { class: "ui-section-title" }, lucideEl(TrendingUp, 15, 1.9), h("span", { text: t("stats.recent10") })),
    points.length === 0 ? h("div", { class: "ui-kpi-sub", text: t("stats.recentEmpty") }) : canvas,
  );
}

export function statsView(): HTMLElement {
  const s = ui.humanStats;
  const refreshBtn = h(
    "button",
    {
      class: "ui-icon-btn",
      title: t("stats.refreshTip"),
      attrs: { type: "button", "aria-label": t("common.refresh") },
      on: { click: () => void openStats() },
    },
    lucideEl(RefreshCw, 16, 1.9),
  );

  const sig = s && !ui.humanStatsLoading && s.games > 0
    ? `${s.games}:${s.kyokus}:${s.rating ?? ""}:${s.avg_rank ?? ""}:${s.analyzed_decisions}`
    : "";
  const shouldAnimate = sig !== "" && sig !== lastStatsAnimSig;
  if (shouldAnimate) lastStatsAnimSig = sig;
  else if (!ui.humanStatsLoading && (!s || s.games === 0)) lastStatsAnimSig = "";

  const ratingNumEl = h("b", {
    class: "ui-stats-hero-num",
    text: s && s.rating !== null ? (shouldAnimate && !prefersReducedMotion() ? "0" : String(s.rating)) : "—",
  }) as HTMLElement;
  const avgRankEl = h("b", {
    class: "ui-stats-hero-num",
    text: s && s.avg_rank !== null ? (shouldAnimate && !prefersReducedMotion() ? "0.00" : s.avg_rank.toFixed(2)) : "—",
  }) as HTMLElement;
  if (shouldAnimate && s) {
    if (s.rating !== null) {
      const target = s.rating;
      const decimals = Number.isInteger(target) ? 0 : 1;
      animateNumber(ratingNumEl, target, decimals, 950);
    }
    if (s.avg_rank !== null) {
      animateNumber(avgRankEl, s.avg_rank, 2, 950);
    }
  }

  const body = ui.humanStatsLoading
    ? skeletonBento()
    : !s || s.games === 0
      ? h(
          "div",
          { class: "ui-empty" },
          lucideEl(BarChart3, 28, 1.6),
          h("div", {
            text: t("stats.empty"),
          }),
        )
      : h(
          "div",
          {},
          h(
            "section",
            { class: "ui-stats-hero" },
            h(
              "div",
              { class: "ui-stats-hero-col" },
              h("span", { class: "ui-stats-hero-label", text: t("stats.overallRating") }),
              h(
                "div",
                { class: "ui-stats-hero-val-row" },
                s.grade
                  ? h("span", {
                      class: `ui-stats-hero-grade grade-${s.grade.toLowerCase()}`,
                      text: s.grade,
                    })
                  : null,
                ratingNumEl,
                s.rating !== null ? h("span", { class: "ui-stats-hero-den", text: "/ 100" }) : null,
              ),
            ),
            h("span", { class: "ui-stats-hero-vsep" }),
            h(
              "div",
              { class: "ui-stats-hero-col" },
              h("span", { class: "ui-stats-hero-label", text: t("stats.avgRank") }),
              avgRankEl,
            ),
          ),
          h("p", {
            class: "ui-stats-footnote",
            text: t("stats.footnote", {
              games: s.games,
              kyokus: s.kyokus,
              decisions: s.analyzed_decisions,
            }),
          }),
          h(
            "section",
            { class: "ui-bento-main" },
            h(
              "div",
              { class: `ui-card${shouldAnimate ? " ui-stats-bars-live" : ""}` },
              h("h3", { class: "ui-section-title" }, lucideEl(Trophy, 15, 1.9), h("span", { text: t("stats.rankDist") })),
              h(
                "div",
                { class: "ui-rank-bars" },
                ...([0, 1, 2, 3] as const).map((idx) => {
                  const rate = s.rank_rates[idx] ?? 0;
                  const count = s.rank_counts[idx] ?? 0;
                  return h(
                    "div",
                    { class: `ui-rank-row rank-${idx + 1}` },
                    h("span", { style: { color: "var(--ui-fg-muted)" }, text: t("stats.rankLabel", { n: idx + 1 }) }),
                    h(
                      "div",
                      { class: "ui-rank-track" },
                      h("i", {
                        class: "ui-rank-fill",
                        style: { width: `${Math.max(rate * 100, count > 0 ? 2 : 0)}%` },
                      }),
                    ),
                    h("span", {
                      style: { textAlign: "right", color: "var(--ui-fg-muted)" },
                      text: `${pct(rate)} (${count})`,
                    }),
                  );
                }),
              ),
            ),
            h(
              "div",
              { class: "ui-card" },
              h("h3", { class: "ui-section-title" }, lucideEl(BarChart3, 15, 1.9), h("span", { text: t("stats.coreRates") })),
              h(
                "div",
                { class: "ui-rate-grid" },
                rateCell(t("stats.winRate"), pct(s.win_rate), t("stats.ofKyokus", { n: s.win_count, total: s.kyokus })),
                rateCell(t("stats.ronRate"), pct(s.ron_rate), t("stats.ofKyokus", { n: s.ron_count, total: s.kyokus })),
                rateCell(t("stats.tsumoRate"), pct(s.tsumo_rate), t("stats.ofKyokus", { n: s.tsumo_count, total: s.kyokus })),
                rateCell(t("stats.dealInRate"), pct(s.deal_in_rate), t("stats.ofKyokus", { n: s.deal_in_count, total: s.kyokus })),
                rateCell(t("stats.riichiRate"), pct(s.riichi_rate), t("stats.ofKyokus", { n: s.riichi_count, total: s.kyokus })),
                rateCell(t("stats.callRate"), pct(s.call_rate), t("stats.ofKyokus", { n: s.open_meld_count, total: s.kyokus })),
                rateCell(t("stats.damaRate"), pct(s.dama_rate), t("stats.ofWins", { n: s.dama_win_count, total: s.win_count })),
              ),
            ),
          ),
          h(
            "section",
            { class: "ui-bento-extra" },
            bestWinCard(s.best_win, shouldAnimate),
            trendCard(s.recent_ranks ?? [], shouldAnimate),
          ),
        );

  const page = h(
    "div",
    { class: "ui-page" },
    pageHeader({
      title: t("stats.title"),
      onBack: () => exitToWelcome(),
      right: [refreshBtn],
    }),
    h(
      "main",
      { class: "ui-container ui-stats-container" },
      ui.error ? h("div", { class: "ui-alert", style: { marginBottom: "14px" }, text: ui.error }) : null,
      body,
    ),
  );
  if (shouldAnimate && s && !ui.humanStatsLoading && s.games > 0) {
    requestAnimationFrame(() => observeStatsReveal(page, page));
  }
  return page;
}
