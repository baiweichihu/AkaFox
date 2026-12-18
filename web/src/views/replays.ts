/** History replay library, 2-step validated MJAI import, and non-obstructing review mode. */

import { formatScore, h } from "../dom";
import { actionText, WINDS } from "../format";
import {
  closeReplayFinal,
  closeReplayImport,
  confirmReplaySettlement,
  deleteReplay,
  dismissReplaySettlement,
  exitToWelcome,
  openReplayImport,
  openReplays,
  openReplaySession,
  runReplayAnalysis,
  saveReplayImport,
  setReplayStep,
  setReplayViewer,
  toggleReplayAnalysisPanel,
  toggleReplayGodView,
  ui,
  validateReplayImport,
} from "../store";
import { actionTileName, tileEl, TILE_CN, TILE_NAMES } from "../tiles";
import type {
  GameState,
  ReplayAnalysisReport,
  ReplayDecision,
  ReplayDetail,
  ReplaySummary,
} from "../types";
import { finalModal, settlementModal } from "./modals";
import { tableView } from "./table";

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

function replayImportModal(): HTMLElement | null {
  if (!ui.replayImportOpen) return null;
  const preview = ui.replayImportPreview;

  const rawArea = h("textarea", {
    class: "import-textarea",
    attrs: {
      placeholder: "粘贴标准 MJAI JSON 数组或 JSONL 内容，或点击上方选择本地 .mjai.json / .jsonl 文件…",
      value: ui.replayImportRaw,
    },
    on: {
      input: (event) => {
        ui.replayImportRaw = (event.target as HTMLTextAreaElement).value;
      },
    },
  }) as HTMLTextAreaElement;
  rawArea.value = ui.replayImportRaw;

  const fileInput = h("input", {
    attrs: { type: "file", accept: ".json,.jsonl,.txt", style: "display:none" },
    on: {
      change: () => {
        const file = fileInput.files?.[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          const text = typeof reader.result === "string" ? reader.result : "";
          ui.replayImportRaw = text;
          void validateReplayImport(text);
        };
        reader.readAsText(file, "utf-8");
      },
    },
  }) as HTMLInputElement;

  // Step 1: Upload / Paste & Validate completeness before metadata dialog.
  if (!preview) {
    return h(
      "div",
      {
        class: "overlay modal-enter",
        on: {
          click: (event) => {
            if (event.target === event.currentTarget) closeReplayImport();
          },
        },
      },
      h(
        "div",
        { class: "modal settings-modal" },
        h(
          "header",
          { class: "modal-head" },
          h("h3", { text: "导入 MJAI 牌谱（第 1 步 · 格式校验）" }),
          h("button", { class: "icon-btn", text: "×", on: { click: closeReplayImport } }),
        ),
        h(
          "div",
          { class: "modal-body" },
          h(
            "div",
            { class: "row" },
            fileInput,
            h("button", {
              class: "btn small",
              text: "选择本地文件 (.mjai.json / .jsonl)",
              on: { click: () => fileInput.click() },
            }),
            h("span", { class: "muted", text: "仅完整且规则合法的对局牌谱可导入" }),
          ),
          rawArea,
          ui.error ? h("div", { class: "alert", text: ui.error }) : null,
        ),
        h(
          "footer",
          { class: "modal-foot" },
          h(
            "div",
            { class: "modal-foot-actions" },
            h("button", { class: "btn small ghost", text: "取消", on: { click: closeReplayImport } }),
            h("button", {
              class: "btn small primary",
              text: ui.busy ? "校验中…" : "校验完整性",
              attrs: { disabled: ui.busy },
              on: { click: () => void validateReplayImport(rawArea.value) },
            }),
          ),
        ),
      ),
    );
  }

  // Step 2: Validated -> Metadata Form Modal.
  const titleInput = h("input", {
    class: "input",
    attrs: { type: "text", value: preview.default_title },
  }) as HTMLInputElement;
  titleInput.value = preview.default_title;

  const notesInput = h("input", {
    class: "input",
    attrs: { type: "text", placeholder: "可选备注（例如：雀魂金之间东四逆转）" },
  }) as HTMLInputElement;

  const seatInputs = preview.seat_names.map((name, idx) => {
    const inp = h("input", {
      class: "input",
      attrs: { type: "text", value: name },
    }) as HTMLInputElement;
    inp.value = name;
    return h(
      "label",
      { class: "field" },
      h("span", { text: `${WINDS[idx]}家` }),
      inp,
    );
  });

  const lengthSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (const opt of [
    { value: "8", label: "半庄（东南战）" },
    { value: "4", label: "东风战" },
  ]) {
    const o = h("option", { text: opt.label }) as HTMLOptionElement;
    o.value = opt.value;
    if (Number(opt.value) === preview.length) o.selected = true;
    lengthSelect.append(o);
  }

  const viewerSelect = h("select", { class: "input" }) as HTMLSelectElement;
  for (let i = 0; i < 4; i += 1) {
    const o = h("option", { text: `${WINDS[i]} · ${preview.seat_names[i] ?? `P${i}`}` }) as HTMLOptionElement;
    o.value = String(i);
    if (i === 0) o.selected = true;
    viewerSelect.append(o);
  }

  return h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) closeReplayImport();
        },
      },
    },
    h(
      "div",
      { class: "modal settings-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "保存导入牌谱（第 2 步 · 填写信息）" }),
        h("span", { class: "badge call-note", text: `校验通过 · 共 ${preview.kyoku_count} 小局` }),
        h("button", { class: "icon-btn", text: "×", on: { click: closeReplayImport } }),
      ),
      h(
        "div",
        { class: "modal-body" },
        h(
          "div",
          { class: "row" },
          h("span", { class: "muted", text: "终局点数：" }),
          ...preview.scores.map((sc, i) =>
            h("span", {
              class: `replay-seat-pill${preview.ranks[i] === 1 ? " rank-1" : ""}`,
              text: `${WINDS[i]} ${preview.ranks[i]}位 ${formatScore(sc)}`,
            }),
          ),
        ),
        h("label", { class: "field" }, h("span", { text: "牌谱标题" }), titleInput),
        h("label", { class: "field" }, h("span", { text: "备注" }), notesInput),
        h("div", { class: "import-seat-grid" }, ...seatInputs),
        h(
          "div",
          { class: "row" },
          h("label", { class: "field" }, h("span", { text: "局制" }), lengthSelect),
          h("label", { class: "field" }, h("span", { text: "默认主视角" }), viewerSelect),
        ),
        ui.error ? h("div", { class: "alert", text: ui.error }) : null,
      ),
      h(
        "footer",
        { class: "modal-foot" },
        h("button", {
          class: "btn small ghost",
          text: "重新选择文件",
          on: {
            click: () => {
              ui.replayImportPreview = null;
              ui.error = "";
              openReplayImport();
            },
          },
        }),
        h(
          "div",
          { class: "modal-foot-actions" },
          h("button", { class: "btn small ghost", text: "取消", on: { click: closeReplayImport } }),
          h("button", {
            class: "btn small primary",
            text: ui.busy ? "保存中…" : "确认保存并查看",
            attrs: { disabled: ui.busy },
            on: {
              click: () => {
                const names = seatInputs.map(
                  (node, idx) => (node.querySelector("input")?.value ?? "").trim() || `P${idx}`,
                );
                void saveReplayImport({
                  title: titleInput.value.trim() || preview.default_title,
                  notes: notesInput.value.trim(),
                  seat_names: names,
                  length: Number(lengthSelect.value) || 8,
                  human_seat: Number(viewerSelect.value) || 0,
                });
              },
            },
          }),
        ),
      ),
    ),
  );
}

function replayCard(item: ReplaySummary): HTMLElement {
  const cachedRatings = Object.values(item.analyses_summary ?? {});
  const topRating = cachedRatings[0];
  const dateText = item.created_at.replace("T", " ").slice(0, 16);

  return h(
    "article",
    { class: "replay-item" },
    h(
      "div",
      { class: "replay-item-main" },
      h(
        "div",
        { class: "replay-item-top" },
        h("span", { class: "replay-item-title", text: item.title }),
        h("span", {
          class: "badge call-note",
          text: item.source === "imported" ? "外部导入" : "对局记录",
        }),
        topRating
          ? h("span", {
              class: "grade-pill",
              text: `${topRating.grade} · ${topRating.rating} 分 (${Math.round(topRating.match_rate * 100)}%)`,
            })
          : null,
      ),
      h("div", {
        class: "replay-item-meta",
        text: `${dateText} · ${item.length === 4 ? "东风战" : "半庄战"} · ${item.kyoku_count} 小局${item.notes ? ` · ${item.notes}` : ""}`,
      }),
      h(
        "div",
        { class: "replay-item-seats" },
        ...[0, 1, 2, 3].map((pid) => {
          const seat = item.seats[pid];
          const rank = item.ranks[pid] ?? pid + 1;
          return h(
            "span",
            { class: `replay-seat-pill${rank === 1 ? " rank-1" : ""}` },
            h("span", { text: `${rank}位` }),
            h("span", { text: seat?.label ?? `P${pid}` }),
            h("b", { text: formatScore(item.scores[pid] ?? 0) }),
          );
        }),
      ),
    ),
    h(
      "div",
      { class: "replay-item-right" },
      h("button", {
        class: "btn small primary",
        text: "复盘分析",
        on: { click: () => void openReplaySession(item.id) },
      }),
      h("button", {
        class: "btn small ghost",
        text: "删除",
        attrs: { disabled: ui.busy },
        on: { click: () => void deleteReplay(item.id) },
      }),
    ),
  );
}

export function replaysLibraryView(): HTMLElement {
  return h(
    "div",
    { class: "replays-page" },
    h(
      "div",
      { class: "replays-shell" },
      h(
        "header",
        { class: "replays-header" },
        h(
          "div",
          { class: "replays-header-left" },
          h("button", { class: "btn small", text: "← 返回首页", on: { click: () => exitToWelcome() } }),
          h("h1", { text: "历史牌谱与 AI 复盘" }),
        ),
        h(
          "div",
          { class: "replays-actions" },
          h("button", {
            class: "btn small",
            text: "刷新",
            on: { click: () => void openReplays() },
          }),
          h("button", {
            class: "btn small primary",
            text: "+ 导入 MJAI 牌谱",
            on: { click: () => openReplayImport() },
          }),
        ),
      ),
      ui.error && !ui.replayImportOpen ? h("div", { class: "alert", text: ui.error }) : null,
      ui.replaysLoading
        ? h("p", { class: "hint", text: "正在加载历史牌谱…" })
        : ui.replays.length === 0
          ? h("div", { class: "setup-card" }, h("p", { class: "hint", text: "暂无已保存的牌谱。完整打完一局后会自动记录，或点击右上角导入标准 MJAI 牌谱。" }))
          : h("div", { class: "replay-list" }, ...ui.replays.map(replayCard)),
    ),
    replayImportModal(),
  );
}

// ------------------------------------------------------------ review workspace

function tileIconOrLabel(kind: string, action: number, label: string): HTMLElement {
  const tile = actionTileName(action);
  if (tile && (kind === "discard" || kind === "discard_aka")) {
    return h(
      "span",
      { class: "adv-choice" },
      tileEl(tile, { size: "mini" }),
      h("span", { text: TILE_CN[tile] ?? label }),
    );
  }
  return h("span", { class: "adv-choice", text: actionText(kind, action, label) });
}

function decisionKyokuStep(decision: ReplayDecision, detail: ReplayDetail): number {
  if (typeof decision.kyoku_step === "number") return decision.kyoku_step;
  const kStart = detail.kyokus[decision.kyoku_index]?.start_step ?? 0;
  return Math.max(0, decision.frame_step - kStart);
}

function decisionDetailCard(decision: ReplayDecision, report: ReplayAnalysisReport, detail: ReplayDetail): HTMLElement {
  const top = decision.topk[0]?.p ?? 0.01;
  const chosenKind =
    decision.chosen_action <= 33
      ? "discard"
      : decision.chosen_action <= 36
        ? "discard_aka"
        : "";
  const top1Kind = decision.topk[0]?.kind ?? "";
  const kStep = decisionKyokuStep(decision, detail);

  const rows = decision.topk.slice(0, 5).map((entry) => {
    const width = top > 0 ? Math.max(3, (entry.p / top) * 100) : 0;
    const isChosen = entry.action === decision.chosen_action;
    return h(
      "div",
      { class: `bar-row${isChosen ? " chosen-bar" : ""}` },
      tileIconOrLabel(entry.kind, entry.action, entry.label),
      h("div", { class: "bar" }, h("i", { style: { width: `${width}%` } })),
      h("span", { class: "bar-p", text: `${pct(entry.p)}${isChosen ? " ★" : ""}` }),
    );
  });

  const belief = decision.belief;
  const beliefNode = belief
    ? h(
        "div",
        { class: "belief" },
        h("div", { class: "belief-title", text: "考官模型读牌" }),
        ...[1, 2, 3].map((rel, idx) => {
          const opp = (report.target_seat + rel) % 4;
          const tenpai = belief.tenpai[idx] ?? 0;
          const waits = (belief.waits[idx] ?? [])
            .map((p, id) => ({ p, id }))
            .filter((x) => x.p >= 0.12)
            .sort((a, b) => b.p - a.p)
            .slice(0, 4);
          return h(
            "div",
            { class: "belief-row" },
            h(
              "div",
              { class: "belief-head" },
              h("span", { text: detail.seats[opp]?.label ?? `P${opp}` }),
              h("span", { class: `belief-tenpai${tenpai >= 0.5 ? " hot" : ""}`, text: `听牌 ${pct(tenpai)}` }),
            ),
            waits.length
              ? h(
                  "div",
                  { class: "belief-waits" },
                  ...waits.map((w) =>
                    h("span", { class: "wait-chip" }, tileEl(TILE_NAMES[w.id], { size: "mini" }), h("em", { text: pct(w.p) })),
                  ),
                )
              : null,
          );
        }),
      )
    : null;

  return h(
    "div",
    { class: "decision-box" },
    h(
      "div",
      { class: "decision-compare" },
      h("span", { text: `${decision.kyoku_label} · 第 ${kStep} 步` }),
      severityBadge(decision.severity),
    ),
    h(
      "div",
      { class: "decision-compare" },
      h("span", { class: "muted", text: "实际：" }),
      tileIconOrLabel(chosenKind, decision.chosen_action, decision.chosen_label),
      h("span", { class: "mono", text: pct(decision.chosen_prob) }),
      h("span", { class: "muted", text: "AI：" }),
      tileIconOrLabel(top1Kind, decision.top1_action, decision.top1_label),
      h("span", { class: "mono", text: pct(decision.top1_prob) }),
    ),
    h("div", { class: "bars" }, ...rows),
    beliefNode,
  );
}

function replayAnalysisPanel(detail: ReplayDetail): HTMLElement | null {
  if (!ui.replayAnalysisOpen) return null;
  const models = ui.config?.models ?? [];
  const report =
    ui.replayAnalysis && ui.replayAnalysis.target_seat === ui.replayViewer
      ? ui.replayAnalysis
      : null;

  const defaultModelId =
    report?.model_id ??
    models.find((m) => m.kind === "mortal")?.model_id ??
    models.find((m) => m.kind === "akafox")?.model_id ??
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

  // Unified seat pills: keep table POV and analysis seat strictly the same.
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

  // Match decision at current step.
  const currentDecision = report?.decisions.find((d) => d.frame_step === ui.replayStep) ?? null;

  // Blunder-only list sorted strictly by chronological step.
  const blunders = report
    ? report.decisions
        .filter((d) => d.severity === "blunder")
        .slice()
        .sort((a, b) => a.frame_step - b.frame_step)
    : [];

  const curKyokuIdx = ui.replayFrame?.kyoku_index ?? 0;
  const kyokuRatings = report?.kyoku_ratings ?? [];
  const curKyokuRating = kyokuRatings.find((k) => k.kyoku_index === curKyokuIdx) ?? null;

  return h(
    "aside",
    { class: "replay-panel" },
    h(
      "header",
      { class: "replay-panel-head" },
      h("h3", { text: `AI 复盘评分 · ${viewerName}` }),
      h("button", { class: "icon-btn", text: "×", title: "收起分析面板", on: { click: toggleReplayAnalysisPanel } }),
    ),
    h(
      "div",
      { class: "replay-panel-body" },
      seatPills,
      h(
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
      ),
      report
        ? h(
            "div",
            { class: "rating-banner" },
            h("div", { class: `rating-grade grade-${report.grade.toLowerCase()}`, text: report.grade }),
            h(
              "div",
              { class: "rating-stats" },
              h(
                "div",
                { class: "rating-score-line" },
                h("span", { class: "rating-kind-tag", text: "综合" }),
                h("b", { text: `${report.rating}` }),
                h("span", { class: "muted", text: `/ 100 · 一致率 ${Math.round(report.match_rate * 100)}%` }),
              ),
              h(
                "div",
                { class: "rating-counts" },
                h("span", { text: `总决策 ${report.total_decisions}` }),
                h("span", { text: `一致 ${report.match_count}` }),
                h("span", { text: `疑问 ${report.questionable_count}` }),
                h("span", { text: `恶手 ${report.blunder_count}` }),
              ),
              curKyokuRating
                ? h(
                    "div",
                    { class: "rating-kyoku-current" },
                    h("span", { class: "muted", text: `本局 (${curKyokuRating.kyoku_label})：` }),
                    h("span", {
                      class: `grade-badge grade-${curKyokuRating.grade.toLowerCase()}`,
                      text: curKyokuRating.grade,
                    }),
                    h("b", {
                      text:
                        curKyokuRating.total_decisions > 0
                          ? `${curKyokuRating.rating} 分`
                          : "无多选",
                    }),
                    curKyokuRating.total_decisions > 0
                      ? h("span", {
                          class: "muted",
                          text: `· 一致 ${curKyokuRating.match_count}/${curKyokuRating.total_decisions}${curKyokuRating.blunder_count ? ` · 恶手 ${curKyokuRating.blunder_count}` : ""}`,
                        })
                      : null,
                  )
                : null,
            ),
          )
        : h("p", {
            class: "hint",
            text: `当前视角为「${viewerName}」。选择考官模型并点击「分析当前视角」即可逐手评分。`,
          }),
      report && kyokuRatings.length > 0
        ? h(
            "div",
            { class: "kyoku-grade-strip" },
            ...kyokuRatings.map((k) =>
              h(
                "button",
                {
                  class: `kyoku-grade-chip${k.kyoku_index === curKyokuIdx ? " active" : ""}`,
                  title: `${k.kyoku_label}：${k.total_decisions > 0 ? `${k.rating}分 (${k.grade})，${k.total_decisions}手，恶手${k.blunder_count}` : "无多选决策"}`,
                  on: { click: () => void setReplayStep(k.start_step) },
                },
                h("span", { text: k.kyoku_label }),
                h("span", {
                  class: `grade-badge grade-${k.grade.toLowerCase()}`,
                  text: k.grade,
                }),
                h("em", { text: k.total_decisions > 0 ? String(k.rating) : "-" }),
              ),
            ),
          )
        : null,
      report
        ? h(
            "div",
            { class: "severity-legend" },
            h(
              "span",
              { class: "legend-item" },
              severityBadge("blunder"),
              h("span", { text: "AI 强烈推荐 ≥35% 且实战选牌 <5%" }),
            ),
            h(
              "span",
              { class: "legend-item" },
              severityBadge("questionable"),
              h("span", { text: "其余偏离 AI 首选的选择（未达恶手阈值）" }),
            ),
          )
        : null,
      report && currentDecision
        ? decisionDetailCard(currentDecision, report, detail)
        : report
          ? h("p", { class: "hint", text: "当前帧非当前视角的多选决策点；可点击下方恶手跳转，或单步前进到决策手。" })
          : null,
      report
        ? h(
            "div",
            { class: "moment-list" },
            h("h4", { class: "muted", text: `恶手清单（${blunders.length}）` }),
            ...blunders.map((m) =>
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
            ),
          )
        : null,
    ),
  );
}

export function replayView(): HTMLElement {
  const detail = ui.replayDetail;
  const frame = ui.replayFrame;
  if (!detail || !frame) {
    return h(
      "div",
      { class: "replays-page" },
      h("p", { class: "hint", text: ui.error || "正在加载牌谱…" }),
      h("button", { class: "btn small", text: "返回列表", on: { click: () => void openReplays() } }),
    );
  }

  // Reserve space for the right analysis drawer and bottom dock so the hand and rivers are never obscured.
  const panelReserve = ui.replayAnalysisOpen ? 386 : 0;
  const availW = Math.max(320, window.innerWidth - panelReserve - 40);
  const availH = Math.max(240, window.innerHeight - 76);
  const scale = Math.max(0.2, Math.min(availW / 1440, availH / 810));
  const centerX = (window.innerWidth - panelReserve) / 2;
  const centerY = (window.innerHeight - 54) / 2;

  const syntheticState: GameState = {
    session_id: detail.id,
    status: "ended",
    step: frame.step,
    seed: detail.seed,
    length: detail.length,
    speed: "normal",
    god_view: ui.replayGodView,
    rule_set: "tenhou",
    rule_set_label: detail.rule_set_label,
    rules: { negative_points_continue: false },
    advisor_models: [],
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
    advisor: null,
    settlement: frame.settlement,
    final_result: detail.final_result ?? null,
    last_events: [frame.event],
  };

  const tableEl = h("div", { class: "table" }, tableView(syntheticState));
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

  const viewerSelect = h("select", {
    class: "input",
    on: { change: (event) => void setReplayViewer(Number((event.target as HTMLSelectElement).value)) },
  }) as HTMLSelectElement;
  for (let i = 0; i < 4; i += 1) {
    const opt = h("option", { text: `视角：${WINDS[i]}·${detail.seats[i]?.label ?? `P${i}`}` }) as HTMLOptionElement;
    opt.value = String(i);
    if (i === ui.replayViewer) opt.selected = true;
    viewerSelect.append(opt);
  }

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
            ackLabel: hasNextKyoku ? "确定" : "确定",
            hint: hasNextKyoku ? "点击确定进入下一小局" : "点击确定查看终局顺位榜",
            onAck: confirmReplaySettlement,
            onClose: () => dismissReplaySettlement(frame.step),
          })
        : null;

  return h(
    "div",
    { class: "game replay-mode" },
    h("div", { class: "rail" }),
    tableEl,
    h(
      "div",
      { class: `replay-dock${ui.replayAnalysisOpen ? " with-panel" : ""}` },
      h("button", { class: "btn small", text: "← 列表", on: { click: () => void openReplays() } }),
      h("button", {
        class: "btn small",
        text: "⏮ 上一局",
        attrs: { disabled: curKyokuIdx <= 0 },
        on: { click: () => void setReplayStep(prevKyokuStep) },
      }),
      h("button", {
        class: "btn small",
        text: "◀",
        attrs: { disabled: frame.step <= 0 },
        on: { click: () => void setReplayStep(frame.step - 1) },
      }),
      slider,
      h("span", { class: "replay-step-text", text: `${frame.kyoku_label} · ${kStep}/${kMax}` }),
      h("button", {
        class: "btn small",
        text: "▶",
        attrs: { disabled: frame.step >= detail.total_steps - 1 },
        on: { click: () => void setReplayStep(frame.step + 1) },
      }),
      h("button", {
        class: "btn small",
        text: "下一局 ⏭",
        attrs: { disabled: curKyokuIdx + 1 >= kyokus.length },
        on: { click: () => void setReplayStep(nextKyokuStep) },
      }),
      nextBlunder
        ? h("button", {
            class: "btn small primary",
            text: "⚡ 下一恶手",
            on: { click: () => void setReplayStep(nextBlunder.frame_step) },
          })
        : null,
      viewerSelect,
      h("button", {
        class: `btn small${ui.replayGodView ? " primary" : ""}`,
        text: "明牌",
        title: "切换上帝视角 (G)",
        on: { click: toggleReplayGodView },
      }),
      h("button", {
        class: `btn small${ui.replayAnalysisOpen ? " primary" : ""}`,
        text: "分析面板",
        on: { click: toggleReplayAnalysisPanel },
      }),
    ),
    replayAnalysisPanel(detail),
    settleOverlay,
  );
}
