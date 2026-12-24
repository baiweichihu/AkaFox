/** History replay library, 2-step validated MJAI import, and non-obstructing review mode. */

import { closeOverlayAnimated, confirmModal, inputModal, pageHeader, skeletonTableRows } from "../components/shell";
import { formatScore, h } from "../dom";
import { actionText, WINDS } from "../format";
import {
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Eye,
  History,
  lucideEl,
  PanelRight,
  Pencil,
  Play,
  RefreshCw,
  Search,
  SkipBack,
  SkipForward,
  Star,
  Trash2,
  Upload,
  X,
  Zap,
} from "../icons";
import { schedule } from "../store";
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
  updateReplayMeta,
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
import { buildReplayFrame } from "../game/timeline";
import { applyMotionVars } from "../motion";
import { advisorOverlay, finalModal, settlementModal } from "./modals";
import { TableAnimState, tableView } from "./table";

const replayAnim = new TableAnimState();
const replayNav = { key: "", step: -1, frameId: 0, animate: false };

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

function importStepper(step: 1 | 2): HTMLElement {
  return h(
    "div",
    { class: "ui-stepper" },
    h(
      "span",
      { class: `ui-step ${step === 1 ? "active" : "done"}` },
      h("span", { class: "ui-step-num" }, step === 1 ? "1" : lucideEl(Check, 12, 2.5)),
      h("span", { text: "格式校验" }),
    ),
    h("span", { class: "ui-step-line" }),
    h(
      "span",
      { class: `ui-step ${step === 2 ? "active" : ""}` },
      h("span", { class: "ui-step-num", text: "2" }),
      h("span", { text: "填写信息" }),
    ),
  );
}

function replayImportCloseBtn(onClose: () => void): HTMLButtonElement {
  return h(
    "button",
    {
      class: "ui-icon-btn",
      style: { width: "30px", height: "30px" },
      title: "关闭 (Esc)",
      attrs: { type: "button", "aria-label": "关闭" },
      on: { click: onClose },
    },
    lucideEl(X, 16, 2),
  );
}

function replayImportModal(): HTMLElement | null {
  if (!ui.replayImportOpen) return null;
  const preview = ui.replayImportPreview;
  let overlay!: HTMLElement;
  const dismissImport = (): void => closeOverlayAnimated(overlay, closeReplayImport);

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
    overlay = h(
      "div",
      {
        class: "overlay modal-enter",
        on: {
          click: (event) => {
            if (event.target === event.currentTarget) dismissImport();
          },
        },
      },
      h(
        "div",
        { class: "modal settings-modal" },
        h(
          "header",
          { class: "modal-head" },
          h("h3", { text: "导入 MJAI 牌谱" }),
          replayImportCloseBtn(dismissImport),
        ),
        h(
          "div",
          { class: "modal-body" },
          importStepper(1),
          h(
            "div",
            { class: "row" },
            fileInput,
            h("button", {
              class: "ui-btn sm",
              attrs: { type: "button" },
              on: { click: () => fileInput.click() },
            }, lucideEl(Upload, 14, 1.9), h("span", { text: "选择本地文件 (.mjai.json / .jsonl)" })),
            h("span", { class: "muted", text: "仅完整且规则合法的对局牌谱可导入" }),
          ),
          rawArea,
          ui.error ? h("div", { class: "ui-alert", text: ui.error }) : null,
        ),
        h(
          "footer",
          { class: "modal-foot" },
          h(
            "div",
            { class: "modal-foot-actions" },
            h("button", { class: "btn small ghost", text: "取消", on: { click: dismissImport } }),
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
    return overlay;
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

  overlay = h(
    "div",
    {
      class: "overlay modal-enter",
      on: {
        click: (event) => {
          if (event.target === event.currentTarget) dismissImport();
        },
      },
    },
    h(
      "div",
      { class: "modal settings-modal" },
      h(
        "header",
        { class: "modal-head" },
        h("h3", { text: "保存导入牌谱" }),
        h("span", { class: "ui-badge accent", text: `校验通过 · ${preview.kyoku_count} 小局` }),
        replayImportCloseBtn(dismissImport),
      ),
      h(
        "div",
        { class: "modal-body" },
        importStepper(2),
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
          h("button", { class: "btn small ghost", text: "取消", on: { click: dismissImport } }),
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
  return overlay;
}

let replayFilter: "all" | "playground" | "imported" | "favorite" = "all";
let lastReplayFilter: "all" | "playground" | "imported" | "favorite" = replayFilter;
let lastReplaysWasLoading = true;
let replayQuery = "";
let pendingDeleteReplay: ReplaySummary | null = null;
let pendingRenameReplay: ReplaySummary | null = null;

function isAutoGeneratedTitle(title: string): boolean {
  return /^\d{2}-\d{2}\s+\d{2}:\d{2}\s+·/.test(title.trim());
}

function replayDisplayName(item: ReplaySummary): string {
  const t = (item.title ?? "").trim();
  if (!t || isAutoGeneratedTitle(t)) return item.id;
  return t;
}

function replayTableRow(item: ReplaySummary): HTMLElement {
  const hasHuman = item.seats.some((s) => s?.kind === "human");
  const cachedRatings = Object.values(item.analyses_summary ?? {});
  const topRating = hasHuman ? cachedRatings[0] : undefined;
  const dateText = item.created_at.replace("T", " ").slice(0, 16);
  const gradeClass = topRating ? `grade-${topRating.grade.toLowerCase()}` : "";
  const isFav = Boolean(item.favorite);
  const displayName = replayDisplayName(item);

  const sortedSeats = [0, 1, 2, 3]
    .map((pid) => ({
      pid,
      wind: WINDS[pid] ?? "",
      label: item.seats[pid]?.label ?? `P${pid}`,
      isHuman: item.seats[pid]?.kind === "human",
      score: item.scores[pid] ?? 0,
    }))
    .sort((a, b) => b.score - a.score);

  return h(
    "div",
    { class: "ui-table-row" },
    h(
      "div",
      { style: { minWidth: "0" } },
      h(
        "div",
        { class: "ui-replay-title-line" },
        h("span", { class: "ui-replay-title mono", title: item.id, text: displayName }),
        h("span", {
          class: `ui-badge${item.source === "imported" ? " accent" : ""}`,
          text: item.source === "imported" ? "导入" : "本地",
        }),
      ),
      h("div", {
        class: "ui-replay-sub",
        text: `${dateText} · ${item.length === 1 ? "一局" : item.length === 4 ? "东风" : "半庄"} · ${item.kyoku_count} 小局${item.notes ? ` · ${item.notes}` : ""}`,
      }),
    ),
    h(
      "div",
      { class: "ui-replay-standings" },
      ...sortedSeats.map((s) =>
        h(
          "div",
          { class: `ui-standing-line${s.isHuman ? " is-human" : ""}` },
          h("span", { text: s.wind }),
          h("span", { class: "ui-standing-name", text: s.label }),
          h("span", { class: "ui-standing-pts", text: formatScore(s.score) }),
        ),
      ),
    ),
    h(
      "div",
      {},
      topRating
        ? h("span", {
            class: `ui-badge ${gradeClass}`,
            title: `${topRating.rating} 分 · 一致率 ${Math.round(topRating.match_rate * 100)}%`,
            text: `${topRating.grade} · ${topRating.rating}`,
          })
        : h("span", { class: "ui-badge", text: "—" }),
    ),
    h(
      "div",
      { class: "ui-row-actions" },
      h(
        "button",
        {
          class: `ui-btn sm ghost${isFav ? " fav-on" : ""}`,
          title: isFav ? "取消收藏" : "收藏牌谱",
          attrs: { type: "button", "aria-label": isFav ? "取消收藏" : "收藏" },
          on: { click: () => void updateReplayMeta(item.id, { favorite: !isFav }) },
        },
        lucideEl(Star, 14, 1.9),
      ),
      h(
        "button",
        {
          class: "ui-btn sm primary",
          title: "进入复盘",
          attrs: { type: "button", "aria-label": "复盘" },
          on: { click: () => void openReplaySession(item.id) },
        },
        lucideEl(Play, 13, 2),
      ),
      h(
        "button",
        {
          class: "ui-btn sm ghost",
          title: "重命名牌谱",
          attrs: { type: "button", "aria-label": "重命名" },
          on: {
            click: () => {
              pendingRenameReplay = item;
              schedule();
            },
          },
        },
        lucideEl(Pencil, 13, 1.9),
      ),
      h(
        "button",
        {
          class: "ui-btn sm danger-ghost",
          title: "删除牌谱",
          attrs: { type: "button", "aria-label": "删除", disabled: ui.busy },
          on: {
            click: () => {
              pendingDeleteReplay = item;
              schedule();
            },
          },
        },
        lucideEl(Trash2, 14, 1.9),
      ),
    ),
  );
}

export function replaysLibraryView(): HTMLElement {
  const q = replayQuery.trim().toLowerCase();
  const filtered = ui.replays.filter((item) => {
    if (replayFilter === "playground" && item.source === "imported") return false;
    if (replayFilter === "imported" && item.source !== "imported") return false;
    if (replayFilter === "favorite" && !item.favorite) return false;
    if (q) {
      const hay = `${item.id} ${item.title} ${item.notes ?? ""} ${item.seats.map((s) => s?.label ?? "").join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const refreshBtn = h(
    "button",
    {
      class: "ui-icon-btn",
      title: "刷新列表",
      attrs: { type: "button", "aria-label": "刷新" },
      on: { click: () => void openReplays() },
    },
    lucideEl(RefreshCw, 16, 1.9),
  );

  const importBtn = h(
    "button",
    {
      class: "ui-btn sm primary",
      attrs: { type: "button" },
      on: { click: () => openReplayImport() },
    },
    lucideEl(Upload, 14, 2),
    h("span", { text: "导入 MJAI" }),
  );

  const searchInput = h("input", {
    class: "ui-input",
    attrs: { type: "search", placeholder: "搜索标题或玩家…", value: replayQuery },
    on: {
      input: (event) => {
        replayQuery = (event.target as HTMLInputElement).value;
        schedule();
      },
    },
  }) as HTMLInputElement;
  searchInput.value = replayQuery;

  const tabs = h(
    "div",
    { class: "ui-tabs" },
    ...(
      [
        { id: "all", label: "全部" },
        { id: "playground", label: "本地对局" },
        { id: "imported", label: "外部导入" },
        { id: "favorite", label: "收藏" },
      ] as const
    ).map((t) =>
      h("button", {
        class: `ui-tab${replayFilter === t.id ? " on" : ""}`,
        text: t.label,
        attrs: { type: "button" },
        on: {
          click: () => {
            replayFilter = t.id;
            schedule();
          },
        },
      }),
    ),
  );

  const filterChanged = replayFilter !== lastReplayFilter;
  const justLoaded = lastReplaysWasLoading && !ui.replaysLoading;
  lastReplayFilter = replayFilter;
  lastReplaysWasLoading = ui.replaysLoading;
  const animateRows = filterChanged || justLoaded;

  return h(
    "div",
    { class: "ui-page" },
    pageHeader({
      title: "历史牌谱",
      onBack: () => exitToWelcome(),
      right: [importBtn, refreshBtn],
    }),
    h(
      "main",
      { class: "ui-container" },
      h(
        "div",
        { class: "ui-toolbar" },
        tabs,
        h("div", { class: "ui-search-wrap" }, lucideEl(Search, 14, 1.9), searchInput),
      ),
      ui.error && !ui.replayImportOpen ? h("div", { class: "ui-alert", style: { marginBottom: "14px" }, text: ui.error }) : null,
      ui.replaysLoading
        ? skeletonTableRows(5)
        : filtered.length === 0
          ? h(
              "div",
              { class: `ui-empty${animateRows ? " ui-content-enter" : ""}` },
              lucideEl(History, 28, 1.6),
              h("div", {
                text:
                  ui.replays.length === 0
                    ? "暂无已保存的牌谱。完整打完一局后会自动记录，或点击右上角导入标准 MJAI 牌谱。"
                    : "没有匹配当前筛选条件的牌谱。",
              }),
            )
          : h(
              "div",
              { class: `ui-table-card${animateRows ? " ui-rows-enter" : ""}` },
              h(
                "div",
                { class: "ui-table-head" },
                h("span", { text: "牌谱 ID" }),
                h("span", { text: "对阵点数" }),
                h("span", { text: "AI 评分" }),
                h("span", { style: { textAlign: "right" }, text: "操作" }),
              ),
              ...filtered.map(replayTableRow),
            ),
    ),
    replayImportModal(),
    pendingDeleteReplay
      ? confirmModal({
          title: "删除牌谱",
          message: `确认永久删除「${replayDisplayName(pendingDeleteReplay)}」吗？删除后无法恢复。`,
          confirmLabel: "确认删除",
          danger: true,
          onCancel: () => {
            pendingDeleteReplay = null;
            schedule();
          },
          onConfirm: () => {
            const targetId = pendingDeleteReplay!.id;
            pendingDeleteReplay = null;
            void deleteReplay(targetId);
          },
        })
      : null,
    pendingRenameReplay
      ? inputModal({
          title: "重命名牌谱",
          label: `牌谱 ID：${pendingRenameReplay.id}`,
          value: replayDisplayName(pendingRenameReplay),
          placeholder: "输入新的显示名称",
          confirmLabel: "保存",
          onCancel: () => {
            pendingRenameReplay = null;
            schedule();
          },
          onConfirm: (nextTitle) => {
            const targetId = pendingRenameReplay!.id;
            pendingRenameReplay = null;
            void updateReplayMeta(targetId, { title: nextTitle });
          },
        })
      : null,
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

// Retained helper removed from panel in favor of in-table AI Analysis overlay.
void decisionDetailCard;

let kyokuDropdownOpen = false;

function kyokuDropdownWidget(
  detail: ReplayDetail,
  kyokuRatings: NonNullable<ReplayAnalysisReport["kyoku_ratings"]>,
  curKyokuIdx: number,
): HTMLElement {
  const cur = kyokuRatings.find((k) => k.kyoku_index === curKyokuIdx) ?? kyokuRatings[0];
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
        h("span", { class: `ui-kd-pts ${c.delta > 0 ? "win" : "loss"}`, text: `${c.delta > 0 ? "+" : ""}${c.delta}` }),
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
    h("span", { class: "ui-kd-cur-label", text: cur.kyoku_label }),
    h("span", {
      class: `ui-kd-cur-meta`,
      text: cur.total_decisions > 0 ? `${cur.rating}分 (${cur.grade}) · 恶手 ${cur.blunder_count}` : "无多选决策",
    }),
    h("span", { class: "ui-kd-caret", text: kyokuDropdownOpen ? "▲" : "▼" }),
  );

  const menu = kyokuDropdownOpen
    ? h(
        "div",
        { class: "ui-kd-menu" },
        ...kyokuRatings.map((k) =>
          h(
            "button",
            {
              class: `ui-kd-item${k.kyoku_index === curKyokuIdx ? " active" : ""}`,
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
              h("b", { text: k.kyoku_label }),
              h("span", {
                class: `ui-badge${k.total_decisions > 0 ? ` grade-${k.grade.toLowerCase()}` : ""}`,
                text: k.total_decisions > 0 ? `${k.grade} · ${k.rating}分 · 恶手${k.blunder_count}` : "—",
              }),
            ),
            h("div", { class: "ui-kd-settle-list" }, ...deltaSummaryLines(k.kyoku_index)),
          ),
        ),
      )
    : null;

  return h("div", { class: "ui-kd-wrap" }, trigger, menu);
}

let savedReplayPanelScrollTop = 0;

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

  // Blunder-only list sorted strictly by chronological step.
  const blunders = report
    ? report.decisions
        .filter((d) => d.severity === "blunder")
        .slice()
        .sort((a, b) => a.frame_step - b.frame_step)
    : [];

  const curKyokuIdx = ui.replayFrame?.kyoku_index ?? 0;
  const kyokuRatings = report?.kyoku_ratings ?? [];

  const viewerSeat = detail.seats[ui.replayViewer];
  const isHumanViewer = viewerSeat?.kind === "human";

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
      !isHumanViewer
        ? h(
            "div",
            { class: "ui-empty", style: { marginTop: "12px", padding: "28px 16px" } },
            h("span", { text: "非人类视角不提供 AI 复盘评分" }),
          )
        : h(
            "div",
            { style: { display: "contents" } },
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
            { class: "ui-rp-summary" },
            h("div", { class: `ui-rp-grade grade-${report.grade.toLowerCase()}`, text: report.grade }),
            h(
              "div",
              { class: "ui-rp-metrics" },
              h("span", {}, h("b", { text: `${report.rating}` }), " / 100"),
              h("span", {}, "一致率 ", h("b", { text: `${Math.round(report.match_rate * 100)}%` })),
              h("span", {}, "恶手 ", h("b", { text: String(report.blunder_count) })),
            ),
          )
        : h("p", {
            class: "hint",
            text: `选择考官模型并点击分析。`,
          }),
      report && kyokuRatings.length > 0
        ? kyokuDropdownWidget(detail, kyokuRatings, curKyokuIdx)
        : null,
      report
        ? h(
            "div",
            { class: "moment-list" },
            h("h4", { class: "muted", style: { margin: "4px 0 2px", fontSize: "12px" }, text: `恶手清单（${blunders.length}）` }),
            ...(blunders.length === 0
              ? [h("p", { class: "hint", text: "本局没有恶手。" })]
              : blunders.map((m) =>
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
        : null,
      ),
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
            },
          ],
          belief: replayDecision.belief ?? null,
        }
      : {
          available: false,
          error: replayReport ? "当前帧非当前视角的多选决策点" : "请先在右侧分析面板运行 AI 考官评分",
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
      h("button", {
        class: "ui-dock-btn",
        title: "返回",
        attrs: { type: "button", "aria-label": "返回" },
        on: { click: goBackFromReplay },
      }, lucideEl(ArrowLeft, 16, 2)),
      h("span", { class: "ui-dock-sep" }),
      h("button", {
        class: "ui-dock-btn",
        title: "上一局",
        attrs: { type: "button", "aria-label": "上一局", disabled: curKyokuIdx <= 0 },
        on: { click: () => void setReplayStep(prevKyokuStep) },
      }, lucideEl(SkipBack, 15, 1.9)),
      h("button", {
        class: "ui-dock-btn",
        title: "上一步 (←)",
        attrs: { type: "button", "aria-label": "上一步", disabled: frame.step <= 0 },
        on: { click: () => void setReplayStep(frame.step - 1) },
      }, lucideEl(ChevronLeft, 17, 2)),
      h(
        "div",
        { class: "ui-dock-slider-wrap" },
        slider,
        h("span", { class: "ui-dock-step", text: `${frame.kyoku_label} · ${kStep}/${kMax}` }),
      ),
      h("button", {
        class: "ui-dock-btn",
        title: "下一步 (→)",
        attrs: { type: "button", "aria-label": "下一步", disabled: frame.step >= detail.total_steps - 1 },
        on: { click: () => void setReplayStep(frame.step + 1) },
      }, lucideEl(ChevronRight, 17, 2)),
      h("button", {
        class: "ui-dock-btn",
        title: "下一局",
        attrs: { type: "button", "aria-label": "下一局", disabled: curKyokuIdx + 1 >= kyokus.length },
        on: { click: () => void setReplayStep(nextKyokuStep) },
      }, lucideEl(SkipForward, 15, 1.9)),
      h("span", { class: "ui-dock-sep" }),
      nextBlunder
        ? h("button", {
            class: "ui-dock-btn active",
            title: "跳转到下一恶手",
            attrs: { type: "button", "aria-label": "下一恶手" },
            on: { click: () => void setReplayStep(nextBlunder.frame_step) },
          }, lucideEl(Zap, 15, 1.9))
        : null,
      h("button", {
        class: `ui-dock-btn${ui.replayGodView ? " active" : ""}`,
        title: "明牌 / 上帝视角",
        attrs: { type: "button", "aria-label": "明牌" },
        on: { click: toggleReplayGodView },
      }, lucideEl(Eye, 15, 1.9)),
      h("button", {
        class: `ui-dock-btn${ui.replayAnalysisOpen ? " active" : ""}`,
        title: "切换分析面板",
        attrs: { type: "button", "aria-label": "分析面板" },
        on: { click: toggleReplayAnalysisPanel },
      }, lucideEl(PanelRight, 15, 1.9)),
    ),
    replayAnalysisPanel(detail),
    ui.advisorOn && ui.advisorOpen ? advisorOverlay(syntheticState) : null,
    settleOverlay,
  );
  applyMotionVars(root, "normal");
  return root;
}
