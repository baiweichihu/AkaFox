/** Replay library, MJAI import, playback navigation, and AI review mutations. */

import { api } from "../api";
import { t } from "../i18n";
import type { ReplayAnalysisReport, ReplayDetail } from "../types";
import { disconnectGameSession } from "./game";
import { syncUrl } from "./router";
import { fail, schedule, toast, ui } from "./state";

export async function openReplays(): Promise<void> {
  disconnectGameSession(false);
  ui.screen = "replays";
  ui.replaysLoading = true;
  ui.error = "";
  ui.replayImportOpen = false;
  ui.replayImportPreview = null;
  syncUrl({ screen: "replays" });
  schedule();
  try {
    const res = await api.replaysList();
    ui.replays = res.replays;
    ui.replaysLoading = false;
    schedule();
  } catch (error) {
    ui.replaysLoading = false;
    fail(error);
  }
}

export function openReplayImport(): void {
  ui.replayImportOpen = true;
  ui.replayImportRaw = "";
  ui.replayImportPreview = null;
  ui.error = "";
  schedule();
}

export function closeReplayImport(): void {
  ui.replayImportOpen = false;
  ui.replayImportPreview = null;
  ui.error = "";
  schedule();
}

export async function validateReplayImport(raw: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  ui.error = "";
  ui.replayImportRaw = raw;
  schedule();
  try {
    const res = await api.replayValidate(raw);
    ui.replayImportPreview = res.preview;
    ui.busy = false;
    schedule();
  } catch (error) {
    ui.replayImportPreview = null;
    fail(error);
  }
}

export async function saveReplayImport(body: {
  title: string;
  notes: string;
  seat_names: string[];
  length: number;
  human_seat: number | null;
}): Promise<void> {
  if (ui.busy || !ui.replayImportRaw) return;
  ui.busy = true;
  ui.error = "";
  ui.muted = false;
  schedule();
  try {
    await api.replayImport({ raw: ui.replayImportRaw, ...body });
    ui.replayImportOpen = false;
    ui.replayImportPreview = null;
    ui.replayImportRaw = "";
    ui.busy = false;
    toast(t("toast.replaySaved"));
    await openReplays();
  } catch (error) {
    fail(error);
  }
}

export async function updateReplayMeta(
  id: string,
  patch: { title?: string; favorite?: boolean },
): Promise<void> {
  try {
    const updated = await api.replayUpdate(id, patch);
    ui.replays = ui.replays.map((item) => (item.id === id ? { ...item, ...updated } : item));
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function deleteReplay(id: string): Promise<void> {
  if (ui.busy) return;
  ui.busy = true;
  schedule();
  try {
    await api.replayDelete(id);
    ui.replays = ui.replays.filter((r) => r.id !== id);
    ui.busy = false;
    toast(t("toast.replayDeleted"));
  } catch (error) {
    fail(error);
  }
}

function matchReplayAnalysisForViewer(
  detail: ReplayDetail,
  viewer: number,
  preferredModelId?: string | null,
): ReplayAnalysisReport | null {
  const reports = Object.values(detail.analyses ?? {}).filter((r) => r.target_seat === viewer);
  if (reports.length === 0) return null;
  if (preferredModelId) {
    const exact = reports.find((r) => r.model_id === preferredModelId);
    if (exact) return exact;
  }
  const preferred =
    reports.find((r) => /maplenet_v2/i.test(r.model_id)) ??
    reports.find((r) => /bc_best/i.test(r.model_id));
  if (preferred) return preferred;
  return reports[0];
}

export async function openReplaySession(id: string): Promise<void> {
  disconnectGameSession(true);
  ui.screen = "replay";
  ui.busy = true;
  ui.error = "";
  ui.replaySettlementDismissedStep = null;
  ui.replayFinalOpen = false;
  ui.replayAnalysis = null;
  syncUrl({ replay: id });
  schedule();
  try {
    const detail = await api.replayDetail(id);
    ui.replayDetail = detail;
    ui.replayViewer = detail.human_seat ?? 0;
    ui.replayStep = 0;
    ui.replayAnalysis = matchReplayAnalysisForViewer(detail, ui.replayViewer);
    ui.replayFrame = await api.replayFrame(id, 0, ui.replayViewer);
    ui.busy = false;
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function setReplayStep(step: number): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail) return;
  const clamped = Math.max(0, Math.min(step, Math.max(0, detail.total_steps - 1)));
  ui.replayStep = clamped;
  ui.replaySettlementDismissedStep = null;
  ui.replayFinalOpen = false;
  schedule();
  try {
    ui.replayFrame = await api.replayFrame(detail.id, clamped, ui.replayViewer);
    schedule();
  } catch (error) {
    fail(error);
  }
}

export async function setReplayViewer(viewer: number): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail) return;
  const preferredModel = ui.replayAnalysis?.model_id ?? null;
  ui.replayViewer = viewer;
  ui.replayAnalysis = matchReplayAnalysisForViewer(detail, viewer, preferredModel);
  schedule();
  try {
    ui.replayFrame = await api.replayFrame(detail.id, ui.replayStep, viewer);
    schedule();
  } catch (error) {
    fail(error);
  }
}

export function toggleReplayGodView(): void {
  ui.replayGodView = !ui.replayGodView;
  schedule();
}

export function toggleReplayAnalysisPanel(): void {
  ui.replayAnalysisOpen = !ui.replayAnalysisOpen;
  schedule();
}

export function dismissReplaySettlement(step: number): void {
  ui.replaySettlementDismissedStep = step;
  schedule();
}

export function confirmReplaySettlement(): void {
  const detail = ui.replayDetail;
  const frame = ui.replayFrame;
  if (!detail || !frame) return;
  const nextIdx = frame.kyoku_index + 1;
  if (nextIdx < detail.kyokus.length) {
    void setReplayStep(detail.kyokus[nextIdx].start_step);
    return;
  }
  ui.replaySettlementDismissedStep = frame.step;
  ui.replayFinalOpen = true;
  schedule();
}

export function closeReplayFinal(): void {
  ui.replayFinalOpen = false;
  ui.replaySettlementDismissedStep = ui.replayFrame?.step ?? ui.replayStep;
  schedule();
}

export async function runReplayAnalysis(
  modelId: string,
  targetSeat: number,
  force = false,
): Promise<void> {
  const detail = ui.replayDetail;
  if (!detail || ui.replayAnalyzing) return;
  ui.replayAnalyzing = true;
  ui.error = "";
  schedule();
  try {
    const report = await api.replayAnalyze(detail.id, modelId, targetSeat, force);
    ui.replayAnalysis = report;
    if (!detail.analyses) detail.analyses = {};
    detail.analyses[`${modelId}:${targetSeat}`] = report;
    ui.replayAnalyzing = false;
    toast(`AI 评分完成：${report.grade} (${report.rating})`);
  } catch (error) {
    ui.replayAnalyzing = false;
    fail(error);
  }
}
