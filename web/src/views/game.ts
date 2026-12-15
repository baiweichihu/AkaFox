/** In-game shell: the scaled table plus the four edge entry points.
 *
 * There is deliberately no top bar, no footer and no persistent sidebar: the
 * table owns the whole viewport, and everything else is a small edge trigger or
 * an overlay (`modals.ts`).
 */

import { h } from "../dom";
import { doorIconSvg } from "../icons";
import {
  exitToWelcome,
  redo,
  setAutoAgari,
  setGodView,
  setHandHints,
  setMuted,
  toggleAdvisor,
  toggleSettings,
  ui,
  undo,
} from "../store";
import type { GameState } from "../types";
import { advisorOverlay, finalModal, settingsModal, settlementModal } from "./modals";
import { tableView } from "./table";

const DESIGN_WIDTH = 1440;
const DESIGN_HEIGHT = 810;
/** Breathing room so the fixed edge buttons never sit on top of the tiles. */
const MARGIN_X = 78;
const MARGIN_Y = 58;

// ------------------------------------------------------------ edge entry points

function topActions(): HTMLElement {
  const portal = h("button", {
    class: "sq-btn",
    title: "退出到欢迎页",
    attrs: { "aria-label": "退出" },
    on: { click: () => exitToWelcome() },
  });
  portal.innerHTML = doorIconSvg();

  return h(
    "div",
    { class: "top-actions" },
    h(
      "button",
      {
        class: `sq-btn${ui.online ? "" : " offline"}`,
        title: ui.online ? "已連接" : ui.note || "連接中斷",
        on: { click: () => undefined },
      },
      h("span", { class: `conn-dot${ui.online ? " on" : ""}` }),
    ),
    h("button", {
      class: "sq-btn",
      text: "⚙",
      title: "牌桌設定 (S)",
      on: { click: () => toggleSettings() },
    }),
    portal,
  );
}

function quickStrip(): HTMLElement {
  const item = (text: string, on: boolean, title: string, onClick: () => void): HTMLElement =>
    h("button", {
      class: `strip-btn${on ? " on" : ""}`,
      text,
      title,
      attrs: { "aria-pressed": on ? "true" : "false" },
      on: { click: onClick },
    });

  return h(
    "div",
    { class: "quick-strip" },
    item("自动和牌", ui.autoAgari, "自动和牌", () => setAutoAgari(!ui.autoAgari)),
    item("允许鸣牌", !ui.muted, "允许鸣牌（关闭则鸣牌无）", () => setMuted(!ui.muted)),
    item("上帝视角", ui.state?.god_view ?? false, "上帝视角 (G)", () =>
      void setGodView(!(ui.state?.god_view ?? false)),
    ),
    item("概率提示", ui.showHandHints, "手牌 AI 概率提示", () => setHandHints(!ui.showHandHints)),
  );
}

function aiEntry(state: GameState): HTMLElement {
  const active = state.advisor_models.length > 0;
  return h(
    "div",
    { class: "ai-entry" },
    h(
      "button",
      {
        class: `ai-btn${active ? " on" : ""}`,
        title: "AI 決策參謀 (A)",
        on: { click: () => toggleAdvisor() },
      },
      h("span", { class: "ai-glyph", text: "AI" }),
      h("span", { class: "ai-caption", text: "參謀" }),
      active ? h("i", { class: "ai-dot" }) : null,
    ),
    h(
      "div",
      { class: "replay-pair" },
      h("button", {
        class: "sq-btn tiny",
        text: "↺",
        title: "悔棋 (U)",
        attrs: { disabled: !state.can_undo || ui.busy },
        on: { click: () => void undo() },
      }),
      h("button", {
        class: "sq-btn tiny",
        text: "↻",
        title: "重做 (R)",
        attrs: { disabled: !state.can_redo || ui.busy },
        on: { click: () => void redo() },
      }),
    ),
  );
}

// ---------------------------------------------------------------------- shell

interface GameMount {
  root: HTMLElement;
  tableEl: HTMLElement;
  edgeEl: HTMLElement;
  overlayEl: HTMLElement;
  lastTableKey: string;
  lastEdgeKey: string;
  lastOverlayRenderKey: string;
}

let mount: GameMount | null = null;

function tableScale(): number {
  return Math.max(
    0.2,
    Math.min(
      (window.innerWidth - MARGIN_X * 2) / DESIGN_WIDTH,
      (window.innerHeight - MARGIN_Y * 2) / DESIGN_HEIGHT,
    ),
  );
}

function edgeRenderKey(state: GameState): string {
  return [
    state.session_id,
    ui.online ? 1 : 0,
    ui.busy ? 1 : 0,
    ui.autoAgari ? 1 : 0,
    ui.muted ? 1 : 0,
    ui.showHandHints ? 1 : 0,
    state.god_view ? 1 : 0,
    state.paused ? 1 : 0,
    state.can_undo ? 1 : 0,
    state.can_redo ? 1 : 0,
    state.advisor_models.join(","),
  ].join("|");
}

function overlayRenderKey(state: GameState): string {
  const showSettlement = Boolean(
    state.settlement && ui.settlementRevealId === state.settlement.id,
  );
  if (showSettlement && state.settlement) return `settlement:${state.settlement.id}:${ui.busy ? 1 : 0}`;
  if (state.final_result && !state.settlement) return `final:${state.session_id}:${ui.busy ? 1 : 0}`;
  if (ui.settingsOpen) {
    return [
      "settings",
      state.session_id,
      ui.settingsVersion,
      state.paused ? 1 : 0,
      state.god_view ? 1 : 0,
      state.step,
      state.can_undo ? 1 : 0,
      state.can_redo ? 1 : 0,
      ui.busy ? 1 : 0,
    ].join("|");
  }
  if (ui.advisorOpen) {
    return [
      "advisor",
      state.session_id,
      state.step,
      state.status,
      state.god_view ? 1 : 0,
      state.advisor_models.join(","),
      ui.busy ? 1 : 0,
    ].join("|");
  }
  return "";
}

export function resetGameMount(): void {
  mount = null;
}

/** Updates `.game` incrementally so open modals and edge buttons survive 4-AI instant frames. */
export function renderGameView(host: HTMLElement, state: GameState): HTMLElement {
  if (!mount || mount.root.parentElement !== host) {
    const tableEl = h("div", { class: "table" });
    const edgeEl = h("div", { class: "edge-layer" });
    const overlayEl = h("div", { class: "overlay-layer" });
    const root = h(
      "div",
      { class: "game" },
      h("div", { class: "rail" }),
      tableEl,
      edgeEl,
      overlayEl,
    );
    mount = {
      root,
      tableEl,
      edgeEl,
      overlayEl,
      lastTableKey: "",
      lastEdgeKey: "",
      lastOverlayRenderKey: "__init__",
    };
  }

  mount.tableEl.style.transform = `translate(-50%, -50%) scale(${tableScale()})`;
  const tableKey = [
    state.session_id,
    state.step,
    state.status,
    state.god_view ? 1 : 0,
    ui.tsumogiriTint ? 1 : 0,
    ui.showCalledShadow ? 1 : 0,
    ui.showHandHints ? 1 : 0,
    ui.riichiPending ? 1 : 0,
    ui.busy ? 1 : 0,
    state.advisor_models.join(","),
    state.actors.join(","),
  ].join("|");
  if (tableKey !== mount.lastTableKey) {
    mount.tableEl.replaceChildren(tableView(state));
    mount.lastTableKey = tableKey;
  }

  const edgeKey = edgeRenderKey(state);
  if (edgeKey !== mount.lastEdgeKey) {
    mount.edgeEl.replaceChildren(topActions(), quickStrip(), aiEntry(state));
    mount.lastEdgeKey = edgeKey;
  }

  const overlayKey = overlayRenderKey(state);
  if (overlayKey !== mount.lastOverlayRenderKey) {
    const showSettlement = Boolean(
      state.settlement && ui.settlementRevealId === state.settlement.id,
    );
    const overlayNode =
      showSettlement && state.settlement
        ? settlementModal(state)
        : state.final_result && !state.settlement
          ? finalModal(state)
          : ui.settingsOpen
            ? settingsModal(state)
            : ui.advisorOpen
              ? advisorOverlay(state)
              : null;
    if (overlayNode) mount.overlayEl.replaceChildren(overlayNode);
    else mount.overlayEl.replaceChildren();
    mount.lastOverlayRenderKey = overlayKey;
  }

  return mount.root;
}
