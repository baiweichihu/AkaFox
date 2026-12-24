/** In-game shell: the scaled table plus the four edge entry points.
 *
 * There is deliberately no top bar, no footer and no persistent sidebar: the
 * table owns the whole viewport, and everything else is a small edge trigger or
 * an overlay (`modals.ts`).
 */

import { h } from "../dom";
import type { PresentationFrame } from "../game/timeline";
import { applyMotionVars, motionMs } from "../motion";
import { gearIconSvg, logOutIconSvg, pauseIconSvg, playIconSvg } from "../icons";
import {
  setAutoAgari,
  setAutoTsumogiri,
  setExitConfirmOpen,
  setGodView,
  setMuted,
  togglePause,
  toggleSettings,
  ui,
} from "../store";
import type { GameState } from "../types";
import {
  advisorOverlay,
  exitConfirmModal,
  finalModal,
  settingsModal,
  settlementModal,
} from "./modals";
import { callEffects, TableAnimState, tableView } from "./table";

const DESIGN_WIDTH = 1440;
const DESIGN_HEIGHT = 810;
/** Breathing room so the fixed edge buttons never sit on top of the tiles. */
const MARGIN_X = 78;
const MARGIN_Y = 58;

// ------------------------------------------------------------ edge entry points

function topActions(state: GameState): HTMLElement {
  const paused = Boolean(state.paused);
  const pauseBtn = h("button", {
    class: `sq-btn${paused ? " on" : ""}`,
    title: paused ? "继续对局" : "暂停对局",
    attrs: { "aria-label": paused ? "继续" : "暂停", "aria-pressed": paused ? "true" : "false" },
    on: { click: () => void togglePause() },
  });
  pauseBtn.innerHTML = paused ? playIconSvg(17) : pauseIconSvg(17);

  const gearBtn = h("button", {
    class: "sq-btn",
    title: "牌桌设置",
    attrs: { "aria-label": "设置" },
    on: { click: () => toggleSettings() },
  });
  gearBtn.innerHTML = gearIconSvg(18);

  const exitBtn = h("button", {
    class: "sq-btn",
    title: "退出对局",
    attrs: { "aria-label": "退出" },
    on: { click: () => setExitConfirmOpen(true) },
  });
  exitBtn.innerHTML = logOutIconSvg(18);

  return h(
    "div",
    { class: "top-actions" },
    h(
      "button",
      {
        class: `sq-btn${ui.online ? "" : " offline"}`,
        title: ui.online ? "已连接" : ui.note || "连接中断",
        on: { click: () => undefined },
      },
      h("span", { class: `conn-dot${ui.online ? " on" : ""}` }),
    ),
    pauseBtn,
    gearBtn,
    exitBtn,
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
    item(
      "不吃碰杠",
      ui.muted,
      "不吃碰杠：开启后自动跳过对他家的吃/碰/大明杠（不跳过荣和，自摸回合仍可暗杠/加杠）",
      () => setMuted(!ui.muted),
    ),
    item(
      "自动摸切",
      ui.autoTsumogiri,
      "自动摸切：每小局开始默认关闭，开启后自动摸切摸到的牌（等待动画播完）",
      () => setAutoTsumogiri(!ui.autoTsumogiri),
    ),
    item("上帝视角", ui.state?.god_view ?? false, "上帝视角", () =>
      void setGodView(!(ui.state?.god_view ?? false)),
    ),
  );
}

// ---------------------------------------------------------------------- shell

interface GameMount {
  root: HTMLElement;
  tableEl: HTMLElement;
  surfaceEl: HTMLElement;
  fxEl: HTMLElement;
  edgeEl: HTMLElement;
  overlayEl: HTMLElement;
  lastTableKey: string;
  lastEdgeKey: string;
  lastOverlayRenderKey: string;
  anim: TableAnimState;
  fxSessionId: string;
  seenFxKeys: Set<string>;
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
    ui.autoTsumogiri ? 1 : 0,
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
  if (state.settlement) {
    return `settlement:${state.settlement.id}:${ui.busy ? 1 : 0}:${ui.keyboardEnabled ? 1 : 0}`;
  }
  if (state.final_result && !state.settlement) return `final:${state.session_id}:${ui.busy ? 1 : 0}`;
  if (ui.exitConfirmOpen) return `exit:${state.session_id}:${ui.busy ? 1 : 0}`;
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
      state.belief_ver ?? 0,
      ui.frame?.id ?? 0,
      ui.advisorSettingsOpen ? 1 : 0,
      ui.busy ? 1 : 0,
    ].join("|");
  }
  return "";
}

export function resetGameMount(): void {
  mount = null;
}

function pushCallEffects(
  activeMount: GameMount,
  state: GameState,
  frame: PresentationFrame | null,
  isFreshFrame: boolean,
): void {
  if (activeMount.fxSessionId !== state.session_id) {
    activeMount.fxSessionId = state.session_id;
    activeMount.seenFxKeys.clear();
    activeMount.fxEl.replaceChildren();
  }
  if (frame && !isFreshFrame) return;
  const nodes = callEffects(state, frame);
  if (nodes.length === 0) return;
  const cleanupMs = Math.max(400, motionMs(state.speed, "callFx") + 600);
  nodes.forEach((node, idx) => {
    const cls = node.className;
    const key = `${state.session_id}:${frame?.id ?? state.step}:${cls}:${idx}`;
    if (activeMount.seenFxKeys.has(key)) return;
    activeMount.seenFxKeys.add(key);
    activeMount.fxEl.append(node);
    const cleanup = () => {
      if (node.parentElement === activeMount.fxEl) node.remove();
    };
    node.addEventListener("animationend", cleanup, { once: true });
    window.setTimeout(cleanup, cleanupMs);
  });
}

/** Updates `.game` incrementally so open modals and edge buttons survive 4-AI instant frames. */
export function renderGameView(host: HTMLElement, state: GameState): HTMLElement {
  if (!mount || mount.root.parentElement !== host) {
    const surfaceEl = h("div", { class: "table-surface-host" });
    const fxEl = h("div", { class: "fx-layer" });
    const tableEl = h("div", { class: "table" }, surfaceEl, fxEl);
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
      surfaceEl,
      fxEl,
      edgeEl,
      overlayEl,
      lastTableKey: "",
      lastEdgeKey: "",
      lastOverlayRenderKey: "__init__",
      anim: new TableAnimState(),
      fxSessionId: state.session_id,
      seenFxKeys: new Set<string>(),
    };
  }

  mount.anim.syncSession(state.session_id);
  const frame = ui.frame;
  const isFreshFrame = frame !== null && frame.id !== mount.anim.lastRenderedFrameId;

  mount.tableEl.style.transform = `translate(-50%, -50%) scale(${tableScale()})`;
  applyMotionVars(mount.root, state.speed);
  const tableKey = [
    state.session_id,
    state.step,
    frame?.id ?? 0,
    state.status,
    state.god_view ? 1 : 0,
    ui.tsumogiriTint ? 1 : 0,
    ui.showCalledShadow ? 1 : 0,
    ui.showHandHints ? 1 : 0,
    ui.advisorOn ? 1 : 0,
    ui.advisorOpen ? 1 : 0,
    state.advisor?.available ? 1 : 0,
    ui.riichiPending ? 1 : 0,
    ui.keyboardEnabled ? 1 : 0,
    ui.kbdHandIndex ?? -1,
    ui.callPicker ? `${ui.callPicker.kind}:${ui.callPicker.focusIndex}:${ui.callPicker.options.length}` : "",
    ui.busy ? 1 : 0,
    state.advisor_models.join(","),
    state.actors.join(","),
  ].join("|");
  if (tableKey !== mount.lastTableKey) {
    mount.surfaceEl.replaceChildren(
      tableView(state, {
        omitCallFx: true,
        includeAdvisorBtn: true,
        frame,
        anim: mount.anim,
        isFreshFrame,
      }),
    );
    pushCallEffects(mount, state, frame, isFreshFrame);
    mount.anim.lastRenderedFrameId = frame?.id ?? 0;
    mount.lastTableKey = tableKey;
  }

  const edgeKey = edgeRenderKey(state);
  if (edgeKey !== mount.lastEdgeKey) {
    mount.edgeEl.replaceChildren(topActions(state), quickStrip());
    mount.lastEdgeKey = edgeKey;
  }

  const overlayKey = overlayRenderKey(state);
  if (overlayKey !== mount.lastOverlayRenderKey) {
    const overlayNode = ui.exitConfirmOpen
      ? exitConfirmModal()
      : state.settlement
        ? settlementModal(state)
        : state.final_result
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
