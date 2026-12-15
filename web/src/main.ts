import "./styles.css";

import { api } from "./api";
import { h } from "./dom";
import { mountAvatarDefs } from "./icons";
import {
  attachFromUrl,
  closeOverlays,
  closePortalSettings,
  closeReplayFinal,
  closeReplayImport,
  dismissReplaySettlement,
  pass,
  redo,
  schedule,
  setGodView,
  setReplayStep,
  setRenderer,
  toggleAdvisor,
  toggleReplayAnalysisPanel,
  toggleReplayGodView,
  toggleSettings,
  ui,
  undo,
} from "./store";
import { mountTileDefs } from "./tiles";
import { renderGameView, resetGameMount } from "./views/game";
import { replayView, replaysLibraryView } from "./views/replays";
import { setupView, welcomeView } from "./views/setup";

const root = document.getElementById("app");
if (!root) throw new Error("#app is missing from index.html");

// Shared SVG gradients for the tile art and the tenbou sticks.
mountTileDefs(document.body);
mountAvatarDefs(document.body);

const toastSlot = h("div", { class: "toast hidden" });

function updateToast(): void {
  if (ui.toast) {
    toastSlot.className = "toast";
    toastSlot.textContent = ui.toast;
  } else if (ui.error) {
    toastSlot.className = "toast error";
    toastSlot.textContent = ui.error;
  } else {
    toastSlot.className = "toast hidden";
    toastSlot.textContent = "";
  }
}

let lastOverlayKey = "";

function currentOverlayKey(): string {
  if (ui.screen === "game" && ui.state) {
    if (ui.state.settlement) return `settlement:${ui.state.settlement.id}`;
    if (ui.state.final_result) return "final";
    if (ui.settingsOpen) return "settings";
    if (ui.advisorOpen) return "advisor";
    return "";
  }
  if (ui.screen === "setup" && ui.portalSettingsOpen) return "portal-settings";
  return "";
}

function render(): void {
  const overlayKey = currentOverlayKey();
  ui.overlayAnimate = overlayKey !== "" && overlayKey !== lastOverlayKey;
  lastOverlayKey = overlayKey;
  updateToast();

  if (ui.screen === "game" && ui.state) {
    const gameNode = renderGameView(root!, ui.state);
    if (gameNode.parentElement !== root || root!.lastElementChild !== toastSlot) {
      root!.replaceChildren(gameNode, toastSlot);
    }
    document.title = "AkaFox Playground";
    return;
  }

  resetGameMount();
  const screen =
    ui.screen === "setup"
      ? setupView()
      : ui.screen === "replays"
        ? replaysLibraryView()
        : ui.screen === "replay"
          ? replayView()
          : welcomeView();
  root!.replaceChildren(screen, toastSlot);
  document.title = "AkaFox Playground";
}

setRenderer(render);

window.addEventListener("resize", () => schedule());

window.addEventListener("keydown", (event) => {
  const target = event.target as HTMLElement | null;
  if (target && /^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName)) return;

  if (ui.screen === "replays") {
    if (event.key === "Escape" && ui.replayImportOpen) closeReplayImport();
    return;
  }

  if (ui.screen === "replay" && ui.replayDetail) {
    if (event.key === "Escape") {
      if (ui.replayFinalOpen) {
        closeReplayFinal();
        return;
      }
      if (ui.replayFrame?.settlement && ui.replaySettlementDismissedStep !== ui.replayFrame.step) {
        dismissReplaySettlement(ui.replayFrame.step);
        return;
      }
    }
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    switch (event.key.toLowerCase()) {
      case "arrowleft":
        void setReplayStep(ui.replayStep - 1);
        break;
      case "arrowright":
        void setReplayStep(ui.replayStep + 1);
        break;
      case "g":
        toggleReplayGodView();
        break;
      case "a":
        toggleReplayAnalysisPanel();
        break;
      default:
        break;
    }
    return;
  }

  if (ui.screen !== "game" || !ui.state) {
    if (event.key === "Escape" && ui.portalSettingsOpen) closePortalSettings();
    return;
  }

  if (event.key === "Escape") {
    closeOverlays();
    return;
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  switch (event.key.toLowerCase()) {
    case "p":
      void pass();
      break;
    case "u":
      void undo();
      break;
    case "r":
      void redo();
      break;
    case "g":
      void setGodView(!ui.state.god_view);
      break;
    case "a":
      toggleAdvisor();
      break;
    case "s":
      toggleSettings();
      break;
    default:
      break;
  }
});

async function boot(): Promise<void> {
  try {
    ui.config = await api.config();
  } catch (error) {
    ui.error = `無法連接後端：${error instanceof Error ? error.message : String(error)}`;
  }

  const sessionId = new URLSearchParams(location.search).get("session");
  if (sessionId) {
    await attachFromUrl(sessionId);
    return;
  }
  schedule();
}

void boot();
