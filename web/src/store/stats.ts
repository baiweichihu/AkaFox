/** Human player statistics loading and caching. */

import { api } from "../api";
import { resetStatsAnim } from "../views/stats";
import { disconnectGameSession } from "./game";
import { syncUrl } from "./router";
import { fail, schedule, ui } from "./state";

export async function openStats(): Promise<void> {
  disconnectGameSession(false);
  resetStatsAnim();
  ui.screen = "stats";
  const hadCached = ui.humanStats !== null;
  const cachedJson = hadCached ? JSON.stringify(ui.humanStats) : "";
  ui.humanStatsLoading = !hadCached;
  ui.error = "";
  syncUrl({ screen: "stats" });
  schedule();
  try {
    const fresh = await api.humanStats();
    ui.humanStatsLoading = false;
    if (hadCached && JSON.stringify(fresh) === cachedJson) {
      // Data unchanged: do not replace DOM and interrupt the entrance animation.
      return;
    }
    ui.humanStats = fresh;
    if (hadCached) resetStatsAnim();
    schedule();
  } catch (error) {
    ui.humanStatsLoading = false;
    fail(error);
  }
}
