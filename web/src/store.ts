/** Application store facade.
 *
 * Domain logic lives in `./store/*` (`state`, `router`, `game`, `stats`,
 * `replays`, `tools`). Re-exported here so views can keep a single import path.
 */

export * from "./store/game";
export * from "./store/replays";
export * from "./store/router";
export * from "./store/state";
export * from "./store/stats";
export * from "./store/tools";
