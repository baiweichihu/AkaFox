/* tslint:disable */
/* eslint-disable */

/**
 * Pair of encoded observation (`1012 * 34` float32) and legal action mask (`46` uint8).
 */
export class EncodedObs {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly mask: Uint8Array;
    readonly obs: Float32Array;
}

export class WasmInteractiveTable {
    free(): void;
    [Symbol.dispose](): void;
    action_to_mjai(player_id: number, action: number, kan_tile?: string | null): string;
    encode_obs(player_id: number, version: number, at_kan_select: boolean): EncodedObs;
    export_mjai_log(): string;
    /**
     * Creates a new interactive table.
     * `seed_lo` and `seed_hi` are passed as JS `BigInt` (`u64`) or 32-bit pairs;
     * using `u64` (`BigInt` in JS) preserves full 64-bit Tenhou seed fidelity.
     */
    constructor(length: number, seed_a: bigint, seed_b: bigint, init_scores_json: string, negative_points_continue: boolean, pause_on_kyoku_end: boolean, aka_dora: boolean);
    player_meta_json(player_id: number): string;
    poll(): string;
    snapshot(reveal_hidden: boolean, viewer: number): string;
    step(reactions_json: string): string;
    validate_reaction(player_id: number, mjai_json: string): void;
    readonly ended: boolean;
    readonly honba: number;
    readonly kyoku: number;
    readonly kyotaku: number;
    readonly length: number;
    readonly paused_kyoku_end: boolean;
    readonly scores_json: string;
}

/**
 * Standalone `PlayerState` wrapper for replay frame stepping, validation, and AI review.
 */
export class WasmPlayerState {
    free(): void;
    [Symbol.dispose](): void;
    encode_obs(version: number, at_kan_select: boolean): EncodedObs;
    meta_json(): string;
    constructor(player_id: number);
    public_snapshot(): string;
    update(mjai_json: string): string;
    validate_reaction(mjai_json: string): void;
}

export function analyze_kyoku_json(events_json: string): string;

export function calc_shanten_34(counts_json: string, allow_chitoi_kokushi: boolean): number;

export function calculate_score_json(req_json: string): string;

export function calculate_tenpai_json(req_json: string): string;

export function heuristic_evaluate_json(tehai_json: string, mask_json: string, remaining_json: string, last_kawa_tile?: string | null): string;

export function init_tables(): void;

export function score_opening_hand_wasm(hand_json: string, dora_indicator: string | null | undefined, bakaze: string, jikaze: string): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_encodedobs_free: (a: number, b: number) => void;
    readonly __wbg_wasminteractivetable_free: (a: number, b: number) => void;
    readonly __wbg_wasmplayerstate_free: (a: number, b: number) => void;
    readonly analyze_kyoku_json: (a: number, b: number) => [number, number, number, number];
    readonly calc_shanten_34: (a: number, b: number, c: number) => [number, number, number];
    readonly calculate_score_json: (a: number, b: number) => [number, number, number, number];
    readonly calculate_tenpai_json: (a: number, b: number) => [number, number, number, number];
    readonly encodedobs_mask: (a: number) => any;
    readonly encodedobs_obs: (a: number) => any;
    readonly heuristic_evaluate_json: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number, number];
    readonly init_tables: () => void;
    readonly score_opening_hand_wasm: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly wasminteractivetable_action_to_mjai: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly wasminteractivetable_encode_obs: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly wasminteractivetable_ended: (a: number) => number;
    readonly wasminteractivetable_export_mjai_log: (a: number) => [number, number, number, number];
    readonly wasminteractivetable_honba: (a: number) => number;
    readonly wasminteractivetable_kyoku: (a: number) => number;
    readonly wasminteractivetable_kyotaku: (a: number) => number;
    readonly wasminteractivetable_length: (a: number) => number;
    readonly wasminteractivetable_new: (a: number, b: bigint, c: bigint, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly wasminteractivetable_paused_kyoku_end: (a: number) => number;
    readonly wasminteractivetable_player_meta_json: (a: number, b: number) => [number, number, number, number];
    readonly wasminteractivetable_poll: (a: number) => [number, number, number, number];
    readonly wasminteractivetable_scores_json: (a: number) => [number, number];
    readonly wasminteractivetable_snapshot: (a: number, b: number, c: number) => [number, number, number, number];
    readonly wasminteractivetable_step: (a: number, b: number, c: number) => [number, number, number, number];
    readonly wasminteractivetable_validate_reaction: (a: number, b: number, c: number, d: number) => [number, number];
    readonly wasmplayerstate_encode_obs: (a: number, b: number, c: number) => number;
    readonly wasmplayerstate_meta_json: (a: number) => [number, number];
    readonly wasmplayerstate_new: (a: number) => [number, number, number];
    readonly wasmplayerstate_public_snapshot: (a: number) => [number, number];
    readonly wasmplayerstate_update: (a: number, b: number, c: number) => [number, number, number, number];
    readonly wasmplayerstate_validate_reaction: (a: number, b: number, c: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
