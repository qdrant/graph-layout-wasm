/* tslint:disable */
/* eslint-disable */

/**
 * Layout parameters. Construct with `new WasmLayoutParams()` and
 * override fields as needed.
 */
export class LayoutParams {
    free(): void;
    [Symbol.dispose](): void;
    constructor();
    initial_alpha: number;
    min_dist: number;
    n_epochs: number;
    negative_sample_rate: number;
    repulsion_strength: number;
    seed: number;
    spread: number;
}

/**
 * Iterative Barnes-Hut t-SNE layout over a sparse knn graph.
 */
export class TsneLayout {
    free(): void;
    [Symbol.dispose](): void;
    current_epoch(): number;
    /**
     * Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
     */
    embedding(): Float32Array;
    is_done(): boolean;
    n_epochs(): number;
    /**
     * Same input contract as `UmapLayout`.
     */
    constructor(n: number, rows: Uint32Array, cols: Uint32Array, dists: Float32Array, params?: TsneParams | null);
    /**
     * Advance by up to `epochs` iterations; returns true when finished.
     */
    step(epochs: number): boolean;
}

/**
 * t-SNE parameters. Construct with `new TsneParams()` and override
 * fields as needed.
 */
export class TsneParams {
    free(): void;
    [Symbol.dispose](): void;
    constructor();
    early_exaggeration: number;
    learning_rate: number;
    n_epochs: number;
    perplexity: number;
    seed: number;
    theta: number;
}

/**
 * Iterative UMAP layout over a sparse knn graph.
 */
export class UmapLayout {
    free(): void;
    [Symbol.dispose](): void;
    current_epoch(): number;
    /**
     * Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
     */
    embedding(): Float32Array;
    is_done(): boolean;
    n_epochs(): number;
    /**
     * `n` — number of points; `rows`/`cols` — edge endpoints as indices
     * into the point list; `dists` — edge distances (non-negative,
     * lower = closer).
     */
    constructor(n: number, rows: Uint32Array, cols: Uint32Array, dists: Float32Array, params?: LayoutParams | null);
    /**
     * Advance by up to `epochs` epochs; returns true when finished.
     */
    step(epochs: number): boolean;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_get_layoutparams_initial_alpha: (a: number) => number;
    readonly __wbg_get_layoutparams_min_dist: (a: number) => number;
    readonly __wbg_get_layoutparams_n_epochs: (a: number) => number;
    readonly __wbg_get_layoutparams_negative_sample_rate: (a: number) => number;
    readonly __wbg_get_layoutparams_repulsion_strength: (a: number) => number;
    readonly __wbg_get_layoutparams_seed: (a: number) => number;
    readonly __wbg_get_layoutparams_spread: (a: number) => number;
    readonly __wbg_get_tsneparams_learning_rate: (a: number) => number;
    readonly __wbg_get_tsneparams_n_epochs: (a: number) => number;
    readonly __wbg_get_tsneparams_seed: (a: number) => number;
    readonly __wbg_get_tsneparams_theta: (a: number) => number;
    readonly __wbg_layoutparams_free: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_initial_alpha: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_min_dist: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_n_epochs: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_negative_sample_rate: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_repulsion_strength: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_seed: (a: number, b: number) => void;
    readonly __wbg_set_layoutparams_spread: (a: number, b: number) => void;
    readonly __wbg_set_tsneparams_learning_rate: (a: number, b: number) => void;
    readonly __wbg_set_tsneparams_n_epochs: (a: number, b: number) => void;
    readonly __wbg_set_tsneparams_seed: (a: number, b: number) => void;
    readonly __wbg_set_tsneparams_theta: (a: number, b: number) => void;
    readonly __wbg_tsnelayout_free: (a: number, b: number) => void;
    readonly __wbg_tsneparams_free: (a: number, b: number) => void;
    readonly __wbg_umaplayout_free: (a: number, b: number) => void;
    readonly layoutparams_new: () => number;
    readonly tsnelayout_current_epoch: (a: number) => number;
    readonly tsnelayout_embedding: (a: number) => [number, number];
    readonly tsnelayout_is_done: (a: number) => number;
    readonly tsnelayout_n_epochs: (a: number) => number;
    readonly tsnelayout_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly tsnelayout_step: (a: number, b: number) => number;
    readonly tsneparams_new: () => number;
    readonly umaplayout_current_epoch: (a: number) => number;
    readonly umaplayout_embedding: (a: number) => [number, number];
    readonly umaplayout_is_done: (a: number) => number;
    readonly umaplayout_n_epochs: (a: number) => number;
    readonly umaplayout_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly umaplayout_step: (a: number, b: number) => number;
    readonly __wbg_get_tsneparams_early_exaggeration: (a: number) => number;
    readonly __wbg_get_tsneparams_perplexity: (a: number) => number;
    readonly __wbg_set_tsneparams_early_exaggeration: (a: number, b: number) => void;
    readonly __wbg_set_tsneparams_perplexity: (a: number, b: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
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
