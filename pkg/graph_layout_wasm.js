/* @ts-self-types="./graph_layout_wasm.d.ts" */

/**
 * Layout parameters. Construct with `new WasmLayoutParams()` and
 * override fields as needed.
 */
export class LayoutParams {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        LayoutParamsFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_layoutparams_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get initial_alpha() {
        const ret = wasm.__wbg_get_layoutparams_initial_alpha(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get min_dist() {
        const ret = wasm.__wbg_get_layoutparams_min_dist(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get n_epochs() {
        const ret = wasm.__wbg_get_layoutparams_n_epochs(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get negative_sample_rate() {
        const ret = wasm.__wbg_get_layoutparams_negative_sample_rate(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get repulsion_strength() {
        const ret = wasm.__wbg_get_layoutparams_repulsion_strength(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get seed() {
        const ret = wasm.__wbg_get_layoutparams_seed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get spread() {
        const ret = wasm.__wbg_get_layoutparams_spread(this.__wbg_ptr);
        return ret;
    }
    constructor() {
        const ret = wasm.layoutparams_new();
        this.__wbg_ptr = ret;
        LayoutParamsFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * @param {number} arg0
     */
    set initial_alpha(arg0) {
        wasm.__wbg_set_layoutparams_initial_alpha(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set min_dist(arg0) {
        wasm.__wbg_set_layoutparams_min_dist(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set n_epochs(arg0) {
        wasm.__wbg_set_layoutparams_n_epochs(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set negative_sample_rate(arg0) {
        wasm.__wbg_set_layoutparams_negative_sample_rate(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set repulsion_strength(arg0) {
        wasm.__wbg_set_layoutparams_repulsion_strength(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set seed(arg0) {
        wasm.__wbg_set_layoutparams_seed(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set spread(arg0) {
        wasm.__wbg_set_layoutparams_spread(this.__wbg_ptr, arg0);
    }
}
if (Symbol.dispose) LayoutParams.prototype[Symbol.dispose] = LayoutParams.prototype.free;

/**
 * Iterative Barnes-Hut t-SNE layout over a sparse knn graph.
 */
export class TsneLayout {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TsneLayoutFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_tsnelayout_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    current_epoch() {
        const ret = wasm.tsnelayout_current_epoch(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
     * @returns {Float32Array}
     */
    embedding() {
        const ret = wasm.tsnelayout_embedding(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {boolean}
     */
    is_done() {
        const ret = wasm.tsnelayout_is_done(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    n_epochs() {
        const ret = wasm.tsnelayout_n_epochs(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Same input contract as `UmapLayout`.
     * @param {number} n
     * @param {Uint32Array} rows
     * @param {Uint32Array} cols
     * @param {Float32Array} dists
     * @param {TsneParams | null} [params]
     */
    constructor(n, rows, cols, dists, params) {
        const ptr0 = passArray32ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray32ToWasm0(cols, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF32ToWasm0(dists, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        let ptr3 = 0;
        if (!isLikeNone(params)) {
            _assertClass(params, TsneParams);
            ptr3 = params.__destroy_into_raw();
        }
        const ret = wasm.tsnelayout_new(n, ptr0, len0, ptr1, len1, ptr2, len2, ptr3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        TsneLayoutFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Advance by up to `epochs` iterations; returns true when finished.
     * @param {number} epochs
     * @returns {boolean}
     */
    step(epochs) {
        const ret = wasm.tsnelayout_step(this.__wbg_ptr, epochs);
        return ret !== 0;
    }
}
if (Symbol.dispose) TsneLayout.prototype[Symbol.dispose] = TsneLayout.prototype.free;

/**
 * t-SNE parameters. Construct with `new TsneParams()` and override
 * fields as needed.
 */
export class TsneParams {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        TsneParamsFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_tsneparams_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    get early_exaggeration() {
        const ret = wasm.__wbg_get_tsneparams_early_exaggeration(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get learning_rate() {
        const ret = wasm.__wbg_get_tsneparams_learning_rate(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get n_epochs() {
        const ret = wasm.__wbg_get_tsneparams_n_epochs(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get perplexity() {
        const ret = wasm.__wbg_get_tsneparams_perplexity(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get seed() {
        const ret = wasm.__wbg_get_tsneparams_seed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {number}
     */
    get theta() {
        const ret = wasm.__wbg_get_tsneparams_theta(this.__wbg_ptr);
        return ret;
    }
    /**
     * @param {number} arg0
     */
    set early_exaggeration(arg0) {
        wasm.__wbg_set_tsneparams_early_exaggeration(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set learning_rate(arg0) {
        wasm.__wbg_set_tsneparams_learning_rate(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set n_epochs(arg0) {
        wasm.__wbg_set_tsneparams_n_epochs(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set perplexity(arg0) {
        wasm.__wbg_set_tsneparams_perplexity(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set seed(arg0) {
        wasm.__wbg_set_tsneparams_seed(this.__wbg_ptr, arg0);
    }
    /**
     * @param {number} arg0
     */
    set theta(arg0) {
        wasm.__wbg_set_tsneparams_theta(this.__wbg_ptr, arg0);
    }
    constructor() {
        const ret = wasm.tsneparams_new();
        this.__wbg_ptr = ret;
        TsneParamsFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
}
if (Symbol.dispose) TsneParams.prototype[Symbol.dispose] = TsneParams.prototype.free;

/**
 * Iterative UMAP layout over a sparse knn graph.
 */
export class UmapLayout {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        UmapLayoutFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_umaplayout_free(ptr, 0);
    }
    /**
     * @returns {number}
     */
    current_epoch() {
        const ret = wasm.umaplayout_current_epoch(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Current 2D coordinates, row-major `[x0, y0, x1, y1, ...]`.
     * @returns {Float32Array}
     */
    embedding() {
        const ret = wasm.umaplayout_embedding(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @returns {boolean}
     */
    is_done() {
        const ret = wasm.umaplayout_is_done(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    n_epochs() {
        const ret = wasm.umaplayout_n_epochs(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * `n` — number of points; `rows`/`cols` — edge endpoints as indices
     * into the point list; `dists` — edge distances (non-negative,
     * lower = closer).
     * @param {number} n
     * @param {Uint32Array} rows
     * @param {Uint32Array} cols
     * @param {Float32Array} dists
     * @param {LayoutParams | null} [params]
     */
    constructor(n, rows, cols, dists, params) {
        const ptr0 = passArray32ToWasm0(rows, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray32ToWasm0(cols, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF32ToWasm0(dists, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        let ptr3 = 0;
        if (!isLikeNone(params)) {
            _assertClass(params, LayoutParams);
            ptr3 = params.__destroy_into_raw();
        }
        const ret = wasm.umaplayout_new(n, ptr0, len0, ptr1, len1, ptr2, len2, ptr3);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        UmapLayoutFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Advance by up to `epochs` epochs; returns true when finished.
     * @param {number} epochs
     * @returns {boolean}
     */
    step(epochs) {
        const ret = wasm.umaplayout_step(this.__wbg_ptr, epochs);
        return ret !== 0;
    }
}
if (Symbol.dispose) UmapLayout.prototype[Symbol.dispose] = UmapLayout.prototype.free;
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_92b29b0548f8b746: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg___wbindgen_throw_344f42d3211c4765: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./graph_layout_wasm_bg.js": import0,
    };
}

const LayoutParamsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_layoutparams_free(ptr, 1));
const TsneLayoutFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_tsnelayout_free(ptr, 1));
const TsneParamsFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_tsneparams_free(ptr, 1));
const UmapLayoutFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_umaplayout_free(ptr, 1));

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    return decodeText(ptr >>> 0, len);
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function isLikeNone(x) {
    return x === undefined || x === null;
}

function passArray32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getUint32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat32ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = module.ok && expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;


    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('graph_layout_wasm_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
