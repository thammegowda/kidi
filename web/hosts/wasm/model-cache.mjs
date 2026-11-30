const CACHE_NAME = 'kidi-model-v1';
export const MAX_WASM_MEMORY = 4 * 1024 ** 3;
export const webGpuSupport = () => globalThis.navigator?.gpu ? '' : 'this browser has no WebGPU';
let MODEL_HUB_REMOTE = 'https://huggingface.co';
const CHUNK_BYTES = 8 * 1024 * 1024;
// Whisper weights come from whisper.cpp's Q8_0 GGML files (a quarter of the FP32 Safetensors download), which the runtime
// converts to per-channel INT8 at load. The model's own repository supplies config and tokenizer files.
const WHISPER_GGML_REVISION = '5359861c739e955e79d9a303bcbc70fb988958b1';
const WHISPER_SIZES = {384: 'tiny', 512: 'base', 768: 'small'};
const isWhisper = config => config.model_type === 'whisper' &&
    config.architectures?.includes('WhisperForConditionalGeneration');
const isKidiOmniVoice = config => (config.model_type === 'omnivoice' || config.model_type === 'kidi_omnivoice') &&
    config.architectures?.includes('KidiOmniVoiceForTextToSpeech');
const safeRelativePath = value => typeof value === 'string' && value.length > 0 && !value.startsWith('/') &&
    !/[:\\]|(^|\/)\.\.(\/|$)/.test(value);
const isWeightFile = name => name.endsWith('.safetensors') || name.endsWith('.bin');
const TASK_KIND = {tts: 'TTS', asr: 'Speech', chat: 'Chat', translation: 'Translation'};

let packageSpecsPromise;
async function loadPackageSpecs() {
    packageSpecsPromise ??= (async () => {
        let text;
        if (typeof process !== 'undefined' && process.versions?.node) {
            const {readFile} = await import('node:fs/promises');
            const {dirname, join} = await import('node:path');
            const {fileURLToPath} = await import('node:url');
            try {
                text = await readFile(new URL('./packages.jsonl', import.meta.url), 'utf8');
            } catch {
                text = await readFile(
                    join(dirname(fileURLToPath(import.meta.url)), '../../../src/kidi/checkpoint/packages.jsonl'), 'utf8');
            }
        } else {
            const response = await fetch(new URL('./packages.jsonl', import.meta.url));
            if (!response.ok) throw new Error(`Unable to load packages.jsonl (HTTP ${response.status})`);
            text = await response.text();
        }
        const specs = new Map();
        for (const line of text.split(/\r?\n/)) {
            if (!line.trim()) continue;
            const spec = JSON.parse(line);
            specs.set(spec.model_type, spec);
        }
        return specs;
    })();
    return packageSpecsPromise;
}

function packageFiles(config, specs) {
    const spec = specs.get(config?.model_type);
    const files = spec ? [...spec.files, ...(spec.sidecars || [])] :
        ['model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'];
    const weights = safeRelativePath(config?.weights_file) ? config.weights_file : (files.find(isWeightFile) || 'model.safetensors');
    let metadata = files.filter(name => !isWeightFile(name) && name !== weights);
    if (config?.model_type === 'kidi_omnivoice' && config?.synthesis)
        metadata = metadata.filter(name => name !== 'model.yaml');
    for (const key of ['tokenizer_file', 'template_file', 'sentence_prefixes_file', 'lexicon_file']) {
        const value = config?.[key];
        if (safeRelativePath(value) && !metadata.includes(value)) metadata.push(value);
    }
    if (config?.model_type === 'kidi_omnivoice' && config?.synthesis && !config?.tokenizer_file)
        metadata = metadata.map(name => name === 'tokenizer.json.gz' ? 'tokenizer.json' : name);
    return {spec, weights, metadata};
}

function hasDefaultChatTemplate(config) {
    const template = config?.chat_template;
    return typeof template === 'string' ? template.length > 0 :
        Array.isArray(template) && template.some(entry => entry.name === 'default' &&
            typeof entry.template === 'string' && entry.template.length > 0);
}
// After the first load the cache keeps the INT8 checkpoint the runtime converted from the GGML weights, so reloads skip
// the conversion. The name changes with the GGML source and the conversion format.
const convertedSpeech = configUrl => new URL(`kidi-int8-v1-${WHISPER_GGML_REVISION.slice(0, 12)}.safetensors`, configUrl);
// Gemma weight chunks are cached with packed values already sign-flipped (see normalizationPlan), marked by this layout.
const SIGNED_WEIGHTS = 'gemma-signed-v1';
const REPO_ID = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const HUB_MODEL_ID = /^@([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)$/;
const hex = bytes => Array.from(new Uint8Array(bytes), byte => byte.toString(16).padStart(2, '0')).join('');

export function configureModelHub(remote) {
    const url = new URL(remote);
    const loopback = url.protocol === 'http:' && url.hostname === '127.0.0.1';
    if ((!loopback && url.protocol !== 'https:') || url.username || url.password || url.search || url.hash ||
        (url.pathname !== '/' && url.pathname !== ''))
        throw new Error('Model Hub remote must be a public HTTPS or loopback HTTP origin');
    MODEL_HUB_REMOTE = url.origin;
}
const referenceKey = modelId =>
    `https://kidi.invalid/__model_refs__/${encodeURIComponent(`${MODEL_HUB_REMOTE}/${modelId}`)}`;
const configUrl = (modelId, revision) => `${MODEL_HUB_REMOTE}/${modelId}/resolve/${revision}/config.json`;

async function resolveReference(source, cache, cacheOnly) {
    const value = String(source).trim();
    if (!value.startsWith('@'))
        return new URL(value, globalThis.location?.href || 'http://localhost/').href;
    const match = HUB_MODEL_ID.exec(value);
    if (!match) throw new Error(`Invalid Hugging Face model ID: ${value}`);
    const modelId = match[1];
    const key = referenceKey(modelId);
    const cached = cache && await cache.match(key);
    const cachedUrl = async () => {
        if (!cached) return null;
        const metadata = await cached.json();
        const expected = configUrl(modelId, metadata.revision);
        return /^[a-f0-9]{40}$/.test(metadata.revision) && metadata.url === expected ? expected : null;
    };
    if (cacheOnly) {
        const resolved = await cachedUrl();
        if (!resolved) throw new Error('Model cache has no resolved revision. Click Load model while online.');
        return resolved;
    }
    try {
        const path = modelId.split('/').map(encodeURIComponent).join('/');
        const response = await fetch(`${MODEL_HUB_REMOTE}/api/models/${path}/revision/main`,
            {mode: 'cors', credentials: 'omit', cache: 'no-cache', signal: AbortSignal.timeout(30000)});
        if (!response.ok) throw new Error(`Hugging Face model lookup HTTP ${response.status}`);
        const metadata = await response.json();
        if (!/^[a-f0-9]{40}$/.test(metadata.sha || '')) throw new Error('Hugging Face returned an invalid revision');
        const url = configUrl(modelId, metadata.sha);
        if (cache) await cache.put(key, new Response(JSON.stringify({modelId, revision: metadata.sha, url}),
            {headers: {'Content-Type': 'application/json'}}));
        return url;
    } catch (error) {
        const resolved = await cachedUrl();
        if (resolved) return resolved;
        throw error;
    }
}

export async function resolveModelSource(source, {cacheOnly = false} = {}) {
    const cache = await caches.open(CACHE_NAME);
    return resolveReference(source, cache, cacheOnly);
}

function hubFile(url) {
    const match = /^\/([^/]+)\/([^/]+)\/resolve\/([a-f0-9]{40})\/(.+)$/.exec(url.pathname);
    return match && {modelId: `${match[1]}/${match[2]}`, revision: match[3], name: match[4]};
}

async function cachedBytes(response, url) {
    const sizeHeader = response.headers.get('X-Kidi-Size');
    const total = sizeHeader === null ? NaN : Number(sizeHeader);
    const range = /^(\d+)-(\d+)$/.exec(url.searchParams.get('kidi_range') || '');
    if (range && Number.isSafeInteger(total) && total > 0) {
        const start = Number(range[1]), end = Number(range[2]);
        return Math.max(0, Math.min(end + 1, total) - start);
    }
    if (Number.isSafeInteger(total) && total >= 0) return total;
    const lengthHeader = response.headers.get('Content-Length');
    const length = lengthHeader === null ? NaN : Number(lengthHeader);
    if (Number.isSafeInteger(length) && length >= 0) return length;
    return (await response.arrayBuffer()).byteLength;
}

async function cacheInventory() {
    const cache = await caches.open(CACHE_NAME);
    const requests = await cache.keys();
    const references = new Map();
    const hubs = new Map();
    for (const request of requests) {
        const url = new URL(request.url);
        if (url.origin === 'https://kidi.invalid' && url.pathname.startsWith('/__model_refs__/')) {
            try {
                const metadata = await (await cache.match(request)).json();
                if (REPO_ID.test(metadata.modelId) && /^[a-f0-9]{40}$/.test(metadata.revision) &&
                    metadata.url === configUrl(metadata.modelId, metadata.revision))
                    references.set(metadata.url, {modelId: metadata.modelId, key: request.url});
            } catch {}
            continue;
        }
        const file = url.origin === new URL(MODEL_HUB_REMOTE).origin && hubFile(url);
        if (file) {
            const source = configUrl(file.modelId, file.revision);
            let model = hubs.get(source);
            if (!model) {
                model = {id: source, source, modelId: file.modelId, revision: file.revision,
                    files: new Map(), cacheKeys: new Set(), config: null};
                hubs.set(source, model);
            }
            const response = await cache.match(request);
            // Another worker can delete entries while this listing runs (the speech worker replaces GGML ranges).
            if (!response) continue;
            const record = model.files.get(file.name) || {name: file.name, bytes: 0};
            record.bytes += await cachedBytes(response.clone(), url);
            model.files.set(file.name, record);
            model.cacheKeys.add(request.url);
            if (file.name === 'config.json' && !url.search) {
                try { model.config = await response.json(); } catch {}
            }
        }
    }
    const specs = await loadPackageSpecs();
    const models = [];
    for (const model of hubs.values()) {
        const reference = references.get(model.source);
        if (reference) model.cacheKeys.add(reference.key);
        const files = [...model.files.values()].sort((left, right) => right.bytes - left.bytes);
        const kind = TASK_KIND[specs.get(model.config?.model_type)?.task] || 'Model';
        models.push({...model, name: reference?.modelId || model.modelId, kind, files,
            bytes: files.reduce((sum, file) => sum + file.bytes, 0), complete: await isModelCached(model.source)});
    }
    return {cache, models};
}

export async function listCachedModels() {
    const {models} = await cacheInventory();
    return models.map(({cacheKeys, ...model}) => model);
}

async function cachedFileInventory() {
    const cache = await caches.open(CACHE_NAME);
    const requests = await cache.keys();
    const owners = new Map();
    for (const request of requests) {
        if (!new URL(request.url).pathname.endsWith('/manifest.json')) continue;
        const response = await cache.match(request);
        if (!response) continue;
        const manifest = await response.json();
        if (manifest.version !== 1 || !Array.isArray(manifest.files)) continue;
        for (const file of manifest.files) {
            for (const chunk of file.chunks || []) {
                const key = new URL(`./__kidi_chunks__/${chunk.sha256}`, request.url).href;
                owners.set(key, new URL(file.name, request.url).href);
            }
        }
    }
    const files = new Map();
    for (const request of requests) {
        const response = await cache.match(request);
        if (!response) continue;
        const url = new URL(request.url);
        let bytes;
        if (response.headers.has('X-Kidi-Size') || response.headers.has('Content-Length')) {
            bytes = await cachedBytes(response, url);
        } else {
            bytes = 0;
            const reader = response.body?.getReader();
            if (reader) {
                try {
                    for (;;) {
                        const part = await reader.read();
                        if (part.done) break;
                        bytes += part.value.byteLength;
                    }
                } finally { reader.releaseLock(); }
            }
        }
        let id = owners.get(request.url);
        if (!id) {
            if (url.pathname.includes('/__kidi_chunks__/')) {
                id = new URL('./__unreferenced_package_data__', request.url).href;
            } else {
                url.searchParams.delete('kidi_range');
                id = url.href;
            }
        }
        const record = files.get(id) || {
            id,
            name: decodeURIComponent(new URL(id).pathname).replace('__unreferenced_package_data__', 'Unreferenced package data'),
            bytes: 0,
            keys: [],
        };
        record.bytes += bytes;
        record.keys.push(request.url);
        files.set(id, record);
    }
    return {cache, files: [...files.values()].sort((left, right) => right.bytes - left.bytes)};
}

export async function listCachedFiles() {
    const {files} = await cachedFileInventory();
    return files.map(({keys, ...file}) => file);
}

export async function deleteCachedFile(id) {
    return deleteCachedFiles([id]);
}

export async function deleteCachedFiles(ids) {
    const {cache, files} = await cachedFileInventory();
    const selected = new Set(ids);
    const targets = files.filter(file => selected.has(file.id));
    if (targets.length !== selected.size) throw new Error('Cached file no longer exists. Refresh the list.');
    const keys = new Set(targets.flatMap(file => file.keys));
    for (const key of keys) await cache.delete(key);
}

export async function deleteCachedModel(id) {
    const {cache, models} = await cacheInventory();
    const target = models.find(model => model.id === id);
    if (!target) return false;
    for (const key of target.cacheKeys) await cache.delete(key);
    return true;
}

export async function isModelCached(source) {
    try {
        const cache = await caches.open(CACHE_NAME);
        const url = new URL(await resolveReference(source, cache, true));
        const keys = new Set((await cache.keys()).map(request => request.url));
        if (!keys.has(url.href)) return false;
        if (url.pathname.endsWith('/config.json')) {
            if (url.origin !== new URL(MODEL_HUB_REMOTE).origin || url.search || url.hash ||
                !/^\/[^/]+\/[^/]+\/resolve\/[a-f0-9]{40}\/config\.json$/.test(url.pathname)) return false;
            const response = await cache.match(url.href);
            const config = await response.json();
            const specs = await loadPackageSpecs();
            const {spec, weights: weightsName, metadata: required} = packageFiles(config, specs);
            for (const name of required)
                if (!keys.has(new URL(name, url).href)) return false;
            if (spec?.task === 'chat') {
                const tokenizerUrl = new URL(required.find(name => name.endsWith('tokenizer_config.json')), url);
                const tokenizerConfig = await (await cache.match(tokenizerUrl.href)).json();
                if (!hasDefaultChatTemplate(tokenizerConfig) && !keys.has(new URL('chat_template.jinja', tokenizerUrl).href))
                    return false;
            }
            const complete = async file => {
                const key = new URL(file);
                key.searchParams.set('kidi_range', `0-${CHUNK_BYTES - 1}`);
                const first = await cache.match(key.href);
                const size = Number(first?.headers.get('X-Kidi-Size'));
                first?.body?.cancel().catch(() => {});
                if (!Number.isSafeInteger(size) || size <= 0 || size >= MAX_WASM_MEMORY) return false;
                for (let start = CHUNK_BYTES; start < size; start += CHUNK_BYTES) {
                    key.searchParams.set('kidi_range', `${start}-${Math.min(size, start + CHUNK_BYTES) - 1}`);
                    if (!keys.has(key.href)) return false;
                }
                return true;
            };
            if (!isWhisper(config)) return complete(new URL(weightsName, url));
            return await complete(convertedSpeech(url)) || complete(new URL('ggml-model.bin', url));
        }
        const manifest = await (await cache.match(url.href)).json();
        if (manifest.version !== 1 || !Array.isArray(manifest.files) || !/^[a-f0-9]{64}$/.test(manifest.id)) return false;
        for (const name of ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'])
            if (!manifest.files.some(file => file.name === name)) return false;
        return manifest.files.every(file => Array.isArray(file.chunks) && file.chunks.length &&
            file.chunks.every(chunk => keys.has(new URL(`./__kidi_chunks__/${chunk.sha256}`, url).href)));
    } catch { return false; }
}

function allocateWeights(module, size) {
    if (!Number.isSafeInteger(size) || size <= 0 || size >= MAX_WASM_MEMORY)
        throw new Error('Checkpoint exceeds the WebAssembly memory budget');
    const pointer = Number(module._malloc(size));
    if (!Number.isSafeInteger(pointer) || pointer <= 0 || pointer + size > module.HEAPU8.byteLength)
        throw new Error('Not enough WebAssembly memory for model weights');
    return pointer;
}

function mountWeights(module, pointer, size) {
    module.FS.createDataFile('/model', 'model.safetensors', new Uint8Array(), true, false);
    const node = module.FS.lookupPath('/model/model.safetensors').node;
    node.usedBytes = size;
    Object.defineProperty(node, 'contents', {get: () => new Uint8Array(module.HEAPU8.buffer, pointer, size)});
    node.stream_ops = {...node.stream_ops, mmap: (_stream, length, position, protection) => {
        if (!Number.isSafeInteger(position) || !Number.isSafeInteger(length) || position < 0 || length < 0 ||
            length > size - position || (protection & 2)) throw new Error('Invalid model mapping');
        return {ptr: pointer + position, allocated: false};
    }};
}

function normalizationPlan(config, header, dataBytes) {
    const quantization = config.quantization_config;
    const gemma = config.model_type === 'gemma4' && quantization?.quant_method === 'gemma' &&
        quantization.quantize_embeddings && config.text_config && !config.text_config.enable_moe_block;
    if (!gemma) throw new Error('Expected a supported Gemma 4 checkpoint');
    const widths = {BOOL: 1, U8: 1, I8: 1, U16: 2, I16: 2, F16: 2, BF16: 2,
        U32: 4, I32: 4, F32: 4, U64: 8, I64: 8, F64: 8};
    const ranges = [];
    for (const [name, tensor] of Object.entries(header)) {
        if (name === '__metadata__') continue;
        if (!tensor || !Array.isArray(tensor.shape) || !Array.isArray(tensor.data_offsets) ||
            tensor.data_offsets.length !== 2 || !widths[tensor.dtype]) throw new Error(`Invalid tensor: ${name}`);
        const [start, end] = tensor.data_offsets;
        const elements = tensor.shape.reduce((count, dimension) => {
            if (!Number.isSafeInteger(dimension) || dimension < 0) throw new Error(`Invalid shape: ${name}`);
            return count * dimension;
        }, 1);
        if (![start, end, elements, elements * widths[tensor.dtype]].every(Number.isSafeInteger) ||
            start < 0 || end < start || end > dataBytes || end - start !== elements * widths[tensor.dtype] ||
            start % widths[tensor.dtype]) throw new Error(`Invalid tensor range: ${name}`);
        let mask = 0, bits = 0;
        if (gemma && /\.(weight|embedding_quantized)$/.test(name) && ['U8', 'I8'].includes(tensor.dtype)) {
            const module = name.replace(/\.(weight|embedding_quantized)$/, '');
            if (quantization.modules_to_not_convert.some(excluded => module.includes(excluded)))
                throw new Error(`Unexpected quantized excluded tensor: ${name}`);
            const override = Object.entries(quantization.module_quant_configs)
                .find(([pattern]) => new RegExp(pattern).test(module));
            bits = override ? override[1].num_bits : quantization.num_bits;
            if (![2, 4, 8].includes(bits) || tensor.dtype !== (bits === 8 ? 'I8' : 'U8'))
                throw new Error(`Unsupported packed tensor: ${name}`);
            mask = bits === 2 ? 0xaa : bits === 4 ? 0x88 : 0;
            tensor.dtype = 'U8';
        }
        ranges.push({name, start, end, mask, bits});
    }
    ranges.sort((left, right) => left.start - right.start);
    let end = 0;
    for (const range of ranges) {
        if (range.start !== end) throw new Error('Overlapping or incomplete checkpoint tensors');
        end = range.end;
    }
    if (end !== dataBytes) throw new Error('Checkpoint tensor sizes do not cover the payload');
    return ranges;
}

const ALIGNMENT = 64;
const SHARD_BYTES = 256 * 1024 * 1024;
const alignUp = (value, alignment) => Math.ceil(value / alignment) * alignment;
// Chat never runs the audio tower, and per-layer embeddings are read a few rows per token, so neither needs heap space.
const EXTERNAL_TENSORS = new Set(['model.language_model.embed_tokens_per_layer.embedding_quantized']);
// With WebGPU, decoder projections are only read by GPU kernels, so they go straight to GPU buffers.
const DEVICE_TENSOR = /^model\.language_model\.layers\.\d+\..+\.weight$/;
const SHARED_KV_TENSOR =
    /^model\.language_model\.layers\.(\d+)\.self_attn\.(?:k_proj\.|v_proj\.|kv_proj\.|k_norm\.|k_cache_scale$|v_cache_scale$)/;
function isUnusedSharedKv(name, sharedBegin) {
    if (!Number.isFinite(sharedBegin)) return false;
    const match = SHARED_KV_TENSOR.exec(name);
    return Boolean(match && Number(match[1]) >= sharedBegin);
}
const placement = (range, gemma, gpu, sharedBegin = Infinity) => !gemma ? 'heap'
    : /^model\.(audio_tower|embed_audio)\./.test(range.name) || isUnusedSharedKv(range.name, sharedBegin) ? 'skip'
    : EXTERNAL_TENSORS.has(range.name) ? 'external'
    : gpu && range.bits && DEVICE_TENSOR.test(range.name) ? 'gpu' : 'heap';

// GPU kernels read 2- and 4-bit weights interleaved, so one shift and mask yields the four bytes of a dot product:
// within each 32-bit word, value `slot` moves to byte `slot % 4` at bit `bits * floor(slot / 4)`.
const interleaveTables = new Map();
function interleaveTable(bits) {
    if (!interleaveTables.has(bits)) {
        const table = new Uint32Array(4 * 256), slots = 32 / bits, mask = (1 << bits) - 1;
        for (let position = 0; position < 4; position++)
            for (let value = 0; value < 256; value++) {
                const input = (value << (8 * position)) >>> 0;
                let output = 0;
                for (let slot = 0; slot < slots; slot++)
                    output |= ((input >>> (slot * bits)) & mask) << (8 * (slot % 4) + bits * Math.floor(slot / 4));
                table[position * 256 + value] = output >>> 0;
            }
        interleaveTables.set(bits, table);
    }
    return interleaveTables.get(bits);
}
export function interleavePacked(bytes, bits) {
    if (bits !== 2 && bits !== 4) return;
    if (bytes.byteOffset % 4 || bytes.length % 4) throw new Error('Packed weights must occupy whole 32-bit words');
    const table = interleaveTable(bits), words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    for (let index = 0; index < words.length; index++) {
        const word = words[index];
        words[index] = (table[word & 255] | table[256 + ((word >>> 8) & 255)] |
            table[512 + ((word >>> 16) & 255)] | table[768 + (word >>> 24)]) >>> 0;
    }
}

function applyMask(bytes, mask) {
    if (!mask) return;
    const head = Math.min(bytes.length, (4 - bytes.byteOffset % 4) % 4);
    for (let index = 0; index < head; index++) bytes[index] ^= mask;
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset + head, (bytes.length - head) >>> 2);
    const wide = (mask * 0x01010101) >>> 0;
    for (let word = 0; word < words.length; word++) words[word] ^= wide;
    for (let index = head + words.length * 4; index < bytes.length; index++) bytes[index] ^= mask;
}

/// Compacted heap layout: excluded tensors removed, 64-byte aligned starts, and each gate projection followed directly by
/// its up projection so the runtime can view the pair as one fused matrix without copying. With `gpu`, decoder
/// projections are staged for GPU buffers instead, gate and up fused into one `gate_up_proj` buffer.
export function weightLayout(header, ranges, gemma, gpu = false, sharedBegin = Infinity) {
    const byName = new Map(ranges.map(range => [range.name, range]));
    const metadata = header.__metadata__;
    const layout = {header: metadata ? {__metadata__: metadata} : {}, tensors: [], external: [], device: [],
        dataBytes: 0};
    let cursor = 0;
    const place = (range, adjacent) => {
        range.target = placement(range, gemma, gpu, sharedBegin);
        if (range.target === 'skip') return;
        const info = header[range.name];
        if (range.target === 'gpu') {
            const bytes = range.end - range.start;
            if (adjacent) {
                const entry = layout.device.at(-1);
                entry.name = entry.name.replace('.mlp.gate_proj.', '.mlp.gate_up_proj.')
                                       .replace('.self_attn.k_proj.', '.self_attn.kv_proj.');
                entry.shape = [entry.shape[0] * 2, ...entry.shape.slice(1)];
                range.device = entry;
                range.offset = entry.bytes;
                entry.bytes += bytes;
                return;
            }
            range.device = {name: range.name, dtype: info.dtype, shape: [...info.shape], bits: range.bits, bytes};
            range.offset = 0;
            layout.device.push(range.device);
            return;
        }
        if (range.target === 'external') {
            const rowBytes = (range.end - range.start) / info.shape[0];
            const rowsPerShard = Math.max(1, Math.floor(SHARD_BYTES / rowBytes));
            const shardBytes = rowsPerShard * rowBytes;
            const shards = [];
            for (let start = 0; start < range.end - range.start; start += shardBytes)
                shards.push(new Uint8Array(Math.min(shardBytes, range.end - range.start - start)));
            range.table = {name: range.name, dtype: info.dtype, shape: info.shape, rowBytes, rowsPerShard, shardBytes, shards};
            layout.external.push(range.table);
            return;
        }
        range.offset = adjacent ? cursor : alignUp(cursor, ALIGNMENT);
        cursor = range.offset + range.end - range.start;
        layout.header[range.name] = {dtype: info.dtype, shape: info.shape, data_offsets: [range.offset, cursor]};
        layout.tensors.push(range);
    };
    for (const range of ranges) {
        if ((range.name.includes('.mlp.up_proj.') && byName.has(range.name.replace('.mlp.up_proj.', '.mlp.gate_proj.'))) ||
            (range.name.includes('.self_attn.v_proj.') && byName.has(range.name.replace('.self_attn.v_proj.', '.self_attn.k_proj.'))))
            continue;
        place(range, false);
        const partner = byName.get(range.name.includes('.mlp.gate_proj.')
            ? range.name.replace('.mlp.gate_proj.', '.mlp.up_proj.')
            : range.name.replace('.self_attn.k_proj.', '.self_attn.v_proj.'));
        if (partner && partner !== range) place(partner, range.target === 'heap' || range.target === 'gpu');
    }
    layout.dataBytes = cursor;
    const json = new TextEncoder().encode(JSON.stringify(layout.header));
    layout.headerBytes = alignUp(8 + json.byteLength, ALIGNMENT) - 8;
    layout.headerJson = json;
    layout.totalBytes = 8 + layout.headerBytes + layout.dataBytes;
    return layout;
}

function externalTables(module, tables, device = []) {
    const byName = new Map(tables.map(table => [table.name, table]));
    return {
        bytes: tables.reduce((sum, table) => sum + table.shards.reduce((total, shard) => total + shard.byteLength, 0), 0),
        deviceBytes: device.reduce((sum, entry) => sum + entry.bytes, 0),
        // GPU buffers the runtime adopts by name; ownership passes to Wasm when taken.
        gpu: new Map(device.map(entry => [entry.name, {handle: entry.handle, layout: entry.layout}])),
        gather(name, rowsAddress, count, destination, rowBytes) {
            const table = byName.get(name);
            if (!table || table.rowBytes !== rowBytes) throw new Error(`Unknown external table ${name}`);
            const heap = module.HEAPU8;
            const rows = new Int32Array(heap.buffer, rowsAddress, count);
            for (let index = 0; index < count; index++) {
                const row = rows[index];
                if (!Number.isInteger(row) || row < 0 || row >= table.shape[0]) throw new Error(`Row ${row} outside ${name}`);
                const shard = Math.floor(row / table.rowsPerShard), offset = (row - shard * table.rowsPerShard) * rowBytes;
                heap.set(table.shards[shard].subarray(offset, offset + rowBytes), destination + index * rowBytes);
            }
        },
    };
}

async function loadHubModel(module, source, progress, cache, warning, cacheOnly, gpu) {
    const configUrl = new URL(source);
    if (configUrl.origin !== new URL(MODEL_HUB_REMOTE).origin || configUrl.search || configUrl.hash ||
        !/^\/[^/]+\/[^/]+\/resolve\/[a-f0-9]{40}\/config\.json$/.test(configUrl.pathname))
        throw new Error('Use a public Hugging Face config.json URL pinned to a full commit SHA');
    const metrics = {totalBytes: 0, loadedBytes: 0, cachedBytes: 0, downloadedBytes: 0};
    const report = file => progress({...metrics, warning, file});
    const put = async (key, bytes, total, layout) => {
        if (!cache) return;
        try {
            await cache.put(key, new Response(bytes, {headers: {'X-Kidi-Size': String(total),
                ...(layout ? {'X-Kidi-Layout': layout} : {})}}));
        } catch (error) { warning = `Model cache incomplete: ${error.message}`; cache = null; }
    };
    // `cacheUrl` names the cached copy when the bytes come from another repository. `prepare(bytes, start, total)`
    // rewrites downloaded bytes in place before they are cached under `layout`; `probe` returns null instead of
    // downloading what is not cached.
    const get = async (url, start, end, {cacheUrl = url, prepare, layout, probe = false} = {}) => {
        const ranged = start !== undefined;
        const key = new URL(cacheUrl);
        if (ranged) key.searchParams.set('kidi_range', `${start}-${end}`);
        const saved = cache && await cache.match(key.href);
        if (saved) {
            const bytes = await saved.arrayBuffer();
            const total = Number(saved.headers.get('X-Kidi-Size'));
            // Sizes catch truncated entries. Contents are not hashed again: that cost about 1 s per Gemma reload.
            if (Number.isSafeInteger(total) && total > 0 &&
                bytes.byteLength === (ranged ? Math.min(end + 1, total) - start : total)) {
                metrics.cachedBytes += bytes.byteLength;
                if (prepare && saved.headers.get('X-Kidi-Layout') !== layout) {
                    // Cached by an earlier version as upstream bytes: rewrite once. A failed rewrite keeps the old
                    // entry, which the next load converts again, and must not stop this load reading the cache.
                    prepare(new Uint8Array(bytes), start ?? 0, total);
                    await cache.put(key.href, new Response(bytes, {headers: {'X-Kidi-Size': String(total),
                        'X-Kidi-Layout': layout}})).catch(() => {});
                }
                return {bytes, total};
            }
            await cache.delete(key.href);
        }
        if (probe) return null;
        if (cacheOnly) throw new Error('Model cache incomplete or damaged. Click Load model to download missing data.');
        const request = cacheUrl === url ? key : url;
        let response;
        try {
            response = await fetch(request, {mode: 'cors', credentials: 'omit',
                headers: ranged ? {Range: `bytes=${start}-${end}`} : {}, signal: AbortSignal.timeout(120000)});
        } catch (error) {
            throw new Error(`Model fetch failed for ${request.href}: ${error.message}`, {cause: error});
        }
        let total;
        if (ranged) {
            const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(response.headers.get('Content-Range') || '');
            if (response.status !== 206 || !range || Number(range[1]) !== start ||
                Number(range[2]) !== Math.min(end, Number(range[3]) - 1)) {
                await response.body?.cancel();
                throw new Error(`Invalid byte-range response (HTTP ${response.status})`);
            }
            total = Number(range[3]);
        } else if (!response.ok) {
            await response.body?.cancel();
            throw new Error(`Model metadata HTTP ${response.status}`);
        }
        const bytes = await response.arrayBuffer();
        total ??= bytes.byteLength;
        if (!Number.isSafeInteger(total) || total <= 0 || total >= MAX_WASM_MEMORY ||
            (ranged && bytes.byteLength !== Math.min(end + 1, total) - start))
            throw new Error('Truncated or oversized model response');
        metrics.downloadedBytes += bytes.byteLength;
        prepare?.(new Uint8Array(bytes), start ?? 0, total);
        await put(key.href, bytes, total, layout);
        return {bytes, total};
    };
    // Reads a ranged file in CHUNK_BYTES pieces, passing each to `sink(bytes, start, total)`; false when `probe` finds a
    // piece missing.
    const readRanges = async (url, sink, options = {}) => {
        for (let start = 0, total; total === undefined || start < total; start += CHUNK_BYTES) {
            const part = await get(url, start, (start ? Math.min(total, start + CHUNK_BYTES) : CHUNK_BYTES) - 1, options);
            if (!part) return false;
            if (total !== undefined && part.total !== total) throw new Error('Checkpoint size changed during download');
            total = part.total;
            sink(new Uint8Array(part.bytes), start, total);
        }
        return true;
    };
    const specs = await loadPackageSpecs();
    const configData = await get(configUrl);
    const config = JSON.parse(new TextDecoder().decode(configData.bytes));
    const {spec, weights: packageWeights, metadata: packageMetadata} = packageFiles(config, specs);
    const writeMetadata = async names => {
        module.FS.writeFile('/model/config.json', new Uint8Array(configData.bytes));
        const pending = [...names];
        for (const name of pending) {
            const file = await get(new URL(name, configUrl));
            const path = `/model/${name}`;
            const directory = path.slice(0, path.lastIndexOf('/'));
            if (directory !== '/model') module.FS.mkdirTree(directory);
            module.FS.writeFile(path, new Uint8Array(file.bytes));
            metrics.totalBytes += file.bytes.byteLength;
            metrics.loadedBytes += file.bytes.byteLength;
            report(name);
            if (spec?.task === 'chat' && name.endsWith('tokenizer_config.json') &&
                !hasDefaultChatTemplate(JSON.parse(new TextDecoder().decode(file.bytes)))) {
                const template = name.replace(/tokenizer_config\.json$/, 'chat_template.jinja');
                if (!pending.includes(template)) pending.push(template);
            }
        }
    };
    if (isKidiOmniVoice(config)) {
        module.FS.mkdir('/model');
        metrics.totalBytes += configData.bytes.byteLength;
        metrics.loadedBytes += configData.bytes.byteLength;
        await writeMetadata(packageMetadata);
        const weightsUrl = new URL(packageWeights, configUrl);
        let pointer = 0;
        let total = 0;
        await readRanges(weightsUrl, (bytes, start, size) => {
            if (!pointer) {
                total = size;
                pointer = allocateWeights(module, size);
                metrics.totalBytes += size;
            }
            module.HEAPU8.set(bytes, pointer + start);
            metrics.loadedBytes += bytes.length;
            report(packageWeights);
        });
        mountWeights(module, pointer, total);
        return {...metrics, warning, model: config.name || 'OmniVoice-q8',
            precision: config.quantization_config?.format || config.quantization?.format || 'signed INT8',
            id: configUrl.href, heapWeightBytes: total, externalWeightBytes: 0};
    }
    if (isWhisper(config)) {
        const size = WHISPER_SIZES[config.d_model];
        if (!size || config.vocab_size !== 51865) throw new Error('Expected multilingual Whisper Tiny, Base, or Small');
        module.FS.mkdir('/model');
        await writeMetadata(packageMetadata);
        const modelName = config._name_or_path?.split('/').at(-1) || `whisper-${size}`;
        const precision = 'INT8 from GGML Q8_0';
        // Earlier versions cached the FP32 Safetensors checkpoint, which is no longer read.
        const stale = new URL('model.safetensors', configUrl).href;
        if (cache) for (const request of await cache.keys()) if (request.url.startsWith(stale)) await cache.delete(request);
        let pointer = 0, total = 0;
        const converted = convertedSpeech(configUrl), before = {...metrics};
        const reused = await readRanges(converted, (bytes, start, size) => {
            if (!pointer) {
                total = size;
                pointer = allocateWeights(module, total);
                metrics.totalBytes += total;
            }
            module.HEAPU8.set(bytes, pointer + start);
            metrics.loadedBytes += bytes.length;
            report('model.safetensors');
        }, {probe: true});
        if (reused) {
            mountWeights(module, pointer, total);
            return {...metrics, warning, model: modelName, precision, id: configUrl.href, heapWeightBytes: total,
                externalWeightBytes: 0};
        }
        // A partially cached conversion is converted again; its bytes read so far do not count.
        if (pointer) {
            module._free(pointer);
            Object.assign(metrics, before);
        }
        // The runtime converts these weights while loading (`kidi_load_asr`); `storeConvertedSpeech` then caches the
        // result in their place.
        const source = `${MODEL_HUB_REMOTE}/ggerganov/whisper.cpp/resolve/${WHISPER_GGML_REVISION}/ggml-${size}-q8_0.bin`;
        let weights;
        await readRanges(source, (bytes, start, size) => {
            if (!weights) {
                weights = new Uint8Array(size);
                metrics.totalBytes += size;
            }
            weights.set(bytes, start);
            metrics.loadedBytes += bytes.length;
            report('ggml-model.bin');
        }, {cacheUrl: new URL('ggml-model.bin', configUrl)});
        module.FS.writeFile('/model/ggml-model.bin', weights, {canOwn: true});
        return {...metrics, warning, model: modelName, precision, id: configUrl.href, heapWeightBytes: 0,
            externalWeightBytes: weights.length, convertedUrl: converted.href};
    }
    const weightsUrl = new URL(packageWeights, configUrl);
    let plan;
    const planFor = (bytes, total) => {
        const headerBytes = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
        if (!Number.isSafeInteger(headerBytes) || headerBytes < 2 || headerBytes + 8 > bytes.byteLength)
            throw new Error('Safetensors header must fit in the first download chunk');
        const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerBytes)));
        return {headerBytes, header, ranges: normalizationPlan(config, header, total - 8 - headerBytes)};
    };
    // Downloaded chunks are sign-flipped once, before caching, so reloads copy weights without rewriting them. Header
    // bytes are never masked, so the plan can be read from either form of the first chunk.
    const signPacked = (bytes, fileStart, total) => {
        plan ??= planFor(bytes, total);
        const payload = 8 + plan.headerBytes, fileEnd = fileStart + bytes.length;
        for (const range of plan.ranges) {
            const begin = Math.max(payload + range.start, fileStart), end = Math.min(payload + range.end, fileEnd);
            if (range.mask && begin < end) applyMask(bytes.subarray(begin - fileStart, end - fileStart), range.mask);
        }
    };
    const signed = {prepare: signPacked, layout: SIGNED_WEIGHTS};
    const first = await get(weightsUrl, 0, CHUNK_BYTES - 1, signed);
    const size = first.total;
    plan ??= planFor(new Uint8Array(first.bytes), size);
    const {headerBytes, header, ranges} = plan;
    const hiddenLayers = Number(config.text_config?.num_hidden_layers);
    const sharedLayers = Number(config.text_config?.num_kv_shared_layers || 0);
    const sharedBegin = Number.isInteger(hiddenLayers) && Number.isInteger(sharedLayers) && sharedLayers > 0
        ? hiddenLayers - sharedLayers : Infinity;
    const layout = weightLayout(header, ranges, true, Boolean(gpu), sharedBegin);
    metrics.totalBytes = size + configData.bytes.byteLength;
    metrics.loadedBytes = configData.bytes.byteLength;
    const pointer = allocateWeights(module, layout.totalBytes + ALIGNMENT);
    const base = alignUp(pointer, ALIGNMENT), data = base + 8 + layout.headerBytes, payload = 8 + headerBytes;
    let next = 0;
    const store = (chunk, fileStart) => {
        const bytes = new Uint8Array(chunk), fileEnd = fileStart + bytes.length;
        while (next < ranges.length && payload + ranges[next].end <= fileStart) next++;
        for (let index = next; index < ranges.length && payload + ranges[index].start < fileEnd; index++) {
            const range = ranges[index];
            const begin = Math.max(payload + range.start, fileStart), end = Math.min(payload + range.end, fileEnd);
            if (begin >= end || range.target === 'skip') continue;
            const piece = bytes.subarray(begin - fileStart, end - fileStart);
            let within = begin - payload - range.start;
            if (range.target === 'heap') {
                module.HEAPU8.set(piece, data + range.offset + within);
                continue;
            }
            if (range.target === 'gpu') {
                const entry = range.device;
                entry.staging ??= new Uint8Array(entry.bytes);
                entry.staging.set(piece, range.offset + within);
                entry.received = (entry.received ?? 0) + piece.length;
                if (entry.received === entry.bytes) {
                    interleavePacked(entry.staging, entry.bits);
                    entry.handle = gpu.allocate(entry.bytes);
                    gpu.upload(entry.handle, 0, entry.staging);
                    entry.layout = entry.bits === 2 || entry.bits === 4 ? entry.bits : 0;
                    entry.staging = null;
                }
                continue;
            }
            for (let consumed = 0; consumed < piece.length;) {
                const {shardBytes, shards} = range.table;
                const shard = Math.floor(within / shardBytes), inner = within - shard * shardBytes;
                const count = Math.min(piece.length - consumed, shardBytes - inner);
                shards[shard].set(piece.subarray(consumed, consumed + count), inner);
                consumed += count;
                within += count;
            }
        }
        metrics.loadedBytes += bytes.length;
        report('model.safetensors');
    };
    store(first.bytes, 0);
    for (let start = first.bytes.byteLength; start < size; start += CHUNK_BYTES) {
        const part = await get(weightsUrl, start, Math.min(size, start + CHUNK_BYTES) - 1, signed);
        if (part.total !== size) throw new Error('Checkpoint size changed during download');
        store(part.bytes, start);
    }
    new DataView(module.HEAPU8.buffer, base, 8).setBigUint64(0, BigInt(layout.headerBytes), true);
    module.HEAPU8.fill(32, base + 8, data);
    module.HEAPU8.set(layout.headerJson, base + 8);
    module.FS.mkdir('/model');
    mountWeights(module, base, layout.totalBytes);
    if (layout.device.some(entry => !entry.handle)) throw new Error('Incomplete GPU weight upload');
    module.kidiExternal = externalTables(module, layout.external, layout.device);
    await writeMetadata(packageMetadata);
    module.FS.writeFile('/model/config.json', new TextEncoder().encode(JSON.stringify({
        ...config, packed_weights_signed: true,
        external_tensors: [...layout.external, ...layout.device].map(table => ({name: table.name,
            dtype: table.dtype.toLowerCase(), shape: table.shape})),
        decode: {maximum_new_tokens: 1024, context_size: 9216}})));
    return {...metrics, warning, model: 'Gemma 4 E2B IT', precision: 'QAT mixed 2/4/8-bit', id: configUrl.href,
        heapWeightBytes: layout.totalBytes, externalWeightBytes: module.kidiExternal.bytes,
        gpuWeightBytes: module.kidiExternal.deviceBytes};
}

/// Loads a model into `module`. With a WebGPU runtime `gpu`, decoder projection weights go straight to GPU buffers.
export async function loadModel(module, manifestUrl, progress, {cacheOnly = false, gpu = null} = {}) {
    let cache;
    let warning = '';
    try { cache = await caches.open(CACHE_NAME); }
    catch (error) { warning = `Persistent cache unavailable: ${error.message}`; }
    manifestUrl = await resolveReference(manifestUrl, cache, cacheOnly);
    if (new URL(manifestUrl).pathname.endsWith('/config.json'))
        return loadHubModel(module, manifestUrl, progress, cache, warning, cacheOnly, gpu);
    let response;
    if (cacheOnly) {
        response = cache && await cache.match(manifestUrl);
        if (!response) throw new Error('Model cache incomplete. Click Load model to download missing data.');
    } else try {
        response = await fetch(manifestUrl, {cache: 'no-cache'});
        if (!response.ok) throw new Error(`Manifest HTTP ${response.status}`);
        if (cache) await cache.put(manifestUrl, response.clone()).catch(error => { warning = error.message; });
    } catch (error) {
        response = cache && await cache.match(manifestUrl);
        if (!response) throw error;
    }
    const manifest = await response.json();
    if (manifest.version !== 1 || !Array.isArray(manifest.files) || !/^[a-f0-9]{64}$/.test(manifest.id))
        throw new Error('Invalid model manifest');
    const names = new Set();
    const allowed = new Set([
        'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
        'sentence-prefixes.tsv', 'synthesis_template.jinja', 'NOTICE',
        'licenses/OMNIVOICE-CC-BY-NC-4.0.txt', 'licenses/META-LLAMA-3-LICENSE.txt',
        'licenses/META-LLAMA-3-USE-POLICY.md', 'licenses/HIGGS-AUDIO-2-LICENSE.txt',
    ]);
    for (const file of manifest.files) {
        if (!allowed.has(file.name) || names.has(file.name) || !Number.isSafeInteger(file.size) || file.size <= 0 ||
            file.size >= (file.name === 'model.safetensors' ? MAX_WASM_MEMORY : 64 * 1024 * 1024) ||
            !Array.isArray(file.chunks) || file.chunks.reduce((sum, chunk) => sum + chunk.size, 0) !== file.size)
            throw new Error('Invalid model file');
        names.add(file.name);
        for (const chunk of file.chunks) {
            if (!Number.isInteger(chunk.size) || chunk.size < 1 || chunk.size > 256 * 1024 * 1024 ||
                !/^[a-f0-9]{64}$/.test(chunk.sha256) || typeof chunk.url !== 'string' || /[:\\]|(^|\/)\.\.(\/|$)/.test(chunk.url))
                throw new Error('Invalid model chunk');
        }
    }
    for (const name of ['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'])
        if (!names.has(name)) throw new Error(`Missing ${name}`);
    module.FS.mkdir('/model');
    const metrics = {totalBytes: manifest.files.reduce((sum, file) => sum + file.size, 0), loadedBytes: 0, cachedBytes: 0, downloadedBytes: 0};
    for (const file of [...manifest.files].sort((left, right) => right.size - left.size)) {
        const weights = file.name === 'model.safetensors';
        const pointer = weights ? allocateWeights(module, file.size) : 0;
        const smallFile = weights ? null : new Uint8Array(file.size);
        let offset = 0;
        for (const chunk of file.chunks) {
            const key = new URL(`./__kidi_chunks__/${chunk.sha256}`, manifestUrl).href;
            const verify = async data => data.byteLength === chunk.size && hex(await crypto.subtle.digest('SHA-256', data)) === chunk.sha256;
            let data;
            let cached = cache && await cache.match(key);
            if (cached) {
                // Chunks are verified when downloaded; the cached copy is only checked for truncation.
                data = await cached.arrayBuffer();
                if (data.byteLength !== chunk.size) { await cache.delete(key); cached = null; data = null; }
            }
            if (!cached) {
                if (cacheOnly) throw new Error('Model cache incomplete or damaged. Click Load model to download missing data.');
                const downloaded = await fetch(new URL(chunk.url, manifestUrl));
                if (!downloaded.ok) throw new Error(`Model download HTTP ${downloaded.status}`);
                data = await downloaded.arrayBuffer();
                if (!await verify(data)) throw new Error(`Model checksum mismatch: ${chunk.url}`);
                metrics.downloadedBytes += data.byteLength;
                if (cache) {
                    try { await cache.put(key, new Response(data)); }
                    catch (error) { warning = `Model cache incomplete: ${error.message}`; cache = null; }
                }
            } else metrics.cachedBytes += data.byteLength;
            if (weights) module.HEAPU8.set(new Uint8Array(data), pointer + offset);
            else smallFile.set(new Uint8Array(data), offset);
            offset += data.byteLength;
            metrics.loadedBytes += data.byteLength;
            progress({...metrics, warning, file: file.name});
        }
        if (weights) mountWeights(module, pointer, file.size);
        else {
            const path = `/model/${file.name}`;
            const separator = path.lastIndexOf('/');
            if (separator > 0) module.FS.mkdirTree(path.slice(0, separator));
            module.FS.writeFile(path, smallFile);
        }
    }
    const heapWeightBytes = manifest.files.find(file => file.name === 'model.safetensors').size;
    return {...metrics, warning, model: manifest.name, precision: manifest.precision, id: manifest.id,
        heapWeightBytes, externalWeightBytes: 0};
}

/// Call after `kidi_load_asr` on a model that `loadModel` returned with `convertedUrl`: the runtime converted the GGML
/// weights and wrote the INT8 checkpoint beside them. That checkpoint replaces the GGML download in the cache, so later
/// loads skip the conversion, and both files leave the virtual file system.
export async function storeConvertedSpeech(module, loaded) {
    const directory = '/model/ggml-model.bin.kidi-int8-v1';
    if (module.FS.analyzePath('/model/ggml-model.bin').exists) module.FS.unlink('/model/ggml-model.bin');
    if (!loaded.convertedUrl || !module.FS.analyzePath(directory).exists) return;
    const node = module.FS.lookupPath(`${directory}/model.safetensors`).node;
    const bytes = node.contents.subarray(0, node.usedBytes);
    for (const name of module.FS.readdir(directory)) if (name !== '.' && name !== '..') module.FS.unlink(`${directory}/${name}`);
    module.FS.rmdir(directory);
    const cache = await caches.open(CACHE_NAME);
    const key = new URL(loaded.convertedUrl);
    try {
        for (let start = 0; start < bytes.length; start += CHUNK_BYTES) {
            // Range keys match the loader's reads: the first piece is always named by a whole chunk.
            key.searchParams.set('kidi_range', `${start}-${(start ? Math.min(bytes.length, start + CHUNK_BYTES) : CHUNK_BYTES) - 1}`);
            await cache.put(key.href, new Response(bytes.subarray(start, start + CHUNK_BYTES),
                {headers: {'X-Kidi-Size': String(bytes.length)}}));
        }
    } catch (error) {
        for (const request of await cache.keys()) if (request.url.startsWith(loaded.convertedUrl)) await cache.delete(request);
        throw error;
    }
    const ggml = new URL('ggml-model.bin', loaded.convertedUrl).href;
    for (const request of await cache.keys()) if (request.url.startsWith(ggml)) await cache.delete(request);
}

export async function clearModelCache() { return caches.delete(CACHE_NAME); }