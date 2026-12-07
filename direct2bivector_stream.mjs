// @ts-check
/**
 * @file direct2bivector_stream.mjs
 * @description Zero-copy BYOB stream parser i WGSL dekvantizator za SWAN .swan binarne težine (4-bit SupraLibrix RP^1, 64 bivektorske ravni x 80D).
 */

// ============================================================================
// 1. WEBGPU WGSL DEQUANTIZATION SHADER (4-Bit RP^1 SupraLibrix -> 64 Bivector Planes)
// ============================================================================
export const SWAN_4BIT_BIVECTOR_WGSL = /* wgsl */ `
struct SwanParams {
    vocabSize  : u32,
    hiddenDim  : u32, // 5120D
    numPlanes  : u32, // 64
    subDim     : u32, // 80D
    scale      : f32,
};

@group(0) @binding(0) var<uniform> params : SwanParams;
@group(0) @binding(1) var<storage, read> W_q4 : array<u32>; // Pakovani 4-bit nibbli (8 po u32)
@group(0) @binding(2) var<storage, read_write> v_out : array<f32>; // Dekvantizovane bivektorske ravni

fn unpack_nibble(packed_val: u32, nibble_idx: u32) -> f32 {
    let shift = nibble_idx * 4u;
    let nibble = (packed_val >> shift) & 0xFu;
    
    // SupraLibrix RP^1 mapping: 0x9 = Omnidirectional Infinity (mapped to 0.0 for passband stability)
    if (nibble == 0x9u) {
        return 0.0;
    }
    let val_f = f32(nibble) - 8.0;
    return val_f * params.scale;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let tid = global_id.x;
    let total_elements = params.vocabSize * params.hiddenDim;
    if (tid >= total_elements) {
        return;
    }

    let u32_idx = tid / 8u;
    let nibble_idx = tid % 8u;
    let packed_word = W_q4[u32_idx];

    let dequant_val = unpack_nibble(packed_word, nibble_idx);
    v_out[tid] = dequant_val;
}
`;

// ============================================================================
// 2. SLAB ALLOCATOR (Zero-Copy Buffer Pool za BYOB Strimovanje)
// ============================================================================
export class SlabAllocator {
    /**
     * @param {number} chunkSize 16 MB podrazumevani bafer
     * @param {number} poolSize broj bafera
     */
    constructor(chunkSize = 16 * 1024 * 1024, poolSize = 4) {
        this.chunkSize = chunkSize;
        /** @type {ArrayBuffer[]} */
        this.pool = [];
        for (let i = 0; i < poolSize; i++) {
            this.pool.push(new ArrayBuffer(this.chunkSize));
        }
    }

    acquire() {
        return this.pool.pop() || new ArrayBuffer(this.chunkSize);
    }

    /** @param {ArrayBuffer} buffer */
    release(buffer) {
        if (buffer.byteLength === this.chunkSize) {
            this.pool.push(buffer);
        }
    }
}

// ============================================================================
// 3. SWAN BINARY HEADER PARSER & BYOB STREAM GENERATOR
// ============================================================================

/**
 * Validira i parsira binarno zaglavlje .swan formatiranog fajla.
 * @param {Uint8Array} headerBuffer 64-bajtno zaglavlje
 */
export function parseSwanHeader(headerBuffer) {
    if (headerBuffer.byteLength < 64) {
        throw new Error("[SWAN HEADER ERROR] Zaglavlje mora imati najmanje 64 bajta.");
    }
    const view = new DataView(headerBuffer.buffer, headerBuffer.byteOffset, headerBuffer.byteLength);
    const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
    
    if (magic !== "SWAN") {
        throw new Error(`[SWAN HEADER ERROR] Nevažeći magic header: '${magic}'. Očekivano 'SWAN'. Zabranjeni hardkodovani formati.`);
    }

    const version = view.getUint32(4, true);
    const vocabSize = view.getUint32(8, true);
    const hiddenDim = view.getUint32(12, true);
    const numPlanes = view.getUint32(16, true);
    const subDim = view.getUint32(20, true);
    const quantBits = view.getUint32(24, true);
    const scale = view.getFloat32(28, true);

    return { magic, version, vocabSize, hiddenDim, numPlanes, subDim, quantBits, scale, dataOffset: 64 };
}

/**
 * Async generator za strimovanje .swan binarne težine pomoću BYOB Reader-a bez sintetičkih težina.
 * @param {Object} options
 * @param {string} options.modelUrl HTTP/HTTPS adresa .swan fajla
 * @param {string} [options.authToken] Opcioni autorizacioni token (npr. GITHUB_TOKEN ili HF_TOKEN)
 * @param {number} [options.chunkSize] Veličina bafera (default 16MB)
 */
export async function* direct2bivectorSwanStream({ modelUrl, authToken, chunkSize = 16 * 1024 * 1024 }) {
    const headers = {};
    if (authToken) headers["Authorization"] = `Bearer ${authToken}`;

    const response = await fetch(modelUrl, { headers });
    if (!response.ok || !response.body) {
        throw new Error(`[SWAN STREAM ERROR] Neuspešno preuzimanje sa ${modelUrl} (Status: ${response.status})`);
    }

    const reader = response.body.getReader({ mode: "byob" });
    const allocator = new SlabAllocator(chunkSize, 4);

    let headerParsed = false;
    let swanMeta = null;
    let bytesReadTotal = 0;

    try {
        while (true) {
            const rawBuffer = allocator.acquire();
            const view = new Uint8Array(rawBuffer, 0, chunkSize);
            const { done, value } = await reader.read(view);

            if (done) {
                if (value && value.byteLength > 0) {
                    yield { chunk: new Uint8Array(value.buffer, value.byteOffset, value.byteLength), meta: swanMeta };
                }
                break;
            }

            const currentChunk = new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
            bytesReadTotal += currentChunk.byteLength;

            if (!headerParsed) {
                swanMeta = parseSwanHeader(currentChunk);
                headerParsed = true;
                console.log(`[SWAN STREAM] Uspešno parsiran .swan header: ${swanMeta.vocabSize}x${swanMeta.hiddenDim} (${swanMeta.quantBits}-bit RP^1)`);
            }

            yield { chunk: currentChunk, meta: swanMeta, bytesReadTotal };
            allocator.release(value.buffer);
        }
    } finally {
        reader.releaseLock();
    }
}
