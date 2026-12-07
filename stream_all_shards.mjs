// @ts-check
/**
 * @file stream_all_shards.mjs
 * @description Local or HTTP verification for SWAN .swan artifacts.
 * Usage:
 *   deno run --allow-net --allow-read --allow-write stream_all_shards.mjs <FILE_OR_URL>
 */

import { parseSwanHeader } from "./direct2bivector_stream.mjs";

const CHECKPOINT_FILE = "processed_shards.json";

/**
 * @param {string} source Local file path or HTTP(S) URL.
 */
export async function streamAllSwanShards(source) {
    if (!source) {
        throw new Error("[SWAN ERROR] Morate navesti fajl ili URL za verifikaciju.");
    }

    /** @type {AsyncIterable<Uint8Array> | null} */
    let chunks = null;
    let totalBytes = 0;

    if (/^https?:\/\//i.test(source)) {
        const response = await fetch(source);
        if (!response.ok || !response.body) {
            throw new Error(`[SWAN STREAM ERROR] HTTP ${response.status}: ${source}`);
        }
        chunks = (async function* () {
            const reader = response.body.getReader();
            try {
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    if (value) yield value;
                }
            } finally {
                reader.releaseLock();
            }
        })();
    } else {
        const file = await Deno.open(source, { read: true });
        const fileInfo = await file.stat();
        if (!fileInfo.isFile) {
            file.close();
            throw new Error(`[SWAN FILE ERROR] Nije običan fajl: ${source}`);
        }
        chunks = (async function* () {
            const buffer = new Uint8Array(16 * 1024 * 1024);
            try {
                while (true) {
                    const count = await file.read(buffer);
                    if (count === null || count === 0) break;
                    yield buffer.slice(0, count);
                }
            } finally {
                file.close();
            }
        })();
    }

    let header = null;
    for await (const chunk of chunks) {
        if (header === null) {
            parseSwanHeader(chunk);
            const view = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
            header = {
                magic: "SWAN",
                version: view.getUint32(4, true),
                vocabSize: view.getUint32(8, true),
                hiddenDim: view.getUint32(12, true),
                numPlanes: view.getUint32(16, true),
                subDim: view.getUint32(20, true),
                quantBits: view.getUint32(24, true),
                scale: view.getFloat32(28, true),
                dataOffset: 64,
            };
        }
        totalBytes += chunk.byteLength;
    }

    if (!header) {
        throw new Error("[SWAN ERROR] Fajl je prazan.");
    }
    if (totalBytes < 64) {
        throw new Error(`[SWAN ERROR] Nekompletan fajl (${totalBytes} bajtova).`);
    }

    await Deno.writeTextFile(CHECKPOINT_FILE, JSON.stringify([source]))
        .catch(() => undefined);

    console.log(`✓ SWAN verifikovan: ${source} (${(totalBytes / (1024 * 1024)).toFixed(2)} MB)`);
    return { source, header, totalBytes };
}

if (import.meta.main) {
    const target = Deno.args[0] || Deno.env.get("SWAN_WEIGHTS_URL") || Deno.env.get("SWAN_WEIGHTS_FILE");
    if (!target) {
        console.error("Upotreba: deno run --allow-net --allow-read --allow-write stream_all_shards.mjs <FILE_OR_URL>");
        Deno.exit(1);
    }
    await streamAllSwanShards(target);
}
