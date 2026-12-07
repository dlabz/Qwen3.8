// @ts-check
/**
 * @file stream_all_shards.mjs
 * @description Fault-tolerant Deno streamer za preuzimanje i verifikaciju 18 .swan šardova pomoću BYOB zero-copy baferovanja i checkpoint praćenja.
 * Pokretanje: deno run --allow-net --allow-read --allow-write stream_all_shards.mjs <BASE_URL>
 */

import { direct2bivectorSwanStream, parseSwanHeader } from "./direct2bivector_stream.mjs";

const TOTAL_SHARDS = 18;
const MAX_RETRIES = 5;
const CHECKPOINT_FILE = "processed_shards.json";

/**
 * Pokreće strimovanje i verifikaciju svih 18 .swan šardova.
 * @param {string} baseUrl Bazna URL adresa gde se nalaze .swan šardovi
 */
export async function streamAllSwanShards(baseUrl) {
    if (!baseUrl) {
        throw new Error("[SWAN ERROR] Morate navesti baseUrl za preuzimanje šardova.");
    }

    console.log("====================================================");
    console.log(` 🚀 FAULT-TOLERANT SWAN BYOB STREAMER (${TOTAL_SHARDS} SHARDS)`);
    console.log("====================================================\n");

    let processedShards = new Set();
    try {
        const text = await Deno.readTextFile(CHECKPOINT_FILE);
        processedShards = new Set(JSON.parse(text));
        console.log(`✓ Pronađen checkpoint: ${processedShards.size}/${TOTAL_SHARDS} šardova obrađeno.\n`);
    } catch (_e) {
        console.log("ℹ️ Započinjem novu sesiju strimovanja.\n");
    }

    const saveCheckpoint = async () => {
        await Deno.writeTextFile(CHECKPOINT_FILE, JSON.stringify(Array.from(processedShards)));
    };

    let allSuccess = true;

    for (let i = 1; i <= TOTAL_SHARDS; i++) {
        const shardStr = String(i).padStart(5, "0");
        const fileName = `qwen3.8_27b_bivector_shard_${shardStr}.swan`;
        const shardUrl = `${baseUrl.replace(/\/$/, "")}/${fileName}`;

        if (processedShards.has(fileName)) {
            console.log(`⏩ [${i}/${TOTAL_SHARDS}] Šard ${fileName} je već verifikovan. Preskačem.`);
            continue;
        }

        let shardSuccess = false;

        for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
            console.log(`⏳ [${i}/${TOTAL_SHARDS}] Pokušaj ${attempt}/${MAX_RETRIES}: BYOB Strimovanje ${fileName}...`);
            try {
                let totalBytes = 0;
                let isFirstChunk = true;

                const stream = direct2bivectorSwanStream({
                    modelUrl: shardUrl,
                    chunkSize: 16 * 1024 * 1024 // 16 MB BYOB Bafer
                });

                for await (const { chunk } of stream) {
                    totalBytes += chunk.byteLength;
                    if (isFirstChunk) {
                        parseSwanHeader(chunk);
                        isFirstChunk = false;
                    }
                }

                if (totalBytes < 10 * 1024 * 1024) {
                    throw new Error(`Nekompletan fajl (${totalBytes} Bytova).`);
                }

                processedShards.add(fileName);
                await saveCheckpoint();
                console.log(`✓ Šard ${fileName} uspešno kompletiran! (${(totalBytes / (1024 * 1024)).toFixed(2)} MB)\n`);
                shardSuccess = true;
                break;
            } catch (err) {
                console.error(`⚠️ Greška pri strimovanju ${fileName} (Pokušaj ${attempt}): ${err.message}`);
                if (attempt < MAX_RETRIES) {
                    await new Promise(res => setTimeout(res, attempt * 2000));
                }
            }
        }

        if (!shardSuccess) {
            allSuccess = false;
            console.error(`❌ Šard ${fileName} nije uspeo nakon ${MAX_RETRIES} pokušaja. Zaustavljam izvršavanje.`);
            break;
        }
    }

    if (allSuccess) {
        console.log("====================================================");
        console.log("✓ SVIH 18 .SWAN ŠARDOVA SU USPEŠNO STRIMOVANI I VERIFIKOVANI!");
        console.log("====================================================\n");
    }
}

if (import.meta.main) {
    const targetUrl = Deno.args[0] || Deno.env.get("SWAN_WEIGHTS_URL");
    if (!targetUrl) {
        console.error("Upotreba: deno run --allow-net --allow-read --allow-write stream_all_shards.mjs <BASE_URL>");
        Deno.exit(1);
    }
    await streamAllSwanShards(targetUrl);
}
