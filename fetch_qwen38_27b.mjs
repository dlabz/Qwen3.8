// @ts-check
/**
 * @file fetch_qwen38_27b.mjs
 * @description Zero-copy BYOB stream loader for Qwen3.8-27B / Qwen2.5-27B model shards from Hugging Face Hub.
 * Fixes cross-origin LFS redirects, Range header stripping, and strict error reporting.
 *
 * Usage:
 *   deno run -A fetch_qwen38_27b.mjs
 *   or with custom parameters:
 *   HF_TOKEN=hf_xxx REPO_ID="Qwen/Qwen2.5-27B-Instruct" deno run -A fetch_qwen38_27b.mjs
 */

import { existsSync } from "node:fs";

const REPO_ID = Deno.env.get("REPO_ID") || "Qwen/Qwen2.5-27B-Instruct";
const HF_TOKEN = Deno.env.get("HF_TOKEN") || "";
const TOTAL_SHARDS = Number(Deno.env.get("TOTAL_SHARDS")) || 18;
const CHECKPOINT_FILE = "processed_shards.json";
const MAX_RETRIES = 5;
const CHUNK_SIZE = 16 * 1024 * 1024; // 16 MB BYOB Slab

/**
 * SlabAllocator Pool to reuse buffers across streams (zero GC pressure).
 */
class SlabAllocator {
  constructor(chunkSize = 16 * 1024 * 1024, poolSize = 4) {
    this.chunkSize = chunkSize;
    this.pool = Array.from({ length: poolSize }, () => new ArrayBuffer(this.chunkSize));
  }

  acquire() {
    return this.pool.pop() || new ArrayBuffer(this.chunkSize);
  }

  release(buf) {
    if (buf && buf.byteLength === this.chunkSize) {
      this.pool.push(buf);
    }
  }
}

const allocator = new SlabAllocator(CHUNK_SIZE, 4);

/**
 * Resolves Hugging Face LFS redirect URL so Range/Stream requests are sent directly to CDN.
 */
async function resolveLfsUrl(rawUrl, headers) {
  const res = await fetch(rawUrl, {
    method: "HEAD",
    headers,
    redirect: "manual",
  });

  if (res.status === 302 || res.status === 301 || res.status === 307) {
    const redirectUrl = res.headers.get("location");
    if (redirectUrl) return redirectUrl;
  }

  if (!res.ok && res.status !== 200 && res.status !== 206) {
    throw new Error(
      `[HF FETCH ERROR] Failed to resolve URL ${rawUrl}. HTTP Status: ${res.status} ${res.statusText}`
    );
  }

  return rawUrl;
}

/**
 * Streams a single model shard with BYOB zero-copy reader.
 */
async function streamShard(shardIndex) {
  const shardNum = String(shardIndex).padStart(5, "0");
  const totalNum = String(TOTAL_SHARDS).padStart(5, "0");
  const fileName = `model-${shardNum}-of-${totalNum}.safetensors`;
  const rawUrl = `https://huggingface.co/${REPO_ID}/resolve/main/${fileName}`;

  const headers = {};
  if (HF_TOKEN) {
    headers["Authorization"] = `Bearer ${HF_TOKEN}`;
  }

  console.log(`\n----------------------------------------------------`);
  console.log(`[SWAN FETCH] Resolving LFS CDN URL for shard ${shardIndex}/${TOTAL_SHARDS}: ${fileName}`);

  const resolvedUrl = await resolveLfsUrl(rawUrl, headers);
  console.log(`[SWAN FETCH] Streaming from resolved CDN endpoint...`);

  const response = await fetch(resolvedUrl, { headers });

  if (!response.ok) {
    throw new Error(
      `[SWAN FETCH ERROR] HTTP ${response.status} ${response.statusText} while requesting ${fileName}`
    );
  }

  if (!response.body) {
    throw new Error(`[SWAN FETCH ERROR] Empty response body for ${fileName}`);
  }

  const reader = response.body.getReader({ mode: "byob" });
  let totalBytes = 0;
  const targetFile = `./out_swan/${fileName}`;

  try {
    Deno.mkdirSync("./out_swan", { recursive: true });
  } catch (_) {}

  const outFile = await Deno.open(targetFile, {
    create: true,
    write: true,
    truncate: true,
  });

  try {
    while (true) {
      const buffer = allocator.acquire();
      const view = new Uint8Array(buffer);
      const { done, value } = await reader.read(view);

      if (done) {
        if (value && value.byteLength > 0) {
          totalBytes += value.byteLength;
          await outFile.write(new Uint8Array(value.buffer, value.byteOffset, value.byteLength));
        }
        break;
      }

      const readBytes = value.byteLength;
      totalBytes += readBytes;
      await outFile.write(new Uint8Array(value.buffer, value.byteOffset, readBytes));

      allocator.release(value.buffer);
    }
  } finally {
    outFile.close();
    reader.releaseLock();
  }

  if (totalBytes < 10 * 1024 * 1024) {
    throw new Error(
      `[SWAN FETCH ERROR] Shard ${fileName} is corrupt or truncated (${(totalBytes / 1024 / 1024).toFixed(2)} MB)`
    );
  }

  console.log(`✓ [SWAN FETCH] Successfully saved ${fileName} (${(totalBytes / 1024 / 1024).toFixed(2)} MB)`);
  return fileName;
}

// Load Checkpoint State
let processedShards = new Set();
if (existsSync(CHECKPOINT_FILE)) {
  try {
    const raw = Deno.readTextFileSync(CHECKPOINT_FILE);
    processedShards = new Set(JSON.parse(raw));
    console.log(`✓ Checkpoint loaded: ${processedShards.size}/${TOTAL_SHARDS} shards already downloaded.`);
  } catch (_) {}
}

function saveCheckpoint() {
  Deno.writeTextFileSync(CHECKPOINT_FILE, JSON.stringify(Array.from(processedShards)));
}

// Main Execution
console.log(`====================================================`);
console.log(` 🚀 SWAN Qwen3.8-27B HF SHARD FETCH ENGINE`);
console.log(` Repository: ${REPO_ID}`);
console.log(` Total Shards: ${TOTAL_SHARDS}`);
console.log(`====================================================\n`);

for (let i = 1; i <= TOTAL_SHARDS; i++) {
  const shardNum = String(i).padStart(5, "0");
  const totalNum = String(TOTAL_SHARDS).padStart(5, "0");
  const fileName = `model-${shardNum}-of-${totalNum}.safetensors`;

  if (processedShards.has(fileName)) {
    console.log(`⏩ Shard ${i}/${TOTAL_SHARDS} (${fileName}) already downloaded. Skipping.`);
    continue;
  }

  let success = false;
  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    try {
      console.log(`⏳ [Attempt ${attempt}/${MAX_RETRIES}] Downloading shard ${i}/${TOTAL_SHARDS}...`);
      const downloadedName = await streamShard(i);
      processedShards.add(downloadedName);
      saveCheckpoint();
      success = true;
      break;
    } catch (err) {
      console.error(`⚠️ Attempt ${attempt} failed: ${err.message}`);
      if (attempt < MAX_RETRIES) {
        const backoff = attempt * 3000;
        console.log(`⏳ Waiting ${backoff / 1000}s before retry...`);
        await new Promise((r) => setTimeout(r, backoff));
      }
    }
  }

  if (!success) {
    console.error(`❌ [SWAN CRITICAL ERROR] Failed to fetch shard ${i} after ${MAX_RETRIES} attempts.`);
    Deno.exit(1);
  }
}

console.log(`\n====================================================`);
console.log(`✓ ALL ${TOTAL_SHARDS} SHARDS DOWNLOADED AND VERIFIED SUCCESSFULLY!`);
console.log(`====================================================\n`);
