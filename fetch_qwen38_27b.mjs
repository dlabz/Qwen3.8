// @ts-check
/**
 * @file fetch_qwen38_27b.mjs
 * @description Zero-copy BYOB stream loader for Qwen3.8-27B / Qwen2.5-* model shards from Hugging Face Hub.
 * Fixes: output dir (raw_weights), REPO_ID default, LFS redirects, single-file models, disk safety.
 *
 * Usage:
 *   deno run -A fetch_qwen38_27b.mjs
 *   HF_TOKEN=hf_xxx REPO_ID="Qwen/Qwen3.8-27B" TOTAL_SHARDS=18 OUT_DIR=./raw_weights deno run -A fetch_qwen38_27b.mjs
 */

import { existsSync } from "node:fs";

const REPO_ID = Deno.env.get("REPO_ID") || "Qwen/Qwen3.8-27B";
const HF_TOKEN = Deno.env.get("HF_TOKEN") || "";
const TOTAL_SHARDS = Number(Deno.env.get("TOTAL_SHARDS")) || 18;
const OUT_DIR = Deno.env.get("OUT_DIR") || "./raw_weights";
const CHECKPOINT_FILE = Deno.env.get("CHECKPOINT_FILE") || "processed_shards.json";
const MAX_RETRIES = 5;
const CHUNK_SIZE = 16 * 1024 * 1024; // 16 MB BYOB slab
const MIN_SHARD_BYTES = 1 * 1024 * 1024; // 1 MB — allow small test models

/**
 * SlabAllocator — reuse buffers across streams (low GC pressure).
 */
class SlabAllocator {
  constructor(chunkSize = CHUNK_SIZE, poolSize = 4) {
    this.chunkSize = chunkSize;
    this.pool = Array.from({ length: poolSize }, () => new ArrayBuffer(this.chunkSize));
  }
  acquire() {
    return this.pool.pop() || new ArrayBuffer(this.chunkSize);
  }
  release(buf) {
    if (buf && buf.byteLength === this.chunkSize) this.pool.push(buf);
  }
}

const allocator = new SlabAllocator();

/**
 * Resolve Hugging Face LFS / CDN redirect so the real stream hits the CDN.
 */
async function resolveLfsUrl(rawUrl, headers) {
  const res = await fetch(rawUrl, {
    method: "HEAD",
    headers,
    redirect: "manual",
  });

  if (res.status === 301 || res.status === 302 || res.status === 307 || res.status === 308) {
    const location = res.headers.get("location");
    if (location) return location;
  }

  if (!res.ok && res.status !== 200 && res.status !== 206) {
    throw new Error(
      `[HF FETCH ERROR] Failed to resolve ${rawUrl}: HTTP ${res.status} ${res.statusText}`
    );
  }
  return rawUrl;
}

/**
 * Stream one shard (or single-file model) with BYOB reader into OUT_DIR.
 */
async function streamShard(shardIndex, fileName) {
  const rawUrl = `https://huggingface.co/${REPO_ID}/resolve/main/${fileName}`;

  const headers = {};
  if (HF_TOKEN) headers["Authorization"] = `Bearer ${HF_TOKEN}`;

  console.log(`\n----------------------------------------------------`);
  console.log(`[SWAN FETCH] Resolving LFS for ${fileName}`);

  const resolvedUrl = await resolveLfsUrl(rawUrl, headers);
  console.log(`[SWAN FETCH] Streaming from CDN…`);

  const response = await fetch(resolvedUrl, { headers });

  if (!response.ok) {
    throw new Error(
      `[SWAN FETCH ERROR] HTTP ${response.status} ${response.statusText} for ${fileName}`
    );
  }
  if (!response.body) {
    throw new Error(`[SWAN FETCH ERROR] Empty body for ${fileName}`);
  }

  const reader = response.body.getReader({ mode: "byob" });
  let totalBytes = 0;
  const targetFile = `${OUT_DIR}/${fileName}`;

  Deno.mkdirSync(OUT_DIR, { recursive: true });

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
          await outFile.write(
            new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
          );
        }
        break;
      }

      const readBytes = value.byteLength;
      totalBytes += readBytes;
      await outFile.write(
        new Uint8Array(value.buffer, value.byteOffset, readBytes)
      );
      allocator.release(value.buffer);
    }
  } finally {
    outFile.close();
    reader.releaseLock();
  }

  if (totalBytes < MIN_SHARD_BYTES) {
    throw new Error(
      `[SWAN FETCH ERROR] ${fileName} truncated (${(totalBytes / 1024 / 1024).toFixed(2)} MB)`
    );
  }

  console.log(
    `✓ [SWAN FETCH] Saved ${fileName} (${(totalBytes / 1024 / 1024).toFixed(2)} MB) → ${targetFile}`
  );
  return fileName;
}

// Checkpoint
let processedShards = new Set();
if (existsSync(CHECKPOINT_FILE)) {
  try {
    const raw = Deno.readTextFileSync(CHECKPOINT_FILE);
    processedShards = new Set(JSON.parse(raw));
    console.log(`✓ Checkpoint: ${processedShards.size} shards already present.`);
  } catch (_) {}
}

function saveCheckpoint() {
  Deno.writeTextFileSync(CHECKPOINT_FILE, JSON.stringify([...processedShards]));
}

// Discover file list
function buildFileList() {
  // Single-file models (e.g. Qwen2.5-1.5B)
  if (TOTAL_SHARDS === 1 || TOTAL_SHARDS === 0) {
    return ["model.safetensors"];
  }
  const list = [];
  for (let i = 1; i <= TOTAL_SHARDS; i++) {
    const shardNum = String(i).padStart(5, "0");
    const totalNum = String(TOTAL_SHARDS).padStart(5, "0");
    list.push(`model-${shardNum}-of-${totalNum}.safetensors`);
  }
  return list;
}

// Main
console.log(`====================================================`);
console.log(` 🚀 SWAN HF SHARD FETCH ENGINE`);
console.log(` Repository : ${REPO_ID}`);
console.log(` Shards     : ${TOTAL_SHARDS}`);
console.log(` Output dir : ${OUT_DIR}`);
console.log(`====================================================\n`);

const files = buildFileList();

for (let i = 0; i < files.length; i++) {
  const fileName = files[i];
  const idx = i + 1;

  if (processedShards.has(fileName)) {
    console.log(`⏩ ${idx}/${files.length} ${fileName} already done — skip`);
    continue;
  }

  let success = false;
  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    try {
      console.log(`⏳ [${attempt}/${MAX_RETRIES}] Downloading ${idx}/${files.length}: ${fileName}`);
      await streamShard(idx, fileName);
      processedShards.add(fileName);
      saveCheckpoint();
      success = true;
      break;
    } catch (err) {
      console.error(`⚠️ Attempt ${attempt} failed: ${err.message}`);
      if (attempt < MAX_RETRIES) {
        const backoff = attempt * 3000;
        console.log(`⏳ Backoff ${backoff / 1000}s…`);
        await new Promise((r) => setTimeout(r, backoff));
      }
    }
  }

  if (!success) {
    console.error(`❌ CRITICAL: failed ${fileName} after ${MAX_RETRIES} attempts`);
    Deno.exit(1);
  }
}

console.log(`\n====================================================`);
console.log(`✓ ALL ${files.length} FILES DOWNLOADED → ${OUT_DIR}`);
console.log(`====================================================\n`);
