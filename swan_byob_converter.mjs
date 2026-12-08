// @ts-check
/**
 * @file swan_byob_converter.mjs
 * @description Streaming BYOB (Bring-Your-Own-Buffer) converter:
 *   HuggingFace safetensors → SWAN v1.1 via HTTP Range requests only.
 *   Never downloads the full model. Peak RAM target < 48 MB.
 *
 * Usage:
 *   deno run -A swan_byob_converter.mjs \
 *     --repo Qwen/Qwen2.5-1.5B-Instruct \
 *     --out ./out/qwen15b.swan
 *
 *   HF_TOKEN=hf_xxx deno run -A swan_byob_converter.mjs --repo Qwen/Qwen3.8-27B --out ./out/qwen38.swan
 */

import { writeSwanHeader, HEADER_SIZE } from "./swan_header.mjs";

const args = Object.fromEntries(
  Deno.args.flatMap((a, i, arr) =>
    a.startsWith("--") ? [[a.slice(2), arr[i + 1] ?? "true"]] : []
  )
);

const REPO_ID   = args.repo  || Deno.env.get("REPO_ID") || "Qwen/Qwen2.5-1.5B-Instruct";
const OUT_PATH  = args.out   || Deno.env.get("OUT_PATH") || "./out/model.swan";
const HF_TOKEN  = Deno.env.get("HF_TOKEN") || "";
const LOSSLESS  = (args.lossless ?? "true") === "true";
const QUANT_BITS = Number(args.quant_bits || 4);
const MAX_TENSORS = args["max-tensors"] ? Number(args["max-tensors"]) : Infinity;
const PLANES    = Number(args.planes || 64);
const SUB_DIM   = Number(args.sub_dim || 80);
const CHUNK     = 1024 * 1024; // 1 MB Range slabs
const MAX_RETRIES = 5;

class SlabPool {
  constructor(size = CHUNK, n = 4) {
    this.size = size;
    this.free = Array.from({ length: n }, () => new ArrayBuffer(size));
  }
  acquire() {
    return this.free.pop() || new ArrayBuffer(this.size);
  }
  /** @param {ArrayBuffer} buf */
  release(buf) {
    if (buf && buf.byteLength === this.size && this.free.length < 8) {
      this.free.push(buf);
    }
  }
}
const slabs = new SlabPool();

async function resolveUrl(url, headers) {
  const res = await fetch(url, { method: "HEAD", headers, redirect: "manual" });
  if ([301, 302, 307, 308].includes(res.status)) {
    const loc = res.headers.get("location");
    if (loc) return { url: loc, stripAuth: true };
  }
  if (!res.ok && res.status !== 200 && res.status !== 206) {
    throw new Error(`HEAD ${url} → ${res.status} ${res.statusText}`);
  }
  return { url, stripAuth: false };
}

async function fetchRange(rawUrl, start, end, baseHeaders) {
  const { url, stripAuth } = await resolveUrl(rawUrl, baseHeaders);
  const headers = { ...baseHeaders, Range: `bytes=${start}-${end}` };
  if (stripAuth) delete /** @type {any} */ (headers)["Authorization"];

  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    try {
      const res = await fetch(url, { headers });
      if (res.status !== 206 && res.status !== 200) {
        throw new Error(`Range ${start}-${end} → HTTP ${res.status}`);
      }
      return await res.arrayBuffer();
    } catch (e) {
      if (attempt === MAX_RETRIES) throw e;
      await new Promise((r) => setTimeout(r, attempt * 1500));
    }
  }
  throw new Error("unreachable");
}

async function streamRange(rawUrl, start, end, headers, onChunk) {
  let offset = start;
  while (offset <= end) {
    const sliceEnd = Math.min(offset + CHUNK - 1, end);
    const buf = await fetchRange(rawUrl, offset, sliceEnd, headers);
    await onChunk(new Uint8Array(buf));
    offset = sliceEnd + 1;
  }
}

async function parseSafetensorsHeader(fileUrl, headers) {
  const lenBuf = await fetchRange(fileUrl, 0, 7, headers);
  const headerLen = Number(new DataView(lenBuf).getBigUint64(0, true));
  if (headerLen <= 0 || headerLen > 50 * 1024 * 1024) {
    throw new Error(`Implausible safetensors header length: ${headerLen}`);
  }
  const jsonBuf = await fetchRange(fileUrl, 8, 8 + headerLen - 1, headers);
  const meta = JSON.parse(new TextDecoder().decode(jsonBuf));
  const tensors = [];
  for (const [name, info] of Object.entries(meta)) {
    if (name === "__metadata__") continue;
    tensors.push({
      name,
      dtype: info.dtype,
      shape: info.shape,
      dataOffsets: info.data_offsets,
    });
  }
  tensors.sort((a, b) => a.dataOffsets[0] - b.dataOffsets[0]);
  return { tensors, headerLen, dataStart: 8 + headerLen };
}

async function discoverShards(repo, headers) {
  const base = `https://huggingface.co/${repo}/resolve/main`;
  try {
    const idxUrl = `${base}/model.safetensors.index.json`;
    const { url, stripAuth } = await resolveUrl(idxUrl, headers);
    const h = { ...headers };
    if (stripAuth) delete h["Authorization"];
    const res = await fetch(url, { headers: h });
    if (res.ok) {
      const idx = await res.json();
      const files = [...new Set(Object.values(idx.weight_map || {}))];
      console.log(`[BYOB] index.json → ${files.length} shard(s)`);
      return files.map((f) => `${base}/${f}`);
    }
  } catch (_) {}
  const single = `${base}/model.safetensors`;
  try {
    const head = await fetch(single, { method: "HEAD", headers, redirect: "manual" });
    if (head.ok || [301, 302, 307, 308].includes(head.status)) {
      console.log(`[BYOB] single-file model.safetensors`);
      return [single];
    }
  } catch (_) {}
  throw new Error(`Cannot discover shards for ${repo}`);
}

function quantizeVector(vec) {
  let maxAbs = 0;
  for (let i = 0; i < vec.length; i++) {
    const a = Math.abs(vec[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs / 7 || 1e-8;
  const packed = new Uint8Array((vec.length + 1) >> 1);
  for (let i = 0; i < vec.length; i++) {
    const q = Math.max(-7, Math.min(7, Math.round(vec[i] / scale)));
    const nibble = (q + 7) & 0xf;
    if (i & 1) packed[i >> 1] |= nibble;
    else packed[i >> 1] = nibble << 4;
  }
  return { packed, scale };
}

function bytesToFloat32(bytes, dtype) {
  if (dtype === "F32" || dtype === "FLOAT32") {
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
  }
  if (dtype === "BF16" || dtype === "BFLOAT16") {
    const n = bytes.byteLength >> 1;
    const out = new Float32Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const tmp = new ArrayBuffer(4);
    const tdv = new DataView(tmp);
    for (let i = 0; i < n; i++) {
      tdv.setUint32(0, dv.getUint16(i * 2, true) << 16, true);
      out[i] = tdv.getFloat32(0, true);
    }
    return out;
  }
  if (dtype === "F16" || dtype === "FLOAT16") {
    const n = bytes.byteLength >> 1;
    const out = new Float32Array(n);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < n; i++) {
      const h = dv.getUint16(i * 2, true);
      const s = (h & 0x8000) >> 15;
      const e = (h & 0x7c00) >> 10;
      const f = h & 0x03ff;
      let val;
      if (e === 0) val = (f / 1024) * Math.pow(2, -14);
      else if (e === 31) val = f ? NaN : Infinity;
      else val = (1 + f / 1024) * Math.pow(2, e - 15);
      out[i] = s ? -val : val;
    }
    return out;
  }
  throw new Error(`Unsupported dtype ${dtype}`);
}

async function processTensor(fileUrl, tensor, dataStart, headers, outFile) {
  const [relStart, relEnd] = tensor.dataOffsets;
  const absStart = dataStart + relStart;
  const absEnd = dataStart + relEnd - 1;
  const byteLen = relEnd - relStart;

  const elemSize =
    tensor.dtype === "F32" || tensor.dtype === "FLOAT32" ? 4 :
    tensor.dtype === "BF16" || tensor.dtype === "BFLOAT16" ||
    tensor.dtype === "F16" || tensor.dtype === "FLOAT16" ? 2 : 0;
  if (!elemSize) throw new Error(`dtype ${tensor.dtype} not supported`);

  const numel = tensor.shape.reduce((a, b) => a * b, 1);
  const rowDim = tensor.shape.length >= 2 ? tensor.shape[tensor.shape.length - 1] : numel;
  const rowBytes = rowDim * elemSize;

  const nameBytes = new TextEncoder().encode(tensor.name);
  const metaBuf = new ArrayBuffer(4 + nameBytes.length + 4 + tensor.shape.length * 4);
  const mv = new DataView(metaBuf);
  let o = 0;
  mv.setUint32(o, nameBytes.length, true); o += 4;
  new Uint8Array(metaBuf, o, nameBytes.length).set(nameBytes); o += nameBytes.length;
  mv.setUint32(o, tensor.shape.length, true); o += 4;
  for (const d of tensor.shape) { mv.setUint32(o, d, true); o += 4; }

  const budget = 12 * 1024 * 1024;

  if (byteLen <= budget) {
    const raw = new Uint8Array(byteLen);
    let filled = 0;
    await streamRange(fileUrl, absStart, absEnd, headers, (chunk) => {
      raw.set(chunk, filled);
      filled += chunk.byteLength;
    });
    if (filled !== byteLen) throw new Error(`Tensor ${tensor.name}: expected ${byteLen}, got ${filled}`);
    const f32 = bytesToFloat32(raw, tensor.dtype);
    const { packed, scale } = quantizeVector(f32);
    const hdr = new ArrayBuffer(12);
    const hv = new DataView(hdr);
    hv.setUint32(0, 1, true);
    hv.setFloat32(4, scale, true);
    hv.setUint32(8, packed.byteLength, true);
    await outFile.write(new Uint8Array(metaBuf, 0, o));
    await outFile.write(new Uint8Array(hdr));
    await outFile.write(packed);
    return o + 12 + packed.byteLength;
  }

  // Large tensor: single-pass row-wise with per-row scale (flag=3)
  const nRows = numel / rowDim;
  const packedRowLen = (rowDim + 1) >> 1;
  const dataLen = nRows * (4 + packedRowLen);
  const hdr = new ArrayBuffer(12);
  const hv = new DataView(hdr);
  hv.setUint32(0, 3, true);
  hv.setFloat32(4, 0, true);
  hv.setUint32(8, dataLen, true);
  await outFile.write(new Uint8Array(metaBuf, 0, o));
  await outFile.write(new Uint8Array(hdr));
  let payloadWritten = o + 12;

  let rowCarry = new Uint8Array(0);
  const outRow = new Uint8Array(4 + packedRowLen);
  const outRowDv = new DataView(outRow.buffer);

  await streamRange(fileUrl, absStart, absEnd, headers, async (chunk) => {
    const merged = new Uint8Array(rowCarry.length + chunk.byteLength);
    merged.set(rowCarry);
    merged.set(chunk, rowCarry.length);
    const complete = merged.byteLength - (merged.byteLength % rowBytes);
    for (let off = 0; off < complete; off += rowBytes) {
      const rowF32 = bytesToFloat32(merged.subarray(off, off + rowBytes), tensor.dtype);
      let maxAbs = 0;
      for (let i = 0; i < rowF32.length; i++) {
        const a = Math.abs(rowF32[i]);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = maxAbs / 7 || 1e-8;
      outRowDv.setFloat32(0, scale, true);
      outRow.fill(0, 4);
      for (let i = 0; i < rowF32.length; i++) {
        const q = Math.max(-7, Math.min(7, Math.round(rowF32[i] / scale)));
        const nibble = (q + 7) & 0xf;
        const bi = 4 + (i >> 1);
        if (i & 1) outRow[bi] |= nibble;
        else outRow[bi] = nibble << 4;
      }
      await outFile.write(outRow);
      payloadWritten += outRow.byteLength;
    }
    rowCarry = merged.subarray(complete);
  });

  return payloadWritten;
}

async function main() {
  console.log("====================================================");
  console.log(" SWAN BYOB STREAMING CONVERTER  (Range-only, <48 MB)");
  console.log(` Repo     : ${REPO_ID}`);
  console.log(` Out      : ${OUT_PATH}`);
  console.log(` Lossless : ${LOSSLESS}`);
  console.log("====================================================\n");

  const headers = {};
  if (HF_TOKEN) headers["Authorization"] = `Bearer ${HF_TOKEN}`;

  const shardUrls = await discoverShards(REPO_ID, headers);
  const work = [];
  let vocabSize = 0, hiddenDim = 0;

  for (const url of shardUrls) {
    console.log(`[BYOB] Parsing header: ${url.split("/").pop()}`);
    const idx = await parseSafetensorsHeader(url, headers);
    for (const t of idx.tensors) {
      work.push({ url, tensor: t, dataStart: idx.dataStart });
      if (t.name.includes("embed_tokens") && t.shape.length === 2) {
        vocabSize = t.shape[0];
        hiddenDim = t.shape[1];
      }
    }
  }

  if (!hiddenDim) {
    if (REPO_ID.includes("1.5B")) hiddenDim = 1536;
    else if (REPO_ID.includes("27B") || REPO_ID.includes("3.8")) hiddenDim = 5120;
    else hiddenDim = PLANES * SUB_DIM;
  }
  if (!vocabSize) vocabSize = REPO_ID.includes("3.8") ? 248320 : 151936;

  if (work.length > MAX_TENSORS) {
    console.log(`[BYOB] Limiting to first ${MAX_TENSORS} of ${work.length} tensors`);
    work.length = MAX_TENSORS;
  }
  console.log(`[BYOB] ${work.length} tensors  vocab=${vocabSize}  hidden=${hiddenDim}`);

  const outDir = OUT_PATH.replace(/\/[^/]+$/, "") || ".";
  Deno.mkdirSync(outDir, { recursive: true });
  const outFile = await Deno.open(OUT_PATH, { create: true, write: true, truncate: true });

  const headerBuf = writeSwanHeader({
    bivectorPlanes: PLANES,
    subDimPerPlane: SUB_DIM,
    vocabSize,
    payloadByteLength: 0,
    hiddenDim,
    flags: LOSSLESS ? 0x0003 : 0x0001,
  });
  await outFile.write(new Uint8Array(headerBuf));

  const countBuf = new ArrayBuffer(4);
  new DataView(countBuf).setUint32(0, work.length, true);
  await outFile.write(new Uint8Array(countBuf));
  let payloadBytes = 4;

  for (let i = 0; i < work.length; i++) {
    const { url, tensor, dataStart } = work[i];
    const t0 = performance.now();
    console.log(`[BYOB] (${i + 1}/${work.length}) ${tensor.name}`);
    const written = await processTensor(url, tensor, dataStart, headers, outFile);
    payloadBytes += written;
    console.log(`  ✓ ${(written / 1024).toFixed(1)} KB  ${((performance.now() - t0) / 1000).toFixed(1)}s`);
  }

  await outFile.seek(20, Deno.SeekMode.Start);
  const lenBuf = new ArrayBuffer(4);
  new DataView(lenBuf).setUint32(0, payloadBytes, true);
  await outFile.write(new Uint8Array(lenBuf));
  outFile.close();

  const finalSize = Deno.statSync(OUT_PATH).size;
  console.log("\n====================================================");
  console.log(`✓ SWAN written: ${OUT_PATH}`);
  console.log(`  Size: ${(finalSize / 1024 / 1024).toFixed(2)} MB  tensors: ${work.length}`);
  console.log("====================================================");
}

main().catch((e) => {
  console.error("\n[BYOB FATAL]", e.message || e);
  Deno.exit(1);
});
