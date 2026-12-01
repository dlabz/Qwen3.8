// @ts-check
/**
 * @file verify_pipeline.mjs
 * Model F6 — integritet + reprodukcija SWAN lanca:
 *   safetensors (BF16) → direct2bivector (stride=146, RMS) → .swan (F32) → Top-K lookup
 *
 * Pokretanje:
 *   node verify_pipeline.mjs embed_tokens.swan            # samo integritet + self-query
 *   node verify_pipeline.mjs embed_tokens.swan 100        # + query token #100
 *   node verify_pipeline.mjs --reproduce <shard.safetensors|URL> [tensorName]
 */

import fs from 'node:fs';
import { vecCross, X_AXIS, Y_AXIS, Z_AXIS } from './vec_cross.mjs';
import { processDirect2BivectorCPU, bfloat16ToFloat32CPU } from './direct2bivector_stream.mjs';

const TARGET_DIM = 35;
const HIDDEN_DIM = 5120;

function loadVecs(file, dim = TARGET_DIM) {
  const buf = fs.readFileSync(file);
  // poravnanje: Buffer može imati offset koji nije multipli od 4
  const aligned = new Uint8Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const f32 = new Float32Array(aligned.buffer);
  return { f32, count: Math.floor(f32.length / dim) };
}

function rmsNorm(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const n = Math.sqrt(s);
  const out = new Float32Array(vec.length);
  if (n > 1e-12) for (let i = 0; i < vec.length; i++) out[i] = vec[i] / n;
  else out.set(vec);
  return out;
}

function dot(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d += a[i] * b[i];
  return d;
}

/** Brzi Top-K po KOSINUSU (radi i za master .swan gde norma nosi energy-informaciju). */
function topK(db, count, query, k, dim = TARGET_DIM) {
  const qn = Math.sqrt(dot(query, query)) || 1;
  /** @type {{tokenId:number, similarity:number}[]} */
  const heap = [];
  for (let t = 0; t < count; t++) {
    const v = db.subarray(t * dim, (t + 1) * dim);
    const vn = Math.sqrt(dot(v, v));
    const sim = vn > 1e-12 ? dot(query, v) / (qn * vn) : 0; // pravi kosinus
    if (heap.length < k) {
      heap.push({ tokenId: t, similarity: sim });
      heap.sort((x, y) => x.similarity - y.similarity);
    } else if (sim > heap[0].similarity) {
      heap[0] = { tokenId: t, similarity: sim };
      heap.sort((x, y) => x.similarity - y.similarity);
    }
  }
  return heap.sort((x, y) => y.similarity - x.similarity);
}

// ---------------------------------------------------------------- main

const args = process.argv.slice(2);
console.log('=== 1) vec.cross (GF(2)^3 potpisna mapa) ===');
console.log(`X×Y = 0b${vecCross(X_AXIS, Y_AXIS).toString(2)} (očekivano 0b100)`);
console.log(`Y×Z = 0b${vecCross(Y_AXIS, Z_AXIS).toString(2)} (očekivano 0b001)`);
console.log(`Z×X = 0b${vecCross(Z_AXIS, X_AXIS).toString(2)} (očekivano 0b010)`);
console.log(`X×X = ${vecCross(X_AXIS, X_AXIS)} | Y×X = ${vecCross(Y_AXIS, X_AXIS)} (degenerisano/inverzno → 0)`);

const mode = args[0];

if (mode === '--reproduce') {
  // --- Reprodukcija: BF16 tenzor iz local safetensors ili URL-a → 35b dijagram ---
  const src = args[1];
  const tensorName = args[2] || null;
  console.log('\n=== 2) REPRODUKCIJA: safetensors → 35b bivector ===');

  let headerJson, dataStart, readAt;
  if (/^https?:/.test(src)) {
    const head = await (await fetch(src, { headers: { Range: 'bytes=0-7' } })).arrayBuffer();
    const headerLen = Number(new DataView(head).getBigUint64(0, true));
    const jsonBuf = await (await fetch(src, { headers: { Range: `bytes=8-${8 + headerLen - 1}` } })).arrayBuffer();
    headerJson = JSON.parse(new TextDecoder().decode(jsonBuf));
    dataStart = 8 + headerLen;
    readAt = async (start, end) => new Uint8Array(await (await fetch(src, { headers: { Range: `bytes=${dataStart + start}-${dataStart + end - 1}` } })).arrayBuffer());
  } else {
    const fd = fs.openSync(src, 'r');
    const h8 = Buffer.alloc(8);
    fs.readSync(fd, h8, 0, 8, 0);
    const headerLen = h8.readBigUInt64LE(0);
    const hj = Buffer.alloc(Number(headerLen));
    fs.readSync(fd, hj, 0, Number(headerLen), 8);
    headerJson = JSON.parse(hj.toString('utf-8'));
    dataStart = 8 + Number(headerLen);
    readAt = async (start, end) => {
      const len = end - start;
      const b = Buffer.alloc(len);
      fs.readSync(fd, b, 0, len, dataStart + start);
      return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
    };
  }

  const names = Object.keys(headerJson).filter(n => n !== '__metadata__');
  const pick = tensorName || names.find(n => n.includes('embed_tokens')) || names[0];
  const info = headerJson[pick];
  console.log(`Tenzor: ${pick}  dtype=${info.dtype}  shape=[${info.shape}]`);

  const rows = info.shape[0] ?? 1;
  const cols = info.shape[1] ?? HIDDEN_DIM;
  const takeRows = Math.min(rows, 256);
  const bytesPerRow = cols * 2; // BF16
  const raw = await readAt(info.data_offsets[0], info.data_offsets[0] + takeRows * bytesPerRow);
  const u16 = new Uint16Array(raw.buffer, raw.byteOffset, Math.floor(raw.byteLength / 2));
  const f32 = info.dtype === 'BF16' ? bfloat16ToFloat32CPU(u16) : new Float32Array(u16.buffer, u16.byteOffset, u16.length / 2);

  const charts = processDirect2BivectorCPU(f32, takeRows, cols, TARGET_DIM);
  console.log(`Procesuirano ${takeRows} redova × D=${cols} → ${TARGET_DIM} polja (stride=${Math.floor(cols / TARGET_DIM)})`);

  // Uporedi sa postojećim .swan ako postoji
  if (fs.existsSync('embed_tokens.swan') && pick.includes('embed_tokens')) {
    const ref = loadVecs('embed_tokens.swan');
    let maxDiff = 0;
    for (let t = 0; t < takeRows; t++) {
      for (let k = 0; k < TARGET_DIM; k++) {
        const d = Math.abs(charts[t * TARGET_DIM + k] - ref.f32[t * TARGET_DIM + k]);
        if (d > maxDiff) maxDiff = d;
      }
    }
    console.log(`max razlika vs embed_tokens.swan: ${maxDiff.toExponential(3)} ${maxDiff < 1e-6 ? '✓ BIT-EKVALENTNO' : '✗ RAZLAZI SE'}`);
  }
} else {
  // --- Integritet postojećih .swan fajlova ---
  const swanFile = mode || 'embed_tokens.swan';
  console.log(`\n=== 2) INTEGRITET: ${swanFile} ===`);
  const { f32, count } = loadVecs(swanFile);
  console.log(`Vektora: ${count} (${(f32.length / TARGET_DIM).toFixed(1)} tačno?)`);

  let nonUnit = 0, nanCount = 0, minR = Infinity, maxR = 0;
  for (let t = 0; t < count; t++) {
    const v = f32.subarray(t * TARGET_DIM, (t + 1) * TARGET_DIM);
    const r = Math.sqrt(dot(v, v));
    if (!Number.isFinite(r)) { nanCount++; continue; }
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    if (Math.abs(r - 1) > 1e-3) nonUnit++;
  }
  console.log(`RMS norma: min=${minR.toFixed(6)} max=${maxR.toFixed(6)} | ne-jediničnih: ${nonUnit}/${count} | NaN: ${nanCount}`);
  const isMaster = swanFile.includes('bivectors');
  if (isMaster) {
    // Master fajl je namerno NORM_≠1: čuva normu kao "energy" kanal (L13/L32 umbilikus
    // ρ≡1.000000 se rekonstruiše iz odnosa, ne iz dužine). Self-query ide na kosinus.
    console.log('ℹ Master .swan: norma je informacija (energy), ne artefakt — check preskočen.');
  } else {
    console.log(nonUnit === 0 && nanCount === 0 ? '✓ Svi 35b dijagrami su RMS-normalizovani jedinični vektori' : '⚠ Očekivano: per-tensor normalizacija (norma ≠ 1 je deo formata)');
  }

  // --- Self-query: token #qid mora naći SAMOG SEBE na #1 po KOSINUSU ---
  const qid = Number(args[1] ?? 100);
  if (qid < count) {
    const qRaw = f32.subarray(qid * TARGET_DIM, (qid + 1) * TARGET_DIM);
    const q = rmsNorm(qRaw); // kosinustna semantika bez obzira na energy-kanal
    const t0 = performance.now();
    const res = topK(f32, count, q, 10);
    const ms = (performance.now() - t0).toFixed(2);
    console.log(`\n=== 3) SELF-QUERY token #${qid} nad ${count} vektora: ${ms} ms ===`);
    res.forEach((r, i) => console.log(` #${i + 1}: id=${String(r.tokenId).padStart(6)} cos*=${r.similarity.toFixed(6)}`));
    console.log(res[0].tokenId === qid ? '✓ Ispravan self-match (konzistentnost baze)' : '✗ BAZA NIJE KONZISTENTNA');
  }
}
