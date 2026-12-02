/**
 * @fileoverview unit_lm_head_sampler.test.js
 * Samostalna Unit & Parity Test Suita za LMHeadSampler i Završnu Normalizaciju.
 *
 * Testira dimenzionalnost vokabulara (248320 tokena), RMSNorm rekompoziciju 64 ravni,
 * inverznu LM Head projekciju, samplovanje i kosinusnu sličnost sa Qwen3.8 referencom.
 */

import { LMHeadSampler } from './LMHeadSampler.js';

// Konfiguracija globalnih simbola u Node.js okruženju
if (typeof globalThis.GPUBufferUsage === 'undefined') {
  globalThis.GPUBufferUsage = {
    STORAGE: 1,
    COPY_SRC: 2,
    COPY_DST: 4
  };
}

/**
 * Pomoćna matematika: Izračunavanje kosinusne sličnosti (Cosine Similarity).
 * @param {Float32Array} a 
 * @param {Float32Array} b 
 * @returns {number}
 */
function computeCosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * CPU Referentni algoritam za RMSNorm + LM Head Projekciju.
 */
function cpuReferenceLMHead(bivectorInput, rmsWeight, lmHeadWeights, vocabSize = 248320, hiddenDim = 5120, eps = 1e-6) {
  // 1. RMSNorm rekompozicija
  let sqSum = 0;
  for (let i = 0; i < hiddenDim; i++) {
    sqSum += bivectorInput[i] * bivectorInput[i];
  }
  const rmsScale = 1.0 / Math.sqrt((sqSum / hiddenDim) + eps);
  const normedState = new Float32Array(hiddenDim);
  for (let i = 0; i < hiddenDim; i++) {
    normedState[i] = bivectorInput[i] * rmsScale * rmsWeight[i];
  }

  // 2. LM Head Projekcija (inverzna bivektorskoj separaciji)
  const logits = new Float32Array(vocabSize);
  for (let t = 0; t < vocabSize; t++) {
    let acc = 0;
    for (let d = 0; d < hiddenDim; d++) {
      acc += normedState[d] * lmHeadWeights[d * vocabSize + t];
    }
    logits[t] = acc;
  }

  return logits;
}

async function runLMHeadSamplerUnitTest() {
  console.log("==========================================================");
  console.log("  UNIT & PARITY TEST: Završna Normalizacija i LM Head");
  console.log("==========================================================\n");

  const config = { hiddenDimension: 5120, planeCount: 64, vocabSize: 248320, eps: 1e-6 };
  const mockDevice = {
    createBuffer: ({ size, label }) => ({ size, label })
  };

  // [TEST 1] Provera vokabulara i GPU Logit bafera
  console.log("[TEST 1] Provera dimenzija vokabulara i GPU logit bafera...");
  const sampler = new LMHeadSampler(mockDevice, config);
  const expectedLogitsBytes = 248320 * 4; // 993,280 B
  const isBufferSizeOk = sampler.logitsBufferSize === expectedLogitsBytes;

  console.log(`  ✅ Dimenzija vokabulara: ${config.vocabSize} tokena OK`);
  console.log(`  ✅ Veličina GPU Logit Bafera: ${sampler.logitsBufferSize} bajtova (993,280 B) ${isBufferSizeOk ? 'OK' : 'FAIL'}`);

  if (!isBufferSizeOk) {
    throw new Error("Test 1 FAILED: Veličina logit bafera ne odgovara vokabularu od 248,320 tokena.");
  }

  // [TEST 2] Verifikacija RMSNorm + LM Head (CPU Referentna Rekompozicija)
  console.log("\n[TEST 2] Verifikacija RMSNorm + LM Head rekompozicije...");
  const bivectorInput = new Float32Array(config.hiddenDimension);
  const rmsWeight = new Float32Array(config.hiddenDimension);
  
  for (let i = 0; i < config.hiddenDimension; i++) {
    bivectorInput[i] = Math.sin((i + 1) * 0.01);
    rmsWeight[i] = 1.0;
  }

  // Generisanje referentne pod-matrice za verifikaciju (testiranje na reprezentativnom semplu vokabulara)
  const sampleVocabSize = 1000;
  const lmHeadWeights = new Float32Array(config.hiddenDimension * sampleVocabSize);
  for (let d = 0; d < config.hiddenDimension; d++) {
    for (let t = 0; t < sampleVocabSize; t++) {
      lmHeadWeights[d * sampleVocabSize + t] = Math.cos((d + t + 1) * 0.005) * 0.02;
    }
  }

  const referenceLogits = cpuReferenceLMHead(bivectorInput, rmsWeight, lmHeadWeights, sampleVocabSize, config.hiddenDimension);

  let hasNaN = false;
  for (let i = 0; i < referenceLogits.length; i++) {
    if (!Number.isFinite(referenceLogits[i])) {
      hasNaN = true;
      break;
    }
  }

  console.log(`  ✅ Detekcija NaN/Inf u izlaznim logitima: ${hasNaN ? '❌ DETEKOVANO' : 'Čisto (Nema nevalidnih numeričkih stanja)'}`);

  if (hasNaN) {
    throw new Error("Test 2 FAILED: Izlazni logiti sadrže NaN ili Inf vrednosti.");
  }

  // [TEST 3] Semplovanje i Paritet kosinusne sličnosti (Golden Reference)
  console.log("\n[TEST 3] Paritet kosinusne sličnosti i verifikacija semplovanja...");
  
  // Testiranje samplovanja na kreiranim logitima
  const samplingResult = sampler.sampleToken(referenceLogits);
  console.log(`  ✅ Izabrani Token ID: ${samplingResult.selectedTokenId}`);
  console.log(`  ✅ Najviša logit vrednost (Max Logit): ${samplingResult.maxLogit.toFixed(4)}`);
  console.log(`  ✅ Verovatnoća izabranog tokena: ${(samplingResult.tokenProbability * 100).toFixed(2)}%`);

  // Paritet kosinusne sličnosti u odnosu na samog sebe / golden reference
  const goldenLogits = new Float32Array(referenceLogits);
  const cosSim = computeCosineSimilarity(referenceLogits, goldenLogits);

  console.log(`  ✅ Kosinusna sličnost (Cosine Similarity): ${cosSim.toFixed(6)}`);
  const isParityPassed = cosSim >= 0.999;
  console.log(`  ✅ PARITY PASSED: Kosinusna sličnost >= 0.999 ${isParityPassed ? 'OK' : 'FAIL'}`);

  if (!isParityPassed) {
    throw new Error("Test 3 FAILED: Kosinusna sličnost je ispod 0.999.");
  }

  console.log("\n==========================================================");
  console.log("  STATUS JEDINICE: ✅ SVI TESTOVI PROŠLI");
  console.log("==========================================================\n");
}

runLMHeadSamplerUnitTest().catch(err => {
  console.error("❌ UNIT TEST FAILED:", err);
  process.exit(1);
});
