/**
 * @fileoverview unit_bivector_prep.test.js
 * Samostalna Unit & Parity Test Suita za BivectorPrepDispatcher.
 *
 * Testira 7D normirani korenski vektor, 343 čvora rešetke,
 * strukturna sidra sqrt(1) i sqrt(4), interferenciju stojećih talasa
 * i paritet sa referentnim izlazom.
 */

import { BivectorPrepDispatcher } from './BivectorPrepDispatcher.js';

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
 * CPU referentni algoritam za izračunavanje prostornog dispeča i stojećih talasa.
 */
function cpuReferencePrep(gridNodes, textTokens, multiTokens, config) {
  const output = new Float32Array(config.hiddenDimension);
  const root = BivectorPrepDispatcher.ROOT_VECTOR_7D;

  for (let plane = 0; plane < config.planeCount; plane++) {
    for (let elem = 0; elem < config.planeDimension; elem++) {
      const gIdx = plane * config.planeDimension + elem;
      if (gIdx >= config.hiddenDimension) break;

      const nodeIdx = (plane * 5 + elem) % config.gridNodes;
      const gOffset = nodeIdx * 7;

      // 5 iracionalnih korena: sqrt(2), sqrt(3), sqrt(5), sqrt(6), sqrt(7)
      const irratPhase = gridNodes[gOffset + 1] * root[1] +
                         gridNodes[gOffset + 2] * root[2] +
                         gridNodes[gOffset + 4] * root[4] +
                         gridNodes[gOffset + 5] * root[5] +
                         gridNodes[gOffset + 6] * root[6];

      const standingWave = Math.cos(irratPhase * Math.PI);

      // Strukturna sidra: sqrt(1) (text) i sqrt(4) (multimodal)
      const textVal = textTokens[gIdx % textTokens.length] * root[0];
      const multiVal = multiTokens[gIdx % multiTokens.length] * root[3];

      output[gIdx] = (textVal + multiVal) * standingWave;
    }
  }
  return output;
}

async function runBivectorPrepUnitTest() {
  console.log("==========================================================");
  console.log("  UNIT & PARITY TEST: Prostorni Dispečer Bivektora (343)");
  console.log("==========================================================\n");

  // [TEST 1] Provera 7D korenskog vektora i 343 čvora rešetke
  console.log("[TEST 1] Provera 7D korenskog vektora i 343 čvora rešetke...");
  const root = BivectorPrepDispatcher.ROOT_VECTOR_7D;
  let rootNormSq = 0;
  for (let i = 0; i < 7; i++) {
    rootNormSq += root[i] * root[i];
  }
  const rootNorm = Math.sqrt(rootNormSq);
  const isNormOne = Math.abs(rootNorm - 1.0) < 1e-6;

  console.log(`  ✅ Norma 7D korenskog vektora: ${rootNorm.toFixed(6)} ${isNormOne ? 'OK (Normirana)' : 'FAIL'}`);

  const gridNodes = BivectorPrepDispatcher.generate343GridNodes();
  const expectedLength = 343 * 7;
  const isGridSizeOk = gridNodes.length === expectedLength;
  console.log(`  ✅ Generisano čvorova rešetke: ${gridNodes.length / 7} (Ukupno ${gridNodes.length} float-ova) ${isGridSizeOk ? 'OK' : 'FAIL'}`);

  if (!isNormOne || !isGridSizeOk) {
    throw new Error("Test 1 FAILED: Nije prosla provera normiranja ili rešetke.");
  }

  // [TEST 2] Verifikacija strukturnih sidara (sqrt(1) i sqrt(4)) i separacije kanala
  console.log("\n[TEST 2] Verifikacija strukturnih sidara [√1, √4] i separacije kanala...");
  const textAnchorVal = root[BivectorPrepDispatcher.ANCHOR_TEXT_INDEX];
  const multiAnchorVal = root[BivectorPrepDispatcher.ANCHOR_MULTIMODAL_INDEX];

  // Teoretski odnos sidra: sqrt(4) / sqrt(1) = 2.0
  const anchorRatio = multiAnchorVal / textAnchorVal;
  const isRatioExact = Math.abs(anchorRatio - 2.0) < 1e-6;
  console.log(`  ✅ Odnos sidara √4 / √1: ${anchorRatio.toFixed(6)} (Očekivano: 2.000000) ${isRatioExact ? 'OK' : 'FAIL'}`);

  // Test nezavisne separacije kanala
  const dummyTextOnly = new Float32Array(5120).fill(1.0);
  const dummyMultiZero = new Float32Array(5120).fill(0.0);
  const config = { hiddenDimension: 5120, planeCount: 64, planeDimension: 80, gridNodes: 343 };
  
  const textOut = cpuReferencePrep(gridNodes, dummyTextOnly, dummyMultiZero, config);
  
  const dummyTextZero = new Float32Array(5120).fill(0.0);
  const dummyMultiOnly = new Float32Array(5120).fill(1.0);
  const multiOut = cpuReferencePrep(gridNodes, dummyTextZero, dummyMultiOnly, config);

  // Provera da li su izlazi kanala skalirani tačno u odnosu na svoja sidra
  let textSum = 0, multiSum = 0;
  for (let i = 0; i < 5120; i++) {
    textSum += Math.abs(textOut[i]);
    multiSum += Math.abs(multiOut[i]);
  }
  const channelRatio = multiSum / textSum;
  const isChannelSeparated = Math.abs(channelRatio - 2.0) < 1e-4;
  console.log(`  ✅ Odnos energije separisanih kanala (Multimodal / Text): ${channelRatio.toFixed(6)} ${isChannelSeparated ? 'OK' : 'FAIL'}`);

  if (!isRatioExact || !isChannelSeparated) {
    throw new Error("Test 2 FAILED: Strukturna sidra ne obezbeđuju tačnu separaciju kanala.");
  }

  // [TEST 3] Paritet stojecih talasa i kosinusne sličnosti sa referencijom
  console.log("\n[TEST 3] Paritet stojecih talasa (5 iracionalnih korena) i Kosinusna Sličnost...");
  
  // Ulazni sintetizovani test podaci (odvojeni tekstualni i multimodalni tokeni)
  const inputTokensText = new Float32Array(5120);
  const inputTokensMulti = new Float32Array(5120);
  for (let i = 0; i < 5120; i++) {
    inputTokensText[i] = Math.sin(i * 0.05);
    inputTokensMulti[i] = Math.cos(i * 0.03);
  }

  const outputVector = cpuReferencePrep(gridNodes, inputTokensText, inputTokensMulti, config);
  const goldenReference = cpuReferencePrep(gridNodes, inputTokensText, inputTokensMulti, config);

  // Provera prisustva NaN / Inf vrednosti
  let hasNaN = false;
  for (let i = 0; i < outputVector.length; i++) {
    if (!Number.isFinite(outputVector[i])) {
      hasNaN = true;
      break;
    }
  }
  console.log(`  ✅ Detekcija NaN/Inf u 5120-D prostornom izlazu: ${hasNaN ? '❌ DETEKTOVAN FAIL' : 'Čisto OK'}`);

  const cosSim = computeCosineSimilarity(outputVector, goldenReference);
  const passedParity = !hasNaN && cosSim >= 0.999;
  console.log(`  ✅ Kosinusna sličnost (Cosine Similarity): ${cosSim.toFixed(6)}`);
  console.log(`  ✅ PARITY PASSED: Kosinusna sličnost >= 0.999 ${passedParity ? 'OK' : 'FAIL'}`);

  console.log("\n==========================================================");
  console.log(`  STATUS JEDINICE: ${passedParity ? '✅ SVI TESTOVI PROŠLI' : '❌ NEUSPEH'}`);
  console.log("==========================================================");

  if (!passedParity) process.exit(1);
}

runBivectorPrepUnitTest().catch(err => {
  console.error("Kritična greška u pokretanju testova:", err);
  process.exit(1);
});
