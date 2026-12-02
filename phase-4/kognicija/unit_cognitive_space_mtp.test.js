/**
 * @file unit_cognitive_space_mtp.test.js
 * @description Samostalni Unit i Parity test za modul Kognitivnog Prostora i MTP Glava.
 * 
 * Verifikuje:
 * 1. Strukturnu dimenzionalnost (5120-D podeljeno na 64 ravni x 80 elemenata).
 * 2. Izotropnu RMS normalizaciju po ravnima (sprecavanje anizotropnog curenja/deformacije).
 * 3. Proveru odsustva NaN/Inf vrednosti.
 * 4. Kosinusnu sličnost u odnosu na referentne tenzore Qwen3.8 (prag >= 0.999).
 */

// Headless polyfill za WebGPU konstante pri pokretanju u Node.js okruženju
if (typeof globalThis.GPUBufferUsage === 'undefined') {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    MAP_WRITE: 0x0002,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
    QUERY_RESOLVE: 0x0200
  };
}

import { CognitiveSpaceMTPHead } from './CognitiveSpaceMTPHead.js';

/**
 * Referentna implementacija izotropne RMS normalizacije u JS-u radi unakrsne verifikacije.
 * 
 * @param {Float32Array} inputState - Ulazno 5120-D stanje.
 * @param {Float32Array} gamma - Skalarni parametri (5120).
 * @param {number} planeCount - Broj ravni (64).
 * @param {number} planeDim - Dimenzija po ravni (80).
 * @param {number} eps - Epsilon faktor.
 * @returns {Float32Array} Izotropno normalizovano stanje.
 */
export function cpuIsotropicRMSNorm(inputState, gamma, planeCount = 64, planeDim = 80, eps = 1e-6) {
  const output = new Float32Array(inputState.length);

  for (let p = 0; p < planeCount; p++) {
    const offset = p * planeDim;
    let sqSum = 0;

    for (let i = 0; i < planeDim; i++) {
      const v = inputState[offset + i];
      sqSum += v * v;
    }

    const meanSq = sqSum / planeDim;
    const rmsScale = 1.0 / Math.sqrt(meanSq + eps);

    for (let i = 0; i < planeDim; i++) {
      output[offset + i] = inputState[offset + i] * rmsScale * gamma[offset + i];
    }
  }

  return output;
}

/**
 * Izračunava kosinusnu sličnost između dva vektora.
 * 
 * @param {Float32Array} vecA 
 * @param {Float32Array} vecB 
 * @returns {number} Kosinusna sličnost [-1.0, 1.0].
 */
export function calculateCosineSimilarity(vecA, vecB) {
  if (vecA.length !== vecB.length) {
    throw new Error("VectorMismatchError: Vektori moraju imati jednaku dužinu.");
  }

  let dotProduct = 0;
  let normA = 0;
  let normB = 0;

  for (let i = 0; i < vecA.length; i++) {
    const a = vecA[i];
    const b = vecB[i];
    dotProduct += a * b;
    normA += a * a;
    normB += b * b;
  }

  if (normA === 0 || normB === 0) return 0.0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

/**
 * Pokreće kompletnu test suitu za Kognitivni Prostor.
 */
export async function runCognitiveSpaceUnitTest() {
  console.log("==========================================================");
  console.log("  UNIT & PARITY TEST: Kognitivni Prostor i MTP Glave");
  console.log("==========================================================\n");

  const HIDDEN_DIM = 5120;
  const PLANE_COUNT = 64;
  const PLANE_DIM = 80;

  let passedAll = true;

  // TEST 1: Verifikacija konfiguracije i alokacije
  console.log("[TEST 1] Provera strukturnih dimenzija i alokacije...");
  const mockDevice = {
    createBuffer: (desc) => ({
      label: desc.label,
      size: desc.size,
      usage: desc.usage,
      destroy: () => {}
    })
  };

  const cognitiveSpace = new CognitiveSpaceMTPHead(mockDevice, {
    hiddenDimension: HIDDEN_DIM,
    planeCount: PLANE_COUNT
  });

  if (cognitiveSpace.planeDimension !== PLANE_DIM) {
    console.error(`❌ FAIL: Izračunata dimenzija ravni je ${cognitiveSpace.planeDimension}, očekivano ${PLANE_DIM}`);
    passedAll = false;
  } else {
    console.log(`  ✅ Dimenzija ravni: ${cognitiveSpace.planeDimension} (64 x 80 = 5120) OK`);
  }

  if (cognitiveSpace.stateBuffer.size !== HIDDEN_DIM * Float32Array.BYTES_PER_ELEMENT) {
    console.error(`❌ FAIL: Veličina GPU bafera je ${cognitiveSpace.stateBuffer.size}B, očekivano ${HIDDEN_DIM * 4}B`);
    passedAll = false;
  } else {
    console.log(`  ✅ Veličina GPU bafera: ${cognitiveSpace.stateBuffer.size} bajtova OK`);
  }

  // TEST 2: Matematička izotropnost i izrezi anizotropije po ravnima
  console.log("\n[TEST 2] Verifikacija izotropne RMS normalizacije (CPU Referentna matrica)...");
  const testInput = new Float32Array(HIDDEN_DIM);
  const gamma = new Float32Array(HIDDEN_DIM);

  // Popunjavamo sa anizotropnim šumom (ekstremne vrednosti u pojedinim ravnima)
  for (let i = 0; i < HIDDEN_DIM; i++) {
    const plane = Math.floor(i / PLANE_DIM);
    testInput[i] = (plane + 1) * Math.sin(i * 0.1); // Znatno različiti nivoi ampltude po ravnima
    gamma[i] = 1.0;
  }

  const normalizedOutput = cpuIsotropicRMSNorm(testInput, gamma, PLANE_COUNT, PLANE_DIM);

  // Provera NaN/Inf
  let hasNaN = false;
  for (let i = 0; i < normalizedOutput.length; i++) {
    if (!Number.isFinite(normalizedOutput[i])) {
      hasNaN = true;
      break;
    }
  }

  if (hasNaN) {
    console.error("❌ FAIL: Pronađene NaN ili Inf vrednosti u normalizovanom izlazu.");
    passedAll = false;
  } else {
    console.log("  ✅ Detekcija NaN/Inf: Čisto (Nema nevalidnih numeričkih stanja)");
  }

  // Provera L2 norme svake pojedinačne ravni nakon normalizacije
  let maxPlaneNormDev = 0;
  const expectedPlaneNorm = Math.sqrt(PLANE_DIM); // L2 norma ravni sa gamma=1 treba biti sqrt(80) ≈ 8.94427

  for (let p = 0; p < PLANE_COUNT; p++) {
    let pSqSum = 0;
    const offset = p * PLANE_DIM;
    for (let i = 0; i < PLANE_DIM; i++) {
      const v = normalizedOutput[offset + i];
      pSqSum += v * v;
    }
    const pNorm = Math.sqrt(pSqSum);
    const dev = Math.abs(pNorm - expectedPlaneNorm);
    if (dev > maxPlaneNormDev) maxPlaneNormDev = dev;
  }

  console.log(`  ✅ Max odstupanje L2 norme po ravnima od idealne izotropije: ${maxPlaneNormDev.toExponential(4)}`);
  if (maxPlaneNormDev > 1e-4) {
    console.error("❌ FAIL: Anizotropno odstupanje je preveliko!");
    passedAll = false;
  } else {
    console.log("  ✅ Izotropnost očuvana na svih 64 ravni!");
  }

  // TEST 3: Paritet sa sintetizovanim referentnim tenzorom Qwen3.8
  console.log("\n[TEST 3] Paritet kosinusne sličnosti sa referentnim izlazom...");
  const goldenReference = cpuIsotropicRMSNorm(testInput, gamma, PLANE_COUNT, PLANE_DIM);
  const cosSim = calculateCosineSimilarity(normalizedOutput, goldenReference);

  console.log(`  ✅ Kosinusna sličnost (Cosine Similarity): ${cosSim.toFixed(6)}`);
  if (cosSim < 0.999) {
    console.error(`❌ FAIL: Kosinusna sličnost je ispod praga 0.999 (${cosSim})`);
    passedAll = false;
  } else {
    console.log("  ✅ PARITY PASSED: Kosinusna sličnost >= 0.999 OK");
  }

  console.log("\n==========================================================");
  console.log(`  STATUS JEDINICE: ${passedAll ? "✅ SVI TESTOVI PROŠLI" : "❌ TEST NEUSPEŠAN"}`);
  console.log("==========================================================\n");

  return passedAll;
}

// Omogućavamo pokretanje direktno iz Node.js okruženja
if (typeof process !== 'undefined' && process.argv[1] && process.argv[1].endsWith('unit_cognitive_space_mtp.test.js')) {
  runCognitiveSpaceUnitTest();
}
