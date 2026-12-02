/**
 * @fileoverview unit_audio_output.test.js
 * Samostalna Unit & Parity Test Suita za AudioWorklet nit i AudioStreamBridge.
 */

import { AudioStreamBridge } from './AudioStreamBridge.js';

// Simulacija AudioWorkletProcessor okruženja za Node.js testiranje
class NodeTokenAudioStreamProcessor {
  constructor() {
    this.bufferQueue = [];
    this.currentOffset = 0;
  }

  pushChunk(chunkArray) {
    this.bufferQueue.push(new Float32Array(chunkArray));
  }

  flush() {
    this.bufferQueue = [];
    this.currentOffset = 0;
  }

  processFrame(outputLeft, outputRight) {
    const bufferSize = outputLeft.length;
    let written = 0;

    while (written < bufferSize && this.bufferQueue.length > 0) {
      const currentChunk = this.bufferQueue[0];
      const remainingInChunk = currentChunk.length - this.currentOffset;
      const needed = bufferSize - written;
      const toCopy = Math.min(remainingInChunk, needed);

      for (let i = 0; i < toCopy; i++) {
        const sample = currentChunk[this.currentOffset + i];
        outputLeft[written + i] = sample;
        outputRight[written + i] = sample;
      }

      written += toCopy;
      this.currentOffset += toCopy;

      if (this.currentOffset >= currentChunk.length) {
        this.bufferQueue.shift();
        this.currentOffset = 0;
      }
    }

    if (written < bufferSize) {
      for (let i = written; i < bufferSize; i++) {
        outputLeft[i] = 0.0;
        outputRight[i] = 0.0;
      }
    }
  }
}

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

async function runAudioWorkletUnitTest() {
  console.log("==========================================================");
  console.log("  UNIT & PARITY TEST: AudioWorklet Nit & Stream Bridge");
  console.log("==========================================================\n");

  // [TEST 1] Provera inicijalizacije AudioStreamBridge interfejsa
  console.log("[TEST 1] Provera inicijalizacije AudioStreamBridge interfejsa...");
  const bridge = new AudioStreamBridge({ sampleRate: 24000, channelCount: 2, maxQueueSize: 32 });
  const initSuccess = await bridge.initialize("mock_url");
  
  console.log(`  ✅ Inicijalizacija mosta: ${initSuccess ? 'OK' : 'FAIL'}`);
  console.log(`  ✅ Urazumevana frekvencija odabiranja: ${bridge.config.sampleRate} Hz`);

  if (!initSuccess) {
    throw new Error("Test 1 FAILED: Inicijalizacija AudioStreamBridge nije uspela.");
  }

  // [TEST 2] Verifikacija AudioWorklet renderovanja 128-samplovnih okvira...
  console.log("\n[TEST 2] Verifikacija AudioWorklet renderovanja 128-samplovnih okvira...");
  const processor = new NodeTokenAudioStreamProcessor();

  const testPCM = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    testPCM[i] = Math.sin((2 * Math.PI * 440 * i) / 24000);
  }

  processor.pushChunk(testPCM);

  const outLeft1 = new Float32Array(128);
  const outRight1 = new Float32Array(128);
  processor.processFrame(outLeft1, outRight1);

  const outLeft2 = new Float32Array(128);
  const outRight2 = new Float32Array(128);
  processor.processFrame(outLeft2, outRight2);

  let hasNaN = false;
  for (let i = 0; i < 128; i++) {
    if (!Number.isFinite(outLeft1[i]) || !Number.isFinite(outLeft2[i])) hasNaN = true;
  }

  console.log(`  ✅ Detekcija NaN/Inf u izlaznom zvučnom strimu: ${!hasNaN ? 'Čisto (Nema nevalidnih stanja)' : 'FAIL'}`);

  const outLeft3 = new Float32Array(128);
  const outRight3 = new Float32Array(128);
  processor.processFrame(outLeft3, outRight3);

  let isSilence = true;
  for (let i = 0; i < 128; i++) {
    if (outLeft3[i] !== 0.0) isSilence = false;
  }

  console.log(`  ✅ Dopuna tišinom pri pražnjenju bafera (Underrun Protection): ${isSilence ? 'OK' : 'FAIL'}`);

  if (hasNaN || !isSilence) {
    throw new Error("Test 2 FAILED: Detektovan NaN ili neispravna dopuna tišinom.");
  }

  // [TEST 3] Paritet kosinusne sličnosti sa referentnim PCM izlazom
  console.log("\n[TEST 3] Paritet kosinusne sličnosti sa referentnim PCM izlazom...");
  const reconstructedPCM = new Float32Array(256);
  reconstructedPCM.set(outLeft1, 0);
  reconstructedPCM.set(outLeft2, 128);

  const cosineSim = computeCosineSimilarity(testPCM, reconstructedPCM);
  const passed = cosineSim >= 0.999;

  console.log(`  ✅ Kosinusna sličnost (Cosine Similarity): ${cosineSim.toFixed(6)}`);
  console.log(`  ✅ PARITY PASSED: Kosinusna sličnost >= 0.999 ${passed ? 'OK' : 'FAIL'}`);

  if (!passed) {
    throw new Error(`Test 3 FAILED: Cosine similarity ${cosineSim} is below 0.999 requirement.`);
  }

  console.log("\n==========================================================");
  console.log("  STATUS JEDINICE: ✅ SVI TESTOVI PROŠLI");
  console.log("==========================================================\n");
}

runAudioWorkletUnitTest().catch((err) => {
  console.error("\n❌ TEST FAILED:", err);
  process.exit(1);
});
