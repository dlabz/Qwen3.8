/**
 * Rigorous Unit & Integration Test Suite for SWAN Language <-> Abstract Codec
 */

import { LanguageAbstractCodec } from './swan_abstract_codec.mjs';

let totalTests = 0;
let passedTests = 0;

function assert(condition, message) {
  totalTests++;
  if (!condition) {
    console.error(`❌ TEST FAILED: ${message}`);
    throw new Error(`Assertion failed: ${message}`);
  } else {
    passedTests++;
    console.log(`  ✅ ${message}`);
  }
}

async function runAbstractCodecSuite() {
  console.log("=================================================");
  console.log("🚀 LANGUAGE <-> ABSTRACT ENCODER-DECODER TEST SUITE");
  console.log("=================================================\n");

  // --- TEST GROUP 1: Language -> Abstract Encoder ---
  console.log("📌 1. Testiranje Language -> Abstract Encoder (K=64)");
  const codec = new LanguageAbstractCodec({ latticeDim: 64, inputDim: 5120 });
  const inputText = "Qwen3.8 bivector abstract state representation test";
  
  const encodedState = await codec.encode(inputText, 4);

  assert(encodedState.fileName.startsWith("abstract_state_"), "Abstract state registered in VFS with valid fileName");
  assert(encodedState.bivectorState instanceof Float32Array, "bivectorState is a Float32Array");
  assert(encodedState.bivectorState.length === 64, "bivectorState has exact lattice length K=64");
  assert(encodedState.byteBuffer.byteLength % 4 === 0, "Abstract state memory buffer is 32-bit aligned (multiple of 4 bytes)");

  let hasValidNumbers = true;
  for (let i = 0; i < encodedState.bivectorState.length; i++) {
    if (!Number.isFinite(encodedState.bivectorState[i])) hasValidNumbers = false;
  }
  assert(hasValidNumbers, "Encoded abstract state contains only valid finite 32-bit Float values");


  // --- TEST GROUP 2: Abstract -> Language Decoder ---
  console.log("\n📌 2. Testiranje Abstract -> Language Decoder (K=64)");
  const decodedResult = await codec.decode(encodedState, 8);

  assert(Array.isArray(decodedResult.tokenIds), "decodedResult.tokenIds is an Array");
  assert(decodedResult.tokenIds.length === 8, "Decoded exact target length of 8 tokens");
  assert(typeof decodedResult.decodedText === "string", "decodedResult.decodedText is a string");
  assert(decodedResult.decodedText.length > 0, "Decoded text is non-empty");


  // --- TEST GROUP 3: Multi-Dimensional Lattice Codec Parity (K=16, 35, 128) ---
  console.log("\n📌 3. Testiranje višekriterijumских решетака (K=16, 35, 128)");
  
  const latticeDimensions = [16, 35, 128];
  for (const K of latticeDimensions) {
    const kCodec = new LanguageAbstractCodec({ latticeDim: K, inputDim: 5120 });
    const state = await kCodec.encode("Abstract streaming packet", 2);

    assert(state.bivectorState.length === K, `Encoded abstract state length is K=${K}`);
    assert(state.byteBuffer.byteLength === K * 4, `Encoded byte length is exactly ${K * 4} bytes`);

    const decoded = await kCodec.decode(state, 5);
    assert(decoded.tokenIds.length === 5, `Decoded 5 tokens from K=${K} abstract state`);
  }


  // --- TEST GROUP 4: Determinism & Zero-GC Alignment ---
  console.log("\n📌 4. Determinističка провера и Zero-Copy VFS поравнање");
  const state1 = await codec.encode("Deterministic test", 2);
  const state2 = await codec.encode("Deterministic test", 2);

  let isIdentical = true;
  for (let i = 0; i < state1.bivectorState.length; i++) {
    if (state1.bivectorState[i] !== state2.bivectorState[i]) isIdentical = false;
  }
  assert(isIdentical, "Language -> Abstract encoding is 100% deterministic across turns");

  console.log("\n=================================================");
  console.log(`🎉 USPEH: Svi Language <-> Abstract Encoder-Decoder testovi prošli (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runAbstractCodecSuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
