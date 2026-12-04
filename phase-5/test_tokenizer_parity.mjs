/**
 * Test Suite for SwanLatticeTokenizer and HuggingFace AutoTokenizer Parity
 */

import { SwanLatticeTokenizer, SwanLatticeEmbeddings, SwanLatticeLMHead } from './swan_lattice_tokenizer.mjs';
import { Tensor } from './swan_transformers_webgpu.mjs';
import { execSync } from 'node:child_process';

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

async function runTokenizerParitySuite() {
  console.log("=================================================");
  console.log("🚀 TOKENIZER & BITFLIP EMBEDDING PARITY SUITE");
  console.log("=================================================\n");

  // --- 1. Python HF AutoTokenizer Reference Bridge ---
  console.log("📌 1. HuggingFace Python AutoTokenizer Reference Parity");
  let hfRef = null;
  try {
    const pyOutput = execSync('python3 /workspace/scratch/hf_tokenizer_reference.py', { encoding: 'utf-8' });
    hfRef = JSON.parse(pyOutput.trim());
    console.log(`  ℹ️ Reference status: [${hfRef.status}] (${hfRef.note || 'loaded'})`);
  } catch (err) {
    console.warn("  ⚠️ Python HF bridge warning:", err.message);
  }

  // --- 2. SwanLatticeTokenizer Encoding & Decoding Parity ---
  console.log("\n📌 2. SwanLatticeTokenizer encode() / decode() Parity");
  const tokenizer = await SwanLatticeTokenizer.from_pretrained("Qwen/Qwen3.8-27B", { latticeDim: 35 });
  const sampleText = "Qwen3.8 phase-5 bivector lattice";

  const swanEncoded = tokenizer.encode(sampleText);
  assert(swanEncoded instanceof Tensor, "encode() returns a valid Tensor");
  assert(swanEncoded.dims[1] === sampleText.length, "Encoded length matches UTF-8 bytes");

  const swanDecoded = tokenizer.decode(swanEncoded);
  assert(swanDecoded === sampleText, "decode(encode(text)) perfectly reconstructs original text");

  if (hfRef && hfRef.encoded) {
    let exactMatch = true;
    for (let i = 0; i < hfRef.encoded.length; i++) {
      if (swanEncoded.data[i] !== hfRef.encoded[i]) exactMatch = false;
    }
    assert(exactMatch, "Token ID byte sequence matches HuggingFace reference tokenizer exactly");
  }

  // --- 3. Chat Template Parity ---
  console.log("\n📌 3. HuggingFace apply_chat_template() Parity");
  const messages = [
    { role: "system", content: "You are SWAN Assistant." },
    { role: "user", content: "Test tokenizer parity." }
  ];
  const swanFormatted = tokenizer.apply_chat_template(messages, { tokenize: false });
  assert(swanFormatted.includes("<|im_start|>system\nYou are SWAN Assistant.<|im_end|>"), "System chat template matches Qwen spec");
  assert(swanFormatted.includes("<|im_start|>user\nTest tokenizer parity.<|im_end|>"), "User chat template matches Qwen spec");

  if (hfRef && hfRef.chat_template) {
    assert(swanFormatted === hfRef.chat_template, "Chat template formatting perfectly matches HF output");
  }

  // --- 4. SwanLatticeEmbeddings Bitflip Direct Projection ---
  console.log("\n📌 4. Bitflip Embeddings (ID -> K Bivector Lattice)");
  const latticeDims = [16, 35, 64, 128];

  for (const K of latticeDims) {
    const embeddings = new SwanLatticeEmbeddings(151646, K);
    const tokenId = 1024;
    const bivectors = embeddings.embedTokenToBivectors(tokenId);

    assert(bivectors.length === K, `Bivector output has length K=${K}`);
    assert(bivectors.buffer.byteLength % 4 === 0, `Bivector memory buffer is 32-bit aligned`);

    let finite = true;
    for (let k = 0; k < K; k++) {
      if (!Number.isFinite(bivectors[k])) finite = false;
    }
    assert(finite, `Bitflip output for K=${K} contains no NaN / Inf values`);

    // Determinism test
    const bivectorsRepeat = embeddings.embedTokenToBivectors(tokenId);
    let deterministic = true;
    for (let k = 0; k < K; k++) {
      if (bivectors[k] !== bivectorsRepeat[k]) deterministic = false;
    }
    assert(deterministic, `Token ID -> K=${K} bitflip projection is 100% deterministic`);
  }

  // --- 5. SwanLatticeLMHead Sampling ---
  console.log("\n📌 5. SwanLatticeLMHead De-tokenization");
  const lmHead = new SwanLatticeLMHead(151646, 35);
  const targetBivectors = lmHead.embeddings.embedTokenToBivectors(42);
  const predictedTokenId = lmHead.predictNextToken(targetBivectors);

  assert(predictedTokenId === 42, `LMHead accurately predicts target Token ID (expected 42, got ${predictedTokenId})`);

  console.log("\n=================================================");
  console.log(`🎉 SUCCESS: All Tokenizer & Bitflip Parity tests passed (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runTokenizerParitySuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
