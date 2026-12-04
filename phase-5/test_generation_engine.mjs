/**
 * Validation & Unit Test Suite for SWAN Autoregressive Generation Engine (64-Layer & Local Path test)
 */

import { SwanGenerationEngine, Sampler } from './swan_generation_engine.mjs';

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

async function runGenerationEngineSuite() {
  console.log("=================================================");
  console.log("🚀 AUTOREGRESSIVE GENERATION ENGINE (64 LAYERS) SUITE");
  console.log("=================================================\n");

  // --- TEST GROUP 1: Sampler Unit Tests ---
  console.log("📌 1. Testiranje Sampler (Top-K, Top-P, Temperature, Repetition Penalty)");
  const logits = new Float32Array(100);
  for (let i = 0; i < 100; i++) logits[i] = i * 0.1;

  const greedySample = Sampler.sample(logits, { temperature: 0.0 });
  assert(greedySample === 99, `Greedy sampling picks highest score (expected 99, got ${greedySample})`);

  const topKSample = Sampler.sample(logits, { temperature: 0.7, top_k: 5 });
  assert(topKSample >= 95, `Top-K=5 sampling restricts choice to top 5 candidates (got ${topKSample})`);

  const repSample = Sampler.sample(logits, { temperature: 0.0, alreadyGenerated: [99], repetition_penalty: 2.0 });
  assert(repSample !== 99, `Repetition penalty deprioritizes already generated token 99 (got ${repSample})`);


  // --- TEST GROUP 2: SwanGenerationEngine 64-Layer Initialization ---
  console.log("\n📌 2. Testiranje SwanGenerationEngine 64-Layer Inicijalizacije (./model/*.bmp)");
  const engine = new SwanGenerationEngine({
    latticeDim: 64,
    numLayers: 64,
    localDir: "./model",
    verbose: false
  });

  await engine.init();
  assert(engine.isInitialized, "SwanGenerationEngine successfully initialized");
  assert(engine.autoLoader.loadedLayers.size >= 64, `Autoloader loaded ${engine.autoLoader.loadedLayers.size} layers/shards`);


  // --- TEST GROUP 3: 64-Layer Autoregressive Loop Execution ---
  console.log("\n📌 3. 64-Layer Autoregresivno Generisanje Teksta (Prompt -> Token Stream)");
  const prompt = "Qwen3.8 bivector engine";
  const streamedTokens = [];

  const result = await engine.generate(prompt, {
    max_new_tokens: 10,
    temperature: 0.7,
    top_k: 40,
    top_p: 0.9,
    onToken: (tokenId, textChunk) => {
      streamedTokens.push({ tokenId, textChunk });
    }
  });

  assert(result.newTokens.length > 0, `Generated ${result.newTokens.length} new tokens`);
  assert(streamedTokens.length === result.newTokens.length, "Streaming onToken callback fired for every new token");
  assert(typeof result.generatedText === 'string', "Generated text is a valid string");
  assert(result.elapsedMs > 0, `Generation finished in ${result.elapsedMs.toFixed(2)} ms`);


  // --- TEST GROUP 4: Multi-Prompt Batch Generation Test ---
  console.log("\n📌 4. Generisanje Odgovora na Više Ulaznih Upita nad 64 Sloja");
  const prompts = ["Test prompt 1", "Hello SWAN", "WebGPU bivector"];

  for (const p of prompts) {
    const res = await engine.generate(p, { max_new_tokens: 6, temperature: 0.5 });
    assert(res.newTokens.length > 0, `Prompt "${p}" generated ${res.newTokens.length} tokens (IDs: [${res.newTokens.join(', ')}]): "${res.generatedText}"`);
  }

  console.log("\n=================================================");
  console.log(`🎉 SUCCESS: All 64-Layer Autoregressive Engine tests passed (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runGenerationEngineSuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
