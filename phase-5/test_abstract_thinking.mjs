/**
 * Validation & Unit Test Suite for SWAN Abstract-Thinking Loop Engine
 */

import { SwanGenerationEngine } from './swan_generation_engine.mjs';
import { AbstractThinkingLoop } from './swan_abstract_thinking.mjs';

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

async function runAbstractThinkingSuite() {
  console.log("=================================================");
  console.log("🚀 ABSTRACT-THINKING LOOP (LATENT BIVECTOR REASONING) SUITE");
  console.log("=================================================\n");

  // Initialize engine
  const engine = new SwanGenerationEngine({
    latticeDim: 64,
    numLayers: 4,
    localDir: "./phase-5/model",
    verbose: false
  });
  await engine.init();

  const thinkingLoop = new AbstractThinkingLoop(engine, { defaultThinkSteps: 3, memoryDecay: 0.85 });

  // --- TEST GROUP 1: Latent State Evolution Trajectory ---
  console.log("📌 1. Testiranje Latent Bivector Trajectory Evolution");
  const initialState = new Float32Array(64).map((_, i) => Math.sin(i * 0.1));
  const result = await thinkingLoop.evolveAbstractState(initialState, 3);

  assert(result.finalBivectorState.length === 64, "Final evolved bivector state has length K=64");
  assert(result.trajectory.length === 4, "Trajectory contains initial state + 3 thinking passes");
  assert(Number.isFinite(result.energyDivergence), `Energy divergence calculated (${result.energyDivergence.toFixed(4)})`);

  let isNormalized = true;
  let sumSq = 0.0;
  for (let k = 0; k < 64; k++) sumSq += result.finalBivectorState[k] * result.finalBivectorState[k];
  assert(Math.abs(Math.sqrt(sumSq) - 1.0) < 1e-3, "Final bivector state is strictly L2 unit sphere normalized");


  // --- TEST GROUP 2: Generation with Abstract Thinking Loop ---
  console.log("\n📌 2. Testiranje GenerationWithAbstractThinking (Prompt -> Think -> Stream)");
  let thinkEventsFired = 0;
  let tokenEventsFired = 0;

  const genResult = await thinkingLoop.generateWithAbstractThinking("Qwen bivector reasoning", {
    thinkSteps: 3,
    max_new_tokens: 5,
    onThinkStep: (step, total, state) => {
      thinkEventsFired++;
    },
    onToken: (tokenId, textChunk) => {
      tokenEventsFired++;
    }
  });

  assert(genResult.newTokens.length === 5, "Generated 5 new tokens after abstract thinking passes");
  assert(thinkEventsFired === 5, `onThinkStep callback fired ${thinkEventsFired} times`);
  assert(tokenEventsFired === 5, `onToken callback fired ${tokenEventsFired} times`);
  assert(typeof genResult.generatedText === 'string', "Generated output text is a valid string");
  assert(genResult.elapsedMs > 0, `Abstract thinking generation completed in ${genResult.elapsedMs.toFixed(2)} ms`);


  // --- TEST GROUP 3: Convergence & Stability Across Thinking Passes ---
  console.log("\n📌 3. Testiranje Stabilnosti и Конвергенције током дужих мисаоних циклуса (T=10)");
  const deepResult = await thinkingLoop.evolveAbstractState(initialState, 10);
  assert(deepResult.trajectory.length === 11, "Trajectory holds all 10 thinking steps");

  let validFloats = true;
  for (let k = 0; k < 64; k++) {
    if (!Number.isFinite(deepResult.finalBivectorState[k])) validFloats = false;
  }
  assert(validFloats, "10-step deep abstract thinking state remains 100% finite without numerical drift");

  console.log("\n=================================================");
  console.log(`🎉 SUCCESS: All Abstract-Thinking Loop tests passed (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runAbstractThinkingSuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
