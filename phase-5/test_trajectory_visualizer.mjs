/**
 * Test Suite & Demonstration for SWAN Latent Bivector Trajectory Visualizer
 */

import { SwanGenerationEngine } from './swan_generation_engine.mjs';
import { AbstractThinkingLoop } from './swan_abstract_thinking.mjs';
import { BivectorTrajectoryVisualizer } from './swan_trajectory_visualizer.mjs';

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

async function runVisualizerSuite() {
  console.log("=================================================");
  console.log("🚀 BIVECTOR TRAJECTORY VISUALIZER & LOGIT DECODER TEST SUITE");
  console.log("=================================================\n");

  // --- TEST GROUP 1: Engine & Visualizer Initialization ---
  console.log("📌 1. Testiranje Иницијализације Визуализатора Трајекторије");
  const engine = new SwanGenerationEngine({
    latticeDim: 64,
    numLayers: 4,
    localDir: "./model",
    verbose: false
  });

  await engine.init();
  const visualizer = new BivectorTrajectoryVisualizer(engine, { topKCandidates: 5, barWidth: 16 });

  assert(engine.isInitialized, "SwanGenerationEngine is initialized");
  assert(visualizer.topKCandidates === 5, "BivectorTrajectoryVisualizer initialized with topKCandidates=5");

  // --- TEST GROUP 2: Single Frame Trajectory Rendering & Word Decoding ---
  console.log("\n📌 2. Testiranje Рендеровања Оквира Трајекторије и Декодирања Речи");
  const dummyState = new Float32Array(64).map((_, i) => Math.sin(i * 0.1));
  const frame = visualizer.renderThinkingFrame(0, 4, dummyState);

  assert(frame.step === 0, "Frame step index matches");
  assert(frame.topWords.length === 5, "Top candidates decoded length is 5");
  assert(typeof frame.topWords[0].word === 'string', "Decoded candidate contains valid string word");
  assert(frame.frameText.includes("ABSTRACT THINKING STEP"), "Frame text contains visual header");
  assert(frame.frameText.includes("Decoded Top Candidate Logit Predictions"), "Frame text contains candidate predictions section");

  console.log("\n--- Visual Frame Render Preview ---");
  console.log(frame.frameText);

  // --- TEST GROUP 3: Integration with AbstractThinkingLoop Stream ---
  console.log("📌 3. Интеграција са AbstractThinkingLoop и Стримовање Трајекторије");
  const thinkingLoop = new AbstractThinkingLoop(engine, { defaultThinkSteps: 3 });

  visualizer.reset();
  const prompt = "WebGPU bivector reasoning";
  let thinkFrameCount = 0;

  const result = await thinkingLoop.generateWithAbstractThinking(prompt, {
    max_new_tokens: 3,
    onThinkStep: (step, totalSteps, state) => {
      thinkFrameCount++;
      const frameData = visualizer.renderThinkingFrame(step, totalSteps, state);
      console.log(`\n[Token Generation Step ${thinkFrameCount}] ${frameData.frameText}`);
    },
    onToken: (tokenId, textChunk) => {
      console.log(`✨ [Emitted Token ID ${tokenId}]: "${textChunk}"`);
    }
  });

  assert(thinkFrameCount > 0, `Captured ${thinkFrameCount} thinking frames during generation`);
  assert(result.generatedText.length > 0, "Generation produced valid text");
  assert(result.newTokens.length > 0, "Generated non-empty token IDs sequence");

  console.log("\n=================================================");
  console.log(`🎉 SUCCESS: All Trajectory Visualizer tests passed (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runVisualizerSuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
