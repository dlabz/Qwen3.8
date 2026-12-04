/**
 * SWAN Abstract-Thinking Loop Engine (Latent Bivector Reasoning)
 * 
 * Executes non-linguistic, recursive state-space reasoning loops in the compact
 * bivector lattice (K) before decoding into surface tokens.
 * 
 * Pure ES Module / Vanilla JS - Zero External Dependencies
 */

import { SwanGenerationEngine, Sampler } from './swan_generation_engine.mjs';
import { IrrationalLattice } from './swan_irrational_lattice.mjs';

export class AbstractThinkingLoop {
  /**
   * @param {SwanGenerationEngine} engine - Target generation engine
   * @param {Object} options
   * @param {number} [options.defaultThinkSteps=3] - Default recursive thinking passes
   * @param {number} [options.memoryDecay=0.85] - Memory retention factor across thinking steps
   */
  constructor(engine, options = {}) {
    this.engine = engine;
    this.defaultThinkSteps = options.defaultThinkSteps || 3;
    this.memoryDecay = options.memoryDecay || 0.85;
  }

  /**
   * Executes recursive bivector concept evolution over the layer stack
   * @param {Float32Array} initialBivectorState - Input state of length K
   * @param {number} [steps] - Number of thinking iterations
   * @returns {Promise<{ finalBivectorState: Float32Array, trajectory: Float32Array[], energyDivergence: number }>}
   */
  async evolveAbstractState(initialBivectorState, steps = this.defaultThinkSteps) {
    const K = this.engine.latticeDim;
    let currentState = new Float32Array(initialBivectorState);
    const trajectory = [new Float32Array(currentState)];

    const lattice = this.engine.autoLoader.lattices.get(K) || 
      this.engine.autoLoader.registerLattice(K, 5120, 'golden');

    for (let t = 0; t < steps; t++) {
      // 1. Reconstruct D=5120 high-dimensional state vector from bivectors
      let stateVec = lattice.reconstructFromBivectors(currentState);

      // 2. Pass through all loaded layer rotor sandwiches (64 layers)
      for (let l = 0; l < this.engine.numLayers; l++) {
        const layerName = `layer_${l}_${l}.bmp`;
        if (this.engine.autoLoader.loadedLayers.has(layerName)) {
          stateVec = this.engine.autoLoader.executeLayerForward(layerName, stateVec, K);
        }
      }

      // 3. Re-project back into K-dimensional bivector lattice
      const nextBivectors = lattice.projectToBivectors(stateVec);

      // 4. Non-linear phase modulation & memory decay blending
      for (let k = 0; k < K; k++) {
        const blended = (currentState[k] * this.memoryDecay) + (nextBivectors[k] * (1.0 - this.memoryDecay));
        // Non-linear bivector activation (tanh soft clipping)
        currentState[k] = Math.tanh(blended);
      }

      // 5. Energy normalization (L2 Unit Sphere Projection)
      let sumSq = 0.0;
      for (let k = 0; k < K; k++) sumSq += currentState[k] * currentState[k];
      const invNorm = 1.0 / Math.sqrt(sumSq || 1.0);
      for (let k = 0; k < K; k++) currentState[k] *= invNorm;

      trajectory.push(new Float32Array(currentState));
    }

    // Calculate energy divergence / trajectory displacement between start and finish
    let sqDiff = 0.0;
    for (let k = 0; k < K; k++) {
      const diff = currentState[k] - initialBivectorState[k];
      sqDiff += diff * diff;
    }
    const energyDivergence = Math.sqrt(sqDiff);

    return {
      finalBivectorState: currentState,
      trajectory,
      energyDivergence
    };
  }

  /**
   * Generates text response using Abstract Thinking Loop before surface token emission
   * @param {string} promptText
   * @param {Object} options
   * @param {number} [options.thinkSteps=3] - Abstract thinking passes per token
   * @param {number} [options.max_new_tokens=16]
   * @param {Function} [options.onThinkStep] - Callback fired during latent reasoning passes
   * @param {Function} [options.onToken] - Callback fired on token emission
   */
  async generateWithAbstractThinking(promptText, options = {}) {
    if (!this.engine.isInitialized) {
      await this.engine.init();
    }

    const startTime = performance.now();
    const encodedTensor = this.engine.tokenizer.encode(promptText);
    const inputTokenIds = Array.from(encodedTensor.data);

    const maxNewTokens = options.max_new_tokens ?? 16;
    const thinkSteps = options.thinkSteps ?? this.defaultThinkSteps;
    const generatedTokenIds = [...inputTokenIds];
    const newTokens = [];

    // Initial prompt encoding into bivector lattice
    let currentBivectorState = new Float32Array(this.engine.latticeDim);
    for (const tid of inputTokenIds) {
      const tokenBivectors = this.engine.tokenizer.embeddings.embedTokenToBivectors(tid);
      for (let k = 0; k < this.engine.latticeDim; k++) {
        currentBivectorState[k] = (currentBivectorState[k] + tokenBivectors[k]) * 0.5;
      }
    }

    for (let step = 0; step < maxNewTokens; step++) {
      // --- ABSTRACT THINKING PASS ---
      if (options.onThinkStep) {
        options.onThinkStep(step, thinkSteps, currentBivectorState);
      }

      const thoughtResult = await this.evolveAbstractState(currentBivectorState, thinkSteps);
      currentBivectorState = thoughtResult.finalBivectorState;

      // --- SURFACE TOKEN EMISSION ---
      const candidateWindow = Math.min(this.engine.vocabSize, 2000);
      const scores = new Float32Array(candidateWindow);

      for (let tid = 0; tid < candidateWindow; tid++) {
        const candBivectors = this.engine.tokenizer.embeddings.embedTokenToBivectors(tid);
        let dot = 0.0;
        for (let k = 0; k < this.engine.latticeDim; k++) {
          dot += currentBivectorState[k] * candBivectors[k];
        }
        scores[tid] = dot;
      }

      const nextTokenId = Sampler.sample(scores, {
        temperature: options.temperature ?? 0.7,
        top_k: options.top_k ?? 40,
        top_p: options.top_p ?? 0.9,
        repetition_penalty: options.repetition_penalty ?? 1.1,
        alreadyGenerated: generatedTokenIds
      });

      if (this.engine.eosTokenIds.has(nextTokenId)) {
        break;
      }

      generatedTokenIds.push(nextTokenId);
      newTokens.push(nextTokenId);

      if (options.onToken) {
        options.onToken(nextTokenId, this.engine.tokenizer.decode([nextTokenId]));
      }

      // Update state with emitted token
      const newBivectors = this.engine.tokenizer.embeddings.embedTokenToBivectors(nextTokenId);
      for (let k = 0; k < this.engine.latticeDim; k++) {
        currentBivectorState[k] = (currentBivectorState[k] * 0.7) + (newBivectors[k] * 0.3);
      }
    }

    const elapsedMs = performance.now() - startTime;
    const generatedText = this.engine.tokenizer.decode(newTokens);

    return {
      generatedText,
      fullText: this.engine.tokenizer.decode(generatedTokenIds),
      tokenIds: generatedTokenIds,
      newTokens,
      elapsedMs
    };
  }
}
