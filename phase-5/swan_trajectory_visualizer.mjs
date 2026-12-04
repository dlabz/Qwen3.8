/**
 * SWAN Latent Bivector Trajectory Visualizer with Logit-to-Word Decoding
 * 
 * Visualizes the phase trajectory of abstract thinking states across irrational lattice dimensions (K),
 * calculates phase shift energy deltas ΔE, and decodes top candidate word logits at each step of thought.
 * 
 * Pure ES Module / Vanilla JS - Zero Dependencies
 */

import { SwanGenerationEngine } from './swan_generation_engine.mjs';

export class BivectorTrajectoryVisualizer {
  /**
   * @param {SwanGenerationEngine} engine
   * @param {Object} [options]
   * @param {number} [options.topKCandidates=5] - Number of top candidate words to decode per thinking step
   * @param {number} [options.barWidth=20] - Character width for ASCII phase meters
   */
  constructor(engine, options = {}) {
    this.engine = engine;
    this.topKCandidates = options.topKCandidates || 5;
    this.barWidth = options.barWidth || 20;
    this.prevState = null;
  }

  /**
   * Formats a floating value [-1, 1] into an ASCII phase intensity bar
   */
  renderPhaseMeter(value) {
    const norm = Math.max(-1.0, Math.min(1.0, value));
    const normalized = (norm + 1.0) / 2.0; // [0, 1]
    const filled = Math.round(normalized * this.barWidth);
    const empty = this.barWidth - filled;
    return `[${'█'.repeat(filled)}${'░'.repeat(empty)}]`;
  }

  /**
   * Evaluates top candidate logit scores over vocabulary and decodes them to actual words
   * @param {Float32Array} bivectorState - State vector of length K
   * @param {number} [topN=5]
   * @returns {Array<{ tokenId: number, word: string, score: number, prob: number }>}
   */
  decodeTopCandidateWords(bivectorState, topN = 5) {
    const vocabSize = this.engine.tokenizer.vocabSize;
    const candidateWindow = Math.min(vocabSize, 3000);
    const K = bivectorState.length;
    const candidates = [];

    let maxScore = -Infinity;
    for (let tid = 0; tid < candidateWindow; tid++) {
      const candBivectors = this.engine.tokenizer.embeddings.embedTokenToBivectors(tid);
      let dot = 0.0;
      for (let k = 0; k < K; k++) {
        dot += bivectorState[k] * candBivectors[k];
      }
      if (dot > maxScore) maxScore = dot;
      candidates.push({ tokenId: tid, score: dot });
    }

    // Sort descending by logit similarity
    candidates.sort((a, b) => b.score - a.score);
    const topCandidates = candidates.slice(0, topN);

    // Calculate Softmax probabilities over Top-N candidates
    let expSum = 0.0;
    const probs = topCandidates.map(c => {
      const exp = Math.exp((c.score - maxScore) * 3.0); // Temperature scaling
      expSum += exp;
      return exp;
    });

    return topCandidates.map((c, i) => {
      const decodedWord = this.engine.tokenizer.decode([c.tokenId]);
      const cleanWord = decodedWord.trim() ? decodedWord : `[space/tok_${c.tokenId}]`;
      return {
        tokenId: c.tokenId,
        word: cleanWord,
        score: c.score,
        prob: (probs[i] / (expSum || 1.0)) * 100
      };
    });
  }

  /**
   * Computes trajectory energy delta ΔE between consecutive thinking steps
   */
  calculateStateDelta(currentState) {
    if (!this.prevState || this.prevState.length !== currentState.length) {
      this.prevState = new Float32Array(currentState);
      return 0.0;
    }
    let sumSq = 0.0;
    for (let i = 0; i < currentState.length; i++) {
      const diff = currentState[i] - this.prevState[i];
      sumSq += diff * diff;
    }
    this.prevState = new Float32Array(currentState);
    return Math.sqrt(sumSq);
  }

  /**
   * Renders a detailed visual frame for a single abstract thinking step
   * @param {number} step - Current thinking step (0-indexed)
   * @param {number} totalSteps - Total thinking steps
   * @param {Float32Array} bivectorState - K-dimensional state
   * @returns {Object} Frame statistics and text render
   */
  renderThinkingFrame(step, totalSteps, bivectorState) {
    const K = bivectorState.length;
    const deltaE = this.calculateStateDelta(bivectorState);
    const topWords = this.decodeTopCandidateWords(bivectorState, this.topKCandidates);

    // Compute mean phase energy across 4 sub-rotor blocks
    const blockSize = Math.floor(K / 4);
    const blockEnergies = [];
    for (let b = 0; b < 4; b++) {
      let bSum = 0.0;
      for (let i = 0; i < blockSize; i++) {
        const val = bivectorState[b * blockSize + i];
        bSum += val * val;
      }
      blockEnergies.push(Math.sqrt(bSum / blockSize));
    }

    let frameText = `┌────────────────────────────────────────────────────────┐\n`;
    frameText += `│ 🧠 ABSTRACT THINKING STEP ${step + 1}/${totalSteps}  |  ΔE = ${deltaE.toFixed(4).padStart(6, ' ')}        │\n`;
    frameText += `├────────────────────────────────────────────────────────┤\n`;
    frameText += `│ 📐 Bivector Lattice Phase Energy (K=${K}):               │\n`;

    const rotorNames = ['Attn-Head Alpha', 'Attn-Head Beta ', 'MLP Gate Rotor ', 'MLP Up-Rotor   '];
    for (let b = 0; b < 4; b++) {
      const meter = this.renderPhaseMeter(blockEnergies[b] * 2.0 - 1.0);
      frameText += `│  Rotor ${b+1} [${rotorNames[b]}]: ${meter} ${(blockEnergies[b]*100).toFixed(1)}% │\n`;
    }

    frameText += `├────────────────────────────────────────────────────────┤\n`;
    frameText += `│ 🔤 Decoded Top Candidate Logit Predictions:            │\n`;
    topWords.forEach((tw, idx) => {
      const rankStr = `#${idx + 1}`.padEnd(3, ' ');
      const wordStr = `"${tw.word}"`.padEnd(16, ' ');
      const probStr = `${tw.prob.toFixed(1)}%`.padStart(6, ' ');
      const scoreStr = `(logit: ${tw.score.toFixed(3)})`;
      frameText += `│  ${rankStr} ${wordStr} ${probStr}  ${scoreStr.padEnd(16, ' ')}│\n`;
    });
    frameText += `└────────────────────────────────────────────────────────┘\n`;

    return {
      step,
      totalSteps,
      deltaE,
      blockEnergies,
      topWords,
      frameText
    };
  }

  /**
   * Resets visualizer internal trajectory history
   */
  reset() {
    this.prevState = null;
  }
}
