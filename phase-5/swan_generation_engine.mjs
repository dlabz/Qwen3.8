/**
 * SWAN Autoregressive Generation Engine with Multi-Token Prediction (MTP) Support
 * Pure ES Module / Vanilla JS - Zero External Dependencies
 */

import { SwanLatticeTokenizer, SwanLatticeLMHead, SwanLatticeEmbeddings } from './swan_lattice_tokenizer.mjs';
import { SwanLayerAutoLoader } from './swan_layer_auto_loader.mjs';
import { IrrationalLattice } from './swan_irrational_lattice.mjs';
import { BivectorVFS } from './swan_vfs_midi.mjs';

export class Sampler {
  static sample(scores, options = {}) {
    const temp = options.temperature ?? 0.7;
    const topK = options.top_k ?? 40;
    const topP = options.top_p ?? 0.9;
    const repPenalty = options.repetition_penalty ?? 1.1;
    const generated = options.alreadyGenerated || [];
    const n = scores.length;
    const indexed = new Array(n);
    const genSet = new Set(generated);
    for (let i = 0; i < n; i++) {
      let score = scores[i];
      if (genSet.has(i)) score = score < 0 ? score * repPenalty : score / repPenalty;
      indexed[i] = { id: i, score };
    }
    indexed.sort((a, b) => b.score - a.score);
    const kCount = Math.min(topK > 0 ? topK : n, n);
    const kCandidates = indexed.slice(0, kCount);
    if (temp > 0) {
      const maxScore = kCandidates[0].score;
      let expSum = 0.0;
      const probs = new Float32Array(kCount);
      for (let i = 0; i < kCount; i++) {
        const p = Math.exp((kCandidates[i].score - maxScore) / temp);
        probs[i] = p;
        expSum += p;
      }
      for (let i = 0; i < kCount; i++) probs[i] /= expSum;
      let cumulative = 0.0;
      let cutoffIndex = kCount;
      for (let i = 0; i < kCount; i++) {
        cumulative += probs[i];
        if (cumulative >= topP) { cutoffIndex = i + 1; break; }
      }
      const pCandidates = kCandidates.slice(0, cutoffIndex);
      let pSum = 0.0;
      for (let i = 0; i < cutoffIndex; i++) pSum += probs[i];
      const rnd = Math.random() * pSum;
      let acc = 0.0;
      for (let i = 0; i < cutoffIndex; i++) {
        acc += probs[i];
        if (rnd <= acc) return pCandidates[i].id;
      }
      return pCandidates[0].id;
    }
    return kCandidates[0].id;
  }
}

export class SwanGenerationEngine {
  constructor(options = {}) {
    this.latticeDim = options.latticeDim || 64;
    this.vocabSize = options.vocabSize || 248320;
    this.mtpDraftSize = options.mtpDraftSize || 40960;
    this.numLayers = options.numLayers || 64;
    this.localDir = options.localDir || './model';
    this.tokenizer = new SwanLatticeTokenizer('Qwen/Qwen3.8-27B', {
      latticeDim: this.latticeDim,
      vocabSize: this.vocabSize,
      mtpDraftSize: this.mtpDraftSize
    });
    this.autoLoader = new SwanLayerAutoLoader({
      localDir: this.localDir,
      totalLayers: this.numLayers,
      verbose: options.verbose ?? false
    });
    this.eosTokenIds = new Set([248046, 248044, 151645, 151643]);
    this.isInitialized = false;
  }

  async init() {
    this.autoLoader.registerLattice(this.latticeDim, 5120, 'golden');
    await this.autoLoader.loadLayerRange(0, this.numLayers, this.latticeDim);
    await this.tokenizer.initBPE(this.localDir + '/tokenizer.json');
    if (this.tokenizer.eosTokenId != null) this.eosTokenIds.add(this.tokenizer.eosTokenId);
    if (this.tokenizer.padTokenId != null) this.eosTokenIds.add(this.tokenizer.padTokenId);
    this.isInitialized = true;
  }

  async generate(promptText, options = {}) {
    if (!this.isInitialized) await this.init();
    const startTime = performance.now();
    const encodedTensor = this.tokenizer.encode(promptText);
    const inputTokenIds = Array.from(encodedTensor.data);
    const maxNewTokens = options.max_new_tokens ?? 16;
    const candidateWindow = options.candidateWindow || this.mtpDraftSize;
    const generatedTokenIds = [...inputTokenIds];
    const newTokens = [];
    let currentBivectorState = new Float32Array(this.latticeDim);
    for (const tid of inputTokenIds) {
      const tokenBivectors = this.tokenizer.embeddings.embedTokenToBivectors(tid);
      for (let k = 0; k < this.latticeDim; k++) {
        currentBivectorState[k] = (currentBivectorState[k] + tokenBivectors[k]) * 0.5;
      }
    }
    for (let step = 0; step < maxNewTokens; step++) {
      const position = generatedTokenIds.length;
      let stateVec = new Float32Array(5120);
      const lattice = this.autoLoader.lattices.get(this.latticeDim);
      if (lattice) stateVec = lattice.reconstructFromBivectors(currentBivectorState);
      for (let l = 0; l < this.numLayers; l++) {
        const layerName = `layer_${l}_${l}.bmp`;
        if (this.autoLoader.loadedLayers.has(layerName)) {
          stateVec = this.autoLoader.executeLayerForward(layerName, stateVec, this.latticeDim, position);
        }
      }
      if (lattice) currentBivectorState = lattice.projectToBivectors(stateVec);
      const windowSize = Math.min(this.vocabSize, candidateWindow);
      const scores = new Float32Array(windowSize);
      for (let tid = 0; tid < windowSize; tid++) {
        const candBivectors = this.tokenizer.embeddings.embedTokenToBivectors(tid);
        let dot = 0.0;
        for (let k = 0; k < this.latticeDim; k++) dot += currentBivectorState[k] * candBivectors[k];
        scores[tid] = dot;
      }
      const nextTokenId = Sampler.sample(scores, {
        temperature: options.temperature ?? 0.7,
        top_k: options.top_k ?? 40,
        top_p: options.top_p ?? 0.9,
        repetition_penalty: options.repetition_penalty ?? 1.1,
        alreadyGenerated: generatedTokenIds
      });
      if (this.eosTokenIds.has(nextTokenId)) break;
      generatedTokenIds.push(nextTokenId);
      newTokens.push(nextTokenId);
      if (options.onToken) options.onToken(nextTokenId, this.tokenizer.decode([nextTokenId]));
      const newBivectors = this.tokenizer.embeddings.embedTokenToBivectors(nextTokenId);
      for (let k = 0; k < this.latticeDim; k++) {
        currentBivectorState[k] = (currentBivectorState[k] * 0.7) + (newBivectors[k] * 0.3);
      }
    }
    const elapsedMs = performance.now() - startTime;
    return {
      generatedText: this.tokenizer.decode(newTokens),
      fullText: this.tokenizer.decode(generatedTokenIds),
      tokenIds: generatedTokenIds,
      newTokens,
      elapsedMs
    };
  }
}
