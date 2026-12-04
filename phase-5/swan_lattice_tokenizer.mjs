/**
 * SWAN Lattice Tokenizer & Bitflip Embedding/LM-Head Engine
 *
 * - encode/decode: real Byte-Level BPE via SwanBPETokenizer (parity with HF tokenizer.json)
 * - embed / LM head: bitflip lattice projections (fast) OR dense BMP lookup when weights loaded
 *
 * Pure ES Module / Vanilla JS - Zero Dependencies
 */

import { Tensor } from './swan_transformers_webgpu.mjs';
import { SwanBPETokenizer } from './swan_bpe_tokenizer.mjs';

const GOLDEN_MASK = 0x9e3779b9;
const SILVER_MASK = 0x667f3bcd;
const BIT_FLIP_SIGN = 0x80000000;

export class SwanLatticeEmbeddings {
  constructor(vocabSize = 248320, latticeDim = 64, denseWeights = null, denseDim = 0) {
    this.vocabSize = vocabSize;
    this.latticeDim = latticeDim;
    this.denseWeights = denseWeights;
    this.denseDim = denseDim;
  }

  embedTokenToBivectors(tokenId) {
    const K = this.latticeDim;
    if (this.denseWeights && this.denseDim > 0) {
      const rowOff = (tokenId % this.vocabSize) * this.denseDim;
      const out = new Float32Array(K);
      const take = Math.min(K, this.denseDim);
      let sumSq = 0;
      for (let k = 0; k < take; k++) {
        out[k] = this.denseWeights[rowOff + k] || 0;
        sumSq += out[k] * out[k];
      }
      const inv = 1.0 / Math.sqrt(sumSq || 1.0);
      for (let k = 0; k < K; k++) out[k] *= inv;
      return out;
    }
    const out = new Float32Array(K);
    const u32 = new Uint32Array(out.buffer);
    const baseSeed = (tokenId ^ GOLDEN_MASK) >>> 0;
    let sumSq = 0.0;
    for (let k = 0; k < K; k++) {
      const stepSeed = Math.imul(baseSeed ^ ((k + 1) * SILVER_MASK), 0x45d9f3b) >>> 0;
      out[k] = ((stepSeed & 0x007fffff) / 0x007fffff) * 2.0 - 1.0;
      if ((stepSeed & 1) === 1) u32[k] ^= BIT_FLIP_SIGN;
      sumSq += out[k] * out[k];
    }
    const invNorm = 1.0 / Math.sqrt(sumSq || 1.0);
    for (let k = 0; k < K; k++) out[k] *= invNorm;
    return out;
  }

  embedBatch(tokenIds) {
    const seqLen = tokenIds.length;
    const K = this.latticeDim;
    const batchData = new Float32Array(seqLen * K);
    for (let i = 0; i < seqLen; i++) batchData.set(this.embedTokenToBivectors(tokenIds[i]), i * K);
    return new Tensor('float32', batchData, [seqLen, K]);
  }
}

export class SwanLatticeLMHead {
  constructor(vocabSize = 248320, latticeDim = 64, mtpDraftSize = 40960, denseWeights = null, denseDim = 0) {
    this.vocabSize = vocabSize;
    this.latticeDim = latticeDim;
    this.mtpDraftSize = mtpDraftSize;
    this.embeddings = new SwanLatticeEmbeddings(vocabSize, latticeDim, denseWeights, denseDim);
  }

  predictNextToken(bivectorState, candidateWindow) {
    const K = this.latticeDim;
    let bestTokenId = 0;
    let maxSimilarity = -Infinity;
    const window = candidateWindow || Math.min(this.vocabSize, this.mtpDraftSize);
    for (let tokenId = 0; tokenId < window; tokenId++) {
      const tokenBivectors = this.embeddings.embedTokenToBivectors(tokenId);
      let dot = 0.0;
      for (let k = 0; k < K; k++) dot += bivectorState[k] * tokenBivectors[k];
      if (dot > maxSimilarity) {
        maxSimilarity = dot;
        bestTokenId = tokenId;
      }
    }
    return bestTokenId;
  }
}

export class SwanLatticeTokenizer {
  constructor(modelPath = 'Qwen/Qwen3.8-27B', options = {}) {
    this.modelPath = modelPath;
    this.latticeDim = options.latticeDim || 64;
    this.vocabSize = options.vocabSize || 248320;
    this.mtpDraftSize = options.mtpDraftSize || 40960;
    this.embeddings = new SwanLatticeEmbeddings(this.vocabSize, this.latticeDim);
    this.lmHead = new SwanLatticeLMHead(this.vocabSize, this.latticeDim, this.mtpDraftSize);
    this.bpe = new SwanBPETokenizer({ modelPath, vocabSize: this.vocabSize });
    this._bpeReady = false;
    this.eosTokenId = 248046;
    this.padTokenId = 248044;
  }

  static async from_pretrained(modelPath, options = {}) {
    const tok = new SwanLatticeTokenizer(modelPath, options);
    await tok.initBPE(options.tokenizerJsonPath);
    return tok;
  }

  async initBPE(tokenizerJsonPath) {
    this._bpeReady = await this.bpe.load(tokenizerJsonPath || './model/tokenizer.json');
    if (this._bpeReady) {
      this.vocabSize = this.bpe.vocabSize;
      this.eosTokenId = this.bpe.eosTokenId;
      this.padTokenId = this.bpe.padTokenId;
    }
    return this._bpeReady;
  }

  setDenseEmbeddings(float32Weights, denseDim) {
    this.embeddings = new SwanLatticeEmbeddings(this.vocabSize, this.latticeDim, float32Weights, denseDim);
    this.lmHead = new SwanLatticeLMHead(this.vocabSize, this.latticeDim, this.mtpDraftSize, float32Weights, denseDim);
  }

  encode(text) {
    if (this._bpeReady || this.bpe.loaded) return this.bpe.encode(text);
    const bytes = new TextEncoder().encode(text);
    return new Tensor('int32', new Int32Array(bytes), [1, bytes.length]);
  }

  decode(tokenIds, options) {
    if (this._bpeReady || this.bpe.loaded) return this.bpe.decode(tokenIds, options);
    const arr = tokenIds instanceof Tensor ? tokenIds.data : tokenIds;
    return new TextDecoder().decode(new Uint8Array(Array.from(arr).map((x) => x & 0xff)));
  }

  apply_chat_template(messages, options = {}) {
    if (this._bpeReady || this.bpe.loaded) return this.bpe.apply_chat_template(messages, options);
    let formatted = '';
    for (const msg of messages) formatted += `<|im_start|>${msg.role}\n${msg.content}<|im_end|>\n`;
    return options.tokenize ? this.encode(formatted) : formatted;
  }

  loadVocab() {}
  async loadVocabFromFile() { return this.initBPE(); }
}
