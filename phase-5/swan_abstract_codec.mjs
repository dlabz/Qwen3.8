/**
 * SWAN Language <-> Abstract Encoder-Decoder Pipeline
 * 
 * Maps natural language to compact abstract bivector lattice states (Encoder)
 * and reconstructs natural language back from abstract bivector states (Decoder),
 * utilizing 32-bit bitflip transformations and out-of-band BYOB stream transport.
 * 
 * Vanilla JS / ES Module (.mjs)
 */

import { SwanLatticeTokenizer, SwanLatticeEmbeddings, SwanLatticeLMHead } from './swan_lattice_tokenizer.mjs';
import { IrrationalLattice } from './swan_irrational_lattice.mjs';
import { SwanLayerAutoLoader } from './swan_layer_auto_loader.mjs';
import { BivectorVFS } from './swan_vfs_midi.mjs';

export class LanguageAbstractEncoder {
  /**
   * @param {Object} options
   * @param {number} options.latticeDim - Target abstract bivector dimension (K), e.g. 16, 35, 64, 128
   * @param {number} options.inputDim - Hidden vector dimension (D), default 5120
   * @param {SwanLayerAutoLoader} options.autoLoader - Layer loader instance
   */
  constructor(options = {}) {
    this.latticeDim = options.latticeDim || 64;
    this.inputDim = options.inputDim || 5120;
    this.tokenizer = new SwanLatticeTokenizer("Qwen/Qwen3.8-27B", { latticeDim: this.latticeDim });
    this.embeddings = new SwanLatticeEmbeddings(248320, this.latticeDim);
    this.lattice = new IrrationalLattice(this.inputDim, this.latticeDim, 'golden');
    this.autoLoader = options.autoLoader || new SwanLayerAutoLoader({ verbose: false });
    this.vfs = this.autoLoader.vfs || new BivectorVFS();
  }

  /**
   * Encodes natural language text into a compact abstract bivector state packet
   * @param {string} text - Input text query
   * @param {number} numLayers - Number of lattice layers to transform through
   * @returns {Object} Abstract State Packet { fileName, tokens, bivectorState, latticeDim, byteBuffer }
   */
  async encodeToAbstractState(text, numLayers = 4) {
    // 1. Tokenize text to Token IDs
    const tokenTensor = this.tokenizer.encode(text);
    const tokenIds = tokenTensor.tolist();

    // 2. Project Token IDs directly to K-dimensional bivector representation using bitflips
    const tokenBivectors = new Float32Array(this.latticeDim);
    for (let i = 0; i < tokenIds.length; i++) {
      const emb = this.embeddings.embedTokenToBivectors(tokenIds[i]);
      for (let k = 0; k < this.latticeDim; k++) {
        tokenBivectors[k] += emb[k];
      }
    }
    // Normalize averaged sequence bivector
    const invNorm = 1.0 / (Math.sqrt(tokenIds.length) || 1.0);
    for (let k = 0; k < this.latticeDim; k++) {
      tokenBivectors[k] *= invNorm;
    }

    // 3. Transform state through layer lattices using 32-bit bitflip operations
    let currentState = new Float32Array(tokenBivectors);

    for (let l = 0; l < numLayers; l++) {
      const layerName = `layer_${l}_${l}.bmp`;
      
      // Ensure layer is loaded into 32-bit aligned VFS
      if (!this.autoLoader.loadedLayers.has(layerName)) {
        await this.autoLoader.loadLayer(l, this.latticeDim);
      }

      // Reconstruct to D, apply layer transformation, project back to K
      const reconstructedD = this.lattice.reconstructFromBivectors(currentState);
      const transformedD = this.autoLoader.executeLayerForward(layerName, reconstructedD, this.latticeDim);
      currentState = this.lattice.projectToBivectors(transformedD);
    }

    // 4. Register abstract bivector state in VFS with 32-bit alignment
    const stateFileName = `abstract_state_${Date.now()}.bin`;
    this.vfs.registerFile(stateFileName, currentState.buffer);

    return {
      fileName: stateFileName,
      tokens: tokenIds,
      bivectorState: currentState,
      latticeDim: this.latticeDim,
      byteBuffer: currentState.buffer
    };
  }
}

export class AbstractLanguageDecoder {
  /**
   * @param {Object} options
   * @param {number} options.latticeDim - Target abstract bivector dimension (K)
   * @param {number} options.inputDim - Hidden vector dimension (D)
   * @param {SwanLayerAutoLoader} options.autoLoader - Layer loader instance
   */
  constructor(options = {}) {
    this.latticeDim = options.latticeDim || 64;
    this.inputDim = options.inputDim || 5120;
    this.tokenizer = new SwanLatticeTokenizer("Qwen/Qwen3.8-27B", { latticeDim: this.latticeDim });
    this.lmHead = new SwanLatticeLMHead(248320, this.latticeDim);
    this.lattice = new IrrationalLattice(this.inputDim, this.latticeDim, 'golden');
    this.autoLoader = options.autoLoader || new SwanLayerAutoLoader({ verbose: false });
  }

  /**
   * Decodes an abstract bivector state packet back into natural language tokens & text
   * @param {Object|Float32Array} abstractState - Abstract bivector state packet or Float32Array
   * @param {number} targetLength - Number of target tokens to decode
   * @returns {Object} Decoded result { tokenIds, decodedText }
   */
  async decodeFromAbstractState(abstractState, targetLength = 8) {
    const bivectorState = abstractState instanceof Float32Array 
      ? abstractState 
      : abstractState.bivectorState;

    const decodedTokenIds = [];
    const u32State = new Uint32Array(bivectorState.buffer);

    // Reverse lattice transformation and phase scoring
    let currentState = new Float32Array(bivectorState);

    for (let t = 0; t < targetLength; t++) {
      // 1. Predict token ID directly from abstract bivector state via phase similarity
      const predictedTokenId = this.lmHead.predictNextToken(currentState);
      decodedTokenIds.push(predictedTokenId);

      // 2. Evolve state via 32-bit bitflip shift for next token step
      const nextState = new Float32Array(currentState);
      const u32Next = new Uint32Array(nextState.buffer);
      const bitShift = (predictedTokenId + t) & 31;
      for (let k = 0; k < this.latticeDim; k++) {
        u32Next[k] ^= (1 << bitShift);
      }
      currentState = nextState;
    }

    const decodedText = this.tokenizer.decode(new Int32Array(decodedTokenIds));

    return {
      tokenIds: decodedTokenIds,
      decodedText
    };
  }
}

export class LanguageAbstractCodec {
  constructor(options = {}) {
    this.autoLoader = new SwanLayerAutoLoader({ verbose: false });
    this.encoder = new LanguageAbstractEncoder({ ...options, autoLoader: this.autoLoader });
    this.decoder = new AbstractLanguageDecoder({ ...options, autoLoader: this.autoLoader });
  }

  async encode(text, numLayers = 4) {
    return await this.encoder.encodeToAbstractState(text, numLayers);
  }

  async decode(abstractState, targetLength = 8) {
    return await this.decoder.decodeFromAbstractState(abstractState, targetLength);
  }
}
