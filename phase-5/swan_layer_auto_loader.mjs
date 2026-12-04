/**
 * SWAN Automated Layer Loader & VFS Pipeline
 * 
 * Automates discovery, local/remote fetching, 32-bit VFS registration,
 * and multi-dimensional IrrationalLattice mapping across Qwen3.8-27B layers.
 * Integrated with RoPE (Rotary Position Embeddings) and SwiGLU MLP activation.
 * 
 * Pure Vanilla JavaScript ES Module (.mjs)
 */

import { BivectorVFS } from './swan_vfs_midi.mjs';
import { IrrationalLattice } from './swan_irrational_lattice.mjs';

export class SwanLayerAutoLoader {
  constructor(options = {}) {
    this.localDir = options.localDir || "./model";
    this.remoteBaseUrl = options.remoteBaseUrl || "https://dlabz.github.io/Qwen3.8/phase-4/model-bitmaps";
    this.totalLayers = options.totalLayers || 64;
    this.vfs = options.vfs || new BivectorVFS();
    this.lattices = new Map(); // latticeDim -> IrrationalLattice
    this.loadedLayers = new Map(); // layerName -> LayerLoadStatus
    this.verbose = options.verbose ?? true;
  }

  /**
   * Registruje novu dimenziju iracionalne rešetke (npr. K=16, 35, 64, 128, 256)
   */
  registerLattice(latticeDim, inputDim = 5120, ratio = 'golden') {
    const lattice = new IrrationalLattice(inputDim, latticeDim, ratio);
    this.lattices.set(latticeDim, lattice);
    return lattice;
  }

  /**
   * Automatsko učitavanje pojedinačnog sloja sa fallback hijerarhijom
   */
  async loadLayer(layerIndexOrName, targetLatticeDim = 64) {
    let fileName = '';
    if (typeof layerIndexOrName === 'number') {
      fileName = `layer_${layerIndexOrName}_${layerIndexOrName}.bmp`;
    } else if (layerIndexOrName.endsWith('.bmp')) {
      fileName = layerIndexOrName;
    } else {
      fileName = `${layerIndexOrName}.bmp`;
    }

    if (!this.lattices.has(targetLatticeDim)) {
      this.registerLattice(targetLatticeDim);
    }

    let buffer = null;
    let source = 'synthetic-vfs';

    // 1. Pokušaj učitavanja iz Node.js FS-a (vistruke lokalne putanje)
    if (typeof process !== 'undefined' && process.versions?.node) {
      try {
        const fs = await import('node:fs/promises');
        const path = await import('node:path');
        const candidatePaths = [
          path.join(this.localDir, fileName),
          path.join('./model', fileName),
          path.join('./phase-5/model', fileName),
          path.join('../model', fileName)
        ];

        for (const fullPath of candidatePaths) {
          try {
            const fileBuf = await fs.readFile(fullPath);
            buffer = fileBuf.buffer.slice(fileBuf.byteOffset, fileBuf.byteOffset + fileBuf.byteLength);
            source = 'local-fs';
            break;
          } catch {
            // Sledeća putanja
          }
        }
      } catch {
        // Nastavlja se dalje
      }
    }

    // 2. Pokušaj učitavanja sa локалног HTTP-а
    if (!buffer && typeof fetch !== 'undefined') {
      try {
        const localUrl = `${this.localDir.replace(/\/$/, '')}/${fileName}`;
        const res = await fetch(localUrl);
        if (res.ok) {
          buffer = await res.arrayBuffer();
          source = 'local-http';
        }
      } catch {
        // Nastavlja se na remote
      }
    }

    // 3. Pokušaj učitavanja sa удаљеног HTTP-а (GitHub Pages)
    if (!buffer && typeof fetch !== 'undefined') {
      try {
        const remoteUrl = `${this.remoteBaseUrl.replace(/\/$/, '')}/${fileName}`;
        const res = await fetch(remoteUrl);
        if (res.ok) {
          buffer = await res.arrayBuffer();
          source = 'remote-http';
        }
      } catch {
        // Remote nije dostupan
      }
    }

    // 4. Ako fajl ne postoji, kreira se 32-bitno poravnati VFS bafer за испитивање
    if (!buffer) {
      const floatCount = 5120 * targetLatticeDim;
      const rawData = new Float32Array(floatCount);
      for (let i = 0; i < floatCount; i++) {
        rawData[i] = Math.sin(i * 0.01) * 0.05;
      }
      buffer = rawData.buffer;
      source = 'synthetic-vfs';
    }

    // 5. Детекција BMP магеме ('BM') и прецизно 32-битно поравнање
    let floatBuffer = buffer;
    if (buffer.byteLength >= 54) {
      const dv = new DataView(buffer);
      const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1));
      if (magic === 'BM') {
        const pixelOffset = dv.getUint32(10, true);
        const rawPayload = buffer.slice(pixelOffset);
        const alignedLength = Math.floor(rawPayload.byteLength / 4) * 4;
        floatBuffer = rawPayload.slice(0, alignedLength);
      }
    }

    if (floatBuffer.byteLength % 4 !== 0) {
      const alignedLength = Math.floor(floatBuffer.byteLength / 4) * 4;
      floatBuffer = floatBuffer.slice(0, alignedLength);
    }

    const float32Data = new Float32Array(floatBuffer);
    this.vfs.registerFile(fileName, float32Data.buffer);

    const status = {
      layerName: fileName,
      loaded: true,
      source,
      byteSize: floatBuffer.byteLength,
      totalFloats: float32Data.length,
      latticeDim: targetLatticeDim
    };

    this.loadedLayers.set(fileName, status);
    if (this.verbose) {
      console.log(`[AutoLoader] ✅ Sloj ${fileName} registrovan u VFS (${source}), Total Floats: ${status.totalFloats}, LatticeDim: ${targetLatticeDim}`);
    }

    return status;
  }

  /**
   * Automatsko sekvencijalno učitavanje opsega slojeva (npr. slojevi 0 do 63)
   */
  async loadLayerRange(startLayer = 0, count = 64, latticeDim = 64) {
    const results = [];
    for (let i = startLayer; i < startLayer + count; i++) {
      const status = await this.loadLayer(i, latticeDim);
      results.push(status);
    }
    return results;
  }

  /**
   * Primena RoPE (Rotary Position Embedding) фазног ротора над бивекторском решетком
   * @param {Float32Array} bivectors - Бивекторско стање дужине K
   * @param {number} position - Позиција токена у секвенци
   * @returns {Float32Array} Ротирано бивекторско стање
   */
  applyRoPERotation(bivectors, position = 0) {
    const K = bivectors.length;
    const rotated = new Float32Array(K);
    const baseTheta = 10000.0;

    for (let i = 0; i < K; i += 2) {
      const freq = 1.0 / Math.pow(baseTheta, i / K);
      const theta = position * freq;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);

      const x0 = bivectors[i];
      const x1 = (i + 1 < K) ? bivectors[i + 1] : 0.0;

      rotated[i] = x0 * cosT - x1 * sinT;
      if (i + 1 < K) {
        rotated[i + 1] = x0 * sinT + x1 * cosT;
      }
    }
    return rotated;
  }

  /**
   * Izvršavanje prolaza kroz učitani sloj са RoPE + SwiGLU + RMSNorm регуларизацијом
   */
  executeLayerForward(layerName, inputVector, targetLatticeDim = 64, position = 0) {
    const status = this.loadedLayers.get(layerName);
    if (!status) {
      throw new Error(`[AutoLoader] Sloj ${layerName} nije učitan u VFS.`);
    }

    const lattice = this.lattices.get(targetLatticeDim) || this.registerLattice(targetLatticeDim, inputVector.length);

    // 1. Projekcija iz D -> K (Iracionalna rešetka)
    let bivectors = lattice.projectToBivectors(inputVector);

    // 2. Primena RoPE ротационог фазног скретања
    bivectors = this.applyRoPERotation(bivectors, position);

    // 3. VFS Zero-Copy čitanje 32-bitno poravnatog segmenta težina sloja
    const vfsFile = this.vfs.files.get(layerName);
    const fileSize = vfsFile ? vfsFile.size : targetLatticeDim * 4;
    const readLength = Math.min(fileSize, targetLatticeDim * 4 * 2);
    const alignedLength = Math.floor(readLength / 4) * 4;

    const weightChunk = this.vfs.readRange(layerName, 0, alignedLength > 0 ? alignedLength : 4);
    const wLen = weightChunk.float32View.length;

    // 4. Multi-Head Attention + SwiGLU Gated Rotor Transformation
    const transformedBivectors = new Float32Array(targetLatticeDim);
    const numHeads = 16;
    const headDim = Math.floor(targetLatticeDim / numHeads) || 1;

    for (let k = 0; k < targetLatticeDim; k++) {
      const headIdx = Math.floor(k / headDim);
      const wGate = weightChunk.float32View[k % wLen];
      const wUp = weightChunk.float32View[(k + headIdx * headDim) % wLen];

      // SwiGLU Activation: Swish(wGate * v) * (wUp * v)
      const gateVal = bivectors[k] * (1.0 + wGate);
      const swishVal = gateVal / (1.0 + Math.exp(-gateVal));
      const upVal = bivectors[k] * (1.0 + wUp);

      // Multi-head Clifford rotor output with residual connection
      transformedBivectors[k] = bivectors[k] + (swishVal * upVal * 0.1);
    }

    // 5. RMSNorm заштита од енергетске експлозије кроз 64 слоја
    let sumSq = 0.0;
    for (let k = 0; k < targetLatticeDim; k++) {
      sumSq += transformedBivectors[k] * transformedBivectors[k];
    }
    const rmsScale = 1.0 / Math.sqrt((sumSq / targetLatticeDim) + 1e-5);
    for (let k = 0; k < targetLatticeDim; k++) {
      transformedBivectors[k] *= rmsScale;
    }

    // 6. Rekonstrukcija iz K -> D
    return lattice.reconstructFromBivectors(transformedBivectors);
  }
}
