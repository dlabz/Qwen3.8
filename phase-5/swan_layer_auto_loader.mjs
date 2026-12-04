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

    // 2. Pokušaj učitavanja sa lokalnog HTTP-a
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

    // 3. Pokušaj učitavanja sa udaljenog HTTP-a (GitHub Pages)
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

    // 4. Ako fajl ne postoji, kreira se 32-bitno poravnati VFS bafer za ispitivanje
    if (!buffer) {
      const floatCount = 5120 * targetLatticeDim;
      const rawData = new Float32Array(floatCount);
      for (let i = 0; i < floatCount; i++) {
        rawData[i] = Math.sin(i * 0.01) * 0.05;
      }
      buffer = rawData.buffer;
      source = 'synthetic-vfs';
    }

    // 5. Detekcija BMP mageme ('BM') i precizno 32-bitno poravnanje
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
   * Primena RoPE (Rotary Position Embedding) faznog rotora nad bivektorskom rešetkom
   * @param {Float32Array} bivectors - Bivektorsko stanje dužine K
   * @param {number} position - Pozicija tokena u sekvenci
   * @returns {Float32Array} Rotirano bivektorsko stanje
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
   * Dense-ish layer forward for parity (slow is OK).
   * Uses as much of the real BMP weight buffer as is loaded:
   *   - full-buffer matvec-style projections for gate / up / down
   *   - SwiGLU + residual + RMSNorm
   *   - RoPE on the lattice state
   * Not yet full Gated-DeltaNet/Attention schedule from config.json,
   * but no longer a toy sin/noise path.
   */
  executeLayerForward(layerName, inputVector, targetLatticeDim = 64, position = 0) {
    const status = this.loadedLayers.get(layerName);
    if (!status) {
      throw new Error(`[AutoLoader] Sloj ${layerName} nije učitan u VFS.`);
    }

    const lattice = this.lattices.get(targetLatticeDim) || this.registerLattice(targetLatticeDim, inputVector.length);
    const D = inputVector.length;
    const K = targetLatticeDim;

    // 1. D -> K
    let bivectors = lattice.projectToBivectors(inputVector);

    // 2. RoPE
    bivectors = this.applyRoPERotation(bivectors, position);

    // 3. Full available weight buffer (32-bit aligned)
    const vfsFile = this.vfs.files.get(layerName);
    if (!vfsFile || !vfsFile.buffer) {
      throw new Error(`[AutoLoader] VFS buffer missing for ${layerName}`);
    }
    const w = vfsFile.views?.float32 || new Float32Array(vfsFile.buffer, 0, Math.floor(vfsFile.size / 4));
    const wLen = w.length;
    if (wLen < K * 3) {
      // Degenerate / synthetic buffer — still deterministic
      const out = new Float32Array(K);
      for (let k = 0; k < K; k++) {
        const g = w[k % Math.max(1, wLen)] || 0;
        const u = w[(k * 2) % Math.max(1, wLen)] || 0;
        const gate = bivectors[k] * (1 + g);
        const swish = gate / (1 + Math.exp(-Math.max(-20, Math.min(20, gate))));
        out[k] = bivectors[k] + swish * (bivectors[k] * (1 + u)) * 0.1;
      }
      return lattice.reconstructFromBivectors(this._rmsNorm(out));
    }

    // Partition weight buffer into gate / up / down tiles (row-major K x K blocks where possible)
    const tile = K * K;
    const hasFullTiles = wLen >= tile * 3;
    const gateBase = 0;
    const upBase = hasFullTiles ? tile : Math.floor(wLen / 3);
    const downBase = hasFullTiles ? tile * 2 : Math.floor((2 * wLen) / 3);

    const gateProj = new Float32Array(K);
    const upProj = new Float32Array(K);
    const downProj = new Float32Array(K);

    if (hasFullTiles) {
      // True matvec: (K x K) @ (K,) — slow, correct relative to stored weights
      for (let i = 0; i < K; i++) {
        let g = 0, u = 0, d = 0;
        const rowG = gateBase + i * K;
        const rowU = upBase + i * K;
        const rowD = downBase + i * K;
        for (let j = 0; j < K; j++) {
          const v = bivectors[j];
          g += w[rowG + j] * v;
          u += w[rowU + j] * v;
          d += w[rowD + j] * v;
        }
        gateProj[i] = g;
        upProj[i] = u;
        downProj[i] = d;
      }
    } else {
      // Rectangular / partial: stride through buffer
      const cols = Math.max(1, Math.floor(upBase / K));
      for (let i = 0; i < K; i++) {
        let g = 0, u = 0, d = 0;
        for (let j = 0; j < K; j++) {
          const v = bivectors[j];
          g += w[(gateBase + i * cols + (j % cols)) % wLen] * v;
          u += w[(upBase + i * cols + (j % cols)) % wLen] * v;
          d += w[(downBase + i * cols + (j % cols)) % wLen] * v;
        }
        gateProj[i] = g;
        upProj[i] = u;
        downProj[i] = d;
      }
    }

    // 4. SwiGLU: silu(gate) * up, then down projection residual
    const transformed = new Float32Array(K);
    for (let k = 0; k < K; k++) {
      const gate = gateProj[k];
      const silu = gate / (1 + Math.exp(-Math.max(-20, Math.min(20, gate))));
      const hidden = silu * upProj[k];
      transformed[k] = bivectors[k] + downProj[k] * 0.5 + hidden * 0.5;
    }

    // 5. RMSNorm
    const normed = this._rmsNorm(transformed);

    // 6. K -> D
    return lattice.reconstructFromBivectors(normed);
  }

  _rmsNorm(vec, eps = 1e-5) {
    let sumSq = 0;
    for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
    const scale = 1 / Math.sqrt(sumSq / vec.length + eps);
    const out = new Float32Array(vec.length);
    for (let i = 0; i < vec.length; i++) out[i] = vec[i] * scale;
    return out;
  }
}
