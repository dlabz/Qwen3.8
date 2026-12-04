/**
 * SWAN Irrational Lattice Engine (Multi-Dimensional)
 * 
 * Maps high-dimensional state vectors (D) to/from configurable irrational lattice dimensions (K).
 * Uses irrational constants (Golden Ratio φ, Silver Ratio δ, Bronze Ratio) to generate non-periodic,
 * low-aliasing reduction grids across 32-bit aligned Float32 memory buffers.
 */

// Irrational Constants
export const IRRATIONAL_CONSTANTS = {
  GOLDEN: (1 + Math.sqrt(5)) / 2,      // φ ≈ 1.618033988749895
  SILVER: 1 + Math.sqrt(2),            // δ_S ≈ 2.414213562373095
  BRONZE: (3 + Math.sqrt(13)) / 2,     // δ_B ≈ 3.302775637731995
  EULER: Math.E,                       // e ≈ 2.718281828459045
  PI: Math.PI,                         // π ≈ 3.141592653589793
  SQRT2: Math.SQRT2                    // √2 ≈ 1.4142135623730951
};

export class IrrationalLattice {
  /**
   * @param {number} inputDim - Input vector dimension (D), e.g. 5120, 4096, 2048, 1024, 512
   * @param {number} latticeDim - Reduced bivector lattice dimension (K), e.g. 16, 35, 64, 128, 256
   * @param {string|number} ratio - Irrational generator ('golden', 'silver', 'bronze', 'pi', 'e') or custom number
   */
  constructor(inputDim = 5120, latticeDim = 35, ratio = 'golden') {
    if (inputDim <= 0 || latticeDim <= 0) {
      throw new Error(`[IrrationalLattice] Dimenzije moraju biti pozitivne: D=${inputDim}, K=${latticeDim}`);
    }

    this.inputDim = inputDim;
    this.latticeDim = latticeDim;
    this.ratioName = typeof ratio === 'string' ? ratio : 'custom';
    this.alpha = typeof ratio === 'string' 
      ? (IRRATIONAL_CONSTANTS[ratio.toUpperCase()] || IRRATIONAL_CONSTANTS.GOLDEN)
      : Number(ratio);

    this.stride = inputDim / latticeDim;
    
    // Generisanje 32-bitno poravnatih matrica projekcije i rekonstrukcije
    this.projectionMatrix = new Float32Array(this.latticeDim * this.inputDim);
    this.reconstructionMatrix = new Float32Array(this.inputDim * this.latticeDim);
    this.nodeFrequencies = new Float32Array(this.latticeDim);

    this._buildLatticeGrid();
  }

  /**
   * Generisanje ирационалне решетке и хомогених псеудо-ортогоналних чворова
   */
  _buildLatticeGrid() {
    const D = this.inputDim;
    const K = this.latticeDim;
    const alpha = this.alpha;

    for (let k = 0; k < K; k++) {
      // Ирационално фреквентно расејање преко модификоване Златне/Сребрне решетке
      const freq = Math.sin((k + 1) * alpha) * 0.5 + 0.5;
      this.nodeFrequencies[k] = freq;

      // Нормализациони фактор за одржавање енергије сигнала
      const normFactor = 1.0 / Math.sqrt(D / K);

      for (let d = 0; d < D; d++) {
        // Фазни угао решетке заснован на ирационалној константи
        const phase = (2 * Math.PI * ((d * alpha * (k + 1)) % 1.0));
        const projVal = Math.cos(phase) * normFactor;
        
        // Попуњавање projectionMatrix [K x D]
        this.projectionMatrix[k * D + d] = projVal;

        // Попуњавање reconstructionMatrix [D x K] (Транспонована псеудо-инверзна решетка)
        this.reconstructionMatrix[d * K + k] = projVal;
      }
    }
  }

  /**
   * Пројекција улазног вектора високе димензије D у бивекторску ирационалну решетку K
   * @param {Float32Array} inputVector - Вектор дужине D
   * @returns {Float32Array} Редуковани вектор дужине K
   */
  projectToBivectors(inputVector) {
    if (inputVector.length !== this.inputDim) {
      throw new Error(`[IrrationalLattice] Димензија улазног вектора (${inputVector.length}) се не поклапа са D=${this.inputDim}`);
    }

    const K = this.latticeDim;
    const D = this.inputDim;
    const output = new Float32Array(K);

    for (let k = 0; k < K; k++) {
      let sum = 0.0;
      const rowOffset = k * D;
      for (let d = 0; d < D; d++) {
        sum += this.projectionMatrix[rowOffset + d] * inputVector[d];
      }
      output[k] = sum;
    }

    return output;
  }

  /**
   * Реконструисање вектора високе димензије D из ирационалне бивекторске решетке K
   * @param {Float32Array} bivectorLattice - Вектор дужине K
   * @returns {Float32Array} Реконструисани вектор дужине D
   */
  reconstructFromBivectors(bivectorLattice) {
    if (bivectorLattice.length !== this.latticeDim) {
      throw new Error(`[IrrationalLattice] Димензија бивектора (${bivectorLattice.length}) се не поклапа са K=${this.latticeDim}`);
    }

    const D = this.inputDim;
    const K = this.latticeDim;
    const output = new Float32Array(D);

    for (let d = 0; d < D; d++) {
      let sum = 0.0;
      const rowOffset = d * K;
      for (let k = 0; k < K; k++) {
        sum += this.reconstructionMatrix[rowOffset + k] * bivectorLattice[k];
      }
      output[d] = sum;
    }

    return output;
  }

  /**
   * Креирање фабричке ирационалне решетке са унапред подешеним димензијама
   */
  static createPreset(presetName = 'QWEN_35') {
    switch (presetName.toUpperCase()) {
      case 'QWEN_35':
        return new IrrationalLattice(5120, 35, 'golden');
      case 'QWEN_64':
        return new IrrationalLattice(5120, 64, 'silver');
      case 'COMPACT_16':
        return new IrrationalLattice(2048, 16, 'bronze');
      case 'HIGH_RES_128':
        return new IrrationalLattice(5120, 128, 'golden');
      case 'ULTRA_256':
        return new IrrationalLattice(8192, 256, 'pi');
      default:
        throw new Error(`[IrrationalLattice] Непознат preset: ${presetName}`);
    }
  }
}
