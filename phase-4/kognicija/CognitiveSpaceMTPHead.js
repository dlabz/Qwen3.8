/**
 * @file CognitiveSpaceMTPHead.js
 * @description Produkciona klasa za upravljanje kognitivnim prostorom i Multi-Token Prediction (MTP) glavama.
 * Obezbeđuje izotropnu reprezentaciju skrivenog stanja kroz 64 disjunktne bivektorske ravni.
 * 
 * Bez spoljnih zavisnosti, bez ugrađene test logike (Zero-Test-In-Prod).
 */

/**
 * @typedef {Object} CognitiveSpaceConfig
 * @property {number} hiddenDimension - Ukupna skrivena dimenzija kognitivnog prostora (podrazumevano: 5120).
 * @property {number} planeCount - Broj disjunktnih bivektorskih ravni (podrazumevano: 64).
 * @property {number} mtpHeads - Broj paralelnih MTP glava za prognozu (podrazumevano: 2).
 * @property {number} vocabSize - Veličina izlaznog vokabulara (podrazumevano: 248320).
 * @property {number} epsilon - Stabilizacioni faktor za RMS normalizaciju (podrazumevano: 1e-6).
 */

/**
 * @typedef {Object} MTPPassResources
 * @property {GPUComputePipeline} pipeline - WGSL kompjutski cevovod za MTP obradu.
 * @property {GPUBindGroup} bindGroup - Povezani WebGPU resursi (baferi stanja, težine, parametri).
 * @property {GPUBuffer} outputBuffer - Odredišni GPU bafer za izračunate logite/stanja.
 */

export class CognitiveSpaceMTPHead {
  /**
   * Kreira instancu kognitivnog prostora sa MTP glavama.
   * 
   * @param {GPUDevice} device - Aktivni WebGPU uređaj.
   * @param {CognitiveSpaceConfig} [config] - Konfiguracija kognitivnog prostora.
   */
  constructor(device, config = {}) {
    if (!device) {
      throw new Error("CognitiveSpaceMTPHeadInitializationError: GPUDevice je obavezan.");
    }

    this.device = device;
    this.config = {
      hiddenDimension: config.hiddenDimension ?? 5120,
      planeCount: config.planeCount ?? 64,
      mtpHeads: config.mtpHeads ?? 2,
      vocabSize: config.vocabSize ?? 248320,
      epsilon: config.epsilon ?? 1e-6
    };

    this.planeDimension = this.config.hiddenDimension / this.config.planeCount;
    if (this.planeDimension % 1 !== 0) {
      throw new Error(`InvalidConfigurationError: Skrivena dimenzija (${this.config.hiddenDimension}) mora biti deljiva sa brojem ravni (${this.config.planeCount}).`);
    }

    /** @type {GPUBuffer} Glavni GPU storage bafer za izotropno kognitivno stanje (5120 float32) */
    this.stateBuffer = this.device.createBuffer({
      label: "CognitiveSpace_StateBuffer",
      size: this.config.hiddenDimension * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
  }

  /**
   * Kodira WebGPU Compute Pass za izotropnu RMS normalizaciju i MTP projekciju.
   * 
   * @param {GPUCommandEncoder} commandEncoder - Aktivni komandni enkoder.
   * @param {MTPPassResources} resources - Resursi cevovoda i bind grupe.
   */
  encodeMTPPass(commandEncoder, resources) {
    if (!commandEncoder || !resources || !resources.pipeline || !resources.bindGroup) {
      throw new Error("InvalidPassResourcesError: Nedostaju obavezni resursi za MTP Compute Pass.");
    }

    const pass = commandEncoder.beginComputePass({
      label: "CognitiveSpace_MTP_ExecutionPass"
    });

    pass.setPipeline(resources.pipeline);
    pass.setBindGroup(0, resources.bindGroup);
    
    // Dispečiramo tačno 64 radne grupe — po jednu za svaku bivektorsku ravan
    pass.dispatchWorkgroups(this.config.planeCount);
    pass.end();
  }

  /**
   * Oslobađa GPU resurse alocirane u kognitivnom prostoru.
   */
  destroy() {
    if (this.stateBuffer) {
      this.stateBuffer.destroy();
    }
  }
}
