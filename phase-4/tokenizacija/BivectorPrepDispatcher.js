/**
 * @fileoverview BivectorPrepDispatcher.js
 * Prostorni dispečer bivektora sa navigacijom kroz 343 čvora 7D rešetke,
 * normiranim korenskim vektorom, integrisanim strukturnim sidrima i separacijom
 * multimodalnih i jezičkih tokena.
 *
 * Čist produkcioni parovodni element (zero test code, zero dependencies).
 */

/**
 * @typedef {Object} BivectorPrepConfig
 * @property {number} hiddenDimension - Dimenzija skrivenog prostora (5120).
 * @property {number} planeCount - Broj disjunktnih ravni (64).
 * @property {number} planeDimension - Dimenzija po ravni (80).
 * @property {number} gridNodes - Ukupan broj čvorova 7D rešetke (343).
 * @property {number[]} rootVector - Normirani korenski vektor 7D prostora.
 */

export class BivectorPrepDispatcher {
  /**
   * Statistički normiran korenski vektor u 7D prostoru.
   * [sqrt(1), sqrt(2), sqrt(3), sqrt(4), sqrt(5), sqrt(6), sqrt(7)] / sqrt(28)
   * @type {Float32Array}
   */
  static ROOT_VECTOR_7D = new Float32Array([
    1.0 / Math.sqrt(28),          // sqrt(1)/sqrt(28) -> Text Anchor 1
    Math.sqrt(2) / Math.sqrt(28), // Iracionalan koren
    Math.sqrt(3) / Math.sqrt(28), // Iracionalan koren
    2.0 / Math.sqrt(28),          // sqrt(4)/sqrt(28) -> Multimodal Anchor 2
    Math.sqrt(5) / Math.sqrt(28), // Iracionalan koren
    Math.sqrt(6) / Math.sqrt(28), // Iracionalan koren
    Math.sqrt(7) / Math.sqrt(28)  // Iracionalan koren
  ]);

  /** Indeksi celobrojnih korena koji predstavljaju strukturna sidra */
  static ANCHOR_TEXT_INDEX = 0;       // sqrt(1) = 1.0 (Jezičko sidro - analogija E-F)
  static ANCHOR_MULTIMODAL_INDEX = 3;  // sqrt(4) = 2.0 (Multimodalno sidro - analogija H-C)

  /**
   * @param {GPUDevice} device - WebGPU uređaj.
   * @param {BivectorPrepConfig} [config] - Konfiguracija dispečera.
   */
  constructor(device, config) {
    this.device = device;
    this.config = config || {
      hiddenDimension: 5120,
      planeCount: 64,
      planeDimension: 80,
      gridNodes: 343,
      rootVector: Array.from(BivectorPrepDispatcher.ROOT_VECTOR_7D)
    };

    if (typeof globalThis.GPUBufferUsage !== 'undefined' && this.device) {
      // GPU Storage bafer za 343 čvora 7D rešetke (343 * 7 float-ova)
      this.gridNodesBuffer = this.device.createBuffer({
        size: 343 * 7 * Float32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      });

      // Storage bafer za dispečirana bivektorska stanja (5120 elementa)
      this.dispatchedBuffer = this.device.createBuffer({
        size: this.config.hiddenDimension * Float32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });
    }
  }

  /**
   * Generiše 343 čvora 7D prostorne rešetke mapirane preko normiranog korenskog vektora.
   * @returns {Float32Array} Ravni 343x7 niz koordinate rešetke.
   */
  static generate343GridNodes() {
    const nodes = new Float32Array(343 * 7);
    const root = BivectorPrepDispatcher.ROOT_VECTOR_7D;

    let idx = 0;
    for (let x = 0; x < 7; x++) {
      for (let y = 0; y < 7; y++) {
        for (let z = 0; z < 7; z++) {
          const offset = idx * 7;
          nodes[offset + 0] = root[0] * ((x - 3) / 3.0);
          nodes[offset + 1] = root[1] * ((y - 3) / 3.0);
          nodes[offset + 2] = root[2] * ((z - 3) / 3.0);
          nodes[offset + 3] = root[3] * (((x + y) % 7 - 3) / 3.0);
          nodes[offset + 4] = root[4] * (((y + z) % 7 - 3) / 3.0);
          nodes[offset + 5] = root[5] * (((z + x) % 7 - 3) / 3.0);
          nodes[offset + 6] = root[6] * (((x + y + z) % 7 - 3) / 3.0);
          idx++;
        }
      }
    }
    return nodes;
  }

  /**
   * Enkodira WebGPU Compute Pass za prostorno mapiranje i separaciju tokena.
   *
   * @param {GPUCommandEncoder} commandEncoder 
   * @param {GPUBindGroup} prepBindGroup 
   * @param {GPUComputePipeline} prepPipeline 
   */
  encodePrepPass(commandEncoder, prepBindGroup, prepPipeline) {
    const pass = commandEncoder.beginComputePass({
      label: "BivectorPrepDispatcher_Grid343_Pass"
    });

    pass.setPipeline(prepPipeline);
    pass.setBindGroup(0, prepBindGroup);
    pass.dispatchWorkgroups(this.config.planeCount); // 64 radne grupe za 64 ravni
    pass.end();
  }
}
