/**
 * @file GatedDeltaNetAttention.js
 * @description Produkciona klasa za 64-slojni WebGPU cevovod sa Gated DeltaNet, Gated Attention i SwiGLU FFN mehanizmima.
 * Bez test-logike, simulacija ili spoljnih zavisnosti (Zero-GC, BYOB-ready).
 */

/**
 * @typedef {Object} LayerConfig
 * @property {number} hiddenDimension - Skrivena dimenzija modela (5120).
 * @property {number} ffnIntermediateDimension - Intermedijarna dimenzija SwiGLU FFN sloja (17408).
 * @property {number} totalLayers - Ukupan broj slojeva (64).
 * @property {number} blockCount - Broj strukturnih blokova (16).
 * @property {number} deltanetPerBlock - Broj Gated DeltaNet slojeva po bloku (3).
 * @property {number} attentionPerBlock - Broj Gated Attention slojeva po bloku (1).
 */

/**
 * @typedef {Object} LayerResources
 * @property {GPUBuffer} inputBuffer - Storage bafer ulaznog stanja [5120 x float32].
 * @property {GPUBuffer} outputBuffer - Storage bafer izlaznog stanja [5120 x float32].
 * @property {GPUBuffer} ffnIntermediateBuffer - Bafer za FFN među-prostor [17408 x float32].
 * @property {GPUBindGroup} bindGroup - Bind grupa sa težinama sloja.
 */

export class GatedDeltaNetAttention {
  /**
   * @param {GPUDevice} device - Aktivan WebGPU uređaj.
   * @param {LayerConfig} [config] - Arhitekturna konfiguracija slojeva.
   */
  constructor(device, config = {
    hiddenDimension: 5120,
    ffnIntermediateDimension: 17408,
    totalLayers: 64,
    blockCount: 16,
    deltanetPerBlock: 3,
    attentionPerBlock: 1
  }) {
    this.device = device;
    this.config = config;

    // Alokacija višekratno upotrebljivog FFN među-bafera radi Zero-GC rada
    this.ffnIntermediateBuffer = this.device.createBuffer({
      label: "FFN_Intermediate_Buffer_17408",
      size: this.config.ffnIntermediateDimension * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
  }

  /**
   * Proverava tip sloja za dati indeks (0-63).
   * Svaka 4 sloja (strukturni blok): 0,1,2 su Gated DeltaNet, a 3 je Gated Attention.
   * 
   * @param {number} layerIndex - Indeks sloja od 0 do 63.
   * @returns {'DELTANET' | 'ATTENTION'} Tip sloja.
   */
  getLayerType(layerIndex) {
    const positionInBlock = layerIndex % 4;
    return positionInBlock < 3 ? 'DELTANET' : 'ATTENTION';
  }

  /**
   * Enkodira WebGPU Compute Pass za Gated DeltaNet ili Gated Attention sloj.
   * 
   * @param {GPUCommandEncoder} commandEncoder - Aktivan komandni enkoder.
   * @param {number} layerIndex - Indeks trenutnog sloja (0-63).
   * @param {GPUBindGroup} bindGroup - Povezane težine i baferi sloja.
   * @param {GPUComputePipeline} pipeline - Kompajlirani WGSL cevovod.
   */
  encodeLayerPass(commandEncoder, layerIndex, bindGroup, pipeline) {
    const layerType = this.getLayerType(layerIndex);
    const passLabel = `Layer_${String(layerIndex).padStart(2, '0')}_${layerType}`;

    const computePass = commandEncoder.beginComputePass({
      label: passLabel
    });

    computePass.setPipeline(pipeline);
    computePass.setBindGroup(0, bindGroup);
    
    // Dispečiramo 64 radne grupe za 64 bivektorske ravni (64 x 80 = 5120)
    computePass.dispatchWorkgroups(64);
    computePass.end();
  }

  /**
   * Enkodira WebGPU Compute Pass za SwiGLU FFN (Feed-Forward Network) sa dimenzijom 17,408.
   * 
   * @param {GPUCommandEncoder} commandEncoder - Aktivan komandni enkoder.
   * @param {number} layerIndex - Indeks sloja.
   * @param {GPUBindGroup} ffnBindGroup - Bind grupa za FFN težine (Gate, Up, Down).
   * @param {GPUComputePipeline} ffnPipeline - Kompajlirani WGSL FFN cevovod.
   */
  encodeFFNPass(commandEncoder, layerIndex, ffnBindGroup, ffnPipeline) {
    const computePass = commandEncoder.beginComputePass({
      label: `Layer_${String(layerIndex).padStart(2, '0')}_SwiGLU_FFN`
    });

    computePass.setPipeline(ffnPipeline);
    computePass.setBindGroup(0, ffnBindGroup);

    // Dispečiramo 136 radnih grupa (136 x 128 = 17408 radnih niti za FFN)
    computePass.dispatchWorkgroups(136);
    computePass.end();
  }
}
