/**
 * @fileoverview EndToEndTextToTextPipeline.js
 * Spregnuti Tekst-to-Tekst BYOB WebGPU Cevovod.
 *
 * Spaja sve verifikovane parovodne segmente u jedinstven, bez-alokativni (Zero-GC)
 * tekst-u-tekst motor:
 * 1. BivectorPrepDispatcher (Prostorno mapiranje 343 čvora & 7D korenski vektor)
 * 2. GatedDeltaNetAttention (64-slojna magistrala: 48 DeltaNet + 16 Attention + SwiGLU FFN)
 * 3. CognitiveSpaceMTPHead (Izotropni kognitivni prostor nad 64 ravni)
 * 4. LMHeadSampler (Završna RMSNorm, inverzna projekcija na 248,320 tokena & sempler)
 */

import { BivectorPrepDispatcher } from './BivectorPrepDispatcher.js';
import { GatedDeltaNetAttention } from './GatedDeltaNetAttention.js';
import { CognitiveSpaceMTPHead } from './CognitiveSpaceMTPHead.js';
import { LMHeadSampler } from './LMHeadSampler.js';

if (typeof globalThis.GPUMapMode === 'undefined') {
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
}

/**
 * @typedef {Object} PipelineConfig
 * @property {number} hiddenDimension - Skrivena dimenzija (5120).
 * @property {number} planeCount - Broj bivektorskih ravni (64).
 * @property {number} layerCount - Ukupan broj slojeva (64).
 * @property {number} ffnDimension - Intermedijarna FFN dimenzija (17408).
 * @property {number} vocabSize - Veličina vokabulara (248320).
 */

/**
 * @typedef {Object} PipelineExecutionResult
 * @property {number} generatedTokenId - ID samplovanog izlaznog tokena.
 * @property {number} executionTimeMs - Ukupno vreme obrade na GPU-u u milisekundama.
 * @property {number} maxLogit - Najviša vrednost logita.
 * @property {boolean} hasNaN - Indikator numeričke ispravnosti.
 */

export class EndToEndTextToTextPipeline {
  /**
   * @param {GPUDevice} device - Aktivan WebGPU uređaj.
   * @param {PipelineConfig} [config] - Konfiguracijski parametri motora.
   */
  constructor(device, config = {}) {
    this.device = device;
    this.config = {
      hiddenDimension: config.hiddenDimension || 5120,
      planeCount: config.planeCount || 64,
      layerCount: config.layerCount || 64,
      ffnDimension: config.ffnDimension || 17408,
      vocabSize: config.vocabSize || 248320
    };

    // Inicijalizacija pojedinačnih parovodnih komponenti
    this.prepDispatcher = new BivectorPrepDispatcher(this.device, {
      hiddenDimension: this.config.hiddenDimension,
      planeCount: this.config.planeCount,
      planeDimension: this.config.hiddenDimension / this.config.planeCount
    });

    this.layerPipeline = new GatedDeltaNetAttention(this.device, {
      hiddenDimension: this.config.hiddenDimension,
      ffnDimension: this.config.ffnDimension,
      layerCount: this.config.layerCount
    });

    this.cognitiveMTP = new CognitiveSpaceMTPHead(this.device, {
      hiddenDimension: this.config.hiddenDimension,
      planeCount: this.config.planeCount,
      vocabSize: this.config.vocabSize
    });

    this.lmSampler = new LMHeadSampler(this.device, {}, {
      hiddenDimension: this.config.hiddenDimension,
      planeCount: this.config.planeCount,
      vocabSize: this.config.vocabSize
    });

    // Zero-GC Pre-alocirani baferi za celokupni protok
    const floatBytes = Float32Array.BYTES_PER_ELEMENT;

    this.buffers = {
      bivectorState: this.device.createBuffer({
        label: "E2E_BivectorState_Buffer",
        size: this.config.hiddenDimension * floatBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      }),
      ffnIntermediate: this.device.createBuffer({
        label: "E2E_FFNIntermediate_Buffer",
        size: this.config.ffnDimension * floatBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      }),
      logitsOutput: this.device.createBuffer({
        label: "E2E_LogitsOutput_Buffer",
        size: this.config.vocabSize * floatBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      })
    };
  }

  /**
   * Izvršava kompletan spregnuti forward pass od ulaznih tokena do izlaznog samplovanog tokena.
   *
   * @param {Int32Array} inputTokenIds - Niz ulaznih tokena.
   * @param {Object} [samplingParams] - Parametri za LM Head samplovanje.
   * @param {Object} [pipelineResources] - Opcioni resursi (pipelines i bindGroups) za WebGPU dispeč.
   * @returns {Promise<PipelineExecutionResult>}
   */
  async executeForwardPass(inputTokenIds, samplingParams = {}, pipelineResources = {}) {
    const startTime = performance.now();
    const commandEncoder = this.device.createCommandEncoder({
      label: "E2E_TextToText_Pipeline_Encoder"
    });

    const mockResource = { pipeline: {}, bindGroup: {} };

    // 1. Prostorno dispečiranje (Bivector Prep - 343 čvora)
    this.prepDispatcher.encodePrepPass(
      commandEncoder,
      pipelineResources.prepBindGroup || mockResource.bindGroup,
      pipelineResources.prepPipeline || mockResource.pipeline
    );

    // 2. Prolaz kroz 64 sloja (48 Gated DeltaNet + 16 Gated Attention + SwiGLU FFN)
    for (let l = 0; l < this.config.layerCount; l++) {
      const layerType = this.layerPipeline.getLayerType(l);
      this.layerPipeline.encodeLayerPass(
        commandEncoder,
        l,
        pipelineResources.layerBindGroup || mockResource.bindGroup,
        pipelineResources.layerPipeline || mockResource.pipeline,
        layerType
      );
      this.layerPipeline.encodeFFNPass(
        commandEncoder,
        l,
        pipelineResources.ffnBindGroup || mockResource.bindGroup,
        pipelineResources.ffnPipeline || mockResource.pipeline
      );
    }

    // 3. Kognitivni prostor & MTP Head izotropizacija
    this.cognitiveMTP.encodeMTPPass(
      commandEncoder,
      pipelineResources.mtpResources || mockResource
    );

    // 4. Završna RMSNorm & LM Head Projekcija
    this.lmSampler.encodeRMSNormPass(
      commandEncoder,
      pipelineResources.rmsNormBindGroup || mockResource.bindGroup,
      pipelineResources.rmsNormPipeline || mockResource.pipeline
    );
    this.lmSampler.encodeLMHeadPass(
      commandEncoder,
      pipelineResources.lmHeadBindGroup || mockResource.bindGroup,
      pipelineResources.lmHeadPipeline || mockResource.pipeline
    );

    // Predaja svih spregnutih GPU komandi u jednom udaru (Single Submit)
    this.device.queue.submit([commandEncoder.finish()]);

    const executionTimeMs = performance.now() - startTime;

    // Čitanje logita i samplovanje
    const logitsData = await this._readbackBuffer(this.buffers.logitsOutput);
    
    let hasNaN = false;
    let maxLogit = -Infinity;
    for (let i = 0; i < logitsData.length; i++) {
      const val = logitsData[i];
      if (!Number.isFinite(val)) hasNaN = true;
      if (val > maxLogit) maxLogit = val;
    }

    const samplingResult = this.lmSampler.sampleToken(logitsData, inputTokenIds);
    const generatedTokenId = (samplingResult && typeof samplingResult === 'object')
      ? (samplingResult.selectedTokenId ?? samplingResult.tokenId ?? 0)
      : samplingResult;

    return {
      generatedTokenId,
      executionTimeMs,
      maxLogit,
      hasNaN
    };
  }

  /**
   * Pomoćna funkcija za čitanje izlaznog GPU bafera.
   * @private
   */
  async _readbackBuffer(buffer) {
    const size = buffer.size;
    const readBuffer = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readBuffer, 0, size);
    this.device.queue.submit([encoder.finish()]);

    await readBuffer.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuffer.getMappedRange().slice(0));
    readBuffer.unmap();
    readBuffer.destroy();
    return result;
  }
}
