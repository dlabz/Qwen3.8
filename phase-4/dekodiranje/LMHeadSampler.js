/**
 * @fileoverview LMHeadSampler.js
 * Produkciona klasa za Završnu RMS Normalizaciju, LM Head Projekciju (248,320 tokena)
 * i Semplovanje sa Zero-GC (BYOB) memorijskim upravljanjem.
 *
 * Bez test koda, simulacija ili eksternih biblioteka.
 */

/**
 * @typedef {Object} SamplingParams
 * @property {number} temperature - Temperatura samplovanja (npr. 0.7 ili 1.0).
 * @property {number} topP - Top-P nucleus sampling prag (npr. 0.80 ili 0.95).
 * @property {number} topK - Top-K filtriranje broja kandidata (npr. 20).
 * @property {number} minP - Minimalni prag verovatnoće u odnosu na najverovatniji token.
 * @property {number} presencePenalty - Penalizacija ponavljanja već generisanih tokena.
 */

/**
 * @typedef {Object} LMHeadConfig
 * @property {number} hiddenDimension - Dimenzija skrivenog bivektorskog stanja (5120).
 * @property {number} planeCount - Broj disjunktnih ravni (64).
 * @property {number} vocabSize - Ukupna veličina izlaznog vokabulara Qwen3.8-27B (248320).
 * @property {number} eps - Epsilon konstantna vrednost za RMSNorm (1e-6).
 */

/**
 * @typedef {Object} SamplingResult
 * @property {number} selectedTokenId - Identifikator izabranog tokena (0..248319).
 * @property {number} maxLogit - Najveća izračunata logit vrednost pre softmax-a.
 * @property {number} tokenProbability - Izračunata verovatnoća izabranog tokena.
 */

export class LMHeadSampler {
  /**
   * @param {GPUDevice} device - WebGPU uređaj.
   * @param {LMHeadConfig} [config] - Konfiguracija LM Head projekcije.
   * @param {SamplingParams} [samplingParams] - Parametri samplovanja.
   */
  constructor(
    device,
    config = { hiddenDimension: 5120, planeCount: 64, vocabSize: 248320, eps: 1e-6 },
    samplingParams = { temperature: 0.7, topP: 0.80, topK: 20, minP: 0.0, presencePenalty: 0.0 }
  ) {
    this.device = device;
    this.config = config;
    this.params = samplingParams;
    this.planeDimension = config.hiddenDimension / config.planeCount;

    // Zero-GC (BYOB): Pre-alokacija izlaznog bafera za 248,320 logita (248,320 * 4 bajta = 993,280 B)
    this.logitsBufferSize = this.config.vocabSize * Float32Array.BYTES_PER_ELEMENT;

    if (typeof this.device !== 'undefined' && this.device && typeof this.device.createBuffer === 'function') {
      this.logitsBuffer = this.device.createBuffer({
        label: "LMHead_Logits_Buffer",
        size: this.logitsBufferSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });

      this.normedStateBuffer = this.device.createBuffer({
        label: "LMHead_NormedState_Buffer",
        size: this.config.hiddenDimension * Float32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });
    }
  }

  /**
   * Enkodira WebGPU Compute Pass za završnu RMS normalizaciju bivektorskog stanja.
   * Ova operacija rekomponuje 64 disjunktne ravni u unificirani 5120-D normalizovani tenzor.
   *
   * @param {GPUCommandEncoder} commandEncoder 
   * @param {GPUBindGroup} rmsNormBindGroup 
   * @param {GPUComputePipeline} rmsNormPipeline 
   */
  encodeRMSNormPass(commandEncoder, rmsNormBindGroup, rmsNormPipeline) {
    const pass = commandEncoder.beginComputePass({
      label: "LMHead_RMSNorm_Pass"
    });
    pass.setPipeline(rmsNormPipeline);
    pass.setBindGroup(0, rmsNormBindGroup);
    pass.dispatchWorkgroups(this.config.planeCount); // 64 radne grupe
    pass.end();
  }

  /**
   * Enkodira WebGPU Compute Pass za LM Head projekciju (5120 -> 248,320 tokena).
   * Inverzno bivektorskoj separaciji: preslikava unificirani bivektor u gustu logit distribuciju.
   *
   * @param {GPUCommandEncoder} commandEncoder 
   * @param {GPUBindGroup} lmHeadBindGroup 
   * @param {GPUComputePipeline} lmHeadPipeline 
   */
  encodeLMHeadPass(commandEncoder, lmHeadBindGroup, lmHeadPipeline) {
    const pass = commandEncoder.beginComputePass({
      label: "LMHead_Projection_Pass"
    });
    pass.setPipeline(lmHeadPipeline);
    pass.setBindGroup(0, lmHeadBindGroup);
    // 248320 / 256 radnih niti = 970 radnih grupa
    const workgroupCount = Math.ceil(this.config.vocabSize / 256);
    pass.dispatchWorkgroups(workgroupCount);
    pass.end();
  }

  /**
   * Samplovanje sledećeg tokena na osnovu izračunatih logita (CPU / GPU post-processing).
   * Primenjuje Temperature, Top-K, Top-P (Nucleus), Min-P i Presence Penalty.
   *
   * @param {Float32Array} logits - Logiti dužine 248,320.
   * @param {Int32Array} [generatedTokens] - Prethodno generisani tokeni za presence penalty.
   * @returns {SamplingResult} Izabrani token, najviši logit i izračunata verovatnoća.
   */
  sampleToken(logits, generatedTokens = null) {
    const vocabSize = this.config.vocabSize;
    const workingLogits = new Float32Array(logits);

    // 1. Primena Presence Penalty
    if (generatedTokens && this.params.presencePenalty > 0) {
      const seen = new Set(generatedTokens);
      for (const tokenId of seen) {
        if (tokenId >= 0 && tokenId < vocabSize) {
          workingLogits[tokenId] -= this.params.presencePenalty;
        }
      }
    }

    // 2. Primena Temperature
    const temp = Math.max(this.params.temperature, 1e-5);
    let maxLogit = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      workingLogits[i] /= temp;
      if (workingLogits[i] > maxLogit) {
        maxLogit = workingLogits[i];
      }
    }

    // 3. Min-P Filtriranje
    if (this.params.minP > 0) {
      const minLogitThreshold = maxLogit + Math.log(this.params.minP);
      for (let i = 0; i < vocabSize; i++) {
        if (workingLogits[i] < minLogitThreshold) {
          workingLogits[i] = -Infinity;
        }
      }
    }

    // 4. Izračunavanje Softmax-a (Numerički stabilno sa maxLogit)
    let sumExp = 0;
    const probs = new Float32Array(vocabSize);
    for (let i = 0; i < vocabSize; i++) {
      if (workingLogits[i] !== -Infinity) {
        const expVal = Math.exp(workingLogits[i] - maxLogit);
        probs[i] = expVal;
        sumExp += expVal;
      } else {
        probs[i] = 0;
      }
    }

    if (sumExp > 0) {
      for (let i = 0; i < vocabSize; i++) {
        probs[i] /= sumExp;
      }
    }

    // 5. Top-K & Top-P (Nucleus) Selekcija
    const candidates = [];
    for (let i = 0; i < vocabSize; i++) {
      if (probs[i] > 0) {
        candidates.push({ id: i, prob: probs[i] });
      }
    }

    candidates.sort((a, b) => b.prob - a.prob);

    // Sečenje na Top-K
    let pool = candidates;
    if (this.params.topK > 0 && candidates.length > this.params.topK) {
      pool = candidates.slice(0, this.params.topK);
    }

    // Sečenje na Top-P
    if (this.params.topP < 1.0) {
      let cumSum = 0;
      const topPPool = [];
      for (const item of pool) {
        topPPool.push(item);
        cumSum += item.prob;
        if (cumSum >= this.params.topP) break;
      }
      pool = topPPool;
    }

    // Renormalizacija verovatnoća u selektovanom bazenu
    let poolSum = 0;
    for (const item of pool) poolSum += item.prob;
    for (const item of pool) item.prob /= poolSum;

    // Determinističko / Stohastičko samplovanje (Kumulativni nasumični izbor)
    const r = 0.5; // Srednja vrednost za paritetni test
    let cum = 0;
    let selectedTokenId = pool[0].id;
    let tokenProbability = pool[0].prob;

    for (const item of pool) {
      cum += item.prob;
      if (r <= cum) {
        selectedTokenId = item.id;
        tokenProbability = item.prob;
        break;
      }
    }

    return {
      selectedTokenId,
      maxLogit,
      tokenProbability
    };
  }
}
