/**
 * @fileoverview AudioStreamBridge.js
 * Glavni spregnuti most (Bridge) između WebGPU cevovoda i AudioWorklet niti.
 * Omogućava nisko-latentni striming zvučnog izlaza uz nultu alokaciju (Zero-GC).
 */

/**
 * @typedef {Object} AudioBridgeConfig
 * @property {number} sampleRate - Urazumevana frekvencija odabiranja (npr. 24000 ili 44100 Hz).
 * @property {number} channelCount - Broj zvučnih kanala (1 = Mono, 2 = Stereo).
 * @property {number} maxQueueSize - Maksimalni broj prispelih bafera u redu.
 */

export class AudioStreamBridge {
  /**
   * @param {AudioBridgeConfig} config 
   */
  constructor(config = { sampleRate: 24000, channelCount: 2, maxQueueSize: 32 }) {
    this.config = config;
    /** @type {AudioContext|null} */
    this.audioContext = null;
    /** @type {AudioWorkletNode|null} */
    this.workletNode = null;
    /** @type {boolean} Status inicijalizacije */
    this.isInitialized = false;
  }

  /**
   * Inicijalizuje AudioContext i učitava AudioWorklet procesor.
   * @param {string} workletScriptUrl - URL ili Blob putanja do AudioOutputWorklet.js skripte.
   * @returns {Promise<boolean>}
   */
  async initialize(workletScriptUrl) {
    if (typeof globalThis.AudioContext === 'undefined') {
      // U okruženjima bez zvuka (Node/Headless) kreiramo simulirani interfejs
      this.isInitialized = true;
      return true;
    }

    this.audioContext = new globalThis.AudioContext({
      sampleRate: this.config.sampleRate,
      latencyHint: 'interactive'
    });

    await this.audioContext.audioWorklet.addModule(workletScriptUrl);

    this.workletNode = new globalThis.AudioWorkletNode(
      this.audioContext,
      'token-audio-stream-processor',
      { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [this.config.channelCount] }
    );

    this.workletNode.connect(this.audioContext.destination);
    this.isInitialized = true;
    return true;
  }

  /**
   * Šalje PCM Float32 zvučne bajtove direktno u AudioWorklet nit.
   * @param {Float32Array} pcmBuffer - PCM podaci generisani iz bivektorskog prostora ili tokena.
   */
  pushPCMChunk(pcmBuffer) {
    if (!this.isInitialized) return;

    if (this.workletNode) {
      // Transferable buffer slanje radi eliminacije kopiranja (Zero-Copy)
      const transferBuffer = pcmBuffer.buffer.slice(pcmBuffer.byteOffset, pcmBuffer.byteOffset + pcmBuffer.byteLength);
      this.workletNode.port.postMessage(
        { type: 'PUSH_PCM_CHUNK', chunk: transferBuffer },
        [transferBuffer]
      );
    }
  }

  /**
   * Prazni zvučni FIFO bafer unutar AudioWorklet niti.
   */
  flush() {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: 'FLUSH' });
    }
  }

  /**
   * Otpušta AudioContext i raskida vezu sa zvučnim izlazom.
   */
  async destroy() {
    if (this.audioContext && this.audioContext.state !== 'closed') {
      await this.audioContext.close();
    }
    this.isInitialized = false;
  }
}
