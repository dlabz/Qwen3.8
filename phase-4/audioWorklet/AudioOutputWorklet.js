/**
 * @fileoverview AudioOutputWorklet.js
 * Izolovani AudioWorkletProcessor koji radi u posebnoj zvučnoj niti (Audio Context Thread).
 * Prima PCM Float32 bafere iz spregnutog WebGPU cevovoda i strima ih u zvučni izlaz.
 */

class TokenAudioStreamProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    /** @type {Float32Array[]} FIFO red prispelih PCM bafera */
    this.bufferQueue = [];
    /** @type {number} Offset trenutno aktivnog PCM segmenta */
    this.currentOffset = 0;
    /** @type {boolean} Status glatkog prekida ili pražnjenja */
    this.isFlushing = false;

    this.port.onmessage = (event) => {
      const data = event.data;
      if (!data) return;

      if (data.type === 'PUSH_PCM_CHUNK' && data.chunk) {
        // Prijem Float32 PCM bajtova (preslikani tokeni ili generisani zvučni semplovi)
        this.bufferQueue.push(new Float32Array(data.chunk));
      } else if (data.type === 'FLUSH') {
        this.bufferQueue = [];
        this.currentOffset = 0;
      }
    };
  }

  /**
   * Poziva se pri svakom renderskom bloku zvučnog sistema (128 semplova po kanalu).
   * @param {Float32Array[][]} inputs 
   * @param {Float32Array[][]} outputs 
   * @param {Record<string, Float32Array>} parameters 
   * @returns {boolean} True održava AudioWorklet procesor aktivnim.
   */
  process(inputs, outputs, parameters) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const channelLeft = output[0];
    const channelRight = output[1] || output[0];
    const bufferSize = channelLeft.length; // Standardno 128 semplova

    let written = 0;

    while (written < bufferSize && this.bufferQueue.length > 0) {
      const currentChunk = this.bufferQueue[0];
      const remainingInChunk = currentChunk.length - this.currentOffset;
      const needed = bufferSize - written;
      const toCopy = Math.min(remainingInChunk, needed);

      for (let i = 0; i < toCopy; i++) {
        const sample = currentChunk[this.currentOffset + i];
        channelLeft[written + i] = sample;
        channelRight[written + i] = sample;
      }

      written += toCopy;
      this.currentOffset += toCopy;

      if (this.currentOffset >= currentChunk.length) {
        this.bufferQueue.shift();
        this.currentOffset = 0;
      }
    }

    // Dopuna tišinom ako je bafer prazan (sprečavanje seckanja i klipinga)
    if (written < bufferSize) {
      for (let i = written; i < bufferSize; i++) {
        channelLeft[i] = 0.0;
        channelRight[i] = 0.0;
      }
    }

    return true;
  }
}

registerProcessor('token-audio-stream-processor', TokenAudioStreamProcessor);
