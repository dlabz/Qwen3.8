/**
 * Pure integer Bit-Flip tokenizer (zero sin/cos).
 * Maps token IDs → bivector plane embeddings using fixed-point mixing.
 */

export class SwanBitFlipTokenizer {
  constructor(bivectorPlanes = 64) {
    this.P = bivectorPlanes;
    this.PHI_32  = 0x9E3779B9;
    this.DELTA_32 = 0x1330C453;
  }

  tokenize(text) {
    return Array.from(new TextEncoder().encode(text));
  }

  bitFlipEmbed(tokenId) {
    const vec = new Int8Array(this.P * 2);
    for (let p = 0; p < this.P; p++) {
      const irr = (p % 2 === 0) ? this.PHI_32 : this.DELTA_32;
      let state = (tokenId ^ (p * irr)) >>> 0;
      state = ((state << 13) | (state >>> 19)) >>> 0;
      const rawCw  = ((state & 0x0F) ^ ((state >>> 4) & 0x01)) - 7;
      const rawCcw = (((state >>> 8) & 0x0F) ^ ((state >>> 12) & 0x01)) - 7;
      vec[p * 2]     = Math.max(-7, Math.min(7, rawCw));
      vec[p * 2 + 1] = Math.max(-7, Math.min(7, rawCcw));
    }
    return vec;
  }

  decodeTokens(tokens) {
    const bytes = new Uint8Array(tokens.filter(t => t >= 0 && t <= 255));
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes);
  }
}
