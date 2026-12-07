/**
 * @fileoverview Unified SWAN binary header (v1.1) — single source of truth.
 * Layout (little-endian, 64 bytes total):
 *
 *  Offset  Size  Type     Field
 *  0       4     u32      magic          = 0x4E415753  ("NAWS" / LE "SWAN")
 *  4       2     u16      version        = 0x0101
 *  6       2     u16      flags          (bit0 = 4-bit quant, bit1 = has G4)
 *  8       4     f32      anchor_n0      = 1.0
 *  12      2     u16      bivector_planes
 *  14      2     u16      sub_dim_per_plane
 *  16      4     u32      vocab_size
 *  20      4     u32      payload_byte_length
 *  24      4     u32      hidden_dim
 *  28      4     u32      reserved0
 *  32–63   32    bytes    reserved1
 *
 * @author Veljko Petrović (dlabz) × SWAN Systems
 * @license MIT
 */

export const SWAN_MAGIC_LE = 0x4E415753; // "NAWS" bytes
export const SWAN_VERSION  = 0x0101;
export const HEADER_SIZE   = 64;

/**
 * Write a canonical 64-byte SWAN header.
 * @param {object} opts
 * @returns {ArrayBuffer}
 */
export function writeSwanHeader({
  bivectorPlanes = 64,
  subDimPerPlane = 80,
  vocabSize = 248320,
  payloadByteLength = 0,
  hiddenDim = 5120,
  flags = 0x0003, // 4-bit + G4
  anchorN0 = 1.0,
} = {}) {
  const buf = new ArrayBuffer(HEADER_SIZE);
  const v = new DataView(buf);
  v.setUint32(0,  SWAN_MAGIC_LE, true);
  v.setUint16(4,  SWAN_VERSION, true);
  v.setUint16(6,  flags, true);
  v.setFloat32(8, anchorN0, true);
  v.setUint16(12, bivectorPlanes, true);
  v.setUint16(14, subDimPerPlane, true);
  v.setUint32(16, vocabSize, true);
  v.setUint32(20, payloadByteLength, true);
  v.setUint32(24, hiddenDim, true);
  // 28–63 remain zero
  return buf;
}

/**
 * Parse a SWAN header. Accepts both the new canonical layout and a few
 * legacy variants found in the wild (BE magic, different field offsets).
 * @param {ArrayBuffer|ArrayBufferView} buffer
 * @returns {{magic:number, version:number, flags:number, anchorN0:number,
 *            bivectorPlanes:number, subDimPerPlane:number, vocabSize:number,
 *            payloadByteLength:number, hiddenDim:number, headerSize:number, layout:string}}
 */
export function parseSwanHeader(buffer) {
  const bytes = buffer instanceof ArrayBuffer
    ? new Uint8Array(buffer)
    : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);

  if (bytes.byteLength < 16) {
    throw new Error('SWAN header too short');
  }

  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magicLE = v.getUint32(0, true);
  const magicBE = v.getUint32(0, false);

  // Canonical layout (preferred)
  if (magicLE === SWAN_MAGIC_LE || magicBE === 0x5357414E) {
    // Try offset-8 n0 + planes@12 (matches the binaries we observed)
    const n0_at8 = v.getFloat32(8, true);
    const planes_at12 = v.getUint16(12, true);
    if (Math.abs(n0_at8 - 1.0) < 1e-5 && (planes_at12 === 24 || planes_at12 === 64 || planes_at12 === 32)) {
      return {
        magic: magicLE,
        version: v.getUint16(4, true),
        flags: v.getUint16(6, true) || 0,
        anchorN0: n0_at8,
        bivectorPlanes: planes_at12,
        subDimPerPlane: v.getUint16(14, true) || (planes_at12 === 64 ? 80 : 64),
        vocabSize: v.getUint32(16, true) || 0,
        payloadByteLength: v.getUint32(20, true) || (bytes.byteLength - HEADER_SIZE),
        hiddenDim: v.getUint32(24, true) || (planes_at12 * (planes_at12 === 64 ? 80 : 64)),
        headerSize: HEADER_SIZE,
        layout: 'canonical-v1.1',
      };
    }

    // Fallback: original HTML-style offsets
    const n0_at6 = v.getFloat32(6, true);
    const planes_at10 = v.getUint32(10, true);
    if (Math.abs(n0_at6 - 1.0) < 1e-5 && planes_at10 > 0 && planes_at10 < 256) {
      return {
        magic: magicLE,
        version: v.getUint16(4, true),
        flags: 0,
        anchorN0: n0_at6,
        bivectorPlanes: planes_at10,
        subDimPerPlane: v.getUint32(14, true) || 80,
        vocabSize: v.getUint32(22, true) || 0,
        payloadByteLength: bytes.byteLength - 64,
        hiddenDim: planes_at10 * 80,
        headerSize: 64,
        layout: 'legacy-html',
      };
    }
  }

  // Last-resort: treat as raw float payload (no header)
  return {
    magic: 0,
    version: 0,
    flags: 0,
    anchorN0: 1.0,
    bivectorPlanes: 64,
    subDimPerPlane: 80,
    vocabSize: 0,
    payloadByteLength: bytes.byteLength,
    hiddenDim: 5120,
    headerSize: 0,
    layout: 'raw-float32',
  };
}
