/**
 * Canonical SWAN v1.1 64-byte header (little-endian).
 */
export const SWAN_MAGIC_LE = 0x4E415753; // "NAWS"
export const SWAN_VERSION  = 0x0101;
export const HEADER_SIZE   = 64;

/**
 * @param {object} opts
 * @returns {ArrayBuffer}
 */
export function writeSwanHeader({
  bivectorPlanes = 64,
  subDimPerPlane = 80,
  vocabSize = 151936,
  payloadByteLength = 0,
  hiddenDim = 1536,
  flags = 0x0001,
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
  return buf;
}

export function parseSwanHeader(buffer) {
  const bytes = buffer instanceof ArrayBuffer
    ? new Uint8Array(buffer)
    : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    magic: v.getUint32(0, true),
    version: v.getUint16(4, true),
    flags: v.getUint16(6, true),
    anchorN0: v.getFloat32(8, true),
    bivectorPlanes: v.getUint16(12, true),
    subDimPerPlane: v.getUint16(14, true),
    vocabSize: v.getUint32(16, true),
    payloadByteLength: v.getUint32(20, true),
    hiddenDim: v.getUint32(24, true),
    headerSize: HEADER_SIZE,
  };
}
