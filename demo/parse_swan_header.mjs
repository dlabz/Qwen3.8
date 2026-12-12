import fs from 'fs';
import path from 'path';

/**
 * SWAN v1.1 Self-Describing Header Parser & Vector Access API
 * Parses 64B binary header, 8B Uint64LE JSON length, JSON index manifest table,
 * and provides fast, random-access vector reading & dequantization for any tensor.
 */

const PHI = (1 + Math.sqrt(5)) / 2;
const PRECOMPUTED_SIN_PHI = new Float32Array(16);
for (let d = 0; d < 16; d++) {
  PRECOMPUTED_SIN_PHI[d] = Math.sin((d + 1) * PHI);
}

export function parseSwanHeader(filePath) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`[SWAN Parser] File not found: ${filePath}`);
  }

  const stats = fs.statSync(filePath);
  if (stats.size < 64) {
    throw new Error(`[SWAN Parser] File size too small (${stats.size} B). Header requires at least 64 B.`);
  }

  const fd = fs.openSync(filePath, 'r');
  const headerBuf = Buffer.alloc(64);
  fs.readSync(fd, headerBuf, 0, 64, 0);

  const magicLE = headerBuf.readUInt32LE(0);
  const magicBE = headerBuf.readUInt32BE(0);
  const magicStr = headerBuf.subarray(0, 4).toString('ascii');

  const isValidLE = magicLE === 0x4E415753; // "SWAN"
  const isSwappedBE = magicBE === 0x4E415753 || magicStr === 'NAWS';

  if (!isValidLE && !isSwappedBE) {
    fs.closeSync(fd);
    throw new Error(`[SWAN Parser] Invalid magic header: "${magicStr}" (0x${magicLE.toString(16)}). Expected "SWAN".`);
  }

  const versionMajor = headerBuf.readUInt8(5);
  const versionMinor = headerBuf.readUInt8(4);
  const flags = headerBuf.readUInt16LE(6);
  const anchorN0 = headerBuf.readFloatLE(8);
  const bivectorPlanes = headerBuf.readUInt16LE(12);
  const subDimPerPlane = headerBuf.readUInt16LE(14);
  const vocabSize = headerBuf.readUInt32LE(16);
  const payloadByteLength = Number(headerBuf.readUInt32LE(20));
  const hiddenDim = headerBuf.readUInt32LE(24) || (bivectorPlanes * subDimPerPlane);

  const bytesPerVector = hiddenDim / 32; // 48 B for 1536D

  let jsonHeader = {};
  let jsonByteLength = 0;
  let dataStartOffset = 64;

  const hasJsonManifest = (flags & 0x0001) !== 0 || stats.size > (64 + payloadByteLength);

  if (hasJsonManifest && stats.size >= 72) {
    const jsonLenBuf = Buffer.alloc(8);
    fs.readSync(fd, jsonLenBuf, 0, 8, 64);
    jsonByteLength = Number(jsonLenBuf.readBigUInt64LE(0));

    if (jsonByteLength > 0 && jsonByteLength < 20000000) {
      const jsonBuf = Buffer.alloc(jsonByteLength);
      fs.readSync(fd, jsonBuf, 0, jsonByteLength, 72);
      const jsonStr = jsonBuf.toString('utf8').replace(/\0/g, '').trim();
      jsonHeader = JSON.parse(jsonStr);
      dataStartOffset = 72 + jsonByteLength;
    }
  }

  fs.closeSync(fd);

  return {
    filePath,
    fileSize: stats.size,
    header: {
      magic: magicStr,
      version: `${versionMajor}.${versionMinor}`,
      flags,
      hasJsonManifest: jsonByteLength > 0,
      anchorN0,
      bivectorPlanes,
      subDimPerPlane,
      vocabSize,
      payloadByteLength,
      hiddenDim,
      bytesPerVector
    },
    jsonHeaderLength: Number(jsonByteLength),
    dataStartOffset: Number(dataStartOffset),
    tensors: jsonHeader,

    getTensorMeta(tensorName) {
      const meta = jsonHeader[tensorName];
      if (!meta) {
        throw new Error(`[SWAN Parser] Tensor '${tensorName}' not found in JSON index manifest.`);
      }
      return meta;
    },

    readRawVector(fd, tensorName, vecIndex) {
      const meta = this.getTensorMeta(tensorName);
      const [startOffset, endOffset] = meta.data_offsets.map(Number);
      const absTensorStart = Number(dataStartOffset) + startOffset;

      const tensorBytes = endOffset - startOffset;
      const totalVecs = meta.shape && meta.shape.length > 0 ? meta.shape[0] : Math.floor(tensorBytes / bytesPerVector);

      const vIdx = Number(vecIndex);
      if (vIdx < 0 || vIdx >= totalVecs) {
        throw new Error(`[SWAN Parser] Vector index ${vIdx} out of bounds for tensor '${tensorName}' (total: ${totalVecs}).`);
      }

      const vecBytePos = absTensorStart + (vIdx * bytesPerVector);
      const packedBuf = Buffer.allocUnsafe(bytesPerVector);
      fs.readSync(fd, packedBuf, 0, bytesPerVector, vecBytePos);
      return packedBuf;
    },

    readDequantizedVector(fd, tensorName, vecIndex) {
      const packedBuf = this.readRawVector(fd, tensorName, vecIndex);
      return dequantizeSwanVector(packedBuf, hiddenDim);
    }
  };
}

export function dequantizeSwanVector(packedBuf, dim = 1536) {
  const reconVec = new Float32Array(dim);
  const numNibbles = dim / 16; // 96 nibbles for 1536D

  for (let k = 0; k < numNibbles; k++) {
    const byteIdx = k >> 1;
    let nibbleVal = 0;
    if ((k & 1) === 0) {
      nibbleVal = (packedBuf[byteIdx] >> 4) & 0x0F;
    } else {
      nibbleVal = packedBuf[byteIdx] & 0x0F;
    }
    const valInt = nibbleVal - 7;
    const phaseContrib = valInt / 7.0;

    const baseIdx = k * 16;
    for (let d = 0; d < 16 && (baseIdx + d) < dim; d++) {
      reconVec[baseIdx + d] += phaseContrib * PRECOMPUTED_SIN_PHI[d];
    }
  }

  let sumSq = 0;
  for (let i = 0; i < dim; i++) sumSq += reconVec[i] * reconVec[i];
  const norm = Math.sqrt(sumSq) || 1.0;
  for (let i = 0; i < dim; i++) reconVec[i] /= norm;

  return reconVec;
}

// CLI Execution Interface
if (process.argv[1] && process.argv[1].endsWith('parse_swan_header.mjs')) {
  const args = process.argv.slice(2);
  let swanPath = './qwen2.5-swan-output/model.swan';
  let targetTensor = null;
  let targetVecIdx = 0;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--swan' && args[i + 1]) swanPath = args[i + 1];
    if (args[i] === '--tensor' && args[i + 1]) targetTensor = args[i + 1];
    if (args[i] === '--index' && args[i + 1]) targetVecIdx = parseInt(args[i + 1], 10);
  }

  try {
    console.log('====================================================');
    console.log('🌀 SWAN PARSER & VECTOR ACCESS DIAGNOSTIC');
    console.log('====================================================');
    const swan = parseSwanHeader(swanPath);
    console.log('📄 Header Summary:');
    console.dir(swan.header, { depth: null });
    console.log(`\n📋 Spliced JSON Manifest: ${Object.keys(swan.tensors).length} tensors mapped.`);
    console.log(`📍 Data Payload Starts At Byte Offset: ${swan.dataStartOffset} B`);

    if (targetTensor) {
      console.log(`\n🔍 Inspecting Tensor: "${targetTensor}"`);
      const meta = swan.getTensorMeta(targetTensor);
      console.log(`   Shape: [${meta.shape ? meta.shape.join(', ') : 'N/A'}]`);
      console.log(`   DType: ${meta.dtype}`);
      console.log(`   Offsets in Payload: [${meta.data_offsets.join(', ')}] B`);

      const fd = fs.openSync(swanPath, 'r');
      const rawBuf = swan.readRawVector(fd, targetTensor, targetVecIdx);
      const vec = swan.readDequantizedVector(fd, targetTensor, targetVecIdx);
      fs.closeSync(fd);

      console.log(`\n🎯 Vector Index ${targetVecIdx} Raw Hex (first 16 bytes): ${rawBuf.subarray(0, 16).toString('hex')}`);
      console.log(`   Dequantized 1536D Vector (first 8 floats): [${Array.from(vec.subarray(0, 8)).map(x => x.toFixed(5)).join(', ')}]`);
    } else {
      console.log('\n💡 Tip: Run with `--tensor model.embed_tokens.weight --index 57` to read specific vectors!');
    }
    console.log('====================================================\n');
  } catch (err) {
    console.error('❌ Error parsing SWAN file:', err.message);
  }
}
