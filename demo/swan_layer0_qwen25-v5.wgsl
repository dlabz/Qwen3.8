// SWAN v1.1 WebGPU Layer 0 Compute Shader (v5)
// Supports both classical bivec_matmul (projection) and true sandwich (Householder reflection)
// 4-bit spherical phase encoding + workgroup RMSNorm.

struct LayerParams {
  hiddenDim: u32,       // 1536
  numHeads: u32,        // 12 Q heads
  numKvHeads: u32,      // 2 KV heads (GQA)
  headDim: u32,         // 128D
  intermediateDim: u32, // 8960D
  seqLen: u32,          // Sequence length (1)
  bytesPerVec: u32,     // 48B
  mode: u32,            // 0 = linear projection, 1 = true sandwich (Householder)
};

@group(0) @binding(0) var<uniform> params: LayerParams;
@group(0) @binding(1) var<storage, read> inputState: array<f32>;
@group(0) @binding(2) var<storage, read> normWeights: array<f32>;
@group(0) @binding(3) var<storage, read> bivecWeights: array<u32>;
@group(0) @binding(4) var<storage, read_write> outputState: array<f32>;

const PRECOMPUTED_SIN_PHI: array<f32, 16> = array<f32, 16>(
  0.99926, 0.05264, -0.99602, -0.10515, 0.98956, 0.15739, -0.97992, -0.20921,
  0.96715, 0.26046, -0.95131, -0.31093, 0.93246, 0.36048, -0.91068, -0.40897
);

var<workgroup> sharedSumSq: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let tid = local_id.x;
  let dim = params.hiddenDim;

  var localSum: f32 = 0.0;
  var i = tid;
  while (i < dim) {
    let val = inputState[i];
    localSum += val * val;
    i += 256u;
  }
  sharedSumSq[tid] = localSum;
  workgroupBarrier();

  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      sharedSumSq[tid] += sharedSumSq[tid + stride];
    }
    workgroupBarrier();
  }

  let meanSq = sharedSumSq[0] / f32(dim);
  let invRms = 1.0 / sqrt(meanSq + 1e-6);

  var j = tid;
  while (j < dim) {
    outputState[j] = inputState[j] * invRms * normWeights[j];
    j += 256u;
  }
}

@compute @workgroup_size(64)
fn bivec_matmul(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let rowIdx = global_id.x;
  if (rowIdx >= params.hiddenDim) {
    return;
  }

  let vecByteOffset = rowIdx * params.bytesPerVec;
  let wordOffset = vecByteOffset / 4u;
  var u: array<f32, 1536>;
  let numNibbles = params.hiddenDim / 16u;

  for (var i = 0u; i < 1536u; i = i + 1u) {
    u[i] = 0.0;
  }

  for (var k: u32 = 0u; k < numNibbles; k = k + 1u) {
    let byteIdx = k >> 1u;
    let wordIdx = wordOffset + (byteIdx / 4u);
    let byteInWord = byteIdx % 4u;
    let rawByte = (bivecWeights[wordIdx] >> (byteInWord * 8u)) & 0xFFu;

    var nibbleVal: u32 = 0u;
    if ((k & 1u) == 0u) {
      nibbleVal = (rawByte >> 4u) & 0x0Fu;
    } else {
      nibbleVal = rawByte & 0x0Fu;
    }

    let valInt = f32(nibbleVal) - 7.0;
    let phaseContrib = valInt / 7.0;
    let baseIdx = k * 16u;

    for (var d: u32 = 0u; d < 16u; d = d + 1u) {
      let idx = baseIdx + d;
      if (idx < params.hiddenDim) {
        u[idx] += phaseContrib * PRECOMPUTED_SIN_PHI[d];
      }
    }
  }

  // Unit normalize u
  var sumSqU: f32 = 0.0;
  for (var i = 0u; i < 1536u; i = i + 1u) {
    sumSqU += u[i] * u[i];
  }
  let invNormU = 1.0 / sqrt(sumSqU + 1e-12);
  for (var i = 0u; i < 1536u; i = i + 1u) {
    u[i] *= invNormU;
  }

  if (params.mode == 0u) {
    // Classical linear projection
    var dotAcc: f32 = 0.0;
    for (var i = 0u; i < 1536u; i = i + 1u) {
      dotAcc += inputState[i] * u[i];
    }
    outputState[rowIdx] = dotAcc;
  } else {
    // True sandwich (Householder reflection): reflected = 2*(u·x)*u - x
    var proj: f32 = 0.0;
    for (var i = 0u; i < 1536u; i = i + 1u) {
      proj += inputState[i] * u[i];
    }
    outputState[rowIdx] = 2.0 * proj * u[rowIdx] - inputState[rowIdx];
  }
}
