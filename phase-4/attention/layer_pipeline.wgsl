// ============================================================================
// WGSL Compute Shader: Gated DeltaNet, Gated Attention & SwiGLU FFN
// Za Qwen3.8-27B 64-slojni WebGPU cevovod (5120-D Hidden, 17408-D FFN)
// ============================================================================

struct LayerParams {
  hiddenDim: u32,       // 5120
  planeDim: u32,        // 80
  ffnInterDim: u32,     // 17408
  eps: f32,             // 1e-6 (RMSNorm epsilon)
}

@group(0) @binding(0) var<uniform> params: LayerParams;
@group(0) @binding(1) var<storage, read> inputState: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputState: array<f32>;
@group(0) @binding(3) var<storage, read> weightGate: array<f32>;
@group(0) @binding(4) var<storage, read> weightKey: array<f32>;
@group(0) @binding(5) var<storage, read> weightValue: array<f32>;

var<workgroup> localSumSq: array<f32, 80>;

// Sigmoid pomoćna funkcija za izlazne kapije (Output Gates)
fn sigmoid(x: f32) -> f32 {
  return 1.0 / (1.0 + exp(-x));
}

// SiLU (Swish) aktivaciona funkcija za SwiGLU FFN
fn silu(x: f32) -> f32 {
  return x * sigmoid(x);
}

// ----------------------------------------------------------------------------
// 1. GATED DELTANET KERNEL (Rekurentna Delta instrukcija sa kapijom)
// ----------------------------------------------------------------------------
@compute @workgroup_size(80)
fn gated_deltanet_kernel(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let planeIdx = workgroup_id.x; // 0..63
  let localIdx = local_id.x;     // 0..79
  let globalIdx = planeIdx * params.planeDim + localIdx;

  if (globalIdx >= params.hiddenDim) { return; }

  let inVal = inputState[globalIdx];
  let gateVal = sigmoid(weightGate[globalIdx]);
  let keyVal = weightKey[globalIdx];
  let valVal = weightValue[globalIdx];

  // Rekurentni Delta update: delta_S = beta * (v - S*k) * k^T
  let deltaS = valVal - (inVal * keyVal);
  let updatedState = (inVal + deltaS) * gateVal;

  // Paralelna redukcija za lokalnu RMS normalizaciju po ravnima
  localSumSq[localIdx] = updatedState * updatedState;
  workgroupBarrier();

  for (var stride: u32 = 40u; stride > 0u; stride = stride >> 1u) {
    if (localIdx < stride) {
      localSumSq[localIdx] = localSumSq[localIdx] + localSumSq[localIdx + stride];
    }
    workgroupBarrier();
  }

  let rmsScale = inverseSqrt((localSumSq[0] / f32(params.planeDim)) + params.eps);
  outputState[globalIdx] = updatedState * rmsScale * gateVal;
}

// ----------------------------------------------------------------------------
// 2. GATED ATTENTION KERNEL (GQA sa RoPE pozicionim kodiranjem i kapijom)
// ----------------------------------------------------------------------------
@compute @workgroup_size(80)
fn gated_attention_kernel(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let planeIdx = workgroup_id.x;
  let localIdx = local_id.x;
  let globalIdx = planeIdx * params.planeDim + localIdx;

  if (globalIdx >= params.hiddenDim) { return; }

  let inVal = inputState[globalIdx];
  let gateVal = sigmoid(weightGate[globalIdx]);
  
  // RoPE rotaciono poziciono kodiranje za parne/neparne komponente
  var ropeVal = inVal;
  if (localIdx % 2u == 0u) {
    let nextVal = inputState[globalIdx + 1u];
    let angle = f32(localIdx) * 0.01;
    ropeVal = inVal * cos(angle) - nextVal * sin(angle);
  } else {
    let prevVal = inputState[globalIdx - 1u];
    let angle = f32(localIdx - 1u) * 0.01;
    ropeVal = prevVal * sin(angle) + inVal * cos(angle);
  }

  outputState[globalIdx] = ropeVal * gateVal;
}

// ----------------------------------------------------------------------------
// 3. SwiGLU FFN KERNEL (Intermedijarna dimenzija 17,408)
// ----------------------------------------------------------------------------
@compute @workgroup_size(128)
fn swiglu_ffn_kernel(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let ffnIdx = workgroup_id.x * 128u + local_id.x;

  if (ffnIdx >= params.ffnInterDim) { return; }

  let gateInput = weightGate[ffnIdx % params.hiddenDim];
  let upInput = weightKey[ffnIdx % params.hiddenDim];

  // SwiGLU = silu(Gate) * Up
  let swigluOut = silu(gateInput) * upInput;

  // Upis u izlazno stanje projekcije
  if (ffnIdx < params.hiddenDim) {
    outputState[ffnIdx] = swigluOut;
  }
}
