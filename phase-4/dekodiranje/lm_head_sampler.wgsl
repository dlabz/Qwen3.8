// ============================================================================
// WGSL COMPUTE SHADER: Završna RMS Normalizacija & LM Head Projekcija
// Vokabular: 248,320 tokena (Qwen3.8-27B) | Skrivena Dimenzija: 5120 (64 x 80)
// ============================================================================

struct LMHeadParams {
  hidden_dimension: u32, // 5120
  vocab_size: u32,       // 248320
  plane_count: u32,      // 64
  eps: f32,              // 1e-6
};

@group(0) @binding(0) var<uniform> params: LMHeadParams;
@group(0) @binding(1) var<storage, read> bivector_input: array<f32>; // 5120
@group(0) @binding(2) var<storage, read> rms_weight: array<f32>;     // 5120
@group(0) @binding(3) var<storage, read_write> normed_output: array<f32>; // 5120

@group(0) @binding(4) var<storage, read> lm_head_weight: array<f32>; // 5120 x 248320 (odnosno linijski bafer)
@group(0) @binding(5) var<storage, read_write> logits_output: array<f32>; // 248320

var<workgroup> shared_sq_sum: array<f32, 80>;

// ----------------------------------------------------------------------------
// KERNEL 1: Završna RMS Normalizacija (Rekompozicija 64 bivektorske ravni)
// ----------------------------------------------------------------------------
@compute @workgroup_size(80, 1, 1)
fn final_rms_norm_kernel(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let plane_idx = workgroup_id.x; // 0..63
  let local_idx = local_id.x;     // 0..79
  let global_idx = plane_idx * 80u + local_idx;

  if (global_idx >= params.hidden_dimension) {
    return;
  }

  let val = bivector_input[global_idx];
  shared_sq_sum[local_idx] = val * val;

  workgroupBarrier();

  // Paralelna redukcija kvadrata unutar radne grupe
  var stride = 40u;
  while (stride > 0u) {
    if (local_idx < stride) {
      shared_sq_sum[local_idx] = shared_sq_sum[local_idx] + shared_sq_sum[local_idx + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  let rms_scale = 1.0 / sqrt((shared_sq_sum[0] / 80.0) + params.eps);
  
  // Rekompozicija: Izotropno skaling i množenje sa RMS težinom (gamma)
  normed_output[global_idx] = val * rms_scale * rms_weight[global_idx];
}

// ----------------------------------------------------------------------------
// KERNEL 2: LM Head Projekcija (5120 -> 248,320 Logita)
// Inverzna operacija bivektorskoj separaciji sa pažnjom
// ----------------------------------------------------------------------------
@compute @workgroup_size(256, 1, 1)
fn lm_head_projection_kernel(
  @builtin(global_invocation_id) global_id: vec3<u32>
) {
  let token_id = global_id.x;
  if (token_id >= params.vocab_size) {
    return;
  }

  // Skalarni proizvod normalizovanog bivektora sa kolonom LM Head težina
  var logit_acc: f32 = 0.0;
  let hidden_dim = params.hidden_dimension;

  for (var d = 0u; d < hidden_dim; d = d + 1u) {
    let weight_val = lm_head_weight[d * params.vocab_size + token_id];
    let norm_val = normed_output[d];
    logit_acc = logit_acc + (norm_val * weight_val);
  }

  logits_output[token_id] = logit_acc;
}
