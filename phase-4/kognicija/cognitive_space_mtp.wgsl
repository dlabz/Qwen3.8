// ============================================================================
// WGSL Compute Shader: Isotropic RMSNorm across 64 Bivector Planes & MTP Head
// ============================================================================

struct MTPUniforms {
    hidden_dim: u32,       // 5120
    plane_count: u32,      // 64
    plane_dim: u32,        // 80
    epsilon: f32,          // 1e-6
};

@group(0) @binding(0) var<uniform> params: MTPUniforms;
@group(0) @binding(1) var<storage, read> input_state: array<f32>;
@group(0) @binding(2) var<storage, read> plane_gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_state: array<f32>;

var<workgroup> local_sq_sum: array<f32, 80>;

@compute @workgroup_size(80)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let plane_idx = workgroup_id.x; // 0 do 63
    let local_idx = local_id.x;     // 0 do 79
    let global_idx = plane_idx * params.plane_dim + local_idx;

    // 1. Učitavanje vrednosti iz ulaznog bivektorskog stanja
    let val = input_state[global_idx];
    local_sq_sum[local_idx] = val * val;

    workgroupBarrier();

    // 2. Paralelelno sabiranje kvadrata unutar radne grupe (Parallel Reduction for RMS)
    for (var stride = 40u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_sq_sum[local_idx] = local_sq_sum[local_idx] + local_sq_sum[local_idx + stride];
        }
        workgroupBarrier();
    }

    // 3. Izračunavanje RMS skale za trenutnu ravan
    let mean_sq = local_sq_sum[0] / f32(params.plane_dim);
    let rms_scale = 1.0 / sqrt(mean_sq + params.epsilon);

    // 4. Izotropna normalizacija i skaliranje sa gammom po ravni
    let gamma = plane_gamma[global_idx];
    let normalized_val = val * rms_scale * gamma;

    // 5. Upis izotropnog stanja spremljenog za MTP projekciju
    output_state[global_idx] = normalized_val;
}
