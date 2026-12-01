// bivector_engine.wgsl — Phase 3.2 (corrected)
// 64 orthogonal (disjoint) bivector planes on 5120-D state
// Continuous Spin(d) rotors OR discrete irrational-truss bit-flips
// No dense MatMul — only 128 ops per pass

struct BivectorPlane {
    plane_i : u32,
    plane_j : u32,
    theta   : f32,
    phase   : u32,   // 0=0°, 1=90°, 2=180°, 3=270°
}

struct EngineParams {
    dim          : u32,  // 5120
    num_planes   : u32,  // 64
    use_bit_flip : u32,  // 1 = bit-flip, 0 = continuous
    _pad         : u32,
}

@group(0) @binding(0) var<storage, read_write> state_vector : array<f32>;
@group(0) @binding(1) var<storage, read>       planes       : array<BivectorPlane>;
@group(0) @binding(2) var<uniform>             params       : EngineParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let k = gid.x;
    if (k >= params.num_planes) {
        return;
    }

    let p = planes[k];
    let i = p.plane_i;
    let j = p.plane_j;

    // Safety guards
    if (i == j || i >= params.dim || j >= params.dim) {
        return;
    }

    let xi = state_vector[i];
    let xj = state_vector[j];

    if (params.use_bit_flip == 1u) {
        // --- IRRATIONAL TRUSS HARDWARE BIT-FLIP ---
        switch (p.phase % 4u) {
            case 1u: { // 90°
                state_vector[i] = -xj;
                state_vector[j] =  xi;
            }
            case 2u: { // 180°
                state_vector[i] = -xi;
                state_vector[j] = -xj;
            }
            case 3u: { // 270°
                state_vector[i] =  xj;
                state_vector[j] = -xi;
            }
            default: {} // 0° — identity
        }
    } else {
        // --- CONTINUOUS BIVECTOR ROTOR Spin(d) ---
        // R = exp(-θ/2 * e_i ∧ e_j)
        let c = cos(p.theta);
        let s = sin(p.theta);
        state_vector[i] = xi * c - xj * s;
        state_vector[j] = xi * s + xj * c;
    }
}
