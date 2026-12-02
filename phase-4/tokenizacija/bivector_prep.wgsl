// bivector_prep.wgsl
// WebGPU Compute Shader: 343-čvorna 7D rešetka, stojeći talasi i razdvajanje jezičkih/multimodalnih tokena

struct PrepConfig {
  hidden_dimension: u32, // 5120
  plane_count: u32,      // 64
  plane_dim: u32,        // 80
  grid_nodes: u32,       // 343
};

@group(0) @binding(0) var<uniform> config: PrepConfig;
@group(0) @binding(1) var<storage, read> root_vector: array<f32, 7>;       // [√1..√7]/√28
@group(0) @binding(2) var<storage, read> grid_nodes: array<f32>;            // 343 * 7 čvorovi
@group(0) @binding(3) var<storage, read> text_tokens: array<f32>;           // Jezičko sidro √1
@group(0) @binding(4) var<storage, read> multi_tokens: array<f32>;          // Multimodalno sidro √4
@group(0) @binding(5) var<storage, read_write> output_bivector: array<f32>; // 5120 bivektorsko stanje

@compute @workgroup_size(80)
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>
) {
  let plane_idx = workgroup_id.x; // 0..63
  let elem_idx = local_id.x;      // 0..79
  let global_idx = plane_idx * config.plane_dim + elem_idx;

  if (global_idx >= config.hidden_dimension) {
    return;
  }

  // 1. Mapiranje na čvor 343-rešetke (7^3)
  let node_idx = (plane_idx * 5u + elem_idx) % config.grid_nodes;
  let grid_offset = node_idx * 7u;

  // 2. Interferentno polje stojećih talasa preko 5 iracionalnih korena (√2, √3, √5, √6, √7)
  let irrat_phase = grid_nodes[grid_offset + 1u] * root_vector[1] +
                    grid_nodes[grid_offset + 2u] * root_vector[2] +
                    grid_nodes[grid_offset + 4u] * root_vector[4] +
                    grid_nodes[grid_offset + 5u] * root_vector[5] +
                    grid_nodes[grid_offset + 6u] * root_vector[6];

  let standing_wave = cos(irrat_phase * 3.14159265);

  // 3. Strukturna sidra: √1 (jezički tokeni) i √4 (multimodalni tokeni)
  let text_val = text_tokens[global_idx % arrayLength(&text_tokens)] * root_vector[0];
  let multi_val = multi_tokens[global_idx % arrayLength(&multi_tokens)] * root_vector[3];

  // Unifikacija metasemantičkih pravaca uz potpunu separaciju kanala
  let unified_bivector = (text_val + multi_val) * standing_wave;

  output_bivector[global_idx] = unified_bivector;
}
