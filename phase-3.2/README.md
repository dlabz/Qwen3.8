# SWAN Phase 3.2 — WebGPU Bivector / Bit-Flip Engine

Functional browser demo of the 5120-D orthogonal bivector engine.

## Files

| File | Description |
|------|-------------|
| `index.html` | Interactive demo + benchmark |
| `bivector_engine.wgsl` | Corrected WGSL compute shader (64 threads) |
| `webgpu_bivector_engine.js` | JS module (engine + disjoint plane generator) |

## Key properties

- **64 pairwise-disjoint planes** → no race conditions, exact norm preservation
- Continuous Spin(d) rotors **or** discrete 90°/180°/270° bit-flips
- Zero dense MatMul (128 ops per pass instead of ~26 M)
- Pure WebGPU, no external dependencies

## How to run

1. Open `index.html` via any static server (or GitHub Pages).
2. Click **Inicijalizuj WebGPU**.
3. Choose mode + number of passes (layers) → **Pokreni Benchmark**.

Real `.swan` weight shards from the main Qwen3.8 repo can later be mapped onto the same plane structure.

## GitHub Pages

After enabling Pages on the `main` branch (root or `/docs`), the demo will be live at:

`https://dlabz.github.io/Qwen3.8/phase-3.2/`
