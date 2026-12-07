# SWAN × Qwen3.8

**Unified WebGPU + AudioWorklet bivector pipeline** for Qwen3.8-27B (5120-D / 64 planes) and Qwen2.5-1.5B.

## Features

- Canonical 64-byte `.swan` header (little-endian magic `NAWS`, `n⁰ = 1.0`, planes, sub-dim, vocab, payload length)
- WebGPU compute kernels: LM-head passband, spherical inversion `J_n0`, ArgMax
- Spherical anchor invariant – every state vector is forced to RMS = 1.000000
- Integer bit-flip tokenizer (zero `sin`/`cos`)
- Inlined AudioWorklet processor for real-time 64-plane phase sonification
- Browser-ready ES modules – no bundler required

## Quick start (browser)

```html
<script type="module">
  import { SwanPipeline } from 'https://dlabz.github.io/Qwen3.8/lib/swan-pipeline.mjs';

  const pipe = new SwanPipeline({ modelVariant: '27B', vocabSize: 2048 });
  await pipe.init();
  const result = await pipe.step(new Float32Array(5120));
  console.log(result.tokenId, result.anchorNorm);
</script>
```

Or open the live demo: **https://dlabz.github.io/Qwen3.8/**

## Library layout

```
lib/
  swan-header.js          # write / parse canonical header
  swan-pipeline.mjs       # SwanPipeline, SwanWebGpuEngine, AudioWorklet bridge
  swan-bitflip-tokenizer.js
demo/
  index.html              # end-to-end interactive demo
models/
  qwen3.8-27b-demo.swan   # compact header-correct model produced by CI
```

## GitHub Action

`.github/workflows/convert-and-publish.yml`

1. Builds a compact, header-correct demo `.swan` (64 × 80)
2. Optionally streams conversion from HuggingFace (workflow_dispatch)
3. Deploys library + demo + model to **GitHub Pages**

Trigger manually:

```
Actions → Convert Qwen3.8-27B → .swan & Publish Library + Demo → Run workflow
```

Set `hf_model` to the desired HuggingFace id (requires `HF_TOKEN` secret for gated models).

## Header specification (v1.1)

| Offset | Type | Field |
|--------|------|-------|
| 0 | u32 LE | magic = `0x4E415753` |
| 4 | u16 | version = `0x0101` |
| 6 | u16 | flags |
| 8 | f32 | anchor_n0 = 1.0 |
| 12 | u16 | bivector_planes |
| 14 | u16 | sub_dim_per_plane |
| 16 | u32 | vocab_size |
| 20 | u32 | payload_byte_length |
| 24 | u32 | hidden_dim |
| 28–63 | – | reserved |

## License

MIT © Veljko Petrović (dlabz) × SWAN Systems
