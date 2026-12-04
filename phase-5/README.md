# SWAN WebGPU Bivector Engine (Qwen3.8 Phase 5)

> HuggingFace.js Compatible Facade & WebGPU Bivector Rotor Engine for Qwen3.8-27B

**Coherence + parity status (2026-12-04):**
- Façade wires `SwanGenerationEngine` + lattice + VFS.
- **Tokenizer:** real ByteLevel BPE from `model/tokenizer.json` (`SwanBPETokenizer`) for encode/decode parity with HF.
- UI is labeled **DEMO** — not full model logits.

## Quick Start

```javascript
import { AutoModelForCausalLM, AutoTokenizer, SwanBPETokenizer } from './swan_transformers_webgpu.mjs';

const tokenizer = await AutoTokenizer.from_pretrained('Qwen/Qwen3.8-27B');
// loads ./model/tokenizer.json (slow first time — intentional for correctness)

const model = await AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.8-27B', {
  localDir: './model',
  latticeDim: 64,
  eagerInit: true
});

const out = await model.generate('Hello SWAN', { max_new_tokens: 16 });
console.log(tokenizer.decode(out));
```

## Honest limitations

- **Tokenizer (parity target):** BPE from `tokenizer.json` is wired. First load reads ~12MB JSON and builds merge ranks — can be slow.
- **Layers:** simplified RoPE + SwiGLU-style rotor over BMP chunks — **not** full Gated DeltaNet / Attention.
- **Embeddings/LM-head:** bitflip lattice by default; optional dense BMP via `setDenseEmbeddings` (slower, more correct when layout matches).
- **UI:** DEMO stream/KPI — not production Qwen output.

## License

MIT — part of dlabz/Qwen3.8 WebGPU initiative.
