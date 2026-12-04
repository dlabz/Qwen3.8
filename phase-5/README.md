# SWAN WebGPU Bivector Engine (Qwen3.8 Phase 5)

> **HuggingFace.js Compatible Facade & WebGPU Bivector Rotor Engine for Qwen3.8-27B**

Welcome to **Phase 5** of the Qwen3.8 WebGPU deployment suite. This module presents a high-performance **Duck-Typing Facade** over the SWAN WebGPU Bivector Engine, matching the public interface of Hugging Face's [`@huggingface/transformers`](https://huggingface.co/docs/transformers.js/main/en/index).

**Coherence status (2026-12-04):** The façade now wires the real generation pipeline (`SwanGenerationEngine` + `SwanLayerAutoLoader` + irrational lattice + VFS). The previous stub noise generator has been replaced.

---

## 🌟 Key Features

1. **Drop-in `@huggingface/transformers` Facade**:
   - Surface API compatibility with `Tensor`, `AutoTokenizer`, `AutoModelForCausalLM`, and mathematical functions (`softmax`, `log_softmax`, `layer_norm`, `cos_sim`, `dot`, `matmul`).
   - Standard integration into existing JavaScript / TypeScript frameworks (LangChain.js, Vercel AI SDK, browser Web Apps).

2. **WebGPU Compute Shader Acceleration**:
   - Executes matrix multiplications and Clifford rotor sandwich transformations ($R \cdot v \cdot R^\dagger$) directly in VRAM via WebGPU WGSL compute shaders.
   - Built-in CPU vector fallback for non-WebGPU environments (e.g. headless Node.js).

3. **AudioWorklet BYOB Streaming**:
   - Integrated `SwanAudioStreamer` for Zero-GC real-time audio chunk generation directly alongside token inference via Web Audio API `AudioWorkletNode`.

4. **Irrational Lattice & Bivector Planes**:
   - Supports 64-plane bivector rotor reduction and Float32 BMP weight atlas loading via `SwanBMPLoader` / `SwanLayerAutoLoader`.
   - Golden / Silver / Bronze / π / e lattice generators with RoPE phase rotation and SwiGLU-style gated rotors.

5. **Abstract Thinking Path**:
   - `LanguageAbstractCodec` – language ↔ compact bivector state packets.
   - `AbstractThinkingLoop` – non-linguistic recursive reasoning in the lattice before surface token emission.

---

## 🚀 Quick Start

### 1. Installation & Import

```javascript
import { 
  AutoModelForCausalLM, 
  AutoTokenizer, 
  Tensor,
  matmul,
  softmax,
  SwanGenerationEngine,
  AbstractThinkingLoop
} from './swan_transformers_webgpu.mjs';
```

### 2. Basic Text Generation (Coherent Path)

```javascript
const tokenizer = await AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B");
const model = await AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B", {
  device: "webgpu",
  latticeDim: 64,
  localDir: "./model",
  eagerInit: true,          // loads all 64 layer BMPs + lattice
  enableAudio: false
});

const messages = [
  { role: "system", content: "You are the SWAN Qwen3.8 WebGPU Assistant." },
  { role: "user", content: "Explain Clifford rotors in WebGPU." }
];
const promptText = tokenizer.apply_chat_template(messages, { tokenize: false });

const outputTensor = await model.generate(promptText, { 
  max_new_tokens: 32,
  temperature: 0.7,
  top_k: 40,
  top_p: 0.9
});
console.log("Token IDs:", outputTensor.tolist());
console.log("Decoded:", tokenizer.decode(outputTensor));
```

### 3. Direct Engine / Abstract Thinking

```javascript
import { SwanGenerationEngine, AbstractThinkingLoop } from './swan_transformers_webgpu.mjs';

const engine = new SwanGenerationEngine({ latticeDim: 64, localDir: "./model" });
await engine.init();

const result = await engine.generate("Hello SWAN", { max_new_tokens: 16 });
console.log(result.generatedText, result.elapsedMs);

// Abstract thinking loop (latent reasoning before emission)
const thinker = new AbstractThinkingLoop(engine, { defaultThinkSteps: 3 });
const abstractResult = await thinker.generateWithAbstractThinking("Reason step by step", {
  thinkSteps: 4,
  max_new_tokens: 24
});
```

### 4. Tensor & Mathematical Operations

```javascript
const tensorA = new Tensor("float32", new Float32Array([1.0, 2.0, 3.0, 4.0]), [2, 2]);
const tensorB = new Tensor("float32", new Float32Array([5.0, 6.0, 7.0, 8.0]), [2, 2]);
const resultTensor = await matmul(tensorA, tensorB);
console.log("Matmul Result Dims:", resultTensor.dims);
console.log("Values:", resultTensor.tolist());
```

---

## 🧪 Running Validation & Unit Tests

```bash
node test_phase5_validation.mjs
node test_lattice_autoloader.mjs
node test_generation_engine.mjs
node test_abstract_codec.mjs
node test_abstract_thinking.mjs
# … remaining test_*.mjs
```

---

## 📂 Repository Structure (Phase 5)

```text
phase-5/
├── swan_transformers_webgpu.mjs   # HF façade (now coherent entry point)
├── swan_generation_engine.mjs     # Autoregressive + MTP + Sampler
├── swan_lattice_tokenizer.mjs     # Bitflip embeddings + LM head
├── swan_layer_auto_loader.mjs     # BMP discovery, VFS, RoPE, SwiGLU rotor
├── swan_irrational_lattice.mjs    # D↔K projection / reconstruction
├── swan_vfs_midi.mjs              # 32-bit VFS + MIDI/AudioWorklet bus
├── swan_abstract_codec.mjs        # Language ↔ abstract state packets
├── swan_abstract_thinking.mjs     # Latent recursive reasoning loop
├── swan_trajectory_visualizer.mjs # Trajectory inspection helpers
├── test_*.mjs                     # Unit / integration tests
├── model/                         # BMP weight atlases + config + tokenizer
│   ├── layer_0_0.bmp … layer_63_63.bmp
│   ├── embed_tokens.bmp, lm_head.bmp
│   ├── qwen3.8_27b_bivectors.bmp
│   ├── config.json, tokenizer.json, vocab.json (stub)
│   └── …
├── TypeScript_toolkit_za_Qwen_modele.html
├── Абстрацт.мд
└── README.md
```

---

## ⚠️ Current Limitations (honest)

- `vocab.json` is a **stub** (byte map + a few specials). Full BPE from `tokenizer.json` is not yet wired; encoding falls back to UTF-8 bytes.
- Layer forward is a **simplified** SwiGLU-style gated rotor over weight chunks, not full Gated DeltaNet / Attention.
- Embeddings & LM-head use **bitflip PRNG** projections (fast, deterministic) rather than the dense `embed_tokens.bmp` / `lm_head.bmp` matrices (those are registered in VFS but not yet used for lookup).
- Audio stream currently emits low-level noise; spectrogram synthesis is future work.

These are the remaining coherence steps after the façade wiring.

---

## 📄 License

Part of the **dlabz/Qwen3.8** WebGPU initiative. Free to use under the MIT License.
