# SWAN WebGPU Bivector Engine (Qwen3.8 Phase 5)

> **HuggingFace.js Compatible Facade & WebGPU Bivector Rotor Engine for Qwen3.8-27B**

Welcome to **Phase 5** of the Qwen3.8 WebGPU deployment suite. This module presents a high-performance **Duck-Typing Facade** over the SWAN WebGPU Bivector Engine, matching the public interface of Hugging Face's [`@huggingface/transformers`](https://huggingface.co/docs/transformers.js/main/en/index).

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
   - Supports 64-plane bivector rotor reduction and Float32 BMP weight atlas loading via `SwanBMPLoader`.

---

## 🚀 Quick Start

### 1. Installation & Import

Simply import `swan_transformers_webgpu.mjs` into your ES Module project:

```javascript
import { 
  AutoModelForCausalLM, 
  AutoTokenizer, 
  Tensor,
  matmul,
  softmax 
} from './swan_transformers_webgpu.mjs';
```

### 2. Basic Text Generation & Tokenization

```javascript
// Load model & tokenizer with WebGPU acceleration
const tokenizer = await AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B");
const model = await AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B", {
  device: "webgpu",
  enableAudio: true // Enables AudioWorklet BYOB real-time audio stream
});

// Format prompt using Chat Template
const messages = [
  { role: "system", content: "You are the SWAN Qwen3.8 WebGPU Assistant." },
  { role: "user", content: "Explain Clifford rotors in WebGPU." }
];
const promptText = tokenizer.apply_chat_template(messages, { tokenize: false });

// Encode prompt to Tensor
const inputIds = tokenizer.encode(promptText);

// Generate tokens
const outputTensor = await model.generate(inputIds, { max_new_tokens: 32 });
const fullText = tokenizer.decode(outputTensor);

console.log("Generated output:", fullText);
```

### 3. Direct Tensor & Mathematical Operations

```javascript
// High-performance Tensor creation
const tensorA = new Tensor("float32", new Float32Array([1.0, 2.0, 3.0, 4.0]), [2, 2]);
const tensorB = new Tensor("float32", new Float32Array([5.0, 6.0, 7.0, 8.0]), [2, 2]);

// WebGPU accelerated Matrix Multiplication
const resultTensor = await matmul(tensorA, tensorB);
console.log("Matmul Result Dims:", resultTensor.dims);
console.log("Values:", resultTensor.tolist());

// Softmax activation
const probabilities = softmax(resultTensor.data);
```

---

## 🧪 Running Validation & Unit Tests

To verify numerical precision, Tensor operations, tokenizer encoding, and WebGPU/CPU parity:

```bash
node test_phase5_validation.mjs
```

### Expected Output:

```text
=================================================
🚀 PHASE 5 VALIDACIJA & UNIT TESTOVI (SWAN WEBGPU)
=================================================

📌 1. Testiranje utils/maths funkcija
  ✅ Softmax suma mora biti 1.0
  ✅ Softmax mora očuvati monotonost
  ✅ Log Softmax mora odgovarati log(softmax)
  ✅ Dot product identičnih vektora mora biti 1.0
  ✅ Cosine similarity paralelnih vektora mora biti 1.0
  ✅ Cosine similarity ortogonalnih vektora mora biti 0.0
  ✅ LayerNorm aritmetička sredina mora biti ~0.0
  ✅ Matmul dimenzije moraju biti 2x2
  ✅ Matmul [0,0] mora biti 31.0
  ✅ Matmul [0,1] mora biti 19.0
  ✅ Matmul [1,0] mora biti 85.0
  ✅ Matmul [1,1] mora biti 55.0

📌 2. Testiranje utils/tensor metode
  ✅ Tensor size mora biti 3
  ✅ Tensor location mora biti 'webgpu'
  ✅ Tensor.mul skala mora množit elemente sa 2.0
  ✅ Tensor.add mora dodati 5.0
  ✅ Tensor.sigmoid provera
  ✅ tSlice.size je 2
  ✅ tSlice.data[0] je 2
  ✅ tSlice.data[1] je 3

📌 3. Testiranje AutoTokenizer i apply_chat_template
  ✅ tokenizer.encode mora vratiti Tensor
  ✅ Duljina encodiranih bajtova odgovara tekstu
  ✅ tokenizer.decode mora rekonstruisati ulazni tekst
  ✅ Chat template formatiranje uspešno

📌 4. Testiranje AutoModelForCausalLM i AudioWorklet
  ✅ model.generate mora vratiti Tensor
  ✅ Generisano ukupno 13 tokena

=================================================
🎉 USPEH: Prošlo 26/26 testova bez greške!
=================================================
```

---

## 📂 Repository Structure (Phase 5)

```text
phase-5/
├── swan_transformers_webgpu.mjs   # Core ES Module (WebGPU WGSL + AudioWorklet + HF Facade)
├── test_phase5_validation.mjs     # Complete Vitest/Node unit test validation suite
└── README.md                      # Phase 5 Documentation
```

---

## 📄 License

Part of the **dlabz/Qwen3.8** WebGPU initiative. Free to use under the MIT License.
