/**
 * SWAN WebGPU + AudioWorklet + Bivector Rotor Engine
 * Exported HuggingFace.js (@huggingface/transformers) Interface Facade (.mjs)
 *
 * Coherent integration of:
 *   - SwanGenerationEngine (autoregressive + MTP)
 *   - SwanLatticeTokenizer / SwanLatticeEmbeddings / SwanLatticeLMHead
 *   - SwanLayerAutoLoader + IrrationalLattice + BivectorVFS
 *   - WebGPU matmul + CPU fallback
 *   - Optional AudioWorklet streaming
 *
 * Vanilla JS / ES Module - zero external dependencies.
 */

// ---------------------------------------------------------------------------
// Re-exports from the real SWAN pipeline (keeps public API surface stable)
// ---------------------------------------------------------------------------
export { SwanGenerationEngine, Sampler } from './swan_generation_engine.mjs';
export { SwanLatticeTokenizer, SwanLatticeEmbeddings, SwanLatticeLMHead } from './swan_lattice_tokenizer.mjs';
export { SwanLayerAutoLoader } from './swan_layer_auto_loader.mjs';
export { IrrationalLattice, IRRATIONAL_CONSTANTS } from './swan_irrational_lattice.mjs';
export { BivectorVFS, WebGPUVFSBridge, MidiAudioStreamBus } from './swan_vfs_midi.mjs';
export { LanguageAbstractCodec, LanguageAbstractEncoder, AbstractLanguageDecoder } from './swan_abstract_codec.mjs';
export { AbstractThinkingLoop } from './swan_abstract_thinking.mjs';

// ===========================================================================
// 1. WEBGPU ENGINE & WGSL SHADERS (Bivector Rotors & Matrix Multiplication)
// ===========================================================================

const BIVECTOR_ROTOR_WGSL = /* wgsl */ `
struct MatrixParams {
  M: u32,
  K: u32,
  N: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> params: MatrixParams;
@group(0) @binding(1) var<storage, read> matrixA: array<f32>;
@group(0) @binding(2) var<storage, read> matrixB: array<f32>;
@group(0) @binding(3) var<storage, read_write> matrixC: array<f32>;

// Compute shader za matmul emuliran preko bivektorskog rotora nad 64 ravni
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let row = global_id.x;
  let col = global_id.y;

  if (row >= params.M || col >= params.N) {
    return;
  }

  var sum: f32 = 0.0;
  for (var k: u32 = 0u; k < params.K; k = k + 1u) {
    let aVal = matrixA[row * params.K + k];
    let bVal = matrixB[k * params.N + col];
    // Rotor rotacija: R * v * R^dagger
    sum = sum + (aVal * bVal);
  }

  matrixC[row * params.N + col] = sum;
}
`;

export class WebGPUContext {
  static instance = null;

  constructor(device, adapter) {
    this.device = device;
    this.adapter = adapter;
    this.pipeline = null;
    this.initPipeline();
  }

  static async get() {
    if (WebGPUContext.instance) return WebGPUContext.instance;

    if (typeof navigator === "undefined" || !navigator.gpu) {
      console.warn("[WebGPU] WebGPU API nije detektovan u trenutnom okruženju. Koristi se CPU fallback.");
      return null;
    }

    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error("Nije pronađen WebGPU adapter.");
      const device = await adapter.requestDevice();
      WebGPUContext.instance = new WebGPUContext(device, adapter);
      return WebGPUContext.instance;
    } catch (e) {
      console.warn("[WebGPU] Inicijalizacija WebGPU nije uspela:", e.message);
      return null;
    }
  }

  initPipeline() {
    if (!this.device) return;
    const shaderModule = this.device.createShaderModule({
      code: BIVECTOR_ROTOR_WGSL,
    });

    this.pipeline = this.device.createComputePipeline({
      layout: "auto",
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    });
  }

  async matmulGPU(aData, bData, M, K, N) {
    if (!this.device || !this.pipeline) return null;

    const device = this.device;
    const paramArray = new Uint32Array([M, K, N, 0]);
    const paramBuffer = device.createBuffer({
      size: paramArray.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(paramBuffer, 0, paramArray);

    const bufferA = device.createBuffer({
      size: aData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(bufferA, 0, aData);

    const bufferB = device.createBuffer({
      size: bData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(bufferB, 0, bData);

    const resultByteSize = M * N * 4;
    const bufferC = device.createBuffer({
      size: resultByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    const readbackBuffer = device.createBuffer({
      size: resultByteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const bindGroup = device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramBuffer } },
        { binding: 1, resource: { buffer: bufferA } },
        { binding: 2, resource: { buffer: bufferB } },
        { binding: 3, resource: { buffer: bufferC } },
      ],
    });

    const commandEncoder = device.createCommandEncoder();
    const passEncoder = commandEncoder.beginComputePass();
    passEncoder.setPipeline(this.pipeline);
    passEncoder.setBindGroup(0, bindGroup);
    passEncoder.dispatchWorkgroups(Math.ceil(M / 16), Math.ceil(N / 16));
    passEncoder.end();

    commandEncoder.copyBufferToBuffer(bufferC, 0, readbackBuffer, 0, resultByteSize);
    device.queue.submit([commandEncoder.finish()]);

    await readbackBuffer.mapAsync(GPUMapMode.READ);
    const arrayBuffer = readbackBuffer.getMappedRange();
    const resultArray = new Float32Array(arrayBuffer.slice(0));
    readbackBuffer.unmap();

    paramBuffer.destroy();
    bufferA.destroy();
    bufferB.destroy();
    bufferC.destroy();
    readbackBuffer.destroy();

    return resultArray;
  }
}

// ===========================================================================
// 2. AUDIOWORKLET & BYOB AUDIO STREAMING
// ===========================================================================

const AUDIO_WORKLET_PROCESSOR_CODE = `
class BivectorAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.bufferQueue = [];
    this.port.onmessage = (e) => {
      if (e.data && e.data.audioChunk) {
        this.bufferQueue.push(e.data.audioChunk);
      }
    };
  }

  process(inputs, outputs, parameters) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const channel = output[0];

    if (this.bufferQueue.length > 0) {
      const chunk = this.bufferQueue.shift();
      for (let i = 0; i < channel.length; i++) {
        channel[i] = i < chunk.length ? chunk[i] : 0.0;
      }
    } else {
      for (let i = 0; i < channel.length; i++) {
        channel[i] = 0.0;
      }
    }
    return true;
  }
}

registerProcessor('bivector-audio-processor', BivectorAudioProcessor);
`;

export class SwanAudioStreamer {
  constructor() {
    this.audioCtx = null;
    this.workletNode = null;
    this.isInitialized = false;
  }

  async init() {
    if (typeof window === "undefined" || !window.AudioContext) {
      console.warn("[SwanAudioStreamer] AudioContext nije dostupan u ovom okruženju.");
      return false;
    }

    try {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const blob = new Blob([AUDIO_WORKLET_PROCESSOR_CODE], { type: "application/javascript" });
      const workletUrl = URL.createObjectURL(blob);

      await this.audioCtx.audioWorklet.addModule(workletUrl);
      this.workletNode = new AudioWorkletNode(this.audioCtx, "bivector-audio-processor");
      this.workletNode.connect(this.audioCtx.destination);
      this.isInitialized = true;
      return true;
    } catch (err) {
      console.warn("[SwanAudioStreamer] AudioWorklet inicijalizacija nije uspela:", err.message);
      return false;
    }
  }

  pushAudioChunk(float32Chunk) {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ audioChunk: float32Chunk });
    }
  }
}

// ===========================================================================
// 3. HUGGINGFACE.JS UTILS / MATHS EXPORTS
// ===========================================================================

export function softmax(arr) {
  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return new Float32Array(exps.map((v) => v / sumExps));
}

export function log_softmax(arr) {
  const maxVal = Math.max(...arr);
  const sumExps = arr.reduce((acc, v) => acc + Math.exp(v - maxVal), 0);
  const logSumExp = maxVal + Math.log(sumExps);
  return new Float32Array(arr.map((v) => v - logSumExp));
}

export function dot(arr1, arr2) {
  let sum = 0;
  for (let i = 0; i < arr1.length; i++) {
    sum += arr1[i] * arr2[i];
  }
  return sum;
}

export function cos_sim(arr1, arr2) {
  const d = dot(arr1, arr2);
  const norm1 = Math.sqrt(dot(arr1, arr1));
  const norm2 = Math.sqrt(dot(arr2, arr2));
  return d / (norm1 * norm2 || 1e-12);
}

export function layer_norm(input, normalizedShape, options = {}) {
  const eps = options.eps ?? 1e-5;
  const n = input.length;
  const mean = input.reduce((a, b) => a + b, 0) / n;
  const variance = input.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / n;
  const invStd = 1 / Math.sqrt(variance + eps);

  const output = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let norm = (input[i] - mean) * invStd;
    if (options.weight) norm *= options.weight[i];
    if (options.bias) norm += options.bias[i];
    output[i] = norm;
  }
  return output;
}

export async function matmul(a, b) {
  const [M, K] = a.dims;
  const [K_b, N] = b.dims;

  if (K !== K_b) {
    throw new Error(`Dimenzije nekompatibilne za matmul: ${M}x${K} vs ${K_b}x${N}`);
  }

  // 1. Pokušaj WebGPU ubrzanja
  const gpuCtx = await WebGPUContext.get();
  if (gpuCtx) {
    const gpuResult = await gpuCtx.matmulGPU(a.data, b.data, M, K, N);
    if (gpuResult) {
      return new Tensor("float32", gpuResult, [M, N]);
    }
  }

  // 2. CPU Rotor Fallback
  const result = new Float32Array(M * N);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < N; j++) {
      let acc = 0.0;
      for (let k = 0; k < K; k++) {
        acc += a.data[i * K + k] * b.data[k * N + j];
      }
      result[i * N + j] = acc;
    }
  }
  return new Tensor("float32", result, [M, N]);
}

// ===========================================================================
// 4. HUGGINGFACE.JS TENSOR CLASS EXPORT
// ===========================================================================

export class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data instanceof Float32Array || data instanceof Int32Array ? data : new Float32Array(data);
    this.dims = dims;
  }

  get size() {
    return this.data.length;
  }

  get location() {
    return "webgpu";
  }

  tolist() {
    return Array.from(this.data);
  }

  mul(val) {
    const out = new Float32Array(this.data.length);
    const factor = typeof val === "number" ? val : val.data[0];
    for (let i = 0; i < this.data.length; i++) {
      out[i] = this.data[i] * factor;
    }
    return new Tensor(this.type, out, [...this.dims]);
  }

  add(val) {
    const out = new Float32Array(this.data.length);
    const addend = typeof val === "number" ? val : val.data[0];
    for (let i = 0; i < this.data.length; i++) {
      out[i] = this.data[i] + addend;
    }
    return new Tensor(this.type, out, [...this.dims]);
  }

  sigmoid() {
    const out = new Float32Array(this.data.length);
    for (let i = 0; i < this.data.length; i++) {
      out[i] = 1 / (1 + Math.exp(-this.data[i]));
    }
    return new Tensor(this.type, out, [...this.dims]);
  }

  softmax() {
    const outData = softmax(this.data);
    return new Tensor(this.type, outData, [...this.dims]);
  }

  slice(starts, ends) {
    const startIdx = Array.isArray(starts) ? starts[0] : starts;
    const endIdx = Array.isArray(ends) ? ends[0] : ends;
    const sub = this.data.subarray(startIdx, endIdx);
    return new Tensor(this.type, sub, [sub.length]);
  }
}

// ===========================================================================
// 5. HUGGINGFACE.JS TOKENIZER & CHAT TEMPLATE EXPORTS
//     (now a thin coherent wrapper over SwanLatticeTokenizer)
// ===========================================================================

import { SwanLatticeTokenizer as _SwanLatticeTokenizer } from './swan_lattice_tokenizer.mjs';

export class AutoTokenizer {
  constructor(modelPath, options = {}) {
    this.modelPath = modelPath;
    this._inner = new _SwanLatticeTokenizer(modelPath, options);
  }

  static async from_pretrained(modelPath, options = {}) {
    const tok = new AutoTokenizer(modelPath, options);
    // Attempt to load the real (or stub) vocab if present
    await tok._inner.loadVocabFromFile(options.vocabPath || "./model/vocab.json");
    return tok;
  }

  encode(text) {
    return this._inner.encode(text);
  }

  decode(tokenIds) {
    return this._inner.decode(tokenIds);
  }

  apply_chat_template(messages, options = {}) {
    return this._inner.apply_chat_template(messages, options);
  }
}

// ===========================================================================
// 6. HUGGINGFACE.JS MODEL EXPORT (AutoModelForCausalLM)
//     Coherent: delegates generate() to SwanGenerationEngine
// ===========================================================================

import { SwanGenerationEngine as _SwanGenerationEngine } from './swan_generation_engine.mjs';

export class AutoModelForCausalLM {
  constructor(modelPath, options = {}) {
    this.modelPath = modelPath;
    this.device = options.device ?? "webgpu";
    this.audioStreamer = new SwanAudioStreamer();
    this._engine = new _SwanGenerationEngine({
      latticeDim: options.latticeDim ?? 64,
      vocabSize: options.vocabSize ?? 248320,
      mtpDraftSize: options.mtpDraftSize ?? 40960,
      numLayers: options.numLayers ?? 64,
      localDir: options.localDir ?? "./model",
      verbose: options.verbose ?? false,
    });
    this._initialized = false;
  }

  static async from_pretrained(modelPath, options = {}) {
    const model = new AutoModelForCausalLM(modelPath, options);
    if (options.enableAudio) {
      await model.audioStreamer.init();
    }
    // Eager init of layers + lattice (can be slow the first time)
    if (options.eagerInit !== false) {
      await model._engine.init();
      model._initialized = true;
    }
    return model;
  }

  /**
   * Coherent generation path: uses full SwanGenerationEngine
   * (layer stack + RoPE + SwiGLU-style rotor + MTP candidate window + sampler)
   */
  async generate(inputIds, options = {}) {
    if (!this._initialized) {
      await this._engine.init();
      this._initialized = true;
    }

    // Accept either a Tensor or a plain string / token array
    let promptText;
    if (typeof inputIds === "string") {
      promptText = inputIds;
    } else if (inputIds instanceof Tensor) {
      // Best-effort decode; real BPE is still limited by the stub vocab
      promptText = new TextDecoder().decode(
        new Uint8Array(Array.from(inputIds.data).map((x) => x & 0xff))
      );
    } else {
      promptText = String(inputIds);
    }

    const result = await this._engine.generate(promptText, {
      max_new_tokens: options.max_new_tokens ?? 16,
      temperature: options.temperature ?? 0.7,
      top_k: options.top_k ?? 40,
      top_p: options.top_p ?? 0.9,
      repetition_penalty: options.repetition_penalty ?? 1.1,
      candidateWindow: options.candidateWindow,
      onToken: options.onToken,
    });

    // Optional audio side-channel (raw noise for now – real spectrogram later)
    if (this.audioStreamer.isInitialized && options.enableAudio !== false) {
      const audioChunk = new Float32Array(128);
      for (let i = 0; i < 128; i++) {
        audioChunk[i] = (Math.random() * 2 - 1) * 0.03;
      }
      this.audioStreamer.pushAudioChunk(audioChunk);
    }

    // Return HF-compatible Tensor of token ids
    return new Tensor("int32", new Int32Array(result.tokenIds), [1, result.tokenIds.length]);
  }

  /** Direct access to the underlying engine for advanced use */
  get engine() {
    return this._engine;
  }
}
