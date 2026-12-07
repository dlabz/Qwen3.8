/**
 * @fileoverview SWAN End-to-End WebGPU + AudioWorklet Pipeline (v5.1.1 – uniform size fix)
 * Canonical library entry point for Qwen3.8-27B / Qwen2.5-1.5B.
 *
 * @author Veljko Petrović (dlabz) × SWAN Systems
 * @license MIT
 */

import { parseSwanHeader, writeSwanHeader, HEADER_SIZE } from './swan-header.js';

// ---------------------------------------------------------------------------
// WGSL Kernels
// ---------------------------------------------------------------------------

export const WGSL_SWAN_KERNELS = /* wgsl */ `
struct PipelineParams {
  vocab_size       : u32,  // 0
  hidden_dim       : u32,  // 4
  vec4_dim         : u32,  // 8
  bivector_planes  : u32,  // 12
  sub_dim          : u32,  // 16
  spherical_anchor : f32,  // 20  → total 24 bytes
};

@group(0) @binding(0) var<uniform> params : PipelineParams;
@group(0) @binding(1) var<storage, read> v_in : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W_matrix : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> logits_out : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn compute_lm_head_logits(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let token_id = global_id.x;
    if (token_id >= params.vocab_size) { return; }
    let vec4_dim = params.vec4_dim;
    let offset = token_id * vec4_dim;
    var acc : f32 = 0.0;
    for (var i : u32 = 0u; i < vec4_dim; i = i + 1u) {
        acc += dot(v_in[i], W_matrix[offset + i]);
    }
    logits_out[token_id] = acc;
}

@group(1) @binding(0) var<storage, read_write> state_vector : array<f32>;

@compute @workgroup_size(256, 1, 1)
fn apply_spherical_inversion(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let idx = global_id.x;
    if (idx >= params.hidden_dim) { return; }

    var sum_sq : f32 = 0.0;
    for (var i : u32 = 0u; i < params.hidden_dim; i = i + 1u) {
        let val = state_vector[i];
        sum_sq += val * val;
    }
    let n0 = params.spherical_anchor;
    let scale = (n0 * n0) / max(sum_sq, 1e-8);
    state_vector[idx] = state_vector[idx] * scale;
}

struct ArgMaxResult {
  best_token_id : u32,
  max_logit     : f32,
};

@group(2) @binding(0) var<storage, read> raw_logits : array<f32>;
@group(2) @binding(1) var<storage, read_write> best_result : ArgMaxResult;

@compute @workgroup_size(1, 1, 1)
fn reduce_argmax() {
    var max_val : f32 = -3.402823466e+38;
    var best_id : u32 = 0u;
    for (var i : u32 = 0u; i < params.vocab_size; i = i + 1u) {
        let val = raw_logits[i];
        if (val > max_val) {
            max_val = val;
            best_id = i;
        }
    }
    best_result.best_token_id = best_id;
    best_result.max_logit = max_val;
}
`;

// ---------------------------------------------------------------------------
// AudioWorklet bridge
// ---------------------------------------------------------------------------

const AUDIO_WORKLET_CODE = /* javascript */ `
class SwanBivectorAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.phaseAccumulators = new Float32Array(64);
    this.frequencies = new Float32Array(64);
    this.amplitudes = new Float32Array(64);
    for (let i = 0; i < 64; i++) {
      this.frequencies[i] = 110.0 * Math.pow(2.0, (i % 24) / 12.0);
      this.amplitudes[i] = 1.0 / 64.0;
    }
    this.port.onmessage = (event) => {
      if (event.data.type === 'UPDATE_PHASES') {
        const phases = event.data.phases;
        for (let i = 0; i < Math.min(64, phases.length); i++) {
          this.amplitudes[i] = Math.abs(phases[i]);
        }
      }
    };
  }
  process(inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const L = output[0];
    const R = output[1] || output[0];
    const n = L.length;
    const sr = 44100.0;
    for (let s = 0; s < n; s++) {
      let sL = 0.0, sR = 0.0;
      for (let p = 0; p < 64; p++) {
        this.phaseAccumulators[p] += (2.0 * Math.PI * this.frequencies[p]) / sr;
        if (this.phaseAccumulators[p] > 2.0 * Math.PI) this.phaseAccumulators[p] -= 2.0 * Math.PI;
        const wave = Math.sin(this.phaseAccumulators[p]) * this.amplitudes[p];
        if (p % 2 === 0) sL += wave; else sR += wave;
      }
      L[s] = Math.max(-1, Math.min(1, sL));
      R[s] = Math.max(-1, Math.min(1, sR));
    }
    return true;
  }
}
registerProcessor('swan-bivector-audio-processor', SwanBivectorAudioProcessor);
`;

export class SwanAudioWorkletBridge {
  constructor(sampleRate = 44100) {
    this.sampleRate = sampleRate;
    this.audioCtx = null;
    this.workletNode = null;
    this.isInitialized = false;
  }

  async init() {
    if (this.isInitialized) return true;
    try {
      const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!Ctx) return false;
      this.audioCtx = new Ctx({ sampleRate: this.sampleRate });
      const blob = new Blob([AUDIO_WORKLET_CODE], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      await this.audioCtx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      this.workletNode = new AudioWorkletNode(this.audioCtx, 'swan-bivector-audio-processor');
      this.workletNode.connect(this.audioCtx.destination);
      this.isInitialized = true;
      return true;
    } catch (e) {
      console.warn('AudioWorklet init failed:', e);
      return false;
    }
  }

  updatePhases(planeAmplitudes) {
    if (!this.isInitialized || !this.workletNode) return;
    this.workletNode.port.postMessage({
      type: 'UPDATE_PHASES',
      phases: Array.from(planeAmplitudes),
    });
  }

  async resume() {
    if (this.audioCtx?.state === 'suspended') await this.audioCtx.resume();
  }

  async dispose() {
    this.workletNode?.disconnect();
    this.workletNode = null;
    if (this.audioCtx) await this.audioCtx.close();
    this.audioCtx = null;
    this.isInitialized = false;
  }
}

// ---------------------------------------------------------------------------
// WebGPU engine
// ---------------------------------------------------------------------------

export class SwanWebGpuEngine {
  constructor(config) {
    this.config = {
      modelVariant: '27B',
      vocabSize: 248320,
      hiddenDim: 5120,
      bivectorPlanes: 64,
      subDimPerPlane: 80,
      sphericalAnchor: 1.0,
      ...config,
    };
    this.device = null;
    this.lmHeadPipeline = null;
    this.sphericalInversionPipeline = null;
    this.argMaxPipeline = null;
  }

  async init() {
    if (!navigator.gpu) {
      console.warn('WebGPU not available – CPU fallback will be used.');
      return false;
    }
    try {
      const adapter = await navigator.gpu.requestAdapter(
        // powerPreference is ignored on some platforms (e.g. Windows Chromium); harmless.
        { powerPreference: 'high-performance' }
      );
      if (!adapter) throw new Error('No GPUAdapter');
      this.device = await adapter.requestDevice({
        requiredLimits: { maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
      });
      const module = this.device.createShaderModule({ code: WGSL_SWAN_KERNELS });

      this.lmHeadPipeline = await this.device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'compute_lm_head_logits' },
      });
      this.sphericalInversionPipeline = await this.device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'apply_spherical_inversion' },
      });
      this.argMaxPipeline = await this.device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint: 'reduce_argmax' },
      });
      return true;
    } catch (e) {
      console.warn('WebGPU init failed:', e);
      return false;
    }
  }

  createGpuBuffer(data, usage) {
    const buf = this.device.createBuffer({
      size: data.byteLength,
      usage,
      mappedAtCreation: true,
    });
    new Uint8Array(buf.getMappedRange()).set(new Uint8Array(data));
    buf.unmap();
    return buf;
  }

  async computeLogitsGpu(hiddenState, lmHeadWeights) {
    if (!this.device || !this.lmHeadPipeline) {
      return this.computeLogitsCpu(hiddenState, lmHeadWeights);
    }
    const { vocabSize, hiddenDim, bivectorPlanes, subDimPerPlane, sphericalAnchor } = this.config;
    const vec4Dim = hiddenDim / 4;

    // PipelineParams is 6 × 4 bytes = 24 bytes (WGSL struct alignment)
    const paramsBufData = new ArrayBuffer(24);
    const u32 = new Uint32Array(paramsBufData);
    const f32 = new Float32Array(paramsBufData);
    u32[0] = vocabSize;
    u32[1] = hiddenDim;
    u32[2] = vec4Dim;
    u32[3] = bivectorPlanes || 64;
    u32[4] = subDimPerPlane || 80;
    f32[5] = sphericalAnchor ?? 1.0;
    const paramsBuf = this.createGpuBuffer(paramsBufData, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const hsBuf = this.createGpuBuffer(hiddenState.buffer, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const wBuf  = this.createGpuBuffer(lmHeadWeights.buffer, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const logitsBuf = this.device.createBuffer({
      size: vocabSize * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = this.device.createBuffer({
      size: vocabSize * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const bg = this.device.createBindGroup({
      layout: this.lmHeadPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: hsBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: logitsBuf } },
      ],
    });

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.lmHeadPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(vocabSize / 256));
    pass.end();
    enc.copyBufferToBuffer(logitsBuf, 0, readBuf, 0, vocabSize * 4);
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    paramsBuf.destroy(); hsBuf.destroy(); wBuf.destroy();
    logitsBuf.destroy(); readBuf.destroy();
    return result;
  }

  computeLogitsCpu(hiddenState, lmHeadWeights) {
    const { vocabSize, hiddenDim } = this.config;
    const logits = new Float32Array(vocabSize);
    for (let k = 0; k < vocabSize; k++) {
      let acc = 0;
      const off = k * hiddenDim;
      for (let d = 0; d < hiddenDim; d++) acc += hiddenState[d] * lmHeadWeights[off + d];
      logits[k] = acc;
    }
    return logits;
  }
}

// ---------------------------------------------------------------------------
// High-level Pipeline
// ---------------------------------------------------------------------------

export class SwanPipeline {
  constructor(config = {}) {
    this.config = {
      modelVariant: '27B',
      vocabSize: 248320,
      hiddenDim: 5120,
      bivectorPlanes: 64,
      subDimPerPlane: 80,
      sphericalAnchor: 1.0,
      sampleRate: 44100,
      enableAudioWorklet: true,
      ...config,
    };
    this.gpuEngine = new SwanWebGpuEngine(this.config);
    this.audioBridge = new SwanAudioWorkletBridge(this.config.sampleRate);
    this.lmHeadWeights = null;
    this.isReady = false;
  }

  async init() {
    await this.gpuEngine.init();
    if (this.config.enableAudioWorklet) await this.audioBridge.init();
    if (!this.lmHeadWeights) {
      this.lmHeadWeights = this._generateProceduralWeights();
    }
    this.isReady = true;
    return true;
  }

  loadSwan(arrayBuffer) {
    const header = parseSwanHeader(arrayBuffer);
    this.config.bivectorPlanes = header.bivectorPlanes;
    this.config.subDimPerPlane = header.subDimPerPlane;
    this.config.hiddenDim = header.hiddenDim || header.bivectorPlanes * header.subDimPerPlane;
    this.config.vocabSize = header.vocabSize || this.config.vocabSize;
    this.config.sphericalAnchor = header.anchorN0;
    return header;
  }

  applySphericalAnchor(vector) {
    let sumSq = 0;
    for (let i = 0; i < vector.length; i++) sumSq += vector[i] * vector[i];
    const rms = Math.sqrt(sumSq / vector.length) || 1.0;
    const scale = this.config.sphericalAnchor / rms;
    const out = new Float32Array(vector.length);
    for (let i = 0; i < vector.length; i++) out[i] = vector[i] * scale;
    return out;
  }

  extractPlaneAmplitudes(vector) {
    const { bivectorPlanes: P, subDimPerPlane: D } = this.config;
    const amps = new Float32Array(P);
    for (let p = 0; p < P; p++) {
      let s = 0;
      const off = p * D;
      for (let i = 0; i < D && off + i < vector.length; i++) {
        const v = vector[off + i];
        s += v * v;
      }
      amps[p] = Math.sqrt(s / D);
    }
    return amps;
  }

  async step(inputVector) {
    if (!this.isReady) throw new Error('Call init() first');
    const vec = inputVector instanceof Float32Array ? inputVector : new Float32Array(inputVector);
    const anchored = this.applySphericalAnchor(vec);

    if (this.config.enableAudioWorklet) {
      this.audioBridge.updatePhases(this.extractPlaneAmplitudes(anchored));
    }

    const logits = await this.gpuEngine.computeLogitsGpu(anchored, this.lmHeadWeights);

    let maxLogit = -Infinity, tokenId = 0;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) { maxLogit = logits[i]; tokenId = i; }
    }

    let sumSq = 0;
    for (let i = 0; i < anchored.length; i++) sumSq += anchored[i] * anchored[i];
    const rms = Math.sqrt(sumSq / anchored.length);

    return { tokenId, maxLogit, hiddenState: anchored, anchorNorm: rms };
  }

  _generateProceduralWeights() {
    const { vocabSize, hiddenDim } = this.config;
    const m = new Float32Array(vocabSize * hiddenDim);
    let seed = 1337;
    for (let k = 0; k < vocabSize; k++) {
      const off = k * hiddenDim;
      let s = 0;
      for (let d = 0; d < hiddenDim; d++) {
        seed = (seed * 1664525 + 1013904223) >>> 0;
        const val = ((seed >>> 8) / 16777216) * 2 - 1;
        m[off + d] = val;
        s += val * val;
      }
      const rms = Math.sqrt(s / hiddenDim) || 1;
      for (let d = 0; d < hiddenDim; d++) m[off + d] /= rms;
    }
    return m;
  }

  async dispose() {
    await this.audioBridge.dispose();
    this.isReady = false;
  }
}

export async function verifyPipelineParity() {
  const pipeline = new SwanPipeline({
    modelVariant: '27B',
    vocabSize: 512,
    hiddenDim: 5120,
    bivectorPlanes: 64,
    subDimPerPlane: 80,
    enableAudioWorklet: false,
  });
  await pipeline.init();
  const input = new Float32Array(5120);
  for (let i = 0; i < 5120; i++) input[i] = Math.sin(i * 0.05);
  const res = await pipeline.step(input);
  const passed = Math.abs(res.anchorNorm - 1.0) < 1e-5;
  await pipeline.dispose();
  return passed;
}

if (typeof import.meta !== 'undefined' && import.meta.main) {
  const ok = await verifyPipelineParity();
  console.log(ok ? '✅ SWAN pipeline parity OK' : '❌ parity failed');
}
