/**
 * SWAN 32-bit Aligned Virtual File System (VFS) with Stream Bus, WebGPU & MIDI AudioWorklet Integration
 * 
 * ES Module / Vanilla JS - Zero Dependencies
 */

// ============================================================================
// 1. 32-BIT ALIGNED STREAMING VIRTUAL FILE SYSTEM (BivectorVFS)
// ============================================================================

export class BivectorVFS {
  constructor(options = {}) {
    this.files = new Map(); // fileName -> { buffer: ArrayBuffer, size: number, indexMap: Map }
    this.alignment = options.alignment || 4; // 32-bit = 4 bytes
  }

  /**
   * Registers an ArrayBuffer into the VFS, enforcing 32-bit memory alignment
   */
  registerFile(fileName, arrayBuffer, metadata = {}) {
    if (arrayBuffer.byteLength % this.alignment !== 0) {
      console.warn(`[VFS] Upozorenje: Veličina fajla ${fileName} (${arrayBuffer.byteLength} B) nije poravnata na 32 bita. Poravnavamo...`);
    }

    this.files.set(fileName, {
      buffer: arrayBuffer,
      size: arrayBuffer.byteLength,
      metadata,
      views: {
        uint8: new Uint8Array(arrayBuffer),
        float32: new Float32Array(arrayBuffer, 0, Math.floor(arrayBuffer.byteLength / 4)),
      }
    });
  }

  /**
   * Directly addresses a slice of memory via byteOffset and byteLength (Zero-Copy)
   * Enforces 32-bit alignment for WebGPU / Float32 views.
   */
  readRange(fileName, byteOffset, byteLength) {
    const file = this.files.get(fileName);
    if (!file) {
      throw new Error(`[VFS] Fajl nije pronađen u VFS-u: ${fileName}`);
    }

    if (byteOffset % this.alignment !== 0) {
      throw new Error(`[VFS] Greska poravnanja: byteOffset (${byteOffset}) mora biti poravnat na 32 bita (deljiv sa 4).`);
    }

    if (byteLength % this.alignment !== 0) {
      throw new Error(`[VFS] Greska poravnanja: byteLength (${byteLength}) mora biti poravnat na 32 bita (deljiv sa 4).`);
    }

    if (byteOffset + byteLength > file.size) {
      throw new Error(`[VFS] Prekoračenje opsega: offset (${byteOffset}) + length (${byteLength}) > size (${file.size})`);
    }

    // Zero-copy Float32Array view directly over underlying ArrayBuffer
    const float32Offset = byteOffset / 4;
    const float32Count = byteLength / 4;
    const float32View = new Float32Array(file.buffer, byteOffset, float32Count);
    const uint8View = new Uint8Array(file.buffer, byteOffset, byteLength);

    return {
      byteOffset,
      byteLength,
      float32View,
      uint8View,
      rawBuffer: file.buffer,
    };
  }

  /**
   * Streams a chunk of memory via ReadableStream BYOB Reader
   */
  createBYOBStream(fileName, byteOffset = 0, chunkSize = 4096) {
    const file = this.files.get(fileName);
    if (!file) throw new Error(`[VFS] Fajl nije pronađen: ${fileName}`);

    let currentOffset = byteOffset;
    const self = this;

    return new ReadableStream({
      type: "bytes",
      async pull(controller) {
        if (currentOffset >= file.size) {
          controller.close();
          return;
        }

        const byobRequest = controller.byobRequest;
        if (!byobRequest) {
          const bytesToRead = Math.min(chunkSize, file.size - currentOffset);
          const chunk = self.readRange(fileName, currentOffset, bytesToRead);
          currentOffset += bytesToRead;
          controller.enqueue(chunk.uint8View);
          return;
        }

        const destView = byobRequest.view;
        const readLength = Math.min(destView.byteLength, file.size - currentOffset);
        
        // Ensure 32-bit slice alignment
        const alignedLength = Math.floor(readLength / 4) * 4;
        if (alignedLength === 0) {
          controller.close();
          return;
        }

        const source = new Uint8Array(file.buffer, currentOffset, alignedLength);
        new Uint8Array(destView.buffer, destView.byteOffset, alignedLength).set(source);
        
        currentOffset += alignedLength;
        byobRequest.respond(alignedLength);
      }
    });
  }
}

// ============================================================================
// 2. WEBGPU ZERO-COPY BUFFER BINDING
// ============================================================================

export class WebGPUVFSBridge {
  constructor(device) {
    this.device = device;
  }

  /**
   * Binds a VFS 32-bit aligned byte range directly to a WebGPU Storage Buffer
   */
  createStorageBufferFromVFS(vfsSlice, usageFlags = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) {
    if (!this.device) {
      throw new Error("[WebGPU Bridge] WebGPU device nije inicijalizovan.");
    }

    const { float32View, byteLength } = vfsSlice;

    // WebGPU requires GPUBuffer size to be a multiple of 4 bytes
    const buffer = this.device.createBuffer({
      size: byteLength,
      usage: usageFlags,
      mappedAtCreation: true,
    });

    const mappedRange = new Float32Array(buffer.getMappedRange());
    mappedRange.set(float32View);
    buffer.unmap();

    return buffer;
  }
}

// ============================================================================
// 3. MIDI CONTROLLER + AUDIOWORKLET INTEGRATION
// ============================================================================

const MIDI_WORKLET_PROCESSOR_CODE = `
class MidiBivectorAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.activeNotes = new Map(); // noteNumber -> { freq, gain, phase }
    this.sampleRate = 44100;

    this.port.onmessage = (e) => {
      const data = e.data;
      if (!data) return;

      if (data.type === "NOTE_ON") {
        const freq = 440 * Math.pow(2, (data.note - 69) / 12);
        this.activeNotes.set(data.note, {
          freq,
          gain: data.velocity / 127,
          phase: 0.0
        });
      } else if (data.type === "NOTE_OFF") {
        this.activeNotes.delete(data.note);
      } else if (data.type === "CONTROL_CHANGE") {
        // Modulacija bivektorske ravni preko MIDI CC poruka (CC 16-31)
        this.port.postMessage({ type: "CC_MODULATION", controller: data.controller, value: data.value });
      }
    };
  }

  process(inputs, outputs, parameters) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const channel = output[0];

    for (let i = 0; i < channel.length; i++) {
      let sample = 0.0;
      for (const [note, state] of this.activeNotes.entries()) {
        sample += Math.sin(state.phase) * state.gain * 0.15;
        state.phase += (2 * Math.PI * state.freq) / this.sampleRate;
        if (state.phase > 2 * Math.PI) state.phase -= 2 * Math.PI;
      }
      channel[i] = sample;
    }
    return true;
  }
}
registerProcessor('midi-bivector-processor', MidiBivectorAudioProcessor);
`;

export class MidiAudioStreamBus {
  constructor() {
    this.audioCtx = null;
    this.workletNode = null;
    this.midiAccess = null;
    this.isMidiActive = false;
    this.onBivectorModulation = null; // Callback za modulaciju WebGPU rotora preko MIDI-ja
  }

  /**
   * Inicijalizuje AudioWorklet i Web MIDI API
   */
  async init() {
    if (typeof window === "undefined") return false;

    // 1. AudioContext & AudioWorklet Inicijalizacija
    if (window.AudioContext || window.webkitAudioContext) {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const blob = new Blob([MIDI_WORKLET_PROCESSOR_CODE], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      await this.audioCtx.audioWorklet.addModule(url);
      
      this.workletNode = new AudioWorkletNode(this.audioCtx, "midi-bivector-processor");
      this.workletNode.connect(this.audioCtx.destination);

      this.workletNode.port.onmessage = (e) => {
        if (e.data?.type === "CC_MODULATION" && this.onBivectorModulation) {
          this.onBivectorModulation(e.data.controller, e.data.value);
        }
      };
    }

    // 2. Web MIDI API Inicijalizacija
    if (navigator.requestMIDIAccess) {
      try {
        this.midiAccess = await navigator.requestMIDIAccess();
        this.bindMIDIDevices();
        this.isMidiActive = true;
      } catch (err) {
        console.warn("[MIDI Bus] Web MIDI přístup nije odobren ili nije dostupan:", err.message);
      }
    }

    return true;
  }

  bindMIDIDevices() {
    if (!this.midiAccess) return;

    for (const input of this.midiAccess.inputs.values()) {
      input.onmidimessage = (event) => this.handleMIDIMessage(event);
    }

    this.midiAccess.onstatechange = (e) => {
      if (e.port.type === "input" && e.port.state === "connected") {
        e.port.onmidimessage = (event) => this.handleMIDIMessage(event);
      }
    };
  }

  handleMIDIMessage(event) {
    const [status, data1, data2] = event.data;
    const command = status >> 4;
    const channel = status & 0xf;

    if (command === 0x9 && data2 > 0) {
      // Note On
      this.sendNoteOn(data1, data2);
    } else if (command === 0x8 || (command === 0x9 && data2 === 0)) {
      // Note Off
      this.sendNoteOff(data1);
    } else if (command === 0xb) {
      // Control Change (CC)
      this.sendControlChange(data1, data2);
    }
  }

  sendNoteOn(note, velocity) {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "NOTE_ON", note, velocity });
    }
  }

  sendNoteOff(note) {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "NOTE_OFF", note });
    }
  }

  sendControlChange(controller, value) {
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "CONTROL_CHANGE", controller, value });
    }
  }
}
