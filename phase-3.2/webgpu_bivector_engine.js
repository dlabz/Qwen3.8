// webgpu_bivector_engine.js — Phase 3.2 WebGPU Runner
// Corrected for disjoint planes + norm preservation

export class WebGPUBivectorEngine {
    constructor(dim = 5120, numPlanes = 64) {
        this.dim = dim;
        this.numPlanes = numPlanes;
        this.device = null;
        this.pipeline = null;
        this.bindGroup = null;

        this.stateBuffer = null;
        this.planesBuffer = null;
        this.paramsBuffer = null;
        this.readbackBuffer = null;
    }

    async init(shaderSource) {
        if (!navigator.gpu) {
            throw new Error("WebGPU nije podržan u ovom browseru.");
        }

        const adapter = await navigator.gpu.requestAdapter({
            powerPreference: "high-performance"
        });
        if (!adapter) throw new Error("Nema dostupnog GPU adaptera.");

        this.device = await adapter.requestDevice();

        // State vector (5120 × f32)
        const stateByteSize = this.dim * 4;
        this.stateBuffer = this.device.createBuffer({
            size: stateByteSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        });

        this.readbackBuffer = this.device.createBuffer({
            size: stateByteSize,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
        });

        // BivectorPlane = 16 bytes (u32,u32,f32,u32)
        const planesByteSize = this.numPlanes * 16;
        this.planesBuffer = this.device.createBuffer({
            size: planesByteSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });

        // EngineParams = 16 bytes
        this.paramsBuffer = this.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        });

        const shaderModule = this.device.createShaderModule({ code: shaderSource });
        this.pipeline = this.device.createComputePipeline({
            layout: "auto",
            compute: {
                module: shaderModule,
                entryPoint: "main"
            }
        });

        this.bindGroup = this.device.createBindGroup({
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.stateBuffer } },
                { binding: 1, resource: { buffer: this.planesBuffer } },
                { binding: 2, resource: { buffer: this.paramsBuffer } }
            ]
        });

        return true;
    }

    async executePass(inputState, planesData, useBitFlip = false, doReadback = true) {
        if (!(inputState instanceof Float32Array) || inputState.length !== this.dim) {
            throw new Error(`inputState mora biti Float32Array dužine ${this.dim}`);
        }

        this.device.queue.writeBuffer(this.stateBuffer, 0, inputState);
        this.device.queue.writeBuffer(this.planesBuffer, 0, planesData);

        const paramsData = new Uint32Array([this.dim, this.numPlanes, useBitFlip ? 1 : 0, 0]);
        this.device.queue.writeBuffer(this.paramsBuffer, 0, paramsData);

        const encoder = this.device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.dispatchWorkgroups(1);
        pass.end();

        if (doReadback) {
            encoder.copyBufferToBuffer(
                this.stateBuffer, 0,
                this.readbackBuffer, 0,
                this.dim * 4
            );
        }

        this.device.queue.submit([encoder.finish()]);

        if (!doReadback) {
            await this.device.queue.onSubmittedWorkDone();
            return null;
        }

        await this.readbackBuffer.mapAsync(GPUMapMode.READ);
        const mapped = this.readbackBuffer.getMappedRange();
        const result = new Float32Array(mapped.slice(0));
        this.readbackBuffer.unmap();
        return result;
    }

    destroy() {
        this.stateBuffer?.destroy();
        this.planesBuffer?.destroy();
        this.paramsBuffer?.destroy();
        this.readbackBuffer?.destroy();
        this.device?.destroy();
    }
}

export function generateDisjointPlanes(dim = 5120, numPlanes = 64, seed = 42) {
    let s = seed >>> 0;
    const rand = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 0x100000000;
    };

    const used = new Set();
    const planes = [];

    for (let p = 0; p < numPlanes; p++) {
        let i, j;
        do {
            i = Math.floor(rand() * dim);
        } while (used.has(i));
        used.add(i);

        do {
            j = Math.floor(rand() * dim);
        } while (used.has(j) || j === i);
        used.add(j);

        const theta = (rand() * 2 - 1) * 0.35;
        const phase = Math.floor(rand() * 4);

        planes.push({ i, j, theta, phase });
    }

    const buf = new ArrayBuffer(numPlanes * 16);
    const view = new DataView(buf);
    for (let k = 0; k < numPlanes; k++) {
        const off = k * 16;
        const pl = planes[k];
        view.setUint32(off + 0, pl.i, true);
        view.setUint32(off + 4, pl.j, true);
        view.setFloat32(off + 8, pl.theta, true);
        view.setUint32(off + 12, pl.phase, true);
    }

    return { planes, packed: buf };
}

export function randomUnitState(dim = 5120, seed = 123) {
    let s = seed >>> 0;
    const rand = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return s / 0x100000000 * 2 - 1;
    };

    const v = new Float32Array(dim);
    let sumSq = 0;
    for (let i = 0; i < dim; i++) {
        v[i] = rand();
        sumSq += v[i] * v[i];
    }
    const inv = 1 / Math.sqrt(sumSq);
    for (let i = 0; i < dim; i++) v[i] *= inv;
    return v;
}

export function computeNorm(v) {
    let s = 0;
    for (let i = 0; i < v.length; i++) s += v[i] * v[i];
    return Math.sqrt(s);
}
