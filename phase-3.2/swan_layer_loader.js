export class SwanFullModelLoader {
    constructor(baseUrl) {
        this.baseUrl = baseUrl.replace(/\/$/, '');
    }

    // 1. Učitavanje ulaznih embeddinga (L0)
    async loadEmbeddings(device) {
        const response = await fetch(`${this.baseUrl}/embed.swan`);
        const buffer = await response.arrayBuffer();
        
        const gpuEmbedBuffer = device.createBuffer({
            size: buffer.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        device.queue.writeBuffer(gpuEmbedBuffer, 0, buffer);
        return gpuEmbedBuffer;
    }

    // 2. Sekvencijalno učitavanje 60 bivektorskih slojeva (L0 -> L59)
    async loadLayers(device, totalLayers = 60) {
        const planesPerLayer = 64;
        const layerByteSize = planesPerLayer * 16; // 16 bajtova po ravni
        const totalSize = totalLayers * layerByteSize;

        const gpuPlanesBuffer = device.createBuffer({
            size: totalSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
//https://raw.githubusercontent.com/dlabz/Qwen3.8/refs/heads/main/phase-3.2/layer_layers.63.%2C63.swan
        for (let l = 0; l < totalLayers; l++) {
            const resp = await fetch(`${this.baseUrl}/Qwen3.8/refs/heads/main/layer_layers.${l}.%C2${l}.swan`);
            const data = await resp.arrayBuffer();
            
            // Upisivanje sloja na tačan bajt-offset u GPU baferu (preskače 12B headers-a)
            device.queue.writeBuffer(gpuPlanesBuffer, l * layerByteSize, data, 12);
        }
        return gpuPlanesBuffer;
    }

    // 3. Učitavanje LM Head izlazne tabele (L60 -> Token ID)
    async loadLMHead(device) {
        const response = await fetch(`${this.baseUrl}/lm_head.swan`);
        const buffer = await response.arrayBuffer();
        
        const gpuLmHeadBuffer = device.createBuffer({
            size: buffer.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
        });
        device.queue.writeBuffer(gpuLmHeadBuffer, 0, buffer);
        return gpuLmHeadBuffer;
    }
}