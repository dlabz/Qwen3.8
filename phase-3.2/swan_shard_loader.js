// swan_shard_loader.js — Chunked WebGPU Fetch Engine for .swan Bivector Shards
// Podržava GitHub Pages, HuggingFace i lokalne servere

export class SwanShardLoader {
    constructor(baseUrl, totalShards = 18, numLayers = 60) {
        this.baseUrl = baseUrl.replace(/\/$/, '');
        this.totalShards = totalShards;
        this.numLayers = numLayers;
        this.loadedShards = 0;
        this.layerMap = new Map(); // Karta slojeva i pripadajućih bivektora
    }
    // 1. STRIMOVANJE POJEDINAČNOG .SWAN ŠARDA DIREKTNO U WEBGPU BAFER
    async fetchShard(shardIndex, device, gpuPlanesBuffer, onProgress) {
        const shardUrl = `${this.baseUrl}/layer_layers.${String(shardIndex)}.%2C${String(shardIndex)}.swan`;
        console.log({shardUrl});
        try {
            const response = await fetch(shardUrl);
            if (!response.ok) {
                throw new Error(`Greška pri preuzimanju šarda ${shardIndex}: ${response.statusText}`);
            }

            const contentLength = +response.headers.get('Content-Length') || 0;
            const reader = response.body.getReader();
            let receivedLength = 0;
            const chunks = [];

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                chunks.push(value);
                receivedLength += value.length;

                if (onProgress && contentLength > 0) {
                    const percent = ((receivedLength / contentLength) * 100).toFixed(1);
                    onProgress(shardIndex, percent, receivedLength, contentLength);
                }
            }

            // Spajanje pristiglih bajtova u binarni niz
            const shardBuffer = new Uint8Array(receivedLength);
            let position = 0;
            for (const chunk of chunks) {
                shardBuffer.set(chunk, position);
                position += chunk.length;
            }

            // Parsiranje .swan zaglavlja (Magic: "SWAN", uint32 layerId, uint32 numPlanes)
            const view = new DataView(shardBuffer.buffer);
            const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
            
            if (magic !== 'SWAN') {
                throw new Error(`Neispravan .swan format u šardu ${shardIndex}`);
            }

            const layerId = view.getUint32(4, true);
            const numPlanes = view.getUint32(8, true);

            // 2. ZERO-COPY UPLOAD U WEBGPU BAFER (writeBuffer)
            // Bivektorske ravni počinju od 12. bajta
            const bivectorData = new Float32Array(shardBuffer.buffer, 12, numPlanes * 4);
            const offset = layerId * numPlanes * 16; // Byte offset za odgovarajući sloj

            device.queue.writeBuffer(gpuPlanesBuffer, offset, bivectorData);
            this.layerMap.set(layerId, { numPlanes, offset });
            this.loadedShards++;

            return { layerId, numPlanes };
        } catch (err) {
            console.error(`Neuspešno učitavanje šarda ${shardIndex}:`, err);
            throw err;
        }
    }

    // 2. PARALELNO STRIMOVANJE SVIH ŠARDOVA SA POZADINSKOM PROGRESOM
    async loadAllShards(device, gpuPlanesBuffer, onGlobalProgress) {
        console.log(`Započinjem strimovanje ${this.totalShards} šardova sa ${this.baseUrl}...`);
        
        for (let i = 1; i <= this.totalShards; i++) {
            await this.fetchShard(i, device, gpuPlanesBuffer, (idx, pct) => {
                if (onGlobalProgress) {
                    const totalPct = (((i - 1 + pct / 100) / this.totalShards) * 100).toFixed(1);
                    onGlobalProgress(i, pct, totalPct);
                }
            });
        }
        console.log("Svi bivektorski šardovi su uspešno učitani u WebGPU bafer!");
    }
}