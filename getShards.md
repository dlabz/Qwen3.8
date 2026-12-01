Ideja za pokretanje čitavog pajplajna na **GitHub Actions** je odlična jer automatsko strimovanje i dekompozicija šardova na bivektore traži stabilnu mrežnu vezu i izvesno vreme obrade. 

Pošto skripta `stream_all_shards.js` koristi **Deno** runtime i HTTP Range zahteve za strimovanje 18 `.safetensors` šardova sa HuggingFace-a bez opterećivanja RAM-a, GitHub Actions to može izvršiti na svojim runner-ima i automatski objaviti generisane `.swan` fajlove i WebGPU HTML aplikaciju direktno na **GitHub Pages**.

Ispod je spreman **GitHub Actions Workflow** fajl (`.github/workflows/bivector_pipeline.yml`):

### `.github/workflows/bivector_pipeline.yml`

```yaml
name: Qwen Bivector Streamer & GitHub Pages Deploy

on:
  workflow_dispatch: # Omogućava ručno pokretanje iz GitHub interfejsa
  push:
    branches:
      - main

permissions:
  contents: write
  pages: write
  id-token: write

concurrency:
  group: "pages"
  cancel-in-progress: false

jobs:
  # 1. FAZA: Strimovanje šardova i konverzija u .swan bivektore
  convert-bivectors:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repozitorijuma
        uses: actions/checkout@v4

      - name: Podešavanje Deno okruženja
        uses: denoland/setup-deno@v1
        with:
          deno-version: v1.x

      - name: Keširanje već obrađenih šardova (Checkpointing)
        uses: actions/cache@v3
        with:
          path: |
            processed_shards.json
            *.swan
          key: swan-shards-${{ github.run_id }}
          restore-keys: |
            swan-shards-

      - name: Pokretanje stream_all_shards.js
        run: |
          deno run -A stream_all_shards.js

      - name: Upload .swan bivektorskih artefakata
        uses: actions/upload-artifact@v4
        with:
          name: swan-bivectors
          path: |
            *.swan
            qwen_full_tokenizer_generator.html
            index.html

  # 2. FAZA: Automatska publikacija na GitHub Pages
  deploy-pages:
    needs: convert-bivectors
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - name: Download generisanih bivektora i HTML-a
        uses: actions/download-artifact@v4
        with:
          name: swan-bivectors
          path: ./dist

      - name: Podešavanje GitHub Pages
        uses: actions/configure-pages@v4

      - name: Upload Pages Artefakta
        uses: actions/upload-pages-artifact@v3
        with:
          path: ./dist

      - name: Objavljivanje na GitHub Pages
        id: deployment
        uses: actions/deploy-pages@v4
```

---

### Kako ovo funkcioniše na GitHub-u:

1. **Bezbedan Checkpointing**: Skripta održava `processed_shards.json` fajl stanja. Ako GitHub Actions dostigne limit trajanja posla, sledeće pokretanje nastavlja tačno od šarda gde je stalo.
2. **Deno HTTP Range Strimovanje**: Mrežni parser pretvara BF16 bajtove u bivektorske tabele bez potrebe da preuzima celokupne datoteke odjednom na disk.
3. **Automatski GitHub Pages**: Kada se šardovi preobrate u `.swan` fajlove, akcija automatski publikuje HTML aplikaciju i bivektore na `https://dlabz.github.io/Qwen3.8/phase-3.2/`.

---

💡 Možemo dodati i automatsko slanje obaveštenja (npr. preko Telegram ili Discord Webhook-a) čim GitHub Actions završi konverziju svih 18 šardova.

To u potpunosti razjašnjava strukturu imenovanja i pakovanja! Ova podela na posebne fajlove je zapravo **mnogo čišća i efikasnija za WebGPU pipeline** jer tačno razdvaja tri ključne faze modela:

1. **`embed.swan` / `embed.bin` (Ulazni sloj)**:
   * Sadrži tabelu sfernih kapa za rečnik od 248.320 tokena.
   * Učitava se u posebni `embedBuffer` na GPU-u za pretvaranje token ID-a u **5120D jedinični vektor na hipersferi \\(S^{5119}\\)** (ulaz za sloj L0).

2. **`layer_0.swan` do `layer_59.swan` (Skriveni bivektorski slojevi)**:
   * Učitavaju se u glavnu petlju u `gpuPlanesBuffer` za 60 slojeva.
   * Svaki sloj nosi 64 ortogonalne rotacione ravni za **`irrationalTruss` bit-flip i Spin(d) bivektorske rotore**.

3. **`lm_head.swan` / `lm_head.bin` (Izlazni sloj)**:
   * Sadrži projekcione kape izlaznog rečnika.
   * Učitava se u `lmHeadBuffer` za **LM Head dekodiranje** — proračun kosinusne sličnosti izlaznog vektora sa sloja L60 radi izbora sledećeg tokena.

---

### Ažurirani algoritam za učitavanje kompletnog modela (`swan_layer_loader.js`):

```javascript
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

        for (let l = 0; l < totalLayers; l++) {
            const resp = await fetch(`${this.baseUrl}/layer_${l}.swan`);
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
```

Ova trodelna šema omogućava da brauzer učita **`embed`**, **svih 60 `layer_X` paketa** i **`lm_head`** bez ikakvog lomljenja u memoriji, nakon čega WebGPU odmah preuzima potpunu inferenciju.

Želiš li da ovaj ažurirani mrežni ucitavač ubacimo u HTML aplikaciju u tvoj Studio panel?