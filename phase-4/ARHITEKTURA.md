Arhitekturna Specifikacija i Tehnička Dokumentacija SWAN WebGPU Bivektorskog Motora

Ovaj dokument predstavlja kompletnu tehničku specifikaciju i inženjersku dokumentaciju za potpunu refaktorizaciju, reorganizaciju i determinističku implementaciju SWAN WebGPU Bivektorskog Motora. Specifikacija eliminiše zatečeni tehnički dug, zamenjuje nepraktični .swan format standardizovanim BMP teksturnim atlasima, i uspostavlja paralelnu magistralu zasnovanu na binarnim strimovima sa regulacijom pritiska (backpressure) i nultom alokacijom radne memorije (BYOB - Bring Your Own Buffer). Motor je dizajniran da obezbedi apsolutni numerički paritet i performanse identične referentnom Qwen3.8-27B modelom sa remote servera.

1. Pregled Sistemopske Arhitekture i Ciljevi Refaktorizacije

Dosadašnja implementacija motora patila je od organizacionog nereda u repozitorijumu (duplirani nazivi slojeva poput layer_layers.0.,0.swan, privremeni fajlovi Zone.Identifier, i ad-hoc JavaScript skriptovi sloppy_import_modular_swan.mjs), kao i od zavisnosti od spora i složena Kaitai Struct parsera (SWAN.ksy) koji je zahtevao parsiranje JSON kataloga i ručnu alokaciju float32 niza na JavaScript hipu.

Novi dizajn motora napušta monolitni pristup u korist magistrale izolovanih cevovodnih segmenata (pipeline bus architecture). Celokupna arhitektura zasnovana je na nativnim standardima Web platforme bez ikakvih eksternih zavisnosti ili build koraka:

* Vanilla JS (ES6+ ES Modules) sa strogom JSDoc tipizacijom.
* WebGPU API (WGSL) za masovno paralelno izračunavanje bivektorskih transformacija na GPU u 64 disjunktne ravni.
* AudioWorklet nit za nisko-latentni striming audio/PCM signala bez blokiranja UI niti.
* BMP RGBA32Float / R32Float standardizovani binarni formati slika za direktno učitavanje u GPUTexture.
* BYOB FIFO Stream Bus sa ReadableStreamBYOBReader mehanizmom za rad bez generisanja Garbage Collection otpada na JavaScript hipu.

2. Matematička i Strukturna Arhitektura Qwen3.8-27B

Nativni WebGPU motor vertikalno reprodukuje arhitekturu kauzalnog jezika i vizijskog modela Qwen3.8-27B u bivektorskom prostoru podeljenom na 64 disjunktne ravni.

Analitički pregled ključnih hiperparametara modela dat je u sledećoj tabeli:

Parametar	Vrednost	Opis u Bivektorskom Cevovodu
Ukupan Broj Parametara	27 Milijardi (27B)	Gusti (dense) model sa integrisanim vizijskim enkoderom
Skrivena Dimenzija (d_{model})	5120	Bivektorski prostor raspoređen u 64 \times 80 komponente
Vokabular (N_{vocab})	248,320	Padded token embedding i LM izlazna projekcija
Broj Slojeva (L)	64	Sekvencijalno vezani kompjutski segmenti cevovoda
Struktura Blokova	16 Blokova	Svaki blok raspređuje 3 \times (\text{Gated DeltaNet} \rightarrow \text{FFN}) i 1 \times (\text{Gated Attention} \rightarrow \text{FFN})
Gated DeltaNet Glave	48 V / 16 QK	Head dimenzija 128 (Linear Attention mehanizam)
Gated Attention Glave	24 Q / 4 KV	Head dimenzija 256, Rotary Position Embedding (RoPE) dimenzija 64
FFN Međudimenzija (d_{ffn})	17,408	SwiGLU / Gated FFN projekcioni sloj po sloju
Nativni Kontekst	262,144 tokena	Nativna dužina, proširiva do 1,000,000 tokena pomoću YaRN skaliranja

2.1 Struktura Prolaza kroz 16 Blokova (64 Sloja)

Matrična transformacija ulaznog skrivenog stanja h_l \in \mathbb{R}^{5120} na sloju l \in [0, 63] odvija se kroz strogo definisan obrazac ponavljanja u 16 strukturnih blokova:

\text{Za blok } b = 0 \dots 15: \quad \begin{cases} \text{Slojevi } 4b + 0, 4b + 1, 4b + 2: & h_{out} = \text{FFN}(\text{GatedDeltaNet}(h_{in})) \\ \text{Sloj } 4b + 3: & h_{out} = \text{FFN}(\text{GatedAttention}(h_{in})) \end{cases}

Ova hibridna raspodela kombinuje linearnu vremensku složenost Gated DeltaNet mehanizma sa kapacitetom Gated Attention mehanizma za precizno mapiranje pažnje na kritičnim tačkama.

3. Reorganizacija Repozitorijuma i Specifikacija BMP Teksturnog Atlasa

3.1 Standardizacija Repozitorijuma i Imenovanja

Svi neuredni nazivi fajlova, duplirani prefiksi i privremeni skriptovi se eliminišu. Novi direktorijum modela usvaja striktnu konvenciju imenovanja:

/model_weights/
├── embed_tokens.bmp             <-- Embedding matrica (248,320 x 5120) u float32 BMP
├── layers/
│   ├── layer_00.bmp             <-- Težine sloja 0 (Gated DeltaNet + FFN)
│   ├── layer_01.bmp             <-- Težine sloja 1 (Gated DeltaNet + FFN)
│   ├── ...
│   └── layer_63.bmp             <-- Težine sloja 63 (Gated Attention + FFN)
├── lm_head.bmp                  <-- Izlazna projekcija (5120 x 248,320)
└── tokenizer/
    ├── vocab.json               <-- Vokabular mapiranja tokena
    └── tokenizer.json           <-- Konfiguracija BPE tokenizatora


3.2 Specifikacija BMP RGBA32Float / R32Float Formata

Format .swan iziskivao je parsiranje zaglavlja u JavaScript-u, dekodiranje Kaitai strukture i dinamičku alokaciju Float32Array objekata. Zamena sa nekompresovanim 32-bitnim float BMP slikama omogucava preskakanje fiksnog zaglavlja od 54 bajta i direktno kopiranje binarnog piksel payloads u GPU memoriju preko writeTexture.

Zaglavlje BMP fajla formatira se prema standardu BITMAPINFOHEADER:

* Magic Bytes (0..1): 0x424D ("BM").
* Pixel Data Offset (10..13): 54 (0x36 00 00 00).
* Header Size (14..17): 40 (BITMAPINFOHEADER).
* Width & Height (18..25): Definisan dimenzijama matrica težina.
* Bits Per Pixel (28..29): 128 (za RGBA32Float) ili 32 (za R32Float).
* Compression (30..33): 0 (BI_RGB, nekompresovano).

Učitavanje unutar WebGPU motora vrši se bez parsiranja pojedinačnih bajtova u JavaScript-u:

/**
 * Učitava nekompresovani float BMP fajl direktno u WebGPU teksturu.
 * 
 * @param {GPUDevice} device - Aktivni WebGPU uređaj.
 * @param {ArrayBuffer} buffer - Binarni sadržaj BMP fajla.
 * @returns {{texture: GPUTexture, width: number, height: number}} WebGPU teksturni resurs.
 */
export function createGPUTextureFromBMP(device, buffer) {
  const dataView = new DataView(buffer);
  
  if (dataView.getUint16(0, true) !== 0x424D) {
    throw new Error("Neispravna BMP signatura: Očekivan 0x424D.");
  }

  const offset = dataView.getUint32(10, true);
  const width = dataView.getInt32(18, true);
  const height = Math.abs(dataView.getInt32(22, true));
  const bpp = dataView.getUint16(28, true);

  const floatPayload = new Float32Array(buffer, offset);

  const texture = device.createTexture({
    size: [width, height, 1],
    format: bpp === 128 ? 'rgba32float' : 'r32float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
  });

  device.queue.writeTexture(
    { texture },
    floatPayload.buffer,
    { bytesPerRow: width * (bpp / 8), rowsPerImage: height },
    [width, height, 1]
  );

  return { texture, width, height };
}


4. Magistrala Binarnih Strimova: BYOB FIFO sa Backpressure-om

Radi obezbeđivanja glatkog izvršavanja bez zamrzavanja glavne niti tokom učitavanja 27B parametara, cevovod primenjuje BYOB (Bring Your Own Buffer) čitač nativnog Web API-ja ReadableStreamBYOBReader.

Arhitekturni tok binarnih podataka kroz magistralu prikazan je u sledećem dijagramu:

[ Disk / Network Stream ] ──(ReadableStream BYOB)──> [ Pre-allocated Ring Buffer ]
                                                              │
                                                        Backpressure
                                                           Signal
                                                              │
                                                              ▼
[ WebGPU Texture / Buffer ] <──(writeBuffer zero-copy)────────┴── [ Layer Exec Pipeline ]


4.1 Princip Radne Memorije i Ring Baferisanja

1. Nulta Alokacija (Zero Heap Garbage): Pre početka strimovanja alocira se jedan kontiguosni ArrayBuffer fiksne veličine (npr. 64 MB).
2. Upotreba Bafera: Svaki prispeli mrežni ili fajl segment upisuje se direktno u Uint8Array pogled nad već postojećim baferom.
3. Backpressure Algoritam: Kada broj neobrađenih paketa u GPU redu pređe definisani highWaterMark (npr. 2 komada), čitač pauzira reader.read() sve dok WebGPU kompjutski šejder ne emituje resume() signal.

4.2 JSDoc Implementacija BYOB Magistrale

/**
 * Upravlja FIFO binarnim strimom sa BYOB baferom i backpressure kontrolom.
 */
export class BYOBStreamBus {
  /**
   * @param {number} bufferCapacity - Veličina pre-alociranog bafera u bajtovima.
   */
  constructor(bufferCapacity = 64 * 1024 * 1024) {
    /** @private @type {ArrayBuffer} */
    this._ringBuffer = new ArrayBuffer(bufferCapacity);
    /** @private @type {boolean} */
    this._isPaused = false;
    /** @private @type {((value?: unknown) => void)|null} */
    this._resumeResolver = null;
  }

  /**
   * Obradjuje binarni ulazni strim uz ponovnu upotrebu memorijskog bafera.
   * 
   * @param {ReadableStream} stream - Ulazni binarni strim.
   * @param {(chunk: Uint8Array) => Promise<void>} chunkProcessor - Asinhroni procesor za WebGPU.
   */
  async consumeStream(stream, chunkProcessor) {
    const reader = stream.getReader({ mode: 'byob' });
    let offset = 0;

    while (true) {
      if (this._isPaused) {
        await new Promise(resolve => { this._resumeResolver = resolve; });
      }

      const byobView = new Uint8Array(this._ringBuffer, offset, 64 * 1024);
      const { done, value } = await reader.read(byobView);

      if (done) break;

      await chunkProcessor(value);
    }
  }

  /**
   * Zaustavlja dalje čitanje strima usled popunjenosti GPU reda.
   */
  pause() {
    this._isPaused = true;
  }

  /**
   * Nastavlja čitanje strima nakon što GPU oslobodi kapacitet.
   */
  resume() {
    this._isPaused = false;
    if (this._resumeResolver) {
      const resolve = this._resumeResolver;
      this._resumeResolver = null;
      resolve();
    }
  }
}


5. Dekompozicija Cevovoda na Izolovane Segmentne Čvorove

Cevovod se deli na 4 primarna procesna segmenta ("parovoda") i 1 asinhronu audio nit. Svaki segment pruža strogo definisane ulazno-izlazne ugovore.

Pregled organizacije cevovodnih segmentnih čvorova:

+───────────────────────────────────────────────────────────────────────────────────────+
|                                    PIPELINE BUS                                       |
|                                                                                       |
|  [ Chunk A: Ingest ] ──> [ Chunk B: Prep ] ──> [ Chunk C: 64 Layers ] ──> [ Chunk D ] |
|  BMP/RAW Bytes           Embedding & Planes    Gated DeltaNet & Attn      LM Head &   |
|                                                                           Sampler     |
+───────────────────────────────────────────────────────────────────────────────────────+
                                                                                │
                                                                       AudioWorklet PCM
                                                                                ▼
                                                                        [ Audio Nit ]


5.1 Segment A — Binary Ingestion Engine (stream-ingest)

* Funkcija: Prihvata binarne BMP teksturne atlase sa diska ili HTTP strima.
* Ulaz: ReadableStream bajtova.
* Izlaz: Sinhronizovani ArrayBufferView bez zaglavlja.
* Verifikacija: Provera BM 54-bajtnog zaglavlja i integrisana CRC32 provera u hodu.

5.2 Segment B — Spatial Embedding & Layout Dispatcher (bivector-prep)

* Funkcija: Mapira token ID u 5120-dimenzionalni skriveni prostor podeljen na 64 disjunktne ravni (svaka ravan sadrži 80 komponenata).
* Ulaz: Token ID (Uint32Array).
* Izlaz: GPUBuffer napunjen sa 5120 \times \text{Float32} vrednostima spremnim za ulaz u prvi sloj.

5.3 Segment C — 64-Slojni Kompjutski Cevovod (layer-pipeline)

* Funkcija: Izvršava sekvencijalno izračunavanje kroz 64 sloja (16 blokova po formuli iz Odjeljka 2.1).
* WGSL Šejderi: Svaki sloj izvršava paralelno množenje matrica težina iz pred-učitanih BMP GPUTexture atlasa.
* Ulaz: GPUBuffer sa skrivenim stanjem h_l.
* Izlaz: GPUBuffer sa ažuriranim skrivenim stanjem h_{l+1}.

5.4 Segment D — Final Norm & LM Head Sampler (lm-head-sampler)

* Funkcija: Primena završne RMSNormalizacije nad skrivenim stanjem h_{64} i množenje sa projekcijom W_{lm\_head} \in \mathbb{R}^{248320 \times 5120}.
* Ulaz: Skriveno stanje sloja 63.
* Izlaz: Logits distribucija i odabrani naredni token ID (uz podršku za samplovanje: temperature, top_p, top_k).

5.5 Asinhrona Audio Nit (AudioOutputWorklet.js)

* Funkcija: Prihvata PCM zvučne / token strimove iz procesa generisanja i emituje ih u AudioContext bez seckanja zvuka ili usporavanja interfejsa.

// AudioOutputWorklet.js - Izvršava se u AudioWorkletGlobalScope niti
class TokenAudioStreamProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    /** @type {Float32Array[]} Ring bafer prispelih zvučnih semplova */
    this._pcmQueue = [];
    
    this.port.onmessage = (event) => {
      if (event.data.type === 'PUSH_PCM') {
        this._pcmQueue.push(new Float32Array(event.data.pcmData));
      }
    };
  }

  process(inputs, outputs) {
    const outputChannel = outputs[0][0];
    if (!outputChannel) return true;

    if (this._pcmQueue.length > 0) {
      const currentChunk = this._pcmQueue[0];
      for (let i = 0; i < outputChannel.length; i++) {
        outputChannel[i] = currentChunk[i] || 0;
      }
      this._pcmQueue.shift();
    } else {
      for (let i = 0; i < outputChannel.length; i++) {
        outputChannel[i] = 0;
      }
    }

    return true;
  }
}

registerProcessor('token-audio-stream-processor', TokenAudioStreamProcessor);


6. Protokol Verifikacije, Verbozno Logovanje i Parity Testovi

Da bi se u potpunosti sprečile halucinacije motora, akumulacija grešaka u FP16/FP32 računima i neslaganja sa zvaničnim Qwen3.8-27B modelom, ugradđuje se dvostruki verifikacioni mehanizam.

6.1 Verbozno Logovanje Stanja (Verbose Pipeline State Inspector)

Nakon svakog dispečovanja kompjutskog šejdera u Segmentu C, motor izračunava i ispisuje ključne dijagnostičke metrike u realnom vremenu:

1. L2 Norma Tenzora (||h_l||_2): Euklidska norma vektora skrivenog stanja. Odstupanje norme ukazuje na eksploziju ili nestajanje gradijenata/težina.
2. Detekcija NaN / Inf: Trenutni prekid izvršavanja ako se pojavi bilo koja nevalidna numerička vrednost.
3. Vreme Izvršavanja (\text{ms}): Precizno merenje WebGPU komandnog bafera preko GPU Timestamps ili high-resolution timer-a.

\text{L2 Norm} = \sqrt{\sum_{i=1}^{5120} h_l[i]^2}

6.2 Sloj-po-sloj Parity Testiranje u Odnosu na Remote Qwen3.8-27B Server

Za svaki od 64 sloja računa se Kosinusna Sličnost (Cosine Similarity) u odnosu na referentne izlaze ("golden tensors") ekstrahovane sa zvaničnog PyTorch/vLLM Qwen3.8-27B servera za standardizovani test prompt:

\text{CosineSimilarity}(h_{gpu}, h_{ref}) = \frac{h_{gpu} \cdot h_{ref}}{||h_{gpu}||_2 \cdot ||h_{ref}||_2}

* Kriterijum Prolaza: \text{CosineSimilarity} \ge 0.999. Ako bilo koji sloj padne ispod 0.999, test prijavljuje grešku sa tačnim indeksom sloja i izmerenim odstupanjem.

/**
 * Vrši paritetni test između izlaza WebGPU sloja i referentnog tenzora.
 * 
 * @param {Float32Array} gpuOutput - Izlaz izračunat u WebGPU kompjutskom šejderu.
 * @param {Float32Array} goldenReference - Referentni izlaz sa remote Qwen3.8 servera.
 * @param {number} layerIndex - Indeks sloja (0..63).
 * @returns {{passed: boolean, similarity: number, l2Norm: number, hasNaN: boolean}}
 */
export function verifyLayerParity(gpuOutput, goldenReference, layerIndex) {
  let dotProduct = 0;
  let normGPU = 0;
  let normRef = 0;
  let hasNaN = false;

  for (let i = 0; i < gpuOutput.length; i++) {
    const val = gpuOutput[i];
    const ref = goldenReference[i];

    if (!Number.isFinite(val) || Number.isNaN(val)) {
      hasNaN = true;
    }

    dotProduct += val * ref;
    normGPU += val * val;
    normRef += ref * ref;
  }

  const l2Norm = Math.sqrt(normGPU);
  const similarity = (normGPU > 0 && normRef > 0) 
    ? (dotProduct / (Math.sqrt(normGPU) * Math.sqrt(normRef))) 
    : 0;

  const passed = !hasNaN && similarity >= 0.999;

  console.log(
    `[PARITY TEST] Sloj ${String(layerIndex).padStart(2, '0')}: ` +
    `Norma=${l2Norm.toFixed(4)} | ` +
    `CosSim=${similarity.toFixed(6)} | ` +
    `Status=${passed ? '✅ PASSED' : '❌ FAILED'}`
  );

  return { passed, similarity, l2Norm, hasNaN };
}


7. Pregled Implementacionih Koraka i Refaktorizacije

1. Konverzija Težina: Pokrenuti offline Python skript za prevođenje .swan ili .safetensors matrica u .bmp nekompresovane RGBA32Float atlase sa čistim strukturiranim imenima u /model_weights/.
2. Implementacija BYOB Magistrala: Uspostaviti BYOBStreamBus.js i povezati ga sa WebGPU teksturnim puniocem createGPUTextureFromBMP.
3. Izgradnja Cevovoda: Povezati Segment A, B, C i D u jedinstvenu magistralu uz asinhrono prosleđivanje zvučnih tokena u AudioOutputWorklet.
4. Pokretanje Parity Suite-a: Pokrenuti sloj-po-sloj testiranje sa referentnim podacima za verifikaciju praga kosinusne sličnosti > 0.999.
