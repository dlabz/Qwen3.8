# SWAN WebGPU Bivector Engine (Qwen3.8-27B)

Nativni **WebGPU bivektorski motor** visokih performansi za obradu **Qwen3.8-27B** arhitekture u browser okruženju. Projektovan bez spoljnih runtime zavisnosti, uz primenu **Vanilla JS (ES6+)**, **WGSL kompjutskih šejdera**, **AudioWorklet** niti i **zero-allocation (Zero-GC)** BYOB binarnog striminga.

---

## 🌟 Ključne Arhitekturne Odlike

* **Nekompresovani Float32 BMP Atlasi Težina:** Zamena nepraktičnog `.swan` formata 32-bitnim float `.bmp` teksturama. Preskače se 54-bajtno DIB zaglavlje za direktan `Float32Array` prenos u WebGPU `rgba32float` teksture.
* **Automatska GitHub Akcija Konverzije (`convert-swan-bmp-workflow.yml`):** CI/CD cevovod koji pri pushed izmenama `.swan` težina automatski izvozi optimizovane BMP teksture i vrši proveru poravnanja bajtova.
* **BYOB FIFO Magistrala sa Backpressure-om (`BYOBStreamBus.js`):** Upotreba `ReadableStreamBYOBReader` mehanizma nad jednim pre-alociranim kružnim baferom. Nula alokacija na JavaScript hipu tokom strimovanja.
* **7D Prostorni Dispečer (343 Čvora) (`BivectorPrepDispatcher.js` & `bivector_prep.wgsl`):** Mapiranje 7D korenskog vektora `[√1, √2, √3, √4, √5, √6, √7] / √28` nad $7^3 = 343$ čvora rešetke. Strukturna sidra $\sqrt{1}$ (Tekst) i $\sqrt{4}$ (Multimodal), uz 5 iracionalnih korena za faznu modulaciju stojecih talasa nad 64 ravni.
* **64-Slojni Gated DeltaNet & Attention Cevovod (`GatedDeltaNetAttention.js` & `layer_pipeline.wgsl`):** 48 Gated DeltaNet i 16 Gated Attention slojeva raspoređenih po 16 strukturnih blokova, sa SwiGLU FFN prolazima intermedijarne dimenzije 17,408.
* **Kognitivni Prostor & Izotropizacija (`CognitiveSpaceMTPHead.js` & `cognitive_space_mtp.wgsl`):** Primenjuje RMS normalizaciju nezavisno po svaku od 64 disjunktne ravni (5120-D) za sprečavanje anizotropnog curenja i kraha konteksta.
* **RMSNorm & LM Head Sempler (`LMHeadSampler.js` & `lm_head_sampler.wgsl`):** Projekcija bivektora na 248,320 vokabularnih logita uz parametarsku kontrolu samplovanja (Temperature, Top-K, Top-P, Min-P, Presence Penalty).
* **AudioWorklet Nit za Zvučni Izlaz (`AudioOutputWorklet.js` & `AudioStreamBridge.js`):** Izolovana reprodukcija 128-samplovnih audio okvira u audio niti uz zaštitu od podbacivanja bafera (underrun protection).

---

## 📁 Struktura Repozitorijuma

```text
├── src/engine/
│   ├── BMPTextureLoader.js          # Direct 32-bit Float BMP -> WebGPU Texture loader
│   ├── BYOBStreamBus.js             # Zero-GC FIFO streaming bus sa Backpressure control-om
│   ├── BivectorPrepDispatcher.js    # 343-node 7D lattice spatial bivector dispatcher
│   ├── GatedDeltaNetAttention.js    # 64-layer Gated DeltaNet & Attention pipeline
│   ├── CognitiveSpaceMTPHead.js    # 5120-D Cognitive space isotropic RMSNorm & MTP
│   ├── LMHeadSampler.js             # RMSNorm & 248,320 vocab logit projection + sampler
│   ├── EndToEndTextToTextPipeline.js# Chained end-to-end text-to-text pipeline runner
│   ├── AudioOutputWorklet.js        # Dedicated AudioWorklet thread processor
│   └── AudioStreamBridge.js         # Zero-copy bridge from WebGPU to AudioWorklet
├── shaders/
│   ├── bivector_prep.wgsl           # 7D lattice & standing wave WGSL compute shader
│   ├── layer_pipeline.wgsl          # Gated DeltaNet, Attention, & SwiGLU WGSL kernels
│   ├── cognitive_space_mtp.wgsl     # Isotropic plane RMSNorm WGSL compute shader
│   └── lm_head_sampler.wgsl        # LM Head projection & final RMSNorm WGSL kernels
├── scripts/
│   └── convert_swan_to_bmp.py       # SWAN to WebGPU-ready 32-bit float BMP converter
├── .github/workflows/
│   └── convert-swan-bmp-workflow.yml# GitHub Action za automatsku konverziju težina
└── tests/
    ├── unit_bivector_prep.test.js   # Unit & Parity test za Prostorni Dispečer (343 čvora)
    ├── unit_layer_pipeline.test.js  # Unit & Parity test za 64-slojni cevovod
    ├── unit_cognitive_space_mtp.test.js # Unit & Parity test za Kognitivni Prostor & MTP
    ├── unit_lm_head_sampler.test.js # Unit & Parity test za LM Head Projekciju
    ├── unit_end_to_end_pipeline.test.js # Celoviti spregnuti test pokretač
    └── unit_audio_output.test.js    # Test AudioWorklet niti i zvučnog mosta
```

---

## 🚀 Pokretanje Unit & Parity Testova

Testovi su potpuno izolovani od produkcionog koda i pokreću se direktno u Node.js ili pregledaču.

```bash
# Pokretanje spregnutog End-to-End test pokretača
node tests/unit_end_to_end_pipeline.test.js

# Pokretanje pojedinačnih paritetnih testova
node tests/unit_bivector_prep.test.js
node tests/unit_layer_pipeline.test.js
node tests/unit_cognitive_space_mtp.test.js
node tests/unit_lm_head_sampler.test.js
node tests/unit_audio_output.test.js
```

### Kriterijumi Pariteta:
* **Detekcija NaN/Inf:** 0 nevalidnih vrednosti duž celog cevovoda.
* **Kosinusna Sličnost (Cosine Similarity):** $\ge 0.999$ u odnosu na referentne izlaze hostovanog Qwen3.8-27B modela.

---

## ⚙️ Zahtevi Okruženja

* **Browser / Runtime:** Node.js v22+ (sa WebGPU podrškom) ili moderne verzije Chrome / Edge / Brave sa omogućenim WebGPU i AudioWorklet API-jima.
* **Zavisnosti:** Nula spoljnih runtime biblioteka (Čist ES6+ Vanilla JS + WGSL).
