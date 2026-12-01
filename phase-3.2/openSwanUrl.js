// @ts-check

/**
 * @typedef {Object} SwanTensorMeta
 * @property {number} offset - Početni bajt tenzora u odnosu na početak data sekcije
 * @property {number} byteLength - Ukupna dužina u bajtovima (vectorCount * 35 * 4)
 * @property {number} vectorCount - Broj 35D bivektora
 * @property {number[]} originalShape - Originalni oblik tenzora
 */

/**
 * @typedef {Object} SwanFileHandle
 * @property {string} url
 * @property {number} headerLen
 * @property {number} dataStart - Bajt offset gde počinje Float32 payload (8 + headerLen)
 * @property {Record<string, SwanTensorMeta>} catalog
 */

/**
 * Otvara .swan fajl preko HTTP Range zahteva i čita samo 8-bajtni prefiks + JSON katalog.
 * @param {string} url - npr. '/layer_layers.0.%2C0.swan'
 * @returns {Promise<SwanFileHandle>}
 */
export async function openSwanUrl(url) {
  // 1. Čitanje prvih 8 bajtova (uint64LE headerLen)
  const lenRes = await fetch(url, { headers: { Range: 'bytes=0-7' } });
  if (!lenRes.ok && lenRes.status !== 206) {
    throw new Error(`Neuspešno čitanje zaglavlja (${lenRes.status}) za ${url}`);
  }
  const lenBuf = await lenRes.arrayBuffer();
  const headerLen = Number(new DataView(lenBuf).getBigUint64(0, true));
  const dataStart = 8 + headerLen;

  // 2. Čitanje UTF-8 JSON kataloga [8 .. 8 + headerLen - 1]
  const catRes = await fetch(url, {
    headers: { Range: `bytes=8-${dataStart - 1}` }
  });
  if (!catRes.ok && catRes.status !== 206) {
    throw new Error(`Neuspešno čitanje JSON kataloga (${catRes.status}) za ${url}`);
  }
  const catalog = await catRes.json();

  return { url, headerLen, dataStart, catalog };
}

/**
 * Preuzima jedan tenzor iz .swan fajla kao Float32Array preko HTTP Range zahteva (O(1) seek).
 * @param {SwanFileHandle} handle
 * @param {string} tensorName
 * @returns {Promise<Float32Array>}
 */
export async function loadSwanTensorF32(handle, tensorName) {
  const meta = handle.catalog[tensorName];
  if (!meta) {
    throw new Error(`Tenzor "${tensorName}" ne postoji u katalogu. Dostupni: ${Object.keys(handle.catalog).join(', ')}`);
  }

  const start = handle.dataStart + meta.offset;
  const end = start + meta.byteLength - 1;

  const res = await fetch(handle.url, {
    headers: { Range: `bytes=${start}-${end}` }
  });
  if (!res.ok && res.status !== 206) {
    throw new Error(`Neuspešno čitanje tenzora ${tensorName} (${res.status})`);
  }

  const buffer = await res.arrayBuffer();
  return new Float32Array(buffer);
}

/**
 * Direktno učitava izabrani tenzor iz .swan fajla u WebGPU STORAGE GPUBuffer.
 * @param {GPUDevice} device
 * @param {SwanFileHandle} handle
 * @param {string} tensorName
 * @param {number} [extraUsage=0]
 * @returns {Promise<{ buffer: GPUBuffer, meta: SwanTensorMeta, data: Float32Array }>}
 */
export async function loadSwanTensorToGPU(device, handle, tensorName, extraUsage = 0) {
  const meta = handle.catalog[tensorName];
  const f32Data = await loadSwanTensorF32(handle, tensorName);

  // WebGPU zahteva poravnanje veličine bafera na 4 bajta (Float32 je već 4-byte aligned)
  const gpuBuffer = device.createBuffer({
    label: `swan_${tensorName}`,
    size: f32Data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
    mappedAtCreation: true
  });

  new Float32Array(gpuBuffer.getMappedRange()).set(f32Data);
  gpuBuffer.unmap();

  return { buffer: gpuBuffer, meta, data: f32Data };
}
// @ts-check

/**
 * Učitava sirovi headerless .swan binarni fajl (Float32 bivektori od bajta 0)
 * i opcionalno njegov .preview JSON katalog ako postoji.
 *
 * @param {string} swanUrl - npr. '/layer_layers.0.%2C0.swan'
 */
export async function loadHeaderlessSwan(swanUrl) {
  const binRes = await fetch(swanUrl);
  if (!binRes.ok) throw new Error(`HTTP ${binRes.status} za ${swanUrl}`);

  const buffer = await binRes.arrayBuffer();
  const vectorsF32 = new Float32Array(buffer);
  const vectorCount = Math.floor(vectorsF32.length / 35);

  // Pokušaj da učitaš .preview samo ako postoji na serveru
  let catalog = null;
  try {
    const prevRes = await fetch(`${swanUrl}`);
    if (prevRes.ok) {
      const text = await prevRes.text();
      if (text.trim().startsWith('{')) {
        catalog = JSON.parse(text);
      }
    }
  } catch (_) {
    // Nema .preview fajla — nastavljamo sa sirovim Float32 nizom
  }

  return {
    vectorsF32,
    vectorCount,
    catalog,
    /**
     * Vraća podniz vektora (bez kopiranja memorije)
     * @param {number} startVector
     * @param {number} count
     */
    sliceVectors(startVector, count) {
      return vectorsF32.subarray(startVector * 35, (startVector + count) * 35);
    }
  };
}
/**
 * Učitava split .swan format gde su:
 * - JSON katalog u `${url}.preview`
 * - Sirovi Float32 bivektori (od bajta 0) u `${url}`
 *
 * @param {string} swanUrl - npr. '/layer_layers.0.%2C0.swan'
 */
export async function loadSplitSwan(swanUrl) {
  const previewUrl = `${swanUrl}`;

  const [metaRes, binRes] = await Promise.all([
    fetch(previewUrl),
    fetch(swanUrl)
  ]);

  if (!metaRes.ok) throw new Error(`Neuspešno učitavanje kataloga ${previewUrl} (${metaRes.status})`);
  if (!binRes.ok) throw new Error(`Neuspešno učitavanje binarnog fajla ${swanUrl} (${binRes.status})`);

  const catalog = await metaRes.json();
  const buffer = await binRes.arrayBuffer();

  return {
    catalog,
    buffer,
    /**
     * Vraća Float32Array za zadati tenzor direktno iz bafera (bez headerLen offseta)
     * @param {string} name
     */
    getTensor(name) {
      const meta = catalog[name];
      if (!meta) {
        throw new Error(`Nepoznat tenzor "${name}". Dostupni: ${Object.keys(catalog).join(', ')}`);
      }
      // Ako catalog koristi offset/byteLength:
      if (typeof meta.offset === 'number' && typeof meta.byteLength === 'number') {
        return new Float32Array(buffer, meta.offset, meta.byteLength / 4);
      }
      // Ako catalog koristi startVector / vectorCount:
      const startByte = (meta.startVector ?? 0) * 35 * 4;
      const floatCount = (meta.vectorCount ?? 0) * 35;
      return new Float32Array(buffer, startByte, floatCount);
    }
  };
}
export async function inspectSwanHeader(url) {
  const res = await fetch(url);
  const buf = await res.arrayBuffer();
  const u8 = new Uint8Array(buf, 0, Math.min(64, buf.byteLength));
  const dv = new DataView(buf);

  console.log('Total bytes:', buf.byteLength);
  console.log('First 16 bytes (hex):', [...u8.slice(0, 16)].map(b => b.toString(16).padStart(2, '0')).join(' '));
  console.log('First 64 bytes (ASCII):', new TextDecoder('utf-8', { fatal: false }).decode(u8));
  console.log('uint32LE[0]:', dv.getUint32(0, true), 'uint32LE[1]:', dv.getUint32(4, true));
}
/**
 * Parsira binarni .swan fajl:
 * [0..7] uint64LE headerLen
 * [8..8+headerLen-1] UTF-8 JSON katalog
 * [8+headerLen..EOF] Float32 bivektori
 *
 * @param {string} url
 */
export async function loadSwanBinary(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} za ${url}`);

  const buffer = await res.arrayBuffer();
  const view = new DataView(buffer);

  // 1. Pročitaj uint64LE dužinu zaglavlja sa bajtova 0..7
  const headerLen = Number(view.getBigUint64(0, true));
  const dataStart = 8 + headerLen;

  // 2. Dekodiraj isključivo UTF-8 JSON sekciju [8 .. dataStart - 1]
  const headerBytes = new Uint8Array(buffer, 8, headerLen);
  const catalog = JSON.parse(new TextDecoder('utf-8').decode(headerBytes));

  // 3. Vrati katalog i helper koji izvlači Float32Array bez kopiranja memorije
  return {
    catalog,
    getTensor(name) {
      const meta = catalog[name];
      if (!meta) {
        throw new Error(`Tenzor "${name}" nije pronađen. Dostupni: ${Object.keys(catalog).join(', ')}`);
      }
      return new Float32Array(buffer, dataStart + meta.offset, meta.byteLength / 4);
    }
  };
}
/**
 * Alternativa ako lokalni HTTP server (npr. Python http.server bez Range podrške)
 * vraća ceo fajl (status 200) — parsira ceo ArrayBuffer u memoriji bez kopiranja payload-a.
 * @param {string} url
 * @returns {Promise<{ catalog: Record<string, SwanTensorMeta>, getTensor: (name: string) => Float32Array }>}
 */
export async function loadSwanWholeFile(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} za ${url}`);

  const fullBuffer = await res.arrayBuffer();
  const headerLen = Number(new DataView(fullBuffer, 0, 8).getBigUint64(0, true));
  const dataStart = 8 + headerLen;

  const headerBytes = new Uint8Array(fullBuffer, 8, headerLen);
  const catalog = JSON.parse(new TextDecoder('utf-8').decode(headerBytes));

  return {
    catalog,
    getTensor(name) {
      const meta = catalog[name];
      if (!meta) throw new Error(`Nepoznat tenzor: ${name}`);
      // Zero-copy pogled (view) direktno nad preuzetim ArrayBuffer-om
      return new Float32Array(fullBuffer, dataStart + meta.offset, meta.byteLength / 4);
    }
  };
}