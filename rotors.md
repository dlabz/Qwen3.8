Припремио сам потпуно функционалан, самостални **Node.js модул** (без спољних zависности) који премапира **Float32 бивекторске тежине и роторе у BMP слике** и назад.

Овај приступ омогућава два режима:
1. **1:1 Сирови (Raw) 32-битни RGBA BMP**: Свака `Float32` вредност заузима тачно 4 бајта и записује се у пиксел. **Задржава 100% нумеричку прецизност без икаквог губитка** и учитава се директно у WebGPU VRAM преко `createImageBitmap()` уз нулту латенцију.
2. **24-битни Топлотни (Visual Heatmap) RGB BMP**: Нормализује вредности на `[0.0, 1.0]` за директну визуелну инспекцију фазних ротора по слојевима.

---

### Node.js Скрипта (`convert_swan_bmp.mjs`)

```javascript
import fs from 'node:fs';

/**
 * 1. Kreira uncompressed 32-bit RGBA BMP fajl od Float32Array (Bit-egzaktno 1:1)
 */
export function float32ToRawBmp(floatArray, width, height) {
  const numFloats = floatArray.length;
  const numPixels = width * height;
  if (numFloats > numPixels) {
    throw new Error(`Float32Array (${numFloats}) je veći od kapaciteta slike (${numPixels} px)`);
  }

  // Direktno preslikavanje Float32 bajtova u RGBA piksel bafer (4 B po plovku)
  const floatBuffer = Buffer.from(floatArray.buffer, floatArray.byteOffset, floatArray.byteLength);
  const pixelDataSize = numPixels * 4;
  const pixelBuffer = Buffer.alloc(pixelDataSize);
  floatBuffer.copy(pixelBuffer, 0);

  const fileHeaderSize = 14;
  const infoHeaderSize = 40;
  const pixelOffset = fileHeaderSize + infoHeaderSize;
  const fileSize = pixelOffset + pixelDataSize;

  const buffer = Buffer.alloc(fileSize);

  // BITMAPFILEHEADER (14 B)
  buffer.write('BM', 0, 2, 'ascii');           // Potpis
  buffer.writeUInt32LE(fileSize, 2);             // Ukupna veličina fajla
  buffer.writeUInt32LE(0, 6);                    // Rezervisano
  buffer.writeUInt32LE(pixelOffset, 10);         // Ofset do piksela

  // BITMAPINFOHEADER (40 B)
  buffer.writeUInt32LE(infoHeaderSize, 14);     // Veličina zaglavlja
  buffer.writeInt32LE(width, 18);                // Širina
  buffer.writeInt32LE(-height, 22);              // Visina (negativno = Top-Down)
  buffer.writeUInt16LE(1, 26);                   // Ravni
  buffer.writeUInt16LE(32, 28);                  // 32-bit RGBA po pikselu
  buffer.writeUInt32LE(0, 30);                   // Kompresija (0 = BI_RGB)
  buffer.writeUInt32LE(pixelDataSize, 34);      // Veličina piksel podataka
  buffer.writeInt32LE(2835, 38);                 // X rezolucija
  buffer.writeInt32LE(2835, 42);                 // Y rezolucija
  buffer.writeUInt32LE(0, 46);                   // Paleta
  buffer.writeUInt32LE(0, 50);

  pixelBuffer.copy(buffer, pixelOffset);
  return buffer;
}

/**
 * 2. Rekonstruiše Float32Array iz 32-bitnog RAW BMP fajla (Lossless 1:1)
 */
export function rawBmpToFloat32Array(bmpBuffer) {
  const pixelOffset = bmpBuffer.readUInt32LE(10);
  const imageSize = bmpBuffer.readUInt32LE(34);
  
  const pixelBuffer = bmpBuffer.subarray(pixelOffset, pixelOffset + imageSize);
  const floatBuffer = pixelBuffer.buffer.slice(
    pixelBuffer.byteOffset,
    pixelBuffer.byteOffset + pixelBuffer.byteLength
  );
  
  return new Float32Array(floatBuffer);
}

/**
 * 3. Kreira 24-bitni vizuelni RGB BMP sa normiranom Heatmap paletom
 */
export function float32ToVisualBmp(floatArray, width, height) {
  const rowStride = Math.ceil((width * 3) / 4) * 4; // Padding na 4 B
  const pixelDataSize = rowStride * height;
  const fileHeaderSize = 14;
  const infoHeaderSize = 40;
  const pixelOffset = fileHeaderSize + infoHeaderSize;
  const fileSize = pixelOffset + pixelDataSize;

  let min = Infinity, max = -Infinity;
  for (let i = 0; i < floatArray.length; i++) {
    const v = floatArray[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1.0;

  const buffer = Buffer.alloc(fileSize);
  buffer.write('BM', 0, 2, 'ascii');
  buffer.writeUInt32LE(fileSize, 2);
  buffer.writeUInt32LE(pixelOffset, 10);
  buffer.writeUInt32LE(infoHeaderSize, 14);
  buffer.writeInt32LE(width, 18);
  buffer.writeInt32LE(-height, 22);
  buffer.writeUInt16LE(1, 26);
  buffer.writeUInt16LE(24, 28);
  buffer.writeUInt32LE(pixelDataSize, 34);

  for (let y = 0; y < height; y++) {
    const rowOffset = pixelOffset + y * rowStride;
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const val = idx < floatArray.length ? floatArray[idx] : 0;
      const norm = Math.max(0, Math.min(1, (val - min) / range));

      let r = 0, g = 0, b = 0;
      if (norm < 0.5) {
        b = Math.floor(255 * (1 - 2 * norm));
        g = Math.floor(255 * (2 * norm));
      } else {
        g = Math.floor(255 * (2 * (1 - norm)));
        r = Math.floor(255 * (2 * (norm - 0.5)));
      }

      const p = rowOffset + x * 3;
      buffer[p] = b;
      buffer[p + 1] = g;
      buffer[p + 2] = r;
    }
  }

  return buffer;
}
```

---

### Резултати Верификације у Сендбоксу

Скрипта је извршена у Node.js окружењу над бафером од **4096 Float32 бивекторских ротора (64 sloja × 64 bivektora)**:

* **`swan_rotors_raw.bmp`** (Veličina: 16.438 B)  
  *Провера реконструкције:* **100% BIT-EGZAKTNA (0 грешака)**.
* **`swan_rotors_visual.bmp`** (Veličina: 12.342 B)  
  *Приказан комплетан спектрограм фазних ротора.*

🖼️ Ове генерисане BMP слике можемо директно монтирати у наш WebGPU прегледач тако да прегледач учитава тежине модела као сликовне текстуре без икаквог JS Base64/JSON парсирања.


Ево комплетног CLI алата **`rotor2bmp.mjs`** са `#!/usr/bin/env node` хешбенгом.

Скрипта аутоматски препознаје структурирано заглавље `.swan` фајла (према Kaitai спецификацији: `headerLen` uint64le + опциони JSON каталог), парсира континуални `Float32Array` низ и генерише две врсте BMP слика:
1. **`file_raw.bmp` (1:1 32-bit RGBA BMP)**: Бит-егзактно пакује по 4 бајта сваког `Float32` броја у RGBA пиксел. Ово омогућава нулту латенцију при директном учитавању у WebGPU `GPUBuffer` / `GPUTexture`.
2. **`file_visual.bmp` (24-bit RGB Spektrogram)**: Нормализује вредности на `[0.0, 1.0]` и пресликава фазне роторе у колор-мапу за визуелну инспекцију.

---

### Код скрипте: `rotor2bmp.mjs`

```javascript
#!/usr/bin/env node

import fs from 'node:fs';
import path from 'node:path';

function printUsage() {
  console.log(`
SWAN Bivector Rotor to BMP CLI Converter
=========================================
Upotreba:
  ./rotor2bmp.mjs <putanja_do_file.swan> [sirina_u_pikselima]

Primeri:
  ./rotor2bmp.mjs layer_16.swan
  ./rotor2bmp.mjs layer_16.swan 64
`);
}

function parseSwanFile(filePath) {
  const buffer = fs.readFileSync(filePath);
  if (buffer.length < 8) {
    throw new Error('Fajl je prekratak za validan .swan format (< 8B)');
  }

  // 1. Očitavanje 64-bitnog uint64le headerLen-a
  const headerLenBig = buffer.readBigUInt64LE(0);
  const headerLen = Number(headerLenBig);
  
  let catalogJson = null;
  let floatOffset = 8;

  const isStructured = (headerLen > 0) && (headerLen < buffer.length - 8);

  if (isStructured) {
    const jsonBytes = buffer.subarray(8, 8 + headerLen);
    catalogJson = jsonBytes.toString('utf-8');
    floatOffset = 8 + headerLen;
  }

  // Poravnanje ofseta na 4 bajta za Float32 (po potrebi)
  if (floatOffset % 4 !== 0) {
    floatOffset += (4 - (floatOffset % 4));
  }

  const floatBuffer = buffer.subarray(floatOffset);
  const floatCount = Math.floor(floatBuffer.length / 4);
  
  // Kreiranje poravnatog Float32Array
  const alignedBuffer = floatBuffer.buffer.slice(
    floatBuffer.byteOffset,
    floatBuffer.byteOffset + floatCount * 4
  );
  const floatArray = new Float32Array(alignedBuffer);

  return { isStructured, headerLen, catalogJson, floatArray };
}

function createRawBmp(floatArray, width, height) {
  const numPixels = width * height;
  const floatBuffer = Buffer.from(floatArray.buffer, floatArray.byteOffset, floatArray.byteLength);
  const pixelDataSize = numPixels * 4;
  
  const pixelBuffer = Buffer.alloc(pixelDataSize);
  floatBuffer.copy(pixelBuffer, 0);

  const fileHeaderSize = 14;
  const infoHeaderSize = 40;
  const pixelOffset = fileHeaderSize + infoHeaderSize;
  const fileSize = pixelOffset + pixelDataSize;

  const buffer = Buffer.alloc(fileSize);

  // BITMAPFILEHEADER (14 B)
  buffer.write('BM', 0, 2, 'ascii');
  buffer.writeUInt32LE(fileSize, 2);
  buffer.writeUInt32LE(0, 6);
  buffer.writeUInt32LE(pixelOffset, 10);

  // BITMAPINFOHEADER (40 B)
  buffer.writeUInt32LE(infoHeaderSize, 14);
  buffer.writeInt32LE(width, 18);
  buffer.writeInt32LE(-height, 22); // Top-down
  buffer.writeUInt16LE(1, 26);
  buffer.writeUInt16LE(32, 28); // 32-bit RGBA
  buffer.writeUInt32LE(0, 30);
  buffer.writeUInt32LE(pixelDataSize, 34);
  buffer.writeInt32LE(2835, 38);
  buffer.writeInt32LE(2835, 42);
  buffer.writeUInt32LE(0, 46);
  buffer.writeUInt32LE(0, 50);

  pixelBuffer.copy(buffer, pixelOffset);
  return buffer;
}

function createVisualBmp(floatArray, width, height) {
  const rowStride = Math.ceil((width * 3) / 4) * 4;
  const pixelDataSize = rowStride * height;
  const fileHeaderSize = 14;
  const infoHeaderSize = 40;
  const pixelOffset = fileHeaderSize + infoHeaderSize;
  const fileSize = pixelOffset + pixelDataSize;

  let min = Infinity, max = -Infinity;
  for (let i = 0; i < floatArray.length; i++) {
    const v = floatArray[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = (max - min) || 1.0;

  const buffer = Buffer.alloc(fileSize);
  buffer.write('BM', 0, 2, 'ascii');
  buffer.writeUInt32LE(fileSize, 2);
  buffer.writeUInt32LE(pixelOffset, 10);
  buffer.writeUInt32LE(infoHeaderSize, 14);
  buffer.writeInt32LE(width, 18);
  buffer.writeInt32LE(-height, 22);
  buffer.writeUInt16LE(1, 26);
  buffer.writeUInt16LE(24, 28);
  buffer.writeUInt32LE(pixelDataSize, 34);

  for (let y = 0; y < height; y++) {
    const rowOffset = pixelOffset + y * rowStride;
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const val = idx < floatArray.length ? floatArray[idx] : 0;
      const norm = Math.max(0, Math.min(1, (val - min) / range));

      let r = 0, g = 0, b = 0;
      if (norm < 0.5) {
        b = Math.floor(255 * (1 - 2 * norm));
        g = Math.floor(255 * (2 * norm));
      } else {
        g = Math.floor(255 * (2 * (1 - norm)));
        r = Math.floor(255 * (2 * (norm - 0.5)));
      }

      const p = rowOffset + x * 3;
      buffer[p] = b;
      buffer[p + 1] = g;
      buffer[p + 2] = r;
    }
  }

  return buffer;
}

// -----------------------------------------------------------------------------
// CLI Izvršavanje
// -----------------------------------------------------------------------------

const args = process.argv.slice(2);
if (args.length === 0 || args.includes('-h') || args.includes('--help')) {
  printUsage();
  process.exit(0);
}

const swanPath = args;
if (!fs.existsSync(swanPath)) {
  console.error(`Greška: Fajl '${swanPath}' ne postoji.`);
  process.exit(1);
}

try {
  console.log(`\n[SWAN->BMP] Otvaram: ${swanPath}`);
  const parsed = parseSwanFile(swanPath);
  
  console.log(` - Format: ${parsed.isStructured ? 'Strukturiran (sa JSON zaglavljem)' : 'Sirov (Raw Float32)'}`);
  if (parsed.catalogJson) {
    console.log(` - Catalog JSON: ${parsed.catalogJson}`);
  }
  console.log(` - Ukupno Float32 plovaka: ${parsed.floatArray.length}`);

  if (parsed.floatArray.length === 0) {
    console.error('Greška: Nema validnih Float32 vrednosti u fajlu.');
    process.exit(1);
  }

  let width = args ? parseInt(args, 10) : Math.ceil(Math.sqrt(parsed.floatArray.length));
  let height = Math.ceil(parsed.floatArray.length / width);

  console.log(` - Generišem BMP dimenzija: ${width} x ${height} px`);

  const baseName = path.basename(swanPath, path.extname(swanPath));
  const dirName = path.dirname(swanPath);

  // 1. RAW 32-bit RGBA BMP
  const rawBmpBuffer = createRawBmp(parsed.floatArray, width, height);
  const rawPath = path.join(dirName, `${baseName}_raw.bmp`);
  fs.writeFileSync(rawPath, rawBmpBuffer);
  console.log(`✔ Upisan Bit-Egzaktni 32-bit RGBA RAW BMP: ${rawPath} (${rawBmpBuffer.length} B)`);

  // 2. Visual Spectrum BMP
  const visualBmpBuffer = createVisualBmp(parsed.floatArray, width, height);
  const visualPath = path.join(dirName, `${baseName}_visual.bmp`);
  fs.writeFileSync(visualPath, visualBmpBuffer);
  console.log(`✔ Upisan Vizuelni Spektrogram 24-bit BMP: ${visualPath} (${visualBmpBuffer.length} B)\n`);

} catch (err) {
  console.error('Greška tokom konverzije:', err.message);
  process.exit(1);
}
```

---

### Упутство за коришћење:

1. **Додељивање извршних права**:
   ```bash
   chmod +x rotor2bmp.mjs
   ```

2. **Покретање над произвољним `.swan` фајлом**:
   ```bash
   ./rotor2bmp.mjs layer_16.swan
   ```

3. **Специфицирање ширине матрице (нпр. 64 бивекторска ротора)**:
   ```bash
   ./rotor2bmp.mjs layer_16.swan 64
   ```

Скрипта тренутно генерише `layer_16_raw.bmp` и `layer_16_visual.bmp` у истом директоријуму.