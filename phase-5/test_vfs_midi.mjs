/**
 * Unit Test Suite za BivectorVFS (32-bit Aligned Stream VFS, WebGPU & MIDI AudioWorklet Bus)
 */

import { BivectorVFS, MidiAudioStreamBus } from './swan_vfs_midi.mjs';

function assert(condition, message) {
  if (!condition) {
    console.error(`❌ TEST FAILED: ${message}`);
    throw new Error(`Assertion failed: ${message}`);
  } else {
    console.log(`  ✅ ${message}`);
  }
}

function assertClose(a, b, eps = 1e-4, message = "") {
  assert(Math.abs(a - b) < eps, `${message} (očekivano ${b}, dobijeno ${a})`);
}

async function runVFSTests() {
  console.log("=================================================");
  console.log("🚀 BIVECTOR VFS & MIDI AUDIOWORKLET SUITE");
  console.log("=================================================\n");

  const vfs = new BivectorVFS();

  // 1. Priprema 32-bit poravnatog Float32 bafera (16 elemenata = 64 bajta)
  const floatData = new Float32Array([
    1.0, 2.0, 3.0, 4.0,
    5.0, 6.0, 7.0, 8.0,
    9.0, 10.0, 11.0, 12.0,
    13.0, 14.0, 15.0, 16.0
  ]);
  const rawBuffer = floatData.buffer;

  vfs.registerFile("layer_0_0.bmp", rawBuffer, { format: "Float32", layers: 64 });

  console.log("📌 1. Testiranje registracije i 32-bit poravnanja");
  assert(vfs.files.has("layer_0_0.bmp"), "Fajl je uspešno registrovan u VFS-u");
  assert(vfs.files.get("layer_0_0.bmp").size === 64, "Veličina bafera je tačno 64 bajta (32-bit poravnato)");

  console.log("\n📌 2. Testiranje direktnog adresiranja preko byteOffset i byteLength");
  // Čitanje 2. bloka od 4 float-a (offset = 16 bajtova, length = 16 bajtova)
  const range1 = vfs.readRange("layer_0_0.bmp", 16, 16);
  assert(range1.byteOffset === 16, "byteOffset je 16");
  assert(range1.byteLength === 16, "byteLength je 16");
  assert(range1.float32View.length === 4, "Float32 view sadrži tačno 4 elementa");
  assertClose(range1.float32View[0], 5.0, 1e-5, "Prvi element u slice-u je 5.0");
  assertClose(range1.float32View[3], 8.0, 1e-5, "Četvrti element u slice-u je 8.0");

  console.log("\n📌 3. Testiranje provere neporavnatih offset-a (Alignment Error Handling)");
  let unalignedErrorCaught = false;
  try {
    // Offset 3 nije deljiv sa 4 (32 bita)
    vfs.readRange("layer_0_0.bmp", 3, 16);
  } catch (err) {
    unalignedErrorCaught = true;
    assert(err.message.includes("Greska poravnanja"), "Detektovan neporavnat byteOffset i bačena odgovarajuća greška");
  }
  assert(unalignedErrorCaught, "Sistem je odbio neporavnat byteOffset");

  console.log("\n📌 4. Testiranje BYOB Streaming Reader-a nad VFS fajlom");
  const stream = vfs.createBYOBStream("layer_0_0.bmp", 0, 32);
  const reader = stream.getReader();

  const { done, value } = await reader.read();
  assert(!done, "Stream je uspešno pročitao prvi chunk");
  assert(value.byteLength === 32, "Pročitani chunk ima tačno 32 bajta");

  const streamedFloat32 = new Float32Array(value.buffer, value.byteOffset, value.byteLength / 4);
  assertClose(streamedFloat32[0], 1.0, 1e-5, "Prvi strimovani float je 1.0");
  assertClose(streamedFloat32[7], 8.0, 1e-5, "Osmi strimovani float je 8.0");

  reader.releaseLock();

  console.log("\n📌 5. Testiranje MIDI Stream Bus klase");
  const midiBus = new MidiAudioStreamBus();
  assert(typeof midiBus.sendNoteOn === "function", "MidiAudioStreamBus ima definisanu sendNoteOn metodu");
  assert(typeof midiBus.sendControlChange === "function", "MidiAudioStreamBus ima sendControlChange za WebGPU modulaciju");

  console.log("\n=================================================");
  console.log("🎉 USPEH: Svi VFS, 32-bit alignment i MIDI testovi prošli!");
  console.log("=================================================");
}

runVFSTests().catch(err => {
  console.error("❌ Validacija VFS nije uspela:", err);
  process.exit(1);
});
