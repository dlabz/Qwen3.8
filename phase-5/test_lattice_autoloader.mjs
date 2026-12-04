/**
 * Rigorous Validation & Test Suite for Multi-Dimensional Irrational Lattices & Layer Auto-Loader
 */

import { IrrationalLattice, IRRATIONAL_CONSTANTS } from './swan_irrational_lattice.mjs';
import { SwanLayerAutoLoader } from './swan_layer_auto_loader.mjs';

let totalTests = 0;
let passedTests = 0;

function assert(condition, message) {
  totalTests++;
  if (!condition) {
    console.error(`❌ TEST FAILED: ${message}`);
    throw new Error(`Assertion failed: ${message}`);
  } else {
    passedTests++;
    console.log(`  ✅ ${message}`);
  }
}

function assertClose(a, b, eps = 1e-3, message = "") {
  assert(Math.abs(a - b) < eps, `${message} (očekivano ${b}, dobijeno ${a})`);
}

async function runTestSuite() {
  console.log("=================================================");
  console.log("🚀 MULTI-DIMENSIONAL IRRATIONAL LATTICE & AUTO-LOADER SUITE");
  console.log("=================================================\n");

  // --- TEST GROUP 1: Multi-Dimensional Irrational Lattices ---
  console.log("📌 1. Testiranje ирационалних решетака разних димензија");

  const testDimensions = [
    { inputDim: 5120, latticeDim: 16, ratio: 'bronze' },
    { inputDim: 5120, latticeDim: 35, ratio: 'golden' },
    { inputDim: 5120, latticeDim: 64, ratio: 'silver' },
    { inputDim: 5120, latticeDim: 128, ratio: 'euler' },
    { inputDim: 5120, latticeDim: 256, ratio: 'pi' },
  ];

  for (const dims of testDimensions) {
    const lattice = new IrrationalLattice(dims.inputDim, dims.latticeDim, dims.ratio);
    assert(lattice.inputDim === dims.inputDim, `Input dim D=${dims.inputDim} za K=${dims.latticeDim}`);
    assert(lattice.latticeDim === dims.latticeDim, `Lattice dim K=${dims.latticeDim}`);
    
    // Provera matrica projekcije
    assert(lattice.projectionMatrix.length === dims.latticeDim * dims.inputDim, `Projection matrix size KxD=${dims.latticeDim * dims.inputDim}`);
    assert(lattice.reconstructionMatrix.length === dims.inputDim * dims.latticeDim, `Reconstruction matrix size DxK=${dims.inputDim * dims.latticeDim}`);

    // Test projekcije ulaznog vektora
    const inputVec = new Float32Array(dims.inputDim).map((_, i) => Math.sin(i * 0.05));
    const projected = lattice.projectToBivectors(inputVec);
    assert(projected.length === dims.latticeDim, `Projekcija vraća bivektor dužine K=${dims.latticeDim}`);

    // Test реконструкције
    const reconstructed = lattice.reconstructFromBivectors(projected);
    assert(reconstructed.length === dims.inputDim, `Rekonstrukcija vraća vektor dužine D=${dims.inputDim}`);

    // Provera da nema NaN ili Infinity
    let hasNaN = false;
    for (let i = 0; i < projected.length; i++) {
      if (!Number.isFinite(projected[i])) hasNaN = true;
    }
    assert(!hasNaN, `Bivektorski izlaz za K=${dims.latticeDim} nema NaN/Inf vrednosti`);
  }

  // --- TEST GROUP 2: Factory Presets ---
  console.log("\n📌 2. Testiranje фабричких ирационалних подешавања (Factory Presets)");
  const qwen35 = IrrationalLattice.createPreset('QWEN_35');
  assert(qwen35.latticeDim === 35 && qwen35.inputDim === 5120, "Preset QWEN_35 kreira 5120 -> 35 golden lattice");

  const highRes128 = IrrationalLattice.createPreset('HIGH_RES_128');
  assert(highRes128.latticeDim === 128 && highRes128.inputDim === 5120, "Preset HIGH_RES_128 kreira 5120 -> 128 golden lattice");


  // --- TEST GROUP 3: Automated Layer Loader & VFS Registration ---
  console.log("\n📌 3. Testiranje Automatskog Учитавача Слојева (SwanLayerAutoLoader)");
  const autoLoader = new SwanLayerAutoLoader({
    localDir: "./phase-5/model",
    verbose: false
  });

  // Učitavanje embed_tokens, layer_0_0, layer_1_1, lm_head
  const embedStatus = await autoLoader.loadLayer('embed_tokens', 35);
  assert(embedStatus.loaded, "Sloj embed_tokens.bmp je uspešno registrovan u VFS");
  assert(embedStatus.byteSize % 4 === 0, "Memorijski bafer za embed_tokens je 32-bitno poravnat");

  const layersBatch = await autoLoader.loadLayerRange(0, 4, 64);
  assert(layersBatch.length === 4, "Uspešno učitana serija od 4 sloja (layer_0_0 do layer_3_3)");
  assert(layersBatch[0].latticeDim === 64, "Sloj 0 je konfigurisan sa K=64 bivektorskom rešetkom");

  const lmHeadStatus = await autoLoader.loadLayer('lm_head', 128);
  assert(lmHeadStatus.loaded, "Sloj lm_head.bmp je uspešno registrovan sa K=128");


  // --- TEST GROUP 4: Direct Layer Forward Pass through Irrational Lattice ---
  console.log("\n📌 4. Prolaz кроз слојеве ирационалне решетке (Forward Execution)");
  const testInput = new Float32Array(5120).map((_, i) => (i % 10) * 0.1);
  const layer0Output = autoLoader.executeLayerForward('layer_0_0.bmp', testInput, 64);

  assert(layer0Output.length === 5120, "Forward prolaz vraћа вектор димензије D=5120");
  
  let validOutput = true;
  for (let i = 0; i < layer0Output.length; i++) {
    if (!Number.isFinite(layer0Output[i])) validOutput = false;
  }
  assert(validOutput, "Forward izlaz садржи искључиво валидне 32-битке Float вредности");

  console.log("\n=================================================");
  console.log(`🎉 USPEH: Svi testovi iracionalnih rešetki i autoloadera su prošli (${passedTests}/${totalTests})!`);
  console.log("=================================================");
}

runTestSuite().catch(err => {
  console.error("❌ Test suite failed:", err);
  process.exit(1);
});
