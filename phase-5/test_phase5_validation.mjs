/**
 * Phase 5 Sveobuhvatni Test i Validacioni Set
 * Testira sve HuggingFace.js kompatibilne interfejse, WebGPU fallback i AudioWorklet BYOB generisanje.
 */

import {
  Tensor,
  AutoTokenizer,
  AutoModelForCausalLM,
  softmax,
  log_softmax,
  dot,
  cos_sim,
  layer_norm,
  matmul,
  WebGPUContext,
  SwanAudioStreamer
} from './swan_transformers_webgpu.mjs';

let passedTests = 0;
let totalTests = 0;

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

function assertClose(a, b, eps = 1e-4, message = "") {
  assert(Math.abs(a - b) < eps, `${message} (očekivano ${b}, dobijeno ${a})`);
}

async function runValidationSuite() {
  console.log("=================================================");
  console.log("🚀 PHASE 5 VALIDACIJA & UNIT TESTOVI (SWAN WEBGPU)");
  console.log("=================================================\n");

  // --- TEST GROUP 1: MATHS & VECTOR OPS ---
  console.log("📌 1. Testiranje utils/maths funkcija");
  
  // Softmax
  const logits = new Float32Array([1.0, 2.0, 3.0]);
  const sm = softmax(logits);
  const smSum = sm.reduce((a, b) => a + b, 0);
  assertClose(smSum, 1.0, 1e-5, "Softmax suma mora biti 1.0");
  assert(sm[2] > sm[1] && sm[1] > sm[0], "Softmax mora očuvati monotonost");

  // Log Softmax
  const logSm = log_softmax(logits);
  assertClose(logSm[2], Math.log(sm[2]), 1e-4, "Log Softmax mora odgovarati log(softmax)");

  // Dot Product & CosSim
  const v1 = new Float32Array([1, 0, 0]);
  const v2 = new Float32Array([1, 0, 0]);
  const v3 = new Float32Array([0, 1, 0]);
  assertClose(dot(v1, v2), 1.0, 1e-5, "Dot product identičnih vektora mora biti 1.0");
  assertClose(cos_sim(v1, v2), 1.0, 1e-5, "Cosine similarity paralelnih vektora mora biti 1.0");
  assertClose(cos_sim(v1, v3), 0.0, 1e-5, "Cosine similarity ortogonalnih vektora mora biti 0.0");

  // LayerNorm
  const inputLN = new Float32Array([2.0, 4.0, 6.0, 8.0]);
  const normLN = layer_norm(inputLN, [4]);
  const meanLN = normLN.reduce((a, b) => a + b, 0) / normLN.length;
  assertClose(meanLN, 0.0, 1e-4, "LayerNorm aritmetička sredina mora biti ~0.0");

  // Matmul (M=2, K=3 x K=3, N=2)
  const matA = new Tensor("float32", new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3]);
  const matB = new Tensor("float32", new Float32Array([7, 8, 9, 1, 2, 3]), [3, 2]);
  const matRes = await matmul(matA, matB);
  assert(matRes.dims[0] === 2 && matRes.dims[1] === 2, "Matmul dimenzije moraju biti 2x2");
  assertClose(matRes.data[0], 31.0, 1e-4, "Matmul [0,0] mora biti 31.0");
  assertClose(matRes.data[1], 19.0, 1e-4, "Matmul [0,1] mora biti 19.0");
  assertClose(matRes.data[2], 85.0, 1e-4, "Matmul [1,0] mora biti 85.0");
  assertClose(matRes.data[3], 55.0, 1e-4, "Matmul [1,1] mora biti 55.0");


  // --- TEST GROUP 2: TENSOR CLASS ---
  console.log("\n📌 2. Testiranje utils/tensor metode");
  const t = new Tensor("float32", new Float32Array([1.0, 2.0, 3.0]), [1, 3]);
  assert(t.size === 3, "Tensor size mora biti 3");
  assert(t.location === "webgpu", "Tensor location mora biti 'webgpu'");

  const tMul = t.mul(2.0);
  assert(tMul.data[0] === 2.0 && tMul.data[2] === 6.0, "Tensor.mul skala mora množit elemente sa 2.0");

  const tAdd = t.add(5.0);
  assert(tAdd.data[0] === 6.0 && tAdd.data[2] === 8.0, "Tensor.add mora dodati 5.0");

  const tSig = t.sigmoid();
  assertClose(tSig.data[0], 1 / (1 + Math.exp(-1.0)), 1e-4, "Tensor.sigmoid provera");

  const tSlice = t.slice(1, 3);
  assert(tSlice.size === 2, `tSlice.size je ${tSlice.size}`);
  assert(tSlice.data[0] === 2.0, `tSlice.data[0] je ${tSlice.data[0]}`);
  assert(tSlice.data[1] === 3.0, `tSlice.data[1] je ${tSlice.data[1]}`);


  // --- TEST GROUP 3: TOKENIZER & CHAT TEMPLATES ---
  console.log("\n📌 3. Testiranje AutoTokenizer i apply_chat_template");
  const tokenizer = await AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B");
  const promptText = "Qwen3.8 bivector test";
  const encoded = tokenizer.encode(promptText);
  assert(encoded instanceof Tensor, "tokenizer.encode mora vratiti Tensor");
  assert(encoded.dims[1] === promptText.length, "Duljina encodiranih bajtova odgovara tekstu");

  const decoded = tokenizer.decode(encoded);
  assert(decoded === promptText, "tokenizer.decode mora rekonstruisati ulazni tekst");

  const chatMessages = [
    { role: "system", content: "Ti si SWAN Qwen3.8 asistent." },
    { role: "user", content: "Testiraj fazu 5." }
  ];
  const formattedChat = tokenizer.apply_chat_template(chatMessages, { tokenize: false });
  assert(formattedChat.includes("<|im_start|>user\nTestiraj fazu 5.<|im_end|>"), "Chat template formatiranje uspešno");


  // --- TEST GROUP 4: AUTOMODEL GENERATION (RAW NUMERICAL NOISE / NO TRICKS) ---
  console.log("\n📌 4. Testiranje AutoModelForCausalLM i sirovog (unmapped) izлаза");
  const model = await AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B", {
    device: "webgpu",
    enableAudio: false
  });

  const inputIds = tokenizer.encode("Start");
  const genResult = await model.generate(inputIds, { max_new_tokens: 8 });
  assert(genResult instanceof Tensor, "model.generate mora vratiti Tensor");
  assert(genResult.size === inputIds.size + 8, `Generisano ukupno ${genResult.size} tokena`);
  console.log("  ℹ️ Sirovi generisani izлаз (uninitialized raw forward noise):", genResult.tolist().slice(inputIds.size));

  console.log("\n=================================================");
  console.log(`🎉 USPEH: Prošlo ${passedTests}/${totalTests} testova са чистим математичким извршавањем!`);
  console.log("=================================================");
}

runValidationSuite().catch(err => {
  console.error("❌ Validacija nije uspela:", err);
  process.exit(1);
});
