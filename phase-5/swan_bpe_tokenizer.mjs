/**
 * SWAN Pure-JS Byte-Level BPE Tokenizer
 * Loads HuggingFace tokenizers.json (BPE + ByteLevel) for Qwen3.8 / Qwen2-style models.
 *
 * Correctness over speed: full merge application, NFC, special tokens, chat template.
 * Suitable for parity tests against the official tokenizer.
 *
 * Vanilla ES Module — zero external dependencies.
 */

import { Tensor } from './swan_transformers_webgpu.mjs';

function bytesToUnicode() {
  const bs = [];
  const cs = [];
  for (let i = 33; i <= 126; i++) { bs.push(i); cs.push(i); }
  for (let i = 161; i <= 172; i++) { bs.push(i); cs.push(i); }
  for (let i = 174; i <= 255; i++) { bs.push(i); cs.push(i); }
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const byteEncoder = new Map();
  const byteDecoder = new Map();
  for (let i = 0; i < bs.length; i++) {
    byteEncoder.set(bs[i], String.fromCharCode(cs[i]));
    byteDecoder.set(String.fromCharCode(cs[i]), bs[i]);
  }
  return { byteEncoder, byteDecoder };
}

const { byteEncoder, byteDecoder } = bytesToUnicode();

function getPairs(word) {
  const pairs = new Set();
  let prev = word[0];
  for (let i = 1; i < word.length; i++) {
    pairs.add(prev + '\0' + word[i]);
    prev = word[i];
  }
  return pairs;
}

export class SwanBPETokenizer {
  constructor(options = {}) {
    this.vocabSize = options.vocabSize || 248320;
    this.vocab = new Map();
    this.idToToken = new Map();
    this.bpeRanks = new Map();
    this.specialTokens = new Map();
    this.specialIds = new Set();
    this.cache = new Map();
    this.eosTokenId = 248046;
    this.padTokenId = 248044;
    this.bosTokenId = null;
    this.loaded = false;
    this.modelPath = options.modelPath || 'Qwen/Qwen3.8-27B';
  }

  async load(tokenizerJsonPath = './model/tokenizer.json') {
    let data = null;
    if (typeof process !== 'undefined' && process.versions?.node) {
      const candidates = [tokenizerJsonPath, './model/tokenizer.json', './phase-5/model/tokenizer.json', '../model/tokenizer.json'];
      const fs = await import('node:fs/promises');
      for (const p of candidates) {
        try {
          data = JSON.parse(await fs.readFile(p, 'utf-8'));
          break;
        } catch { /* next */ }
      }
    }
    if (!data && typeof fetch !== 'undefined') {
      try {
        const res = await fetch(tokenizerJsonPath);
        if (res.ok) data = await res.json();
      } catch { /* ignore */ }
    }
    if (!data) {
      console.warn('[SwanBPETokenizer] tokenizer.json not found — byte fallback');
      this._initByteFallback();
      return false;
    }
    this._loadFromObject(data);
    this.loaded = true;
    return true;
  }

  _loadFromObject(data) {
    const model = data.model || {};
    for (const [tok, id] of Object.entries(model.vocab || {})) {
      const nid = Number(id);
      this.vocab.set(tok, nid);
      this.idToToken.set(nid, tok);
    }
    const merges = model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      let a, b;
      if (Array.isArray(m)) { a = m[0]; b = m[1]; }
      else {
        const sp = String(m).indexOf(' ');
        a = String(m).slice(0, sp);
        b = String(m).slice(sp + 1);
      }
      this.bpeRanks.set(a + '\0' + b, i);
    }
    for (const t of (data.added_tokens || [])) {
      this.vocab.set(t.content, t.id);
      this.idToToken.set(t.id, t.content);
      if (t.special) {
        this.specialTokens.set(t.content, t.id);
        this.specialIds.add(t.id);
      }
    }
    if (this.specialTokens.has('<|im_end|>')) this.eosTokenId = this.specialTokens.get('<|im_end|>');
    if (this.specialTokens.has('<|endoftext|>')) this.padTokenId = this.specialTokens.get('<|endoftext|>');
    this.vocabSize = Math.max(this.vocabSize, this.idToToken.size);
  }

  _initByteFallback() {
    for (let b = 0; b < 256; b++) {
      const ch = byteEncoder.get(b);
      this.vocab.set(ch, b);
      this.idToToken.set(b, ch);
    }
    const specials = { '<|endoftext|>': 248044, '<|im_start|>': 248045, '<|im_end|>': 248046 };
    for (const [c, id] of Object.entries(specials)) {
      this.vocab.set(c, id);
      this.idToToken.set(id, c);
      this.specialTokens.set(c, id);
      this.specialIds.add(id);
    }
    this.eosTokenId = 248046;
    this.padTokenId = 248044;
    this.loaded = true;
  }

  static async from_pretrained(modelPath, options = {}) {
    const tok = new SwanBPETokenizer({ ...options, modelPath });
    await tok.load(options.tokenizerJsonPath || './model/tokenizer.json');
    return tok;
  }

  bpe(token) {
    if (this.cache.has(token)) return this.cache.get(token);
    if (token.length === 0) return [];
    let word = token.split('');
    let pairs = getPairs(word);
    if (pairs.size === 0) {
      this.cache.set(token, [token]);
      return [token];
    }
    while (true) {
      let minRank = Infinity;
      let bigram = null;
      for (const p of pairs) {
        const r = this.bpeRanks.get(p);
        if (r !== undefined && r < minRank) { minRank = r; bigram = p; }
      }
      if (bigram === null) break;
      const [first, second] = bigram.split('\0');
      const newWord = [];
      let i = 0;
      while (i < word.length) {
        const j = word.indexOf(first, i);
        if (j === -1) { newWord.push(...word.slice(i)); break; }
        newWord.push(...word.slice(i, j));
        if (j < word.length - 1 && word[j + 1] === second) {
          newWord.push(first + second);
          i = j + 2;
        } else {
          newWord.push(word[j]);
          i = j + 1;
        }
      }
      word = newWord;
      if (word.length === 1) break;
      pairs = getPairs(word);
    }
    this.cache.set(token, word);
    return word;
  }

  _pretokenize(text) {
    text = text.normalize('NFC');
    const re = /('s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
    const parts = [];
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m[0].length) parts.push(m[0]);
    }
    if (parts.length === 0 && text.length) parts.push(text);
    return parts;
  }

  _toByteLevel(piece) {
    const bytes = new TextEncoder().encode(piece);
    let s = '';
    for (const b of bytes) s += byteEncoder.get(b);
    return s;
  }

  encode(text) {
    if (typeof text !== 'string') text = String(text);
    if (this.specialTokens.has(text)) {
      return new Tensor('int32', Int32Array.from([this.specialTokens.get(text)]), [1, 1]);
    }
    const specialPattern = [...this.specialTokens.keys()]
      .sort((a, b) => b.length - a.length)
      .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('|');
    const chunks = specialPattern
      ? text.split(new RegExp('(' + specialPattern + ')', 'g')).filter((c) => c.length)
      : [text];
    const ids = [];
    for (const chunk of chunks) {
      if (this.specialTokens.has(chunk)) {
        ids.push(this.specialTokens.get(chunk));
        continue;
      }
      for (const pt of this._pretokenize(chunk)) {
        const pieces = this.bpe(this._toByteLevel(pt));
        for (const p of pieces) {
          const id = this.vocab.get(p);
          if (id !== undefined) ids.push(id);
          else {
            for (const ch of p) {
              const bid = this.vocab.get(ch);
              if (bid !== undefined) ids.push(bid);
            }
          }
        }
      }
    }
    return new Tensor('int32', Int32Array.from(ids), [1, ids.length]);
  }

  decode(tokenIds, options = {}) {
    const arr = tokenIds instanceof Tensor ? tokenIds.data : tokenIds;
    const skipSpecial = options.skip_special_tokens ?? false;
    let text = '';
    for (let i = 0; i < arr.length; i++) {
      const id = arr[i];
      if (skipSpecial && this.specialIds.has(id)) continue;
      const tok = this.idToToken.get(id);
      if (tok !== undefined) text += tok;
    }
    const bytes = [];
    for (const ch of text) {
      const b = byteDecoder.get(ch);
      if (b !== undefined) bytes.push(b);
    }
    try {
      return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(bytes));
    } catch {
      return text;
    }
  }

  apply_chat_template(messages, options = {}) {
    let formatted = '';
    for (const msg of messages) {
      formatted += `<|im_start|>${msg.role || 'user'}\n${msg.content ?? ''}<|im_end|>\n`;
    }
    if (options.add_generation_prompt) formatted += '<|im_start|>assistant\n';
    return options.tokenize ? this.encode(formatted) : formatted;
  }
}
