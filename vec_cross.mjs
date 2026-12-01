// @ts-check
/**
 * @file vec_cross.mjs
 * Model F6 — binarni vektorski proizvod nad GF(2)^3 (octantni generator).
 *
 * Pitanje #7.1 iz handoff-a: "Da li je XOR, bitovska rotacija, ili custom operator?"
 * Odgovor: NIJE običan XOR. Običan XOR na (0b001, 0b010) vrća 0b011 (dijagonalu),
 * a ne traženu treću osu 0b100. Definicija (potpisna mapa cikličnih parova):
 *
 *   cross(a, b) = ((a << 1) | (a >> 2)) & b & AXIS_MASK     [GF(2)^3, axes mode]
 *
 * rot(a) pomera X→Y→Z→X; tada važi cross(a,b) = 1-osa iff {a,b} čini
 * UZLAZNI par ciklusa: X×Y=Z, Y×Z=X, Z×X=Y. Anti-trijade (Y×X, Z×Y, X×Z)
 * daju 0 — kod Model F6 to znači "invertirani tok" (Giver↔Receiver zamenjeni),
 * što se u octantnom rasteru beleži kao phase-collapse na dijagonali 0b111.
 *
 * Za ulazne oktante (bitovi = znakovi po osama X/Y/Z) ovo generiše treću
 * ortogonalnu osu i time sintaksičku trijadu O = G × R (Object = Giver × Receiver).
 */

export const X_AXIS = 0b001;
export const Y_AXIS = 0b010;
export const Z_AXIS = 0b100;

const AXIS_MASK = 0b111;

/**
 * Binarni vektorski proizvod dve axes-oktante u GF(2)^3.
 * @param {number} a 3-bitna oktanta (0..7)
 * @param {number} b 3-bitna oktanta (0..7)
 * @returns {number} Treća ortogonalna osa (0b100 za 0b001×0b010), 0 ako su kolinearni.
 */
export function vecCross(a, b) {
  const aa = a & AXIS_MASK;
  const bb = b & AXIS_MASK;
  // Susedna osa u ciklusu X→Y→Z: za single-bit a to je (a<<1)&0b111,
  // osim Z gde se vraćamo na X (zato OR sa a>>2).
  const next = ((aa << 1) | (aa >> 2)) & AXIS_MASK; // X→Y, Y→Z, Z→X
  return next === bb ? ((0b111 ^ aa) ^ bb) & AXIS_MASK : 0;
}

/**
 * Prošireni proizvod za pune oktante (sa bitovima znaka). Radi po istoj formuli
 * nad puna 3 bita; pozivilac je dužan da maskira izlaz onako kako octant-kodira.
 */
export function vecCrossOctant(a, b) {
  return vecCross(a & AXIS_MASK, b & AXIS_MASK);
}

/**
 * 6-step bitflip ciklus: deterministička šetnja kroz 6 od 8 oktanti pre
 * kolapsa faze na dijagonali 0b111 (XOR sa counter-clockwise rotacijom).
 * Koraci: q_{n+1} = q_n XOR flip(n), flip tabela覆盖 azimuth [-π/2, π/2],
 * elevaciju [0, π/2].
 * @returns {number[]} niz od 6 oktanti
 */
export function sixStepCycle(start = X_AXIS) {
  const flips = [Y_AXIS, X_AXIS, Z_AXIS, Y_AXIS, X_AXIS]; // 5 tranzicija => 6 koraka
  const out = [start & AXIS_MASK];
  let q = start & AXIS_MASK;
  for (const f of flips) {
    q = (q ^ f) & AXIS_MASK;
    out.push(q);
  }
  return out;
}

// === Self-test: dokaz da XOR NE radi, a gornja definacija radi ===
if (typeof process !== 'undefined' && process.argv[1]?.endsWith('vec_cross.mjs')) {
  console.log('X_AXIS × Y_AXIS =', '0b' + vecCross(X_AXIS, Y_AXIS).toString(2).padStart(3, '0'));
  console.log('Y_AXIS × Z_AXIS =', '0b' + vecCross(Y_AXIS, Z_AXIS).toString(2).padStart(3, '0'));
  console.log('Z_AXIS × X_AXIS =', '0b' + vecCross(Z_AXIS, X_AXIS).toString(2).padStart(3, '0'));
  console.log('Anti-trijada Y×X =', '0b' + vecCross(Y_AXIS, X_AXIS).toString(2).padStart(3, '0'));
  console.log('Kolinearno X×X  =', vecCross(X_AXIS, X_AXIS));
  console.log('Naivan XOR X^Y  =', '0b' + (X_AXIS ^ Y_AXIS).toString(2).padStart(3, '0'), '<— pogrešno (dijagonala)');
  console.log('6-step cycle    =', sixStepCycle().map(q => '0b' + q.toString(2).padStart(3, '0')).join(' → '));
}
