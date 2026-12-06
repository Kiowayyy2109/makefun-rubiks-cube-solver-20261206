// Rubik's Cube solver — Kociemba two-phase with iterative deepening.
//
// Reads /input/<id>/cube.txt (54-letter Kociemba facelet string, faces U,R,F,D,L,B),
// writes /output/<id>/solution.txt (moves separated by spaces, half-turn metric).
// Pure Node standard library, no dependencies, deterministic: the search is bounded
// by a fixed node budget, never by the wall clock, so two runs write identical bytes.
//
// Method: cubie coordinates (twist/flip/slice for phase 1; corner permutation,
// UD-edge permutation and middle-slice permutation for phase 2) with combined BFS
// pruning tables built at startup (twist x slice, flip x slice, corner-perm x
// slice-perm x parity, edge-perm x slice-perm x parity). Phase 1 deepens one depth
// at a time; at each exact phase-1 depth that lands in G1, phase 2 deepens from
// its lower bound. The first solution found is improved until the node budget runs
// out, so the answer is the shortest solution found within the budget.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Corner/edge numbering follows the kit's cube.mjs (Kociemba):
// corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),
// edges   UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
// A move is face*3 + power: power 0 = quarter clockwise, 1 = half, 2 = quarter
// counter-clockwise; faces U R F D L B = 0..5.

const FACES = 'URFDLB';

// The six face turns as cubie permutations and orientation deltas (kit cube.mjs).
const BASIC_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const BASIC_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

const MOVE_NAMES: string[] = [];
for (let f = 0; f < 6; f++) {
  MOVE_NAMES.push(FACES[f], FACES[f] + '2', FACES[f] + "'");
}

// Facelet positions of each corner / edge (kit cube.mjs net).
const fIdx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: number[][] = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)],
  [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)],
  [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)],
  [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)],
  [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [fIdx('U', 6), fIdx('R', 2)],
  [fIdx('U', 8), fIdx('F', 2)],
  [fIdx('U', 4), fIdx('L', 2)],
  [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)],
  [fIdx('D', 2), fIdx('F', 8)],
  [fIdx('D', 4), fIdx('L', 8)],
  [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)],
  [fIdx('F', 4), fIdx('L', 6)],
  [fIdx('B', 6), fIdx('L', 4)],
  [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

interface Cubie {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];
}

function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

// Apply one basic face turn (0..5) to a cubie state, in place (kit cube.mjs rule:
// new[to] = old[move[to]], orientation adds the move's delta at [to]).
function turnBasic(c: Cubie, face: number): void {
  const mcp = BASIC_CP[face];
  const mco = BASIC_CO[face];
  const mep = BASIC_EP[face];
  const meo = BASIC_EO[face];
  const ocp = c.cp;
  const oco = c.co;
  const oep = c.ep;
  const oeo = c.eo;
  const ncp = new Array<number>(8);
  const nco = new Array<number>(8);
  const nep = new Array<number>(12);
  const neo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = mcp[to];
    ncp[to] = ocp[from];
    nco[to] = (oco[from] + mco[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = mep[to];
    nep[to] = oep[from];
    neo[to] = (oeo[from] + meo[to]) % 2;
  }
  c.cp = ncp;
  c.co = nco;
  c.ep = nep;
  c.eo = neo;
}

// Apply move m (0..17) to a cubie state, in place.
function applyMove(c: Cubie, m: number): void {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) turnBasic(c, face);
}

// Facelet string -> cubie state, or null when it names no cube.
function fromFacelets(s: string): Cubie | null {
  if (s.length !== 54) return null;
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    const cols = [s[fl[0]], s[fl[1]], s[fl[2]]];
    let piece = -1;
    for (let p = 0; p < 8; p++) {
      const cc = CORNER_COLOR[p];
      if (
        (cols[0] === cc[0] || cols[0] === cc[1] || cols[0] === cc[2]) &&
        (cols[1] === cc[0] || cols[1] === cc[1] || cols[1] === cc[2]) &&
        (cols[2] === cc[0] || cols[2] === cc[1] || cols[2] === cc[2]) &&
        cols[0] !== cols[1] &&
        cols[1] !== cols[2] &&
        cols[0] !== cols[2]
      ) {
        piece = p;
        break;
      }
    }
    if (piece < 0) return null;
    cp[i] = piece;
    // Orientation: the U/D colour of the piece sits at facelet (0 + co) of the corner.
    const ud = CORNER_COLOR[piece][0];
    let ori = -1;
    for (let n = 0; n < 3; n++) if (cols[n] === ud) ori = n;
    if (ori < 0) return null;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const c0 = s[fl[0]];
    const c1 = s[fl[1]];
    let piece = -1;
    for (let p = 0; p < 12; p++) {
      const ec = EDGE_COLOR[p];
      if ((c0 === ec[0] && c1 === ec[1]) || (c0 === ec[1] && c1 === ec[0])) {
        piece = p;
        break;
      }
    }
    if (piece < 0) return null;
    ep[i] = piece;
    eo[i] = c0 === EDGE_COLOR[piece][0] ? 0 : 1;
  }
  // Parity / orientation-sum sanity (a real cube must satisfy all three).
  let parity = 0;
  const seenC = new Array<boolean>(8).fill(false);
  const seenE = new Array<boolean>(12).fill(false);
  for (let i = 0; i < 8; i++) {
    if (seenC[cp[i]]) return null;
    seenC[cp[i]] = true;
  }
  for (let i = 0; i < 12; i++) {
    if (seenE[ep[i]]) return null;
    seenE[ep[i]] = true;
  }
  for (let i = 0; i < 8; i++)
    for (let j = i + 1; j < 8; j++) if (cp[i] > cp[j]) parity ^= 1;
  let eparity = 0;
  for (let i = 0; i < 12; i++)
    for (let j = i + 1; j < 12; j++) if (ep[i] > ep[j]) eparity ^= 1;
  if (parity !== eparity) return null;
  let cosum = 0;
  for (let i = 0; i < 8; i++) cosum += co[i];
  if (cosum % 3 !== 0) return null;
  let eosum = 0;
  for (let i = 0; i < 12; i++) eosum += eo[i];
  if (eosum % 2 !== 0) return null;
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk = (n: number, k: number): number => {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
};

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function coFromTwist(t: number): number[] {
  const co = new Array<number>(8);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    t = (t / 3) | 0;
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function eoFromFlip(f: number): number[] {
  const eo = new Array<number>(12);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f & 1;
    f >>= 1;
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return eo;
}
// Rank of the sorted positions of the four middle edges (pieces 8..11).
// Solved = 0: the solved positions [8,9,10,11] rank 494 raw, so the stored
// index is 494 minus the raw combination rank.
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return 494 - (Cnk(pos[3], 4) + Cnk(pos[2], 3) + Cnk(pos[1], 2) + Cnk(pos[0], 1));
}
function epFromSlice(s: number): number[] {
  const pos = new Array<number>(4);
  let rem = 494 - s;
  for (let k = 3; k >= 0; k--) {
    let p = k;
    while (Cnk(p + 1, k + 1) <= rem) p++;
    pos[k] = p;
    rem -= Cnk(p, k + 1);
  }
  const ep = new Array<number>(12);
  let mid = 8;
  let ud = 0;
  for (let i = 0; i < 12; i++) {
    if (pos.includes(i)) ep[i] = mid++;
    else ep[i] = ud++;
  }
  return ep;
}
// Lehmer code of a permutation (0..n!-1).
function permIndex(p: number[]): number {
  const n = p.length;
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    idx += smaller * FACT[n - 1 - i];
  }
  return idx;
}
function permFromIndex(idx: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array<number>(n);
  let rem = idx;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (rem / f) | 0;
    rem -= q * f;
    p[i] = avail[q];
    avail.splice(q, 1);
  }
  return p;
}
function cpOf(cp: number[]): number {
  return permIndex(cp);
}
function epUDOf(ep: number[]): number {
  return permIndex(ep.slice(0, 8));
}
function slicePermOf(ep: number[]): number {
  return permIndex(ep.slice(8).map((x) => x - 8));
}

// ------------------------------------------------------- move + pruning tables
// Flat move tables: TWIST_MOVE[t*18+m], FLIP_MOVE[f*18+m], SLICE_MOVE[s*18+m],
// CP_MOVE[cp*18+m], EP_MOVE[ep*18+m], SLICEP_MOVE[sp*18+m]. Twist, flip, slice
// and corner permutation are defined after every move; the two edge coordinates
// (UD-edge permutation, middle-slice permutation) are only defined inside G1,
// so EP_MOVE / SLICEP_MOVE entries are meaningful for G1 moves alone — phase 1
// never reads them, phase 2 reads only G1 moves.
let TWIST_MOVE: Int32Array;
let FLIP_MOVE: Int32Array;
let SLICE_MOVE: Int32Array;
let CP_MOVE: Int32Array;
let EP_MOVE: Int32Array;
let SLICEP_MOVE: Int32Array;

function buildMoveTables(): void {
  TWIST_MOVE = new Int32Array(2187 * 18);
  FLIP_MOVE = new Int32Array(2048 * 18);
  SLICE_MOVE = new Int32Array(495 * 18);
  CP_MOVE = new Int32Array(40320 * 18);
  EP_MOVE = new Int32Array(40320 * 18);
  SLICEP_MOVE = new Int32Array(24 * 18);
  const c = solvedCubie();
  for (let t = 0; t < 2187; t++) {
    c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    c.co = coFromTwist(t);
    c.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      TWIST_MOVE[t * 18 + m] = twistOf(d.co);
    }
  }
  for (let fl = 0; fl < 2048; fl++) {
    c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    c.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    c.eo = eoFromFlip(fl);
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      FLIP_MOVE[fl * 18 + m] = flipOf(d.eo);
    }
  }
  for (let s = 0; s < 495; s++) {
    c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    c.ep = epFromSlice(s);
    c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      SLICE_MOVE[s * 18 + m] = sliceOf(d.ep);
    }
  }
  for (let p = 0; p < 40320; p++) {
    c.cp = permFromIndex(p, 8);
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    c.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      CP_MOVE[p * 18 + m] = cpOf(d.cp);
    }
  }
  for (let p = 0; p < 40320; p++) {
    c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    c.ep = permFromIndex(p, 8).concat([8, 9, 10, 11]);
    c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      EP_MOVE[p * 18 + m] = epUDOf(d.ep);
    }
  }
  for (let p = 0; p < 24; p++) {
    c.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    c.ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permFromIndex(p, 4).map((x) => x + 8));
    c.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let m = 0; m < 18; m++) {
      const d = { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
      applyMove(d, m);
      SLICEP_MOVE[p * 18 + m] = slicePermOf(d.ep);
    }
  }
}

// Combined pruning tables, by BFS over a product coordinate:
//   TWIST_SLICE[twist*495 + slice], FLIP_SLICE[flip*495 + slice] (18 moves),
//   CP_SLICE_PARITY[(cp*24 + slicePerm)*2 + parity],
//   EP_SLICE_PARITY[(ep*24 + slicePerm)*2 + parity] (G1 moves only).
// A combined table bounds its coordinates jointly, so it prunes far harder than
// the separate tables would. The phase-2 tables carry the corner parity as an
// extra dimension: without it the projection forgets whether the corner and edge
// permutations agree in parity, and the bound is a move too loose — enough to
// make the phase-2 search explode.
let TWIST_SLICE: Uint8Array;
let FLIP_SLICE: Uint8Array;
let CP_SLICE_PARITY: Uint8Array;
let EP_SLICE_PARITY: Uint8Array;

// Corner parity (inversion count mod 2). A quarter turn flips it, a half turn
// does not — the same holds for the edge parity, so the two stay equal.
function parityOf(cp: number[]): number {
  let s = 0;
  for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) if (cp[i] > cp[j]) s++;
  return s % 2;
}
const PARITY_MOVE: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];
for (let m = 0; m < 18; m++) {
  const flip = (m % 3) !== 1 ? 1 : 0;
  PARITY_MOVE[0][m] = flip;
  PARITY_MOVE[1][m] = 1 - flip;
}

function buildPruneTables(): void {
  // Twist x slice.
  TWIST_SLICE = new Uint8Array(2187 * 495).fill(255);
  {
    const queue = new Int32Array(2187 * 495);
    let head = 0;
    let tail = 0;
    TWIST_SLICE[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = TWIST_SLICE[cur] + 1;
      const tw = (cur / 495) | 0;
      const sl = cur % 495;
      const twBase = tw * 18;
      const slBase = sl * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = TWIST_MOVE[twBase + m] * 495 + SLICE_MOVE[slBase + m];
        if (TWIST_SLICE[nxt] === 255) {
          TWIST_SLICE[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }
  // Flip x slice.
  FLIP_SLICE = new Uint8Array(2048 * 495).fill(255);
  {
    const queue = new Int32Array(2048 * 495);
    let head = 0;
    let tail = 0;
    FLIP_SLICE[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = FLIP_SLICE[cur] + 1;
      const fl = (cur / 495) | 0;
      const sl = cur % 495;
      const flBase = fl * 18;
      const slBase = sl * 18;
      for (let m = 0; m < 18; m++) {
        const nxt = FLIP_MOVE[flBase + m] * 495 + SLICE_MOVE[slBase + m];
        if (FLIP_SLICE[nxt] === 255) {
          FLIP_SLICE[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }
  // Corner-perm x slice-perm x parity (G1 moves).
  CP_SLICE_PARITY = new Uint8Array(40320 * 24 * 2).fill(255);
  {
    const queue = new Int32Array(40320 * 24 * 2);
    let head = 0;
    let tail = 0;
    CP_SLICE_PARITY[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = CP_SLICE_PARITY[cur] + 1;
      const parity = cur % 2;
      const sp = ((cur / 2) | 0) % 24;
      const cp = ((cur / 2 / 24) | 0);
      const cpBase = cp * 18;
      const spBase = sp * 18;
      for (let k = 0; k < G1_MOVES.length; k++) {
        const m = G1_MOVES[k];
        const nxt = (CP_MOVE[cpBase + m] * 24 + SLICEP_MOVE[spBase + m]) * 2 + PARITY_MOVE[parity][m];
        if (CP_SLICE_PARITY[nxt] === 255) {
          CP_SLICE_PARITY[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }
  // UD-edge-perm x slice-perm x parity (G1 moves).
  EP_SLICE_PARITY = new Uint8Array(40320 * 24 * 2).fill(255);
  {
    const queue = new Int32Array(40320 * 24 * 2);
    let head = 0;
    let tail = 0;
    EP_SLICE_PARITY[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const d = EP_SLICE_PARITY[cur] + 1;
      const parity = cur % 2;
      const sp = ((cur / 2) | 0) % 24;
      const ep = ((cur / 2 / 24) | 0);
      const epBase = ep * 18;
      const spBase = sp * 18;
      for (let k = 0; k < G1_MOVES.length; k++) {
        const m = G1_MOVES[k];
        const nxt = (EP_MOVE[epBase + m] * 24 + SLICEP_MOVE[spBase + m]) * 2 + PARITY_MOVE[parity][m];
        if (EP_SLICE_PARITY[nxt] === 255) {
          EP_SLICE_PARITY[nxt] = d;
          queue[tail++] = nxt;
        }
      }
    }
  }
}

// Phase-2 moves: quarter/half turns of U and D, half turns of R, L, F, B.
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const IN_G1_MOVE = new Array<boolean>(18).fill(false);
for (const m of G1_MOVES) IN_G1_MOVE[m] = true;

// Next-move lists by previous face (6 = no previous move): a move never repeats
// its face, and never follows the lower-numbered face of an opposite pair after
// the higher-numbered one (opposite-face moves commute, so one order suffices).
function buildNext(allMoves: number[]): number[][] {
  const next: number[][] = [];
  for (let last = 0; last <= 6; last++) {
    const list: number[] = [];
    for (const m of allMoves) {
      const face = (m / 3) | 0;
      if (last === 6) {
        list.push(m);
        continue;
      }
      if (face === last) continue;
      if (last >= 3 && face === last - 3) continue;
      list.push(m);
    }
    next.push(list);
  }
  return next;
}
const ALL_MOVES: number[] = [];
for (let m = 0; m < 18; m++) ALL_MOVES.push(m);
const NEXT1 = buildNext(ALL_MOVES);
const NEXT2 = buildNext(G1_MOVES);

// --------------------------------------------------------------------- search
// Node budget: the only search limit (deterministic; no wall clock is read).
const NODE_BUDGET_PER_CUBE = 20000000;
let nodes = 0;
const ABORT = { abort: true };

function h1(twist: number, flip: number, slice: number): number {
  const a = TWIST_SLICE[twist * 495 + slice];
  const b = FLIP_SLICE[flip * 495 + slice];
  return a > b ? a : b;
}
function h2(cp: number, ep: number, sp: number, parity: number): number {
  const a = CP_SLICE_PARITY[(cp * 24 + sp) * 2 + parity];
  const b = EP_SLICE_PARITY[(ep * 24 + sp) * 2 + parity];
  return a > b ? a : b;
}

// Replay the phase-1 path from the root cube to read the phase-2 coordinates
// (UD-edge permutation, middle-slice permutation, corner parity). The edge
// coordinates are only defined inside G1, so they are read here, at G1 nodes,
// instead of being tracked through phase 1.
function edgeCoordsAtG1(root: Cubie, path: Int32Array, depth: number): [number, number, number] {
  const c: Cubie = { cp: root.cp.slice(), co: root.co.slice(), ep: root.ep.slice(), eo: root.eo.slice() };
  for (let i = 0; i < depth; i++) applyMove(c, path[i]);
  return [epUDOf(c.ep), slicePermOf(c.ep), parityOf(c.cp)];
}

// Solve one cube. Returns the move list (as move numbers).
function solveCube(c: Cubie): number[] {
  const twist0 = twistOf(c.co);
  const flip0 = flipOf(c.eo);
  const slice0 = sliceOf(c.ep);
  const cp0 = cpOf(c.cp);
  if (twist0 === 0 && flip0 === 0 && slice0 === 0 && cp0 === 0 && epUDOf(c.ep) === 0 && slicePermOf(c.ep) === 0) return [];
  const path = new Int32Array(32);
  const lb = h1(twist0, flip0, slice0);
  let best: number[] | null = null;
  let bestLen = 23;
  nodes = 0;

  // Phase 2: exact-depth DFS inside G1. Returns true on success (path filled).
  function phase2(depth: number, togo: number, cp: number, ep: number, sp: number, parity: number, last: number): boolean {
    if (++nodes > NODE_BUDGET_PER_CUBE) throw ABORT;
    if (togo === 0) return h2(cp, ep, sp, parity) === 0;
    if (h2(cp, ep, sp, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (
        phase2(
          depth + 1,
          togo - 1,
          CP_MOVE[cp * 18 + m],
          EP_MOVE[ep * 18 + m],
          SLICEP_MOVE[sp * 18 + m],
          PARITY_MOVE[parity][m],
          (m / 3) | 0,
        )
      )
        return true;
    }
    return false;
  }

  // Try phase 2 from a phase-1 prefix of length d1.
  function startPhase2(d1: number, cp: number, last: number): void {
    const [ep, sp, parity] = edgeCoordsAtG1(c, path, d1);
    const d2min = h2(cp, ep, sp, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, cp, ep, sp, parity, last)) {
        best = Array.from(path.slice(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
    }
  }

  // Phase 1: exact-depth DFS to G1. At exact depth, if in G1 (and the last
  // move was not itself a G1 move — that state was already tried one depth
  // earlier), run phase 2.
  function phase1(depth: number, togo: number, twist: number, flip: number, slice: number, cp: number, last: number): void {
    if (++nodes > NODE_BUDGET_PER_CUBE) throw ABORT;
    if (togo === 0) {
      if (h1(twist, flip, slice) === 0 && (depth === 0 || !IN_G1_MOVE[path[depth - 1]])) {
        startPhase2(depth, cp, last);
      }
      return;
    }
    if (h1(twist, flip, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1,
        togo - 1,
        TWIST_MOVE[twist * 18 + m],
        FLIP_MOVE[flip * 18 + m],
        SLICE_MOVE[slice * 18 + m],
        CP_MOVE[cp * 18 + m],
        (m / 3) | 0,
      );
    }
  }

  try {
    for (let d1 = 0; d1 < bestLen && bestLen > lb; d1++) {
      phase1(0, d1, twist0, flip0, slice0, cp0, 6);
    }
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  return best ?? [];
}

// ---------------------------------------------------------------------- main
buildMoveTables();
buildPruneTables();

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = fromFacelets(facelets);
  let moves: number[] = [];
  if (cube !== null) moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map((m) => MOVE_NAMES[m]).join(' ') + '\n');
}
