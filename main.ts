// Fast Rubik's Cube solver for make.fun rubiks-cube-solver-01.
//
// Method (written from scratch for this entry): Herbert Kociemba's two-phase
// algorithm. Phase 1 drives a cube into the subgroup G1 (all corners and
// edges oriented, UD-slice edges in the slice) with any of the 18 face
// turns; phase 2 solves inside G1 using only U/D quarter turns and half
// turns of the other faces. Both phases are depth-first searches guided by
// admissible pruning tables (combined slice/twist, slice/flip, slice/corner,
// slice/edge) that are built once at start-up by breadth-first search, so
// the program needs no shipped lookup data: every table is computed from
// the geometry below. The search is budgeted by a fixed number of visited
// nodes, never by the clock, so two runs on the same set write the same
// bytes. It first finds a solution of at most 22 moves, then keeps trying
// one move shorter while its node budget lasts.
//
// The cube model is derived from 3D geometry: a corner or edge cubie is a
// 3D position plus the direction its primary sticker points; a face turn is
// a 90-degree rotation of one layer about that face's axis. Orientation of
// a corner is the index of the face of its position that holds its U/D
// coloured sticker, in the position's facelet order; orientation of an edge
// is 0 when its primary sticker (U/D colour, or F/B colour for the four
// middle-slice edges) sits on its position's primary face.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------- geometry

// Faces in Kociemba order: U, R, F, D, L, B. Coordinates: x R+, y U+, z F+.
const FACES = 'URFDLB';
const CORNER_POS: number[][] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
const EDGE_POS: number[][] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
// Outward normals of each position's facelets, primary face first.
const CORNER_FACES: number[][][] = [
  [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
  [[0, 1, 0], [0, 0, 1], [-1, 0, 0]],
  [[0, 1, 0], [-1, 0, 0], [0, 0, -1]],
  [[0, 1, 0], [0, 0, -1], [1, 0, 0]],
  [[0, -1, 0], [0, 0, 1], [1, 0, 0]],
  [[0, -1, 0], [-1, 0, 0], [0, 0, 1]],
  [[0, -1, 0], [0, 0, -1], [-1, 0, 0]],
  [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
];
const EDGE_FACES: number[][][] = [
  [[0, 1, 0], [1, 0, 0]], [[0, 1, 0], [0, 0, 1]],
  [[0, 1, 0], [-1, 0, 0]], [[0, 1, 0], [0, 0, -1]],
  [[0, -1, 0], [1, 0, 0]], [[0, -1, 0], [0, 0, 1]],
  [[0, -1, 0], [-1, 0, 0]], [[0, -1, 0], [0, 0, -1]],
  [[0, 0, 1], [1, 0, 0]], [[0, 0, 1], [-1, 0, 0]],
  [[0, 0, -1], [-1, 0, 0]], [[0, 0, -1], [1, 0, 0]],
];

// Clockwise quarter turn of each face, seen from outside that face, as a
// rotation of (x, y, z). U/R/F turn one way, D/L/B the other, because their
// outward normals point the opposite way along the same axes.
const ROT: ((v: number[]) => number[])[] = [
  (v) => [-v[2], v[1], v[0]], // U
  (v) => [v[0], v[2], -v[1]], // R
  (v) => [v[1], -v[0], v[2]], // F
  (v) => [v[2], v[1], -v[0]], // D
  (v) => [v[0], -v[2], v[1]], // L
  (v) => [-v[1], v[0], v[2]], // B
];
const LAYER: ((v: number[]) => boolean)[] = [
  (v) => v[1] === 1, (v) => v[0] === 1, (v) => v[2] === 1,
  (v) => v[1] === -1, (v) => v[0] === -1, (v) => v[2] === -1,
];

function vecEq(a: number[], b: number[]): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}
function posIndex(pos: number[], list: number[][]): number {
  for (let i = 0; i < list.length; i++) if (vecEq(pos, list[i])) return i;
  return -1;
}

interface CubieMove { cp: number[]; co: number[]; ep: number[]; eo: number[]; }

// One basic (quarter-turn) move, in "applied to a solved cube" form:
// cp[to] is the cubie now at position to, co[to] its orientation there.
function basicMove(face: number): CubieMove {
  const rot = ROT[face];
  const inLayer = LAYER[face];
  const cp = new Array(8).fill(0);
  const co = new Array(8).fill(0);
  const ep = new Array(12).fill(0);
  const eo = new Array(12).fill(0);
  for (let p = 0; p < 8; p++) {
    const pos = CORNER_POS[p];
    const q = inLayer(pos) ? posIndex(rot(pos), CORNER_POS) : p;
    cp[q] = p;
    const dir = inLayer(pos) ? rot(CORNER_FACES[p][0]) : CORNER_FACES[p][0];
    co[q] = CORNER_FACES[q].findIndex((n) => vecEq(n, dir));
  }
  for (let p = 0; p < 12; p++) {
    const pos = EDGE_POS[p];
    const q = inLayer(pos) ? posIndex(rot(pos), EDGE_POS) : p;
    ep[q] = p;
    const dir = inLayer(pos) ? rot(EDGE_FACES[p][0]) : EDGE_FACES[p][0];
    eo[q] = vecEq(dir, EDGE_FACES[q][0]) ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

// Apply move m to a cubie state (same convention as the tables above).
export function applyMove(cp: number[], co: number[], ep: number[], eo: number[], m: CubieMove): CubieMove {
  const ncp = new Array(8);
  const nco = new Array(8);
  const nep = new Array(12);
  const neo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    ncp[to] = cp[from];
    nco[to] = (co[from] + m.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    nep[to] = ep[from];
    neo[to] = (eo[from] + m.eo[to]) % 2;
  }
  return { cp: ncp, co: nco, ep: nep, eo: neo };
}

const SOLVED: CubieMove = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0),
};

// The 18 moves: index face * 3 + power, power 0 quarter, 1 half, 2 counter.
export const MOVES: CubieMove[] = [];
for (let f = 0; f < 6; f++) {
  let cur: CubieMove = SOLVED;
  const b = basicMove(f);
  for (let p = 0; p < 3; p++) {
    cur = applyMove(cur.cp, cur.co, cur.ep, cur.eo, b);
    MOVES.push(cur);
  }
}
export function moveName(m: number): string {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}
// Inverse of a move index: a move of power p is p + 1 quarter turns, so its
// inverse is 3 - p quarter turns, i.e. power (2 - p) mod 3.
function invMove(m: number): number {
  const f = (m / 3) | 0;
  const p = m % 3;
  return f * 3 + ((2 - p + 3) % 3);
}
// The 10 moves allowed inside G1: U/D any power, R/L/F/B half turns.
export const G1MOVES: number[] = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ------------------------------------------------------- facelet conversion

const F = (face: number, n: number): number => 9 * face + n - 1;
const CORNER_FACELET: number[][] = [
  [F(0, 9), F(1, 1), F(2, 3)], [F(0, 7), F(2, 1), F(4, 3)],
  [F(0, 1), F(4, 1), F(5, 3)], [F(0, 3), F(5, 1), F(1, 3)],
  [F(3, 3), F(2, 9), F(1, 7)], [F(3, 1), F(4, 9), F(2, 7)],
  [F(3, 7), F(5, 9), F(4, 7)], [F(3, 9), F(1, 9), F(5, 7)],
];
const EDGE_FACELET: number[][] = [
  [F(0, 6), F(1, 2)], [F(0, 8), F(2, 2)], [F(0, 4), F(4, 2)], [F(0, 2), F(5, 2)],
  [F(3, 6), F(1, 8)], [F(3, 2), F(2, 8)], [F(3, 4), F(4, 8)], [F(3, 8), F(5, 8)],
  [F(2, 6), F(1, 4)], [F(2, 4), F(4, 6)], [F(5, 6), F(4, 4)], [F(5, 4), F(1, 6)],
];
// Colours of each cubie, in its facelet order (U/D colour first).
const CORNER_COLOR: number[][] = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];
const EDGE_COLOR: number[][] = [
  [0, 1], [0, 2], [0, 4], [0, 5],
  [3, 1], [3, 2], [3, 4], [3, 5],
  [2, 1], [2, 4], [5, 4], [5, 1],
];

// A 54-letter facelet string as a cubie state, or null when it names no cube.
export function fromFacelets(s: string): CubieMove | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  const v: number[] = new Array(54);
  for (let i = 0; i < 54; i++) v[i] = FACES.indexOf(s[i]);
  for (let i = 0; i < 6; i++) if (v[9 * i + 4] !== i) return null;
  const cp = new Array(8).fill(0);
  const co = new Array(8).fill(0);
  const ep = new Array(12).fill(0);
  const eo = new Array(12).fill(0);
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && v[CORNER_FACELET[i][ori]] !== 0 && v[CORNER_FACELET[i][ori]] !== 3) ori++;
    if (ori === 3) return null;
    const c0 = v[CORNER_FACELET[i][ori]];
    const c1 = v[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = v[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CORNER_COLOR[k][0] === c0 && CORNER_COLOR[k][1] === c1 && CORNER_COLOR[k][2] === c2) { j = k; break; }
    }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = v[EDGE_FACELET[i][0]];
    const b = v[EDGE_FACELET[i][1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; o = 0; break; }
    }
    if (j < 0) {
      for (let k = 0; k < 12; k++) {
        if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
      }
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// A cubie state as its 54-letter facelet string (inverse of fromFacelets).
export function toFacelets(c: CubieMove): string {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = FACES[CORNER_COLOR[c.cp[i]][n]];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = FACES[EDGE_COLOR[c.ep[i]][n]];
    }
  }
  return out.join('');
}

// ------------------------------------------------------------- coordinates

const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
// C(n, k), 0 when n < k or k < 0.
function comb(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}
// Rank of a permutation of 0..n-1 (Lehmer code).
function permRank(p: number[]): number {
  let r = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
// Permutation of 0..n-1 with the given Lehmer rank.
function permUnrank(rank: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  let r = rank;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (r / f) | 0;
    r -= q * f;
    p[i] = avail[q];
    avail.splice(q, 1);
  }
  return p;
}
// Rank of the 4-subset of {0..11} holding the UD-slice edges.
function sliceRank(pos: number[]): number {
  return comb(pos[0], 1) + comb(pos[1], 2) + comb(pos[2], 3) + comb(pos[3], 4);
}
// The solved slice coordinate: the four UD-slice edges sit at positions
// 8..11, whose combinadic rank is 494 (not 0).
const SLICE_SOLVED = 494;
// The 4 positions of a slice rank, ascending.
function sliceUnrank(rank: number): number[] {
  const pos = new Array(4);
  let r = rank;
  for (let i = 3; i >= 0; i--) {
    let n = i;
    while (comb(n + 1, i + 1) <= r) n++;
    pos[i] = n;
    r -= comb(n, i + 1);
  }
  return pos;
}

// Coordinates of a cubie state. twist 0..2186, flip 0..2047, slice 0..494,
// corner 0..40319; edge and slicePerm are only defined in G1 (slice edges
// in the slice), so they are computed on demand there.
function coordsOf(c: CubieMove): { twist: number; flip: number; slice: number; corner: number } {
  let twist = 0;
  for (let i = 0; i < 7; i++) twist += c.co[i] * POW3[i];
  let flip = 0;
  for (let i = 0; i < 11; i++) flip += c.eo[i] * (1 << i);
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) pos.push(i);
  const slice = sliceRank(pos);
  const corner = permRank(c.cp);
  return { twist, flip, slice, corner };
}
// Edge and slice-permutation coordinates of a G1 state (ep array).
function g1Coords(ep: number[]): { edge: number; slicePerm: number } {
  const e8: number[] = [];
  for (let i = 0; i < 8; i++) e8.push(ep[i]);
  const s4: number[] = [];
  for (let i = 8; i < 12; i++) s4.push(ep[i] - 8);
  return { edge: permRank(e8), slicePerm: permRank(s4) };
}

// ------------------------------------------------------------ move tables

// twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m],
// cornerMove[corner * 18 + m] cover all 18 moves; the G1 tables below cover
// only the 10 G1 moves, indexed by their position in G1MOVES.
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
const cornerMove = new Int32Array(40320 * 18);
const edgeMoveG1 = new Int32Array(40320 * 10);
const slicePermMoveG1 = new Int32Array(24 * 10);

function buildMoveTables(): void {
  // twist: decode, apply the move's corner orientation effect, re-encode.
  for (let t = 0; t < 2187; t++) {
    const co = new Array(8).fill(0);
    let r = t;
    let sum = 0;
    for (let i = 0; i < 7; i++) {
      co[i] = r % 3;
      r = (r / 3) | 0;
      sum += co[i];
    }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      let nt = 0;
      for (let i = 0; i < 7; i++) {
        const to = i;
        nt += ((co[mv.cp[to]] + mv.co[to]) % 3) * POW3[i];
      }
      twistMove[t * 18 + m] = nt;
    }
  }
  // flip: decode, apply the move's edge orientation effect, re-encode.
  for (let f = 0; f < 2048; f++) {
    const eo = new Array(12).fill(0);
    let sum = 0;
    for (let i = 0; i < 11; i++) {
      eo[i] = (f >> i) & 1;
      sum += eo[i];
    }
    eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      let nf = 0;
      for (let i = 0; i < 11; i++) {
        const to = i;
        nf += ((eo[mv.ep[to]] + mv.eo[to]) % 2) << i;
      }
      flipMove[f * 18 + m] = nf;
    }
  }
  // slice: decode to positions, move the slice edges, re-rank.
  for (let s = 0; s < 495; s++) {
    const pos = sliceUnrank(s);
    const inSlice = new Array(12).fill(false);
    for (const p of pos) inSlice[p] = true;
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const npos: number[] = [];
      for (let to = 0; to < 12; to++) if (inSlice[mv.ep[to]]) npos.push(to);
      sliceMove[s * 18 + m] = sliceRank(npos);
    }
  }
  // corner permutation: decode, apply the move, re-rank.
  for (let c = 0; c < 40320; c++) {
    const cp = permUnrank(c, 8);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const ncp = new Array(8);
      for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
      cornerMove[c * 18 + m] = permRank(ncp);
    }
  }
  // G1 tables: U/D edge permutation and slice permutation, 10 moves only.
  for (let e = 0; e < 40320; e++) {
    const ep = permUnrank(e, 8);
    for (let gi = 0; gi < 10; gi++) {
      const mv = MOVES[G1MOVES[gi]];
      const nep = new Array(8);
      for (let to = 0; to < 8; to++) nep[to] = ep[mv.ep[to]];
      edgeMoveG1[e * 10 + gi] = permRank(nep);
    }
  }
  for (let s = 0; s < 24; s++) {
    const sp = permUnrank(s, 4);
    for (let gi = 0; gi < 10; gi++) {
      const mv = MOVES[G1MOVES[gi]];
      const nsp = new Array(4);
      for (let to = 0; to < 4; to++) nsp[to] = sp[mv.ep[8 + to] - 8];
      slicePermMoveG1[s * 10 + gi] = permRank(nsp);
    }
  }
}

// ---------------------------------------------------------- pruning tables

// Breadth-first distances: 255 means unvisited. Phase 1 tables combine
// the slice coordinate with twist / flip, plus twist with flip (the pair
// the slice tables miss: twist and flip corrections interfere, so their
// joint distance is a stronger lower bound on the distance to G1 than
// either alone). Phase 2 tables combine the slice permutation with the
// corner / edge permutation.
const pruneST = new Uint8Array(495 * 2187).fill(255);
const pruneSF = new Uint8Array(495 * 2048).fill(255);
const pruneTF = new Uint8Array(2187 * 2048).fill(255);
const pruneSC = new Uint8Array(24 * 40320).fill(255);
const pruneSE = new Uint8Array(24 * 40320).fill(255);

function buildPruneTables(): void {
  // slice+twist, 18 moves.
  {
    const q = new Int32Array(495 * 2187);
    let head = 0;
    let tail = 0;
    pruneST[SLICE_SOLVED * 2187] = 0;
    q[tail++] = SLICE_SOLVED * 2187;
    while (head < tail) {
      const cur = q[head++];
      const d = pruneST[cur];
      const slice = (cur / 2187) | 0;
      const twist = cur % 2187;
      for (let m = 0; m < 18; m++) {
        const ns = sliceMove[slice * 18 + m];
        const nt = twistMove[twist * 18 + m];
        const idx = ns * 2187 + nt;
        if (pruneST[idx] === 255) {
          pruneST[idx] = d + 1;
          q[tail++] = idx;
        }
      }
    }
  }
  // slice+flip, 18 moves.
  {
    const q = new Int32Array(495 * 2048);
    let head = 0;
    let tail = 0;
    pruneSF[SLICE_SOLVED * 2048] = 0;
    q[tail++] = SLICE_SOLVED * 2048;
    while (head < tail) {
      const cur = q[head++];
      const d = pruneSF[cur];
      const slice = (cur / 2048) | 0;
      const flip = cur % 2048;
      for (let m = 0; m < 18; m++) {
        const ns = sliceMove[slice * 18 + m];
        const nf = flipMove[flip * 18 + m];
        const idx = ns * 2048 + nf;
        if (pruneSF[idx] === 255) {
          pruneSF[idx] = d + 1;
          q[tail++] = idx;
        }
      }
    }
  }
  // twist+flip, 18 moves. The goal (twist 0, flip 0) is implied by G1, so
  // this distance is a lower bound on the distance to G1.
  {
    const q = new Int32Array(2187 * 2048);
    let head = 0;
    let tail = 0;
    pruneTF[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const cur = q[head++];
      const d = pruneTF[cur];
      const twist = (cur / 2048) | 0;
      const flip = cur % 2048;
      for (let m = 0; m < 18; m++) {
        const nt = twistMove[twist * 18 + m];
        const nf = flipMove[flip * 18 + m];
        const idx = nt * 2048 + nf;
        if (pruneTF[idx] === 255) {
          pruneTF[idx] = d + 1;
          q[tail++] = idx;
        }
      }
    }
  }
  // slice-perm + corner, 10 G1 moves.
  {
    const q = new Int32Array(24 * 40320);
    let head = 0;
    let tail = 0;
    pruneSC[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const cur = q[head++];
      const d = pruneSC[cur];
      const sp = (cur / 40320) | 0;
      const corner = cur % 40320;
      for (let gi = 0; gi < 10; gi++) {
        const ns = slicePermMoveG1[sp * 10 + gi];
        const nc = cornerMove[corner * 18 + G1MOVES[gi]];
        const idx = ns * 40320 + nc;
        if (pruneSC[idx] === 255) {
          pruneSC[idx] = d + 1;
          q[tail++] = idx;
        }
      }
    }
  }
  // slice-perm + edge, 10 G1 moves.
  {
    const q = new Int32Array(24 * 40320);
    let head = 0;
    let tail = 0;
    pruneSE[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const cur = q[head++];
      const d = pruneSE[cur];
      const sp = (cur / 40320) | 0;
      const edge = cur % 40320;
      for (let gi = 0; gi < 10; gi++) {
        const ns = slicePermMoveG1[sp * 10 + gi];
        const ne = edgeMoveG1[edge * 10 + gi];
        const idx = ns * 40320 + ne;
        if (pruneSE[idx] === 255) {
          pruneSE[idx] = d + 1;
          q[tail++] = idx;
        }
      }
    }
  }
}

// ------------------------------------------------------------------ search

// Opposite face of each face (U/D, R/L, F/B), in face order 0..5.
const OPP = [3, 4, 5, 0, 1, 2];

class Solver {
  nodes = 0;
  cap = 0;
  aborted = false;
  // Diagnostic counters (not part of the score): nodes spent in each phase.
  nodes1 = 0;
  nodes2 = 0;
  // Move sequence being built, indexed by absolute depth; the solution is
  // path[0 .. bestLen). Fixed size, so no push/pop bookkeeping to get wrong.
  path: number[] = new Array(64).fill(0);
  // Edge permutation array, used as scratch by startPhase2's replay.
  ep: number[] = new Array(12);
  tmp: number[] = new Array(12);
  // The cube's edge permutation (start point for the replay).
  ep0: number[] = new Array(12);
  // Corner permutation scratch, replayed the same way (phase 1 no longer
  // carries the corner coordinate: it is only needed at G1 leaves).
  cp: number[] = new Array(8);
  tmpC: number[] = new Array(8);
  cp0: number[] = new Array(8);
  best: number[] | null = null;
  bestLen = 99;
  // Diagnostics: nodes spent per d1 level (verbose mode only).
  static verbose = false;

  // Phase 2: depth-first search inside G1. `depth` is the absolute depth
  // (position in path), `togo` the moves left. Records the solution in
  // best/bestLen through startPhase2; returns true on a hit.
  phase2(depth: number, togo: number, corner: number, edge: number, sp: number, prevFace: number): boolean {
    this.nodes++;
    this.nodes2++;
    if (this.nodes > this.cap) { this.aborted = true; return false; }
    if (togo === 0) return corner === 0 && edge === 0 && sp === 0;
    const h = Math.max(pruneSC[sp * 40320 + corner], pruneSE[sp * 40320 + edge]);
    if (h > togo) return false;
    for (let gi = 0; gi < 10; gi++) {
      const m = G1MOVES[gi];
      const face = (m / 3) | 0;
      if (face === prevFace) continue;
      if (face === OPP[prevFace] && face < prevFace) continue;
      this.path[depth] = m;
      if (this.phase2(depth + 1, togo - 1, cornerMove[corner * 18 + m], edgeMoveG1[edge * 10 + gi], slicePermMoveG1[sp * 10 + gi], face)) return true;
      if (this.aborted) return false;
    }
    return false;
  }

  // Try phase 2 from the phase-1 prefix of length d1 now in path[0..d1).
  // Phase-2 length is tried from its lower bound upward, so the first hit
  // is the shortest for this prefix; it is kept only if it beats bestLen.
  // The phase-2 coordinates are recovered by replaying the prefix onto the
  // cube's edge array (cheap: only at G1 leaves), so phase 1 itself carries
  // no array state and stays fast.
  startPhase2(d1: number, prevFace: number): void {
    const ep = this.ep;
    for (let i = 0; i < 12; i++) ep[i] = this.ep0[i];
    const cp = this.cp;
    for (let i = 0; i < 8; i++) cp[i] = this.cp0[i];
    for (let i = 0; i < d1; i++) {
      const mv = MOVES[this.path[i]];
      for (let to = 0; to < 12; to++) this.tmp[to] = ep[mv.ep[to]];
      for (let to = 0; to < 12; to++) ep[to] = this.tmp[to];
      for (let to = 0; to < 8; to++) this.tmpC[to] = cp[mv.cp[to]];
      for (let to = 0; to < 8; to++) cp[to] = this.tmpC[to];
    }
    const corner = permRank(cp);
    const g = g1Coords(ep);
    const d2min = Math.max(pruneSC[g.slicePerm * 40320 + corner], pruneSE[g.slicePerm * 40320 + g.edge]);
    for (let d2 = d2min; d1 + d2 < this.bestLen; d2++) {
      if (this.phase2(d1, d2, corner, g.edge, g.slicePerm, prevFace)) {
        this.best = this.path.slice(0, d1 + d2);
        this.bestLen = d1 + d2;
        return;
      }
      if (this.aborted) return;
    }
  }

  // Phase 1: depth-first search for a prefix of exactly d1 moves into G1.
  // `togo` is d1 - depth. At a leaf in G1, try phase 2 (unless the last
  // move was itself a G1 move: that state was already tried at the shorter
  // prefix, with one more phase-2 move available, so this would be a
  // duplicate). Does not stop on a hit: the outer loop keeps looking for
  // shorter totals while the node budget lasts.
  phase1(depth: number, togo: number, twist: number, flip: number, slice: number, prevFace: number): void {
    this.nodes++;
    this.nodes1++;
    if (this.nodes > this.cap) { this.aborted = true; return; }
    if (togo === 0) {
      if (twist === 0 && flip === 0 && slice === SLICE_SOLVED &&
          (depth === 0 || !G1MOVES.includes(this.path[depth - 1]))) {
        this.startPhase2(depth, prevFace);
      }
      return;
    }
    const h = Math.max(pruneST[slice * 2187 + twist], pruneSF[slice * 2048 + flip], pruneTF[twist * 2048 + flip]);
    if (h > togo) return;
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === prevFace) continue;
      if (face === OPP[prevFace] && face < prevFace) continue;
      this.path[depth] = m;
      this.phase1(
        depth + 1, togo - 1,
        twistMove[twist * 18 + m], flipMove[flip * 18 + m],
        sliceMove[slice * 18 + m], face,
      );
      if (this.aborted) return;
    }
  }

  // Iterative deepening on the phase-1 length d1: for d1 = 0, 1, 2, ...,
  // explore phase-1 prefixes of that length and try phase 2 at their G1
  // leaves. The first hit has the smallest d1; the loop keeps going while
  // a shorter total is still possible (d1 < bestLen). Returns the best
  // solution of at most maxLen moves found within cap nodes, or null.
  search(c: CubieMove, maxLen: number, cap: number): number[] | null {
    const k = coordsOf(c);
    for (let i = 0; i < 12; i++) this.ep0[i] = c.ep[i];
    for (let i = 0; i < 8; i++) this.cp0[i] = c.cp[i];
    this.cap = cap;
    this.nodes = 0;
    this.aborted = false;
    this.best = null;
    this.bestLen = maxLen + 1;
    if (k.twist === 0 && k.flip === 0 && k.slice === SLICE_SOLVED && k.corner === 0) return [];
    // Stall rule: once a solution exists, stop after two consecutive d1
    // levels complete without improving it — but only while the solution
    // is already short (under 20 moves). A long solution (>= 20) keeps
    // searching until its node cap: deeper levels still improve it, while
    // a short one has usually converged (its remaining budget rolls to
    // the cubes after it). A cube still improving is unaffected, since
    // its improvements land on near-consecutive levels.
    let stale = 0;
    for (let d1 = 0; d1 < this.bestLen && !this.aborted; d1++) {
      const n0 = this.nodes;
      const len0 = this.bestLen;
      this.phase1(0, d1, k.twist, k.flip, k.slice, -1);
      if (Solver.verbose) console.log(`  d1=${d1} nodes=${this.nodes - n0} bestLen=${this.bestLen} cumNodes=${this.nodes}`);
      if (this.best !== null) {
        if (this.bestLen < len0) stale = 0;
        else if (++stale >= (this.bestLen >= 20 ? 99 : 2)) break;
      }
    }
    return this.best;
  }
}

// Solve one cube within a fixed node budget: one iterative-deepening
// search (max 22 moves) that finds a solution and then keeps looking for
// shorter ones until the budget is spent. Returns the moves and the number
// of nodes the search visited.
export function solveCube(c: CubieMove, budget: number): { moves: number[]; nodes: number } {
  const s = new Solver();
  const best = s.search(c, 22, budget);
  return { moves: best ?? [], nodes: s.nodes };
}

// -------------------------------------------------------------------- main

function main(): void {
  buildMoveTables();
  buildPruneTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Node budget for the whole set, shared deterministically: each cube gets
  // an equal share of what is left when its turn comes, so a cube that
  // solves cheaply (or stalls) leaves more for the cubes after it.
  // 150M nodes runs in ~16 s locally (tables ~2 s + search), leaving a
  // wide margin under the grader's 60 s wall even on a slower sandbox.
  let remaining = 150000000;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    const share = Math.max(1, (remaining / (ids.length - i)) | 0);
    const { moves, nodes } = solveCube(cube, share);
    remaining -= Math.min(share, nodes);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

const isMain = process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();

export { buildMoveTables, buildPruneTables, coordsOf, Solver, pruneST, pruneSF, pruneTF, pruneSC, pruneSE, twistMove, flipMove, sliceMove, cornerMove, edgeMoveG1, slicePermMoveG1, g1Coords };
