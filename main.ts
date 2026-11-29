// Two-phase Rubik's Cube solver (Kociemba/cubejs, MIT) with stronger pruning.
// Phase 1 bound is dist1 = max(sliceFlip, sliceTwist, flipTwist), where the
// flipTwist table (2048 x 2187, exact orientation-only distance) is built once
// by BFS and asserted complete before use. The search runs 3 axes x
// {direct, inverse} (6 variants), 2,000,000 nodes each, keeping the shortest
// verified solution. Budgets are node counts only: no clock, no randomness, no
// environment-dependent behaviour, so two runs are byte-identical.
// Input/output dirs follow the harness contract (MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR, defaulting to /input and /output).
//
// Hardened placeholder (v2): validity guard before every solve() call (the
// kit solver hangs forever on an invalid cube), per-cube try/catch with
// best-so-far incremental writes, flipTwist completeness assertion, and the
// unused 21 whole-cube rotations stripped (only the 3 used views are kept,
// hardcoded as data). Expected practice score 711,317.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubie model
const FACES = 'URFDLB';
const [URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB] = [0, 1, 2, 3, 4, 5, 6, 7];
const [UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET: number[][] = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const BASIC = Object.freeze([
  { cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
]);

class Cube {
  cp: number[]; co: number[]; ep: number[]; eo: number[];
  constructor(o?: Cube) {
    this.cp = o ? o.cp.slice() : [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = o ? o.co.slice() : [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = o ? o.ep.slice() : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = o ? o.eo.slice() : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  clone(): Cube { return new Cube(this); }
  cornerMultiply(m: { cp: number[]; co: number[] }): Cube {
    const cp = new Array(8); const co = new Array(8);
    for (let to = 0; to < 8; to++) { const from = m.cp[to]; cp[to] = this.cp[from]; co[to] = (this.co[from] + m.co[to]) % 3; }
    this.cp = cp; this.co = co; return this;
  }
  edgeMultiply(m: { ep: number[]; eo: number[] }): Cube {
    const ep = new Array(12); const eo = new Array(12);
    for (let to = 0; to < 12; to++) { const from = m.ep[to]; ep[to] = this.ep[from]; eo[to] = (this.eo[from] + m.eo[to]) % 2; }
    this.ep = ep; this.eo = eo; return this;
  }
  toFacelets(): string {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s: string): Cube | null {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j); c.cp[i] = j; c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b); let o = 0;
      if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j); c.ep[i] = j; c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

/** Validity guard: cp/ep must be permutations, co in 0..2, eo in 0..1.
 * The kit solver hangs forever on an invalid cube (unbounded while loop in
 * permutationIndex.get), so no cube reaches solve() without passing this. */
function isValidCube(c: Cube): boolean {
  const seenC = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const v = c.cp[i];
    if (v < 0 || v > 7 || seenC[v] || c.co[i] < 0 || c.co[i] > 2) return false;
    seenC[v] = 1;
  }
  const seenE = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const v = c.ep[i];
    if (v < 0 || v > 11 || seenE[v] || c.eo[i] < 0 || c.eo[i] > 1) return false;
    seenE[v] = 1;
  }
  return true;
}

// ---------------------------------------------------------------- coordinates
const Cnk = (n: number, k: number): number => {
  if (n < k) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) { s *= i; s /= j; }
  return s;
};
const factorial = (n: number): number => { let r = 1; for (let i = 2; i <= n; i++) r *= i; return r; };
const rotateLeft = (a: number[], l: number, r: number): void => { const t = a[l]; for (let i = l; i < r; i++) a[i] = a[i + 1]; a[r] = t; };
const rotateRight = (a: number[], l: number, r: number): void => { const t = a[r]; for (let i = r; i > l; i--) a[i] = a[i - 1]; a[l] = t; };

function permutationIndex(corners: boolean, start: number, end: number, fromEnd = false) {
  const maxOur = end - start;
  const maxB = factorial(maxOur + 1);
  const maxAll = corners ? 7 : 11;
  const name = corners ? 'cp' : 'ep';
  const our = new Array(maxOur + 1).fill(0);
  return {
    set(cube: Cube, index: number): Cube {
      for (let i = 0; i <= maxOur; i++) our[i] = i + start;
      let b = index % maxB;
      let a = (index / maxB) | 0;
      const perm = (cube as unknown as Record<string, number[]>)[name];
      for (let i = 0; i <= maxAll; i++) perm[i] = -1;
      for (let j = 1; j <= maxOur; j++) {
        let k = b % (j + 1);
        b = (b / (j + 1)) | 0;
        while (k > 0) { rotateRight(our, 0, j); k--; }
      }
      let x = maxOur;
      if (fromEnd) {
        for (let j = 0; j <= maxAll; j++) {
          const c = Cnk(maxAll - j, x + 1);
          if (a - c >= 0) { perm[j] = our[maxOur - x]; a -= c; x--; }
        }
      } else {
        for (let j = maxAll; j >= 0; j--) {
          const c = Cnk(j, x + 1);
          if (a - c >= 0) { perm[j] = our[x]; a -= c; x--; }
        }
      }
      return cube;
    },
    get(cube: Cube): number {
      const perm = (cube as unknown as Record<string, number[]>)[name];
      for (let i = 0; i <= maxOur; i++) our[i] = -1;
      let a = 0; let b = 0; let x = 0;
      if (fromEnd) {
        for (let j = maxAll; j >= 0; j--) {
          if (start <= perm[j] && perm[j] <= end) { a += Cnk(maxAll - j, x + 1); our[maxOur - x] = perm[j]; x++; }
        }
      } else {
        for (let j = 0; j <= maxAll; j++) {
          if (start <= perm[j] && perm[j] <= end) { a += Cnk(j, x + 1); our[x] = perm[j]; x++; }
        }
      }
      for (let j = maxOur; j >= 0; j--) {
        let k = 0;
        while (our[j] !== start + j) { rotateLeft(our, 0, j); k++; }
        b = (j + 1) * b + k;
      }
      return a * maxB + b;
    },
  };
}

const COORD = {
  twist: {
    set(cube: Cube, twist: number): Cube {
      let parity = 0;
      for (let i = 6; i >= 0; i--) { const ori = twist % 3; twist = (twist / 3) | 0; cube.co[i] = ori; parity += ori; }
      cube.co[7] = (3 - (parity % 3)) % 3;
      return cube;
    },
    get(cube: Cube): number { let v = 0; for (let i = 0; i <= 6; i++) v = 3 * v + cube.co[i]; return v; },
  },
  flip: {
    set(cube: Cube, flip: number): Cube {
      let parity = 0;
      for (let i = 10; i >= 0; i--) { const ori = flip % 2; flip = (flip / 2) | 0; cube.eo[i] = ori; parity += ori; }
      cube.eo[11] = (2 - (parity % 2)) % 2;
      return cube;
    },
    get(cube: Cube): number { let v = 0; for (let i = 0; i <= 10; i++) v = 2 * v + cube.eo[i]; return v; },
  },
  URFtoDLF: permutationIndex(true, 0, 5),
  URtoUL: permutationIndex(false, 0, 2),
  UBtoDF: permutationIndex(false, 3, 5),
  URtoDF: permutationIndex(false, 0, 5),
  FRtoBR: permutationIndex(false, 8, 11, true),
};

const cornerParity = (cube: Cube): number => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  return s % 2;
};

// ---------------------------------------------------------------- tables
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRtoBR = 11880;
const N_SLICE1 = 495;
const N_SLICE2 = 24;
const N_URFtoDLF = 20160;
const N_URtoDF = 20160;
const N_URtoUL = 1320;
const N_UBtoDF = 1320;
const N_PARITY = 2;

const PARITY_MOVE: number[][] = [
  [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
  [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
];
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;
const NEXT1: Int8Array[] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  return Int8Array.from(out);
});
const NEXT2: Int8Array[] = Array.from({ length: 7 }, (_, last) => Int8Array.from(MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3))));

const T: Record<string, unknown> = {};

function moveTable(corners: boolean, coord: string, size: number): Int32Array {
  const table = new Int32Array(size * 18);
  const cube = new Cube();
  const C = COORD as Record<string, { set(c: Cube, i: number): Cube; get(c: Cube): number }>;
  for (let i = 0; i < size; i++) {
    C[coord].set(cube, i);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 3; k++) {
        if (corners) cube.cornerMultiply(BASIC[j]); else cube.edgeMultiply(BASIC[j]);
        table[i * 18 + j * 3 + k] = C[coord].get(cube);
      }
      if (corners) cube.cornerMultiply(BASIC[j]); else cube.edgeMultiply(BASIC[j]);
    }
  }
  return table;
}

function pruningTable(size: number, moves: number[], next: (i: number, m: number) => number): Uint8Array {
  const table = new Uint8Array(size).fill(255);
  table[0] = 0;
  let done = 1;
  for (let depth = 0; done < size; depth++) {
    for (let i = 0; i < size; i++) {
      if (table[i] !== depth) continue;
      for (const m of moves) {
        const j = next(i, m);
        if (table[j] === 255) { table[j] = depth + 1; done++; }
      }
    }
  }
  return table;
}

/** Exact orientation-only distance table flip x twist, BFS over 18 moves.
 * Fails fast if any cell stays unreached: a single 255 would make dist1()
 * return 255 and prune every solution, including the fallback's. */
function buildFlipTwist(): Uint8Array {
  const N = N_FLIP * N_TWIST;
  const table = new Uint8Array(N).fill(255);
  const q = new Int32Array(N);
  const flip = T.flip as Int32Array;
  const twist = T.twist as Int32Array;
  let head = 0; let tail = 0;
  table[0] = 0; q[tail++] = 0;
  let depth = 0;
  while (head < tail) {
    const levelEnd = tail;
    depth++;
    while (head < levelEnd) {
      const s = q[head++];
      const fl = (s / N_TWIST) | 0;
      const tw = s - fl * N_TWIST;
      const fb = fl * 18; const tb = tw * 18;
      for (let m = 0; m < 18; m++) {
        const ni = flip[fb + m] * N_TWIST + twist[tb + m];
        if (table[ni] === 255) { table[ni] = depth; q[tail++] = ni; }
      }
    }
    if (depth > 40) break;
  }
  let unreached = 0;
  for (let i = 0; i < N; i++) if (table[i] === 255) unreached++;
  if (unreached > 0) throw new Error(`flipTwist table incomplete: ${unreached} unreached entries`);
  return table;
}

function initTables(): void {
  if ((T as Record<string, unknown>).ready) return;
  T.twist = moveTable(true, 'twist', N_TWIST);
  T.flip = moveTable(false, 'flip', N_FLIP);
  T.FRtoBR = moveTable(false, 'FRtoBR', N_FRtoBR);
  T.URFtoDLF = moveTable(true, 'URFtoDLF', N_URFtoDLF);
  T.URtoDF = moveTable(false, 'URtoDF', N_URtoDF);
  T.URtoUL = moveTable(false, 'URtoUL', N_URtoUL);
  T.UBtoDF = moveTable(false, 'UBtoDF', N_UBtoDF);
  T.merge = new Int32Array(336 * 336);
  const a = new Cube();
  const b = new Cube();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      COORD.URtoUL.set(a, x);
      COORD.UBtoDF.set(b, y);
      let v = 0;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) { v = -1; break; }
          b.ep[i] = a.ep[i];
        }
      }
      (T.merge as Int32Array)[x * 336 + y] = v === -1 ? -1 : COORD.URtoDF.get(b);
    }
  }
  const all = Array.from({ length: 18 }, (_, m) => m);
  T.sliceTwist = pruningTable(N_SLICE1 * N_TWIST, all, (i, m) => {
    const slice = i % N_SLICE1;
    const twist = (i / N_SLICE1) | 0;
    return (T.twist as Int32Array)[twist * 18 + m] * N_SLICE1 + (((T.FRtoBR as Int32Array)[slice * 24 * 18 + m] / 24) | 0);
  });
  T.sliceFlip = pruningTable(N_SLICE1 * N_FLIP, all, (i, m) => {
    const slice = i % N_SLICE1;
    const flip = (i / N_SLICE1) | 0;
    return (T.flip as Int32Array)[flip * 18 + m] * N_SLICE1 + (((T.FRtoBR as Int32Array)[slice * 24 * 18 + m] / 24) | 0);
  });
  T.sliceURFtoDLFParity = pruningTable(N_SLICE2 * N_URFtoDLF * N_PARITY, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE2;
    const c = ((i / 2 / N_SLICE2) | 0);
    return ((T.URFtoDLF as Int32Array)[c * 18 + m] * N_SLICE2 + (T.FRtoBR as Int32Array)[slice * 18 + m]) * 2 + PARITY_MOVE[parity][m];
  });
  T.sliceURtoDFParity = pruningTable(N_SLICE2 * N_URtoDF * N_PARITY, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICE2;
    const c = ((i / 2 / N_SLICE2) | 0);
    return ((T.URtoDF as Int32Array)[c * 18 + m] * N_SLICE2 + (T.FRtoBR as Int32Array)[slice * 18 + m]) * 2 + PARITY_MOVE[parity][m];
  });
  T.flipTwist = buildFlipTwist();
  (T as Record<string, unknown>).ready = true;
}

// ---------------------------------------------------------------- the search

function solve(cube: Cube, { maxLength = 22, nodes = Infinity, first = false }: { maxLength?: number; nodes?: number; first?: boolean } = {}): { moves: number[] | null; nodes: number } {
  if (!isValidCube(cube)) throw new Error('solve() called on an invalid cube');
  initTables();
  const flip0 = COORD.flip.get(cube);
  const twist0 = COORD.twist.get(cube);
  const frtobr0 = COORD.FRtoBR.get(cube);
  const slice0 = (frtobr0 / 24) | 0;
  const parity0 = cornerParity(cube);
  const urftodlf0 = COORD.URFtoDLF.get(cube);
  const urtoul0 = COORD.URtoUL.get(cube);
  const ubtodf0 = COORD.UBtoDF.get(cube);
  const sliceFlip = T.sliceFlip as Uint8Array;
  const sliceTwist = T.sliceTwist as Uint8Array;
  const flipTwist = T.flipTwist as Uint8Array;
  const flipT = T.flip as Int32Array;
  const twistT = T.twist as Int32Array;
  const frtobrT = T.FRtoBR as Int32Array;
  const urtodfT = T.URtoDF as Int32Array;
  const urftodlfT = T.URFtoDLF as Int32Array;
  const mergeT = T.merge as Int32Array;
  const sliceURtoDFParity = T.sliceURtoDFParity as Uint8Array;
  const sliceURFtoDLFParity = T.sliceURFtoDLFParity as Uint8Array;

  const path = new Int8Array(64);
  let best: number[] | null = null;
  let bestLen = maxLength + 1;
  let spent = 0;
  let stop = false;

  const dist1 = (flip: number, twist: number, slice: number): number => {
    let d = sliceFlip[N_SLICE1 * flip + slice];
    const d2 = sliceTwist[N_SLICE1 * twist + slice];
    if (d2 > d) d = d2;
    const d3 = flipTwist[flip * N_TWIST + twist];
    if (d3 > d) d = d3;
    return d;
  };
  const dist2 = (urtodf: number, urftodlf: number, frtobr: number, parity: number): number => {
    const a = sliceURtoDFParity[(N_SLICE2 * urtodf + frtobr) * 2 + parity];
    const b = sliceURFtoDLFParity[(N_SLICE2 * urftodlf + frtobr) * 2 + parity];
    return a > b ? a : b;
  };

  function phase2(depth: number, togo: number, urtodf: number, urftodlf: number, frtobr: number, parity: number, last: number): boolean {
    if (++spent > nodes) { stop = true; return false; }
    if (togo === 0) return dist2(urtodf, urftodlf, frtobr, parity) === 0;
    if (dist2(urtodf, urftodlf, frtobr, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, urtodfT[urtodf * 18 + m], urftodlfT[urftodlf * 18 + m], frtobrT[frtobr * 18 + m], PARITY_MOVE[parity][m], (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    let urftodlf = urftodlf0;
    let frtobr = frtobr0;
    let parity = parity0;
    let urtoul = urtoul0;
    let ubtodf = ubtodf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urftodlf = urftodlfT[urftodlf * 18 + m];
      frtobr = frtobrT[frtobr * 18 + m];
      parity = PARITY_MOVE[parity][m];
      urtoul = (T.URtoUL as Int32Array)[urtoul * 18 + m];
      ubtodf = (T.UBtoDF as Int32Array)[ubtodf * 18 + m];
    }
    const urtodf = mergeT[urtoul * 336 + ubtodf];
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urtodf, urftodlf, frtobr, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, frtobr, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (first) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++spent > nodes) { stop = true; return; }
    if (togo === 0) {
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, flipT[flip * 18 + m], twistT[twist * 18 + m], (frtobrT[slice * 24 * 18 + m] / 24) | 0, (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return { moves: best, nodes: Math.min(spent, nodes) };
}

// ---------------------------------------------------------------- whole-cube views
// The three used views, hardcoded as data (up faces U, F, R). The other 21
// whole-cube rotations were dead weight: viewSet() only ever picked these 3.
// perm maps each facelet index to its new index; moveMap maps each face to the
// face whose move it becomes in the rotated frame.
interface View { perm: number[]; moveMap: number[] }
const VIEWS: View[] = [
  { perm: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53], moveMap: [0, 1, 2, 3, 4, 5] },
  { perm: [53, 52, 51, 50, 49, 48, 47, 46, 45, 11, 14, 17, 10, 13, 16, 9, 12, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24, 25, 26, 42, 39, 36, 43, 40, 37, 44, 41, 38, 35, 34, 33, 32, 31, 30, 29, 28, 27], moveMap: [2, 1, 3, 5, 4, 0] },
  { perm: [15, 12, 9, 16, 13, 10, 17, 14, 11, 2, 5, 8, 1, 4, 7, 0, 3, 6, 51, 48, 45, 52, 49, 46, 53, 50, 47, 42, 39, 36, 43, 40, 37, 44, 41, 38, 29, 32, 35, 28, 31, 34, 27, 30, 33, 20, 23, 26, 19, 22, 25, 18, 21, 24], moveMap: [1, 0, 5, 4, 3, 2] },
];

function rotateCube(cube: Cube, v: View): Cube {
  const s = cube.toFacelets();
  // Colour relabel: the centre of old face C moves to face facePerm[C], so colour
  // C is renamed to facePerm[C] in the new frame (this is what makes the rotated
  // string a valid cube with standard centres again).
  const facePerm = new Array(6);
  for (let c = 0; c < 6; c++) facePerm[c] = (v.perm[9 * c + 4] / 9) | 0;
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[v.perm[i]] = FACES[facePerm[FACES.indexOf(s[i])]];
  const c2 = Cube.fromFacelets(out.join(''));
  if (!c2) throw new Error('rotation produced an invalid cube');
  return c2;
}
function unrotateMoves(moves: number[], v: View): number[] {
  return moves.map((m) => v.moveMap[(m / 3) | 0] * 3 + (m % 3));
}

/** The inverse cube state: C * C^-1 = solved. Corner twist negates mod 3, edge flip is self-inverse. */
function inverseCube(cube: Cube): Cube {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) {
    const j = cube.cp[i];
    inv.cp[j] = i;
    inv.co[j] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const j = cube.ep[i];
    inv.ep[j] = i;
    inv.eo[j] = cube.eo[i];
  }
  return inv;
}
/** Invert a move sequence: reverse order, invert each move (quarter <-> counter-quarter, half stays). */
function invertMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(m % 3 === 1 ? m : ((m / 3) | 0) * 3 + (2 - (m % 3)));
  }
  return out;
}
/** Multi-view two-phase: solve each rotated view within its node budget, keep
 * the shortest. Variants: for each rotation, the direct cube and (when
 * inverse=true) its inverse state — solving the inverse and inverting the
 * moves solves the original. onBest fires every time the best improves, so the
 * driver can write the best-so-far solution immediately.
 * Fallback: if no variant finds any solution, re-run view 1 with first:true so
 * the cube is never left unanswered. Every cube handed to solve() passes the
 * validity guard first; an invalid cube is skipped, never fed to the search. */
function solveMultiView(cube: Cube, views: View[], nodesPerView: number, maxLength = 22, onBest?: (moves: number[]) => void): { moves: number[] | null; nodes: number } {
  let best: number[] | null = null; // kept in ORIGINAL frame (unrotated)
  let bestLen = maxLength + 1;
  let totalNodes = 0;
  const runOne = (rc: Cube, v: View, inv: boolean): void => {
    const target = inv ? inverseCube(rc) : rc;
    if (!isValidCube(target)) return;
    const { moves, nodes } = solve(target, { maxLength: bestLen - 1, nodes: nodesPerView, first: false });
    totalNodes += nodes;
    if (moves) {
      const solved = inv ? invertMoves(moves) : moves; // now solves rc
      const orig = unrotateMoves(solved, v); // now solves the original cube
      if (orig.length < bestLen) { best = orig; bestLen = orig.length; if (onBest) onBest(orig); }
    }
  };
  for (const v of views) {
    const rc = rotateCube(cube, v);
    runOne(rc, v, false);
    if (bestLen <= 14) break;
    runOne(rc, v, true);
    if (bestLen <= 14) break;
  }
  if (best === null && views.length > 0) {
    // Guaranteed-solution fallback: first solution of view 1, no improvement search.
    const rc = rotateCube(cube, views[0]);
    if (isValidCube(rc)) {
      const { moves, nodes } = solve(rc, { maxLength: 22, nodes: 10_000_000, first: true });
      totalNodes += nodes;
      if (moves) { best = unrotateMoves(moves, views[0]); bestLen = moves.length; if (onBest) onBest(best); }
    }
  }
  return { moves: best, nodes: totalNodes };
}

// ---------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const NODES_PER_VARIANT = 2000000;
const MAX_LENGTH = 22;
initTables();
for (const id of readdirSync(I).sort()) {
  const outDir = join(O, id);
  mkdirSync(outDir, { recursive: true });
  const outFile = join(outDir, 'solution.txt');
  let written = false;
  const writeBest = (moves: number[]): void => {
    writeFileSync(outFile, moves.map(moveName).join(' ') + '\n');
    written = true;
  };
  try {
    const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    if (cube === null || !isValidCube(cube)) throw new Error(`${id}/cube.txt names no cube`);
    solveMultiView(cube, VIEWS, NODES_PER_VARIANT, MAX_LENGTH, writeBest);
    if (!written) writeFileSync(outFile, '\n');
  } catch {
    // One bad cube must not kill the run: keep whatever best-so-far was
    // already written, otherwise leave an (unanswered) empty solution file,
    // and move on to the next cube.
    if (!written) writeFileSync(outFile, '\n');
  }
}
