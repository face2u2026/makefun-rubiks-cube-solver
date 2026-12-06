// A two-phase Rubik's Cube solver (Kociemba's algorithm), written for make.fun's
// rubiks-cube-solver-01. One run answers the whole set: for each scrambled cube it
// searches phase 1 (orientation + slice) and phase 2 (permutations inside the
// subgroup) with iterative deepening, then keeps improving the best solution it
// has — across the plain cube, its inverse, and two axis conjugates — until a
// fixed node budget runs out. All budgets count search nodes, never the clock,
// so two executions write byte-identical answers.
//
// Move and facelet conventions are the competition's (Kociemba's order: faces
// U, R, F, D, L, B; a move is a face letter, with 2 or ' for half / counter
// turns, counted in the half-turn metric). Cubies: corners URF, UFL, ULB, UBR,
// DFR, DLF, DBL, DRB and edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model. A state is {cp, co, ep, eo}; multiplying a state by a move
// cube m gives, for each target position, the cubie m brings there, with its
// orientation added to m's own twist/flip at that position.
// ---------------------------------------------------------------------------

// The six clockwise quarter turns as cubie cubes (cp/co/ep/eo), faces U R F D L B.
const FACE_CUBES = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

function mulState(s, m) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const j = m.cp[i];
    cp[i] = s.cp[j];
    co[i] = (s.co[j] + m.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const j = m.ep[i];
    ep[i] = s.ep[j];
    eo[i] = (s.eo[j] + m.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };

// The 18 moves: move number = face * 3 + power, power 0 = quarter clockwise,
// 1 = half turn, 2 = quarter counter-clockwise (as seen looking at the face).
const MOVE_CUBES = [];
for (let face = 0; face < 6; face++) {
  let cur = IDENTITY;
  for (let power = 0; power < 3; power++) {
    cur = mulState(cur, FACE_CUBES[face]);
    MOVE_CUBES.push(cur);
  }
}

function applyMoves(state, moves) {
  let s = state;
  for (const m of moves) s = mulState(s, MOVE_CUBES[m]);
  return s;
}

function inverseState(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[s.cp[i]] = i;
    co[s.cp[i]] = (3 - s.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[s.ep[i]] = i;
    eo[s.ep[i]] = s.eo[i];
  }
  return { cp, co, ep, eo };
}

function isSolved(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Facelet parsing: the 54 letters of cube.txt (faces U, R, F, D, L, B, nine
// each) name each cubie by its colours; a corner's twist is where its U or D
// colour sits, an edge's flip likewise against its first-listed face.
// ---------------------------------------------------------------------------
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(str) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (str[CORNER_FACELET[i][ori]] !== 'U' && str[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const a = str[CORNER_FACELET[i][(ori + 1) % 3]];
    const b = str[CORNER_FACELET[i][(ori + 2) % 3]];
    for (let j = 0; j < 8; j++) {
      if (CORNER_COLOR[j][0] === str[CORNER_FACELET[i][ori]] && CORNER_COLOR[j][1] === a && CORNER_COLOR[j][2] === b) cp[i] = j;
    }
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = str[EDGE_FACELET[i][0]];
    const b = str[EDGE_FACELET[i][1]];
    for (let j = 0; j < 12; j++) {
      if (EDGE_COLOR[j][0] === a && EDGE_COLOR[j][1] === b) { ep[i] = j; eo[i] = 0; break; }
      if (EDGE_COLOR[j][0] === b && EDGE_COLOR[j][1] === a) { ep[i] = j; eo[i] = 1; break; }
    }
  }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------------------
// Coordinates. Phase 1: twist (3^7), flip (2^11), slice (which 4 of the 12
// edge places hold the middle-layer edges). Phase 2: the permutations of the
// 8 corners, of the 8 up/down edges, and of the 4 slice edges among their
// own places, each as a factorial (Lehmer) rank.
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push([]);
  for (let k = 0; k <= 4; k++) {
    CNK[n].push(k === 0 ? 1 : n === 0 ? 0 : CNK[n - 1][k - 1] + CNK[n - 1][k]);
  }
}

function twistOf(co) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + co[i];
  return v;
}
function flipOf(eo) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + eo[i];
  return v;
}
function sliceOf(ep) {
  // Rank of the set of places holding edges 8..11: sum of C(p, k) over the
  // places p in increasing order, k counting 1, 2, 3, 4.
  let v = 0, k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) v += CNK[i][++k];
  return v;
}
function permRank(p) {
  let v = 0;
  for (let i = 0; i < p.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) smaller++;
    v += smaller * FACT[p.length - 1 - i];
  }
  return v;
}
function permUnrank(v, n) {
  const rest = [];
  for (let i = 0; i < n; i++) rest.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = (v / f) | 0;
    v -= k * f;
    p[i] = rest.splice(k, 1)[0];
  }
  return p;
}

// ---------------------------------------------------------------------------
// Move tables for the coordinates, built once at startup: each coordinate is
// decoded to a partial cubie state, every move is applied, and the result is
// encoded again. Pruning tables are breadth-first distances in the projected
// coordinate graphs, also built at startup; nothing is shipped but this file.
// ---------------------------------------------------------------------------
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_PERM = 40320, N_SPERM = 24;
// The ten moves that keep the phase-1 subgroup: U and D turns of any power,
// and half turns of the other four faces.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const SLICE_HOME = 494; // the slice rank when the slice edges are home

const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const cpermMove = new Uint16Array(N_PERM * 10);
const epermMove = new Uint16Array(N_PERM * 10);
const spermMove = new Uint8Array(N_SPERM * 10);

function buildMoveTables() {
  // twist: a state with the given corner twists and identity permutation.
  for (let t = 0; t < N_TWIST; t++) {
    const co = new Array(8).fill(0);
    let sum = 0, x = t;
    for (let i = 6; i >= 0; i--) { co[i] = x % 3; x = (x / 3) | 0; sum += co[i]; }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const mc = MOVE_CUBES[m];
      let v = 0;
      for (let i = 0; i < 7; i++) v = 3 * v + ((co[mc.cp[i]] + mc.co[i]) % 3);
      twistMove[t * 18 + m] = v;
    }
  }
  // flip: a state with the given edge flips and identity permutation.
  for (let f = 0; f < N_FLIP; f++) {
    const eo = new Array(12).fill(0);
    let sum = 0, x = f;
    for (let i = 10; i >= 0; i--) { eo[i] = x % 2; x = (x / 2) | 0; sum += eo[i]; }
    eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const me = MOVE_CUBES[m];
      let v = 0;
      for (let i = 0; i < 11; i++) v = 2 * v + ((eo[me.ep[i]] + me.eo[i]) % 2);
      flipMove[f * 18 + m] = v;
    }
  }
  // slice: a state whose slice edges sit on the decoded places.
  for (let s = 0; s < N_SLICE; s++) {
    const places = [];
    let rest = s;
    for (let k = 4; k >= 1; k--) {
      let p = k - 1;
      while (CNK[p + 1][k] <= rest) p++;
      places.push(p);
      rest -= CNK[p][k];
    }
    places.reverse();
    const ep = new Array(12).fill(-1);
    places.forEach((p, i) => { ep[p] = 8 + i; });
    let next = 0;
    for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
    for (let m = 0; m < 18; m++) {
      const me = MOVE_CUBES[m];
      const nep = new Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[me.ep[i]];
      sliceMove[s * 18 + m] = sliceOf(nep);
    }
  }
  // phase-2 permutation coordinates, over the ten subgroup moves.
  for (let c = 0; c < N_PERM; c++) {
    const cp = permUnrank(c, 8);
    for (let k = 0; k < 10; k++) {
      const mc = MOVE_CUBES[P2_MOVES[k]];
      const ncp = new Array(8);
      for (let i = 0; i < 8; i++) ncp[i] = cp[mc.cp[i]];
      cpermMove[c * 10 + k] = permRank(ncp);
    }
  }
  for (let e = 0; e < N_PERM; e++) {
    const top = permUnrank(e, 8);
    const ep = top.concat([8, 9, 10, 11]);
    for (let k = 0; k < 10; k++) {
      const me = MOVE_CUBES[P2_MOVES[k]];
      const nep = new Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[me.ep[i]];
      epermMove[e * 10 + k] = permRank(nep.slice(0, 8));
    }
  }
  for (let s = 0; s < N_SPERM; s++) {
    const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(s, 4).map((v) => v + 8));
    for (let k = 0; k < 10; k++) {
      const me = MOVE_CUBES[P2_MOVES[k]];
      const nep = new Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[me.ep[i]];
      spermMove[s * 10 + k] = permRank(nep.slice(8).map((v) => v - 8));
    }
  }
}

// Breadth-first distances in the (slice, other) product graph from the goal
// (slice home, other = 0): an admissible phase-1 heuristic component.
function buildSlicePrune(otherMove, nOther) {
  const dist = new Uint8Array(N_SLICE * nOther).fill(255);
  const queue = new Int32Array(N_SLICE * nOther);
  let head = 0, tail = 0;
  const start = SLICE_HOME * nOther;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const idx = queue[head++];
    const s = (idx / nOther) | 0, o = idx % nOther;
    const d = dist[idx] + 1;
    for (let m = 0; m < 18; m++) {
      const nidx = sliceMove[s * 18 + m] * nOther + otherMove[o * 18 + m];
      if (dist[nidx] === 255) {
        dist[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
  return dist;
}

// Breadth-first distances in the (permutation, slice-permutation) graph from
// the identity: an admissible phase-2 heuristic component.
function buildPermPrune(permMove) {
  const dist = new Uint8Array(N_PERM * N_SPERM).fill(255);
  const queue = new Int32Array(N_PERM * N_SPERM);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const idx = queue[head++];
    const p = (idx / N_SPERM) | 0, sp = idx % N_SPERM;
    const d = dist[idx] + 1;
    for (let k = 0; k < 10; k++) {
      const nidx = permMove[p * 10 + k] * N_SPERM + spermMove[sp * 10 + k];
      if (dist[nidx] === 255) {
        dist[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
  return dist;
}

// Breadth-first distances in the (twist, flip) product graph: a third
// phase-1 heuristic component, independent of the slice.
function buildTwistFlipPrune() {
  const dist = new Uint8Array(N_TWIST * N_FLIP).fill(255);
  const queue = new Int32Array(N_TWIST * N_FLIP);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const idx = queue[head++];
    const t = (idx / N_FLIP) | 0, f = idx % N_FLIP;
    const d = dist[idx] + 1;
    for (let m = 0; m < 18; m++) {
      const nidx = twistMove[t * 18 + m] * N_FLIP + flipMove[f * 18 + m];
      if (dist[nidx] === 255) {
        dist[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
  return dist;
}

// Exact phase-2 distances for every subgroup state within seven moves of
// solved, breadth-first from the identity: a Map from the packed state
// (corner rank, edge rank, slice rank) to its distance. Inside that radius
// the phase-2 search prunes with the true distance and can walk straight
// to the goal; outside it the pair tables above take over.
let frontier2 = null;
function buildFrontier2() {
  frontier2 = new Map();
  frontier2.set(0, 0);
  let level = [0];
  for (let d = 1; d <= 7; d++) {
    const next = [];
    for (const key of level) {
      const sp = key % N_SPERM;
      const ep = ((key / N_SPERM) | 0) % N_PERM;
      const cp = (key / (N_SPERM * N_PERM)) | 0;
      for (let k = 0; k < 10; k++) {
        const nk = (cpermMove[cp * 10 + k] * N_PERM + epermMove[ep * 10 + k]) * N_SPERM + spermMove[sp * 10 + k];
        if (!frontier2.has(nk)) {
          frontier2.set(nk, d);
          next.push(nk);
        }
      }
    }
    level = next;
  }
}

let pruneSliceTwist, pruneSliceFlip, pruneTwistFlip, pruneCornerSlice, pruneEdgeSlice;
function buildTables() {
  buildMoveTables();
  pruneSliceTwist = buildSlicePrune(twistMove, N_TWIST);
  pruneSliceFlip = buildSlicePrune(flipMove, N_FLIP);
  pruneTwistFlip = buildTwistFlipPrune();
  pruneCornerSlice = buildPermPrune(cpermMove);
  pruneEdgeSlice = buildPermPrune(epermMove);
  buildFrontier2();
}

const h1Of = (t, f, s) => Math.max(pruneSliceTwist[s * N_TWIST + t], pruneSliceFlip[s * N_FLIP + f], pruneTwistFlip[t * N_FLIP + f]);
const h2Of = (cp, ep, sp) => {
  const fd = frontier2.get((cp * N_PERM + ep) * N_SPERM + sp);
  return fd !== undefined ? fd : Math.max(pruneCornerSlice[cp * N_SPERM + sp], pruneEdgeSlice[ep * N_SPERM + sp]);
};

// ---------------------------------------------------------------------------
// Search. Both phases are depth-bounded DFS with the pruning tables. Move
// order pruning: never turn the same face twice in a row, and in an
// opposite-face sandwich (A B A) require the middle face to not be opposite
// the outer one — every shortest solution has a representative of that form,
// since opposite faces commute and same-face turns merge. A shared counter
// budgets the work; exceeding it unwinds the search at once.
// ---------------------------------------------------------------------------
const BUDGET_OUT = {};
let nodeCount = 0;
let nodeBudget = Infinity;

function dfs2(cp, ep, sp, depth, bound, path, lastFace, prevFace) {
  if (++nodeCount > nodeBudget) throw BUDGET_OUT;
  const remaining = bound - depth;
  const fd = frontier2.get((cp * N_PERM + ep) * N_SPERM + sp);
  if (fd !== undefined) {
    if (fd > remaining) return false;
    if (fd === remaining) {
      // Inside the exact frontier and exactly far enough from the goal:
      // walk straight down the distance gradient to the identity.
      let c = cp, e = ep, s = sp, d = fd;
      while (d > 0) {
        if (++nodeCount > nodeBudget) throw BUDGET_OUT;
        for (let k = 0; k < 10; k++) {
          const nc = cpermMove[c * 10 + k], ne = epermMove[e * 10 + k], ns = spermMove[s * 10 + k];
          if (frontier2.get((nc * N_PERM + ne) * N_SPERM + ns) === d - 1) {
            path.push(P2_MOVES[k]);
            c = nc; e = ne; s = ns; d--;
            break;
          }
        }
      }
      return true;
    }
  }
  const h = fd !== undefined ? fd : Math.max(pruneCornerSlice[cp * N_SPERM + sp], pruneEdgeSlice[ep * N_SPERM + sp]);
  if (h > remaining) return false;
  if (depth === bound) return true;
  for (let k = 0; k < 10; k++) {
    const m = P2_MOVES[k];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (face === prevFace && lastFace === ((face + 3) % 6)) continue;
    path.push(m);
    if (dfs2(cpermMove[cp * 10 + k], epermMove[ep * 10 + k], spermMove[sp * 10 + k], depth + 1, bound, path, face, lastFace)) return true;
    path.pop();
  }
  return false;
}

// Phase 2 with iterative deepening from the heuristic to the limit. The
// call is additionally capped at `nodeCap` nodes: a subgroup state whose
// completion would eat more than that is abandoned for this pass, which
// keeps any single endpoint from swallowing the whole budget.
function solvePhase2(cp, ep, sp, limit, nodeCap) {
  const outerBudget = nodeBudget;
  nodeBudget = Math.min(outerBudget, nodeCount + nodeCap);
  const path = [];
  let result = null;
  try {
    for (let bound = h2Of(cp, ep, sp); bound <= limit; bound++) {
      path.length = 0;
      if (dfs2(cp, ep, sp, 0, bound, path, -1, -1)) { result = path.slice(); break; }
    }
  } catch (e) {
    if (e !== BUDGET_OUT) throw e;
    if (nodeCount > outerBudget) throw e;
  } finally {
    nodeBudget = outerBudget;
  }
  return result;
}

// Collect every subgroup state reachable by a phase-1 path of exactly
// `bound` moves (deduplicated by its permutation coordinates), with the
// path that reaches it and its phase-2 heuristic.
function collectEndpoints(state, t0, f0, s0, bound, maxH2) {
  const seen = new Set();
  const out = [];
  const path = [];
  const dfs = (t, f, s, depth, lastFace, prevFace) => {
    if (++nodeCount > nodeBudget) throw BUDGET_OUT;
    if (h1Of(t, f, s) > bound - depth) return;
    if (depth === bound) {
      const mid = applyMoves(state, path);
      const cp = permRank(mid.cp);
      const ep = permRank(mid.ep.slice(0, 8));
      const sp = permRank(mid.ep.slice(8).map((v) => v - 8));
      const h2 = h2Of(cp, ep, sp);
      if (h2 > maxH2) return;
      const sig = cp * 40320 + ep;
      if (seen.has(sig)) return;
      seen.add(sig);
      out.push({ path: path.slice(), cp, ep, sp, h2 });
      return;
    }
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === lastFace) continue;
      if (face === prevFace && lastFace === ((face + 3) % 6)) continue;
      path.push(m);
      dfs(twistMove[t * 18 + m], flipMove[f * 18 + m], sliceMove[s * 18 + m], depth + 1, face, lastFace);
      path.pop();
    }
  };
  dfs(t0, f0, s0, 0, -1, -1);
  return out;
}

// Join a phase-1 and a phase-2 move list, merging the two boundary moves
// when they turn the same face (their quarter turns add, modulo 4).
function joinMoves(a, b) {
  if (a.length === 0) return b.slice();
  if (b.length === 0) return a.slice();
  const last = a[a.length - 1], first = b[0];
  if (((last / 3) | 0) !== ((first / 3) | 0)) return a.concat(b);
  const q = ((last % 3) + 1) + ((first % 3) + 1);
  const out = a.slice(0, -1);
  if (q % 4 !== 0) out.push(((last / 3) | 0) * 3 + ((q % 4) - 1));
  return out.concat(b.slice(1));
}

// Solve one cubie state by two-phase search, improving on `cap` (an
// exclusive bound on the answer length): walk the phase-1 depth bound
// upward; at each bound, collect the subgroup states it reaches, try the
// most promising first (smallest phase-2 heuristic), and complete each
// with a node-capped phase-2 search inside the remaining length.
function solveTwoPhase(state, cap, budget) {
  nodeBudget = nodeCount + budget;
  const t0 = twistOf(state.co), f0 = flipOf(state.eo), s0 = sliceOf(state.ep);
  let best = null;
  let bestLen = cap;
  try {
    const h1 = h1Of(t0, f0, s0);
    for (let bound = h1; bound <= h1 + 5 && bound + 4 < bestLen; bound++) {
      const endpoints = collectEndpoints(state, t0, f0, s0, bound, bestLen - 1 - bound);
      endpoints.sort((a, b) => a.h2 - b.h2);
      const boundStart = nodeCount;
      for (const e of endpoints) {
        if (nodeCount > nodeBudget) throw BUDGET_OUT;
        if (e.h2 >= bestLen - bound) continue;
        // Cap the phase-2 effort spent at this bound: the completions are
        // tried most-promising first, so a long tail of failures is cut.
        if (nodeCount - boundStart > 12000000) break;
        const sol2 = solvePhase2(e.cp, e.ep, e.sp, bestLen - 1 - bound, 120000);
        if (sol2 !== null) {
          const total = joinMoves(e.path, sol2);
          if (total.length < bestLen) {
            best = total;
            bestLen = total.length;
          }
        }
      }
    }
  } catch (e) {
    if (e !== BUDGET_OUT) throw e;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Variants. The inverse cube's solution, read backwards with each move
// inverted, solves the cube. A whole-cube rotation conjugates it: rotate the
// facelet string by a quarter turn about the R-L axis (ROT_PERM_X) or the
// F-B axis (ROT_PERM_Z) — each entry says where the sticker at that index
// moves to — then rename the colours so the centres are home again; the
// result is the same scramble seen along a different phase-1 axis. A
// solution found for the rotated string maps back face by face (turn powers
// are unchanged): FACE_BACK_X / FACE_BACK_Z give, for each face of the
// rotated frame, the face to turn in the original frame. Both permutations
// and both maps were derived from the cube's geometry and verified against
// the competition's own cube code on random scrambles.
// ---------------------------------------------------------------------------
const ROT_PERM_X = [18, 19, 20, 21, 22, 23, 24, 25, 26, 15, 12, 9, 16, 13, 10, 17, 14, 11, 27, 28, 29, 30, 31, 32, 33, 34, 35, 53, 52, 51, 50, 49, 48, 47, 46, 45, 38, 41, 44, 37, 40, 43, 36, 39, 42, 8, 7, 6, 5, 4, 3, 2, 1, 0];
const ROT_PERM_Z = [42, 39, 36, 43, 40, 37, 44, 41, 38, 6, 3, 0, 7, 4, 1, 8, 5, 2, 24, 21, 18, 25, 22, 19, 26, 23, 20, 15, 12, 9, 16, 13, 10, 17, 14, 11, 33, 30, 27, 34, 31, 28, 35, 32, 29, 47, 50, 53, 46, 49, 52, 45, 48, 51];
const FACE_BACK_X = [5, 1, 0, 3, 4, 2];
const FACE_BACK_Z = [1, 3, 2, 4, 0, 5];

function rotateFacelets(str, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = str[i];
  const rename = {};
  for (let f = 0; f < 6; f++) rename[out[9 * f + 4]] = FACE_LETTER[f];
  return out.map((ch) => rename[ch]).join('');
}

function invertMoveList(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + (2 - (m % 3)));
  }
  return out;
}

// Solve a cube through every variant in turn, sharing one improving cap:
// the plain state, its inverse, and the two axis rotations (each plain and
// inverted). A variant's answer is accepted only once it is seen to solve
// the original cube. Returns the shortest move list found, or null if the
// node budget ran out before any variant produced a solution.
function solveCube(state, facelets, budgets) {
  let best = null;
  let cap = 25;
  const attempt = (variantState, budget, mapBack) => {
    const sol = solveTwoPhase(variantState, cap, budget);
    if (sol !== null) {
      const mapped = mapBack(sol);
      if ((best === null || mapped.length < best.length) && isSolved(applyMoves(state, mapped))) {
        best = mapped;
        cap = best.length;
      }
    }
  };
  const identity = (ms) => ms;
  attempt(state, budgets[0], identity);
  if (best === null) {
    // No solution yet (budget starved): secure one with a plain deep search.
    const sol = solveTwoPhase(state, 28, budgets[0] * 4 + 200000);
    if (sol !== null && isSolved(applyMoves(state, sol))) { best = sol; cap = sol.length; }
  }
  if (best === null) return null;
  attempt(inverseState(state), budgets[1], (ms) => invertMoveList(ms));
  if (best.length <= 17) return best;
  const variants = [
    [ROT_PERM_X, FACE_BACK_X],
    [ROT_PERM_Z, FACE_BACK_Z],
  ];
  variants.forEach(([perm, faceBack], vi) => {
    const rotated = fromFacelets(rotateFacelets(facelets, perm));
    const mapBack = (ms) => ms.map((m) => faceBack[(m / 3) | 0] * 3 + (m % 3));
    attempt(rotated, budgets[2 + vi * 2], mapBack);
    attempt(inverseState(rotated), budgets[3 + vi * 2], (ms) => mapBack(invertMoveList(ms)));
  });
  return best;
}

// ---------------------------------------------------------------------------
// The run: build the tables, then answer every instance in sorted order.
// Budgets are fixed node counts, spread evenly; a cube still long after its
// variants gets a second pass with the leftover if the set is small.
// ---------------------------------------------------------------------------
const FACE_LETTER = 'URFDLB';
const moveName = (m) => FACE_LETTER[(m / 3) | 0] + ['', '2', "'"][m % 3];

function main() {
  buildTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // Per-cube node budgets for [plain, inverse, rotX, rotX-inverse, rotZ,
  // rotZ-inverse].
  const budgets = [20000000, 10000000, 10000000, 6000000, 10000000, 6000000];
  for (const id of ids) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const state = fromFacelets(facelets);
    let moves = [];
    if (!isSolved(state)) {
      moves = solveCube(state, facelets, budgets) ?? [];
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
