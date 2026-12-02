// Two-phase Rubik's Cube solver (Kociemba's algorithm), implemented from scratch.
// All move/cubie tables are derived at runtime from a 3D facelet model; pruning tables
// are built by BFS at startup. The search is budgeted by node counts only (deterministic).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ============================================================ 3D facelet model
// Faces in Kociemba order U,R,F,D,L,B. Facelet index = face*9 + row*3 + col, the face
// seen from outside with U up (for U: F at the bottom of the picture; for D: F at the top).
// Coordinates: x = R direction, y = U direction, z = F direction.
const FACE_NAMES = 'URFDLB';
const FACE_NORMAL = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
// (row, col) -> position on the face, per the net in the task's cube definition.
function faceletPos(face, row, col) {
  switch (face) {
    case 0: return [col - 1, 1, row - 1];        // U: col L->R = x, row B->F = z
    case 1: return [1, 1 - row, 1 - col];        // R: col F->B = -z
    case 2: return [col - 1, 1 - row, 1];        // F: col L->R = x
    case 3: return [col - 1, -1, 1 - row];       // D: row F->B = -z
    case 4: return [-1, 1 - row, col - 1];       // L: col B->F = z
    case 5: return [1 - col, 1 - row, -1];       // B: col R->L = -x
  }
}
const FPOS = [];   // FPOS[i] = [x,y,z]
const FNOR = [];   // FNOR[i] = normal vector
const FKEY = new Map();
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
  const i = f * 9 + r * 3 + c;
  FPOS[i] = faceletPos(f, r, c);
  FNOR[i] = FACE_NORMAL[f];
  FKEY.set(FPOS[i].join(',') + '|' + FNOR[i].join(','), i);
}
const SOLVED_STR = Array.from({ length: 54 }, (_, i) => FACE_NAMES[FACE_NORMAL.indexOf(FNOR[i])]).join('');

// +90 degree rotations (right-hand rule) about the +x, +y, +z axes, as point maps.
const ROT = {
  x: ([x, y, z]) => [x, -z, y],
  y: ([x, y, z]) => [z, y, -x],
  z: ([x, y, z]) => [-y, x, z],
};
const AXIS_OF = (n) => (n[0] !== 0 ? 'x' : n[1] !== 0 ? 'y' : 'z');
function rotPoint(p, axis, turns) { // turns: +90deg steps, right-hand rule about +axis
  let q = p;
  for (let t = 0; t < ((turns % 4) + 4) % 4; t++) q = ROT[axis](q);
  return q;
}
// Facelet permutation for rotating every facelet whose position lies in the layer
// dot(pos, n) == layer by `turns` right-hand steps about the signed axis of n.
function layerPerm(n, layer, turns) {
  const axis = AXIS_OF(n);
  const sign = n[0] + n[1] + n[2]; // +1 or -1: direction of the signed axis vs +axis
  const perm = new Int16Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FPOS[i];
    if (p[0] * n[0] + p[1] * n[1] + p[2] * n[2] !== layer) { perm[i] = i; continue; }
    const p2 = rotPoint(p, axis, turns * sign);
    const n2 = rotPoint(FNOR[i], axis, turns * sign);
    perm[i] = FKEY.get(p2.join(',') + '|' + n2.join(','));
  }
  return perm; // perm[i] = where facelet i moves to
}
function applyPermStr(s, perm) { // string after the permutation: out[perm[i]] = s[i]
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}
// The 18 moves as facelet permutations: a clockwise quarter turn of a face is a
// -90 degree (right-hand) rotation about its outward normal, of the outer layer.
const MOVE_PERM = []; // 18 perms, move = face*3 + power (0 CW, 1 half, 2 CCW)
for (let f = 0; f < 6; f++) {
  const n = FACE_NORMAL[f];
  const cw = layerPerm(n, 1, -1);
  const half = new Int16Array(54), ccw = new Int16Array(54);
  for (let i = 0; i < 54; i++) { half[i] = cw[cw[i]]; ccw[i] = cw[half[i]]; }
  MOVE_PERM.push(cw, half, ccw);
}
// Whole-cube rotations (24) as facelet perms, generated from x/y quarter turns.
function rotAll(axis, turns) {
  const perm = new Int16Array(54);
  for (let i = 0; i < 54; i++) {
    const p2 = rotPoint(FPOS[i], axis, turns);
    const n2 = rotPoint(FNOR[i], axis, turns);
    perm[i] = FKEY.get(p2.join(',') + '|' + n2.join(','));
  }
  return perm;
}
function composePerm(a, b) { // apply a, then b
  const out = new Int16Array(54);
  for (let i = 0; i < 54; i++) out[i] = b[a[i]];
  return out;
}
const ROTATIONS = (() => {
  const seen = new Map();
  const id = Array.from({ length: 54 }, (_, i) => i).join(',');
  let frontier = [Int16Array.from({ length: 54 }, (_, i) => i)];
  seen.set(id, frontier[0]);
  const gens = [rotAll('x', 1), rotAll('y', 1)];
  while (frontier.length) {
    const next = [];
    for (const p of frontier) for (const g of gens) {
      const q = composePerm(p, g);
      const k = Array.from(q).join(',');
      if (!seen.has(k)) { seen.set(k, q); next.push(q); }
    }
    frontier = next;
  }
  return [...seen.values()];
})();
// For a rotation perm, the face map: old face letter index -> new face letter index
// (the face whose centre the old centre moves to).
function rotationFaceMap(perm) {
  const map = new Int8Array(6);
  for (let f = 0; f < 6; f++) {
    const centre = f * 9 + 4;
    map[f] = (perm[centre] / 9) | 0;
  }
  return map;
}

// ============================================================ cubie model
// Corner positions: the 8 points with all coordinates +-1. Edge positions: one 0.
// A position's facelets are ordered: primary first (the U/D facelet for corners and
// U/D-layer edges, the F/B facelet for middle-layer edges), the rest in the cyclic
// order whose determinant is -1 (the same orientation convention for every corner).
function det3(a, b, c) {
  return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}
function positionsOf(pred) {
  const out = [];
  for (let i = 0; i < 54; i++) {
    const p = FPOS[i];
    if (pred(p) && !out.some((q) => q[0] === p[0] && q[1] === p[1] && q[2] === p[2])) out.push(p);
  }
  return out;
}
function faceletsAt(p) { return Array.from({ length: 54 }, (_, i) => i).filter((i) => FPOS[i][0] === p[0] && FPOS[i][1] === p[1] && FPOS[i][2] === p[2]); }
function orderFacelets(p, isCorner) {
  const idxs = faceletsAt(p);
  const primaryAxis = isCorner || p[1] !== 0 ? 1 : 2; // y for corners/UD edges, z for middle edges
  const prim = idxs.find((i) => Math.abs(FNOR[i][primaryAxis]) === 1);
  const rest = idxs.filter((i) => i !== prim);
  if (isCorner) {
    const [a, b] = rest;
    return det3(FNOR[prim], FNOR[a], FNOR[b]) < 0 ? [prim, a, b] : [prim, b, a];
  }
  return [prim, rest[0]];
}
const CORNER_POS = positionsOf((p) => p.every((v) => v !== 0));
// Edge positions ordered: the 8 U/D-layer edges first (slots 0..7), then the 4
// middle-layer (slice) edges (slots 8..11), so subset coordinates stay in range.
const EDGE_POS = (() => {
  const all = positionsOf((p) => p.filter((v) => v === 0).length === 1);
  const ud = all.filter((p) => p[1] !== 0).sort((a, b) => b[1] - a[1] || a[0] - b[0] || a[2] - b[2]);
  const mid = all.filter((p) => p[1] === 0).sort((a, b) => a[0] - b[0] || a[2] - b[2]);
  return [...ud, ...mid];
})();
const CORNER_FACELETS = CORNER_POS.map((p) => orderFacelets(p, true));
const EDGE_FACELETS = EDGE_POS.map((p) => orderFacelets(p, false));
// Home colours of each cubie, in its home position's slot order (from the solved cube).
const CORNER_COLORS = CORNER_FACELETS.map((fl) => fl.map((i) => SOLVED_STR[i]).join(''));
const EDGE_COLORS = EDGE_FACELETS.map((fl) => fl.map((i) => SOLVED_STR[i]).join(''));
const cornerHomeByColors = new Map(CORNER_COLORS.map((c, j) => [[...c].sort().join(''), j]));
const edgeHomeByColors = new Map(EDGE_COLORS.map((c, j) => [[...c].sort().join(''), j]));

// State: {cp, co, ep, eo} plain arrays. cp[i] = cubie at corner position i, etc.
function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELETS[i];
    const cols = fl.map((x) => s[x]);
    const j = cornerHomeByColors.get([...cols].sort().join(''));
    if (j === undefined) return null;
    cp[i] = j;
    const primCol = CORNER_COLORS[j][0]; // the cubie's U/D colour
    co[i] = cols.indexOf(primCol);
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELETS[i];
    const cols = fl.map((x) => s[x]);
    const j = edgeHomeByColors.get([...cols].sort().join(''));
    if (j === undefined) return null;
    ep[i] = j;
    eo[i] = cols[0] === EDGE_COLORS[j][0] ? 0 : 1;
  }
  return { cp, co, ep, eo };
}
function toFacelets(st) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACE_NAMES[f];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELETS[i][(n + st.co[i]) % 3]] = CORNER_COLORS[st.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELETS[i][(n + st.eo[i]) % 2]] = EDGE_COLORS[st.ep[i]][n];
  return out.join('');
}
const IDENTITY = () => ({ cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });
// Cubie moves for the 18 moves, derived by permuting the solved facelets and extracting.
const CUBIE_MOVE = MOVE_PERM.map((p) => fromFacelets(applyPermStr(SOLVED_STR, p)));
// Compose: state after applying move m to state st (st then m).
function applyMove(st, m) {
  const M = CUBIE_MOVE[m];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const f = M.cp[i]; cp[i] = st.cp[f]; co[i] = (st.co[f] + M.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const f = M.ep[i]; ep[i] = st.ep[f]; eo[i] = (st.eo[f] + M.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
function applyMoves(st, moves) { let s = st; for (const m of moves) s = applyMove(s, m); return s; }
function inverseState(st) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[st.cp[i]] = i; co[st.cp[i]] = (3 - st.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[st.ep[i]] = i; eo[st.ep[i]] = st.eo[i]; }
  return { cp, co, ep, eo };
}
const invertMove = (m) => { const p = m % 3; return m - p + (p === 1 ? 1 : 2 - p); };
const MOVE_NAME = (m) => FACE_NAMES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ============================================================ coordinates
const CNK = Array.from({ length: 13 }, () => new Array(7).fill(0));
for (let n = 0; n < 13; n++) { CNK[n][0] = 1; for (let k = 1; k < 7 && k <= n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k]; }
const FACT = [1, 1, 2, 6, 24, 120, 720];

const twistGet = (st) => { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + st.co[i]; return v; };
const twistSet = (st, v) => { let s = 0; for (let i = 6; i >= 0; i--) { const o = v % 3; v = (v / 3) | 0; st.co[i] = o; s += o; } st.co[7] = (3 - (s % 3)) % 3; };
const flipGet = (st) => { let v = 0; for (let i = 0; i < 11; i++) v = v * 2 + st.eo[i]; return v; };
const flipSet = (st, v) => { let s = 0; for (let i = 10; i >= 0; i--) { const o = v % 2; v = (v / 2) | 0; st.eo[i] = o; s += o; } st.eo[11] = (2 - (s % 2)) % 2; };

// Combination rank of positions p0<p1<...<p(k-1): sum C(p_j, j+1).
function combRank(pos) { let r = 0; for (let j = 0; j < pos.length; j++) r += CNK[pos[j]][j + 1]; return r; }
function combUnrank(rank, k, n) {
  const pos = new Array(k);
  let hi = n - 1;
  for (let j = k - 1; j >= 0; j--) {
    let p = hi;
    while (CNK[p][j + 1] > rank) p--;
    pos[j] = p; rank -= CNK[p][j + 1]; hi = p - 1;
  }
  return pos;
}
function lehmerRank(seq) { // seq: a permutation of 0..k-1
  let r = 0;
  for (let j = 0; j < seq.length; j++) { let c = 0; for (let t = j + 1; t < seq.length; t++) if (seq[t] < seq[j]) c++; r += c * FACT[seq.length - 1 - j]; }
  return r;
}
function lehmerUnrank(rank, k) {
  const avail = Array.from({ length: k }, (_, i) => i);
  const seq = new Array(k);
  for (let j = 0; j < k; j++) { const f = FACT[k - 1 - j]; const idx = (rank / f) | 0; rank -= idx * f; seq[j] = avail.splice(idx, 1)[0]; }
  return seq;
}
// Subset permutation coordinate over arr (cp or ep): S = sorted cubie ids, k = |S|.
// get: coord = combRank(positions of S cubies) * k! + lehmer(their order within S).
function subsetGet(arr, S) {
  const inS = new Set(S);
  const pos = [], seq = [];
  for (let i = 0; i < arr.length; i++) if (inS.has(arr[i])) { pos.push(i); seq.push(S.indexOf(arr[i])); }
  return combRank(pos) * FACT[S.length] + lehmerRank(seq);
}
function subsetSet(arr, coord, S, fillRest) {
  const k = S.length;
  const comb = (coord / FACT[k]) | 0, leh = coord % FACT[k];
  const pos = combUnrank(comb, k, arr.length);
  const order = lehmerUnrank(leh, k);
  const used = new Set(pos);
  for (let j = 0; j < k; j++) arr[pos[j]] = S[order[j]];
  if (fillRest) {
    const rest = [];
    for (let v = 0; v < arr.length; v++) if (!S.includes(v)) rest.push(v);
    let t = 0;
    for (let i = 0; i < arr.length; i++) if (!used.has(i)) arr[i] = rest[t++];
  } else {
    for (let i = 0; i < arr.length; i++) if (!used.has(i)) arr[i] = -1;
  }
}
const slicePosGet = (st) => { const pos = []; for (let i = 0; i < 12; i++) if (st.ep[i] >= 8) pos.push(i); return combRank(pos); };
const frToBrGet = (st) => {
  const pos = [], seq = [];
  for (let i = 0; i < 12; i++) if (st.ep[i] >= 8) { pos.push(i); seq.push(st.ep[i] - 8); }
  return combRank(pos) * 24 + lehmerRank(seq);
};
const frToBrSet = (st, coord) => {
  const pos = combUnrank((coord / 24) | 0, 4, 12);
  const order = lehmerUnrank(coord % 24, 4);
  const used = new Set(pos);
  for (let j = 0; j < 4; j++) st.ep[pos[j]] = 8 + order[j];
  let t = 0;
  for (let i = 0; i < 12; i++) if (!used.has(i)) st.ep[i] = t++;
};
const CORNERS_A = [0, 1, 2, 3, 4, 5], EDGES_A = [0, 1, 2, 3, 4, 5], EDGES_B1 = [0, 1, 2], EDGES_B2 = [3, 4, 5];
const urfToDlfGet = (st) => subsetGet(st.cp, CORNERS_A);
const urToDfGet = (st) => subsetGet(st.ep, EDGES_A);
const urToUlGet = (st) => subsetGet(st.ep, EDGES_B1);
const ubToDfGet = (st) => subsetGet(st.ep, EDGES_B2);
const cornerParity = (st) => { let s = 0; for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) if (st.cp[i] > st.cp[j]) s++; return s % 2; };

const N_TWIST = 2187, N_FLIP = 2048, N_FRTOBR = 11880, N_SLICE = 495, SLICE_SOLVED = 494;
const N_P2 = 20160, N_P3 = 1320;

// ============================================================ move + pruning tables
const T = {};
const _scratch = IDENTITY();
function moveTable(size, setFn, getFn) {
  const table = new Int32Array(size * 18);
  const st = IDENTITY();
  for (let i = 0; i < size; i++) {
    setFn(st, i);
    for (let m = 0; m < 18; m++) {
      // apply move m to st in place via scratch
      const M = CUBIE_MOVE[m];
      for (let a = 0; a < 8; a++) { const f = M.cp[a]; _scratch.cp[a] = st.cp[f]; _scratch.co[a] = (st.co[f] + M.co[a]) % 3; }
      for (let a = 0; a < 12; a++) { const f = M.ep[a]; _scratch.ep[a] = st.ep[f]; _scratch.eo[a] = (st.eo[f] + M.eo[a]) % 2; }
      table[i * 18 + m] = getFn(_scratch);
    }
  }
  return table;
}
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;
const PARITY_MOVE = (() => {
  const pm = [new Int8Array(18), new Int8Array(18)];
  for (let m = 0; m < 18; m++) { const p = cornerParity(CUBIE_MOVE[m]); pm[0][m] = p; pm[1][m] = 1 - p; }
  return pm;
})();

function bfs(size, root, moves, trans) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[root] = 0; queue[tail++] = root;
  while (head < tail) {
    const idx = queue[head++];
    const d = dist[idx] + 1;
    for (let k = 0; k < moves.length; k++) {
      const j = trans(idx, moves[k]);
      if (dist[j] === 255) { dist[j] = d; queue[tail++] = j; }
    }
  }
  return dist;
}

function initTables() {
  if (T.ready) return;
  T.twist = moveTable(N_TWIST, (st, v) => twistSet(st, v), twistGet);
  T.flip = moveTable(N_FLIP, (st, v) => flipSet(st, v), flipGet);
  T.frToBr = moveTable(N_FRTOBR, (st, v) => frToBrSet(st, v), frToBrGet);
  T.urfToDlf = moveTable(N_P2, (st, v) => subsetSet(st.cp, v, CORNERS_A, true), urfToDlfGet);
  T.urToDf = moveTable(N_P2, (st, v) => subsetSet(st.ep, v, EDGES_A, true), urToDfGet);
  T.urToUl = moveTable(N_P3, (st, v) => subsetSet(st.ep, v, EDGES_B1, true), urToUlGet);
  T.ubToDf = moveTable(N_P3, (st, v) => subsetSet(st.ep, v, EDGES_B2, true), ubToDfGet);
  // slice position / slice permutation transitions derived from the FRtoBR table
  T.slicePos = new Int32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) for (let m = 0; m < 18; m++) T.slicePos[s * 18 + m] = (T.frToBr[(s * 24) * 18 + m] / 24) | 0;
  T.slicePerm = new Int32Array(24 * 18);
  for (let p = 0; p < 24; p++) for (let m = 0; m < 18; m++) T.slicePerm[p * 18 + m] = T.frToBr[(SLICE_SOLVED * 24 + p) * 18 + m] % 24;
  // merge URtoUL + UBtoDF -> URtoDF (valid on phase-2 states, where both coords < 336)
  T.merge = new Int32Array(336 * 336);
  const a = IDENTITY(), b = IDENTITY();
  for (let x = 0; x < 336; x++) for (let y = 0; y < 336; y++) {
    subsetSet(a.ep, x, EDGES_B1, false);
    subsetSet(b.ep, y, EDGES_B2, false);
    let bad = false;
    for (let i = 0; i < 12; i++) {
      if (a.ep[i] !== -1 && b.ep[i] !== -1) { bad = true; break; }
      if (a.ep[i] === -1) a.ep[i] = b.ep[i];
    }
    T.merge[x * 336 + y] = bad ? -1 : urToDfGet(a);
  }
  const all = Array.from({ length: 18 }, (_, m) => m);
  T.pruneTwistSlice = bfs(N_TWIST * N_SLICE, SLICE_SOLVED, all, (idx, m) => {
    const t = (idx / N_SLICE) | 0, s = idx % N_SLICE;
    return T.twist[t * 18 + m] * N_SLICE + T.slicePos[s * 18 + m];
  });
  T.pruneFlipSlice = bfs(N_FLIP * N_SLICE, SLICE_SOLVED, all, (idx, m) => {
    const f = (idx / N_SLICE) | 0, s = idx % N_SLICE;
    return T.flip[f * 18 + m] * N_SLICE + T.slicePos[s * 18 + m];
  });
  T.pruneTwistFlip = (() => { // specialized BFS over (twist, flip), root (0,0)
    const size = N_TWIST * N_FLIP;
    const dist = new Uint8Array(size).fill(255);
    const queue = new Int32Array(size);
    let head = 0, tail = 0;
    dist[0] = 0; queue[tail++] = 0;
    const twT = T.twist, flT = T.flip;
    while (head < tail) {
      const idx = queue[head++];
      const t = (idx / N_FLIP) | 0, f = idx - t * N_FLIP;
      const d = dist[idx] + 1;
      const to = t * 18, fo = f * 18;
      for (let m = 0; m < 18; m++) {
        const j = twT[to + m] * N_FLIP + flT[fo + m];
        if (dist[j] === 255) { dist[j] = d; queue[tail++] = j; }
      }
    }
    return dist;
  })();
  T.pruneCorners = bfs(N_P2 * 24 * 2, 0, MOVES2, (idx, m) => {
    const par = idx % 2, sp = ((idx / 2) | 0) % 24, c = (idx / 48) | 0;
    return (T.urfToDlf[c * 18 + m] * 24 + T.slicePerm[sp * 18 + m]) * 2 + PARITY_MOVE[par][m];
  });
  T.pruneEdges = bfs(N_P2 * 24 * 2, 0, MOVES2, (idx, m) => {
    const par = idx % 2, sp = ((idx / 2) | 0) % 24, c = (idx / 48) | 0;
    return (T.urToDf[c * 18 + m] * 24 + T.slicePerm[sp * 18 + m]) * 2 + PARITY_MOVE[par][m];
  });
  T.ready = true;
}

// ============================================================ the search
const NEXT1 = [], NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const okF = (f) => last === 6 || (f !== last && f !== last - 3);
  NEXT1.push(Int8Array.from(Array.from({ length: 18 }, (_, m) => m).filter((m) => okF((m / 3) | 0))));
  NEXT2.push(Int8Array.from(MOVES2.filter((m) => okF((m / 3) | 0))));
}

const dist1 = (flip, twist, slicePos) => Math.max(T.pruneFlipSlice[flip * N_SLICE + slicePos], T.pruneTwistSlice[twist * N_SLICE + slicePos], T.pruneTwistFlip[twist * N_FLIP + flip]);
const dist2 = (urToDf, urfToDlf, frToBr, parity) => {
  const sp = frToBr % 24;
  return Math.max(T.pruneEdges[(urToDf * 24 + sp) * 2 + parity], T.pruneCorners[(urfToDlf * 24 + sp) * 2 + parity]);
};

// One search attempt on one cube state. `best` ({len, moves}) is shared across
// attempts and only improves. Budget is in search nodes (deterministic).
function solveAttempt(st, budget, best, firstOnly) {
  const flip0 = flipGet(st), twist0 = twistGet(st), fr0 = frToBrGet(st);
  const urf0 = urfToDlfGet(st), ul0 = urToUlGet(st), ub0 = ubToDfGet(st), par0 = cornerParity(st);
  const path = new Int8Array(64);
  const pTF = T.pruneTwistFlip, pFS = T.pruneFlipSlice, pTS = T.pruneTwistSlice;
  let nodes = 0, stop = false;

  function phase2(depth, togo, urToDf, urfToDlf, frToBr, parity, last) {
    if (++nodes > budget) { stop = true; return false; }
    const sp = frToBr % 24;
    if (T.pruneEdges[(urToDf * 24 + sp) * 2 + parity] > togo ||
        T.pruneCorners[(urfToDlf * 24 + sp) * 2 + parity] > togo) return false;
    if (togo === 0) return true;
    const next = NEXT2[last];
    const a18 = urToDf * 18, b18 = urfToDlf * 18, c18 = frToBr * 18;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, T.urToDf[a18 + m], T.urfToDlf[b18 + m], T.frToBr[c18 + m], PARITY_MOVE[parity][m], (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }
  function startPhase2(d1) {
    let urf = urf0, fr = fr0, par = par0, ul = ul0, ub = ub0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urf = T.urfToDlf[urf * 18 + m];
      fr = T.frToBr[fr * 18 + m];
      par = PARITY_MOVE[par][m];
      ul = T.urToUl[ul * 18 + m];
      ub = T.ubToDf[ub * 18 + m];
    }
    const urToDf = T.merge[ul * 336 + ub];
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    for (let d2 = dist2(urToDf, urf, fr, par); d1 + d2 < best.len; d2++) {
      if (phase2(d1, d2, urToDf, urf, fr, par, last)) {
        best.moves = Array.from(path.subarray(0, d1 + d2));
        best.len = d1 + d2;
        if (firstOnly) stop = true;
        return;
      }
      if (stop) return;
    }
  }
  function phase1(depth, togo, flip, twist, frToBr, slicePos, last) {
    // node for (depth, state) was already counted by the caller
    if (togo === 0) {
      if (depth === 0 || !IN_MOVES2[path[depth - 1]]) startPhase2(depth);
      return;
    }
    const next = NEXT1[last];
    const f18 = flip * 18, t18 = twist * 18, s18 = frToBr * 18, sp18 = slicePos * 18;
    const tg = togo - 1;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      if (++nodes > budget) { stop = true; return; }
      const nf = T.flip[f18 + m], nt = T.twist[t18 + m], ns = T.frToBr[s18 + m], nsp = T.slicePos[sp18 + m];
      if (pTF[nt * N_FLIP + nf] > tg || pFS[nf * N_SLICE + nsp] > tg || pTS[nt * N_SLICE + nsp] > tg) continue;
      path[depth] = m;
      phase1(depth + 1, tg, nf, nt, ns, nsp, (m / 3) | 0);
      if (stop) return;
    }
  }
  const lb = dist1(flip0, twist0, (fr0 / 24) | 0);
  for (let d1 = lb; d1 < best.len && !stop; d1++) {
    if (++nodes > budget) { stop = true; break; }
    if (pTF[twist0 * N_FLIP + flip0] > d1 || pFS[flip0 * N_SLICE + ((fr0 / 24) | 0)] > d1 || pTS[twist0 * N_SLICE + ((fr0 / 24) | 0)] > d1) continue;
    phase1(0, d1, flip0, twist0, fr0, (fr0 / 24) | 0, 6);
  }
  return nodes;
}

// The cube state seen in a rotated frame: rotate the stickers in space, then rename
// every colour by the face map so the centres are standard again (the cubie model
// reads orientation against the U/D colour pair, so centres must be standard).
function rotateState(st, perm, fm) {
  const s = applyPermStr(toFacelets(st), perm);
  const renamed = s.split('').map((ch) => FACE_NAMES[fm[FACE_NAMES.indexOf(ch)]]).join('');
  return fromFacelets(renamed);
}

// The two axis-changing rotations: one tipping the U/D axis onto the F/B axis,
// one onto the R/L axis (yaw variants search identically, so one per axis).
const AXIS_ROTS = (() => {
  const out = [];
  const used = new Set([0]);
  for (const perm of ROTATIONS) {
    const fm = rotationFaceMap(perm);
    // face now at the U slot = original face f with fm[f] == 0
    let atU = 0;
    for (let f = 0; f < 6; f++) if (fm[f] === 0) atU = f;
    const axis = atU === 0 || atU === 3 ? 0 : atU === 2 || atU === 5 ? 1 : 2;
    if (!used.has(axis)) { used.add(axis); out.push({ perm, fm }); }
    if (out.length === 2) break;
  }
  return out;
})();

function solveCube(st, budgets, target, seed, pool) {
  if (st.cp.every((v, i) => v === i) && st.ep.every((v, i) => v === i) && st.co.every((v) => v === 0) && st.eo.every((v) => v === 0)) return { moves: [], used: 0 };
  const best = seed ? { len: seed.len, moves: seed.moves } : { len: 23, moves: null };
  const attempts = [];
  attempts.push({ st, budget: budgets[0], map: (s) => s });
  attempts.push({ st: inverseState(st), budget: budgets[1], map: (s) => s.slice().reverse().map(invertMove) });
  AXIS_ROTS.forEach(({ perm, fm }, i) => {
    const invFm = new Int8Array(6);
    for (let f = 0; f < 6; f++) invFm[fm[f]] = f;
    const rotSt = rotateState(st, perm, fm);
    const mapBack = (s) => s.map((m) => invFm[(m / 3) | 0] * 3 + (m % 3));
    attempts.push({ st: rotSt, budget: budgets[2 + i * 2], map: mapBack });
    attempts.push({ st: inverseState(rotSt), budget: budgets[3 + i * 2], map: (s) => mapBack(s.slice().reverse().map(invertMove)) });
  });
  let usedTotal = 0;
  for (const at of attempts) {
    if (best.len <= target) break;
    let b = at.budget;
    if (pool) { if (pool.left < 3000000) break; b = Math.min(b, pool.left); }
    const before = best.len;
    const used = solveAttempt(at.st, b, best, false);
    usedTotal += used;
    if (pool) pool.left -= used;
    // best.moves is written in the attempt's frame; map it back at once
    if (best.len < before && best.moves) best.moves = at.map(best.moves);
  }
  if (!best.moves) { // fallback: first-solution search with an unbounded node budget
    const b2 = { len: 23, moves: null };
    solveAttempt(st, Infinity, b2, true);
    return { moves: b2.moves ?? [], used: usedTotal };
  }
  return { moves: best.moves, used: usedTotal };
}

// ============================================================ entry point
// Two passes: pass 1 gives every cube a solid search; pass 2 spends a shared
// node pool deepening the cubes still above 17 moves (seeded with the pass-1
// incumbent), then any leftover pool sweeps cubes sitting at 17. All budgets
// are node counts only -- no clock, no randomness -- so runs are reproducible.
const P1 = [8000000, 6500000, 6500000, 6500000, 6500000, 6500000];
const P2 = [30000000, 26000000, 26000000, 26000000, 26000000, 26000000];
const G2 = 610000000;
const I = '/input';
const O = '/output';
initTables();
const ids = readdirSync(I).sort();
const states = new Map(), results = new Map();
for (const id of ids) {
  const st = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (st === null) throw new Error(`${id}/cube.txt names no cube`);
  states.set(id, st);
  results.set(id, solveCube(st, P1, 15, null, null).moves);
}
const pool = { left: G2 };
for (const id of ids) {
  const cur = results.get(id);
  if (cur.length > 17 && pool.left >= 3000000) {
    results.set(id, solveCube(states.get(id), P2, 16, { len: cur.length, moves: cur }, pool, null).moves);
  }
}
for (const id of ids) {
  const cur = results.get(id);
  if (cur.length === 17 && pool.left >= 3000000) {
    results.set(id, solveCube(states.get(id), P2, 16, { len: cur.length, moves: cur }, pool, null).moves);
  }
}
for (const id of ids) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), results.get(id).map(MOVE_NAME).join(' ') + '\n');
}
