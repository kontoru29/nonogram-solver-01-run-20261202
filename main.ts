// Nonogram solver: exact line solving, belief propagation, one decimation
// round at the root, then probing depth-first search. Deterministic: work
// budgets only, no clock, no randomness.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const NEG = -1e6;
const lse = (a, b) => {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
};
let work = 0;

function readPuz(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

function lineOk(line, clue) {
  let k = 0, run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === F) run++;
    else if (run > 0) {
      if (k >= clue.length || clue[k] !== run) return false;
      k++; run = 0;
    }
  }
  if (run > 0) {
    if (k >= clue.length || clue[k] !== run) return false;
    k++;
  }
  return k === clue.length;
}

function solveLn(line, clue, out) {
  const L = line.length, k = clue.length;
  const eB = new Int32Array(L + 1), fB = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (line[i] === E ? 1 : 0);
    fB[i + 1] = fB[i] + (line[i] === F ? 1 : 0);
  }
  const noE = (a, b) => eB[b] - eB[a] === 0;
  const noF = (a, b) => fB[b] - fB[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canE = new Uint8Array(L);
  const mark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function prop(p, grid, budget, dR = null, dC = null) {
  const { width: W, height: H, rows, cols } = p;
  const rD = dR ?? new Uint8Array(H).fill(1);
  const cD = dC ?? new Uint8Array(W).fill(1);
  const rB = new Int8Array(W), rO = new Int8Array(W);
  const cB = new Int8Array(H), cO = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rB[x] = grid[y * W + x]; if (rB[x] === U) unk++; }
      if (unk === 0) {
        if (!lineOk(rB, rows[y])) return 'contradiction';
        continue;
      }
      if (++work > budget) return 'stuck';
      if (!solveLn(rB, rows[y], rO)) return 'contradiction';
      for (let x = 0; x < W; x++) if (rO[x] !== rB[x]) { grid[y * W + x] = rO[x]; cD[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cB[y] = grid[y * W + x]; if (cB[y] === U) unk++; }
      if (unk === 0) {
        if (!lineOk(cB, cols[x])) return 'contradiction';
        continue;
      }
      if (++work > budget) return 'stuck';
      if (!solveLn(cB, cols[x], cO)) return 'contradiction';
      for (let y = 0; y < H; y++) if (cO[y] !== cB[y]) { grid[y * W + x] = cO[y]; rD[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  for (let y = 0; y < H; y++) if (!lineOk(grid.subarray(y * W, (y + 1) * W), rows[y])) return false;
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!lineOk(col, cols[x])) return false;
  }
  return true;
}

function trial(p, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dR = new Uint8Array(H), dC = new Uint8Array(W);
  dR[(cell / W) | 0] = 1;
  dC[cell % W] = 1;
  return { grid: g, status: prop(p, g, budget, dR, dC) };
}

function probe(p, grid, budget) {
  let r = prop(p, grid, budget);
  if (r !== 'stuck' || work > budget) return r;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const a = trial(p, grid, cell, F, budget);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (work > budget) return 'stuck';
      const b = trial(p, grid, cell, E, budget);
      if (work > budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          r = prop(p, grid, budget);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

function branch(p, grid) {
  const { width: W, height: H } = p;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function lineFac(clue, a, line, b, F, B, pF, pE, L) {
  const k = clue.length;
  const lf = pF, le = pE;
  for (let i = 0; i < L; i++) {
    lf[i] = line[i] === E ? NEG : line[i] === F ? 0 : a[i];
    le[i] = line[i] === F ? NEG : 0;
  }
  const sF = new Float64Array(L + 1), sE = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { sF[i + 1] = sF[i] + lf[i]; sE[i + 1] = sE[i] + le[i]; }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) F[i] = sE[i] > NEG / 2 ? sE[i] : NEG;
  for (let j = 1; j <= k; j++) F[j * W1] = NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = F[j * W1 + i - 1] === NEG ? NEG : F[j * W1 + i - 1] + le[i - 1];
      const s = i - len;
      if (s >= 0) {
        let t = NEG;
        if (j === 1 && s === 0) t = sF[i] - sF[s];
        else if (s >= 1) {
          const pre = F[(j - 1) * W1 + s - 1];
          if (pre !== NEG && le[s - 1] !== NEG) t = pre + le[s - 1] + (sF[i] - sF[s]);
        }
        v = lse(v, t);
      }
      F[j * W1 + i] = v;
    }
  }
  if (F[k * W1 + L] === NEG) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) B[k * W2 + i] = sE[L] - sE[i] > NEG / 2 ? sE[L] - sE[i] : NEG;
  for (let j = 0; j < k; j++) B[j * W2 + L] = NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = B[j * W2 + i + 1] === NEG ? NEG : B[j * W2 + i + 1] + le[i];
      const e = i + len;
      if (e <= L) {
        let t = NEG;
        const fill = sF[e] - sF[i];
        if (fill > NEG / 2) {
          if (j === k - 1 && e === L) t = fill;
          else if (e < L && le[e] !== NEG) {
            const suf = B[(j + 1) * W2 + e + 1];
            if (suf !== NEG) t = fill + le[e] + suf;
          }
        }
        v = lse(v, t);
      }
      B[j * W2 + i] = v;
    }
  }
  const Tj = new Float64Array(L), Ua = new Float64Array(L);
  const lpF = new Float64Array(L).fill(NEG);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    let C = NEG;
    for (let e = len - 1; e < L; e++) {
      const s = e - len + 1;
      let pre;
      if (j === 0) pre = sE[s];
      else pre = s >= 1 && F[j * W1 + s - 1] !== NEG && le[s - 1] !== NEG ? F[j * W1 + s - 1] + le[s - 1] : NEG;
      if (pre === NEG) { Tj[e] = NEG; continue; }
      const fill = sF[e + 1] - sF[s];
      if (fill <= NEG / 2) { Tj[e] = NEG; continue; }
      let suf;
      if (e + 1 === L) suf = j + 1 === k ? 0 : NEG;
      else suf = le[e + 1] !== NEG && B[(j + 1) * W2 + e + 2] !== NEG ? le[e + 1] + B[(j + 1) * W2 + e + 2] : NEG;
      if (suf === NEG) { Tj[e] = NEG; continue; }
      Tj[e] = pre + fill + suf;
      if (Tj[e] > C) C = Tj[e];
    }
    if (C === NEG) continue;
    for (let e = len - 1; e < L; e++) Ua[e] = Tj[e] === NEG ? 0 : Math.exp(Tj[e] - C);
    let win = len - 1 < L ? Ua[len - 1] : 0;
    for (let i = 0; i < L; i++) {
      if (win > 0) lpF[i] = lse(lpF[i], C + Math.log(win));
      if (i >= len - 1) win -= Ua[i];
      if (i + len < L) win += Ua[i + len];
    }
  }
  for (let i = 0; i < L; i++) {
    let lpE = NEG;
    for (let j = 0; j <= k; j++) {
      const f = F[j * W1 + i], bb = B[j * W2 + i + 1];
      if (f !== NEG && bb !== NEG && le[i] !== NEG) lpE = lse(lpE, f + le[i] + bb);
    }
    let out = (lpF[i] - lpE) - a[i];
    if (out > 30) out = 30;
    if (out < -30) out = -30;
    b[i] = out;
  }
  return true;
}

function runBP(p, grid, maxIter) {
  const { width: W, height: H, rows, cols } = p;
  const rM = new Float64Array(W * H), cM = new Float64Array(W * H);
  const a = new Float64Array(Math.max(W, H)), b = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  const maxK = Math.max(...rows.map((r) => r.length), ...cols.map((c) => c.length));
  const F = new Float64Array((maxK + 1) * (Math.max(W, H) + 1));
  const B = new Float64Array((maxK + 1) * (Math.max(W, H) + 2));
  const pF = new Float64Array(Math.max(W, H)), pE = new Float64Array(Math.max(W, H));
  for (let it = 0; it < maxIter; it++) {
    let d = 0;
    for (let y = 0; y < H; y++) {
      let unk = false;
      for (let x = 0; x < W; x++) { a[x] = cM[y * W + x]; line[x] = grid[y * W + x]; if (line[x] === U) unk = true; }
      if (!unk) continue;
      if (!lineFac(rows[y], a, line, b, F, B, pF, pE, W)) return null;
      for (let x = 0; x < W; x++) {
        const nv = 0.5 * rM[y * W + x] + 0.5 * b[x];
        if (Math.abs(nv - rM[y * W + x]) > d) d = Math.abs(nv - rM[y * W + x]);
        rM[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = false;
      for (let y = 0; y < H; y++) { a[y] = rM[y * W + x]; line[y] = grid[y * W + x]; if (line[y] === U) unk = true; }
      if (!unk) continue;
      if (!lineFac(cols[x], a, line, b, F, B, pF, pE, H)) return null;
      for (let y = 0; y < H; y++) {
        const nv = 0.5 * cM[y * W + x] + 0.5 * b[y];
        if (Math.abs(nv - cM[y * W + x]) > d) d = Math.abs(nv - cM[y * W + x]);
        cM[y * W + x] = nv;
      }
    }
    work += W + H;
    if (d < 0.01) break;
  }
  const marg = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) marg[i] = grid[i] === F ? 30 : grid[i] === E ? -30 : rM[i] + cM[i];
  return marg;
}

function solve(p, budget) {
  let out = false;
  let best = null, bestU = Infinity;
  const root = new Int8Array(p.width * p.height);
  let st = prop(p, root, budget);
  if (st === 'solved') return root;
  if (st !== 'stuck') return root;
  {
    const pre = root.slice();
    const marg = runBP(p, root, 60);
    if (marg !== null && work <= budget) {
      let kept = false;
      for (const th of [7, 12, 20]) {
        root.set(pre);
        let dec = 0;
        for (let i = 0; i < root.length; i++) {
          if (root[i] !== U) continue;
          if (marg[i] > th) { root[i] = F; dec++; }
          else if (marg[i] < -th) { root[i] = E; dec++; }
        }
        if (dec === 0) { kept = true; break; }
        st = prop(p, root, budget);
        if (st === 'solved') return root;
        if (st === 'contradiction' || work > budget) continue;
        const ps = probe(p, root, budget);
        if (ps === 'solved') return root;
        if (ps === 'contradiction' || work > budget) continue;
        kept = true;
        break;
      }
      if (!kept) {
        root.set(pre);
        prop(p, root, budget);
      }
    }
  }
  const visit = (grid) => {
    if (out) return null;
    const g = grid.slice();
    const s = probe(p, g, budget);
    if (out || s === 'contradiction') return null;
    if (s === 'solved') return g;
    let unk = 0;
    for (const c of g) if (c === U) unk++;
    if (unk < bestU) { bestU = unk; best = g.slice(); }
    if (work > budget) { out = true; return null; }
    const cell = branch(p, g);
    for (const v of [F, E]) {
      const h = g.slice();
      h[cell] = v;
      const r = visit(h);
      if (r) return r;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(root);
  if (sol) return sol;
  if (best) return best;
  return root;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const TOTAL = 450000;
for (const id of readdirSync(I).sort()) {
  const p = readPuz(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = Math.min(TOTAL, work + 120000);
  const grid = solve(p, budget);
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === F ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
