import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// PROTOTYPE v7 (self-contained, optimized): scratch buffers + retuned decimation/finisher.

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

// ---------- scratch buffers (max line 80, max blocks 40) ----------
const SCR = {
  emptyBefore: new Int32Array(81), filledBefore: new Int32Array(81),
  fwd: new Uint8Array(41 * 81), bwd: new Uint8Array(41 * 82),
  canEmpty: new Uint8Array(80), fillMark: new Int32Array(81),
  w1: new Float64Array(80), w0: new Float64Array(80),
  A: new Float64Array(81 * 82), B: new Float64Array(81 * 82),
};

function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = SCR;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === 2 ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  // scratch fwd/bwd are reused: zero the ranges the DP reads but does not write
  // (fwd[j*W1+0] for j>=1, bwd[j*W2+L] for j<k) — stale 1s would admit phantom arrangements.
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(lineClue(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  return true;
}

function propagate(p, grid, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === 0) unknown++; }
      if (unknown === 0) continue;
      work++;
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === 0) unknown++; }
      if (unknown === 0) continue;
      work++;
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function layout(clue) {
  const k = clue.length;
  const gap = new Array(k + 1);
  const runOff = new Array(k);
  let off = 0;
  for (let j = 0; j < k; j++) { gap[j] = off; runOff[j] = off; off += 1 + clue[j]; }
  gap[k] = off;
  return { S: off + 1, gap, runOff, k };
}
const sig = (x) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
const clampMsg = (x) => Math.max(-25, Math.min(25, x));

function lineMarginals(clue, mIn, fixed) {
  const L = mIn.length, k = clue.length;
  if (k === 0) {
    for (let i = 0; i < L; i++) if (fixed[i] === 1) return null;
    return new Float64Array(L);
  }
  const { S, gap, runOff } = layout(clue);
  const { w1, w0, A, B } = SCR;
  for (let i = 0; i < L; i++) {
    if (fixed[i] === 1) { w1[i] = 1; w0[i] = 0; }
    else if (fixed[i] === 2) { w1[i] = 0; w0[i] = 1; }
    else { const pr = sig(mIn[i]); w1[i] = pr; w0[i] = 1 - pr; }
  }
  const N = (L + 1) * S;
  for (let i = 0; i < N; i++) { A[i] = 0; B[i] = 0; }
  A[gap[0]] = 1;
  for (let i = 0; i < L; i++) {
    const a0 = i * S, a1 = (i + 1) * S;
    const p1 = w1[i], p0 = w0[i];
    for (let j = 0; j <= k; j++) {
      const g = A[a0 + gap[j]];
      if (g !== 0) {
        A[a1 + gap[j]] += g * p0;
        if (j < k) A[a1 + runOff[j] + 1] += g * p1;
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let r = 1; r <= len; r++) {
        const v = A[a0 + runOff[j] + r];
        if (v === 0) continue;
        if (r < len) A[a1 + runOff[j] + r + 1] += v * p1;
        else A[a1 + gap[j + 1]] += v * p0;
      }
    }
  }
  B[L * S + gap[k]] = 1;
  B[L * S + runOff[k - 1] + clue[k - 1]] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const b0 = i * S, b1 = (i + 1) * S;
    const p1 = w1[i], p0 = w0[i];
    for (let j = 0; j <= k; j++) {
      let v = B[b1 + gap[j]] * p0;
      if (j < k) v += B[b1 + runOff[j] + 1] * p1;
      B[b0 + gap[j]] = v;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let r = 1; r <= len; r++) {
        B[b0 + runOff[j] + r] = r < len ? B[b1 + runOff[j] + r + 1] * p1 : B[b1 + gap[j + 1]] * p0;
      }
    }
  }
  const Z = A[L * S + gap[k]] + A[L * S + runOff[k - 1] + clue[k - 1]];
  if (!(Z > 0) || !isFinite(Z)) return null;
  const p1out = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const a0 = i * S, b1 = (i + 1) * S;
    const p1 = w1[i];
    let m1 = 0;
    for (let j = 0; j < k; j++) m1 += A[a0 + gap[j]] * B[b1 + runOff[j] + 1] * p1;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let r = 1; r < len; r++) m1 += A[a0 + runOff[j] + r] * B[b1 + runOff[j] + r + 1] * p1;
    }
    p1out[i] = Math.max(0, Math.min(1, m1 / Z));
  }
  return p1out;
}

function beliefs(p, fixed, sweeps = 30, damp = 0.5) {
  const { width: W, height: H, rows, cols } = p;
  const rMsg = new Float64Array(W * H);
  const cMsg = new Float64Array(W * H);
  const mIn = new Float64Array(Math.max(W, H));
  let done = 0;
  for (let s = 0; s < sweeps; s++) {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) mIn[x] = cMsg[y * W + x];
      const fx = new Int8Array(W);
      for (let x = 0; x < W; x++) fx[x] = fixed[y * W + x];
      const m = lineMarginals(rows[y], mIn, fx);
      if (m === null) return { contradiction: true };
      for (let x = 0; x < W; x++) {
        if (fixed[y * W + x] !== 0) continue;
        const nm = clampMsg(Math.log(Math.max(1e-9, m[x]) / Math.max(1e-9, 1 - m[x])) - cMsg[y * W + x]);
        const old = rMsg[y * W + x];
        rMsg[y * W + x] = damp * old + (1 - damp) * nm;
        maxDelta = Math.max(maxDelta, Math.abs(rMsg[y * W + x] - old));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) mIn[y] = rMsg[y * W + x];
      const fx = new Int8Array(H);
      for (let y = 0; y < H; y++) fx[y] = fixed[y * W + x];
      const m = lineMarginals(cols[x], mIn, fx);
      if (m === null) return { contradiction: true };
      for (let y = 0; y < H; y++) {
        if (fixed[y * W + x] !== 0) continue;
        const nm = clampMsg(Math.log(Math.max(1e-9, m[y]) / Math.max(1e-9, 1 - m[y])) - rMsg[y * W + x]);
        const old = cMsg[y * W + x];
        cMsg[y * W + x] = damp * old + (1 - damp) * nm;
        maxDelta = Math.max(maxDelta, Math.abs(cMsg[y * W + x] - old));
      }
    }
    done++;
    if (maxDelta < 1e-3) break;
  }
  return { rMsg, cMsg, sweeps: done };
}

function probe(p, grid, budget) {
  const { width: W, height: H } = p;
  let work = 0;
  let r = propagate(p, grid);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const trial = (cell, value) => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H); const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    const rr = propagate(p, g, dr, dc);
    return { grid: g, status: rr.status, work: rr.work };
  };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== 0) continue;
      const a = trial(cell, 1);
      work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(cell, 2);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && a.grid[i] !== 0 && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          const rr = propagate(p, grid);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function searchProbe(p, startGrid, budget) {
  let work = 0;
  let out = false;
  const settle = (grid) => {
    const r = probe(p, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid) => {
    if (out) return null;
    const status = settle(grid);
    if (out || status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = branchCell(p, grid);
    if (cell < 0) return null;
    for (const v of [1, 2]) {
      const g = grid.slice();
      g[cell] = v;
      const s = visit(g);
      if (s) return s;
      if (out) return null;
    }
    return null;
  };
  const sol = visit(startGrid.slice());
  return { solution: sol, work, complete: !out };
}


function plainDFS(p, startGrid, order, favored, budget) {
  const { width: W, height: H } = p;
  let work = 0, nodes = 0;
  const stack = [{ grid: startGrid.slice(), ptr: 0, stage: 0 }];
  while (stack.length) {
    const f = stack[stack.length - 1];
    if (f.stage >= 2) { stack.pop(); continue; }
    let cell = -1;
    while (f.ptr < order.length) {
      const c = order[f.ptr];
      if (f.grid[c] === 0) { cell = c; break; }
      f.ptr++;
    }
    if (cell === -1) { stack.pop(); continue; }
    const val = f.stage === 0 ? favored[cell] : 3 - favored[cell];
    f.stage++;
    nodes++;
    const g = f.grid.slice();
    g[cell] = val;
    const dr = new Uint8Array(H); const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    const rr = propagate(p, g, dr, dc);
    work += rr.work;
    if (work > budget) return { solution: null, work, nodes, complete: false };
    if (rr.status === 'solved') return { solution: g, work, nodes, complete: true };
    if (rr.status === 'stuck') stack.push({ grid: g, ptr: f.ptr, stage: 0 });
  }
  return { solution: null, work, nodes, complete: true };
}

function solveAttempt(p, opts = {}) {
  const { width: W, height: H } = p;
  const batchK0 = opts.batchK ?? 400;
  const thresh = opts.thresh ?? 0.999;
  const sweeps = opts.sweeps ?? 30;
  const finBudget = opts.finBudget ?? 40000;
  const finUnk = opts.finUnk ?? 600;
  const totalBudget = opts.totalBudget ?? 1200000;
  let work = 0;
  const grid = new Int8Array(W * H);
  let r = propagate(p, grid);
  work += r.work;
  if (r.status === 'solved') return { solved: true, grid, work };
  let batchK = batchK0;
  const snapshots = [];
  let rounds = 0;
  for (let round = 0; round < 8; round++) {
    if (work > totalBudget) break;
    rounds = round + 1;
    const b = beliefs(p, grid, sweeps);
    work += (b.sweeps ?? sweeps) * (W + H) * 2;
    if (b.contradiction) break;
    const cells = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== 0) continue;
      const bel = sig(b.rMsg[i] + b.cMsg[i]);
      if (Math.abs(bel - 0.5) >= thresh - 0.5) cells.push([i, Math.abs(bel - 0.5), bel]);
    }
    if (cells.length === 0) break;
    cells.sort((a, c) => (c[1] - a[1]) || (a[0] - c[0]));
    const batch = cells.slice(0, batchK);
    snapshots.push(grid.slice());
    let dbl = false;
    for (const [cell, , bel] of batch) {
      if (grid[cell] !== 0) continue;
      const want = bel >= 0.5 ? 1 : 2;
      const tryV = (v) => {
        const g = grid.slice(); g[cell] = v;
        const dr = new Uint8Array(H); const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
        const rr = propagate(p, g, dr, dc);
        work += rr.work;
        return { g, status: rr.status };
      };
      const a = tryV(want);
      if (a.status === 'solved') return { solved: true, grid: a.g, work, rounds };
      if (a.status === 'stuck') { grid.set(a.g); continue; }
      const bb = tryV(3 - want);
      if (bb.status === 'solved') return { solved: true, grid: bb.g, work, rounds };
      if (bb.status === 'stuck') { grid.set(bb.g); continue; }
      dbl = true; break;
    }
    if (dbl) { grid.set(snapshots.pop()); break; }
    let unk = 0;
    for (let i = 0; i < W * H; i++) if (grid[i] === 0) unk++;
    if (unk === 0) return { solved: verify(p, grid), grid, work, rounds };
    if (unk <= finUnk) {
      // cheap intermediate finisher: plain DFS with BP ordering
      const cells2 = [];
      for (let i = 0; i < W * H; i++) {
        if (grid[i] !== 0) continue;
        const bel = sig(b.rMsg[i] + b.cMsg[i]);
        cells2.push([i, Math.abs(bel - 0.5), bel]);
      }
      cells2.sort((a, c) => (c[1] - a[1]) || (a[0] - c[0]));
      const order2 = cells2.map((c) => c[0]);
      const favored2 = new Int8Array(W * H);
      for (const [i, , bel] of cells2) favored2[i] = bel >= 0.5 ? 1 : 2;
      const d = plainDFS(p, grid, order2, favored2, Math.min(20000, totalBudget - work));
      work += d.work;
      if (d.solution) return { solved: true, grid: d.solution, work, rounds, finisher: 'plain' };
      if (d.complete) {
        grid.set(snapshots.pop());
        batchK = Math.floor(batchK / 2);
        if (batchK < 25) break;
        continue;
      }
    }
  }
  // final finishers: probe-small (catches probing-friendly residuals), then plain-big,
  // then probing with the remainder. A finisher that exhausts proves unsat.
  const fin0 = searchProbe(p, grid, Math.min(60000, Math.max(0, totalBudget - work)));
  work += fin0.work;
  if (fin0.solution) return { solved: true, grid: fin0.solution, work, rounds, finisher: 'probe-small' };
  if (fin0.complete) return { solved: false, grid, work, rounds, note: 'proven-unsat' };
  const b2 = beliefs(p, grid, sweeps);
  work += (b2.sweeps ?? sweeps) * (W + H) * 2;
  if (!b2.contradiction) {
    const cells3 = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== 0) continue;
      const bel = sig(b2.rMsg[i] + b2.cMsg[i]);
      cells3.push([i, Math.abs(bel - 0.5), bel]);
    }
    cells3.sort((a, c) => (c[1] - a[1]) || (a[0] - c[0]));
    const order3 = cells3.map((c) => c[0]);
    const favored3 = new Int8Array(W * H);
    for (const [i, , bel] of cells3) favored3[i] = bel >= 0.5 ? 1 : 2;
    const d2 = plainDFS(p, grid, order3, favored3, Math.min(300000, Math.max(0, totalBudget - work)));
    work += d2.work;
    if (d2.solution) return { solved: true, grid: d2.solution, work, rounds, finisher: 'plain-final' };
    if (d2.complete) return { solved: false, grid, work, rounds, note: 'proven-unsat' };
  }
  const fin = searchProbe(p, grid, Math.max(0, totalBudget - work));
  work += fin.work;
  if (fin.solution) return { solved: true, grid: fin.solution, work, rounds, finisher: 'probe-final' };
  return { solved: false, grid, work, rounds, note: fin.complete ? 'proven-unsat' : 'budget-out' };
}

// Portfolio: retry with smaller batches / stricter threshold when an attempt proves unsat.
// Attempt budgets are fractions of the puzzle's work budget.
function solvePuzzle(p, opts = {}) {
  const B = opts.budget ?? 600000;
  const attempts = [
    { batchK: 600, thresh: 0.999, budget: Math.floor(B * 0.45) },
    { batchK: 100, thresh: 0.99999, budget: Math.floor(B * 0.4) },
    { batchK: 200, thresh: 0.9999, budget: Math.floor(B * 0.15) },
  ];
  let work = 0, last = null, n = 0;
  for (const a of attempts) {
    const r = solveAttempt(p, { ...opts, totalBudget: a.budget, batchK: a.batchK, thresh: a.thresh });
    work += r.work; n++;
    if (r.solved) return { ...r, work, attempts: n };
    last = r;
    if (r.note !== 'proven-unsat') break;
  }
  return { ...last, solved: false, work, attempts: n };
}


const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_BUDGET = 900000;
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, p, cells: p.width * p.height };
}).sort((a, b) => a.cells - b.cells);
let remaining = GLOBAL_BUDGET;
for (let k = 0; k < puzzles.length; k++) {
  const { id, p, cells } = puzzles[k];
  const left = puzzles.length - k - 1;
  const reserve = 12000 * left;
  const cap = 40000 + cells * 90;
  const budget = Math.min(cap, Math.max(8000, remaining - reserve));
  const r = solvePuzzle(p, { budget });
  remaining -= r.work;
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let line = '';
    for (let x = 0; x < p.width; x++) line += r.grid[y * p.width + x] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
