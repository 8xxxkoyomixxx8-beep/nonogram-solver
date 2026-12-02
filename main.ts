// Nonogram solver, two deterministic engines:
//  1. DP line deduction + backtracking search with diversified restarts
//     under a deterministic node budget (exact; solves the small puzzles).
//  2. Belief-propagation decimation for the large random puzzles, where
//     line propagation alone fixes almost nothing: weighted counting DP
//     over the line automata gives per-cell marginals; the most confident
//     cells are fixed in batches (bisected on contradiction, a lone
//     culprit flipped), BP is re-run, and this repeats to a full grid.
// Runs as `node /bot/main.ts` on Node 22. Node built-ins only.
// Cell encoding: 0 = unknown, 1 = filled ('#'), 2 = empty ('.').
// Deterministic: no clock, no randomness, no environment reads. All
// budgets are work counters (search nodes / BP iterations), never time.

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

// ---------- Line automaton ----------
// For a line with clues c[0..k-1] we build a small automaton whose states
// describe progress through the clues after consuming some cells:
//   S0_b : between blocks, next block to place is b (previous cell empty
//          or start of line). b ranges 0..k.
//   S2_b : block b-1 has just finished (previous cell filled), so the next
//          cell must be empty. b ranges 1..k.
//   S1_{b,t} : inside block b, t cells of it placed so far (1 <= t < c[b]).
// Accepting states after the whole line: S0_k and S2_k.
function buildLine(len, clues) {
  const k = clues.length;
  const s0 = new Int32Array(k + 1);
  const s2 = new Int32Array(k + 1).fill(-1);
  const s1 = []; // per block: state ids indexed by t (1..c-1)
  let next = 0;
  for (let b = 0; b <= k; b++) s0[b] = next++;
  for (let b = 1; b <= k; b++) s2[b] = next++;
  for (let b = 0; b < k; b++) {
    const arr = new Int32Array(Math.max(clues[b], 1)).fill(-1);
    for (let t = 1; t < clues[b]; t++) arr[t] = next++;
    s1.push(arr);
  }
  const S = next;
  const transEmpty = new Int32Array(S).fill(-1);
  const transFilled = new Int32Array(S).fill(-1);
  for (let b = 0; b <= k; b++) {
    const s = s0[b];
    transEmpty[s] = s0[b]; // stay between blocks on an empty cell
    if (b < k) {
      transFilled[s] = clues[b] === 1 ? s2[b + 1] : s1[b][1];
    }
  }
  for (let b = 1; b <= k; b++) {
    transEmpty[s2[b]] = s0[b]; // mandatory gap consumed
  }
  for (let b = 0; b < k; b++) {
    for (let t = 1; t < clues[b]; t++) {
      const s = s1[b][t];
      transFilled[s] = t + 1 === clues[b] ? s2[b + 1] : s1[b][t + 1];
    }
  }
  const accept = new Uint8Array(S);
  accept[s0[k]] = 1;
  if (k >= 1) accept[s2[k]] = 1;
  return {
    len,
    clues,
    S,
    start: s0[0],
    transEmpty,
    transFilled,
    accept,
    fwd: new Uint8Array((len + 1) * S),
    bwd: new Uint8Array((len + 1) * S),
    cells: new Int8Array(len),
  };
}

// Run DP deduction on one line read from `grid` at (base, step).
// Mutates `grid` for forced cells. Writes changed grid positions into
// `changedOut` (from index 0). Returns -1 on contradiction, otherwise the
// number of changed cells (>= 0).
function deduceLine(line, grid, base, step, changedOut) {
  const n = line.len;
  const S = line.S;
  const cells = line.cells;
  let unknowns = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[base + i * step];
    cells[i] = v;
    if (v === 0) unknowns++;
  }
  const fwd = line.fwd;
  const bwd = line.bwd;
  fwd.fill(0);
  const tE = line.transEmpty;
  const tF = line.transFilled;

  // Forward reachable states.
  fwd[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const curOff = i * S;
    const nxtOff = (i + 1) * S;
    const v = cells[i];
    const allowE = v === 0 || v === 2;
    const allowF = v === 0 || v === 1;
    let anyNext = false;
    for (let s = 0; s < S; s++) {
      if (fwd[curOff + s] === 0) continue;
      if (allowE) {
        const t = tE[s];
        if (t >= 0) { fwd[nxtOff + t] = 1; anyNext = true; }
      }
      if (allowF) {
        const t = tF[s];
        if (t >= 0) { fwd[nxtOff + t] = 1; anyNext = true; }
      }
    }
    if (!anyNext) return -1;
  }
  // Must be able to finish in an accepting state.
  {
    const off = n * S;
    let ok = false;
    for (let s = 0; s < S; s++) {
      if (fwd[off + s] === 1 && line.accept[s] === 1) { ok = true; break; }
    }
    if (!ok) return -1;
  }
  if (unknowns === 0) return 0; // fully known and consistent

  // Backward completable states.
  bwd.fill(0);
  {
    const off = n * S;
    for (let s = 0; s < S; s++) bwd[off + s] = line.accept[s];
  }
  for (let i = n - 1; i >= 0; i--) {
    const curOff = i * S;
    const nxtOff = (i + 1) * S;
    const v = cells[i];
    const allowE = v === 0 || v === 2;
    const allowF = v === 0 || v === 1;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (allowE) {
        const t = tE[s];
        if (t >= 0 && bwd[nxtOff + t] === 1) ok = 1;
      }
      if (ok === 0 && allowF) {
        const t = tF[s];
        if (t >= 0 && bwd[nxtOff + t] === 1) ok = 1;
      }
      bwd[curOff + s] = ok;
    }
  }
  // Per-cell possibilities.
  let nChanged = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    const curOff = i * S;
    const nxtOff = (i + 1) * S;
    let canE = false;
    let canF = false;
    for (let s = 0; s < S; s++) {
      if (fwd[curOff + s] === 0 || bwd[curOff + s] === 0) continue;
      if (!canE) {
        const t = tE[s];
        if (t >= 0 && bwd[nxtOff + t] === 1) canE = true;
      }
      if (!canF) {
        const t = tF[s];
        if (t >= 0 && bwd[nxtOff + t] === 1) canF = true;
      }
      if (canE && canF) break;
    }
    if (!canE && !canF) return -1;
    if (canE !== canF) {
      const pos = base + i * step;
      grid[pos] = canF ? 1 : 2;
      changedOut[nChanged] = pos;
      nChanged++;
    }
  }
  return nChanged;
}

// ---------- Puzzle ----------

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const head = lines[0].trim().split(/\s+/).map(Number);
  const W = head[0];
  const H = head[1];
  const parseClue = (s) => {
    const t = s.trim();
    if (t === "0") return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function hash2(a, b) {
  let x = (a * 2654435761) ^ (b * 40503 + 12345);
  x ^= x >>> 13;
  x = Math.imul(x, 0x5bd1e995);
  x ^= x >>> 15;
  return x >>> 0;
}

// Solve one puzzle with the given restart attempts (each {seed, cap}).
// `allowance` caps the total search nodes spent across the attempts.
// Returns { grid, nodes, solved }.
function solvePuzzle(puzzle, attempts, allowance) {
  const { W, H } = puzzle;
  const rowLines = puzzle.rowClues.map((c) => buildLine(W, c));
  const colLines = puzzle.colClues.map((c) => buildLine(H, c));
  const total = W * H;
  let nodesUsed = 0;
  let attemptSeed = 0;
  let attemptCap = Infinity;

  const changedBuf = new Int32Array(Math.max(W, H) + 2);
  const rowInQ = new Uint8Array(H);
  const colInQ = new Uint8Array(W);

  // Propagate to fixpoint. Seed queues restrict the work to affected lines.
  function propagate(grid, seedRows, seedCols) {
    const rowQueue = [];
    const colQueue = [];
    let rh = 0, ch = 0;
    rowInQ.fill(0);
    colInQ.fill(0);
    for (const r of seedRows) {
      if (!rowInQ[r]) { rowInQ[r] = 1; rowQueue.push(r); }
    }
    for (const c of seedCols) {
      if (!colInQ[c]) { colInQ[c] = 1; colQueue.push(c); }
    }
    while (rh < rowQueue.length || ch < colQueue.length) {
      while (rh < rowQueue.length) {
        const r = rowQueue[rh++];
        rowInQ[r] = 0;
        const nCh = deduceLine(rowLines[r], grid, r * W, 1, changedBuf);
        if (nCh < 0) return false;
        for (let i = 0; i < nCh; i++) {
          const c = changedBuf[i] % W;
          if (!colInQ[c]) { colInQ[c] = 1; colQueue.push(c); }
        }
      }
      while (ch < colQueue.length) {
        const c = colQueue[ch++];
        colInQ[c] = 0;
        const nCh = deduceLine(colLines[c], grid, c, W, changedBuf);
        if (nCh < 0) return false;
        for (let i = 0; i < nCh; i++) {
          const r = (changedBuf[i] / W) | 0;
          if (!rowInQ[r]) { rowInQ[r] = 1; rowQueue.push(r); }
        }
      }
    }
    return true;
  }

  const allRows = [];
  for (let r = 0; r < H; r++) allRows.push(r);
  const allCols = [];
  for (let c = 0; c < W; c++) allCols.push(c);

  // Choose a branch cell. Attempt 0: first unknown of the line (rows
  // first) with the fewest unknowns. Later attempts diversify the choice
  // deterministically among near-best lines and positions in the line.
  function chooseCell(grid) {
    if (attemptSeed === 0) {
      let bestCount = Infinity;
      let bestPos = -1;
      for (let r = 0; r < H; r++) {
        let cnt = 0;
        let first = -1;
        const base = r * W;
        for (let c = 0; c < W; c++) {
          if (grid[base + c] === 0) { cnt++; if (first < 0) first = base + c; }
        }
        if (cnt > 0 && cnt < bestCount) { bestCount = cnt; bestPos = first; }
      }
      for (let c = 0; c < W; c++) {
        let cnt = 0;
        let first = -1;
        for (let r = 0; r < H; r++) {
          const p = r * W + c;
          if (grid[p] === 0) { cnt++; if (first < 0) first = p; }
        }
        if (cnt > 0 && cnt < bestCount) { bestCount = cnt; bestPos = first; }
      }
      return bestPos;
    }
    let bestCount = Infinity;
    const lineCounts = new Int32Array(H);
    const colCounts = new Int32Array(W);
    for (let r = 0; r < H; r++) {
      let cnt = 0;
      const base = r * W;
      for (let c = 0; c < W; c++) if (grid[base + c] === 0) cnt++;
      lineCounts[r] = cnt;
      if (cnt > 0 && cnt < bestCount) bestCount = cnt;
    }
    for (let c = 0; c < W; c++) {
      let cnt = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === 0) cnt++;
      colCounts[c] = cnt;
      if (cnt > 0 && cnt < bestCount) bestCount = cnt;
    }
    if (bestCount === Infinity) return -1;
    let pickLine = -1;
    let pickIsRow = true;
    let pickScore = Infinity;
    for (let r = 0; r < H; r++) {
      if (lineCounts[r] > 0 && lineCounts[r] <= bestCount + 2) {
        const sc = hash2(attemptSeed + 1, r * 2);
        if (sc < pickScore) { pickScore = sc; pickLine = r; pickIsRow = true; }
      }
    }
    for (let c = 0; c < W; c++) {
      if (colCounts[c] > 0 && colCounts[c] <= bestCount + 2) {
        const sc = hash2(attemptSeed + 1, c * 2 + 1);
        if (sc < pickScore) { pickScore = sc; pickLine = c; pickIsRow = false; }
      }
    }
    const un = [];
    if (pickIsRow) {
      const base = pickLine * W;
      for (let c = 0; c < W; c++) if (grid[base + c] === 0) un.push(base + c);
    } else {
      for (let r = 0; r < H; r++) {
        const p = r * W + pickLine;
        if (grid[p] === 0) un.push(p);
      }
    }
    return un[hash2(attemptSeed + 7, pickLine) % un.length];
  }

  // `grid` must already be propagated (except when isRoot is set).
  function search(grid, isRoot) {
    if (nodesUsed >= attemptCap) return null;
    nodesUsed++;
    if (isRoot) {
      if (!propagate(grid, allRows, allCols)) return null;
    }
    const pos = chooseCell(grid);
    if (pos < 0) return grid; // complete and consistent
    const r = (pos / W) | 0;
    const c = pos % W;
    const order = attemptSeed % 2 === 0 ? [1, 2] : [2, 1];
    for (const v of order) {
      const child = Int8Array.from(grid);
      child[pos] = v;
      if (!propagate(child, [r], [c])) continue;
      const out = search(child, false);
      if (out) return out;
      if (nodesUsed >= attemptCap) return null;
    }
    return null;
  }

  const rootBase = new Int8Array(total);
  if (!propagate(rootBase, allRows, allCols)) {
    for (let i = 0; i < total; i++) if (rootBase[i] === 0) rootBase[i] = 2;
    return { grid: rootBase, nodes: nodesUsed, solved: false };
  }
  let solved = null;
  for (const att of attempts) {
    if (nodesUsed >= allowance) break;
    attemptSeed = att.seed;
    attemptCap = Math.min(nodesUsed + att.cap, allowance);
    const g = Int8Array.from(rootBase);
    solved = search(g, false);
    if (solved) break;
  }
  attemptCap = Infinity;
  if (solved) return { grid: solved, nodes: nodesUsed, solved: true };
  // Fallback (puzzle not solved within budget): emit the propagated root
  // with unknowns as empty so the answer is at least format-valid.
  const fb = Int8Array.from(rootBase);
  for (let i = 0; i < total; i++) if (fb[i] === 0) fb[i] = 2;
  return { grid: fb, nodes: nodesUsed, solved: false };
}


// ---------- Belief propagation + decimation ----------
// Weighted counting DP on one line: like deduceLine's automaton DP, but
// each unknown cell's filled/empty transition is weighted by the prior
// coming from the perpendicular direction. Writes, for every unknown
// cell of the line, the (unnormalised) likelihood of filled / empty
// implied by THIS line alone (the cell's own prior excluded), into
// msgF/msgE (indexed by position in the line). Returns false when the
// line has no completion consistent with the fixed cells.
function lineMsg(line, grid, base, step, priorF, priorE, msgF, msgE) {
  const n = line.len;
  const S = line.S;
  const fwd = line.fwdC;
  const bwd = line.bwdC;
  const tE = line.transEmpty;
  const tF = line.transFilled;
  fwd.fill(0);
  fwd[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    const v = grid[base + i * step];
    const aE = v === 0 || v === 2;
    const aF = v === 0 || v === 1;
    const wE = v === 0 ? priorE[i] : 1;
    const wF = v === 0 ? priorF[i] : 1;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      const w = fwd[cur + s];
      if (w === 0) continue;
      if (aE) {
        const t = tE[s];
        if (t >= 0) { fwd[nxt + t] += w * wE; if (fwd[nxt + t] > mx) mx = fwd[nxt + t]; }
      }
      if (aF) {
        const t = tF[s];
        if (t >= 0) { fwd[nxt + t] += w * wF; if (fwd[nxt + t] > mx) mx = fwd[nxt + t]; }
      }
    }
    if (mx > 0) for (let s = 0; s < S; s++) fwd[nxt + s] /= mx;
  }
  let total = 0;
  {
    const off = n * S;
    for (let s = 0; s < S; s++) if (line.accept[s]) total += fwd[off + s];
  }
  if (total === 0) return false;
  bwd.fill(0);
  {
    const off = n * S;
    for (let s = 0; s < S; s++) bwd[off + s] = line.accept[s];
  }
  for (let i = n - 1; i >= 0; i--) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    const v = grid[base + i * step];
    const aE = v === 0 || v === 2;
    const aF = v === 0 || v === 1;
    const wE = v === 0 ? priorE[i] : 1;
    const wF = v === 0 ? priorF[i] : 1;
    let mx = 0;
    for (let s = 0; s < S; s++) {
      let w = 0;
      if (aE) {
        const t = tE[s];
        if (t >= 0) w += bwd[nxt + t] * wE;
      }
      if (aF) {
        const t = tF[s];
        if (t >= 0) w += bwd[nxt + t] * wF;
      }
      bwd[cur + s] = w;
      if (w > mx) mx = w;
    }
    if (mx > 0) for (let s = 0; s < S; s++) bwd[cur + s] /= mx;
  }
  for (let i = 0; i < n; i++) {
    if (grid[base + i * step] !== 0) { msgF[i] = 1; msgE[i] = 1; continue; }
    const cur = i * S;
    const nxt = (i + 1) * S;
    let cF = 0;
    let cE = 0;
    for (let s = 0; s < S; s++) {
      const w = fwd[cur + s];
      if (w === 0) continue;
      const t1 = tF[s];
      if (t1 >= 0) cF += w * bwd[nxt + t1];
      const t2 = tE[s];
      if (t2 >= 0) cE += w * bwd[nxt + t2];
    }
    msgF[i] = cF;
    msgE[i] = cE;
  }
  return true;
}

// Solve one puzzle by BP decimation. `budget` is a shared object
// { left } counting BP iterations across the whole run; this call also
// stops after `perPuzzleCap` BP iterations of its own. Returns
// { grid, solved, bpUsed } (grid null when unsolved).
function solveDecim(puzzle, opts, budget) {
  const { W, H } = puzzle;
  const N = W * H;
  const mkLines = (clues, len) => clues.map((c) => {
    const L = buildLine(len, c);
    L.fwdC = new Float64Array((len + 1) * L.S);
    L.bwdC = new Float64Array((len + 1) * L.S);
    return L;
  });
  const rowLines = mkLines(puzzle.rowClues, W);
  const colLines = mkLines(puzzle.colClues, H);
  const changedBuf = new Int32Array(Math.max(W, H) + 2);
  const rowInQ = new Uint8Array(H);
  const colInQ = new Uint8Array(W);
  function propagate(grid, seedRows, seedCols) {
    const rq = [];
    const cq = [];
    let rh = 0, ch = 0;
    rowInQ.fill(0);
    colInQ.fill(0);
    for (const r of seedRows) if (!rowInQ[r]) { rowInQ[r] = 1; rq.push(r); }
    for (const c of seedCols) if (!colInQ[c]) { colInQ[c] = 1; cq.push(c); }
    while (rh < rq.length || ch < cq.length) {
      while (rh < rq.length) {
        const r = rq[rh++];
        rowInQ[r] = 0;
        const n = deduceLine(rowLines[r], grid, r * W, 1, changedBuf);
        if (n < 0) return false;
        for (let i = 0; i < n; i++) {
          const c = changedBuf[i] % W;
          if (!colInQ[c]) { colInQ[c] = 1; cq.push(c); }
        }
      }
      while (ch < cq.length) {
        const c = cq[ch++];
        colInQ[c] = 0;
        const n = deduceLine(colLines[c], grid, c, W, changedBuf);
        if (n < 0) return false;
        for (let i = 0; i < n; i++) {
          const r = (changedBuf[i] / W) | 0;
          if (!rowInQ[r]) { rowInQ[r] = 1; rq.push(r); }
        }
      }
    }
    return true;
  }
  const clamp = (x) => Math.max(-30, Math.min(30, x));
  const damp = opts.damping;
  function runBP(grid, iters) {
    const LRr = new Float64Array(N);
    const LRc = new Float64Array(N);
    const pF = new Float64Array(Math.max(W, H));
    const pE = new Float64Array(Math.max(W, H));
    const mF = new Float64Array(Math.max(W, H));
    const mE = new Float64Array(Math.max(W, H));
    for (let it = 0; it < iters; it++) {
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          const p = 1 / (1 + Math.exp(-clamp(LRc[r * W + c])));
          pF[c] = p;
          pE[c] = 1 - p;
        }
        if (!lineMsg(rowLines[r], grid, r * W, 1, pF, pE, mF, mE)) return null;
        for (let c = 0; c < W; c++) {
          if (grid[r * W + c] !== 0) continue;
          const lr = Math.log((mF[c] + 1e-300) / (mE[c] + 1e-300));
          LRr[r * W + c] = (1 - damp) * LRr[r * W + c] + damp * clamp(lr);
        }
      }
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) {
          const p = 1 / (1 + Math.exp(-clamp(LRr[r * W + c])));
          pF[r] = p;
          pE[r] = 1 - p;
        }
        if (!lineMsg(colLines[c], grid, c, W, pF, pE, mF, mE)) return null;
        for (let r = 0; r < H; r++) {
          if (grid[r * W + c] !== 0) continue;
          const lr = Math.log((mF[r] + 1e-300) / (mE[r] + 1e-300));
          LRc[r * W + c] = (1 - damp) * LRc[r * W + c] + damp * clamp(lr);
        }
      }
    }
    const bel = new Float64Array(N);
    for (let i = 0; i < N; i++) bel[i] = LRr[i] + LRc[i];
    return bel;
  }
  const allRows = [];
  for (let r = 0; r < H; r++) allRows.push(r);
  const allCols = [];
  for (let c = 0; c < W; c++) allCols.push(c);
  const grid = new Int8Array(N);
  if (!propagate(grid, allRows, allCols)) return { grid: null, solved: false, bpUsed: 0 };
  let bpUsed = 0;
  let B = opts.batch0;
  for (let stage = 0; stage < opts.maxStages; stage++) {
    let unk = 0;
    for (let i = 0; i < N; i++) if (grid[i] === 0) unk++;
    if (unk === 0) return { grid, solved: true, bpUsed };
    if (bpUsed + opts.bpIters > opts.perPuzzleCap) break;
    if (budget.left < opts.bpIters) break;
    budget.left -= opts.bpIters;
    bpUsed += opts.bpIters;
    const bel = runBP(grid, opts.bpIters);
    if (!bel) return { grid: null, solved: false, bpUsed };
    const cand = [];
    for (let i = 0; i < N; i++) if (grid[i] === 0) cand.push(i);
    cand.sort((a, b) => {
      const d = Math.abs(bel[b]) - Math.abs(bel[a]);
      return d !== 0 ? d : a - b;
    });
    let size = Math.min(B, cand.length);
    while (true) {
      const snap = Int8Array.from(grid);
      const rows = new Set();
      const cols = new Set();
      for (let j = 0; j < size; j++) {
        const pos = cand[j];
        grid[pos] = bel[pos] >= 0 ? 1 : 2;
        rows.add((pos / W) | 0);
        cols.add(pos % W);
      }
      if (propagate(grid, [...rows], [...cols])) {
        B = Math.min(opts.batchMax, B * 2);
        break;
      }
      grid.set(snap);
      if (size === 1) {
        // The single most confident cell contradicts: it must be the
        // other value (assuming earlier fixes hold). Flip it for good.
        const pos = cand[0];
        grid[pos] = bel[pos] >= 0 ? 2 : 1;
        if (!propagate(grid, [(pos / W) | 0], [pos % W])) {
          return { grid: null, solved: false, bpUsed };
        }
        B = opts.batch0;
        break;
      }
      size = Math.ceil(size / 2);
    }
  }
  let unk = 0;
  for (let i = 0; i < N; i++) if (grid[i] === 0) unk++;
  if (unk === 0) return { grid, solved: true, bpUsed };
  return { grid: null, solved: false, bpUsed };
}

// ---------- Main ----------

function main() {
  const inputRoot = process.argv[2] || "/input";
  const outputRoot = process.argv[3] || "/output";
  const jobs = [];
  for (let i = 1; i <= 10; i++) {
    const id = "i" + String(i).padStart(3, "0");
    const pfile = join(inputRoot, id, "puzzle.txt");
    if (!existsSync(pfile)) continue;
    const puzzle = parsePuzzle(readFileSync(pfile, "utf8"));
    jobs.push({ id, puzzle });
  }
  // Deterministic order: smaller puzzles first (cheapest to solve,
  // which preserves the shared budgets for the large ones).
  jobs.sort((a, b) => {
    const d = a.puzzle.W * a.puzzle.H - b.puzzle.W * b.puzzle.H;
    if (d !== 0) return d;
    return a.id < b.id ? -1 : 1;
  });
  const results = new Map();
  // Phase A: exact search. One shared deterministic node budget; a
  // first attempt on every puzzle, then extra diversified attempts on
  // the small/medium unsolved ones (the large ones go to phase B).
  let globalRemaining = 6000;
  for (const job of jobs) {
    // Large puzzles are never solved by the exact search within these
    // caps (line propagation fixes ~1 cell there); give them a
    // zero-node allowance so they only pay for the root propagation
    // that produces their fallback grid, and go straight to phase B.
    const allowance = job.puzzle.W * job.puzzle.H > 2100
      ? 0
      : Math.min(400, Math.max(0, globalRemaining));
    const res = solvePuzzle(job.puzzle, [{ seed: 0, cap: 400 }], allowance);
    globalRemaining -= res.nodes;
    results.set(job.id, res);
  }
  const extraAttempts = [
    { seed: 1, cap: 800 },
    { seed: 2, cap: 1300 },
  ];
  for (const att of extraAttempts) {
    for (const job of jobs) {
      if (results.get(job.id).solved) continue;
      if (job.puzzle.W * job.puzzle.H > 2100) continue;
      if (globalRemaining <= 0) break;
      const allowance = Math.min(att.cap, globalRemaining);
      const res = solvePuzzle(job.puzzle, [att], allowance);
      globalRemaining -= res.nodes;
      if (res.solved) results.set(job.id, res);
    }
  }
  // Phase B: BP decimation for whatever the exact search could not
  // solve, under a shared deterministic BP-iteration budget.
  const bpBudget = { left: 3600 };
  const phases = [
    { damping: 0.5, bpIters: 12, batch0: 16, batchMax: 128, maxStages: 400, perPuzzleCap: 900 },
    { damping: 0.3, bpIters: 18, batch0: 8, batchMax: 64, maxStages: 400, perPuzzleCap: 500 },
  ];
  for (const opts of phases) {
    for (const job of jobs) {
      if (results.get(job.id).solved) continue;
      if (bpBudget.left < opts.bpIters) break;
      const res = solveDecim(job.puzzle, opts, bpBudget);
      if (res.solved) {
        results.set(job.id, { grid: res.grid, nodes: 0, solved: true });
      }
    }
  }
  for (const job of jobs) {
    const { grid } = results.get(job.id);
    const outDir = join(outputRoot, job.id);
    mkdirSync(outDir, { recursive: true });
    const rows = [];
    for (let r = 0; r < job.puzzle.H; r++) {
      let s = "";
      for (let c = 0; c < job.puzzle.W; c++) {
        s += grid[r * job.puzzle.W + c] === 1 ? "#" : ".";
      }
      rows.push(s);
    }
    writeFileSync(join(outDir, "solution.txt"), rows.join("\n") + "\n", "utf8");
  }
}

main();
