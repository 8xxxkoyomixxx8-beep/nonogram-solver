// Nonogram solver: DP line deduction + deterministic backtracking search
// with diversified restarts under a deterministic node budget.
// Runs as `node /bot/main.ts` on Node 22. Node built-ins only.
// Cell encoding: 0 = unknown, 1 = filled ('#'), 2 = empty ('.').
// Deterministic: no clock, no randomness, no environment reads. All
// budgets are work counters (search nodes), never time.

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
  // Deterministic order: smaller puzzles first (they are cheapest to
  // solve, which preserves the shared node budget for the large ones).
  jobs.sort((a, b) => {
    const d = a.puzzle.W * a.puzzle.H - b.puzzle.W * b.puzzle.H;
    if (d !== 0) return d;
    return a.id < b.id ? -1 : 1;
  });
  // One shared deterministic work budget across the whole set, spent in
  // phases so that one hard puzzle cannot starve the others: first a
  // small attempt on every puzzle, then extra diversified attempts on
  // the unsolved ones while budget remains.
  let globalRemaining = 10000;
  const results = new Map();
  for (const job of jobs) {
    const allowance = Math.min(400, Math.max(0, globalRemaining));
    const res = solvePuzzle(job.puzzle, [{ seed: 0, cap: 400 }], allowance);
    globalRemaining -= res.nodes;
    results.set(job.id, res);
  }
  const extraAttempts = [
    { seed: 1, cap: 800 },
    { seed: 2, cap: 1300 },
    { seed: 3, cap: 2600 },
    { seed: 4, cap: 2600 },
    { seed: 5, cap: 3400 },
  ];
  for (const att of extraAttempts) {
    for (const job of jobs) {
      if (results.get(job.id).solved) continue;
      if (globalRemaining <= 0) break;
      const allowance = Math.min(att.cap, globalRemaining);
      const res = solvePuzzle(job.puzzle, [att], allowance);
      globalRemaining -= res.nodes;
      if (res.solved) results.set(job.id, res);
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
