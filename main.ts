// Nonogram solver: DP line solving (automaton forward/backward reachability over
// Uint8Array tables), queue propagation to a fixpoint, deterministic probing and
// depth-first search with propagation at every node. All budgets are deterministic
// work counters (line-solve steps / search nodes / probes) — no clock, no randomness —
// so two runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1, EMPTY = 0, FILLED = 1;

// Step budget for the unsolved-puzzle fallback propagation. It runs on a fresh
// counter (the shared one is exhausted by then), so it needs its own modest cap:
// plain propagation to a fixpoint is cheap, this is several times what it takes.
const FALLBACK_STEPS = 20_000;

// ---------------------------------------------------------------------------
// Exact line analysis by block-position dynamic programming.
// fwd[j][i]: blocks 0..j-1 can be placed inside the first i cells, honouring the
// known cells. bwd[j][i]: blocks j..k-1 can be placed inside cells i..n-1.
// A cell can be empty iff some split j aligns fwd[j][c] with bwd[j][c+1]; it can
// be filled iff some feasible placement of some block covers it (marked with a
// difference array over all feasible block placements). If a cell can be
// neither, the line is contradictory.
// ---------------------------------------------------------------------------
function analyseLine(clue, cells, n, counter) {
  counter.steps++;
  const k = clue.length;
  // prefix counts of known EMPTY / FILLED cells
  const emptyPre = new Int32Array(n + 1);
  const filledPre = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    emptyPre[i + 1] = emptyPre[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPre[i + 1] = filledPre[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPre[b] - emptyPre[a] === 0;
  const noFilled = (a, b) => filledPre[b] - filledPre[a] === 0;
  const W1 = n + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) ok = fwd[prev + s - 1];
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + n] !== 1) return null;
  const W2 = n + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e];
        else if (e < n && cells[e] !== FILLED) ok = bwd[next + e + 1];
      }
      bwd[base + i] = ok;
    }
  }
  const canEmpty = new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const leftOk = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!leftOk) continue;
      const e = s + len;
      const rightOk = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!rightOk) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  const canFill = new Uint8Array(n);
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    canFill[c] = run > 0 ? 1 : 0;
    if (!canFill[c] && !canEmpty[c] && cells[c] === UNKNOWN) return null;
    if (cells[c] === FILLED && !canFill[c]) return null;
    if (cells[c] === EMPTY && !canEmpty[c]) return null;
  }
  return { canFill, canEmpty };
}

// ---------------------------------------------------------------------------
// Puzzle solver
// ---------------------------------------------------------------------------
class BudgetError extends Error {}
class ProbeCap extends Error {}

function solvePuzzle(W, H, rowClues, colClues, budget) {
  const counter = { steps: 0, nodes: 0, probes: 0 };

  // Propagate a grid in place. dirtyRows/dirtyCols: boolean arrays of lines to (re)check.
  // Returns 'ok' | 'contradiction' | 'solved'. ctr/cap default to the puzzle's
  // shared work counter and step budget; the unsolved fallback passes its own
  // fresh counter and a modest cap so it can actually run (see below).
  function propagate(grid, dirtyRows, dirtyCols, ctr = counter, cap = budget.steps) {
    const rowQueue = [], colQueue = [];
    for (let y = 0; y < H; y++) if (dirtyRows[y]) rowQueue.push(y);
    for (let x = 0; x < W; x++) if (dirtyCols[x]) colQueue.push(x);
    const inRow = new Uint8Array(H), inCol = new Uint8Array(W);
    rowQueue.forEach((y) => (inRow[y] = 1));
    colQueue.forEach((x) => (inCol[x] = 1));
    const line = new Int8Array(Math.max(W, H));
    while (rowQueue.length || colQueue.length) {
      while (rowQueue.length) {
        const y = rowQueue.pop(); inRow[y] = 0;
        if (ctr.steps > cap) throw new BudgetError();
        for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
        const res = analyseLine(rowClues[y], line.subarray(0, W), W, ctr);
        if (!res) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (line[x] !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (!res.canFill[x]) v = EMPTY;
          else if (!res.canEmpty[x]) v = FILLED;
          if (v !== UNKNOWN) {
            grid[y * W + x] = v;
            if (!inCol[x]) { colQueue.push(x); inCol[x] = 1; }
          }
        }
      }
      while (colQueue.length) {
        const x = colQueue.pop(); inCol[x] = 0;
        if (ctr.steps > cap) throw new BudgetError();
        for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
        const res = analyseLine(colClues[x], line.subarray(0, H), H, ctr);
        if (!res) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (line[y] !== UNKNOWN) continue;
          let v = UNKNOWN;
          if (!res.canFill[y]) v = EMPTY;
          else if (!res.canEmpty[y]) v = FILLED;
          if (v !== UNKNOWN) {
            grid[y * W + x] = v;
            if (!inRow[y]) { rowQueue.push(y); inRow[y] = 1; }
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'ok';
    return 'solved';
  }

  const allRows = () => new Array(H).fill(true);
  const allCols = () => new Array(W).fill(true);
  const onlyRow = (y) => { const a = new Array(H).fill(false); a[y] = true; return a; };
  const onlyCol = (x) => { const a = new Array(W).fill(false); a[x] = true; return a; };

  // Full probing: for every unknown cell, trial both values on copies with
  // propagation. A contradicting value forces the other (adopt that trial's grid);
  // cells both trials agree on are merged in. Passes repeat until nothing moves.
  function probeFull(grid, stepCap) {
    const startSteps = counter.steps;
    let status = propagate(grid, allRows(), allCols());
    if (status !== 'ok') return status;
    let moved = true;
    while (moved) {
      moved = false;
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] !== UNKNOWN) continue;
        if (counter.probes > budget.probes) throw new BudgetError();
        if (counter.steps - startSteps > stepCap) throw new ProbeCap();
        const y = (idx / W) | 0, x = idx % W;
        const trialA = Int8Array.from(grid); trialA[idx] = FILLED;
        counter.probes++;
        const stA = propagate(trialA, onlyRow(y), onlyCol(x));
        if (stA === 'solved') { grid.set(trialA); return 'solved'; }
        const trialB = Int8Array.from(grid); trialB[idx] = EMPTY;
        counter.probes++;
        const stB = propagate(trialB, onlyRow(y), onlyCol(x));
        if (stB === 'solved' && stA === 'contradiction') { grid.set(trialB); return 'solved'; }
        if (stA === 'contradiction' && stB === 'contradiction') return 'contradiction';
        if (stA === 'contradiction') { grid.set(trialB); moved = true; continue; }
        if (stB === 'contradiction') { grid.set(trialA); moved = true; continue; }
        // merge cells both trials agree on
        let merged = false;
        const dR = new Array(H).fill(false), dC = new Array(W).fill(false);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i];
            dR[(i / W) | 0] = true; dC[i % W] = true;
            merged = true;
          }
        }
        if (merged) {
          const st = propagate(grid, dR, dC);
          if (st !== 'ok') return st;
          moved = true;
        }
      }
    }
    return 'ok';
  }

  // Branch cell: the first unknown cell of the row or column with the fewest
  // unknown cells (cheap O(W*H) scan, deterministic).
  function branchCell(grid) {
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  // Depth-first search: at every node, propagate + full probing (sub-budgeted so
  // probing can never starve the search), then branch on the branch cell.
  function search(grid) {
    let status = propagate(grid, allRows(), allCols());
    if (status === 'contradiction') return null;
    if (status !== 'solved') {
      const remaining = budget.steps - counter.steps;
      try {
        status = probeFull(grid, Math.max(1500, Math.floor(remaining * 0.35)));
      } catch (e) {
        if (e instanceof ProbeCap) status = 'ok';
        else throw e;
      }
      if (status === 'contradiction') return null;
    }
    if (status === 'solved') return grid;
    if (counter.nodes > budget.nodes) throw new BudgetError();
    const idx = branchCell(grid);
    if (idx < 0) return null;
    const y = (idx / W) | 0, x = idx % W;
    for (const v of [FILLED, EMPTY]) {
      counter.nodes++;
      const copy = Int8Array.from(grid);
      copy[idx] = v;
      const st = propagate(copy, onlyRow(y), onlyCol(x));
      if (st === 'contradiction') continue;
      if (st === 'solved') return copy;
      const found = search(copy);
      if (found) return found;
    }
    return null;
  }

  const grid0 = new Int8Array(W * H).fill(UNKNOWN);
  try {
    const found = search(grid0);
    if (found) return { grid: found, used: counter.steps };
  } catch {
    // BudgetError, or any unexpected failure inside the search (deep recursion,
    // an internal bug): never let one puzzle kill the whole run. Fall through
    // to the propagated partial grid below.
  }
  // Unsolved within budget: return the propagated partial grid (unknowns as EMPTY)
  // so the output format is always valid. The fallback propagates on a FRESH
  // counter with its own modest cap: the shared counter is already exhausted at
  // this point, and reusing it would throw BudgetError on the first line and
  // emit an all-EMPTY grid instead of the propagated partial one.
  const partial = new Int8Array(W * H).fill(UNKNOWN);
  const fbCounter = { steps: 0, nodes: 0, probes: 0 };
  try { propagate(partial, allRows(), allCols(), fbCounter, FALLBACK_STEPS); } catch { /* keep partial */ }
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return { grid: partial, used: counter.steps };
}

// ---------------------------------------------------------------------------
// Main: read every instance, budget work across the set by puzzle area.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));
const totalArea = puzzles.reduce((a, p) => a + p.W * p.H, 0) || 1;
// Deterministic global work budget, split by area. Tuned so the whole set
// finishes in roughly a third of the 60 s wall (the grader's sandbox can run
// much slower than a local machine), while the mid-size tier keeps the share
// it needs to solve exactly.
const TOTAL_STEPS = 460_000;
const TOTAL_NODES = 120_000;
// Hard per-puzzle cap for the largest tier (area >= BIG_AREA). Those puzzles
// are best-effort: uncapped, each one burned its whole rolling share without
// solving and together they dominated the set's runtime. The cap bounds that
// waste so the total stays near the target wall time.
const BIG_AREA = 2500;
const BIG_STEPS_CAP = 50_000;
let stepsLeft = TOTAL_STEPS;
let areaLeft = totalArea;
for (const p of puzzles) {
  const share = (p.W * p.H) / totalArea;
  const areaShareOfLeft = (p.W * p.H) / areaLeft;
  areaLeft -= p.W * p.H;
  // Rolling pool: a puzzle may use a boosted share of what is left, so work the
  // easy puzzles saved flows to the harder ones behind them. Mid-size puzzles
  // get the bigger boost: they are provably within reach of probing + search,
  // while the largest tier gets a bounded, best-effort share.
  const boost = p.W * p.H < 2500 ? 2.4 : 1.0;
  let steps = Math.min(stepsLeft, Math.max(30_000, Math.floor(stepsLeft * areaShareOfLeft * boost)));
  if (p.W * p.H >= BIG_AREA) steps = Math.min(steps, BIG_STEPS_CAP);
  const budget = {
    steps,
    nodes: Math.max(2_000, Math.floor(TOTAL_NODES * share)),
    probes: steps,
  };
  // Crash safety: whatever goes wrong inside one puzzle's solve, still write a
  // correctly-sized valid-format grid for it and continue with the rest.
  let grid, used = 0;
  try {
    ({ grid, used } = solvePuzzle(p.W, p.H, p.rows, p.cols, budget));
  } catch {
    grid = new Int8Array(p.W * p.H).fill(EMPTY);
  }
  stepsLeft -= Math.min(used, steps);
  const out = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), out.join('\n') + '\n');
}
