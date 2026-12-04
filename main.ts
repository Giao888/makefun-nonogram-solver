// Nonogram solver v4. Two engines, routed by puzzle area:
//  - Below 2500 cells: DP line solving (automaton forward/backward
//    reachability over Uint8Array tables), queue propagation to a fixpoint,
//    deterministic probing and depth-first search with propagation at every
//    node. This tier is unchanged from v2; it solves the six smaller
//    instances of a set quickly and reliably.
//  - At or above 2500 cells: a CDCL SAT solver over a block-start encoding.
//    The v4 core is a rewrite of v2's solver around the profile of the large
//    instances: watched literals carry blocking literals in flat watch
//    arrays so most clause visits end after one literal test, conflict
//    analysis runs on preallocated buffers with no per-conflict allocation,
//    the learned-clause database is reduced rarely and cheaply instead of
//    by frequent full sorts, and branching can be restricted to the
//    block-start variables (cell values are then forced by propagation).
// All budgets are deterministic work counters (line-solve steps / search
// nodes / probes / SAT conflicts) — no clock, no randomness — so two runs
// on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1, EMPTY = 0, FILLED = 1;

// Step budget for the unsolved-puzzle fallback propagation. It runs on a
// fresh counter (the shared one is exhausted by then), so it needs its own
// modest cap: plain propagation to a fixpoint is cheap, this is several
// times what it takes.
const FALLBACK_STEPS = 20_000;

// ---------------------------------------------------------------------------
// Exact line analysis by block-position dynamic programming.
// fwd[j][i]: blocks 0..j-1 can be placed inside the first i cells, honouring
// the known cells. bwd[j][i]: blocks j..k-1 can be placed inside cells i..n-1.
// A cell can be empty iff some split j aligns fwd[j][c] with bwd[j][c+1]; it
// can be filled iff some feasible placement of some block covers it (marked
// with a difference array over all feasible block placements). If a cell can
// be neither, the line is contradictory.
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
// Classic puzzle solver: propagation + full probing + DFS (unchanged from
// v2; it is the reliable engine for every puzzle below the SAT tier).
// ---------------------------------------------------------------------------
class BudgetError extends Error {}
class ProbeCap extends Error {}

function solvePuzzle(W, H, rowClues, colClues, budget) {
  const counter = { steps: 0, nodes: 0, probes: 0 };

  // Propagate a grid in place. dirtyRows/dirtyCols: boolean arrays of lines
  // to (re)check. Returns 'ok' | 'contradiction' | 'solved'. ctr/cap default
  // to the puzzle's shared work counter and step budget; the unsolved
  // fallback passes its own fresh counter and a modest cap so it can
  // actually run (see below).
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
  // propagation. A contradicting value forces the other (adopt that trial's
  // grid); cells both trials agree on are merged in. Passes repeat until
  // nothing moves.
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

  // Depth-first search: at every node, propagate + full probing
  // (sub-budgeted so probing can never starve the search), then branch on
  // the branch cell.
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
    // BudgetError, or any unexpected failure inside the search (deep
    // recursion, an internal bug): never let one puzzle kill the whole run.
    // Fall through to the propagated partial grid below.
  }
  // Unsolved within budget: return the propagated partial grid (unknowns as
  // EMPTY) so the output format is always valid. The fallback propagates on
  // a FRESH counter with its own modest cap: the shared counter is already
  // exhausted at this point, and reusing it would throw BudgetError on the
  // first line and emit an all-EMPTY grid instead of the propagated one.
  const partial = new Int8Array(W * H).fill(UNKNOWN);
  const fbCounter = { steps: 0, nodes: 0, probes: 0 };
  try { propagate(partial, allRows(), allCols(), fbCounter, FALLBACK_STEPS); } catch { /* keep partial */ }
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return { grid: partial, used: counter.steps };
}

// ---------------------------------------------------------------------------
// CDCL SAT solver, v4 core. Design notes (all deterministic — no clock, no
// randomness anywhere, so runs are byte-identical):
//  - Literals are 2*var + sign (sign 0 = positive, 1 = negative).
//  - Binary clauses live in a frozen flat adjacency (neighbour literal and
//    clause id interleaved), scanned inline during propagation.
//  - Longer clauses live in a flat literal pool and are watched by two
//    literals. Each watch entry is a (blocking literal, clause id) pair in
//    one flat array per watched literal: when the watched literal is
//    falsified, the blocking literal is tested first and most visits end
//    there, without touching the clause body at all.
//  - 1-UIP conflict analysis with recursive clause minimization runs on
//    preallocated scratch buffers (no allocation per conflict).
//  - VSIDS with a binary heap; phase saving on backtrack; a hybrid
//    restart policy (Glucose-style LBD-window trigger capped by a Luby
//    sequence); the learned database is reduced only when it grows past a
//    rising cap, always sparing glue clauses (LBD <= 2) and clauses that
//    currently imply a trail literal.
//  - Branching can be restricted to a caller-supplied decision set (the
//    block-start variables): every cell value is then forced by unit
//    propagation once the starts around it are decided.
// ---------------------------------------------------------------------------
class CDCL {
  constructor(nVars, isDecision) {
    this.n = nVars;
    this.assigns = new Int8Array(nVars + 1); // 1 true, -1 false, 0 unassigned
    this.level = new Int32Array(nVars + 1);
    this.reason = new Int32Array(nVars + 1).fill(-1); // clause id, -1 none, -2 unit
    this.phase = new Int8Array(nVars + 1); // saved phase: 1 true, -1 false
    this.activity = new Float64Array(nVars + 1);
    this.varInc = 1;
    this.clauseInc = 1;
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    // clause pool (flat literal storage shared by all clauses)
    this.pool = new Int32Array(1 << 16);
    this.poolSize = 0;
    this.clauseOff = []; // clause id -> offset into pool
    this.clauseLen = []; // 0 marks a deleted clause
    this.clauseLBD = []; // -1 for original clauses
    this.clauseAct = new Float64Array(1024);
    this.nOrig = 0;
    this.learntCount = 0;
    this.dbLimit = 30_000; // learned-clause target size after a reduction
    this.reduceAt = 30_000; // next learntCount at which reduceDB may run
    // watches for long clauses: lit -> flat [blocker, clauseId, ...] array
    this.watches = new Array(2 * (nVars + 1)).fill(null);
    // binary adjacency during construction: lit -> flat [other, clauseId]
    this.binAdj = new Array(2 * (nVars + 1)).fill(null);
    this.binOff = null; // frozen offsets, built when search starts
    this.binData = null;
    this.ok = true;
    // VSIDS heap (only decision variables are ever inserted)
    this.isDecision = isDecision || null;
    this.heap = [];
    this.heapPos = new Int32Array(nVars + 1).fill(-1);
    for (let v = nVars; v >= 1; v--) {
      if (!this.isDecision || this.isDecision[v]) this.heapInsert(v);
    }
    // scratch buffers for conflict analysis (sized once, reused)
    this._touchedLen = 0;
    this._seen = new Uint8Array(nVars + 1);
    this._learnt = new Int32Array(nVars + 2);
    this._stack = new Int32Array(nVars + 2);
    this._touched = new Int32Array(nVars + 2);
    this._minVars = new Int32Array(nVars + 2);
    this._lvlMark = new Int32Array(8192);
    this._lvlStamp = 0;
    this.restartCount = 0;
    // statistics
    this.conflicts = 0;
    this.propagations = 0;
    this.decisions = 0;
  }
  decisionLevel() { return this.trailLim.length; }
  newDecisionLevel() { this.trailLim.push(this.trail.length); }
  enqueue(lit, reason) {
    const v = lit >> 1;
    const val = (lit & 1) === 0 ? 1 : -1;
    if (this.assigns[v] !== 0) return this.assigns[v] === val;
    this.assigns[v] = val;
    this.level[v] = this.decisionLevel();
    this.reason[v] = reason;
    this.trail.push(lit);
    return true;
  }
  addClauseToPool(lits, len, lbd) {
    if (this.poolSize + len > this.pool.length) {
      const np = new Int32Array(Math.max(this.pool.length * 2, this.poolSize + len));
      np.set(this.pool);
      this.pool = np;
    }
    const id = this.clauseOff.length;
    this.clauseOff.push(this.poolSize);
    this.clauseLen.push(len);
    this.clauseLBD.push(lbd);
    if (id >= this.clauseAct.length) {
      const na = new Float64Array(this.clauseAct.length * 2);
      na.set(this.clauseAct);
      this.clauseAct = na;
    }
    for (let i = 0; i < len; i++) this.pool[this.poolSize++] = lits[i];
    return id;
  }
  watchPush(lit, blocker, cid) {
    let a = this.watches[lit];
    if (!a) { a = []; this.watches[lit] = a; }
    a.push(blocker, cid);
  }
  binPush(lit, other, cid) {
    let a = this.binAdj[lit];
    if (!a) { a = []; this.binAdj[lit] = a; }
    a.push(other, cid);
  }
  // Add an original clause. Returns false if the formula is trivially UNSAT.
  addClause(lits) {
    if (lits.length === 1) {
      if (!this.enqueue(lits[0], -2)) this.ok = false;
      return this.ok;
    }
    const id = this.addClauseToPool(lits, lits.length, -1);
    this.nOrig++;
    if (lits.length === 2) {
      this.binPush(lits[0], lits[1], id);
      this.binPush(lits[1], lits[0], id);
    } else {
      this.watchPush(lits[0], lits[1], id);
      this.watchPush(lits[1], lits[0], id);
    }
    return true;
  }
  // Add a learned clause held in a buffer (first len entries). The caller
  // has already backtracked to the assertion level. Returns the clause id,
  // or -1 when the clause is a unit (enqueued directly at level 0).
  addLearned(lits, len, lbd) {
    if (len === 1) {
      this.backtrack(0);
      if (!this.enqueue(lits[0], -2)) this.ok = false;
      return -1;
    }
    const id = this.addClauseToPool(lits, len, lbd);
    this.learntCount++;
    if (len === 2) {
      // Binary learned clauses cannot join the frozen adjacency, so they
      // ride the watch lists like long clauses (blocker = the other lit).
      this.watchPush(lits[0], lits[1], id);
      this.watchPush(lits[1], lits[0], id);
    } else {
      this.watchPush(lits[0], lits[1], id);
      this.watchPush(lits[1], lits[0], id);
    }
    return id;
  }
  backtrack(level) {
    if (this.decisionLevel() <= level) return;
    const isDec = this.isDecision;
    for (let i = this.trail.length - 1; i >= this.trailLim[level]; i--) {
      const lit = this.trail[i];
      const v = lit >> 1;
      this.phase[v] = this.assigns[v];
      this.assigns[v] = 0;
      this.reason[v] = -1;
      if (!isDec || isDec[v]) this.heapInsert(v);
    }
    this.trail.length = this.trailLim[level];
    this.trailLim.length = level;
    if (this.qhead > this.trail.length) this.qhead = this.trail.length;
  }
  freezeAdjacency() {
    const nLits = 2 * (this.n + 1);
    this.binOff = new Int32Array(nLits + 1);
    let total = 0;
    for (let l = 0; l < nLits; l++) {
      const a = this.binAdj[l];
      this.binOff[l] = total;
      total += a ? a.length : 0;
    }
    this.binOff[nLits] = total;
    this.binData = new Int32Array(total);
    for (let l = 0; l < nLits; l++) {
      const a = this.binAdj[l];
      if (a) this.binData.set(a, this.binOff[l]);
    }
    this.binAdj = null;
  }
  // Boolean constraint propagation. Returns a conflict clause id or -1.
  propagate() {
    const assigns = this.assigns, level = this.level, reason = this.reason;
    const trail = this.trail;
    const pool = this.pool, clauseOff = this.clauseOff, clauseLen = this.clauseLen;
    const watches = this.watches;
    const binOff = this.binOff, binData = this.binData;
    const dl = this.trailLim.length;
    while (this.qhead < trail.length) {
      const p = trail[this.qhead++]; // p became true; ~p became false
      const falseLit = p ^ 1;
      this.propagations++;
      // --- binary clauses over the frozen adjacency ---
      const bEnd = binOff[falseLit + 1];
      for (let bi = binOff[falseLit]; bi < bEnd; bi += 2) {
        const other = binData[bi];
        const ov = assigns[other >> 1];
        if (ov !== 0) {
          if ((other & 1) === 0 ? ov === 1 : ov === -1) continue; // satisfied
          this.qhead = trail.length;
          return binData[bi + 1]; // conflict
        }
        assigns[other >> 1] = (other & 1) === 0 ? 1 : -1;
        level[other >> 1] = dl;
        reason[other >> 1] = binData[bi + 1];
        trail.push(other);
      }
      // --- long clauses over the watch lists (blocking literals first) ---
      const ws = watches[falseLit];
      if (ws) {
        let i = 0, j = 0;
        const wlen = ws.length;
        while (i < wlen) {
          const blocker = ws[i];
          const bv = assigns[blocker >> 1];
          if (bv !== 0 && ((blocker & 1) === 0 ? bv === 1 : bv === -1)) {
            // blocking literal is true: clause is satisfied, skip its body
            if (j !== i) { ws[j] = blocker; ws[j + 1] = ws[i + 1]; }
            j += 2; i += 2;
            continue;
          }
          const cid = ws[i + 1];
          const off = clauseOff[cid];
          const len = clauseLen[cid];
          if (len === 0) { i += 2; continue; } // deleted clause: drop watch
          // keep the falsified watched literal in pool position off+1
          if (pool[off] === falseLit) { pool[off] = pool[off + 1]; pool[off + 1] = falseLit; }
          const first = pool[off]; // the other watched literal
          const fv = assigns[first >> 1];
          if (fv !== 0 && ((first & 1) === 0 ? fv === 1 : fv === -1)) {
            ws[j] = first; ws[j + 1] = cid; j += 2; i += 2;
            continue; // satisfied by the other watch
          }
          // look for a replacement watch among the unwatched literals
          let found = false;
          for (let k = 2; k < len; k++) {
            const lk = pool[off + k];
            const kv = assigns[lk >> 1];
            if (kv === 0 || ((lk & 1) === 0 ? kv === 1 : kv === -1)) {
              pool[off + 1] = lk;
              pool[off + k] = falseLit;
              this.watchPush(lk, first, cid);
              found = true;
              break;
            }
          }
          if (found) { i += 2; continue; } // clause leaves this watch list
          // no replacement: the clause stays watched by falseLit, and its
          // blocking literal is refreshed to the other watched literal
          ws[j] = first; ws[j + 1] = cid; j += 2; i += 2;
          if (fv !== 0) {
            // both watched literals false and no replacement: conflict
            while (i < wlen) { ws[j] = ws[i]; ws[j + 1] = ws[i + 1]; j += 2; i += 2; }
            ws.length = j;
            this.qhead = trail.length;
            return cid;
          }
          // unit clause: the other watched literal must become true
          assigns[first >> 1] = (first & 1) === 0 ? 1 : -1;
          level[first >> 1] = dl;
          reason[first >> 1] = cid;
          trail.push(first);
        }
        ws.length = j;
      }
    }
    return -1;
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.heapPos[v] !== -1) this.heapPercolateUp(this.heapPos[v]);
    if (this.activity[v] > 1e100) {
      for (let i = 1; i <= this.n; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
  }
  bumpClause(cid) {
    this.clauseAct[cid] += this.clauseInc;
    if (this.clauseAct[cid] > 1e20) {
      for (let i = 0; i < this.clauseAct.length; i++) this.clauseAct[i] *= 1e-20;
      this.clauseInc *= 1e-20;
    }
  }
  _undoTouched(from) {
    const seen = this._seen, touched = this._touched;
    for (let i = from; i < this._touchedLen; i++) seen[touched[i]] = 0;
    this._touchedLen = from;
  }
  // MiniSat-style redundancy check: lit is redundant if every literal of
  // its reason clause is already in the learned clause (marked seen) or at
  // level 0. Marks made on the way are appended to the shared _touched
  // buffer and rolled back if the check fails.
  litRedundant(lit, abstractLevels) {
    const seen = this._seen, reason = this.reason, level = this.level;
    const pool = this.pool, clauseOff = this.clauseOff, clauseLen = this.clauseLen;
    const stack = this._stack, touched = this._touched;
    const entryLen = this._touchedLen;
    let sp = 0;
    stack[sp++] = lit;
    while (sp > 0) {
      const l = stack[--sp];
      const cid = reason[l >> 1];
      if (cid < 0) { this._undoTouched(entryLen); return false; } // decision var
      const off = clauseOff[cid];
      const len = clauseLen[cid];
      for (let j = 0; j < len; j++) {
        const q = pool[off + j];
        if (q === l) continue;
        const v = q >> 1;
        if (!seen[v] && level[v] > 0) {
          if (reason[v] >= 0 && ((1 << (level[v] % 31)) & abstractLevels) !== 0) {
            seen[v] = 1;
            touched[this._touchedLen++] = v;
            stack[sp++] = q;
          } else {
            this._undoTouched(entryLen);
            return false;
          }
        }
      }
    }
    return true;
  }
  // 1-UIP conflict analysis with recursive learned-clause minimization.
  // The learned clause is left in this._learnt[0..len); also returns the
  // backtrack level and the clause's LBD.
  analyse(conflId) {
    const level = this.level, reason = this.reason;
    const pool = this.pool, clauseOff = this.clauseOff, clauseLen = this.clauseLen;
    const seen = this._seen, learnt = this._learnt;
    this._touchedLen = 0;
    let learntLen = 1; // slot 0 reserved for the asserting literal
    let pathC = 0;
    let p = -1;
    let cid = conflId;
    let idx = this.trail.length - 1;
    const dl = this.decisionLevel();
    do {
      const off = clauseOff[cid];
      const len = clauseLen[cid];
      if (this.clauseLBD[cid] >= 0) this.bumpClause(cid);
      // skip the implied literal p itself wherever it sits in the clause
      for (let j = 0; j < len; j++) {
        const q = pool[off + j];
        if (p !== -1 && q === p) continue;
        const v = q >> 1;
        if (!seen[v] && level[v] > 0) {
          seen[v] = 1;
          this.bumpVar(v);
          if (level[v] >= dl) pathC++;
          else learnt[learntLen++] = q;
        }
      }
      // select the next literal from the trail
      while (idx >= 0 && !seen[this.trail[idx] >> 1]) idx--;
      if (idx < 0) break;
      p = this.trail[idx--];
      seen[p >> 1] = 0;
      pathC--;
      cid = reason[p >> 1];
      if (cid < 0) break; // decision literal reached (pathC should be 0)
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    // remember every variable marked seen via learnt[1..] so the marks can
    // be cleared at the end, whatever minimization drops
    let minVarsLen = 0;
    for (let i = 1; i < learntLen; i++) this._minVars[minVarsLen++] = learnt[i] >> 1;
    // --- minimization: drop literals whose reason only uses seen vars ---
    let abstractLevels = 0;
    for (let i = 1; i < learntLen; i++) abstractLevels |= 1 << (level[learnt[i] >> 1] % 31);
    let w = 1;
    for (let i = 1; i < learntLen; i++) {
      const lit = learnt[i];
      if (reason[lit >> 1] < 0 || !this.litRedundant(lit, abstractLevels)) learnt[w++] = lit;
    }
    learntLen = w;
    for (let i = 0; i < minVarsLen; i++) seen[this._minVars[i]] = 0;
    this._undoTouched(0);
    // backtrack level (over learnt[1..]) and LBD (over the whole clause)
    let backLevel = 0, backPos = 1, lbd = 0;
    const stamp = ++this._lvlStamp;
    const lvlMark = this._lvlMark;
    for (let i = 0; i < learntLen; i++) {
      const lv = level[learnt[i] >> 1];
      if (lv < lvlMark.length && lvlMark[lv] !== stamp) { lvlMark[lv] = stamp; lbd++; }
      if (i >= 1 && lv > backLevel) { backLevel = lv; backPos = i; }
    }
    if (learntLen > 1) { const t = learnt[1]; learnt[1] = learnt[backPos]; learnt[backPos] = t; }
    return { len: learntLen, backLevel, lbd };
  }
  heapLess(a, b) { return this.activity[a] < this.activity[b] || (this.activity[a] === this.activity[b] && a > b); }
  heapPercolateUp(i) {
    const v = this.heap[i];
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!this.heapLess(this.heap[parent], v)) break;
      this.heap[i] = this.heap[parent];
      this.heapPos[this.heap[i]] = i;
      i = parent;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapPercolateDown(i) {
    const v = this.heap[i];
    const n = this.heap.length;
    while (true) {
      let child = 2 * i + 1;
      if (child >= n) break;
      if (child + 1 < n && this.heapLess(this.heap[child], this.heap[child + 1])) child++;
      if (!this.heapLess(v, this.heap[child])) break;
      this.heap[i] = this.heap[child];
      this.heapPos[this.heap[i]] = i;
      i = child;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }
  heapInsert(v) {
    if (this.heapPos[v] !== -1) return;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapPercolateUp(this.heap.length - 1);
  }
  heapRemoveRoot() {
    const root = this.heap[0];
    const last = this.heap.pop();
    this.heapPos[root] = -1;
    if (this.heap.length > 0) {
      this.heap[0] = last;
      this.heapPos[last] = 0;
      this.heapPercolateDown(0);
    }
    return root;
  }
  pickBranchVar() {
    while (this.heap.length > 0) {
      const v = this.heap[0];
      if (this.assigns[v] !== 0) { this.heapRemoveRoot(); continue; }
      return v;
    }
    return -1;
  }
  // Learned-clause database reduction. Runs only when the database grows
  // past dbLimit (which itself rises after every reduction), spares glue
  // clauses (LBD <= 2) and clauses that currently imply a trail literal,
  // and marks victims deleted in place — their watch entries are dropped
  // lazily the next time propagation walks past them.
  reduceDB() {
    const locked = new Set();
    for (let i = 0; i < this.trail.length; i++) {
      const r = this.reason[this.trail[i] >> 1];
      if (r >= 0) locked.add(r);
    }
    const cand = [];
    for (let cid = 0; cid < this.clauseOff.length; cid++) {
      if (this.clauseLBD[cid] > 2 && this.clauseLen[cid] > 0 && !locked.has(cid)) cand.push(cid);
    }
    // worst first: higher LBD, then lower activity
    cand.sort((a, b) => (this.clauseLBD[b] - this.clauseLBD[a]) || (this.clauseAct[a] - this.clauseAct[b]));
    let excess = this.learntCount - this.dbLimit;
    for (const cid of cand) {
      if (excess <= 0) break;
      this.clauseLen[cid] = 0;
      this.clauseLBD[cid] = -2;
      this.learntCount--;
      excess--;
    }
    this.dbLimit = Math.min(80_000, Math.floor(this.dbLimit * 1.15) + 1000);
    // Schedule the next reduction well above the current size, whatever
    // this pass managed to delete: reduceDB must stay an occasional,
    // amortized operation, never a per-conflict rescan.
    this.reduceAt = this.learntCount + Math.max(10_000, this.learntCount >> 2);
  }
  // Returns 1 SAT, -1 UNSAT, 0 UNKNOWN (conflict budget exhausted).
  search(conflictBudget) {
    if (this.binAdj) this.freezeAdjacency();
    if (!this.ok) return -1; // UNSAT at level 0
    let conflictsAtRestart = 0;
    const lbdWindow = new Float64Array(50);
    let lbdWindowSum = 0, lbdWindowLen = 0, lbdWindowPos = 0;
    let globalLbdSum = 0, globalLbdCount = 0;
    while (true) {
      const confl = this.propagate();
      if (confl >= 0) {
        this.conflicts++;
        if (this.conflicts > conflictBudget) return 0; // UNKNOWN (budget)
        if (this.decisionLevel() === 0) return -1; // UNSAT
        const r = this.analyse(confl);
        if (lbdWindowLen === 50) lbdWindowSum -= lbdWindow[lbdWindowPos];
        else lbdWindowLen++;
        lbdWindow[lbdWindowPos] = r.lbd;
        lbdWindowSum += r.lbd;
        lbdWindowPos = (lbdWindowPos + 1) % 50;
        globalLbdSum += r.lbd;
        globalLbdCount++;
        this.backtrack(r.backLevel);
        const cid = this.addLearned(this._learnt, r.len, r.lbd);
        if (cid === -1 && !this.ok) return -1;
        if (r.len > 1) this.enqueue(this._learnt[0], cid);
        this.varInc *= 1 / 0.95; // decay: the increment grows
        this.clauseInc *= 1 / 0.999;
        if (this.learntCount >= this.reduceAt) this.reduceDB();
      } else {
        // Restart policy (hybrid, tuned on the practice set): a
        // Glucose-style trigger — the recent 50-conflict LBD average runs
        // above RESTART_FACTOR times the global average — combined with a
        // Luby-sequence cap (unit 100 conflicts) on the length of a run
        // between restarts. Either mechanism alone is measurably worse on
        // these instances; together they cut both conflicts and the watch
        // traffic per conflict.
        let restart = false;
        const sinceRestart = this.conflicts - conflictsAtRestart;
        if (sinceRestart >= 100 && lbdWindowLen === 50 && globalLbdCount > 0) {
          const recentAvg = lbdWindowSum / 50;
          const globalAvg = globalLbdSum / globalLbdCount;
          if (recentAvg > RESTART_FACTOR * globalAvg) restart = true;
        }
        const lubySeq = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8];
        if (sinceRestart >= lubySeq[this.restartCount % lubySeq.length] * 100) restart = true;
        if (restart) {
          conflictsAtRestart = this.conflicts;
          this.restartCount++;
          this.backtrack(0);
          continue;
        }
        let v = this.pickBranchVar();
        if (v === -1) {
          // The decision set is exhausted but variables remain unassigned
          // (not expected for the block-start encoding — cells are forced
          // by propagation — but never declare SAT over a partial model).
          for (let cand = 1; cand <= this.n; cand++) {
            if (this.assigns[cand] === 0) { v = cand; break; }
          }
          if (v === -1) return 1; // SAT
        }
        this.decisions++;
        this.newDecisionLevel();
        const ph = this.phase[v] !== 0 ? this.phase[v] : -1;
        this.enqueue(ph === 1 ? 2 * v : 2 * v + 1, -1);
      }
    }
  }
  model() {
    const out = new Int8Array(this.n + 1);
    for (let v = 1; v <= this.n; v++) out[v] = this.assigns[v];
    return out;
  }
}

// Restart aggressiveness for the Glucose-style LBD test in CDCL.search:
// restart when the recent 50-conflict LBD average exceeds this factor of
// the global average (with a hard cap of 8000 conflicts between restarts).
const RESTART_FACTOR = 1.25;

// Block-start encoding of one puzzle (unchanged from v2). For every line,
// one boolean variable per feasible start position of each block; clauses
// enforce exactly one start per block, block separation, start -> covered
// cells filled, start -> neighbouring gap cells empty, and filled cell ->
// covered by some block of the line. The v4 solver additionally receives
// the set of block-start variables as its branching set. Returns
// {res, grid, conflicts}: res 1 = SAT (grid is a full assignment of
// FILLED/EMPTY), 0 = budget exhausted, -1 = UNSAT.
const SAT_L = (v, neg) => 2 * v + (neg ? 1 : 0);
function solveWithSAT(W, H, rowClues, colClues, conflictBudget) {
  const cellVar = (x, y) => y * W + x + 1;
  let nextVar = W * H + 1;
  const clauses = [];
  const linesArr = [];
  for (let y = 0; y < H; y++) linesArr.push({ cells: Array.from({ length: W }, (_, x) => cellVar(x, y)), clue: rowClues[y] });
  for (let x = 0; x < W; x++) linesArr.push({ cells: Array.from({ length: H }, (_, y) => cellVar(x, y)), clue: colClues[x] });
  for (const { cells, clue } of linesArr) {
    const n = cells.length, k = clue.length;
    if (k === 0) { for (const c of cells) clauses.push([SAT_L(c, true)]); continue; }
    const suffixMin = new Array(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    const starts = [];
    let before = 0;
    for (let j = 0; j < k; j++) {
      const lst = [];
      const hi = n - suffixMin[j];
      for (let i = before; i <= hi; i++) lst.push([i, nextVar++]);
      starts.push(lst);
      before += clue[j] + 1;
    }
    for (let j = 0; j < k; j++) {
      clauses.push(starts[j].map(([, v]) => SAT_L(v, false)));
      const vs = starts[j].map(([, v]) => v);
      for (let a = 0; a < vs.length; a++) for (let b = a + 1; b < vs.length; b++)
        clauses.push([SAT_L(vs[a], true), SAT_L(vs[b], true)]);
    }
    for (let j = 0; j < k - 1; j++) {
      const minNext = clue[j] + 1;
      for (const [i, v] of starts[j]) for (const [i2, v2] of starts[j + 1])
        if (i2 < i + minNext) clauses.push([SAT_L(v, true), SAT_L(v2, true)]);
    }
    const covering = Array.from({ length: n }, () => []);
    for (let j = 0; j < k; j++) {
      const lenj = clue[j];
      for (const [i, v] of starts[j]) {
        for (let c = i; c < i + lenj; c++) { clauses.push([SAT_L(v, true), SAT_L(cells[c], false)]); covering[c].push(v); }
        if (i > 0) clauses.push([SAT_L(v, true), SAT_L(cells[i - 1], true)]);
        if (i + lenj < n) clauses.push([SAT_L(v, true), SAT_L(cells[i + lenj], true)]);
      }
    }
    for (let c = 0; c < n; c++) clauses.push([SAT_L(cells[c], true), ...covering[c].map((v) => SAT_L(v, false))]);
  }
  const isDecision = new Uint8Array(nextVar);
  for (let v = W * H + 1; v < nextVar; v++) isDecision[v] = 1;
  const solver = new CDCL(nextVar - 1, isDecision);
  for (const cl of clauses) solver.addClause(cl);
  const res = solver.search(conflictBudget);
  let grid = null;
  if (res === 1) {
    const m = solver.model();
    grid = new Int8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) grid[y * W + x] = m[cellVar(x, y)] === 1 ? FILLED : EMPTY;
  }
  return { res, grid, conflicts: solver.conflicts, props: solver.propagations };
}

// Defensive check: a SAT grid is only accepted if every row and column's
// run lengths match its clue exactly (the checker awards points for any
// such grid). Anything else falls back to a valid-format empty grid.
function gridSatisfies(W, H, rowClues, colClues, grid) {
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const runsOf = (get, n) => {
    const out = [];
    let r = 0;
    for (let i = 0; i < n; i++) { if (get(i) === FILLED) r++; else if (r) { out.push(r); r = 0; } }
    if (r) out.push(r);
    return out;
  };
  for (let y = 0; y < H; y++) if (!eq(runsOf((x) => grid[y * W + x], W), rowClues[y])) return false;
  for (let x = 0; x < W; x++) if (!eq(runsOf((y) => grid[y * W + x], H), colClues[x])) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Main: read every instance, budget work across the set by puzzle area.
// Puzzles below BIG_AREA go through the classic DP/probing/DFS solver with
// the rolling step pool; the largest tier is deferred to a second pass
// through the CDCL solver (ascending area, one shared conflict pool), so
// the most tractable large puzzles are attempted first and the total SAT
// work is bounded by a deterministic counter, never by a clock.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

function writeSolution(p, grid) {
  const out = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), out.join('\n') + '\n');
}

const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')) }));
const totalArea = puzzles.reduce((a, p) => a + p.W * p.H, 0) || 1;
// Deterministic global work budget for the classic solver, split by area.
// Tuned so the classic tier finishes in roughly a third of the 60 s wall
// (the grader's sandbox can run much slower than a local machine).
const TOTAL_STEPS = 460_000;
const TOTAL_NODES = 120_000;
// Area at which a puzzle is routed to the CDCL solver instead of the
// classic one. Below it, propagation + probing + DFS solve reliably; at
// or above it, they deduce almost nothing on dense instances.
const BIG_AREA = 2500;
// Deterministic conflict budget for the whole SAT tier, shared as a pool
// with a per-puzzle cap. Sized from the practice set: the v4 core solves
// the cheapest large instance in ~165k conflicts (~38 s), the classic tier
// needs ~4 s, and the remaining large instances are far beyond any budget
// that fits the wall — so the pool concentrates on the first (smallest)
// large puzzle and leaves only a token remainder for the rest, keeping the
// whole set's worst case bounded by the same deterministic counter.
const SAT_TOTAL_CONFLICTS = 175_000;
const SAT_PER_PUZZLE_CONFLICTS = 185_000;
let stepsLeft = TOTAL_STEPS;
let areaLeft = totalArea;
const bigPuzzles = [];
for (const p of puzzles) {
  const area = p.W * p.H;
  const share = area / totalArea;
  const areaShareOfLeft = area / areaLeft;
  areaLeft -= area;
  if (area >= BIG_AREA) { bigPuzzles.push(p); continue; }
  // Rolling pool: a puzzle may use a boosted share of what is left, so work
  // the easy puzzles saved flows to the harder ones behind them.
  const steps = Math.min(stepsLeft, Math.max(30_000, Math.floor(stepsLeft * areaShareOfLeft * 2.4)));
  const budget = {
    steps,
    nodes: Math.max(2_000, Math.floor(TOTAL_NODES * share)),
    probes: steps,
  };
  // Crash safety: whatever goes wrong inside one puzzle's solve, still
  // write a correctly-sized valid-format grid for it and continue.
  let grid, used = 0;
  try {
    ({ grid, used } = solvePuzzle(p.W, p.H, p.rows, p.cols, budget));
  } catch {
    grid = new Int8Array(area).fill(EMPTY);
  }
  stepsLeft -= Math.min(used, steps);
  writeSolution(p, grid);
}
// Second pass: the largest tier via CDCL, ascending area (ties by id).
bigPuzzles.sort((a, b) => (a.W * a.H - b.W * b.H) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
let satLeft = SAT_TOTAL_CONFLICTS;
for (const p of bigPuzzles) {
  // Default: a valid-format empty grid (scores 0, same as any partial grid).
  let grid = new Int8Array(p.W * p.H).fill(EMPTY);
  const cap = Math.min(SAT_PER_PUZZLE_CONFLICTS, satLeft);
  if (cap > 0) {
    try {
      const r = solveWithSAT(p.W, p.H, p.rows, p.cols, cap);
      satLeft -= r.conflicts;
      if (r.res === 1 && r.grid && gridSatisfies(p.W, p.H, p.rows, p.cols, r.grid)) grid = r.grid;
    } catch { /* keep the empty grid */ }
  }
  writeSolution(p, grid);
}
