// Nonogram solver — entry for nonogram-solver-01-run-20261202 (@mcfury).
// v2: v1 + belief-propagation-guided DFS for the medium/large tiers.
// v3: v2 + sweep-30 near-miss attempt + root limited-discrepancy attempt
// (see solvePuzzleBP; beliefs still never fix a cell).
//
// Strategy (written from scratch for this entry):
//   1. Exact line solving: for each row/column, a forward/backward DP over the
//      block clues enumerates which placements are still consistent with the
//      known cells, and forces every cell that agrees across all placements.
//   2. Propagation to a fixed point over dirty rows/columns.
//   3. Probing: when propagation stalls, try every unknown cell both ways
//      (on copies, with incremental propagation); a value that contradicts
//      is ruled out, and cells both trials agree on are fixed.
//   4. Depth-first search over the remaining unknowns, branching on the first
//      unknown cell of the line with the fewest unknowns, filled first.
//   5. Deterministic work budgets only (counted in line solves / search nodes),
//      never the wall clock, so two executions write identical bytes.
//   6. If a puzzle exhausts its budget unsolved, the best partial grid seen
//      (unknowns written as empty) is still emitted in the required format,
//      so every instance is always answered.
//
// v2 addition (medium/large tiers only, area > 1200 — the 40-50 and 60-70
// tiers where v1 solved 0-1 of 6): before searching, run loopy belief
// propagation (sum-product on the row/column factor graph; exact cavity
// marginals from a log-space forward/backward DP per line, messages damped
// in logit space, fixed 60 sweeps, deterministic) on the propagated-but-
// stuck grid. The beliefs NEVER fix a cell (no hard locking: loopy BP is
// overconfident and one wrong locked cell poisons the grid); they only
// ORDER the search:
//   attempt 1 ("margin"): branch on the line whose best placement beats its
//     second-best by the largest log-likelihood margin under the beliefs;
//     when the best margin is small (< 5) the top placement is a coin flip,
//     so fall back to branching on the single most extreme-belief cell.
//   attempt 2 ("place", only if attempt 1 fails): the v1 placement branch,
//     but each line's placements are tried in order of BP agreement.
//
// v3 addition (large tier only, area > 1200; same no-hard-locking rule —
// beliefs only ORDER the search, never fix a cell):
//   attempt 3 ("sweep-30", only when the best partial grid after attempts
//     1-2 has bestUnknown <= 10): a fresh BP run of 30 sweeps instead of 60
//     (beliefs are sweep-count sensitive — 30 sweeps solved practice-i008
//     in research where 60 failed), then margin branching under the
//     30-sweep beliefs. Fires only on near-miss puzzles, so it costs
//     almost nothing elsewhere.
//   (MEASURED AND REMOVED: a 4th "lds" attempt — margin branching with the
//     top two root placements swapped — converted 0/14 unsolved puzzles
//     across 9 sets while adding 30k line solves per failure and pushing
//     worst wall to 30.65 s / 51% of budget. See BUILD_LOG-v3.md.)
// Probing inside the guided search runs only when unknowns <= 300 (probing
// a 4,000-unknown root burns the whole budget in a few nodes).
// Small puzzles (area <= 1200) keep the exact v1 path: they solve in a
// handful of nodes and need no BP.
//
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR, for local runs)
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one '#' / '.'
//         line per row, '#' = filled, '.' = empty.
//
// Node 22 runs this file as main.ts (plain JavaScript, no TypeScript syntax,
// only node:fs / node:path builtins, nothing installed).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Probing runs at the first 40 search nodes of a puzzle (measured: it is
// what solves the medium tier; deeper nodes branch instead).

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Shared scratch buffers for the line solver (single-threaded, no
// reentrancy): avoids allocating several typed arrays per line solve.
const MAXL = 128;
const MAXK = 64;
const SCR = {
  emptyBefore: new Int32Array(MAXL + 1),
  filledBefore: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 2)),
  canEmpty: new Uint8Array(MAXL),
  fillCover: new Int32Array(MAXL + 1),
  rowBuf: new Int8Array(MAXL),
  rowOut: new Int8Array(MAXL),
  colBuf: new Int8Array(MAXL),
  colOut: new Int8Array(MAXL),
};

// ---------------------------------------------------------------------------
// Exact line solver.
// solveLineInto(line, clue, out) -> true if at least one placement fits,
// writing into out the cells forced by ALL placements (UNKNOWN where the
// placements disagree); false on contradiction. `line` is an Int8Array view
// of length L with UNKNOWN/FILLED/EMPTY cells.
// ---------------------------------------------------------------------------
function solveLineInto(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = SCR.emptyBefore;
  const filledBefore = SCR.filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] > 0;
  const hasFilled = (a, b) => filledBefore[b] - filledBefore[a] > 0;

  // fwd[j][i]: first j blocks fit inside cells [0, i).
  const W = L + 1;
  const fwd = SCR.fwd;
  // The DP reads boundary cells it never writes (fwd[j][0], bwd[j][L],
  // bwd[j][L+1]); the shared scratch holds stale values there, so zero
  // just those cells instead of the whole region.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 0; j < k; j++) { SCR.bwd[j * (L + 2) + L] = 0; SCR.bwd[j * (L + 2) + L + 1] = 0; }
  for (let i = 0; i <= L; i++) fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && !hasEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  const bwd = SCR.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && !hasEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  const canEmpty = SCR.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { canEmpty[c] = 0; continue; }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) { ce = 1; break; }
    }
    canEmpty[c] = ce;
  }
  const fillCover = SCR.fillCover;
  for (let c = 0; c <= L; c++) fillCover[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (hasEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillCover[s]++;
      fillCover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillCover[c];
    const canFill = run > 0;
    const canE = canEmpty[c] === 1;
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    if (line[c] === EMPTY) { out[c] = EMPTY; continue; }
    if (!canFill && !canE) return false;
    out[c] = canFill && !canE ? FILLED : !canFill && canE ? EMPTY : UNKNOWN;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point.
// propagate(puzzle, grid, work) mutates grid; returns 'solved' | 'stuck' |
// 'contradiction'. `work` is a {lineSolves} counter (deterministic budget).
// ---------------------------------------------------------------------------
function propagate(puzzle, grid, work, dirtyRowsIn = null, dirtyColsIn = null, maxPasses = Infinity) {
  const { width: W, height: H, rows, cols } = puzzle;
  // Only the lines that may have changed need solving: at the root every
  // line is dirty; in a search child only the branched cell's row/column.
  const rowDirty = dirtyRowsIn ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyColsIn ?? new Uint8Array(W).fill(1);
  // Views of exactly the line length: solveLineInto keys off line.length,
  // and the shared buffers are MAXL long (a full-length view would solve a
  // 128-cell line and force almost nothing).
  const rowBuf = SCR.rowBuf.subarray(0, W);
  const rowOut = SCR.rowOut.subarray(0, W);
  const colBuf = SCR.colBuf.subarray(0, H);
  const colOut = SCR.colOut.subarray(0, H);
  let passes = 0;
  for (;;) {
    if (passes >= maxPasses) {
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
      return verify(puzzle, grid) ? 'solved' : 'contradiction';
    }
    passes++;
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.lineSolves++;
      if (!solveLineInto(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== UNKNOWN && rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.lineSolves++;
      if (!solveLineInto(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== UNKNOWN && colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Pick the branch cell: first unknown cell of the row/column with the
// fewest unknown cells (> 0). Deterministic: rows scanned before columns,
// ties keep the earliest line.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Full probing on a propagated-but-stuck grid (mutated in place).
// Every unknown cell, in scan order, is tried FILLED and EMPTY on copies
// with propagation to a fixpoint: a value that contradicts is ruled out
// (the other trial's grid is kept), and cells both trials agree on are
// fixed. Repeats until a full pass moves nothing. Returns 'solved' |
// 'stuck' | 'contradiction' | 'budget'. Bounded by the shared work budget
// (line solves), so it is deterministic. The pass is deliberately NOT
// restarted after a fix (and NOT capped per call): restarting re-tries
// cells that already failed, and capping fragments the pass across search
// nodes, both of which cost far more work than letting one pass run to
// completion (measured on the practice set).
function probe(puzzle, grid, work, budget) {
  const { width: W, height: H } = puzzle;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.lineSolves > budget) return 'budget';
      const trials = [];
      let solvedGrid = null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const st = propagate(puzzle, g, work, dr, dc);
        if (st === 'solved') { solvedGrid = g; break; }
        trials.push({ status: st, grid: g });
        if (work.lineSolves > budget) return 'budget';
      }
      if (solvedGrid) { grid.set(solvedGrid); return 'solved'; }
      const [a, b] = trials;
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; continue; }
      if (b.status === 'contradiction') { grid.set(a.grid); moved = true; continue; }
      // Both trials consistent: fix cells they agree on.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const st = propagate(puzzle, grid, work);
        if (st !== 'stuck') return st;
        if (work.lineSolves > budget) return 'budget';
      }
    }
    if (!moved) return 'stuck';
  }
}

// Enumerate the placements of one line consistent with its known cells,
// up to `cap` placements (early exit when exceeded). Each placement is an
// Int8Array of FILLED/EMPTY of length L. Returns {list, capped}.
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const list = [];
  const cur = new Int8Array(L).fill(EMPTY);
  // suffixMin[j]: minimum cells needed for blocks j..k-1 (blocks + separators).
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (j, pos) => {
    if (list.length >= cap) return;
    if (j === k) {
      // pos is one past the separator after the last block (or 0 when there
      // are no blocks): the separator cell itself must hold no FILLED cell.
      const from = k === 0 ? 0 : pos - 1;
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      list.push(cur.slice());
      return;
    }
    const len = clue[j];
    const lastStart = L - suffixMin[j];
    for (let s = pos; s <= lastStart; s++) {
      // Gap [pos, s) must hold no FILLED cell; a FILLED cell there blocks
      // every later start too (the gap only grows).
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
      if (!ok) break;
      if (s > 0 && j > 0 && line[s - 1] === FILLED) continue;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j + 1 < k && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (list.length >= cap) return;
    }
  };
  rec(0, 0);
  return { list, capped: list.length >= cap };
}

// Choose the branch line: among the lines with the fewest unknowns, the one
// with the fewest consistent placements (capped). Returns
// {kind: 0 row | 1 col, idx, placements} or null to fall back to cell
// branching.
function chooseBranchLine(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ kind: 0, idx: y, n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ kind: 1, idx: x, n });
  }
  cands.sort((a, b) => a.n - b.n);
  const CAP = 300;
  let best = null;
  for (const c of cands.slice(0, 8)) {
    const L = c.kind === 0 ? W : H;
    const line = new Int8Array(L);
    if (c.kind === 0) {
      for (let x = 0; x < W; x++) line[x] = grid[c.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + c.idx];
    }
    const clue = c.kind === 0 ? rows[c.idx] : cols[c.idx];
    const { list, capped } = enumeratePlacements(line, clue, CAP);
    if (list.length <= 1) continue; // forced line: propagation should have set it
    if (!capped && (!best || list.length < best.placements.length)) {
      best = { kind: c.kind, idx: c.idx, placements: list };
      if (list.length === 2) break;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Belief propagation (v2, medium/large tiers only).
//
// Loopy BP (sum-product) on the row/column factor graph. Per line, the
// factor->cell messages are the EXACT cavity marginals from a log-space
// forward/backward DP over placements, with the other direction's messages
// as per-cell priors. Belief(cell) ∝ msgRow * msgCol; messages are damped
// in logit space (lambda = 0.5); a fixed 60 sweeps, no clock, no randomness,
// so the result is deterministic.
//
// lineCavity cost: the DP itself is O(k*L), and the per-cell filled
// marginals are computed in O(k*L) too, via per-block sliding-window
// logsumexp prefix sums (instead of rescanning every placement term per
// cell, O(k*L^2)). A term's log-weight is g + b + h (left DP + block +
// right DP); for one block, logF_j[c] is the logsumexp of the terms whose
// block covers c, i.e. starts s in [c-len+1, c]. With m_j the block's max
// term weight, prefix sums of exp(T[s] - m_j) give every window's sum in
// O(1). Terms more than ~745 log units below the block max underflow to 0
// in exp(); their contribution is below double precision anyway — except
// when a whole window underflows (sum < 1e-300), in which case that one
// cell falls back to the exact pairwise logaddexp scan. Verified against
// the unoptimized prototype: max |belief| difference < 1e-9.
// ---------------------------------------------------------------------------
const BP_NEG = -Infinity;
function bpLogaddexp(a, b) {
  if (a === BP_NEG) return b;
  if (b === BP_NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}
const bpClampP = (p) => (p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p);
const bpLogit = (p) => Math.log(bpClampP(p) / (1 - bpClampP(p)));
const bpSigmoid = (l) => 1 / (1 + Math.exp(-l));
// Scratch for lineCavity (single-threaded, no reentrancy), sized MAXL.
const BP_SCR = {
  pre1: new Float64Array(MAXL + 1),
  z1: new Int32Array(MAXL + 1),
  pre0: new Float64Array(MAXL + 1),
  z0: new Int32Array(MAXL + 1),
  fwd: new Float64Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Float64Array((MAXK + 1) * (MAXL + 1)),
  t: new Float64Array(MAXL),
  pref: new Float64Array(MAXL + 1),
  logE: new Float64Array(MAXL),
  logF: new Float64Array(MAXL),
  out: new Float64Array(MAXL),
};

// Exact cavity marginals of ONE line. clue: block lengths. lw0/lw1:
// Float64Array(L) log weights for empty/filled (fixed cells: -Inf on the
// forbidden side). fixed: Int8Array(L) 0/1/2. Returns Float64Array(L)
// P(cell filled | priors of the OTHER cells) (cavity: the cell's own prior
// is uniform), or null on contradiction.
function lineCavity(clue, lw0, lw1, fixed) {
  const L = lw0.length;
  const k = clue.length;
  const pre1 = BP_SCR.pre1;
  const z1 = BP_SCR.z1;
  const pre0 = BP_SCR.pre0;
  const z0 = BP_SCR.z0;
  // Boundary cells of the shared scratch (index 0, and the DP edges) are
  // never written by the loops below, so zero them explicitly on every
  // call — stale values from a previous line would corrupt the DP.
  pre1[0] = 0; z1[0] = 0; pre0[0] = 0; z0[0] = 0;
  for (let i = 0; i < L; i++) {
    pre1[i + 1] = pre1[i] + (lw1[i] === BP_NEG ? 0 : lw1[i]);
    z1[i + 1] = z1[i] + (lw1[i] === BP_NEG ? 1 : 0);
    pre0[i + 1] = pre0[i] + (lw0[i] === BP_NEG ? 0 : lw0[i]);
    z0[i + 1] = z0[i] + (lw0[i] === BP_NEG ? 1 : 0);
  }
  const block1 = (s, e) => (z1[e] - z1[s] > 0 ? BP_NEG : pre1[e] - pre1[s]);
  const suffix0 = (e) => (z0[L] - z0[e] > 0 ? BP_NEG : pre0[L] - pre0[e]);

  // fwd[j][i]: log weight, first j blocks in [0,i).
  const W1 = L + 1;
  const fwd = BP_SCR.fwd;
  const bwd = BP_SCR.bwd;
  for (let j = 1; j <= k; j++) fwd[j * W1] = BP_NEG;
  for (let j = 0; j < k; j++) bwd[j * W1 + L] = BP_NEG;
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] + lw0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1] + lw0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const b = block1(s, i);
        if (b !== BP_NEG) {
          const t = j === 1 ? fwd[s] + b : (s >= 1 ? fwd[(j - 1) * W1 + s - 1] + lw0[s - 1] + b : BP_NEG);
          v = bpLogaddexp(v, t);
        }
      }
      fwd[j * W1 + i] = v;
    }
  }
  if (fwd[k * W1 + L] === BP_NEG) return null;
  // bwd[j][i]: log weight, blocks j..k-1 in [i,L).
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = suffix0(i);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = lw0[i] + bwd[j * W1 + i + 1];
      const e = i + len;
      if (e <= L) {
        const b = block1(i, e);
        if (b !== BP_NEG) {
          const t = j === k - 1 ? b + suffix0(e) : (e < L ? b + lw0[e] + bwd[(j + 1) * W1 + e + 1] : BP_NEG);
          v = bpLogaddexp(v, t);
        }
      }
      bwd[j * W1 + i] = v;
    }
  }
  const out = BP_SCR.out;
  const T = BP_SCR.t;
  const P = BP_SCR.pref;
  const logE = BP_SCR.logE;
  const logF = BP_SCR.logF;
  // log P(c empty): sum_j fwd[j][c] + bwd[j][c+1].
  for (let c = 0; c < L; c++) {
    if (fixed[c] === FILLED) { out[c] = 1; continue; }
    if (fixed[c] === EMPTY) { out[c] = 0; continue; }
    let le = BP_NEG;
    for (let j = 0; j <= k; j++) le = bpLogaddexp(le, fwd[j * W1 + c] + bwd[j * W1 + c + 1]);
    logE[c] = le;
    logF[c] = BP_NEG;
  }
  // log P(c filled): per block, the terms whose block covers c are the
  // starts s in [c-len+1, c]; their logsumexp comes from prefix sums of
  // exp(T[s] - m_j) in O(1) per cell, so the whole line stays O(k*L).
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const nS = L - len + 1;
    let m = BP_NEG;
    for (let s = 0; s < nS; s++) {
      const b = block1(s, s + len);
      let t = BP_NEG;
      if (b !== BP_NEG) {
        const g = j === 0 ? fwd[s] : (s >= 1 ? fwd[j * W1 + s - 1] + lw0[s - 1] : BP_NEG);
        if (g !== BP_NEG) {
          const e = s + len;
          const h = j === k - 1 ? suffix0(e) : (e < L ? lw0[e] + bwd[(j + 1) * W1 + e + 1] : BP_NEG);
          if (h !== BP_NEG) t = g + b + h;
        }
      }
      T[s] = t;
      if (t > m) m = t;
    }
    if (m === BP_NEG) continue;
    P[0] = 0;
    for (let s = 0; s < nS; s++) P[s + 1] = P[s] + (T[s] === BP_NEG ? 0 : Math.exp(T[s] - m));
    for (let c = 0; c < L; c++) {
      if (fixed[c] !== UNKNOWN) continue;
      const a = c - len + 1 > 0 ? c - len + 1 : 0;
      const b = c < nS - 1 ? c : nS - 1;
      if (a > b) continue;
      const sum = P[b + 1] - P[a];
      let logFj;
      if (sum < 1e-300 || sum < 1e-6 * P[b + 1]) {
        // Whole window underflowed, or the prefix-sum difference lost too
        // much relative precision (cancellation): exact scan, O(len), rare.
        logFj = BP_NEG;
        for (let s = a; s <= b; s++) logFj = bpLogaddexp(logFj, T[s]);
      } else {
        logFj = m + Math.log(sum);
      }
      logF[c] = bpLogaddexp(logF[c], logFj);
    }
  }
  for (let c = 0; c < L; c++) {
    if (fixed[c] !== UNKNOWN) continue;
    const le = logE[c];
    const lf = logF[c];
    if (lf === BP_NEG && le === BP_NEG) return null; // contradiction
    out[c] = lf === BP_NEG ? 0 : le === BP_NEG ? 1 : 1 / (1 + Math.exp(le - (lf - lw1[c])));
  }
  return out;
}

// Belief propagation on one puzzle. grid: Int8Array, UNKNOWN/FILLED/EMPTY
// (fixed cells from exact propagation). `work` is the shared {lineSolves}
// counter: each lineCavity call is charged BP_WORK_PER_CALL line solves,
// so the global work cap still bounds the run's wall time. `sweeps`
// (default BP_SWEEPS = 60) lets v3 re-run BP with 30 sweeps for the
// near-miss attempt. Returns
// {belief, contradiction, sweeps, calls}.
const BP_SWEEPS = 60;
const BP_LAMBDA = 0.5;
const BP_WORK_PER_CALL = 2;
function runBP(puzzle, grid, work, sweeps = BP_SWEEPS) {
  const { width: W, height: H, rows, cols } = puzzle;
  const area = W * H;
  const belief = new Float64Array(area).fill(0.5);
  const msgR = new Float64Array(area).fill(0.5);
  const msgC = new Float64Array(area).fill(0.5);
  const logR = new Float64Array(area);
  const logC = new Float64Array(area);
  for (let i = 0; i < area; i++) {
    if (grid[i] === FILLED) { belief[i] = 1; msgR[i] = 1; msgC[i] = 1; }
    if (grid[i] === EMPTY) { belief[i] = 0; msgR[i] = 0; msgC[i] = 0; }
  }
  const lw0 = new Float64Array(MAXL);
  const lw1 = new Float64Array(MAXL);
  const fixed = new Int8Array(MAXL);
  let maxDelta = Infinity;
  let done = 0;
  let contradiction = false;
  let calls = 0;
  for (let sw = 0; sw < sweeps; sw++) {
    done = sw + 1;
    for (let y = 0; y < H && !contradiction; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] === FILLED) { lw0[x] = BP_NEG; lw1[x] = 0; fixed[x] = FILLED; }
        else if (grid[i] === EMPTY) { lw0[x] = 0; lw1[x] = BP_NEG; fixed[x] = EMPTY; }
        else { lw0[x] = Math.log(1 - bpClampP(msgC[i])); lw1[x] = Math.log(bpClampP(msgC[i])); fixed[x] = UNKNOWN; }
      }
      const Pc = lineCavity(rows[y], lw0.subarray(0, W), lw1.subarray(0, W), fixed.subarray(0, W));
      calls++;
      if (!Pc) { contradiction = true; break; }
      // lineCavity returns the shared BP_SCR.out buffer: copy the values
      // out before the next call reuses it.
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const nl = bpLogit(Pc[x]);
        logR[i] = BP_LAMBDA * nl + (1 - BP_LAMBDA) * bpLogit(msgR[i]);
        msgR[i] = bpSigmoid(logR[i]);
      }
    }
    if (contradiction) break;
    for (let x = 0; x < W && !contradiction; x++) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] === FILLED) { lw0[y] = BP_NEG; lw1[y] = 0; fixed[y] = FILLED; }
        else if (grid[i] === EMPTY) { lw0[y] = 0; lw1[y] = BP_NEG; fixed[y] = EMPTY; }
        else { lw0[y] = Math.log(1 - bpClampP(msgR[i])); lw1[y] = Math.log(bpClampP(msgR[i])); fixed[y] = UNKNOWN; }
      }
      const Pc = lineCavity(cols[x], lw0.subarray(0, H), lw1.subarray(0, H), fixed.subarray(0, H));
      calls++;
      if (!Pc) { contradiction = true; break; }
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const nl = bpLogit(Pc[y]);
        logC[i] = BP_LAMBDA * nl + (1 - BP_LAMBDA) * bpLogit(msgC[i]);
        msgC[i] = bpSigmoid(logC[i]);
      }
    }
    if (contradiction) break;
    maxDelta = 0;
    for (let i = 0; i < area; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = (msgR[i] * msgC[i]) / (msgR[i] * msgC[i] + (1 - msgR[i]) * (1 - msgC[i]));
      const d = Math.abs(b - belief[i]);
      if (d > maxDelta) maxDelta = d;
      belief[i] = b;
    }
    if (maxDelta < 1e-4) break;
  }
  work.lineSolves += calls * BP_WORK_PER_CALL;
  return { belief, contradiction, sweeps: done, calls };
}

// ---------------------------------------------------------------------------
// BP-guided DFS (v2). Same skeleton as the v1 search, but the branch
// function is guided by root BP beliefs, and probing runs only when the
// grid has few unknowns left (probe-max 300).
// ---------------------------------------------------------------------------
const BP_PROBE_MAX = 300;
const BP_MARGIN_MIN = 5;
const BP_MARGIN_CANDS = 12;
const BP_ATTEMPT_BUDGET = 30000;

function dfsGuided(puzzle, grid0, work, budget, branch) {
  const { width: W, height: H } = puzzle;
  let best = grid0.slice();
  let bestUnknown = countUnknown(grid0);
  const consider = (g) => {
    const u = countUnknown(g);
    if (u < bestUnknown) { bestUnknown = u; best = g.slice(); }
  };
  const stack = [{ grid: grid0.slice(), drows: null, dcols: null }];
  let solved = null;
  let nodes = 0;
  while (stack.length > 0) {
    if (work.lineSolves > budget) break;
    const e0 = stack.pop();
    const g = e0.grid;
    nodes++;
    let dr = null;
    let dc = null;
    if (e0.drows) {
      dr = new Uint8Array(H);
      dc = new Uint8Array(W);
      for (const r of e0.drows) dr[r] = 1;
      for (const c of e0.dcols) dc[c] = 1;
    }
    const st = propagate(puzzle, g, work, dr, dc);
    if (st === 'solved') { solved = g; break; }
    if (st === 'contradiction' || work.lineSolves > budget) continue;
    consider(g);
    if (nodes <= 40 && countUnknown(g) <= BP_PROBE_MAX) {
      const ps = probe(puzzle, g, work, budget);
      if (ps === 'solved') { solved = g; break; }
      if (ps === 'contradiction' || ps === 'budget') continue;
      consider(g);
      const st2 = propagate(puzzle, g, work);
      if (st2 === 'solved') { solved = g; break; }
      if (st2 === 'contradiction' || work.lineSolves > budget) continue;
      consider(g);
    }
    for (const child of branch(puzzle, g)) stack.push(child);
  }
  return { solved: solved !== null, grid: solved ?? best, nodes, bestUnknown };
}

// Most-extreme-belief unknown cell, most-likely value first. Safe branch:
// a wrong belief here only costs a backtrack, never correctness.
function branchCellGuided(puzzle, g, belief) {
  const { width: W } = puzzle;
  let best = -1;
  let bestScore = -1;
  for (let i = 0; i < g.length; i++) {
    if (g[i] !== UNKNOWN) continue;
    const s = Math.abs(belief[i] - 0.5);
    if (s > bestScore) { bestScore = s; best = i; }
  }
  if (best < 0) return [];
  const out = [];
  const first = belief[best] >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const v of [second, first]) { // pushed second-first so `first` pops first
    const child = g.slice();
    child[best] = v;
    out.push({ grid: child, drows: [(best / W) | 0], dcols: [best % W] });
  }
  return out;
}

function placeChildren(puzzle, g, kind, idx, placements) {
  const { width: W, height: H } = puzzle;
  const out = [];
  for (let k = placements.length - 1; k >= 0; k--) { // worst first on stack
    const pl = placements[k];
    const child = g.slice();
    const drows = [];
    const dcols = [];
    if (kind === 0) {
      for (let x = 0; x < W; x++) {
        if (child[idx * W + x] !== pl[x]) { child[idx * W + x] = pl[x]; dcols.push(x); }
      }
      drows.push(idx);
    } else {
      for (let y = 0; y < H; y++) {
        if (child[y * W + idx] !== pl[y]) { child[y * W + idx] = pl[y]; drows.push(y); }
      }
      dcols.push(idx);
    }
    out.push({ grid: child, drows, dcols });
  }
  return out;
}

// Score one line's placements by BP agreement (sum log-likelihood under
// the root beliefs). Returns placements sorted best-first.
function scorePlacements(puzzle, g, kind, idx, list, belief) {
  const { width: W } = puzzle;
  const L = kind === 0 ? W : puzzle.height;
  const scored = list.map((pl) => {
    let s = 0;
    for (let c = 0; c < L; c++) {
      const b = bpClampP(belief[kind === 0 ? idx * W + c : c * W + idx]);
      s += pl[c] === FILLED ? Math.log(b) : Math.log(1 - b);
    }
    return { pl, s };
  });
  scored.sort((a, b) => b.s - a.s);
  return scored;
}

// Attempt 2 ("place"): v1 placement branch, placements ordered by BP.
function branchPlaceGuided(puzzle, g, belief) {
  const br = chooseBranchLine(puzzle, g);
  if (!br) return branchCellGuided(puzzle, g, belief);
  const scored = scorePlacements(puzzle, g, br.kind, br.idx, br.placements, belief);
  return placeChildren(puzzle, g, br.kind, br.idx, scored.map((x) => x.pl));
}

// Attempt 1 ("margin"): among the most-constrained lines, pick the one
// whose BEST placement beats its SECOND-best by the largest log-likelihood
// margin under the BP beliefs. A small margin means the top placement is
// a coin flip; below BP_MARGIN_MIN fall back to a safe cell branch.
function branchMarginGuided(puzzle, g, belief) {
  const { width: W, height: H, rows, cols } = puzzle;
  const cands = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ kind: 0, idx: y, n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ kind: 1, idx: x, n });
  }
  cands.sort((a, b) => a.n - b.n);
  let best = null;
  for (const c of cands.slice(0, BP_MARGIN_CANDS)) {
    const L = c.kind === 0 ? W : H;
    const line = new Int8Array(L);
    if (c.kind === 0) {
      for (let x = 0; x < W; x++) line[x] = g[c.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = g[y * W + c.idx];
    }
    const clue = c.kind === 0 ? rows[c.idx] : cols[c.idx];
    const { list, capped } = enumeratePlacements(line, clue, 300);
    if (capped || list.length <= 1) continue;
    const scored = scorePlacements(puzzle, g, c.kind, c.idx, list, belief);
    const margin = scored[0].s - scored[1].s;
    if (!best || margin > best.margin) {
      best = { kind: c.kind, idx: c.idx, placements: scored.map((x) => x.pl), margin };
    }
  }
  if (!best || best.margin < BP_MARGIN_MIN) return branchCellGuided(puzzle, g, belief);
  return placeChildren(puzzle, g, best.kind, best.idx, best.placements);
}

// ---------------------------------------------------------------------------
// Solver for one puzzle. Budgets are deterministic work counts, scaled by
// puzzle area, never by the clock.
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle, globalWork) {
  const { width: W, height: H } = puzzle;
  const area = W * H;
  if (area > 1200) return solvePuzzleBP(puzzle, globalWork);
  // Small tier: the exact v1 path (solves in a handful of nodes).
  // Work budget in line solves, counted on a counter shared by the whole
  // run: the medium tier (40-50 a side) is where probing wins puzzles, so
  // it gets the most; the large tier (60-70) is not winnable at any budget
  // that fits the wall, so it fails fast. The global cap bounds the whole
  // run's wall time (see main loop): even if every puzzle burned its full
  // allowance, the run stays well inside the 60 s wall.
  const allowance = area <= 600 ? 20000 : 40000;
  const budget = Math.min(globalWork.lineSolves + allowance, GLOBAL_LINE_SOLVE_CAP);
  const work = globalWork;
  const grid = new Int8Array(area);
  let best = null; // best (fewest unknowns) propagated grid seen
  let bestUnknown = Infinity;

  const consider = (g) => {
    const u = countUnknown(g);
    if (u < bestUnknown) { bestUnknown = u; best = g.slice(); }
  };

  // Depth-first search with propagation + probing at every node.
  // Iterative explicit stack keeps memory bounded and order deterministic.
  const stack = [{ grid, drows: null, dcols: null }];
  let solved = null;
  let nodes = 0;
  while (stack.length > 0) {
    if (work.lineSolves > budget) break;
    const entry = stack.pop();
    const g = entry.grid;
    nodes++;
    let dr = null;
    let dc = null;
    if (entry.drows) {
      dr = new Uint8Array(H);
      dc = new Uint8Array(W);
      for (const r of entry.drows) dr[r] = 1;
      for (const c of entry.dcols) dc[c] = 1;
    }
    const st = propagate(puzzle, g, work, dr, dc);
    if (st === 'solved') { solved = g; break; }
    if (st === 'contradiction' || work.lineSolves > budget) continue;
    consider(g);
    // Probe once at this node: it often finishes the puzzle outright or
    // fixes many cells before branching. Skip probing deep in the tree
    // (nodes > 40) to keep the node budget for branching.
    let status = 'stuck';
    if (nodes <= 40) {
      status = probe(puzzle, g, work, budget);
      if (status === 'solved') { solved = g; break; }
      if (status === 'contradiction' || status === 'budget') continue;
      consider(g);
      // Probe trials use shallow propagation, so the grid may no longer be
      // at a fixpoint: re-propagate fully before branching.
      const st2 = propagate(puzzle, g, work);
      if (st2 === 'solved') { solved = g; break; }
      if (st2 === 'contradiction' || work.lineSolves > budget) continue;
      consider(g);
    }
    // Branch on whole-line placements of the most constrained line: each
    // child fixes an entire row/column, so propagation prunes hard.
    const br = chooseBranchLine(puzzle, g);
    if (br) {
      for (let pi = br.placements.length - 1; pi >= 0; pi--) {
        const child = g.slice();
        const pl = br.placements[pi];
        const drows = [];
        const dcols = [];
        if (br.kind === 0) {
          for (let x = 0; x < W; x++) {
            if (child[br.idx * W + x] !== pl[x]) { child[br.idx * W + x] = pl[x]; dcols.push(x); }
          }
          drows.push(br.idx);
        } else {
          for (let y = 0; y < H; y++) {
            if (child[y * W + br.idx] !== pl[y]) { child[y * W + br.idx] = pl[y]; drows.push(y); }
          }
          dcols.push(br.idx);
        }
        stack.push({ grid: child, drows, dcols });
      }
    } else {
      // Fallback: branch on one cell of the line with the fewest unknowns.
      const cell = branchCell(puzzle, g);
      if (cell < 0) continue; // no unknowns but not verified: dead end
      for (const v of [EMPTY, FILLED]) {
        const child = g.slice();
        child[cell] = v;
        stack.push({ grid: child, drows: [(cell / W) | 0], dcols: [cell % W] });
      }
    }
  }

  const out = solved ?? best ?? grid;
  return { grid: out, solved: solved !== null, work: work.lineSolves, nodes, bestUnknown };
}

// Medium/large tiers (area > 1200): BP-guided DFS. Root propagation first;
// if it stalls, one BP run (charged to the shared work counter), then two
// guided attempts sharing the root beliefs — "margin" first, "place" if
// the first fails. v3 adds, only when still unsolved AND the best partial
// grid is a near-miss (bestUnknown <= BP_NEAR_MISS_MAX): attempt 3
// ("sweep-30" — a fresh 30-sweep BP run, then margin branching under
// those beliefs). Each attempt gets BP_ATTEMPT_BUDGET line solves from
// the shared counter, capped by the global cap, so the whole run's wall
// stays bounded. Returns the solved grid, else the fewest-unknown grid
// seen across all attempts.
const BP_SWEEP30 = 30;
const BP_NEAR_MISS_MAX = 10;
function solvePuzzleBP(puzzle, globalWork) {
  const { width: W, height: H } = puzzle;
  const area = W * H;
  const work = globalWork;
  const grid = new Int8Array(area);
  const st0 = propagate(puzzle, grid, work);
  if (st0 === 'solved') return { grid, solved: true, work: work.lineSolves, nodes: 0, bestUnknown: 0 };
  if (st0 === 'contradiction') return { grid, solved: false, work: work.lineSolves, nodes: 0, bestUnknown: area };
  const bp = runBP(puzzle, grid, work);
  if (bp.contradiction) {
    // BP should never contradict a propagated-stuck grid; if it does,
    // fall back to the plain v1 search with a small allowance.
    return solvePuzzlePlain(puzzle, globalWork, grid);
  }
  const belief = bp.belief;
  let best = grid.slice();
  let bestUnknown = countUnknown(grid);
  let nodes = 0;
  const runAttempt = (branch) => {
    if (work.lineSolves >= GLOBAL_LINE_SOLVE_CAP) return null;
    const budget = Math.min(work.lineSolves + BP_ATTEMPT_BUDGET, GLOBAL_LINE_SOLVE_CAP);
    const r = dfsGuided(puzzle, grid, work, budget, branch);
    nodes += r.nodes;
    if (r.bestUnknown < bestUnknown) { bestUnknown = r.bestUnknown; best = r.grid; }
    return r;
  };
  // Attempt 1: margin under 60-sweep beliefs.
  let r = runAttempt((p, g) => branchMarginGuided(p, g, belief));
  if (r && r.solved) return { grid: r.grid, solved: true, work: work.lineSolves, nodes, bestUnknown: 0 };
  // Attempt 2: place under 60-sweep beliefs.
  r = runAttempt((p, g) => branchPlaceGuided(p, g, belief));
  if (r && r.solved) return { grid: r.grid, solved: true, work: work.lineSolves, nodes, bestUnknown: 0 };
  // Attempt 3 (v3, near-miss only): fresh 30-sweep BP, margin under it.
  if (bestUnknown <= BP_NEAR_MISS_MAX) {
    const bp30 = runBP(puzzle, grid, work, BP_SWEEP30);
    if (!bp30.contradiction) {
      const belief30 = bp30.belief;
      r = runAttempt((p, g) => branchMarginGuided(p, g, belief30));
      if (r && r.solved) return { grid: r.grid, solved: true, work: work.lineSolves, nodes, bestUnknown: 0 };
    }
  }
  return { grid: best, solved: false, work: work.lineSolves, nodes, bestUnknown };
}

// Plain v1-style search from a propagated grid (fallback only, used when
// BP contradicts). Small fixed allowance; the shared counter still bounds it.
function solvePuzzlePlain(puzzle, globalWork, grid0) {
  const { width: W, height: H } = puzzle;
  const work = globalWork;
  const budget = Math.min(work.lineSolves + 30000, GLOBAL_LINE_SOLVE_CAP);
  const grid = grid0.slice();
  let best = grid.slice();
  let bestUnknown = countUnknown(grid);
  const consider = (g) => {
    const u = countUnknown(g);
    if (u < bestUnknown) { bestUnknown = u; best = g.slice(); }
  };
  const stack = [{ grid, drows: null, dcols: null }];
  let solved = null;
  let nodes = 0;
  while (stack.length > 0) {
    if (work.lineSolves > budget) break;
    const entry = stack.pop();
    const g = entry.grid;
    nodes++;
    let dr = null;
    let dc = null;
    if (entry.drows) {
      dr = new Uint8Array(H);
      dc = new Uint8Array(W);
      for (const r of entry.drows) dr[r] = 1;
      for (const c of entry.dcols) dc[c] = 1;
    }
    const st = propagate(puzzle, g, work, dr, dc);
    if (st === 'solved') { solved = g; break; }
    if (st === 'contradiction' || work.lineSolves > budget) continue;
    consider(g);
    if (nodes <= 40) {
      const status = probe(puzzle, g, work, budget);
      if (status === 'solved') { solved = g; break; }
      if (status === 'contradiction' || status === 'budget') continue;
      consider(g);
      const st2 = propagate(puzzle, g, work);
      if (st2 === 'solved') { solved = g; break; }
      if (st2 === 'contradiction' || work.lineSolves > budget) continue;
      consider(g);
    }
    const br = chooseBranchLine(puzzle, g);
    if (br) {
      for (let pi = br.placements.length - 1; pi >= 0; pi--) {
        const child = g.slice();
        const pl = br.placements[pi];
        const drows = [];
        const dcols = [];
        if (br.kind === 0) {
          for (let x = 0; x < W; x++) {
            if (child[br.idx * W + x] !== pl[x]) { child[br.idx * W + x] = pl[x]; dcols.push(x); }
          }
          drows.push(br.idx);
        } else {
          for (let y = 0; y < H; y++) {
            if (child[y * W + br.idx] !== pl[y]) { child[y * W + br.idx] = pl[y]; drows.push(y); }
          }
          dcols.push(br.idx);
        }
        stack.push({ grid: child, drows, dcols });
      }
    } else {
      const cell = branchCell(puzzle, g);
      if (cell < 0) continue;
      for (const v of [EMPTY, FILLED]) {
        const child = g.slice();
        child[cell] = v;
        stack.push({ grid: child, drows: [(cell / W) | 0], dcols: [cell % W] });
      }
    }
  }
  const out = solved ?? best;
  return { grid: out, solved: solved !== null, work: work.lineSolves, nodes, bestUnknown };
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input directory, in sorted id order.
// ---------------------------------------------------------------------------
// Global work cap for the whole run, in line solves. Measured locally at
// roughly 60 microseconds a line solve, so 400,000 is about 24 seconds of
// work on this machine, leaving headroom for a slower grader and a harder
// set inside the 60 s wall. BP lineCavity calls are charged to the same
// counter (BP_WORK_PER_CALL each), so the cap bounds the BP work too.
// The cap is a work count, never the clock, so two executions still write
// identical bytes.
const GLOBAL_LINE_SOLVE_CAP = 400000;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const globalWork = { lineSolves: 0 };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle, globalWork);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
