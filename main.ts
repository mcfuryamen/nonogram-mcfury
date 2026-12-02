// Nonogram solver — entry for nonogram-solver-01-run-20261202 (@mcfury).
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
// Solver for one puzzle. Budgets are deterministic work counts, scaled by
// puzzle area, never by the clock.
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle, globalWork) {
  const { width: W, height: H } = puzzle;
  const area = W * H;
  // Work budget in line solves, counted on a counter shared by the whole
  // run: the medium tier (40-50 a side) is where probing wins puzzles, so
  // it gets the most; the large tier (60-70) is not winnable at any budget
  // that fits the wall, so it fails fast. The global cap bounds the whole
  // run's wall time (see main loop): even if every puzzle burned its full
  // allowance, the run stays well inside the 60 s wall.
  const allowance = area <= 600 ? 20000 : area <= 1200 ? 40000 : area <= 2500 ? 150000 : 30000;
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
// set inside the 60 s wall. The cap is a work count, never the clock, so
// two executions still write identical bytes.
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
