// Nonogram solver for make.fun nonogram-solver-01: /input/<id>/puzzle.txt -> /output/<id>/solution.txt.
// Exact line solving for propagation, belief propagation between rows and columns to choose decisions, and
// conflict-driven search (lazily explained line deductions, 1-UIP learning, restarts) to recover from wrong ones.
// Work is counted in line passes, never the clock, so every run writes the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;
const TOTAL = 4e6; // work budget for the whole set (about 20 s on an Apple M3)
const DAMP = 0.25, SWEEPS = 3, FRAC = 0.02, RESTART = 100, MAXCL = 20000;
let WORK = 0;

const M = 130;
let F = new Float64Array(0), G = new Float64Array(0);
const run = new Int32Array(M), runB = new Int32Array(M), cov = new Int32Array(M), PP = new Float64Array(M);
const wf = new Float64Array(M), fA = new Uint8Array(M), fB = new Uint8Array(M);

// Block j can only start in [lo[j], hi[j]] (its leftmost and rightmost packings), so each table row is computed
// only over the span it can reach: F row j on [lo[j-1]+len[j-1], hi[j]], G row j on [lo[j], hi[j]]. Outside those
// spans the true value is 0, and the one cell just past each span that a recurrence reads is set to 0.
const lo = new Int32Array(M), hi = new Int32Array(M), em = new Float64Array(M);
function spans(L, clue) {
  const k = clue.length;
  let a = 0;
  for (let j = 0; j < k; j++) { lo[j] = a; a += clue[j] + 1; }
  let b = L + 1;
  for (let j = k - 1; j >= 0; j--) { b -= clue[j] + 1; hi[j] = b; }
  return k === 0 || hi[0] >= 0;
}

// F[j*W+i] = weight of blocks 0..j-1 in [0,i), G[j*W+i] = weight of blocks j..k-1 in [i,L); a block over [s,e)
// weighs PP[e]/PP[s]. Fills em[c] (empty mass of each cell, line[c] not checked) and returns the total weight.
function dp(line, L, clue) {
  const k = clue.length, W = L + 2, need = (k + 1) * W;
  if (F.length < need) { F = new Float64Array(need); G = new Float64Array(need); }
  if (!spans(L, clue)) return 0;
  run[0] = 0;
  for (let i = 0; i < L; i++) run[i + 1] = line[i] === EMP ? 0 : run[i] + 1;
  runB[L] = 0;
  for (let i = L - 1; i >= 0; i--) runB[i] = line[i] === EMP ? 0 : runB[i + 1] + 1;
  F[0] = 1;
  const t0 = k > 0 ? hi[0] : L;
  for (let i = 1; i <= t0; i++) F[i] = line[i - 1] === FIL ? 0 : F[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], b = j * W, p = b - W, from = lo[j - 1] + len, top = j < k ? hi[j] : L;
    F[b + from - 1] = 0;
    for (let i = from; i <= top; i++) {
      let v = line[i - 1] === FIL ? 0 : F[b + i - 1];
      if (run[i] >= len) {
        const s = i - len;
        if (j === 1) v += F[s] * (PP[i] / PP[s]);
        else if (line[s - 1] !== FIL) v += F[p + s - 1] * (PP[i] / PP[s]);
      }
      F[b + i] = v;
    }
  }
  const total = F[k * W + L];
  if (!(total > 0)) return 0;
  const kb = k * W, gk = k > 0 ? lo[k - 1] + clue[k - 1] : 0;
  G[kb + L] = 1;
  for (let i = L - 1; i >= gk; i--) G[kb + i] = line[i] === FIL ? 0 : G[kb + i + 1];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], b = j * W, n = b + W, top = hi[j];
    G[b + top + 1] = 0;
    for (let i = top; i >= lo[j]; i--) {
      let v = line[i] === FIL ? 0 : G[b + i + 1];
      if (runB[i] >= len) {
        const e = i + len;
        if (j === k - 1) v += G[kb + e] * (PP[e] / PP[i]);
        else if (line[e] !== FIL) v += G[n + e + 1] * (PP[e] / PP[i]);
      }
      G[b + i] = v;
    }
  }
  for (let c = 0; c < L; c++) em[c] = 0;
  for (let j = 0; j <= k; j++) {
    const from = j === 0 ? 0 : lo[j - 1] + clue[j - 1], top = Math.min(j < k ? hi[j] : L, L - 1), b = j * W;
    for (let c = from; c <= top; c++) { const a = F[b + c]; if (a !== 0) em[c] += a * G[b + c + 1]; }
  }
  return total;
}

// Weighted fill mass per cell into wf (prefix-summed) and, exactly, whether a placement covers it into cov.
function fills(line, L, clue) {
  const k = clue.length, W = L + 2, kb = k * W;
  for (let i = 0; i <= L; i++) { wf[i] = 0; cov[i] = 0; }
  for (let j = 0; j < k; j++) {
    const len = clue[j], fb = j * W, nb = fb + W;
    for (let s = lo[j]; s <= hi[j]; s++) {
      if (runB[s] < len) continue;
      const left = j === 0 ? F[s] : line[s - 1] !== FIL ? F[fb + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? G[kb + e] : line[e] !== FIL ? G[nb + e + 1] : 0;
      if (right === 0) continue;
      const w = left * right * (PP[e] / PP[s]);
      wf[s] += w; wf[e] -= w; cov[s]++; cov[e]--;
    }
  }
  for (let i = 1; i < L; i++) { wf[i] += wf[i - 1]; cov[i] += cov[i - 1]; }
}

// Exact line solving: settled cells into out; false when no arrangement fits.
function solveLine(line, L, clue, out) {
  for (let i = 0; i <= L; i++) PP[i] = 1;
  if (!(dp(line, L, clue) > 0)) return false;
  fills(line, L, clue);
  for (let c = 0; c < L; c++) {
    const canE = line[c] !== FIL && em[c] > 0, canF = cov[c] > 0;
    if (!canF && !canE) return false;
    out[c] = canF && canE ? UNK : canF ? FIL : EMP;
  }
  return true;
}

// Belief propagation pass: unknown cells carry prior ratios r (filled/empty); posterior ratios into post.
function weightedLine(line, L, clue, r, post) {
  PP[0] = 1;
  for (let i = 0; i < L; i++) PP[i + 1] = PP[i] * (line[i] === UNK ? r[i] : 1);
  if (!(dp(line, L, clue) > 0)) return;
  fills(line, L, clue);
  for (let c = 0; c < L; c++) if (line[c] === UNK) post[c] = em[c] > 0 ? Math.max(wf[c], 0) / em[c] : 1e12;
}

// Whether any arrangement fits (forward pass only, over the same spans).
function feasible(line, L, clue) {
  const k = clue.length;
  if (!spans(L, clue)) return false;
  run[0] = 0;
  for (let i = 0; i < L; i++) run[i + 1] = line[i] === EMP ? 0 : run[i] + 1;
  let p = fA, c = fB;
  p[0] = 1;
  const t0 = k > 0 ? hi[0] : L;
  for (let i = 1; i <= t0; i++) p[i] = line[i - 1] === FIL ? 0 : p[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], from = lo[j - 1] + len, top = j < k ? hi[j] : L;
    c[from - 1] = 0;
    for (let i = from; i <= top; i++) {
      let ok = line[i - 1] !== FIL && c[i - 1] === 1;
      if (!ok && run[i] >= len) {
        const s = i - len;
        ok = j === 1 ? p[s] === 1 : line[s - 1] !== FIL && p[s - 1] === 1;
      }
      c[i] = ok ? 1 : 0;
    }
    const t = p; p = c; c = t;
  }
  return p[L] === 1;
}

function luby(i) {
  for (;;) {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    i -= (1 << (k - 1)) - 1;
  }
}

class Solver {
  constructor(W, H, rows, cols) {
    const N = W * H, L = Math.max(W, H);
    Object.assign(this, { W, H, rows, cols, N, tlen: 0, nUnk: N, damp: DAMP, dl: 0, cqh: 0, qh: 0, qt: 0, qn: 0, msgR: null });
    this.grid = new Int8Array(N);
    this.trail = new Int32Array(N);
    this.level = new Int32Array(N);
    this.rkind = new Int8Array(N); // 0 decision, 1 line, 2 clause
    this.rref = new Int32Array(N);
    this.tpos = new Int32Array(N);
    this.seen = new Uint8Array(N);
    this.trailLim = [];
    this.clauses = [];
    this.watches = Array.from({ length: 2 * N }, () => []);
    this.inQ = new Uint8Array(W + H);
    this.queue = new Int32Array(W + H + 1);
    this.buf = new Int8Array(L); this.out = new Int8Array(L);
    this.lb = new Int8Array(L); this.lc = new Int32Array(L); this.lc2 = new Int32Array(L); this.ltp = new Uint8Array(L);
    this.rIn = new Float64Array(L); this.post = new Float64Array(L);
  }
  // line id: rows 0..H-1, columns H..H+W-1
  enqueue(id) {
    if (this.inQ[id]) return;
    this.inQ[id] = 1;
    this.queue[this.qt] = id;
    this.qt = (this.qt + 1) % this.queue.length;
    this.qn++;
  }
  enqueueCell(c) {
    const y = (c / this.W) | 0;
    this.enqueue(y);
    this.enqueue(this.H + c - y * this.W);
  }
  clearQueue() {
    while (this.qn > 0) { this.inQ[this.queue[this.qh]] = 0; this.qh = (this.qh + 1) % this.queue.length; this.qn--; }
  }
  lineCells(id, cells) {
    const { W, H } = this;
    if (id < H) { for (let x = 0; x < W; x++) cells[x] = id * W + x; return W; }
    for (let y = 0; y < H; y++) cells[y] = y * W + id - H;
    return H;
  }
  clue(id) { return id < this.H ? this.rows[id] : this.cols[id - this.H]; }
  assign(c, v, kind, ref) {
    this.grid[c] = v; this.level[c] = this.dl; this.rkind[c] = kind; this.rref[c] = ref;
    this.tpos[c] = this.tlen; this.trail[this.tlen++] = c; this.nUnk--;
  }
  litVal(l) {
    const g = this.grid[l >> 1];
    return g === UNK ? 0 : ((l & 1) === 0) === (g === FIL) ? 1 : -1;
  }
  backjump(b) {
    const t = this.trailLim[b];
    while (this.tlen > t) { this.grid[this.trail[--this.tlen]] = UNK; this.nUnk++; }
    this.trailLim.length = b;
    this.dl = b;
    if (this.cqh > this.tlen) this.cqh = this.tlen;
    this.clearQueue();
  }
  // Clause and line propagation to a fixed point; on conflict, false with this.conf the true literals that clash.
  propagate() {
    const { grid, watches, clauses, buf, out, lc } = this;
    for (;;) {
      while (this.cqh < this.tlen) {
        const cell = this.trail[this.cqh++];
        const fl = cell * 2 + (grid[cell] === FIL ? 1 : 0);
        const ws = watches[fl];
        let i = 0, j = 0;
        while (i < ws.length) {
          const ci = ws[i++], cl = clauses[ci];
          if (cl[0] === fl) { cl[0] = cl[1]; cl[1] = fl; }
          if (this.litVal(cl[0]) === 1) { ws[j++] = ci; continue; }
          let k = 2;
          while (k < cl.length && this.litVal(cl[k]) === -1) k++;
          if (k < cl.length) { cl[1] = cl[k]; cl[k] = fl; watches[cl[1]].push(ci); continue; }
          ws[j++] = ci;
          if (this.litVal(cl[0]) === -1) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            this.conf = Array.from(cl, (l) => l ^ 1);
            this.clearQueue();
            return false;
          }
          this.assign(cl[0] >> 1, cl[0] & 1 ? EMP : FIL, 2, ci);
          this.enqueueCell(cl[0] >> 1);
        }
        ws.length = j;
      }
      if (this.qn === 0) return true;
      const id = this.queue[this.qh];
      this.qh = (this.qh + 1) % this.queue.length;
      this.qn--;
      this.inQ[id] = 0;
      WORK++;
      const L = this.lineCells(id, lc);
      for (let t = 0; t < L; t++) buf[t] = grid[lc[t]];
      if (!solveLine(buf, L, this.clue(id), out)) {
        this.conf = this.window(id, 0x7fffffff, -1, 0);
        this.clearQueue();
        return false;
      }
      for (let t = 0; t < L; t++) if (buf[t] === UNK && out[t] !== UNK) { this.assign(lc[t], out[t], 1, id); this.enqueueCell(lc[t]); }
    }
  }
  // Explanation: the narrowest window of line id, using only cells assigned before trail position p (and the
  // target index ti set to tv, when ti >= 0), that is still infeasible. Its cells' true literals are returned.
  window(id, p, ti, tv) {
    const { lb, ltp, grid, tpos } = this;
    const lc = this.lc2;
    const L = this.lineCells(id, lc), clue = this.clue(id);
    for (let t = 0; t < L; t++) ltp[t] = grid[lc[t]] !== UNK && tpos[lc[t]] < p ? 1 : 0;
    const bad = (a, b) => {
      WORK += 0.3;
      for (let t = 0; t < L; t++) lb[t] = t >= a && t < b && ltp[t] ? grid[lc[t]] : UNK;
      if (ti >= 0) lb[ti] = tv;
      return !feasible(lb, L, clue);
    };
    let lo = 0, hi = ti >= 0 ? ti : L;
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (bad(m, L)) lo = m; else hi = m - 1; }
    const a = lo;
    lo = ti >= 0 ? ti + 1 : a; hi = L;
    while (lo < hi) { const m = (lo + hi) >> 1; if (bad(a, m)) hi = m; else lo = m + 1; }
    const lits = [];
    for (let t = a; t < lo; t++) if (ltp[t] && t !== ti) lits.push(lc[t] * 2 + (grid[lc[t]] === FIL ? 0 : 1));
    return lits;
  }
  reason(c) {
    if (this.rkind[c] === 2) {
      const r = [];
      for (const l of this.clauses[this.rref[c]]) if (l >> 1 !== c) r.push(l ^ 1);
      return r;
    }
    const id = this.rref[c];
    const ti = id < this.H ? c - id * this.W : (c / this.W) | 0;
    return this.window(id, this.tpos[c], ti, this.grid[c] === FIL ? EMP : FIL);
  }
  // 1-UIP: the learnt clause (asserting literal first, a literal of the backjump level second) and that level.
  analyze() {
    const { seen, level, trail } = this;
    const learnt = [0], touched = [];
    let count = 0;
    const add = (lits) => {
      for (const l of lits) {
        const c = l >> 1;
        if (seen[c] || level[c] === 0) continue;
        seen[c] = 1;
        touched.push(c);
        if (level[c] === this.dl) count++;
        else learnt.push(l ^ 1);
      }
    };
    add(this.conf);
    let idx = this.tlen - 1, uip;
    for (;;) {
      while (!seen[trail[idx]]) idx--;
      uip = trail[idx--];
      if (--count === 0) break;
      add(this.reason(uip));
    }
    for (const c of touched) seen[c] = 0;
    learnt[0] = (uip * 2 + (this.grid[uip] === FIL ? 0 : 1)) ^ 1;
    let bi = 1, bl = 0;
    for (let k = 1; k < learnt.length; k++) { const l = level[learnt[k] >> 1]; if (l > bl) { bl = l; bi = k; } }
    if (learnt.length > 1) [learnt[1], learnt[bi]] = [learnt[bi], learnt[1]];
    else learnt.push(learnt[0]);
    return { learnt, bl };
  }
  addClause(lits) {
    const ci = this.clauses.length;
    this.clauses.push(Int32Array.from(lits));
    this.watches[lits[0]].push(ci);
    this.watches[lits[1]].push(ci);
    return ci;
  }
  // At level 0 only (no clause is then a reason analysis can reach): keep the shorter half.
  reduceDB() {
    const kept = this.clauses.map((_, i) => i).sort((a, b) => this.clauses[a].length - this.clauses[b].length || b - a)
      .slice(0, MAXCL >> 1).sort((a, b) => a - b).map((i) => this.clauses[i]);
    this.clauses = [];
    for (const w of this.watches) w.length = 0;
    for (const cl of kept) this.addClause(cl);
  }
  // Damped belief propagation sweeps; messages are ratios P(filled)/P(empty) from each row and column.
  bp(sweeps) {
    const { grid, W, H, N, buf, lc, rIn, post } = this;
    if (!this.msgR) { this.msgR = new Float64Array(N).fill(1); this.msgC = new Float64Array(N).fill(1); }
    for (let s = 0; s < sweeps; s++) {
      for (let id = 0; id < H + W; id++) {
        const to = id < H ? this.msgR : this.msgC, from = id < H ? this.msgC : this.msgR;
        const L = this.lineCells(id, lc);
        let unk = 0;
        for (let t = 0; t < L; t++) {
          const g = (buf[t] = grid[lc[t]]);
          if (g === UNK) { unk++; const m = from[lc[t]]; rIn[t] = m < 0.01 ? 0.01 : m > 100 ? 100 : m; }
        }
        if (!unk) continue;
        WORK += 2.5;
        weightedLine(buf, L, this.clue(id), rIn, post);
        for (let t = 0; t < L; t++) if (buf[t] === UNK) {
          let m = post[t] / rIn[t];
          m = m < 1e-3 ? 1e-3 : m > 1e3 ? 1e3 : m;
          to[lc[t]] = Math.pow(to[lc[t]], this.damp) * Math.pow(m, 1 - this.damp);
        }
      }
    }
  }
  // The K unknown cells BP is surest of, as cell*4 + value.
  candidates(K) {
    const cs = [], sc = [];
    for (let c = 0; c < this.N; c++) if (this.grid[c] === UNK) {
      const b = this.msgR[c] * this.msgC[c];
      cs.push(c * 4 + (b >= 1 ? FIL : EMP));
      sc.push(b >= 1 ? b : 1 / b);
    }
    return cs.map((_, i) => i).sort((a, b) => sc[b] - sc[a] || cs[a] - cs[b]).slice(0, K).map((i) => cs[i]);
  }
  // A generator that yields whenever WORK reaches this.limit (resume with a larger one); returns whether solved.
  *run() {
    for (let i = 0; i < this.H + this.W; i++) this.enqueue(i);
    if (!this.propagate()) return false;
    let cand = [], cq = 0, restarts = 0, conflicts = 0, sweeps = SWEEPS * 4;
    for (;;) {
      if (WORK >= this.limit) { yield; continue; }
      if (this.propagate()) {
        if (this.nUnk === 0) return true;
        if (conflicts >= RESTART * luby(restarts + 1)) {
          restarts++;
          conflicts = 0;
          if (this.dl > 0) this.backjump(0);
          if (this.clauses.length > MAXCL) this.reduceDB();
          cand = []; cq = 0;
          continue;
        }
        let pv;
        do {
          if (cq >= cand.length) {
            this.bp(sweeps);
            sweeps = SWEEPS;
            cand = this.candidates(Math.max(1, Math.floor(this.nUnk * FRAC)));
            cq = 0;
          }
          pv = cand[cq++];
        } while (this.grid[pv >> 2] !== UNK);
        this.trailLim.push(this.tlen);
        this.dl++;
        this.assign(pv >> 2, pv & 3, 0, 0);
        this.enqueueCell(pv >> 2);
      } else {
        conflicts++;
        cand = []; cq = 0;
        if (this.dl === 0) return false;
        const { learnt, bl } = this.analyze();
        this.backjump(bl);
        const c = learnt[0] >> 1;
        this.assign(c, learnt[0] & 1 ? EMP : FIL, 2, this.addClause(learnt));
        this.enqueueCell(c);
      }
    }
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).filter((d) => { try { return readFileSync(join(I, d, 'puzzle.txt')).length > 0; } catch { return false; } }).sort();
const puzzles = ids.map((id) => {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (!l || l.trim() === '0' || l.trim() === '' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: Array.from({ length: H }, (_, y) => clue(lines[1 + y])), cols: Array.from({ length: W }, (_, x) => clue(lines[1 + H + x])) };
});
// Smallest first; pass 1 gives each a capped share. Pass 2 splits all that is left among the unsolved: each resumes,
// taking turns in slices with a fresh solver of its transpose, lighter damped (another trajectory), until one of them solves it.
const order = ids.map((_, i) => i).sort((a, b) => puzzles[a].W * puzzles[a].H - puzzles[b].W * puzzles[b].H || a - b);
const solvers = [], gens = [], done = [], grids = [];
const step = (s, g, limit) => {
  s.limit = limit;
  const r = g.next();
  return r.done ? (r.value ? 1 : -1) : 0;
};
for (const i of order) {
  const p = puzzles[i];
  solvers[i] = new Solver(p.W, p.H, p.rows, p.cols);
  gens[i] = solvers[i].run();
  done[i] = step(solvers[i], gens[i], WORK + TOTAL / 12);
  grids[i] = solvers[i].grid;
}
const pending = order.filter((i) => !done[i]);
pending.forEach((i, n) => {
  const { W, H, rows, cols } = puzzles[i];
  const limit = WORK + (TOTAL - WORK) / (pending.length - n);
  const t = new Solver(H, W, cols, rows);
  t.damp = 0.1;
  const tg = t.run();
  let tdone = 0;
  while (WORK < limit && done[i] === 0) {
    done[i] = step(solvers[i], gens[i], Math.min(limit, WORK + 50000));
    if (done[i] || tdone || WORK >= limit) break;
    tdone = step(t, tg, Math.min(limit, WORK + 50000));
    if (tdone === 1) {
      done[i] = 1;
      grids[i] = new Int8Array(W * H);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) grids[i][y * W + x] = t.grid[x * H + y];
    }
  }
});
for (const i of order) {
  const { W, H } = puzzles[i], g = grids[i];
  const rows = [];
  for (let y = 0; y < H; y++) { let r = ''; for (let x = 0; x < W; x++) r += g[y * W + x] === FIL ? '#' : '.'; rows.push(r); }
  mkdirSync(join(O, ids[i]), { recursive: true });
  writeFileSync(join(O, ids[i], 'solution.txt'), rows.join('\n') + '\n');
}
