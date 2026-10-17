// Alignment of two runs' commands: pure functions, shared by the page and the alignment worker.

export const CAP = 400; // similar alignment runs up to CAP x CAP steps; above that the reader stays by step index

export const norm = command => command.replace(/\s+/g, ' ').trim();

const tokens = text => new Set(text.toLowerCase().split(/[\s|;&<>()=,'"`]+/).filter(Boolean));

// Dice coefficient over the token sets of two normalized commands: 1 for the same tokens, 0 for none shared.
export function similarity(a, b) {
  if (a === b) return 1;
  const ta = tokens(a), tb = tokens(b);
  if (!ta.size || !tb.size) return 0;
  let shared = 0;
  for (const t of ta) if (tb.has(t)) shared++;
  return (2 * shared) / (ta.size + tb.size);
}

// A hunk starts at the first differing row after an identical one, so the rail can mark where the runs part.
function withHunks(rows) {
  let prev = 'same';
  for (const r of rows) {
    r.hunk = r.kind === 'diff' && prev !== 'diff';
    prev = r.kind;
  }
  return rows;
}

// Step i of A beside step i of B; the longer run's tail stands alone.
export function alignByStep(na, nb) {
  if (!nb) return na.map((_, i) => ({ a: i, b: null, kind: 'single', hunk: false }));
  const rows = [];
  for (let i = 0; i < Math.max(na.length, nb.length); i++) {
    const a = i < na.length ? i : null, b = i < nb.length ? i : null;
    rows.push({ a, b, kind: a != null && b != null && na[a] === nb[b] ? 'same' : 'diff' });
  }
  return withHunks(rows);
}

// Needleman-Wunsch over token similarity: a pair scores 2 * similarity - 1 and a gap -0.4, so two commands face each
// other only when they share more than a third of their tokens. Returns null above the cap.
export function alignSimilar(na, nb) {
  const n = na.length, m = nb.length;
  if (n * m > CAP * CAP) return null;
  const GAP = -0.4, W = m + 1, DIAG = 1, UP = 2, LEFT = 3;
  const score = new Float64Array((n + 1) * W), dir = new Uint8Array((n + 1) * W);
  for (let i = 1; i <= n; i++) { score[i * W] = i * GAP; dir[i * W] = UP; }
  for (let j = 1; j <= m; j++) { score[j] = j * GAP; dir[j] = LEFT; }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const diag = score[(i - 1) * W + j - 1] + 2 * similarity(na[i - 1], nb[j - 1]) - 1;
      const up = score[(i - 1) * W + j] + GAP, left = score[i * W + j - 1] + GAP;
      const k = i * W + j;
      if (diag >= up && diag >= left) { score[k] = diag; dir[k] = DIAG; }
      else if (up >= left) { score[k] = up; dir[k] = UP; }
      else { score[k] = left; dir[k] = LEFT; }
    }
  }
  const rows = [];
  for (let i = n, j = m; i > 0 || j > 0;) {
    const d = dir[i * W + j];
    if (d === DIAG) { i--; j--; rows.push({ a: i, b: j, kind: na[i] === nb[j] ? 'same' : 'diff' }); }
    else if (d === UP) { i--; rows.push({ a: i, b: null, kind: 'diff' }); }
    else { j--; rows.push({ a: null, b: j, kind: 'diff' }); }
  }
  return withHunks(rows.reverse());
}
