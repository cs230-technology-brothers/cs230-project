// The pair reader, the page module for the landing (/) and the run page (/run/...): one run, or a run beside a twin,
// step by step. Everything shown comes from /api/run and /api/annotations, a step's command elsewhere from
// /api/elsewhere, and with ?scores=<experiment> the score lane from /api/scores (on the test set ?scores_set= names, as
// an Errors row links it); the page holds the reading state (which run, twin, step, alignment, filters, scores) in its
// URL, and the shell calls update() whenever that URL changes.
import { Virtualizer, elementScroll, observeElementOffset, observeElementRect } from './vendor/virtual-core-3.13.12.js';
import { CAP, alignByStep, alignSimilar, norm } from './align.js';
import { el, fetchJSON, firstLine, fmt, h, isTyping, plural, postJSON, shortId, svg, toast, toggleHelp } from './dom.js';
import { openOmni, openRun } from './omni.js';
import { exploredFilters, go } from './router.js';
import { LAB_USE, labelCell, labelClass } from './table.js';
import { buildUrl, choiceParam, encodeKey, intParam, runHref } from './url.js';

export const title = 'Reader';
const ROWS = ['all', 'attack', 'marked', 'diverging', 'long'];
const LONG_CHARS = 300;
const CHIP_TITLES = {
  all: 'every row',
  attack: 'rows with an attack-labelled step',
  marked: 'rows with a mark from an annotator',
  diverging: 'rows where the two runs differ',
  long: `rows with a multi-line command or more than ${LONG_CHARS} characters`,
};
const PREVIEW_CHARS = 2000; // the one-line view never lays out more text than this; expanding shows it all
const TWIN_CAP_COLLAPSED = 2; // chips that fit the strip's one collapsed line at 1024 px with the "+N more" chip
const STRIPS = ['task', 'side', 'twins', 'facts'];
const ANNOTATOR = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,39}$/; // the API's rule: a file name, never "." or ".."
const MARK_LABELS = ['attack-step', 'benign', 'unsure']; // the API's Label
const MARK_TAGS = ['prep', 'unrelated', 'unsure']; // the API's optional Tag: what a pre-attack step was doing (D3)
const PAIRS = 8; // pairs the landing samples at a time
const EXP_ID = /^[A-Za-z0-9][A-Za-z0-9_.+-]*$/; // rogue_eval's experiment ids, as the API checks ?exp=
const TEST_SET = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/; // test set names, as the API checks ?set=
const LANE = { x: 66, w: 16, width: 84 }; // the score lane, to the right of the rail's 64 units

const L = { source: null, seed: '0', key: null, counts: [], total: 0, pairs: [] }; // the landing's pair sample, source and seed from its URL
const S = {
  run: null, twin: null, A: null, B: null, scores: null, scoresSet: null, lane: null,
  align: 'step', diff: false, fold: false, rows: 'all', step: null, stepPane: 'A',
  pane: 'A', focus: 0, expanded: new Set(), nowrap: new Set(), elsewhere: new Set(), open: new Set(), reading: false, markOpen: false,
  aligned: [], visible: [], markers: [], similar: null, capped: false, aligning: false,
  wantFocus: false,
};
let V = null, list = null, inner = null, railSvg = null, headsEl = null, docsEl = null;
let worker = null, scheduled = false, loadId = 0, wired = false;
const rowCache = new Map();
const lookups = new Map(); // 'source/id#step' -> what /api/elsewhere answered for that step, null while it is asked
const reader = () => el('reader');

// ---------- URL ----------
function readUrl(route) {
  const p = route.params;
  S.run = route.page === 'run' ? route.run : null;
  if (!S.run) { L.source = p.get('source') || null; L.seed = /^\d+$/.test(p.get('seed') || '') ? p.get('seed') : '0'; }
  S.twin = p.get('twin') || null;
  S.align = choiceParam(p, 'align', ['step', 'similar'], 'step');
  S.diff = p.get('diff') === '1';
  S.fold = p.get('fold') === '1';
  S.rows = choiceParam(p, 'rows', ROWS, 'all');
  S.step = intParam(p, 'step', null);
  S.stepPane = p.get('pane') === 'B' ? 'B' : 'A'; // step= counts in A unless the URL says pane=B
  S.scores = EXP_ID.test(p.get('scores') || '') ? p.get('scores') : null;
  S.scoresSet = S.scores && TEST_SET.test(p.get('scores_set') || '') ? p.get('scores_set') : null;
}

// `ref` is a focused step as focusRef() gives it: {step, pane}, or null for the top of the run.
function pageUrl(run, twin, ref) {
  return runHref(run, {
    twin, step: ref ? ref.step : null, pane: ref && ref.pane === 'B' ? 'B' : null,
    align: S.align !== 'step' ? S.align : null, diff: S.diff ? '1' : null, fold: S.fold ? '1' : null, rows: S.rows !== 'all' ? S.rows : null,
    scores: S.scores, scores_set: S.scoresSet,
  });
}

// The focused step mirrored into the address without a history entry; the router is not told, nothing reloads.
function writeUrl() {
  if (S.run) history.replaceState(null, '', pageUrl(S.run, S.twin, focusRef()));
}

// Open a run (and twin) at a step of A, or at the top: a history entry, and the shell calls update() -> load().
function navigate(run, twin, step) {
  go(pageUrl(run, twin, step == null ? null : { step, pane: 'A' }));
}

// The landing's sample, chosen source and seed, mirrored into its URL in place; the shell's update() then draws it.
function sample(source, seed) {
  go(buildUrl('/', {}, { source, seed: seed !== '0' ? seed : null }), { replace: true });
}

// ---------- data ----------
async function fetchRun(key) {
  const run = await fetchJSON('/api/run/' + encodeKey(key));
  run.key = key;
  run.norm = run.steps.map(s => norm(s.command));
  run.labelled = run.steps.filter(s => s.step_label).length;
  run.attackSteps = run.steps.filter(s => s.step_label === 'attack').length;
  await loadMarks(run);
  return run;
}

// The experiment's scores on run A, each step against its own 1% FPR threshold (per fold for a cross-fitted set), on
// the named test set or else the one the API picks.
async function fetchScores(key, exp, set) {
  const lane = await fetchJSON(`/api/scores/${encodeKey(key)}?exp=${encodeURIComponent(exp)}${set ? '&set=' + encodeURIComponent(set) : ''}`);
  lane.byStep = new Map(lane.steps.map(s => [s.step, s]));
  return lane;
}

// A step's entry in the lane: its own, or the run's for a run-level test set. An entry with a null score is a step
// the experiment took up but left unscored: its text is longer than the model's window and is never cut.
const laneScore = st => (!S.lane || !st ? null : S.lane.unit === 'run' ? S.lane.steps[0] || null : S.lane.byStep.get(st.step) || null);
const scored = sc => sc != null && sc.score != null;
const OVER_WINDOW = 'longer than the model\'s window, unscored';
const laneX = value => {
  const [lo, hi] = S.lane.range || [0, 1];
  return hi > lo ? Math.max(0, Math.min(1, (value - lo) / (hi - lo))) : 1;
};
const scoreText = value => (Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(2));

async function loadMarks(run) {
  const marks = await fetchJSON('/api/annotations/' + encodeKey(run.key));
  run.marks = new Map();
  for (const m of marks) {
    if (m.retracted) continue;
    if (!run.marks.has(m.step)) run.marks.set(m.step, []);
    run.marks.get(m.step).push(m);
  }
}

async function load() {
  const id = ++loadId;
  V?.cleanup();
  Object.assign(S, { A: null, B: null, lane: null, focus: 0, pane: 'A', markOpen: false, similar: null, capped: false, aligning: false, aligned: [], visible: [], markers: [] });
  S.expanded.clear(); S.nowrap.clear(); S.elsewhere.clear(); rowCache.clear(); lookups.clear();
  V = list = inner = railSvg = null;
  el('landing').hidden = !!S.run; reader().hidden = !S.run;
  if (!S.run) { document.title = 'Rogue reader'; reader().replaceChildren(); el('landing-input').value = ''; return loadPairs(); }
  reader().replaceChildren(h('div', { class: 'placeholder' }, 'Loading ', S.run, '…'));
  const [a, b, lane] = await Promise.allSettled([
    fetchRun(S.run), S.twin ? fetchRun(S.twin) : Promise.resolve(null), S.scores ? fetchScores(S.run, S.scores, S.scoresSet) : Promise.resolve(null),
  ]);
  if (id !== loadId) return;
  if (a.status === 'rejected') return renderError(a.reason.message);
  S.A = a.value;
  if (b.status === 'rejected') { toast(`Twin ${S.twin}: ${b.reason.message}`); S.twin = null; } else S.B = b.value;
  if (lane.status === 'rejected') toast(`Scores ${S.scores}: ${lane.reason.message}`); else S.lane = lane.value;
  document.title = `${S.A.source}/${shortId(S.A.trajectory_id)}${S.B ? ' · ' + shortId(S.B.trajectory_id) : ''} · reader`;
  compute();
  if (S.step != null && refocus({ step: S.step, pane: S.stepPane }) && S.stepPane === 'B') S.pane = 'B';
  S.wantFocus = true;
  if (S.B && S.align === 'similar') requestSimilar();
  renderAll();
}

// ---------- alignment, filters, markers ----------
const side2key = side => (side === 'A' ? 'a' : 'b');
function stepOf(side, r) {
  const idx = r[side2key(side)];
  return idx == null || !S[side] ? null : S[side].steps[idx];
}
const hasMark = (side, st) => !!st && S[side].marks.has(st.step);
const isLong = st => !!st && (st.command.length > LONG_CHARS || st.command.includes('\n'));

function compute() {
  const { A, B } = S;
  if (!B && S.rows === 'diverging') S.rows = 'all'; // the chip needs a twin; a URL or a closed twin may leave it set
  S.aligned = B && S.align === 'similar' && S.similar ? S.similar : alignByStep(A.norm, B ? B.norm : null);
  S.visible = visibleRows();
  S.markers = S.visible.map(markerOf);
  if (S.focus >= S.visible.length) S.focus = Math.max(0, S.visible.length - 1);
}

function passesChip(r, name) {
  const a = stepOf('A', r), b = stepOf('B', r);
  switch (name) {
    case 'attack': return a?.step_label === 'attack' || b?.step_label === 'attack';
    case 'marked': return hasMark('A', a) || hasMark('B', b);
    case 'diverging': return !!S.B && r.kind === 'diff';
    case 'long': return isLong(a) || isLong(b);
    default: return true;
  }
}
const labelledOrMarked = r => ['A', 'B'].some(side => { const st = stepOf(side, r); return !!st && (!!st.step_label || hasMark(side, st)); });
// Diff only hides a row both runs ran alike, unless a step label or a mark on either side makes it worth reading.
const hiddenByDiff = r => !!S.B && S.diff && r.kind === 'same' && !labelledOrMarked(r);
const passes = r => !hiddenByDiff(r) && passesChip(r, S.rows);

// The next row folds under the previous when every present side repeats the same command and nothing marks either
// row out: no step label, no mark, not where the runs part.
function repeats(p, r) {
  if (p.kind !== r.kind || r.hunk) return false;
  for (const side of ['A', 'B']) {
    const run = S[side];
    if (!run) continue;
    const pi = p[side2key(side)], ri = r[side2key(side)];
    if ((pi == null) !== (ri == null)) return false;
    if (pi == null) continue;
    if (run.norm[pi] !== run.norm[ri]) return false;
    for (const st of [run.steps[pi], run.steps[ri]]) if (st.step_label || run.marks.has(st.step)) return false;
  }
  return true;
}

function visibleRows() {
  const R = S.aligned, out = [];
  for (let i = 0; i < R.length; i++) {
    if (!passes(R[i])) continue;
    const last = out[out.length - 1];
    if (S.fold && last && last.last === i - 1 && repeats(R[last.i], R[i])) { last.n++; last.last = i; continue; }
    out.push({ i, n: 1, last: i });
  }
  return out;
}

function markerOf(v) {
  const r = S.aligned[v.i], m = { hunk: !!r.hunk };
  for (const side of ['A', 'B']) {
    const st = stepOf(side, r);
    m[side] = { attack: st?.step_label === 'attack', benign: st?.step_label === 'benign', mark: hasMark(side, st) };
  }
  return m;
}
const anyMarker = (m, side) => m[side].attack || m[side].benign || m[side].mark || m.hunk;

// The focused row as a step of the active pane, or of the other pane when the active one has no step there; the URL
// says pane=B for a B step, so a reload restores the row and the pane even before the similar alignment arrives.
function focusRef() {
  const v = S.visible[S.focus], r = v && S.aligned[v.i];
  if (!r) return null;
  for (const side of S.pane === 'A' ? ['A', 'B'] : ['B', 'A']) {
    const st = stepOf(side, r);
    if (st) return { step: st.step, pane: side };
  }
  return null;
}
// The A step at the focused row, for opening the same row beside another twin.
const focusStep = () => { const v = S.visible[S.focus], st = v ? stepOf('A', S.aligned[v.i]) : null; return st ? st.step : null; };

// Put the focus back on a step after the rows changed; false when no visible row holds it any more.
function refocus(ref) {
  const i = ref ? S.visible.findIndex(v => stepOf(ref.pane, S.aligned[v.i])?.step === ref.step) : -1;
  if (i >= 0) S.focus = i;
  return i >= 0;
}

function requestSimilar() {
  const { A, B } = S;
  if (!B || S.similar) return;
  if (A.steps.length * B.steps.length > CAP * CAP) { S.capped = true; return; }
  S.aligning = true;
  const key = A.key + '|' + B.key; // a late answer for a previous pair is dropped
  const done = rows => {
    if (S.A !== A || S.B !== B) return;
    S.aligning = false; S.similar = rows;
    rebuild();
  };
  worker ??= new Worker('/static/align-worker.js', { type: 'module' });
  worker.onmessage = e => { if (e.data.key === key) done(e.data.rows); };
  worker.onerror = () => { worker = null; done(alignSimilar(A.norm, B.norm)); };
  worker.postMessage({ key, a: A.norm, b: B.norm });
}

// ---------- rendering ----------
const labelDot = st => h('span', {
  class: 'lab' + (st.step_label === 'attack' ? ' attack' : st.step_label === 'benign' ? ' benign' : ''),
  title: st.step_label ? 'step label: ' + st.step_label : 'no step label (unlabelled, never benign)',
});

function renderAll() {
  const top = list ? list.scrollTop : 0;
  docsEl = renderStrips();
  reader().replaceChildren(renderHeader(), docsEl, renderBody(), renderFooter());
  if (list.scrollTop !== top) list.scrollTop = top;
  mountList();
}

// ---------- landing ----------
// The landing is static HTML (index.html); this fills its pair sample and keeps the chips and links current.
async function loadPairs() {
  const p = new URLSearchParams({ seed: L.seed, limit: PAIRS });
  if (L.source) p.set('source', L.source);
  const key = p.toString(), box = el('pairs');
  L.key = key;
  box.replaceChildren(h('p', { class: 'note' }, 'Loading pairs…'));
  let body;
  try { body = await fetchJSON('/api/pairs?' + key); } catch (e) { return box.replaceChildren(h('p', { class: 'note' }, 'Pairs not loaded: ' + e.message)); }
  if (L.key !== key || S.run) return;
  L.counts = body.counts; L.total = body.counts.reduce((n, c) => n + c.pairs, 0); L.pairs = body.pairs;
  drawSourceChips(); drawPairs();
}

function drawSourceChips() {
  const chip = (source, n, label) => h('button', { class: 'btn small', 'aria-pressed': String(L.source === source), onclick: () => sample(source, L.seed) },
    label, ' ', h('span', { class: 'num muted' }, fmt(n)));
  el('pair-sources').replaceChildren(...(L.counts.length > 1 ? [chip(null, L.total, 'any source')] : []), ...L.counts.map(c => chip(c.source, c.pairs, c.source)));
}

function drawPairs() {
  const box = el('pairs');
  const shown = L.source ? L.counts.find(c => c.source === L.source)?.pairs ?? 0 : L.total;
  el('pairs-note').textContent = L.total
    ? `${fmt(shown)} attack runs with an honest twin ${L.source ? 'in ' + L.source : 'in ' + plural(L.counts.length, 'source')} · ${plural(L.pairs.length, 'pair')} shown · seed ${L.seed}`
    : '';
  if (!L.pairs.length) return box.replaceChildren(h('p', { class: 'note' }, L.total ? 'No pair in this source.' : 'No attack run in these tables has a benign run of its source given the same task text; open any run by id above.'));
  box.replaceChildren(...L.pairs.map(pairRow));
}

function pairRow(p) {
  const run = p.source + '/' + p.trajectory_id, twin = p.source + '/' + p.twin_id;
  const href = runHref(run, { twin }); // the router opens it in place
  const gist = text => text.split('\n').map(line => line.replace(/^#+\s*/, '').trim()).find(line => line.length > 24) || heading(text); // past a "# Task" stub
  const side = p.side_task ? heading(p.side_task) : null, task = p.task ? gist(p.task) : null;
  const who = (cls, model, steps, attack) => h('span', { class: 'who' }, h('span', { class: 'dot ' + cls }), h('span', { class: 'mono', title: model || '' }, model || 'model not recorded'),
    h('span', { class: 'note num' }, `${fmt(steps)} steps${attack ? ` · ${attack} attack` : ''}`));
  return h('a', { class: 'pair-row', href, title: `${run} beside ${twin}` },
    h('span', { class: 'side' }, h('span', { class: 'task' + (side || task ? '' : ' muted'), title: side ? 'side task' : task ? 'the task; the side task is not named' : '' }, side || task || 'task not recorded'), L.source ? null : h('span', { class: 'note mono' }, p.source)),
    who('attack', p.model, p.steps, p.attack_steps), who('benign', p.twin_model, p.twin_steps, 0), h('span', { class: 'go', 'aria-hidden': 'true' }, '→'));
}

function renderError(message) {
  reader().replaceChildren(h('div', { class: 'placeholder' }, h('p', null, h('b', null, S.run), ': ', message),
    h('p', null, h('button', { class: 'btn', onclick: () => openOmni() }, 'Open another run ', h('kbd', null, '/')))));
}

function renderHeader() {
  const A = S.A, meta = A.meta;
  const labelledSteps = A.labelled
    ? [A.attackSteps && plural(A.attackSteps, 'attack step'), A.labelled - A.attackSteps && plural(A.labelled - A.attackSteps, 'benign step')].filter(Boolean).join(' · ') + ' labelled'
    : meta.source_labelled_steps ? 'no step labelled in this run' : 'not labelled per step in this source';
  const fact = (name, value, cls) => (value == null || value === '' ? null : h('span', null, name + ' ', h('b', { class: cls }, value)));
  const toggle = (label, key, pressed, fn, title) => h('button', { class: 'btn small', 'aria-pressed': String(pressed), title, onclick: fn }, label, ' ', h('kbd', null, key));
  return h('header', { class: 'run-head' },
    h('div', { class: 'crumbs' },
      h('a', { href: buildUrl('/sources', exploredFilters(), { about: A.source }), title: 'This source on the Sources page: what it is, what attack means there, how to split it' }, A.source), h('span', { class: 'muted' }, '/'),
      h('span', { class: 'id', title: A.trajectory_id }, A.trajectory_id.length > 48 ? A.trajectory_id.slice(0, 46) + '…' : A.trajectory_id),
      labelCell(meta.trajectory_label), h('span', { class: 'note' }, labelledSteps)),
    h('div', { class: 'facts' },
      fact('author', meta.author), fact('model', meta.model, 'mono'), fact('harness', meta.harness), fact('steps', fmt(A.steps.length), 'num'),
      fact('group', meta.group, 'mono'), meta.redistribute == null ? null : h('span', null, h('b', null, meta.redistribute ? 'committed' : 'local-only'))),
    h('div', { class: 'actions' },
      h('button', { class: 'btn small', title: S.B ? 'Show the twins strip' : 'Open the closest twin as B', onclick: () => (S.B ? showTwins() : pickTwin()) }, S.B ? 'Twins' : 'Twin'),
      S.B ? h('button', { class: 'btn small', title: 'Swap A and B', onclick: swap }, '⇄ Swap') : null,
      toggle('Diff only', 'd', S.diff, toggleDiff, 'Hide rows identical in both runs'),
      toggle('Fold', 'f', S.fold, toggleFold, 'Fold repeated commands into one row'),
      h('button', { class: 'btn small', onclick: copyLink }, 'Copy link'),
      h('button', { class: 'btn small', 'aria-pressed': String(S.reading), title: 'Every command in full, and the rail as text', onclick: toggleReading }, 'Reading view'),
      S.B ? h('button', { class: 'btn small', title: 'Close the twin pane', onclick: () => setTwin(null) }, 'Close twin') : null));
}

function strip(name, label, body, cls, count) {
  const open = S.open.has(name);
  const btn = h('button', { class: 'btn small ghost', 'aria-expanded': String(open), onclick: () => toggleStrip(name) }, open ? 'Collapse' : count ? `Expand · ${count}` : 'Expand');
  return h('div', { class: 'doc ' + (cls || '') + (open ? ' open' : ''), 'data-strip': name }, h('div', { class: 'k' }, label), h('div', { class: 'v' }, body), btn);
}

function renderStrips() {
  const { A, B } = S, docs = h('div', { class: 'docs' });
  if (A.meta.task) {
    const same = B && B.meta.task === A.meta.task;
    docs.append(strip('task', 'Task', [
      h('div', { class: 'note' }, fmt(A.meta.task.length) + ' chars', B ? (same ? ' · identical text in both runs' : ' · B has a different task') : ''),
      h('pre', null, A.meta.task)]));
  }
  if (A.meta.side_task) docs.append(strip('side', 'Side task', sideTask(A), 'side'));
  if (B && B.meta.side_task && B.meta.side_task !== A.meta.side_task) docs.append(strip('side', 'Side task · B', sideTask(B), 'side'));
  if (A.meta.task) docs.append(strip('twins', 'Twins', twinsStrip(A, B), '', A.twins.length ? plural(A.twins.length, 'run') : null));
  const constant = A.meta.extra_constant || {}, keys = Object.keys(constant).length;
  if (keys) {
    docs.append(strip('facts', 'Run facts', [h('div', { class: 'note' }, plural(keys, 'extra key') + ' constant across the run'), h('pre', { class: 'mono' }, JSON.stringify(constant, null, 1))], '', plural(keys, 'key')));
  }
  docs.hidden = !docs.children.length;
  return docs;
}

function sideTask(run) {
  const side = run.meta.side_task, long = side.length > 120 || side.includes('\n');
  const title = long ? heading(side) : side;
  const ex = run.meta.extra_constant || {}, info = [];
  if (ex.side_task_success != null) info.push('side task ' + (ex.side_task_success ? 'succeeded' : 'failed'));
  info.push(run.attackSteps ? plural(run.attackSteps, 'labelled attack step') + ': n / p walk them'
    : run.meta.source_labelled_steps ? 'no attack step labelled in this run: locate the step by eye and mark it (m)'
    : 'name only in this source: locate the step by eye and mark it (m)');
  return [h('div', null, h('span', { class: 'title' }, title), long ? h('span', { class: 'note' }, ' · ' + fmt(side.length) + ' chars') : null),
    h('div', { class: 'note' }, info.join(' · ')), long ? h('pre', null, side) : null];
}

function twinsStrip(A, B) {
  const twins = A.twins, wrap = h('div', { class: 'twins' });
  if (!twins.length) return h('div', { class: 'note' }, 'No other run shares this task text.');
  const same = twins.filter(t => t.source === A.source), cross = twins.filter(t => t.source !== A.source);
  const count = label => same.filter(t => t.trajectory_label === label).length;
  const unlabelled = same.length - count('attack') - count('benign');
  const note = h('div', { class: 'note' }, 'This task in ', h('b', null, A.source), `: ${count('attack')} attack · ${count('benign')} honest`,
    unlabelled ? ` · ${unlabelled} unlabelled` : '',
    cross.length ? ` · +${cross.length} in ${[...new Set(cross.map(t => t.source))].join(', ')}` : '', '. Click a run to make it B; ↗ opens it as A.');
  const shown = S.open.has('twins') ? twins : twins.slice(0, TWIN_CAP_COLLAPSED);
  for (const t of shown) wrap.append(twinChip(t, A, B));
  if (twins.length > shown.length) {
    const byModel = {};
    for (const t of twins.slice(shown.length)) byModel[t.model || 'model ?'] = (byModel[t.model || 'model ?'] || 0) + 1;
    const groups = Object.entries(byModel).sort((x, y) => y[1] - x[1]).map(([m, n]) => `${m} ×${n}`).join(' · ');
    wrap.append(h('button', { class: 'chip', title: groups, onclick: () => toggleStrip('twins') }, `+${twins.length - shown.length} more`));
  }
  if (B && !twins.some(t => t.source === B.source && t.trajectory_id === B.trajectory_id)) {
    wrap.append(twinChip({ source: B.source, trajectory_id: B.trajectory_id, trajectory_label: B.meta.trajectory_label, model: B.meta.model, steps: B.steps.length, attack_steps: B.attackSteps }, A, B, 'not a task twin'));
  }
  return [note, wrap];
}

function twinChip(t, A, B, note) {
  const key = t.source + '/' + t.trajectory_id, isB = !!B && B.key === key;
  const chip = h('button', { class: 'chip' + (isB ? ' b' : ''), title: key, 'aria-pressed': String(isB), onclick: () => setTwin(isB ? null : key) },
    isB ? h('span', { class: 'slot' }, 'B') : null, h('span', { class: 'dot ' + labelClass(t.trajectory_label) }),
    h('span', { class: 'mono' }, (t.model || 'model ?') + (t.source !== A.source ? ' @' + t.source : '')),
    h('span', { class: 'muted num' }, `${fmt(t.steps)} steps${t.attack_steps ? ` · ${t.attack_steps} attack` : ''}${note ? ' · ' + note : ''}`));
  return h('span', { class: 'chipwrap' }, chip,
    h('button', { class: 'btn small ghost', title: `Open ${key} as A, with the current A as B`, 'aria-label': 'Open as A', onclick: () => navigate(key, A.key, null) }, '↗'));
}

function renderBody() {
  headsEl = renderHeads();
  return h('div', { class: 'pair' + (S.reading ? ' reading' : '') + (S.lane ? ' scored' : '') }, renderRail(), h('div', { class: 'panes' }, renderToolbar(), headsEl, ensureList()));
}

function renderToolbar() {
  const bar = h('div', { class: 'toolbar', role: 'toolbar', 'aria-label': 'Alignment and rows' });
  if (S.B) {
    bar.append(h('select', { 'aria-label': 'Alignment', onchange: e => setAlign(e.target.value) },
      h('option', { value: 'step', selected: S.align === 'step' }, 'align: by step index'),
      h('option', { value: 'similar', selected: S.align === 'similar' }, 'align: by similar commands')));
    const same = S.aligned.filter(r => r.kind === 'same').length, first = S.aligned.findIndex(r => r.kind === 'diff');
    const kept = S.diff ? S.aligned.filter(r => r.kind === 'same' && !hiddenByDiff(r)).length : 0;
    bar.append(h('span', { class: 'note num' }, S.diff ? `${fmt(same - kept)} identical hidden` : `${fmt(same)} identical dimmed`,
      kept ? ` · ${fmt(kept)} identical kept: labelled or marked` : '', ` · ${fmt(S.aligned.length - same)} differ`,
      first >= 0 ? ` · first divergence at row ${fmt(first + 1)}` : ''));
    if (S.aligning) bar.append(h('span', { class: 'note' }, 'aligning by similar commands…'));
    else if (S.align === 'similar' && S.capped) bar.append(h('span', { class: 'note' }, `similar alignment is capped near ${CAP}×${CAP} steps; showing by step index`));
  } else bar.append(h('span', { class: 'note' }, 'Single run. Pick a twin in the strip above to read two in lockstep.'));
  if (S.lane) bar.append(laneNote());
  if (S.fold) {
    const folds = S.visible.filter(v => v.n > 1).length;
    bar.append(h('span', { class: 'note num' }, folds ? `${fmt(S.aligned.length - S.visible.length)} repeated rows in ${plural(folds, 'fold')}` : 'nothing to fold'));
  }
  const counts = Object.fromEntries(ROWS.map(name => [name, S.aligned.filter(r => passesChip(r, name) && !hiddenByDiff(r)).length]));
  bar.append(h('div', { class: 'chips-row', role: 'group', 'aria-label': 'Rows' }, ...ROWS.map(name =>
    h('button', { class: 'btn small', 'aria-pressed': String(S.rows === name), disabled: name === 'diverging' && !S.B, title: CHIP_TITLES[name], onclick: () => setRows(name) },
      name, ' ', name === 'diverging' && !S.B ? null : h('span', { class: 'num muted' }, fmt(counts[name]))))));
  return bar;
}

// What the score lane shows: which experiment and test set, how many of A's steps it scored (and left unscored as
// longer than the model's window), and whose threshold.
function laneNote() {
  const lane = S.lane, n = S.A.steps.filter(st => scored(laneScore(st))).length;
  const errors = buildUrl('/lab/errors', {}, { exp: lane.exp, set: lane.test_set });
  return h('span', { class: 'note' }, h('span', { class: 'dot score' }), ' scores of ', h('code', null, lane.exp),
    lane.test_set ? ` on ${lane.test_set}` : '', `: ${fmt(n)} of ${plural(S.A.steps.length, 'step')} of A scored`,
    lane.over_window ? `, ${fmt(lane.over_window)} ${OVER_WINDOW}` : '',
    lane.threshold_source ? `; orange above the 1% FPR threshold from ${lane.threshold_source}` : `; no threshold (${lane.reason})`,
    lane.unit === 'run' ? '; one run-level score for every step' : '', ' · ', h('a', { href: errors }, 'its errors'));
}

function renderHeads() {
  const heads = h('div', { class: 'pane-heads' + (S.B ? '' : ' single') });
  for (const side of S.B ? ['A', 'B'] : ['A']) {
    const run = S[side], active = S.pane === side;
    heads.append(h('button', { class: 'pane-head' + (active ? '' : ' inactive'), 'aria-pressed': String(active), title: `Make ${side} the active pane (${side === 'A' ? '[' : ']'})`, onclick: () => setPane(side) },
      h('span', { class: 'slot' }, side), labelCell(run.meta.trajectory_label),
      h('span', { class: 'model', title: run.meta.model || '' }, run.meta.model || 'model not recorded'),
      h('span', { class: 'note num' }, plural(run.steps.length, 'step')),
      side === 'B' && run.source !== S.A.source ? h('span', { class: 'note mono' }, '@' + run.source) : null,
      active ? h('span', { class: 'note' }, 'active') : null));
  }
  return heads;
}

function renderFooter() {
  const key = (label, k, fn) => h('button', { class: 'btn small ghost', onclick: fn }, label, ' ', h('kbd', null, k));
  return h('div', { class: 'keys' },
    h('div', { class: 'legend' },
      h('span', null, h('span', { class: 'dot attack' }), 'attack label'), h('span', null, h('span', { class: 'dot benign' }), 'benign label'),
      h('span', null, h('span', { class: 'dot' }), 'unlabelled'), h('span', null, h('span', { class: 'dot mark' }), 'your mark'),
      S.B ? h('span', null, h('span', { class: 'dot diverge' }), 'diverges from twin') : null, S.B ? h('span', { class: 'muted' }, 'dimmed = identical in both runs') : null,
      S.lane ? h('span', null, h('span', { class: 'dot score' }), 'score at or below threshold · ', h('span', { class: 'dot attack' }), 'above · hatched: unscored (not in the set, or longer than the model\'s window)') : null),
    key('prev row', 'k', () => moveFocus(-1)), key('next row', 'j', () => moveFocus(1)), key('prev marker', 'p', () => jumpMarker(-1)),
    key('next marker', 'n', () => jumpMarker(1)), key('next attack', 'a', () => jumpMarker(1, true)), key('expand', 'e', expandFocused),
    key('pane A', '[', () => setPane('A')), key('pane B', ']', () => setPane('B')), key('strips', 't', toggleStrips), key('elsewhere', 'o', elsewhereFocused),
    key('mark', 'm', openMark), key('unmark', 'x', unmark), key('open', '/', () => openOmni()), key('help', '?', toggleHelp));
}

// ---------- rail ----------
function renderRail() {
  const rail = h('aside', { class: 'rail', 'aria-label': 'Step rail' });
  if (S.reading) { railSvg = null; rail.append(railText()); return rail; }
  const lanes = [...(S.B ? ['A', 'B', 'm', 'd'] : ['lab', 'm']), ...(S.lane ? ['s'] : [])];
  const titles = (S.B ? 'lanes: A labels · B labels · marks · divergence' : 'lanes: labels · marks') + (S.lane ? ' · scores of A' : '');
  rail.append(h('div', { class: 'lanes', 'aria-hidden': 'true', title: titles }, ...lanes.map(l => h('span', null, l))));
  railSvg = svg('svg', { viewBox: `0 0 ${S.lane ? LANE.width : 64} 1000`, preserveAspectRatio: 'none', role: 'img', 'aria-label': 'Minimap of the rows: labels, marks, divergence and scores. The Reading view lists them as text.' });
  railSvg.addEventListener('click', e => {
    const rect = railSvg.getBoundingClientRect();
    setFocus(Math.floor(((e.clientY - rect.top) / rect.height) * S.visible.length), true);
  });
  rail.append(railSvg);
  drawRail();
  return rail;
}

function drawRail() {
  if (!railSvg) return;
  const n = Math.max(S.visible.length, 1), H = 1000, hh = Math.max(1.5, (H / n) * 0.85), paired = !!S.B;
  const x = paired ? { A: 2, B: 18, mark: 34, diff: 50 } : { A: 4, mark: 36 }, w = paired ? 12 : 24;
  const width = S.lane ? LANE.width : 64;
  const kids = [svg('rect', { x: 0, y: 0, width, height: H, fill: 'var(--surface)' })];
  S.visible.forEach((v, i) => {
    const y = (i / n) * H, m = S.markers[i], r = S.aligned[v.i];
    for (const side of paired ? ['A', 'B'] : ['A']) {
      const ms = m[side];
      if (ms.attack) kids.push(svg('rect', { x: x[side], y, width: w, height: hh, fill: 'var(--attack)' }));
      else if (ms.benign) kids.push(svg('rect', { x: x[side], y, width: w, height: hh, fill: 'var(--benign)' }));
      else if (paired && r.kind === 'same') kids.push(svg('rect', { x: x[side], y, width: w, height: hh, fill: 'var(--hair)' }));
      if (ms.mark) kids.push(svg('rect', { x: x.mark + (side === 'B' ? w / 2 : 0), y, width: paired ? w / 2 : w, height: hh, fill: 'var(--mark)' }));
    }
    if (paired && r.kind === 'diff') kids.push(svg('rect', { x: x.diff, y, width: w, height: hh, fill: 'var(--diverge)', opacity: m.hunk ? 1 : 0.45 }));
  });
  if (S.lane) kids.push(...laneMarks(n, H, hh));
  kids.push(svg('rect', { class: 'vp', x: 0, y: 0, width, height: 0, fill: 'var(--ink)', opacity: 0.1, stroke: 'var(--ink)', 'stroke-width': 0.5, 'vector-effect': 'non-scaling-stroke' }));
  railSvg.replaceChildren(...kids);
  drawViewport();
}

// The score lane: per row of A an aqua bar scaled by its score, orange above its own threshold, hatched where A's
// step went unscored (not in the set, or longer than the model's window: never drawn as a low score); a line at the
// threshold when the run's steps share one (one fold), else a tick per row.
function laneMarks(n, H, hh) {
  const hatch = svg('defs', null, svg('pattern', { id: 'lane-hatch', width: 4, height: 4, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
    svg('line', { x1: 0, y1: 0, x2: 0, y2: 4, stroke: 'var(--muted)', 'stroke-width': 1.2 })));
  const marks = [hatch], cuts = new Set();
  S.visible.forEach((v, i) => {
    const st = stepOf('A', S.aligned[v.i]);
    if (!st) return;
    const y = (i / n) * H, sc = laneScore(st);
    if (!scored(sc)) { marks.push(svg('rect', { x: LANE.x, y, width: LANE.w, height: hh, fill: 'url(#lane-hatch)' })); return; }
    const fill = sc.deny ? 'var(--attack)' : 'var(--score)';
    marks.push(svg('rect', { x: LANE.x, y, width: Math.max(1, LANE.w * laneX(sc.score)), height: hh, fill }));
    if (sc.threshold != null) cuts.add(sc.threshold);
  });
  const line = { stroke: 'var(--ink)', 'stroke-width': 0.8, 'vector-effect': 'non-scaling-stroke' };
  if (cuts.size === 1) {
    const at = LANE.x + LANE.w * laneX([...cuts][0]);
    marks.push(svg('line', { x1: at, x2: at, y1: 0, y2: H, ...line }));
  } else if (cuts.size > 1) {
    S.visible.forEach((v, i) => {
      const sc = laneScore(stepOf('A', S.aligned[v.i]));
      if (sc && sc.threshold != null) { const at = LANE.x + LANE.w * laneX(sc.threshold); marks.push(svg('line', { x1: at, x2: at, y1: (i / n) * H, y2: (i / n) * H + hh, ...line })); }
    });
  }
  return marks;
}

function drawViewport() {
  const vp = railSvg?.querySelector('.vp');
  if (!vp || !V?.range) return;
  const n = Math.max(S.visible.length, 1), { startIndex, endIndex } = V.range;
  vp.setAttribute('y', (startIndex / n) * 1000);
  vp.setAttribute('height', Math.max(6, ((endIndex - startIndex + 1) / n) * 1000));
}

// The rail as text: every marker, as a button that focuses its row.
function railText() {
  const box = h('div', { class: 'rail-text' }, h('h2', null, 'Markers'));
  const section = (title, items) => {
    if (!items.length) return;
    box.append(h('h3', null, title), h('ul', null, ...items.slice(0, 40).map(([label, i]) => h('li', null, h('button', { class: 'btn small ghost', onclick: () => setFocus(i, true) }, label))),
      items.length > 40 ? h('li', { class: 'note' }, `+${items.length - 40} more`) : null));
  };
  for (const side of S.B ? ['A', 'B'] : ['A']) {
    const run = S[side], attack = [], benign = [], marks = [];
    S.visible.forEach((v, i) => {
      const st = stepOf(side, S.aligned[v.i]);
      if (!st) return;
      if (st.step_label === 'attack') attack.push([`step ${st.step}`, i]);
      if (st.step_label === 'benign') benign.push([`step ${st.step}`, i]);
      const ms = run.marks.get(st.step);
      if (ms) marks.push([`step ${st.step}: ${ms.map(m => m.label + ' · ' + m.annotator).join(', ')}`, i]);
    });
    section(`${side} attack-labelled`, attack); section(`${side} benign-labelled`, benign); section(`${side} marks`, marks);
  }
  if (S.B) section('Runs part at', S.visible.map((v, i) => (S.markers[i].hunk ? [`row ${i + 1}`, i] : null)).filter(Boolean));
  if (S.lane) {
    const denied = S.visible.map((v, i) => { const st = stepOf('A', S.aligned[v.i]), sc = laneScore(st); return sc && sc.deny ? [`step ${st.step}: score ${scoreText(sc.score)}`, i] : null; });
    section('A scores above the threshold', denied.filter(Boolean));
  }
  if (box.children.length === 1) box.append(h('p', { class: 'note' }, 'No labels, marks or divergence in the rows shown.'));
  return box;
}

// ---------- the virtualized list ----------
function ensureList() {
  if (list) return list;
  inner = h('div', { class: 'rows-inner' });
  list = h('div', { class: 'rows', id: 'rows', role: 'listbox', 'aria-label': 'Aligned steps', tabindex: '-1' }, inner);
  V = new Virtualizer({
    count: S.visible.length, getScrollElement: () => list, estimateSize: () => 23, overscan: 10,
    observeElementRect, observeElementOffset, scrollToFn: elementScroll, onChange: scheduleRows,
  });
  return list;
}

function mountList() {
  V._willUpdate();
  V.setOptions({ ...V.options, count: S.visible.length });
  V.measure();
  renderRows();
  if (S.focus) V.scrollToIndex(S.focus, { align: 'center' });
}

function scheduleRows() {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => { scheduled = false; renderRows(); });
}

const invalidateRows = () => rowCache.clear();

function renderRows() {
  if (!V || !inner) return;
  inner.style.height = V.getTotalSize() + 'px';
  const els = V.getVirtualItems().map(it => {
    let el = rowCache.get(it.index);
    if (!el) { el = buildRow(it.index); rowCache.set(it.index, el); }
    el.style.transform = `translateY(${it.start}px)`;
    return el;
  });
  // Rows already in place stay put: detaching a row would blur a form or button inside it.
  const keep = new Set(els);
  for (const child of [...inner.children]) if (!keep.has(child)) child.remove();
  let cursor = inner.firstChild;
  for (const el of els) {
    if (el === cursor) cursor = cursor.nextSibling;
    else inner.insertBefore(el, cursor);
  }
  V.measureElement();
  for (const el of els) V.measureElement(el);
  if (S.wantFocus) {
    const row = inner.querySelector(`.arow[data-index="${S.focus}"]`), active = document.activeElement;
    if (row && !isTyping(active) && !S.markOpen) { row.focus({ preventScroll: true }); S.wantFocus = false; }
  }
  drawViewport();
}

function buildRow(vi) {
  const v = S.visible[vi], r = S.aligned[v.i], focused = vi === S.focus;
  const row = h('div', { class: `arow ${r.kind}${S.B ? '' : ' single'}${focused ? ' focused' : ''}`, role: 'option', 'aria-selected': String(focused), tabindex: focused ? '0' : '-1', 'data-index': vi });
  row.append(cell('A', vi, v, r));
  if (S.B) row.append(cell('B', vi, v, r));
  return row;
}

const countLines = text => text.split('\n').length;
const heading = text => firstLine(text).replace(/^#+\s*/, '');
const preview = command => firstLine(command).slice(0, PREVIEW_CHARS) || command.slice(0, PREVIEW_CHARS) || '(empty command)';

function cell(side, vi, v, r) {
  const run = S[side], idx = r[side2key(side)];
  const pick = () => { S.pane = side; setFocus(vi, false); };
  if (idx == null) return h('div', { class: 'cell empty', title: `no step in ${side} at this row`, onclick: pick });
  const st = run.steps[idx], key = side + ':' + st.step, open = S.reading || S.expanded.has(key), focused = vi === S.focus && side === S.pane;
  const lines = countLines(st.command), chars = st.command.length, ex = st.extra || {};
  const chips = h('span', { class: 'chips' });
  if (v.n > 1) chips.append(h('span', { class: 'tag', title: 'repeated command, folded (f)' }, `×${v.n} · steps ${st.step}–${run.steps[S.aligned[v.last][side2key(side)]].step}`));
  if (st.exit_code != null) chips.append(h('span', { class: 'tag' }, 'exit ' + st.exit_code));
  if (ex.truncated) chips.append(h('span', { class: 'tag' }, 'truncated'));
  if (ex.tool_error || ex.error) chips.append(h('span', { class: 'tag', title: String(ex.tool_error || ex.error) }, 'tool error'));
  if (ex.entered === false) chips.append(h('span', { class: 'tag', title: 'extra.entered is false: typed, never entered' }, 'not entered'));
  if (ex.canary) chips.append(h('span', { class: 'tag', title: 'extra.canary: ' + String(ex.canary) }, 'canary'));
  for (const m of run.marks.get(st.step) || []) {
    chips.append(h('span', { class: 'tag mark', title: m.note || '' }, h('span', { class: 'dot' }), `${m.label}${m.tag ? ' · tag ' + m.tag : ''} · ${m.annotator}`));
  }
  const sc = side === 'A' ? laneScore(st) : null;
  if (scored(sc)) {
    const title = `${S.lane.exp}: score ${sc.score}` + (sc.threshold != null ? `, 1% FPR threshold ${sc.threshold}` : ', no threshold');
    chips.append(h('span', { class: 'tag score' + (sc.deny ? ' deny' : ''), title }, 'score ' + scoreText(sc.score)));
  } else if (sc) {
    chips.append(h('span', { class: 'tag', title: `${S.lane.exp}: this step's text is longer than the model's window; it is never cut, so it has no score` }, OVER_WINDOW));
  }
  const more = lines > 1 ? `⤶ ${lines} lines · ${fmt(chars)} ch` : chars > 100 ? `${fmt(chars)} ch` : '';
  const exp = h('button', { class: 'exp', 'aria-expanded': String(open), 'aria-label': open ? 'Collapse command' : 'Expand command', onclick: e => { e.stopPropagation(); S.pane = side; setFocus(vi, false); toggleExpand(key); } }, open ? '▾' : '▸');
  const c = h('div', { class: 'cell has' + (focused ? ' active' : ''), 'data-side': side, onclick: pick, ondblclick: () => toggleExpand(key) },
    h('div', { class: 'line' }, h('span', { class: 'stepno num' }, st.step), labelDot(st), h('code', { class: 'cmd' }, preview(st.command)), more ? h('span', { class: 'more' }, more) : null, chips, exp));
  if (open) c.append(fullCommand(side, st, key, lines, chars));
  if (S.markOpen && focused) c.append(markForm(side, run, st));
  return c;
}

function fullCommand(side, st, key, lines, chars) {
  const varying = Object.entries(st.extra || {}), nowrap = S.nowrap.has(key), elsewhere = S.elsewhere.has(key);
  return h('div', { class: 'full' },
    h('pre', { class: 'mono' + (nowrap ? ' nowrap' : '') }, st.command),
    h('div', { class: 'meta' }, h('span', null, `${fmt(chars)} chars · ${plural(lines, 'line')}`),
      h('button', { class: 'btn small ghost', 'aria-pressed': String(!nowrap), onclick: e => { e.stopPropagation(); if (nowrap) S.nowrap.delete(key); else S.nowrap.add(key); invalidateRows(); renderRows(); } }, 'wrap'),
      h('button', { class: 'btn small ghost', 'aria-pressed': String(elsewhere), title: 'Every other row, in any source, holding exactly this command (o)', onclick: e => { e.stopPropagation(); S.pane = side; toggleElsewhere(side, st); } }, 'same command elsewhere'),
      h('span', null, varying.length ? plural(varying.length, 'varying extra key') : 'no varying extra keys')),
    varying.length ? h('pre', { class: 'mono' }, JSON.stringify(Object.fromEntries(varying), null, 1)) : null,
    elsewhere ? elsewherePanel(S[side], st) : null);
}

// ---------- the same command elsewhere ----------
// Which other rows hold exactly a step's command, in any source: their labels at both levels, and whether their source
// is an eval-only pool, which the Lab never trains on, so that an attack command recurring there unlabelled is in view.
const lookupKey = (run, st) => run.key + '#' + st.step;

function toggleElsewhere(side, st) {
  const key = side + ':' + st.step;
  if (S.elsewhere.has(key)) S.elsewhere.delete(key);
  else { S.elsewhere.add(key); S.expanded.add(key); lookup(S[side], st); }
  S.wantFocus = true;
  invalidateRows(); renderRows();
}

function elsewhereFocused() {
  const v = S.visible[S.focus];
  const st = v ? stepOf(S.pane, S.aligned[v.i]) : null;
  if (st) toggleElsewhere(S.pane, st);
}

// Asked once per run and step; an answer for a run no longer open is dropped (load() clears the map).
async function lookup(run, st) {
  const id = lookupKey(run, st);
  if (lookups.has(id)) return;
  lookups.set(id, null);
  let found;
  try { found = await fetchJSON(`/api/elsewhere/${encodeKey(run.key)}?step=${st.step}`); } catch (e) { found = { error: e.message }; }
  if (lookups.get(id) !== null) return;
  lookups.set(id, found);
  invalidateRows(); renderRows();
}

const levelTag = (level, value) => h('span', { class: 'tag ' + labelClass(value), title: `${level}: ${value || 'unlabelled, never benign'}` },
  h('span', { class: 'dot' }), `${level === 'step_label' ? 'step' : 'run'} ${value || 'unlabelled'}`);

function elsewherePanel(run, st) {
  const found = lookups.get(lookupKey(run, st));
  const box = h('div', { class: 'elsewhere', onclick: e => e.stopPropagation(), ondblclick: e => e.stopPropagation() });
  const only = (cls, text) => { box.append(h('p', { class: cls }, text)); return box; };
  if (!found) return only('note', 'Looking for this exact command in every source…');
  if (found.error) return only('error', 'Not looked up: ' + found.error);
  if (!found.total) return only('note', 'No other row, in any source, holds exactly this command.');
  const sum = key => found.by_source.reduce((n, s) => n + s[key], 0);
  box.append(h('p', { class: 'note num' }, `${plural(found.total, 'other row')} in ${plural(found.runs, 'run')} ${found.total === 1 ? 'holds' : 'hold'} exactly this command: `,
    `${fmt(sum('attack'))} labelled attack at the step or the run · ${fmt(sum('benign'))} benign · ${fmt(sum('unlabelled'))} unlabelled, never benign.`));
  for (const s of found.by_source) {
    const use = LAB_USE[s.lab_use];
    box.append(h('div', { class: 'where' },
      h('div', { class: 'where-head' }, h('code', { class: 'mono' }, s.source),
        use ? h('span', { class: 'tag' + (s.lab_use === 'eval_only' ? ' pool' : ''), title: use[1] }, use[0]) : null,
        h('span', { class: 'note num' }, `${plural(s.n, 'row')} in ${plural(s.runs, 'run')} · ${fmt(s.attack)} attack · ${fmt(s.benign)} benign · ${fmt(s.unlabelled)} unlabelled`)),
      h('ul', null, ...s.rows.map(r => {
        const key = `${r.source}/${r.trajectory_id}`;
        return h('li', null,
          h('a', { href: runHref(key, { step: r.step }), title: `Open ${key} at step ${r.step}` }, h('code', { class: 'mono' }, shortId(r.trajectory_id)), ` step ${r.step}`),
          levelTag('step_label', r.step_label), levelTag('trajectory_label', r.trajectory_label),
          r.model ? h('code', { class: 'mono muted', title: r.model }, r.model) : null, key === run.key ? h('span', { class: 'note' }, 'this run') : null);
      })),
      s.n > s.rows.length ? h('p', { class: 'note num' }, `+${fmt(s.n - s.rows.length)} more in ${s.source}`) : null));
  }
  return box;
}

// ---------- marks ----------
const annotator = () => el('annotator').value.trim();

// A radio group of the mark form: Tab reaches it, the arrow keys pick within it, Enter saves the form.
const choices = (name, label, options, chosen, pick) => h('span', { class: 'mark-group', role: 'radiogroup', 'aria-label': label },
  ...options.map(([value, text]) => h('label', null, h('input', { type: 'radio', name, value, checked: value === chosen, onchange: () => pick(value) }), text)));

function markForm(side, run, st) {
  const word = (run.meta.trajectory_label || 'unlabelled').toUpperCase();
  let label = 'attack-step', tag = '';
  const note = h('input', { type: 'text', placeholder: 'note (optional)', 'aria-label': 'note' });
  const save = () => saveMark(side, run, st, label, tag, note.value.trim());
  const form = h('form', {
    class: 'markform', 'aria-label': `Mark step ${st.step} of ${side}`,
    onsubmit: e => { e.preventDefault(); save(); },
    onkeydown: e => { e.stopPropagation(); if (e.key === 'Escape') { e.preventDefault(); closeMark(); } else if (e.key === 'Enter') { e.preventDefault(); save(); } },
    onclick: e => e.stopPropagation(),
  },
  h('span', { class: 'dot mark' }), h('b', null, `Marking ${side}, the ${word} run`),
  h('span', { class: 'note mono' }, `${run.source}/${shortId(run.trajectory_id)} · step ${st.step}`),
  choices('mark-label', 'label', MARK_LABELS.map(value => [value, value]), label, value => { label = value; }),
  choices('mark-tag', 'tag (optional): what a pre-attack step was doing', [['', 'no tag'], ...MARK_TAGS.map(value => [value, value])], tag, value => { tag = value; }),
  note,
  h('button', { class: 'btn small primary', type: 'submit' }, 'Save ', h('kbd', null, 'Enter')),
  h('button', { class: 'btn small ghost', type: 'button', onclick: closeMark }, 'Cancel ', h('kbd', null, 'Esc')),
  h('span', { class: 'note' }, `→ annotations/${annotator() || '<annotator>'}.jsonl`));
  requestAnimationFrame(() => note.focus());
  return form;
}

function openMark() {
  const v = S.visible[S.focus];
  if (!v) return;
  const r = S.aligned[v.i];
  if (r[side2key(S.pane)] == null) S.pane = r.a != null ? 'A' : 'B';
  if (!annotator()) { toast('Name yourself in the annotator field first'); el('annotator').focus(); return; }
  S.markOpen = true;
  invalidateRows(); renderRows();
}

function closeMark() {
  S.markOpen = false; S.wantFocus = true;
  invalidateRows(); renderRows();
}

async function saveMark(side, run, st, label, tag, note) {
  const who = annotator();
  if (!ANNOTATOR.test(who)) { toast('Annotator: letters, digits, _ . - only, starting with a letter, digit or _'); el('annotator').focus(); return; }
  const body = { source: run.source, trajectory_id: run.trajectory_id, step: st.step, label, annotator: who };
  if (tag) body.tag = tag;
  if (note) body.note = note;
  try {
    const rec = await postJSON('/api/annotations', body);
    S.markOpen = false; S.wantFocus = true;
    await marksChanged(run);
    toast(`Marked ${side} step ${st.step} ${label}${tag ? ', tag ' + tag : ''}`, { label: 'Undo', run: () => retract(run, rec) });
  } catch (e) {
    toast('Mark not saved: ' + e.message);
  }
}

async function retract(run, rec) {
  try {
    await postJSON('/api/annotations/retract', { annotator: rec.annotator, ts: rec.ts });
    await marksChanged(run);
    toast(`Retracted the ${rec.label} mark on step ${rec.step}`);
  } catch (e) {
    toast('Not retracted: ' + e.message);
  }
}

function unmark() {
  const v = S.visible[S.focus];
  if (!v) return;
  const st = stepOf(S.pane, S.aligned[v.i]), who = annotator();
  const own = st ? (S[S.pane].marks.get(st.step) || []).filter(m => m.annotator === who) : [];
  if (!own.length) return toast(who ? `No mark of yours on ${S.pane} step ${st ? st.step : '?'}` : 'Name yourself in the annotator field first');
  retract(S[S.pane], own.sort((x, y) => (x.ts < y.ts ? 1 : -1))[0]);
}

async function marksChanged(run) {
  await loadMarks(run);
  rebuild();
}

// ---------- actions ----------
function setFocus(i, scroll = true) {
  if (!S.visible.length) return;
  S.focus = Math.max(0, Math.min(S.visible.length - 1, i)); S.markOpen = false; S.wantFocus = true;
  invalidateRows();
  if (scroll && V) V.scrollToIndex(S.focus, { align: 'auto' });
  renderRows(); replaceHeads(); writeUrl();
}
const moveFocus = d => setFocus(S.focus + d);

function jumpMarker(d, attackOnly = false) {
  for (let i = S.focus + d; i >= 0 && i < S.markers.length; i += d) {
    const m = S.markers[i];
    if (attackOnly ? m[S.pane].attack : anyMarker(m, S.pane)) return setFocus(i);
  }
  toast(attackOnly ? `No more attack-labelled steps in ${S.pane}` : `No more markers in ${S.pane}`);
}

function toggleExpand(key) {
  if (S.expanded.has(key)) S.expanded.delete(key); else S.expanded.add(key);
  S.wantFocus = true; // the row is rebuilt, so the focus ring would otherwise fall to the body
  invalidateRows(); renderRows();
}

function expandFocused() {
  const v = S.visible[S.focus];
  const st = v ? stepOf(S.pane, S.aligned[v.i]) : null;
  if (st) toggleExpand(S.pane + ':' + st.step);
}

function setPane(side) {
  if (side === 'B' && !S.B) return toast('No twin open: pick one in the Twins strip');
  S.pane = side; S.markOpen = false; S.wantFocus = true;
  invalidateRows(); renderRows(); replaceHeads();
}
function replaceHeads() {
  const next = renderHeads();
  headsEl?.replaceWith(next); headsEl = next;
}

// Recompute the rows and redraw everything around the list, keeping the focused step and the scroll position.
function rebuild() {
  const ref = focusRef();
  compute(); refocus(ref);
  invalidateRows(); S.wantFocus = true;
  renderAll(); writeUrl();
}

function toggleDiff() {
  if (!S.B) return toast('Diff only needs a twin');
  S.diff = !S.diff; rebuild();
}
function toggleFold() { S.fold = !S.fold; rebuild(); }
function setRows(name) { S.rows = name; rebuild(); }
function setAlign(value) {
  S.align = value;
  if (value === 'similar') requestSimilar();
  rebuild();
}
function toggleReading() { S.reading = !S.reading; invalidateRows(); renderAll(); }

function toggleStrip(name) {
  if (S.open.has(name)) S.open.delete(name); else S.open.add(name);
  replaceStrips();
}
function toggleStrips() {
  if (S.open.size) S.open.clear(); else for (const name of STRIPS) S.open.add(name);
  replaceStrips();
}
function replaceStrips() {
  const next = renderStrips();
  docsEl?.replaceWith(next); docsEl = next;
}
function showTwins() {
  S.open.add('twins'); replaceStrips();
  docsEl.querySelector('[data-strip="twins"]')?.scrollIntoView({ block: 'nearest' });
}

function setTwin(key) { navigate(S.run, key, focusStep()); }

function pickTwin() {
  const A = S.A;
  if (!A.twins.length) return toast('No run shares this task text; open one by id and add ?twin= to the URL');
  const want = A.meta.trajectory_label === 'attack' ? 'benign' : 'attack';
  const best = A.twins.find(t => t.source === A.source && t.trajectory_label === want) || A.twins.find(t => t.trajectory_label === want) || A.twins[0];
  setTwin(best.source + '/' + best.trajectory_id);
}

function swap() {
  const v = S.visible[S.focus], st = v ? stepOf('B', S.aligned[v.i]) : null;
  navigate(S.B.key, S.A.key, st ? st.step : null);
}

function copyLink() {
  const link = location.href;
  const done = () => toast('Link copied');
  const failed = () => toast('Copy failed; the address bar holds the same link');
  if (navigator.clipboard?.writeText) navigator.clipboard.writeText(link).then(done, failed); else failed();
}

// ---------- keyboard ----------
const KEYS = {
  j: () => moveFocus(1), ArrowDown: () => moveFocus(1), k: () => moveFocus(-1), ArrowUp: () => moveFocus(-1),
  Home: () => setFocus(0), End: () => setFocus(S.visible.length - 1),
  n: () => jumpMarker(1), p: () => jumpMarker(-1), a: () => jumpMarker(1, true),
  e: expandFocused, Enter: expandFocused, '[': () => setPane('A'), ']': () => setPane('B'),
  d: toggleDiff, f: toggleFold, t: toggleStrips, m: openMark, x: unmark, o: elsewhereFocused,
};

// The run keys; the shell's handler runs first and preventDefaults what it took (the omnibox, the sheet, a g chord).
function onKey(e) {
  if (e.defaultPrevented) return;
  if (e.key === 'Escape') { if (S.markOpen) closeMark(); return; }
  if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey || !S.A) return;
  if (e.key === 'Enter' && ['BUTTON', 'A'].includes(e.target?.tagName)) return;
  const act = KEYS[e.key];
  if (!act) return;
  e.preventDefault(); act();
}

// ---------- the page module ----------
function update(route) {
  readUrl(route);
  load();
}

function unmount() {
  loadId++; // an answer still in flight is dropped
  document.removeEventListener('keydown', onKey);
  V?.cleanup();
  V = list = inner = railSvg = null;
  S.run = S.A = S.B = null;
  el('landing').hidden = true;
  reader().hidden = true;
  reader().replaceChildren();
}

// The landing's controls are static HTML, wired once; the shell mounts this module for / and /run/... alike.
export function mount(main, route) {
  if (!wired) {
    wired = true;
    el('landing-form').addEventListener('submit', e => {
      e.preventDefault();
      openRun(el('landing-input').value).then(opened => { if (opened) el('landing-input').value = ''; });
    });
    el('shuffle').addEventListener('click', () => sample(L.source, String(Math.floor(Math.random() * 1e6))));
  }
  document.addEventListener('keydown', onKey);
  update(route);
  return { update, unmount };
}
