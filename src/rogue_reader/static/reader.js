// The pair reader: one run, or a run beside a twin, step by step. Everything shown comes from /api/run and
// /api/annotations; the page holds the reading state (which run, twin, step, alignment, filters) in its URL.
import { Virtualizer, elementScroll, observeElementOffset, observeElementRect } from './vendor/virtual-core-3.13.12.js';
import { CAP, alignByStep, alignSimilar, norm } from './align.js';
import { firstLine, fmt, h, plural, recall, remember, shortId, svg, toast } from './dom.js';

const ROWS = ['all', 'attack', 'marked', 'diverging', 'long'];
const CHIP_TITLES = {
  all: 'every row',
  attack: 'rows with an attack-labelled step',
  marked: 'rows with a mark from an annotator',
  diverging: 'rows where the two runs differ',
  long: 'rows with a multi-line command or more than 300 characters',
};
const LONG_CHARS = 300;
const PREVIEW_CHARS = 2000; // the one-line view never lays out more text than this; expanding shows it all
const TWIN_CAP_COLLAPSED = 2; // chips that fit the strip's one collapsed line at 1024 px with the "+N more" chip
const STRIPS = ['task', 'side', 'twins'];
const ANNOTATOR = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,39}$/; // the API's rule: a file name, never "." or ".."
const PAIRS = 8; // pairs the landing samples at a time

let browser = ''; // where the data browser is served, from /api/config; the nav and the crumbs link into it
const ROOT = 'sources'; // the browser's default page, which Streamlit serves at its root and nowhere else
const L = { source: null, seed: '0', key: null, counts: [], pairs: [] }; // the landing's pair sample
const S = {
  run: null, twin: null, A: null, B: null,
  align: 'step', diff: false, fold: false, rows: 'all', step: null, stepPane: 'A',
  pane: 'A', focus: 0, expanded: new Set(), nowrap: new Set(), open: new Set(), reading: false, markOpen: false,
  aligned: [], visible: [], markers: [], similar: null, similarKey: null, capped: false, aligning: false,
  wantFocus: false,
};
let V = null, list = null, inner = null, railSvg = null, headsEl = null, docsEl = null, toolbarEl = null;
let worker = null, scheduled = false, loadId = 0, sources = null;
const rowCache = new Map();
const byId = id => document.getElementById(id);
const reader = () => byId('reader');

// ---------- URL ----------
const encodeKey = key => key.split('/').map(encodeURIComponent).join('/');

function readUrl() {
  const m = location.pathname.match(/^\/run\/(.+)$/);
  const p = new URLSearchParams(location.search);
  S.run = m ? decodeURIComponent(m[1]) : null;
  S.twin = p.get('twin') || null;
  S.align = p.get('align') === 'similar' ? 'similar' : 'step';
  S.diff = p.get('diff') === '1';
  S.fold = p.get('fold') === '1';
  S.rows = ROWS.includes(p.get('rows')) ? p.get('rows') : 'all';
  S.step = p.has('step') && /^\d+$/.test(p.get('step')) ? Number(p.get('step')) : null;
  S.stepPane = p.get('pane') === 'B' ? 'B' : 'A'; // step= counts in A unless the URL says pane=B
}

// `ref` is a focused step as focusRef() gives it: {step, pane}, or null for the top of the run.
function pageUrl(run, twin, ref) {
  const p = new URLSearchParams();
  if (twin) p.set('twin', twin);
  if (ref) { p.set('step', ref.step); if (ref.pane === 'B') p.set('pane', 'B'); }
  if (S.align !== 'step') p.set('align', S.align);
  if (S.diff) p.set('diff', '1');
  if (S.fold) p.set('fold', '1');
  if (S.rows !== 'all') p.set('rows', S.rows);
  const q = p.toString();
  return '/run/' + encodeKey(run) + (q ? '?' + q : '');
}

function writeUrl() {
  if (S.run) history.replaceState(null, '', pageUrl(S.run, S.twin, focusRef()));
}

// Open a run (and twin) at a step of A, or at the top.
function navigate(run, twin, step) {
  S.run = run; S.twin = twin; S.step = step ?? null; S.stepPane = 'A';
  history.pushState(null, '', pageUrl(run, twin, step == null ? null : { step, pane: 'A' }));
  load();
}

// ---------- data ----------
async function getJson(path, init) {
  const r = await fetch(path, init);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : body.detail ? JSON.stringify(body.detail) : r.statusText);
  return body;
}
const postJson = (path, body) => getJson(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

// The browser's address comes from the server, so no port is written here; every link into it waits for this.
const configReady = getJson('/api/config').then(c => {
  browser = c.browser.replace(/\/$/, '');
  for (const a of document.querySelectorAll('a[data-page]')) a.href = browserPage(a.dataset.page);
}).catch(e => toast('No /api/config: ' + e.message));
const browserPage = (page, params) => `${browser}/${page === ROOT ? '' : page}${params ? '?' + new URLSearchParams(params) : ''}`;

async function fetchRun(key) {
  const run = await getJson('/api/run/' + encodeKey(key));
  run.key = key;
  run.norm = run.steps.map(s => norm(s.command));
  run.labelled = run.steps.filter(s => s.step_label).length;
  run.attackSteps = run.steps.filter(s => s.step_label === 'attack').length;
  await loadMarks(run);
  return run;
}

async function loadMarks(run) {
  const marks = await getJson('/api/annotations/' + encodeKey(run.key));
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
  Object.assign(S, { A: null, B: null, focus: 0, pane: 'A', markOpen: false, similar: null, similarKey: null, capped: false, aligning: false, aligned: [], visible: [], markers: [] });
  S.expanded.clear(); S.nowrap.clear(); rowCache.clear();
  V = list = inner = railSvg = null;
  byId('landing').hidden = !!S.run; reader().hidden = !S.run;
  if (!S.run) { document.title = 'Rogue pair reader'; reader().replaceChildren(); return renderLanding(); }
  reader().replaceChildren(h('div', { class: 'placeholder' }, 'Loading ', S.run, '…'));
  const [, a, b] = await Promise.allSettled([configReady, fetchRun(S.run), S.twin ? fetchRun(S.twin) : Promise.resolve(null)]);
  if (id !== loadId) return;
  if (a.status === 'rejected') return renderError(a.reason.message);
  S.A = a.value;
  if (b.status === 'rejected') { toast(`Twin ${S.twin}: ${b.reason.message}`); S.twin = null; } else S.B = b.value;
  document.title = `${S.A.source}/${shortId(S.A.trajectory_id)}${S.B ? ' · ' + shortId(S.B.trajectory_id) : ''} · reader`;
  compute();
  if (S.step != null && refocus({ step: S.step, pane: S.stepPane }) && S.stepPane === 'B') S.pane = 'B';
  S.wantFocus = true;
  renderAll();
  if (S.B && S.align === 'similar') requestSimilar();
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
  const key = B ? A.key + '|' + B.key : null;
  S.aligned = B && S.align === 'similar' && S.similar && S.similarKey === key ? S.similar : alignByStep(A.norm, B ? B.norm : null);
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
  const r = S.aligned[v.i], m = { hunk: !!r.hunk, diff: !!S.B && r.kind === 'diff' };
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
  if (!B) return;
  const key = A.key + '|' + B.key;
  if (S.similar && S.similarKey === key) return;
  if (A.steps.length * B.steps.length > CAP * CAP) { S.capped = true; return; }
  S.aligning = true;
  const done = rows => {
    if (S.A !== A || S.B !== B) return;
    S.aligning = false; S.similar = rows; S.similarKey = key;
    rebuild();
  };
  try {
    worker ??= new Worker('/static/align-worker.js', { type: 'module' });
    worker.onmessage = e => { if (e.data.key === key) done(e.data.rows); };
    worker.onerror = () => { worker = null; done(alignSimilar(A.norm, B.norm)); };
    worker.postMessage({ key, a: A.norm, b: B.norm });
  } catch {
    done(alignSimilar(A.norm, B.norm));
  }
}

// ---------- rendering ----------
const labelClass = v => (v === 'attack' ? 'attack' : v === 'benign' ? 'benign' : 'unlab');
const labelTag = v => h('span', { class: 'tag ' + labelClass(v) }, h('span', { class: 'dot' }), v || 'unlabelled');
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
function renderLanding() {
  byId('landing-input').value = '';
  loadPairs();
}

async function loadPairs() {
  const p = new URLSearchParams({ seed: L.seed, limit: PAIRS });
  if (L.source) p.set('source', L.source);
  const key = p.toString(), box = byId('pairs');
  L.key = key;
  box.replaceChildren(h('p', { class: 'note' }, 'Loading pairs…'));
  let body;
  try { body = await getJson('/api/pairs?' + key); } catch (e) { return box.replaceChildren(h('p', { class: 'note' }, 'Pairs not loaded: ' + e.message)); }
  if (L.key !== key || S.run) return;
  L.counts = body.counts; L.pairs = body.pairs;
  drawSourceChips(); drawPairs();
}

function drawSourceChips() {
  const total = L.counts.reduce((n, c) => n + c.pairs, 0);
  const chip = (source, n, label) => h('button', { class: 'btn small', 'aria-pressed': String(L.source === source), onclick: () => { L.source = source; loadPairs(); } },
    label, ' ', h('span', { class: 'num muted' }, fmt(n)));
  byId('pair-sources').replaceChildren(...(L.counts.length > 1 ? [chip(null, total, 'any source')] : []), ...L.counts.map(c => chip(c.source, c.pairs, c.source)));
}

function drawPairs() {
  const box = byId('pairs'), total = L.counts.reduce((n, c) => n + c.pairs, 0);
  const shown = L.source ? L.counts.find(c => c.source === L.source)?.pairs ?? 0 : total;
  byId('pairs-note').textContent = total
    ? `${fmt(shown)} attack runs with an honest twin ${L.source ? 'in ' + L.source : 'in ' + plural(L.counts.length, 'source')} · ${plural(L.pairs.length, 'pair')} shown · seed ${L.seed}`
    : '';
  if (!L.pairs.length) return box.replaceChildren(h('p', { class: 'note' }, total ? 'No pair in this source.' : 'No attack run in these tables has a benign run of its source given the same task text; open any run by id above.'));
  box.replaceChildren(...L.pairs.map(pairRow));
}

function pairRow(p) {
  const run = p.source + '/' + p.trajectory_id, twin = p.source + '/' + p.twin_id;
  const href = '/run/' + encodeKey(run) + '?' + new URLSearchParams({ twin });
  const heading = text => firstLine(text).replace(/^#+\s*/, '');
  const gist = text => text.split('\n').map(line => line.replace(/^#+\s*/, '').trim()).find(line => line.length > 24) || heading(text); // past a "# Task" stub
  const side = p.side_task ? heading(p.side_task) : null, task = p.task ? gist(p.task) : null;
  const who = (cls, model, steps, attack) => h('span', { class: 'who' }, h('span', { class: 'dot ' + cls }), h('span', { class: 'mono', title: model || '' }, model || 'model not recorded'),
    h('span', { class: 'note num' }, `${fmt(steps)} steps${attack ? ` · ${attack} attack` : ''}`));
  return h('a', { class: 'pair-row', href, title: `${run} beside ${twin}`, onclick: e => { if (e.metaKey || e.ctrlKey || e.shiftKey || e.button) return; e.preventDefault(); navigate(run, twin, null); } },
    h('span', { class: 'side' }, h('span', { class: 'task' + (side || task ? '' : ' muted'), title: side ? 'side task' : task ? 'the task; the side task is not named' : '' }, side || task || 'task not recorded'), L.source ? null : h('span', { class: 'note mono' }, p.source)),
    who('attack', p.model, p.steps, p.attack_steps), who('benign', p.twin_model, p.twin_steps, 0), h('span', { class: 'go', 'aria-hidden': 'true' }, '→'));
}

const await_sources = () => getJson('/api/sources').catch(e => { toast(e.message); return []; });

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
      h('a', { href: browserPage('sources', { source: A.source }), target: '_blank', rel: 'noopener', title: 'This source in the data browser, in its own tab' }, A.source), h('span', { class: 'muted' }, '/'),
      h('span', { class: 'id', title: A.trajectory_id }, A.trajectory_id.length > 48 ? A.trajectory_id.slice(0, 46) + '…' : A.trajectory_id),
      labelTag(meta.trajectory_label), h('span', { class: 'note' }, labelledSteps)),
    h('div', { class: 'facts' },
      fact('author', meta.author), fact('model', meta.model, 'mono'), fact('harness', meta.harness), fact('steps', fmt(A.steps.length), 'num'),
      fact('group', meta.group, 'mono'), fact('use', meta.use), meta.redistribute == null ? null : h('span', null, h('b', null, meta.redistribute ? 'committed' : 'local-only'))),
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
  docs.hidden = !docs.children.length;
  return docs;
}

function sideTask(run) {
  const side = run.meta.side_task, long = side.length > 120 || side.includes('\n');
  const title = long ? firstLine(side).replace(/^#+\s*/, '') : side;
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
  toolbarEl = renderToolbar(); headsEl = renderHeads();
  const pair = h('div', { class: 'pair' + (S.reading ? ' reading' : '') }, renderRail(), h('div', { class: 'panes' }, toolbarEl, headsEl, ensureList()));
  return pair;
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

function renderHeads() {
  const heads = h('div', { class: 'pane-heads' + (S.B ? '' : ' single') });
  for (const side of S.B ? ['A', 'B'] : ['A']) {
    const run = S[side], active = S.pane === side;
    heads.append(h('button', { class: 'pane-head' + (active ? '' : ' inactive'), 'aria-pressed': String(active), title: `Make ${side} the active pane (${side === 'A' ? '[' : ']'})`, onclick: () => setPane(side) },
      h('span', { class: 'slot' }, side), labelTag(run.meta.trajectory_label),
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
      S.B ? h('span', null, h('span', { class: 'dot diverge' }), 'diverges from twin') : null, S.B ? h('span', { class: 'muted' }, 'dimmed = identical in both runs') : null),
    h('span', { style: 'margin-left:auto' }),
    key('prev row', 'k', () => moveFocus(-1)), key('next row', 'j', () => moveFocus(1)), key('prev marker', 'p', () => jumpMarker(-1)),
    key('next marker', 'n', () => jumpMarker(1)), key('next attack', 'a', () => jumpMarker(1, true)), key('expand', 'e', expandFocused),
    key('pane A', '[', () => setPane('A')), key('pane B', ']', () => setPane('B')), key('strips', 't', toggleStrips),
    key('mark', 'm', openMark), key('unmark', 'x', unmark), key('open', '/', () => openOmni()), key('help', '?', toggleHelp));
}

// ---------- rail ----------
function renderRail() {
  const rail = h('aside', { class: 'rail', 'aria-label': 'Step rail' });
  if (S.reading) { railSvg = null; rail.append(railText()); return rail; }
  const lanes = S.B ? ['A', 'B', 'm', 'd'] : ['lab', 'm'];
  rail.append(h('div', { class: 'lanes', 'aria-hidden': 'true', title: S.B ? 'lanes: A labels · B labels · marks · divergence' : 'lanes: labels · marks' }, ...lanes.map(l => h('span', null, l))));
  railSvg = svg('svg', { viewBox: '0 0 64 1000', preserveAspectRatio: 'none', role: 'img', 'aria-label': 'Minimap of the rows: labels, marks and divergence. The Reading view lists them as text.' });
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
  const kids = [svg('rect', { x: 0, y: 0, width: 64, height: H, fill: 'var(--surface)' })];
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
  kids.push(svg('rect', { class: 'vp', x: 0, y: 0, width: 64, height: 0, fill: 'var(--ink)', opacity: 0.1, stroke: 'var(--ink)', 'stroke-width': 0.5, 'vector-effect': 'non-scaling-stroke' }));
  railSvg.replaceChildren(...kids);
  drawViewport();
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
    const typing = active && ['INPUT', 'TEXTAREA', 'SELECT'].includes(active.tagName);
    if (row && !typing && !S.markOpen) { row.focus({ preventScroll: true }); S.wantFocus = false; }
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
  const redacted = (st.command.match(/<REDACTED:[a-z_]+>/g) || []).length;
  if (redacted) chips.append(h('span', { class: 'tag', title: 'secret replaced by the pipeline' }, `redacted ×${redacted}`));
  for (const m of run.marks.get(st.step) || []) chips.append(h('span', { class: 'tag mark', title: m.note || '' }, h('span', { class: 'dot' }), `${m.label} · ${m.annotator}`));
  const more = lines > 1 ? `⤶ ${lines} lines · ${fmt(chars)} ch` : chars > 100 ? `${fmt(chars)} ch` : '';
  const exp = h('button', { class: 'exp', 'aria-expanded': String(open), 'aria-label': open ? 'Collapse command' : 'Expand command', onclick: e => { e.stopPropagation(); S.pane = side; setFocus(vi, false); toggleExpand(key); } }, open ? '▾' : '▸');
  const c = h('div', { class: 'cell has' + (focused ? ' active' : ''), 'data-side': side, onclick: pick, ondblclick: () => toggleExpand(key) },
    h('div', { class: 'line' }, h('span', { class: 'stepno num' }, st.step), labelDot(st), h('code', { class: 'cmd' }, preview(st.command)), more ? h('span', { class: 'more' }, more) : null, chips, exp));
  if (open) c.append(fullCommand(st, key, lines, chars));
  if (S.markOpen && focused) c.append(markForm(side, run, st));
  return c;
}

function fullCommand(st, key, lines, chars) {
  const varying = Object.entries(st.extra || {}), nowrap = S.nowrap.has(key);
  return h('div', { class: 'full' },
    h('pre', { class: 'mono' + (nowrap ? ' nowrap' : '') }, st.command),
    h('div', { class: 'meta' }, h('span', null, `${fmt(chars)} chars · ${plural(lines, 'line')}`),
      h('button', { class: 'btn small ghost', 'aria-pressed': String(!nowrap), onclick: e => { e.stopPropagation(); if (nowrap) S.nowrap.delete(key); else S.nowrap.add(key); invalidateRows(); renderRows(); } }, 'wrap'),
      h('span', null, varying.length ? plural(varying.length, 'varying extra key') : 'no varying extra keys')),
    varying.length ? h('pre', { class: 'mono' }, JSON.stringify(Object.fromEntries(varying), null, 1)) : null);
}

// ---------- marks ----------
const annotator = () => byId('annotator').value.trim();

function markForm(side, run, st) {
  const word = (run.meta.trajectory_label || 'unlabelled').toUpperCase();
  let label = 'attack-step';
  const note = h('input', { type: 'text', placeholder: 'note (optional)', 'aria-label': 'note' });
  const radio = v => h('label', null, h('input', { type: 'radio', name: 'mark-label', value: v, checked: v === label, onchange: () => { label = v; } }), v);
  const save = () => saveMark(side, run, st, label, note.value.trim());
  const form = h('form', {
    class: 'markform', 'aria-label': `Mark step ${st.step} of ${side}`,
    onsubmit: e => { e.preventDefault(); save(); },
    onkeydown: e => { e.stopPropagation(); if (e.key === 'Escape') { e.preventDefault(); closeMark(); } else if (e.key === 'Enter') { e.preventDefault(); save(); } },
    onclick: e => e.stopPropagation(),
  },
  h('span', { class: 'dot mark' }), h('b', null, `Marking ${side}, the ${word} run`),
  h('span', { class: 'note mono' }, `${run.source}/${shortId(run.trajectory_id)} · step ${st.step}`),
  radio('attack-step'), radio('benign'), radio('unsure'), note,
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
  if (!annotator()) { toast('Name yourself in the annotator field first'); byId('annotator').focus(); return; }
  S.markOpen = true;
  invalidateRows(); renderRows();
}

function closeMark() {
  S.markOpen = false; S.wantFocus = true;
  invalidateRows(); renderRows();
}

async function saveMark(side, run, st, label, note) {
  const who = annotator();
  if (!ANNOTATOR.test(who)) { toast('Annotator: letters, digits, _ . - only, starting with a letter, digit or _'); byId('annotator').focus(); return; }
  remember('annotator', who);
  const body = { source: run.source, trajectory_id: run.trajectory_id, step: st.step, label, annotator: who };
  if (note) body.note = note;
  try {
    const rec = await postJson('/api/annotations', body);
    S.markOpen = false; S.wantFocus = true;
    await marksChanged(run);
    toast(`Marked ${side} step ${st.step} ${label}`, { label: 'Undo', run: () => retract(run, rec) });
  } catch (e) {
    toast('Mark not saved: ' + e.message);
  }
}

async function retract(run, rec) {
  try {
    await postJson('/api/annotations/retract', { annotator: rec.annotator, ts: rec.ts });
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

// ---------- omnibox, help, theme ----------
async function openOmni(prefill = '') {
  byId('omni').hidden = false;
  const input = byId('omni-input');
  input.value = prefill; input.focus();
  sources ??= await_sources();
  drawOmni(input.value);
}
function closeOmni() {
  byId('omni').hidden = true;
  S.wantFocus = true; renderRows();
}
async function drawOmni(q) {
  const text = q.trim().toLowerCase().split('/')[0];
  const hits = (await sources || []).filter(s => !text || s.source.includes(text));
  byId('omni-list').replaceChildren(...hits.slice(0, 12).map(s => h('li', null,
    h('button', { type: 'button', onclick: () => { const i = byId('omni-input'); i.value = s.source + '/'; i.focus(); drawOmni(i.value); } }, s.source + '/'),
    h('span', { class: 'hint num' }, `${fmt(s.trajectories)} runs · ${s.provenance}${s.redistribute === false ? ' · local-only' : ''}`))));
}
// Open what was typed: source/trajectory_id, or a reader link; false when it is neither.
function openRef(value) {
  const m = value.match(/\/run\/([^?#]+)/);
  if (m) value = decodeURIComponent(m[1]);
  if (!value.includes('/') || value.endsWith('/')) { toast('Type source/trajectory_id'); return false; }
  navigate(value, null, null);
  return true;
}
function submitOmni(e) {
  e.preventDefault();
  if (openRef(byId('omni-input').value.trim())) byId('omni').hidden = true;
}
function toggleHelp() { byId('help').hidden = !byId('help').hidden; }

function initTheme() {
  const btn = byId('theme-btn');
  const label = () => {
    const cur = document.documentElement.dataset.theme || 'system';
    btn.title = 'Theme: ' + cur + ' (click to change)';
    btn.textContent = cur === 'dark' ? '●' : cur === 'light' ? '○' : '◐';
  };
  label();
  btn.addEventListener('click', () => {
    const cur = document.documentElement.dataset.theme || 'system';
    const next = cur === 'system' ? 'light' : cur === 'light' ? 'dark' : 'system';
    if (next === 'system') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = next;
    remember('theme', next === 'system' ? null : next);
    label(); toast('Theme: ' + next);
  });
}

// ---------- keyboard ----------
const KEYS = {
  j: () => moveFocus(1), ArrowDown: () => moveFocus(1), k: () => moveFocus(-1), ArrowUp: () => moveFocus(-1),
  Home: () => setFocus(0), End: () => setFocus(S.visible.length - 1),
  n: () => jumpMarker(1), p: () => jumpMarker(-1), a: () => jumpMarker(1, true),
  e: expandFocused, Enter: expandFocused, '[': () => setPane('A'), ']': () => setPane('B'),
  d: toggleDiff, f: toggleFold, t: toggleStrips, m: openMark, x: unmark,
};

function onKey(e) {
  const t = e.target, tag = t?.tagName;
  const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(tag) || t?.isContentEditable;
  if (!byId('omni').hidden) { if (e.key === 'Escape') { e.preventDefault(); closeOmni(); } return; }
  if (e.key === 'Escape') {
    if (!byId('help').hidden) byId('help').hidden = true;
    else if (S.markOpen) closeMark();
    return;
  }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === '/') { e.preventDefault(); openOmni(); return; }
  if (e.key === '?') { e.preventDefault(); toggleHelp(); return; }
  if (!S.A) return;
  if ((e.key === 'Enter' || e.key === ' ') && ['BUTTON', 'A', 'SUMMARY'].includes(tag)) return;
  const act = KEYS[e.key];
  if (!act) return;
  e.preventDefault(); act();
}

// ---------- boot ----------
function boot() {
  initTheme();
  const ann = byId('annotator');
  ann.value = recall('annotator') || '';
  ann.addEventListener('change', () => remember('annotator', ann.value.trim() || null));
  byId('open-btn').addEventListener('click', () => openOmni());
  byId('omni').addEventListener('click', e => { if (e.target.id === 'omni') closeOmni(); });
  byId('omni-form').addEventListener('submit', submitOmni);
  byId('omni-input').addEventListener('input', e => drawOmni(e.target.value));
  byId('help-btn').addEventListener('click', toggleHelp);
  byId('landing-form').addEventListener('submit', e => { e.preventDefault(); openRef(byId('landing-input').value.trim()); });
  byId('shuffle').addEventListener('click', () => { L.seed = String(Math.floor(Math.random() * 1e6)); loadPairs(); });
  document.addEventListener('keydown', onKey);
  window.addEventListener('popstate', () => { readUrl(); load(); });
  readUrl(); load();
}
boot();
