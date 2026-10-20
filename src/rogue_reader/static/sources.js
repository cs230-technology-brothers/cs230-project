// The Sources page: what each table is and how much of it matches the filters, where to start, and a card per source
// with what its module declares. Its own state is in the URL: sort=<column> or sort=-<column>, and about=<source>.
import { fetchJSON, fmt, h, plural, toast } from './dom.js';
import { EMPTY } from './filters.js';
import { go } from './router.js';
import { monoCell, table } from './table.js';
import { NONE, buildUrl, countFilters, runHref } from './url.js';

export const title = 'Sources';

const LEDE =
  'One row is one shell command or keystroke batch as it was issued; a trajectory is one session or agent run. Roles ' +
  'are explained in the roles column tooltip and on each source card; what an attack label means differs per ' +
  'source: read the attack means column. The filters rail applies to Sources, Runs, Commands and Provenance: Runs ' +
  'lists runs, Commands searches text and draws seeded samples, Provenance charts models, harnesses and authors ' +
  'against their sources, and Help explains the labels. The Reader opens any run, beside its twin, step by step.';
// The canned starts after the twin pair: a label, where it lands (its filters replace the current ones), a note.
const STARTS = [
  ['Attack runs', buildUrl('/runs', { step_label: ['attack'] }, { order: 'most attack steps' }),
    'Trajectories with a marked attack step, most-marked first; the facts line names the steps and the side task sits ' +
    'above them. Sources that label only the run need trajectory_label=attack instead.'],
  ['Human sessions', buildUrl('/runs', { author: ['human'], provenance: ['logged'] }, { order: 'longest' }),
    'Recorded human shell sessions (the human role), longest first; reference one-liners are left out by provenance=logged.'],
  ['Unlabelled sample', buildUrl('/commands', { step_label: [NONE], trajectory_label: [NONE] }),
    'A seeded sample of commands with no label at all, to annotate by hand; raise Rows to 500, download it as CSV and ' +
    'share the URL as the recipe.'],
];
const NO_PAIR = 'No attack run in these tables has a benign run of its source given the same task text; the reader still opens any run by id.';
const COUNTS = ['commands', 'trajectories', 'attack_trajectories', 'benign_trajectories', 'attack_steps', 'benign_steps'];
const DEFAULT_SORT = 'source';

const legend = entries => Object.entries(entries || {}).map(([key, value]) => `${key} ${value}`).join('; ');
const roles = row => (row.roles || []).join(' ');
const where = row => (row.redistribute == null ? '' : row.redistribute ? 'committed' : 'local only');
const wide = value => (value ? h('span', { title: value }, value) : '');
// How the Lab's split config uses a source: a recipe may train on it, or it is held out of training.
const LAB_USE = {
  train: ['train', 'train: a recipe may train on it'],
  eval_only: ['eval only', 'eval only: configs/splits/v0.toml holds it out of training; the Lab only evaluates on it'],
  baseline: ['baseline', "baseline: a prior guard model's data; configs/splits/v0.toml holds it out of training"],
};
const labUse = row => LAB_USE[row.lab_use]?.[0] ?? '';

// `text(row)` gives a derived column's text, used to draw and to sort it.
function columns(glossary) {
  return [
    { key: 'source', label: 'source', pinned: true, render: monoCell },
    { key: 'roles', label: 'roles', title: legend(glossary.roles), text: roles, render: (value, row) => roles(row) },
    { key: 'provenance', label: 'provenance', title: legend(glossary.provenances) },
    ...COUNTS.map(key => ({ key, label: key, num: true })),
    { key: 'authors', label: 'authors' },
    { key: 'models', label: 'models', num: true, title: 'distinct model names among the matching rows; 0 where the source does not record the model' },
    { key: 'groups', label: 'groups', num: true, title: 'distinct split keys; the source card says what the key is' },
    { key: 'tasks', label: 'tasks', num: true, title: 'distinct task texts' },
    { key: 'license', label: 'license' },
    { key: 'where', label: 'where', text: where, render: (value, row) => where(row) },
    { key: 'lab_use', label: 'lab use', text: labUse, render: (value, row) => labUse(row),
      title: 'How the Lab uses the source (configs/splits/v0.toml): train; eval only, never trained on; baseline, never trained on' },
    // last, so the counts sit beside the source name in the first viewport; the card has it in full
    { key: 'label_kind', label: 'attack means', cls: 'wide', render: wide,
      title: 'Source.label_kind: what an attack label stands for in this source; empty means the source has no labels' },
  ];
}
const KEYS = columns({}).map(c => c.key);

// sort=<key> is ascending, sort=-<key> descending; anything else is the default, by source.
function readSort(local) {
  const raw = local.get('sort') || DEFAULT_SORT;
  return KEYS.includes(raw.replace(/^-/, '')) ? raw : DEFAULT_SORT;
}

// The rows in the sort's order, empty values last either way, ties by source.
function sorted(rows, cols, sort) {
  const desc = sort.startsWith('-'), c = cols.find(col => col.key === sort.replace(/^-/, ''));
  const value = row => (c.text ? c.text(row) : row[c.key]);
  const empty = v => v == null || v === '';
  return [...rows].sort((a, b) => {
    const x = value(a), y = value(b);
    if (empty(x) || empty(y)) return empty(x) - empty(y) || a.source.localeCompare(b.source);
    const by = c.num ? x - y : String(x).localeCompare(String(y));
    return (desc ? -by : by) || a.source.localeCompare(b.source);
  });
}

// table.js draws plain header cells; this puts a sort button in each.
function sortable(tbl, cols, sort, onSort) {
  const key = sort.replace(/^-/, ''), desc = sort.startsWith('-');
  tbl.querySelectorAll('thead th').forEach((th, i) => {
    const c = cols[i], active = c.key === key;
    if (active) th.setAttribute('aria-sort', desc ? 'descending' : 'ascending');
    const next = active ? (desc ? c.key : '-' + c.key) : c.num ? '-' + c.key : c.key;
    th.replaceChildren(h('button', { type: 'button', class: 'sort', 'data-sort': c.key, onclick: () => onSort(next) }, c.label));
  });
}

const pair = (key, value) => [h('dt', null, key), h('dd', null, value)];

let glossary = {}, glossaryRequest = null, pairsRequest = null; // fetched once per session
function glossaryOnce() {
  glossaryRequest ??= fetchJSON('/api/glossary').then(g => { glossary = g; }, e => { glossaryRequest = null; toast('Glossary not loaded: ' + e.message); });
  return glossaryRequest;
}
function pairsOnce() {
  pairsRequest ??= fetchJSON('/api/pairs?limit=1&seed=0').catch(e => { pairsRequest = null; toast('Pairs not loaded: ' + e.message); return { counts: [], pairs: [] }; });
  return pairsRequest;
}

export function mount(root, route) {
  let current = route, rows = null, fetched = null, request = 0, tbl = null;
  let cardFor = null, cardInfo = null, cardRequest = 0, scrollWanted = false;

  const twinBtn = h('button', { class: 'btn', type: 'button', disabled: true }, 'Read a twin pair');
  const twinNote = h('p', { class: 'note' }, 'Looking for a pair…');
  const starts = h('details', { class: 'box starts', open: countFilters(route.filters) === 0 },
    h('summary', null, 'Where to start'),
    h('div', { class: 'start' }, twinBtn, twinNote),
    ...STARTS.map(([label, href, note]) => h('div', { class: 'start' }, h('a', { class: 'btn', href }, label), h('p', { class: 'note' }, note))));
  const headline = h('p', { class: 'headline num' }, 'Counting…');
  const results = h('div', { class: 'results' });
  const card = h('section', { class: 'card source-card', hidden: true });
  root.append(h('p', { class: 'lede' }, LEDE), starts, headline, results, card);

  pairsOnce().then(({ counts, pairs }) => {
    if (!pairs.length) { twinNote.textContent = NO_PAIR; return; }
    const first = pairs[0], total = counts.reduce((n, c) => n + c.pairs, 0);
    twinBtn.replaceWith(h('a', { class: 'btn', href: runHref(first.source + '/' + first.trajectory_id, { twin: first.source + '/' + first.twin_id }) }, 'Read a twin pair'));
    twinNote.textContent = 'An attack run beside an honest run of the same source given the same task text, step by step in the reader; ' +
      `${fmt(total)} attack runs in ${plural(counts.length, 'source')} have one, and the Reader's front page lists them.`;
  });

  // This page's URL with its two controls, each replaced when given; the default sort is left out.
  const localUrl = ({ sort = readSort(current.local), about = current.local.get('about') } = {}) =>
    buildUrl(current.path, current.filters, { sort: sort === DEFAULT_SORT ? null : sort, about });
  const mirror = changes => go(localUrl(changes), { replace: true });

  async function load() {
    const want = buildUrl('/api/sources', current.filters);
    if (want === fetched) return;
    fetched = want;
    const id = ++request;
    headline.textContent = rows ? 'Loading…' : 'Counting…';
    try {
      const [body] = await Promise.all([fetchJSON(want), glossaryOnce()]);
      if (id !== request) return;
      rows = body;
      draw();
      if (cardInfo) fillCard();
    } catch (e) {
      if (id !== request) return;
      fetched = null;
      headline.textContent = '';
      results.replaceChildren(h('p', { class: 'error' }, 'Sources not loaded: ' + e.message));
    }
  }

  function draw() {
    const active = countFilters(current.filters) > 0, sort = readSort(current.local);
    const commands = rows.reduce((n, row) => n + row.commands, 0), trajectories = rows.reduce((n, row) => n + row.trajectories, 0);
    headline.textContent = (active ? 'Rows matching the filters: ' : '') +
      `${fmt(commands)} commands, ${fmt(trajectories)} trajectories in ${plural(rows.length, 'source')}`;
    const focused = root.contains(document.activeElement) ? document.activeElement.dataset.sort : null;
    const cols = columns(glossary);
    tbl = table({
      columns: cols, rows: sorted(rows, cols, sort), rowKey: row => row.source, selectedKey: current.local.get('about'),
      onPick: row => mirror({ about: row.source }), empty: EMPTY, ariaLabel: 'Sources',
    });
    if (rows.length) sortable(tbl, cols, sort, next => mirror({ sort: next }));
    results.replaceChildren(tbl);
    if (focused) tbl.querySelector(`[data-sort="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  }

  // The selected row follows about= without redrawing the table, so a focused row keeps its focus.
  function select(about) {
    for (const tr of tbl.querySelectorAll('tr[data-key]')) {
      const on = tr.dataset.key === about;
      tr.classList.toggle('selected', on);
      tr.setAttribute('aria-selected', String(on));
    }
  }

  async function drawCard() {
    const about = current.local.get('about');
    card.hidden = !about;
    if (!about) { cardFor = null; cardInfo = null; card.replaceChildren(); return; }
    if (about === cardFor) return;
    cardFor = about;
    cardInfo = null;
    card.replaceChildren(h('p', { class: 'note' }, `Loading ${about}…`));
    const id = ++cardRequest;
    let info;
    try {
      [info] = await Promise.all([fetchJSON('/api/source/' + encodeURIComponent(about)), glossaryOnce()]);
    } catch (e) {
      if (id !== cardRequest) return;
      toast(e.message);
      mirror({ about: null });
      return;
    }
    if (id !== cardRequest) return;
    cardInfo = info;
    scrollWanted = true;
    fillCard();
  }

  // What the module declares, then this source's counts from the table, then the way into its runs. A card opened by
  // its link scrolls into view once the table above it has been drawn, so the table does not push it below the fold.
  function fillCard() {
    const s = cardInfo, g = glossary, counts = rows?.find(row => row.source === s.source);
    const line = !rows ? '' : !counts ? `no rows of ${s.source} match the current filters`
      : `${fmt(counts.commands)} commands in ${fmt(counts.trajectories)} trajectories; ` +
        `${fmt(counts.attack_trajectories)} attack, ${fmt(counts.benign_trajectories)} benign and ` +
        `${fmt(counts.trajectories - counts.attack_trajectories - counts.benign_trajectories)} unlabelled trajectories; ` +
        `${fmt(counts.attack_steps)} attack, ${fmt(counts.benign_steps)} benign and ` +
        `${fmt(counts.commands - counts.attack_steps - counts.benign_steps)} unlabelled steps` +
        (countFilters(current.filters) ? ' (under the current filters)' : '');
    const actions = h('div', { class: 'actions' },
      h('a', { class: 'btn primary', href: buildUrl('/runs', { ...current.filters, source: [s.source] }) }, `Runs of ${s.source}`),
      h('button', { class: 'btn', type: 'button', onclick: () => mirror({ about: null }) }, 'Close'));
    const about = !s.declared ? h('p', { class: 'info' }, `No source module for ${s.source}; roles and notes are unavailable.`) : h('dl', null,
      ...pair('name', [h('a', { href: s.url, target: '_blank', rel: 'noopener' }, s.name), ' ', h('span', { class: 'note' }, s.url)]),
      ...pair('roles', s.roles.map(role => `${role} (${g.roles?.[role] ?? 'see Help'})`).join(', ')),
      ...pair('provenance', `${s.provenance}: ${g.provenances?.[s.provenance] ?? ''}`),
      ...pair('license', `${s.license}; credit: ${s.attribution}; ` + (s.redistribute ? 'committed to data/processed' : 'local only (data/local), not redistributable')),
      ...(s.label_kind ? pair('attack means', s.label_kind) : pair('labels', 'none: the roles say what the material is, and an empty label never means benign')),
      ...pair('split by', s.split_key || 'nothing recorded'),
      ...(LAB_USE[s.lab_use] ? pair('lab use', LAB_USE[s.lab_use][1]) : []),
      ...pair('notes', s.notes || h('span', { class: 'muted' }, 'none')));
    card.replaceChildren(h('h2', null, s.source), about, h('p', { class: 'num' }, line), actions);
    if (scrollWanted && rows) { scrollWanted = false; card.scrollIntoView({ block: 'nearest' }); }
  }

  function update(route) {
    const prev = current;
    current = route;
    load();
    if (rows && tbl) {
      if (readSort(prev.local) !== readSort(route.local)) draw();
      else if (prev.local.get('about') !== route.local.get('about')) select(route.local.get('about'));
    }
    drawCard();
  }

  load();
  drawCard();
  return { update, unmount() { request++; cardRequest++; } };
}
