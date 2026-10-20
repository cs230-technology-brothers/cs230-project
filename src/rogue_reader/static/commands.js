// The Commands page: search the command, task or side-task text under the shared filters, or draw a seeded sample of
// it, and open any hit in the reader at that step. The controls (pattern, in, regex, match_case, seed, limit) live in
// the URL beside the filters and are mirrored in place as they change, so a link reproduces the search.
import { fetchJSON, fmt, h, plural } from './dom.js';
import { HELP } from './filters.js';
import { go } from './router.js';
import { idCell, labelCell, monoCell, oneLine, table, textCell } from './table.js';
import { buildUrl, choiceParam, flagParam, intParam, runHref, textParam } from './url.js';

export const title = 'Commands';

const SEARCHABLE = ['command', 'task', 'side_task'];
const LIMIT = 50; // rows by default; the API caps a search at 500
const LIMIT_RANGE = [5, 500];
const SHOWN = 200; // characters of the searched column on one line; the title holds all of it
const LEAD = 40; // characters kept before the first match when the line is cut to reach it
const DEBOUNCE_MS = 300;
const REGEX_HELP = 'RE2 syntax; ^ and $ anchor the whole text, not a line';
const SEED_HELP = 'The same seed, filters and pattern give the same rows';
const ROWS_HELP = 'Rows shown, 5 to 500: a capped search is a repeatable sample under its seed';
const LEDE = 'Search the command, task or side-task text under the filters, or draw a seeded sample; a hit opens the run at that step. Enter in the search box jumps to the first hit.';

function readLocal(params) {
  return {
    pattern: textParam(params, 'pattern'),
    in: choiceParam(params, 'in', SEARCHABLE, 'command'),
    regex: flagParam(params, 'regex'),
    match_case: flagParam(params, 'match_case'),
    seed: intParam(params, 'seed', 0),
    limit: intParam(params, 'limit', LIMIT, ...LIMIT_RANGE),
  };
}

// The controls as URL entries, defaults left out; the API's defaults are the same, so the query serves it too.
function params(local) {
  return {
    pattern: local.pattern,
    in: local.in === 'command' ? null : local.in,
    regex: local.regex,
    match_case: local.match_case,
    seed: local.seed || null,
    limit: local.limit === LIMIT ? null : local.limit,
  };
}

// The pattern as a JavaScript regular expression that marks the matches in the shown text: the text itself for a
// substring search; null when JavaScript does not read the regular expression (it and RE2 differ in a few
// constructs), so those hits show plain.
function matcher(local) {
  if (!local.pattern) return null;
  const source = local.regex ? local.pattern : local.pattern.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  try { return new RegExp(source, local.match_case ? 'g' : 'gi'); } catch { return null; }
}

// The searched column on one line, '⏎' where it broke, SHOWN characters of it with every match marked: from the start,
// or from a little before the first match when that would be cut away. The title holds all of it.
function hitCell(local) {
  const re = matcher(local);
  return value => {
    if (value == null || value === '') return '';
    const full = String(value);
    const line = oneLine(full);
    const first = re ? line.search(re) : -1;
    const start = first > SHOWN - LEAD ? Math.max(0, first - LEAD) : 0;
    let text = line.slice(start, start + SHOWN);
    const parts = [start ? '…' : ''];
    let last = 0;
    if (re) {
      for (const m of text.matchAll(re)) {
        if (!m[0]) continue;
        parts.push(text.slice(last, m.index), h('mark', null, m[0]));
        last = m.index + m[0].length;
      }
    }
    parts.push(text.slice(last), start + SHOWN < line.length ? '…' : '');
    return h('span', { class: local.in === 'command' ? 'mono' : null, title: full }, ...parts);
  };
}

const monoText = max => value => { const node = textCell(max)(value); if (node) node.classList.add('mono'); return node; };
const extraCell = value => textCell(120)(value && Object.keys(value).length ? JSON.stringify(value) : null);
// The hit columns after the searched one, which goes first and pinned.
const COLUMNS = [
  { key: 'command', render: monoText(120) },
  { key: 'source', render: monoCell },
  { key: 'trajectory_id', render: idCell },
  { key: 'step', num: true },
  { key: 'step_label', render: labelCell, title: HELP.step_label },
  { key: 'trajectory_label', render: labelCell, title: HELP.trajectory_label },
  { key: 'author' },
  { key: 'model', render: monoCell },
  { key: 'harness' },
  { key: 'task', render: textCell(120) },
  { key: 'side_task', render: textCell(120) },
  { key: 'exit_code', num: true },
  { key: 'extra', render: extraCell },
];

function columns(local) {
  const first = { key: local.in, pinned: true, cls: 'hit', render: hitCell(local), title: 'The searched column; Enter or a click opens the run at this step' };
  return [first, ...COLUMNS.filter(c => c.key !== local.in)];
}

// The integer in a number box, kept within its range and written back; the current value when the box holds none.
function clamp(input, lo, hi, fallback) {
  const n = Math.round(input.valueAsNumber);
  const value = Number.isNaN(n) ? fallback : Math.min(hi, Math.max(lo, n));
  input.value = String(value);
  return value;
}

export function mount(root, route) {
  let current = route, local = readLocal(route.local), fetched = null, request = 0, pending = null, byOpen = false, wantHits = false;
  const mirror = next => go(buildUrl(current.path, current.filters, params(next)), { replace: true });
  const focusHits = () => results.querySelector('tr[tabindex="0"]')?.focus();

  const search = h('input', {
    type: 'search', value: local.pattern, placeholder: 'curl | sh  (empty: a random sample)', autocomplete: 'off', spellcheck: 'false',
    oninput: () => { clearTimeout(pending); pending = setTimeout(applySearch, DEBOUNCE_MS); },
    // Enter applies the text at once and moves to the first hit: now, or once a changed search has rendered.
    onkeydown: e => {
      if (e.key !== 'Enter') return;
      e.preventDefault();
      clearTimeout(pending);
      const before = request;
      applySearch();
      if (request === before) focusHits(); else wantHits = true;
    },
  });
  const radios = SEARCHABLE.map(name => h('input', { type: 'radio', name: 'in', value: name, checked: name === local.in, onchange: () => mirror({ ...local, in: name }) }));
  const regex = h('input', { type: 'checkbox', checked: local.regex, onchange: () => mirror({ ...local, regex: regex.checked }) });
  const matchCase = h('input', { type: 'checkbox', checked: local.match_case, onchange: () => mirror({ ...local, match_case: matchCase.checked }) });
  const seed = h('input', { type: 'number', min: 0, step: 1, value: local.seed, title: SEED_HELP, onchange: () => mirror({ ...local, seed: clamp(seed, 0, Infinity, local.seed) }) });
  const limit = h('input', { type: 'number', min: LIMIT_RANGE[0], max: LIMIT_RANGE[1], step: 5, value: local.limit, title: ROWS_HELP, onchange: () => mirror({ ...local, limit: clamp(limit, ...LIMIT_RANGE, local.limit) }) });
  const headline = h('p', { class: 'headline num' });
  const results = h('div', { class: 'results' });
  root.append(
    h('p', { class: 'lede' }, LEDE),
    h('div', { class: 'controls' },
      h('label', { class: 'field search' }, 'Search', search),
      h('div', { class: 'field' }, h('span', null, 'in'),
        h('div', { class: 'radios', role: 'radiogroup', 'aria-label': 'Search in' }, ...radios.map((radio, i) => h('label', null, radio, SEARCHABLE[i]))))),
    h('div', { class: 'controls' },
      h('label', { class: 'field check', title: REGEX_HELP }, regex, 'Regular expression'),
      h('label', { class: 'field check' }, matchCase, 'Match case'),
      h('label', { class: 'field' }, 'Seed', seed),
      h('label', { class: 'field' }, 'Rows', limit)),
    headline, results);

  function applySearch() {
    pending = null;
    if (search.value !== local.pattern) mirror({ ...local, pattern: search.value });
  }

  // The URL's values into the controls, leaving alone the one being typed in.
  function sync(next) {
    if (document.activeElement !== search && search.value !== next.pattern) search.value = next.pattern;
    radios.forEach((radio, i) => { radio.checked = SEARCHABLE[i] === next.in; });
    regex.checked = next.regex;
    matchCase.checked = next.match_case;
    if (document.activeElement !== seed && seed.value !== String(next.seed)) seed.value = String(next.seed);
    if (document.activeElement !== limit && limit.value !== String(next.limit)) limit.value = String(next.limit);
  }

  async function load() {
    const url = buildUrl('/api/commands', current.filters, params(local));
    if (url === fetched) return;
    fetched = url;
    const id = ++request;
    headline.textContent = 'Searching…';
    results.classList.add('busy');
    try {
      const body = await fetchJSON(url);
      if (id !== request) return;
      render(body);
      if (wantHits) focusHits();
    } catch (e) {
      if (id !== request) return;
      fetched = null;
      headline.textContent = '';
      results.replaceChildren(h('p', { class: 'error' }, e.message));
    } finally {
      if (id === request) { results.classList.remove('busy'); wantHits = false; }
    }
  }

  function render(body) {
    if (!body.total) {
      headline.textContent = '';
      results.replaceChildren(h('p', { class: 'info' }, local.pattern
        ? `No ${local.in} contains ${JSON.stringify(local.pattern)} under the current filters.`
        : 'No rows match the current filters.'));
      return;
    }
    headline.textContent = `${fmt(body.total)} matching rows, showing ${fmt(body.shown)} in seeded random order (seed ${body.seed}, at most ${LIMIT_RANGE[1]}) · Enter or click opens the run at that step`;
    const by = h('details', { class: 'box', open: byOpen, ontoggle: () => { byOpen = by.open; } },
      h('summary', null, `By source (${plural(body.by_source.length, 'source')})`),
      h('ul', { class: 'by-source num' }, ...body.by_source.map(row => h('li', null, h('code', { class: 'mono' }, row.source), h('span', null, fmt(row.n))))));
    const csv = h('a', { class: 'btn small csv', href: buildUrl('/api/commands.csv', current.filters, params(local)), download: true }, 'Download these rows as CSV');
    results.replaceChildren(by, csv, table({
      columns: columns(local), rows: body.rows, ariaLabel: 'Matching commands',
      rowKey: row => `${row.source}/${row.trajectory_id}/${row.step}`,
      rowHref: row => runHref(`${row.source}/${row.trajectory_id}`, { step: row.step }),
    }));
  }

  load();
  return {
    update(r) {
      current = r;
      const next = readLocal(r.local);
      sync(next);
      local = next;
      load();
    },
    unmount() { request++; clearTimeout(pending); },
  };
}
