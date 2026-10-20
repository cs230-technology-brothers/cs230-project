// The Commands page: search the command, task or side-task text under the shared filters, or draw a seeded sample of
// it, and open any hit in the reader at that step; the predictive words box lists the words of the matching rows that
// lean toward one side of a contrast. The controls (pattern, in, regex, match_case, seed, limit, and words and contrast
// for the box) live in the URL beside the filters and are mirrored in place as they change, so a link reproduces them.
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
const CONTRASTS = ['step', 'before', 'run']; // rogue_reader.data.CONTRASTS
// Per contrast: its attack side, its other side, and the other side's tag on a word leaning toward it. Unlabelled rows
// are never called benign.
const SIDES = {
  step: ['attack steps', 'other rows of their sources, benign or unlabelled', 'other'],
  before: ['first attack steps', 'steps of their runs before them', 'before'],
  run: ['rows of attack runs', 'rows of benign runs of the same sources', 'benign'],
};
const CONTRAST_TITLES = {
  step: 'Rows labelled step_label attack against every other matching row of the sources that have one',
  before: 'The first attack-labelled step of each run against the matching steps of that run before it',
  run: 'Rows of runs labelled trajectory_label attack against rows of runs labelled benign, in sources that have both; unlabelled runs are left out',
};
const WORDS_HELP = 'After Gardner et al. (2021): for each word in at least 20 of the compared rows, p = the share of the rows holding it on the attack side and z = (p − p0) / √(p0 (1 − p0) / n) against the base rate p0; a word leans when |z| passes the two-sided Bonferroni threshold at α = 0.01 over the words tested. A word is a letter, then letters, digits, _ . or -, counted once per row.';
const WORD_CHAR = 'A-Za-z0-9_.-'; // what a word holds after its first letter (rogue_reader.data.TOKEN)

function readLocal(params) {
  return {
    pattern: textParam(params, 'pattern'),
    in: choiceParam(params, 'in', SEARCHABLE, 'command'),
    regex: flagParam(params, 'regex'),
    match_case: flagParam(params, 'match_case'),
    seed: intParam(params, 'seed', 0),
    limit: intParam(params, 'limit', LIMIT, ...LIMIT_RANGE),
    words: flagParam(params, 'words'),
    contrast: choiceParam(params, 'contrast', CONTRASTS, 'step'),
  };
}

// The controls as URL entries, defaults left out; the API's defaults are the same, so the query serves it too. The
// search alone is what both the rows and the words read; the sample adds seed and limit, the page the words box.
const searchParams = local => ({ pattern: local.pattern, in: local.in === 'command' ? null : local.in, regex: local.regex, match_case: local.match_case });
const sampleParams = local => ({ ...searchParams(local), seed: local.seed || null, limit: local.limit === LIMIT ? null : local.limit });
const params = local => ({ ...sampleParams(local), words: local.words, contrast: local.contrast === 'step' ? null : local.contrast });

const escapeRe = text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// The pattern as a JavaScript regular expression that marks the matches in the shown text: the text itself for a
// substring search; null when JavaScript does not read the regular expression (it and RE2 differ in a few
// constructs), so those hits show plain.
function matcher(local) {
  if (!local.pattern) return null;
  try { return new RegExp(local.regex ? local.pattern : escapeRe(local.pattern), local.match_case ? 'g' : 'gi'); } catch { return null; }
}

// The rows holding exactly this word, as a regular expression matched with case: a word runs from the first letter of
// a stretch of word characters to its end, so it follows the stretch's start and any digits, _ . or - before it.
const wordPattern = word => `(?:^|[^${WORD_CHAR}])[0-9_.-]*${escapeRe(word)}(?:[^${WORD_CHAR}]|$)`;
const share = value => (value == null ? '' : (100 * value).toFixed(value < 0.001 && value > 0 ? 2 : 1) + '%');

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
  let wordsFetched = null, wordsRequest = 0;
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
  const contrasts = CONTRASTS.map(name => h('input', { type: 'radio', name: 'contrast', value: name, checked: name === local.contrast, onchange: () => mirror({ ...local, contrast: name }) }));
  const wordsBody = h('div', { class: 'words-body' });
  // Open or closed, the box is in the URL; the toggle a sync() causes finds the URL already agreeing.
  const wordsBox = h('details', { class: 'box words', open: local.words, ontoggle: () => { if (wordsBox.open !== local.words) mirror({ ...local, words: wordsBox.open }); } },
    h('summary', { title: WORDS_HELP }, 'Predictive words: which words of the matching rows lean toward attack'),
    h('div', { class: 'field' }, h('span', null, 'Contrast'),
      h('div', { class: 'radios', role: 'radiogroup', 'aria-label': 'Contrast' }, ...contrasts.map((radio, i) => h('label', { title: CONTRAST_TITLES[CONTRASTS[i]] }, radio, CONTRASTS[i])))),
    wordsBody);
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
    wordsBox, headline, results);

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
    wordsBox.open = next.words;
    contrasts.forEach((radio, i) => { radio.checked = CONTRASTS[i] === next.contrast; });
  }

  async function load() {
    const url = buildUrl('/api/commands', current.filters, sampleParams(local));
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
    const csv = h('a', { class: 'btn small csv', href: buildUrl('/api/commands.csv', current.filters, sampleParams(local)), download: true }, 'Download these rows as CSV');
    results.replaceChildren(by, csv, table({
      columns: columns(local), rows: body.rows, ariaLabel: 'Matching commands',
      rowKey: row => `${row.source}/${row.trajectory_id}/${row.step}`,
      rowHref: row => runHref(`${row.source}/${row.trajectory_id}`, { step: row.step }),
    }));
  }

  // The words box reads the same search under the filters, only while it is open.
  async function loadWords() {
    if (!local.words) return;
    const url = buildUrl('/api/words', current.filters, { ...searchParams(local), contrast: local.contrast === 'step' ? null : local.contrast });
    if (url === wordsFetched) return;
    wordsFetched = url;
    const id = ++wordsRequest;
    if (!wordsBody.children.length) wordsBody.append(h('p', { class: 'note' }, 'Counting words…'));
    wordsBody.classList.add('busy');
    try {
      const body = await fetchJSON(url);
      if (id !== wordsRequest) return;
      renderWords(body);
    } catch (e) {
      if (id !== wordsRequest) return;
      wordsFetched = null;
      wordsBody.replaceChildren(h('p', { class: 'error' }, e.message));
    } finally {
      if (id === wordsRequest) wordsBody.classList.remove('busy');
    }
  }

  // The counts behind the test, then the words toward each side, highest |z| first; a word searches for itself.
  function renderWords(body) {
    const [attackSide, otherSide, otherTag] = SIDES[body.contrast];
    if (!body.attack || !body.other) {
      wordsBody.replaceChildren(h('p', { class: 'info' }, `No ${body.attack ? otherSide : attackSide} among the matching rows, so the ${body.contrast} contrast has nothing to compare.`));
      return;
    }
    const lean = value => (value === 'attack' ? labelCell('attack')
      : value === 'other' ? h('span', { class: 'tag' + (body.contrast === 'run' ? ' benign' : '') }, h('span', { class: 'dot' }), otherTag) : '');
    const cols = [
      { key: 'word', pinned: true, render: word => h('code', { class: 'mono ell', title: word }, word), title: 'Enter or a click searches the matching rows for exactly this word' },
      { key: 'n', num: true, title: 'compared rows holding the word' },
      { key: 'attack', label: 'attack side', num: true, title: `of those rows, ${attackSide}` },
      { key: 'p', label: 'p(attack | word)', num: true, render: share, title: 'the attack side\'s share of the rows holding the word' },
      { key: 'z', num: true, render: z => z.toFixed(1), title: 'z = (p − p0) / √(p0 (1 − p0) / n)' },
      { key: 'lean', label: 'leans', render: lean, title: 'past the two-sided Bonferroni threshold on |z|' },
    ];
    const pick = row => mirror({ ...local, pattern: wordPattern(row.word), regex: true, match_case: true });
    const list = (label, rows, empty) => h('div', null, h('h3', null, label), table({ columns: cols, rows, rowKey: row => row.word, onPick: pick, ariaLabel: label, empty }));
    const passed = body.threshold == null ? ''
      : `; past |z| ${body.threshold.toFixed(2)} (two-sided, Bonferroni α ${body.alpha}), ${fmt(body.leaning.attack)} lean toward attack and ${fmt(body.leaning.other)} toward ${otherTag}`;
    wordsBody.replaceChildren(
      h('p', { class: 'note num' }, `${fmt(body.attack)} ${attackSide} against ${fmt(body.other)} ${otherSide}, in ${plural(body.sides.length, 'source')}: base rate p0 ${share(body.base_rate)}. ${plural(body.tested, 'word')} in at least ${body.min_rows} of these rows tested${passed}.`),
      h('p', { class: 'note num' }, `Per source, attack side · other side: ${body.sides.map(s => `${s.source} ${fmt(s.attack)} · ${fmt(s.other)}`).join('; ')}. Pooled over sources with different base rates, a word only one source uses leans toward that source's rate: pick one source in the rail to compare within it.`),
      h('div', { class: 'word-lists' },
        list('Leaning attack', body.toward_attack, 'No word leans toward attack.'),
        list(`Leaning ${otherTag}`, body.toward_other, `No word leans toward ${otherTag}.`)));
  }

  load();
  loadWords();
  return {
    update(r) {
      current = r;
      const next = readLocal(r.local);
      sync(next);
      local = next;
      load();
      loadWords();
    },
    unmount() { request++; wordsRequest++; clearTimeout(pending); },
  };
}
