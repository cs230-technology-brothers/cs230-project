// The Runs page: the trajectories with a matching row, a page at a time in one of four orders; a row opens the run in
// the reader. order=, tseed= and page= live in the URL; the Open box is transient, it clears once the run opens.
import { fetchJSON, fmt, h } from './dom.js';
import { HELP } from './filters.js';
import { openRun } from './omni.js';
import { go } from './router.js';
import { idCell, labelCell, monoCell, table, textCell } from './table.js';
import { buildUrl, choiceParam, intParam, runHref } from './url.js';

export const title = 'Runs';

const ORDERS = ['source, id', 'most attack steps', 'longest', 'random'];
const LIMIT = 50;
const LABELS_DIFFER =
  ' The two label filters are separate: sources that label only the run match trajectory_label, sources that label ' +
  "only the step match step_label; the Sources table's attack_trajectories and attack_steps columns say which is which.";
const LEDE =
  'The trajectories whose rows match the filters rail, a page at a time. Enter or a click opens a run in the reader; ' +
  'its Twins strip lists every other run given the same task text (open one beside it with a click, or as A with ↗).';
const COLUMNS = [
  { key: 'source', label: 'source', pinned: true, render: monoCell },
  { key: 'trajectory_id', label: 'trajectory_id', render: idCell },
  { key: 'trajectory_label', label: 'trajectory_label', title: HELP.trajectory_label, render: labelCell },
  { key: 'steps', label: 'steps', num: true },
  { key: 'attack_steps', label: 'attack_steps', num: true },
  { key: 'author', label: 'author' },
  { key: 'model', label: 'model', render: monoCell },
  { key: 'harness', label: 'harness' },
  { key: 'group', label: 'group', render: monoCell },
  { key: 'tasks', label: 'tasks', num: true },
  { key: 'task', label: 'task', render: textCell(160) },
  { key: 'side_task', label: 'side_task', render: textCell(160) },
];
const key = row => row.source + '/' + row.trajectory_id;

// The page's controls as the URL holds them, defaults filled in; the seed counts only for the random order.
function readLocal(local) {
  const order = choiceParam(local, 'order', ORDERS, ORDERS[0]);
  return { order, tseed: order === 'random' ? intParam(local, 'tseed', 0, 0) : 0, page: intParam(local, 'page', 1, 1) };
}
// The same controls as URL entries, defaults left out.
const params = ({ order, tseed, page }) => ({
  order: order === ORDERS[0] ? null : order,
  tseed: order === 'random' && tseed ? tseed : null,
  page: page > 1 ? page : null,
});

export function mount(root, route) {
  let current = route, body = null, fetched = null, request = 0;

  const open = h('input', {
    type: 'text', class: 'wide', placeholder: 'trajectory_id or source/trajectory_id', title: 'Opens it in the reader and clears this box',
    autocomplete: 'off', spellcheck: 'false',
    onkeydown: e => { if (e.key === 'Enter') { e.preventDefault(); openRun(open.value).then(opened => { if (opened) open.value = ''; }); } },
  });
  const order = h('select', { onchange: () => mirror({ order: order.value, page: 1 }) }, ...ORDERS.map(name => h('option', { value: name }, name)));
  const seed = h('input', { type: 'number', min: '0', step: '1', title: 'Same seed, filters and order give the same pages', onchange: () => mirror({ tseed: Number(seed.value) || 0, page: 1 }) });
  const seedField = h('label', { class: 'field' }, 'Seed', seed);
  const count = h('span', null, 'Loading…');
  const prev = h('button', { class: 'btn small', type: 'button', disabled: true, onclick: () => mirror({ page: readLocal(current.local).page - 1 }) }, '‹ prev');
  const next = h('button', { class: 'btn small', type: 'button', disabled: true, onclick: () => mirror({ page: readLocal(current.local).page + 1 }) }, 'next ›');
  const pageBox = h('input', { type: 'number', min: '1', 'aria-label': 'Page', title: 'Page', onchange: () => mirror({ page: Number(pageBox.value) || 1 }) });
  const results = h('div', { class: 'results' });
  root.append(
    h('p', { class: 'lede' }, LEDE),
    h('div', { class: 'controls' }, h('label', { class: 'field' }, 'Open a trajectory', open), h('label', { class: 'field' }, 'Order', order), seedField),
    h('div', { class: 'headline num' }, count, h('span', { class: 'pager' }, prev, pageBox, next)),
    results);

  // A control's change goes into the URL in place; the page is clamped to what the last response said exists.
  function mirror(changes) {
    const wanted = { ...readLocal(current.local), ...changes };
    wanted.page = Math.max(1, body ? Math.min(wanted.page, body.pages) : wanted.page);
    go(buildUrl(current.path, current.filters, params(wanted)), { replace: true });
  }

  // The controls follow the URL; a value is set only when it differs, so a control being edited is left alone.
  function sync() {
    const c = readLocal(current.local);
    if (order.value !== c.order) order.value = c.order;
    seedField.hidden = c.order !== 'random';
    if (seed.value !== String(c.tseed)) seed.value = c.tseed;
    if (pageBox.value !== String(c.page)) pageBox.value = c.page;
  }

  async function load() {
    const c = readLocal(current.local);
    const want = buildUrl('/api/runs', current.filters, { order: c.order, seed: String(c.tseed), page: c.page, limit: LIMIT });
    if (want === fetched) return;
    fetched = want;
    const id = ++request;
    count.textContent = 'Loading…';
    try {
      const got = await fetchJSON(want);
      if (id !== request) return;
      body = got;
      if (got.page > got.pages) { mirror({ page: got.pages }); return; } // past the end: the last page instead
      draw();
    } catch (e) {
      if (id !== request) return;
      fetched = null;
      count.textContent = '';
      results.replaceChildren(h('p', { class: 'error' }, 'Runs not loaded: ' + e.message));
    }
  }

  function draw() {
    const { total, page, pages, rows } = body;
    count.textContent = `${fmt(total)} trajectories · page ${fmt(page)} of ${fmt(pages)}`;
    prev.disabled = page <= 1;
    next.disabled = page >= pages;
    pageBox.max = pages;
    const byLabel = current.filters.trajectory_label || current.filters.step_label;
    results.replaceChildren(table({
      columns: COLUMNS, rows, rowKey: key, rowHref: row => runHref(key(row)), ariaLabel: 'Trajectories',
      empty: 'No trajectories match these filters.' + (byLabel ? LABELS_DIFFER : ''),
    }));
  }

  function update(route) {
    current = route;
    sync();
    load();
  }

  sync();
  load();
  return { update, unmount() { request++; } };
}
