// The Lab's shared parts: the sub-nav over its seven screens, the screen loop (fetch the screen's JSON for the URL,
// draw it, refetch on a theme change since the server themes the charts), empty states that name the `just` command
// which fills them, Vega-Lite charts drawn with the vendored scripts, and the small builders the screens share. The
// Lab only reads: every command is shown as text to run in a terminal, never run from here, and no text from the
// data becomes a link or markup.
import { fetchJSON, h, loadScript, svg } from './dom.js';
import { go } from './router.js';
import { mode, onTheme } from './theme.js';
import { buildUrl } from './url.js';

export const SCREENS = [
  ['lab', 'Board', '/lab'],
  ['lab-splits', 'Splits', '/lab/splits'],
  ['lab-inputs', 'Inputs', '/lab/inputs'],
  ['lab-shortcuts', 'Shortcuts', '/lab/shortcuts'],
  ['lab-pairs', 'Pairs', '/lab/pairs'],
  ['lab-compare', 'Compare', '/lab/compare'],
  ['lab-errors', 'Errors', '/lab/errors'],
];
// IIFE builds that define window.vega, window.vegaLite and window.vegaEmbed, loaded in that order (vendor/VENDOR.md).
const VENDOR = ['/static/vendor/vega-6.4.0.min.js', '/static/vendor/vega-lite-6.4.1.min.js', '/static/vendor/vega-embed-7.3.0.min.js'];
const EMBED = { actions: false, renderer: 'svg' };
const loadVega = () => VENDOR.reduce((done, src) => done.then(() => loadScript(src)), Promise.resolve());

// The hatch an exploratory mark is filled with: charts.HATCH names it, and the score lane uses it for unscored steps.
function ensureHatch() {
  if (document.getElementById('lab-hatch')) return;
  const pattern = svg('pattern', { id: 'lab-hatch', width: 5, height: 5, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
    svg('line', { x1: 0, y1: 0, x2: 0, y2: 5, stroke: 'var(--muted)', 'stroke-width': 1.5 }));
  document.body.append(svg('svg', { width: 0, height: 0, 'aria-hidden': 'true', style: 'position:absolute' }, svg('defs', null, pattern)));
}

export function subnav(current) {
  return h('nav', { class: 'lab-nav', 'aria-label': 'Lab screens' },
    ...SCREENS.map(([page, label, path]) => h('a', { href: path, 'aria-current': page === current ? 'page' : null }, label)),
    h('span', { class: 'note' }, 'read-only: the command line writes, the Lab reads'));
}

// An empty state: what is not there yet and the command, as text, that writes it.
export function empty(missing) {
  if (!missing) return null;
  return h('div', { class: 'empty' }, h('p', null, missing.note), h('p', null, 'Run ', command(missing.command), ' in a terminal, then reload this page.'));
}

export const command = text => h('code', { class: 'cmdline' }, text);

// A chart's box; the view is embedded once the vendored scripts are in, and finalized when the screen redraws.
export function chart(kit, spec, label) {
  const box = h('div', { class: 'chart', role: 'img', 'aria-label': label });
  if (!spec) return box;
  const id = kit.drawn;
  loadVega()
    .then(() => window.vegaEmbed(box, spec, { ...EMBED, tooltip: { theme: mode() } }))
    .then(result => { if (id === kit.drawn) kit.views.push(result); else result.finalize(); })
    .catch(e => box.replaceChildren(h('p', { class: 'error' }, 'Chart not drawn: ' + e.message)));
  return box;
}

export const pane = (title, ...kids) => h('section', { class: 'pane' }, h('h2', null, ...[title].flat()), ...kids);
export const tile = (label, big, sub, tone) => h('div', { class: 'tile ' + (tone || 'info') }, h('span', { class: 'lbl' }, label), h('span', { class: 'big num' }, big), sub ? h('span', { class: 'lbl' }, sub) : null);
export const chip = (text, tone, title) => h('span', { class: 'chip-tag ' + (tone || ''), title }, text);
export const num = (value, digits = 3) => (value == null ? 'n/a' : Number(value).toFixed(digits));
export const interval = cell => (cell && cell.value != null ? `${num(cell.value)}${cell.lo != null ? ` [${num(cell.lo)}, ${num(cell.hi)}]` : ''}` : 'n/a');
export const pct = value => (value == null ? 'n/a' : (100 * value).toFixed(1) + '%');
// The names of a recipe's positive and negative class: deny and allow for the monitor, ai and human for authorship.
export const classes = recipe => (recipe?.settings?.label?.column === 'author' ? ['ai', 'human'] : ['deny', 'allow']);
export const STATUS_TONE = { pass: 'ok', fail: 'fail', provisional: 'warn', open: 'mark', 'no evidence': 'dim' };
export const status = value => chip(value, STATUS_TONE[value] || 'dim');

// A plain table: columns [{label, cls?, cell(row) -> Node|string}], optional onPick(row) for clickable rows.
export function grid(columns, rows, { onPick, selected, empty: none, label } = {}) {
  if (!rows.length) return h('p', { class: 'note' }, none || 'Nothing to list.');
  return h('div', { class: 'tbl lab-tbl' }, h('table', { 'aria-label': label },
    h('thead', null, h('tr', null, ...columns.map(c => h('th', { scope: 'col', class: c.cls }, c.label)))),
    h('tbody', null, ...rows.map(row => h('tr', {
      class: selected && selected(row) ? 'selected' : null,
      tabindex: onPick ? '0' : null,
      onclick: onPick ? e => { if (!(e.target instanceof Element && e.target.closest('a'))) onPick(row); } : null,
      onkeydown: onPick ? e => { if (e.key === 'Enter') { e.preventDefault(); onPick(row); } } : null,
    }, ...columns.map(c => h('td', { class: c.cls }, c.cell(row))))))));
}

// A select over options [[value, label]] that writes its choice into the URL under `key`.
export function picker(label, key, options, value, route) {
  const select = h('select', { onchange: () => setParams(route, { [key]: select.value || null }) },
    ...options.map(([v, text]) => h('option', { value: v, selected: v === value }, text)));
  return h('label', { class: 'field' }, label, select);
}

// The screen's own parameters changed in place, without a history entry; null drops one.
export function setParams(route, changes, { push = false } = {}) {
  const local = Object.fromEntries(route.params);
  for (const [key, value] of Object.entries(changes)) {
    if (value == null || value === '') delete local[key]; else local[key] = String(value);
  }
  go(buildUrl(route.path, {}, local), { replace: !push });
}

// The screen loop: urls(route, mode) names the JSON to fetch ({name: url}, a null url is skipped), draw(bodies,
// route, kit) returns the content. Responses are reused while their URL is unchanged; a late answer is dropped.
export function screen(root, route, current, { urls, draw }) {
  ensureHatch();
  const content = h('div', { class: 'lab-content' }, h('p', { class: 'note' }, 'Loading…'));
  root.append(subnav(current), content);
  const kit = { views: [], drawn: 0 };
  let cache = new Map(), request = 0, shown = route;
  const finalize = () => { for (const view of kit.views) view.finalize(); kit.views = []; kit.drawn++; };

  async function load(r) {
    shown = r;
    const id = ++request, wanted = urls(r, mode());
    content.classList.add('busy');
    try {
      const entries = await Promise.all(Object.entries(wanted).map(async ([name, url]) => {
        if (!url) return [name, null];
        if (!cache.has(url)) cache.set(url, fetchJSON(url));
        try { return [name, await cache.get(url)]; } catch (e) { cache.delete(url); throw e; }
      }));
      if (id !== request) return;
      cache = new Map([...cache].filter(([url]) => Object.values(wanted).includes(url)));
      finalize();
      content.replaceChildren(...[draw(Object.fromEntries(entries), r, kit)].flat(Infinity).filter(Boolean));
    } catch (e) {
      if (id !== request) return;
      content.replaceChildren(h('p', { class: 'error' }, 'Not loaded: ' + e.message));
    } finally {
      if (id === request) content.classList.remove('busy');
    }
  }

  const offTheme = onTheme(() => { cache.clear(); load(shown); });
  load(route);
  return { update: load, unmount() { request++; offTheme(); finalize(); } };
}

