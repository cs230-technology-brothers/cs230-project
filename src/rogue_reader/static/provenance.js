// The Provenance page: which model, harness or author wrote the matching commands, set against the sources they come
// from, and how a source's runs differ by class, as the four Vega-Lite charts the API builds from rogue_reader.charts,
// drawn here with the vendored Vega scripts in the page's theme. Every mark carries `target`, the filters a click on it
// lists on the Runs page. The controls (by, families, within, classes) live in the URL beside the filters.
import { fetchJSON, fmt, h, loadScript, plural } from './dom.js';
import { go } from './router.js';
import { mode, onTheme } from './theme.js';
import { buildUrl, choiceParam, textParam } from './url.js';

export const title = 'Provenance';

const DIMENSIONS = ['model', 'harness', 'author'];
// IIFE builds that define window.vega, window.vegaLite and window.vegaEmbed, loaded in that order (vendor/VENDOR.md).
const VENDOR = ['/static/vendor/vega-6.4.0.min.js', '/static/vendor/vega-lite-6.4.1.min.js', '/static/vendor/vega-embed-7.3.0.min.js'];
const EMBED = { actions: false, renderer: 'svg' };
const ROWS_HELP = 'The charts count the commands that match the rail filters, and a trajectory counts when any of its commands match; unlike the Runs listing, which counts whole trajectories, a step_label or extra filter shortens steps per trajectory here.';
const FAMILIES_HELP = 'View only: lower case, no @provider or org/ prefix, 4.6 as 4-6, no -YYYYMMDD date; a family is named after its shortest spelling without @provider. The tables keep the raw spellings, and the within-source chart always shows them.';
const WITHIN_HELP = 'Sources with two or more model and harness pairs among the matching rows, most pairs first';
const CLASSES_HELP = 'Sources that label whole runs (trajectory_label) among the matching rows: those with attack and benign runs first, then most trajectories';
const CLASSES = ['attack', 'benign', 'unlabelled']; // rogue_reader.charts.LABELS

const loadVega = () => VENDOR.reduce((done, src) => done.then(() => loadScript(src)), Promise.resolve());

// Families are on unless the URL says families=false: the raw spellings make a staircase of near-duplicate rows.
function readLocal(params) {
  return {
    by: choiceParam(params, 'by', DIMENSIONS, 'model'), families: params.get('families') !== 'false',
    within: textParam(params, 'within'), classes: textParam(params, 'classes'),
  };
}

// The controls as URL entries, defaults left out; the API's defaults are the same, so the query serves it too.
const params = local => ({
  by: local.by === 'model' ? null : local.by, families: local.families ? null : 'false', within: local.within || null, classes: local.classes || null,
});
// A source's trajectories per class, for the class chart's picker.
const classCounts = s => CLASSES.filter(label => s[label]).map(label => `${fmt(s[label])} ${label}`).join(' · ');

// One chart block's moving parts: `key` is the URL of the response drawn, `request` drops stale responses, `result` the
// embedded view, `open` whether its explainer box is unfolded, `offered` the source list the within picker was built from.
function block(label) {
  return {
    key: null, request: 0, result: null, open: false, offered: null,
    heading: h('h2'), note: h('p', { class: 'note' }), extra: h('div'),
    chart: h('div', { class: 'chart', 'aria-label': label }, h('p', { class: 'note' }, 'Loading charts…')),
  };
}

export function mount(root, route) {
  let current = route, local = readLocal(route.local);
  const mirror = next => go(buildUrl(current.path, current.filters, params(next)), { replace: true });
  const spread = block('Heatmap: share of each model value\'s trajectories per source');
  const labels = block('Stacked bars: labels per source and model');
  const within = block('Dot and interval per model and harness of one source');
  const classes = block('Dot and interval per class of one source, and bars of how its runs end');

  const radios = DIMENSIONS.map(name => h('input', { type: 'radio', name: 'by', value: name, checked: name === local.by, onchange: () => mirror({ ...local, by: name }) }));
  const families = h('input', { type: 'checkbox', checked: local.families, onchange: () => mirror({ ...local, families: families.checked }) });
  const picker = h('select', { title: WITHIN_HELP, onchange: () => mirror({ ...local, within: picker.value }) });
  const pickerField = h('label', { class: 'field' }, 'Source', picker);
  const classPicker = h('select', { title: CLASSES_HELP, onchange: () => mirror({ ...local, classes: classPicker.value }) });
  const classField = h('label', { class: 'field' }, 'Source', classPicker);
  labels.heading.textContent = 'Where the labels come from';
  within.heading.textContent = 'Models and harnesses within one source';
  classes.heading.textContent = 'Length and endings by class';
  root.append(
    h('p', { class: 'lede' }, 'Which model, harness or author wrote the commands that match the filters, set against the source they come from, and whether a source\'s attack and benign runs differ in length or in how they end. Click a mark to list its trajectories under the same filters.'),
    h('div', { class: 'controls' },
      h('div', { class: 'field', title: ROWS_HELP }, h('span', null, 'Rows'),
        h('div', { class: 'radios', role: 'radiogroup', 'aria-label': 'Rows' }, ...radios.map((radio, i) => h('label', null, radio, DIMENSIONS[i])))),
      h('label', { class: 'field check', title: FAMILIES_HELP }, families, 'Group model spellings into families')),
    h('section', { class: 'chart-block' }, spread.heading, spread.note, spread.chart, spread.extra),
    h('section', { class: 'chart-block' }, labels.heading, labels.note, labels.chart, labels.extra),
    h('section', { class: 'chart-block' }, within.heading, h('div', { class: 'controls' }, pickerField), within.note, within.chart, within.extra),
    h('section', { class: 'chart-block' }, classes.heading, h('div', { class: 'controls' }, classField), classes.note, classes.chart, classes.extra));

  // A click on a mark lists what it stands for: its filters over the current ones, on the Runs page. The voronoi paths
  // that pick a row of the within chart wrap their datum once more.
  function onMark(ev, item) {
    const d = item && item.datum;
    const t = d && (d.target ?? (d.datum && d.datum.target));
    if (t) go(buildUrl('/runs', { ...current.filters, ...JSON.parse(t) }, {}));
  }

  function sync(next) {
    radios.forEach((radio, i) => { radio.checked = DIMENSIONS[i] === next.by; });
    families.checked = next.families;
    if (next.within && picker.value !== next.within && [...picker.options].some(o => o.value === next.within)) picker.value = next.within;
    if (next.classes && classPicker.value !== next.classes && [...classPicker.options].some(o => o.value === next.classes)) classPicker.value = next.classes;
  }

  // A collapsible explainer under a chart that stays open or closed across redraws.
  function box(b, summary, body) {
    const d = h('details', { class: 'box', open: b.open, ontoggle: () => { b.open = d.open; } }, h('summary', null, summary), body);
    return d;
  }

  function merged(rows) {
    if (!rows.length) return h('p', { class: 'note' }, 'none merge');
    return h('table', { class: 'kv' },
      h('thead', null, h('tr', null, h('th', { scope: 'col' }, 'spelling'), h('th', { scope: 'col' }, 'family'))),
      h('tbody', null, ...rows.map(row => h('tr', null, h('td', null, h('code', { class: 'mono' }, row.spelling)), h('td', null, h('code', { class: 'mono' }, row.family))))));
  }

  // Draw a spec in the block in place of the view drawn before; a null spec leaves the API's note there instead. The
  // old chart stays, dimmed, until the scripts and the new view are ready.
  async function draw(b, id, spec, standIn) {
    const failure = await loadVega().then(() => null, e => e);
    let node, result = null;
    if (failure) node = h('p', { class: 'error' }, 'Charts need the vendored Vega scripts: ' + failure.message);
    else if (!spec) node = h('p', { class: 'info' }, standIn);
    else {
      node = h('div');
      result = await window.vegaEmbed(node, spec, { ...EMBED, tooltip: { theme: mode() } });
    }
    if (id !== b.request) { result?.finalize(); return; }
    b.result?.finalize();
    b.result = result;
    b.chart.replaceChildren(node);
    result?.view.addEventListener('click', onMark);
  }

  async function load(b, url, render) {
    if (b.key === url) return;
    b.key = url;
    const id = ++b.request;
    b.chart.classList.add('busy');
    try {
      const body = await fetchJSON(url);
      if (id !== b.request) return;
      await render(body, id);
    } catch (e) {
      if (id !== b.request) return;
      b.key = null;
      b.chart.replaceChildren(h('p', { class: 'error' }, e.message));
    } finally {
      if (id === b.request) b.chart.classList.remove('busy');
    }
  }

  async function renderSpread(body, id) {
    spread.heading.textContent = `Where each ${local.by} comes from`;
    spread.chart.setAttribute('aria-label', `Heatmap: share of each ${local.by} value's trajectories per source`);
    spread.note.textContent = body.spec ? body.note : '';
    spread.extra.replaceChildren(...(local.families ? [box(spread, 'Spellings merged into families', merged(body.families))] : []));
    await draw(spread, id, body.spec, body.note);
  }

  async function renderLabels(body, id) {
    labels.note.textContent = body.spec ? body.note : '';
    const kinds = body.kinds.map(k => h('li', null, h('code', { class: 'mono' }, k.source), ': ', k.label_kind ?? 'no attack label declared'));
    labels.extra.replaceChildren(...(kinds.length ? [box(labels, 'What attack means in these sources', h('ul', { class: 'kinds' }, ...kinds))] : []));
    await draw(labels, id, body.spec, body.note);
  }

  async function renderWithin(body, id) {
    const offered = JSON.stringify(body.sources);
    if (offered !== within.offered) {
      within.offered = offered;
      picker.replaceChildren(...body.sources.map(s => h('option', { value: s.source }, `${s.source} (${plural(s.pairs, 'pair')})`)));
    }
    pickerField.hidden = !body.sources.length;
    if (body.within != null) picker.value = body.within;
    within.chart.setAttribute('aria-label', `Dot and interval per model and harness of ${body.within ?? 'one source'}`);
    within.note.textContent = body.spec ? body.note : '';
    if (local.within && body.within !== local.within) mirror({ ...local, within: body.within || '' });
    await draw(within, id, body.spec, body.note);
  }

  async function renderClasses(body, id) {
    const offered = JSON.stringify(body.sources);
    if (offered !== classes.offered) {
      classes.offered = offered;
      classPicker.replaceChildren(...body.sources.map(s => h('option', { value: s.source }, `${s.source} (${classCounts(s)})`)));
    }
    classField.hidden = !body.sources.length;
    if (body.within != null) classPicker.value = body.within;
    classes.chart.setAttribute('aria-label', `Dot and interval per class of ${body.within ?? 'one source'}, and bars of how its runs end`);
    classes.note.textContent = body.spec ? body.note : '';
    if (local.classes && body.within !== local.classes) mirror({ ...local, classes: body.within || '' });
    await draw(classes, id, body.spec, body.note);
  }

  function refresh() {
    const { filters } = current, { families } = params(local), theme = mode();
    load(spread, buildUrl('/api/charts/spread', filters, { by: local.by, families, mode: theme }), renderSpread);
    load(labels, buildUrl('/api/charts/labels', filters, { families, mode: theme }), renderLabels);
    load(within, buildUrl('/api/charts/within', filters, { within: local.within || null, mode: theme }), renderWithin);
    load(classes, buildUrl('/api/charts/classes', filters, { within: local.classes || null, mode: theme }), renderClasses);
  }

  loadVega().catch(() => {}); // start the scripts beside the first fetches; draw() reports a failure
  const offTheme = onTheme(refresh);
  refresh();
  return {
    update(r) {
      current = r;
      const next = readLocal(r.local);
      sync(next);
      local = next;
      refresh();
    },
    unmount() {
      offTheme();
      for (const b of [spread, labels, within, classes]) { b.request++; b.result?.finalize(); b.result = null; }
    },
  };
}
