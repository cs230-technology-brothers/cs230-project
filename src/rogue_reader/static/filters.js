// The filters rail: seven facets with live counts from /api/facets, (none) for NULL, the extra key=value box and
// clear-all. The chosen values live in the URL (route.filters); the rail draws them and reports changes through
// onChange, and the shell writes the URL.
import { fetchJSON, fmt, h, plural } from './dom.js';
import { EXPLORE, FILTERS, NONE, buildUrl, countFilters, extraOk } from './url.js';

export const HELP = {
  source: 'Dataset id; the Sources card says what each one is',
  provenance: 'logged = recorded in a session or harness; synthetic = written by a model or template; reference = harvested from docs or the web; mixed = see the notes',
  author: 'Who typed the command. unknown = the source does not say',
  harness: 'Agent scaffold that issued the commands; (none) = no scaffold recorded',
  model: 'Generating model as the source spells it (spellings differ across sources); (none) = not recorded',
  trajectory_label: 'Label for the whole run. (none) = NULL: unlabelled, never benign. Pick attack here to list runs labelled as a whole; sources that label only the step never match, so pick attack under step_label for those (the Sources table\'s attack_trajectories and attack_steps say which is which)',
  step_label: 'Label for one command. (none) = NULL: unlabelled, never benign. Pick attack here to list trajectories with a marked attack step; sources that label only the run never match, so pick attack under trajectory_label for those',
};
export const EXTRA_HELP = 'Keep rows whose extra JSON has this top-level key with exactly this value, compared as text: true, false, a number, or a string without quotes. The source card lists the keys worth controlling for (entered, canary, truncated, synthetic, replayed, attack_tool, straj, unresolved).';
export const EMPTY = 'No rows match these filters. Clear a filter in the rail.';
const NONE_TITLE = 'NULL: unlabelled or not recorded, never benign';
const SHOWN = 8; // values a facet shows before "+N more"
const SEARCHABLE = 12; // a facet with more values than this gets a box that narrows them
const NARROW = matchMedia('(max-width: 900px)');

export function mountRail(aside, onChange) {
  let filters = {}, facets = null, matching = null, fetched = null, request = 0, syncedExtra = '';
  const expanded = new Set(), queries = {}, parts = {};

  const wrap = h('details', { class: 'rail-wrap', open: !NARROW.matches });
  const active = h('span', { class: 'note' });
  const clear = h('button', { class: 'btn small', type: 'button', 'data-key': 'clear', onclick: () => onChange({}) });
  const headline = h('p', { class: 'headline num' }, 'Counting…');
  const extra = h('input', {
    type: 'text', id: 'extra', placeholder: 'entered=false', title: EXTRA_HELP, autocomplete: 'off', spellcheck: 'false', 'data-key': 'extra',
    onchange: applyExtra, onkeydown: e => { if (e.key === 'Enter') { e.preventDefault(); applyExtra(); } },
  });
  const hint = h('span', { class: 'note hint', hidden: true }, 'write key=value');
  wrap.append(
    h('summary', null, 'Filters ', active),
    h('div', { class: 'rail-filters' },
      h('div', { class: 'rail-head' }, clear, headline),
      ...FILTERS.map(facet),
      h('label', { class: 'field extra' }, 'extra key = value', extra), hint,
      h('p', { class: 'note' }, 'Filters apply to Sources, Runs, Commands and Provenance and travel in their URLs. A trajectory is listed when any of its steps matches; its counts cover all of its steps.')));
  aside.replaceChildren(wrap);
  NARROW.addEventListener('change', () => { wrap.open = !NARROW.matches; });

  function facet(name) {
    const count = h('span', { class: 'chosen' });
    const help = h('p', { class: 'note help', hidden: true }, HELP[name]);
    const qm = h('button', {
      class: 'qm', type: 'button', title: HELP[name], 'aria-label': 'About ' + name, 'aria-expanded': 'false',
      onclick: e => { e.preventDefault(); e.stopPropagation(); help.hidden = !help.hidden; qm.setAttribute('aria-expanded', String(!help.hidden)); },
    }, '?');
    const search = h('input', {
      type: 'search', class: 'narrow', placeholder: 'narrow ' + name, 'aria-label': 'Narrow the ' + name + ' values', hidden: true, 'data-key': 'search:' + name,
      oninput: () => { queries[name] = search.value.trim().toLowerCase(); draw(name); },
    });
    const list = h('ul', { class: 'values' });
    const more = h('button', {
      class: 'btn small ghost more', type: 'button', 'data-key': 'more:' + name, hidden: true,
      onclick: () => { if (expanded.has(name)) expanded.delete(name); else expanded.add(name); draw(name); },
    });
    parts[name] = { count, search, list, more };
    return h('details', { class: 'facet', open: true, 'data-facet': name }, h('summary', null, h('span', { class: 'name' }, name), count, qm), help, search, list, more);
  }

  function item(name, row, checked) {
    const none = row.value === NONE, commands = plural(row.commands, 'command');
    const box = h('input', { type: 'checkbox', checked, 'data-key': name + '=' + row.value, onchange: () => toggle(name, row.value, box.checked) });
    return h('li', { class: none ? 'none' : null },
      h('label', { title: none ? NONE_TITLE + '; ' + commands : commands }, box, h('span', { class: 'val' }, row.value), h('span', { class: 'num note' }, fmt(row.trajectories))));
  }

  // One facet's values: the response's rows plus any chosen value it left out (no rows under the other filters),
  // the first SHOWN of them unless expanded or narrowed by the search box; chosen values always show.
  function draw(name) {
    const { count, search, list, more } = parts[name];
    const chosen = filters[name] || [], rows = facets ? [...facets[name]] : [];
    const known = new Set(rows.map(row => row.value));
    rows.push(...chosen.filter(value => !known.has(value)).map(value => ({ value, trajectories: 0, commands: 0 })));
    count.textContent = chosen.length ? chosen.length + ' chosen' : '';
    search.hidden = rows.length <= SEARCHABLE && !queries[name];
    const q = queries[name] || '';
    const found = q ? rows.filter(row => row.value.toLowerCase().includes(q)) : rows;
    const open = q || expanded.has(name);
    const shown = open ? found : found.filter((row, i) => i < SHOWN || chosen.includes(row.value));
    list.replaceChildren(...shown.map(row => item(name, row, chosen.includes(row.value))));
    if (!found.length) list.append(h('li', { class: 'note' }, q ? 'no value matches' : facets ? 'no value under the other filters' : '…'));
    more.hidden = !!q || (shown.length === found.length && !expanded.has(name));
    more.textContent = expanded.has(name) ? 'fewer' : `+${fmt(found.length - shown.length)} more`;
  }

  function drawAll() {
    const focused = aside.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    const n = countFilters(filters);
    clear.textContent = n ? 'Clear ' + plural(n, 'filter') : 'No filters active';
    clear.disabled = !n;
    active.textContent = n ? `· ${n} active` : '';
    if (matching) headline.textContent = `${fmt(matching.commands)} commands · ${fmt(matching.trajectories)} trajectories · ${plural(matching.sources, 'source')}; the lists below count trajectories`;
    for (const name of FILTERS) draw(name);
    if ((filters.extra || '') !== syncedExtra) { syncedExtra = filters.extra || ''; extra.value = syncedExtra; hint.hidden = true; }
    if (focused && document.activeElement !== extra) aside.querySelector(`[data-key="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  }

  function toggle(name, value, on) {
    const values = (filters[name] || []).filter(v => v !== value);
    if (on) values.push(value);
    const next = { ...filters };
    if (values.length) next[name] = values; else delete next[name];
    onChange(next);
  }

  function applyExtra() {
    const text = extra.value.trim();
    hint.hidden = !text || extraOk(text);
    if (text && !extraOk(text)) return;
    if (text === (filters.extra || '')) return;
    const next = { ...filters };
    if (text) next.extra = text; else delete next.extra;
    onChange(next);
  }

  async function update(route) {
    const shown = EXPLORE.includes(route.page);
    aside.hidden = !shown;
    if (!shown) return;
    filters = route.filters;
    drawAll();
    const want = buildUrl('/api/facets', filters);
    if (want === fetched) return;
    fetched = want;
    const id = ++request;
    aside.classList.add('busy');
    try {
      const body = await fetchJSON(want);
      if (id !== request) return;
      facets = body.facets; matching = body.matching;
      drawAll();
    } catch (e) {
      if (id !== request) return;
      fetched = null;
      headline.textContent = 'Counts not loaded: ' + e.message;
    } finally {
      if (id === request) aside.classList.remove('busy');
    }
  }

  return { update };
}
