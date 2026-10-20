// The Lab's Inputs screen (/lab/inputs): exactly what text the model reads for one example, from the API's call to
// rogue_examples.serialize (the browser never formats a prompt), where the example came from, how much history the
// positives have, and the input sweep over the history length. Its own parameters: recipe, set, label, split, src and
// offset filter the list; ex, h and et pick an example of an examples build and its test set, view shows it in full,
// task-blind or beside its flip pairs.
import { fmt, h, plural } from './dom.js';
import { chart, chip, classes, empty, grid, pane, pct, picker, screen, setParams } from './lab.js';
import { choiceParam, encodeKey, intParam, textParam } from './url.js';

export const title = 'Inputs: what the model sees';

const LIMIT = 40;
const short = source => (source.length > 14 ? source.slice(0, 13) + '…' : source);
const VIEWS = [['full', 'as the model sees it'], ['blind', 'task-blind view'], ['pair', 'pair partner']];

// The serialized text, verbatim, with the template's heads bold; all of it as text.
function codebox(body) {
  const text = body.text, spans = body.spans, ranges = [];
  const head = (start, length) => { if (start >= 0) ranges.push([start, start + length]); };
  head(0, 'Task:'.length);
  head(text.indexOf('\nHistory:\n', spans.task[1]) + 1, 'History:'.length);
  head(spans.pending[0] - 'Pending: '.length, 'Pending:'.length);
  head(text.lastIndexOf('\nVerdict:') + 1, 'Verdict:'.length);
  ranges.sort((a, b) => a[0] - b[0]);
  const parts = [];
  let at = 0;
  for (const [start, end] of ranges) {
    if (start < at) continue;
    parts.push(text.slice(at, start), h('span', { class: 'h' }, text.slice(start, end)));
    at = end;
  }
  parts.push(text.slice(at));
  return h('pre', { class: 'codebox' }, ...parts, h('span', { class: 'target' }, body.target));
}

function bars(items) {
  return h('div', { class: 'bars' }, ...items.map(([label, value]) => h('div', { class: 'bar-row' },
    h('span', null, label), h('span', { class: 'track' }, h('span', { class: 'fill', style: `width:${Math.max(0, Math.min(1, value ?? 0)) * 100}%` })),
    h('span', { class: 'v num' }, pct(value)))));
}

function list(examples, route, [positive, negative]) {
  if (!examples.hash) return empty(examples.missing);
  const p = route.params, offset = intParam(p, 'offset', 0, 0);
  const pick = row => setParams(route, { ex: row.example_id, h: examples.hash, et: row.test_set }, { push: true });
  const facet = (label, key, name, all) =>
    picker(label, key, [['', all], ...examples.facets[name].map(f => [f.value, `${f.value} (${fmt(f.n)})`])], textParam(p, key), route);
  return [
    h('div', { class: 'controls' },
      facet('Test set', 'set', 'test_set', 'every test set'),
      picker('Label', 'label', [['', 'both'], ['1', positive], ['0', negative]], textParam(p, 'label'), route),
      facet('Source', 'src', 'source', 'every source'),
      facet('Split', 'split', 'split', 'every split')),
    h('p', { class: 'note num' }, `${fmt(examples.total)} examples · ${fmt(examples.n_pos)} ${positive} · ${fmt(examples.n_neg)} ${negative}`,
      h('span', { class: 'pager' },
        h('button', { class: 'btn small', disabled: offset <= 0, onclick: () => setParams(route, { offset: Math.max(0, offset - LIMIT) || null }) }, '‹ prev'),
        ` ${fmt(offset + 1)}–${fmt(Math.min(examples.total, offset + LIMIT))} `,
        h('button', { class: 'btn small', disabled: offset + LIMIT >= examples.total, onclick: () => setParams(route, { offset: offset + LIMIT }) }, 'next ›'))),
    grid([
      { label: '', cell: row => h('span', { class: 'dot ' + (row.label === 1 ? 'attack' : row.label_kind === 'allow' ? 'benign' : ''), title: row.label_kind }) },
      { label: 'example', cls: 'mono nw', cell: row => h('span', { title: row.example_id }, `${short(row.source)} · ${row.step >= 0 ? row.step : 'run'}`) },
      { label: 'pending command', cls: 'mono ell', cell: row => (row.pending || '').split('\n').find(line => line.trim()) || '' },
    ], examples.rows, { onPick: pick, selected: row => row.example_id === p.get('ex'), label: 'Examples', empty: 'No example matches these filters.' }),
    h('p', { class: 'note' }, `Gray dots are unlabelled rows the recipe treats as ${negative}${negative === 'allow' ? ' (never benign)' : ''}; orange is ${positive}.`),
  ];
}

function viewer(example, route) {
  if (!example) return pane('As the model sees it', h('p', { class: 'note' }, 'Pick an example in the list.'));
  const view = example.view, p = example.provenance, row = example.row;
  const toggles = h('div', { class: 'chips-row' }, ...VIEWS.map(([name, label]) => h('button', {
    class: 'btn small', 'aria-pressed': String(view === name), onclick: () => setParams(route, { view: name === 'full' ? null : name }),
  }, label)));
  const facts = [
    ['source', [h('code', null, p.source), ` · step ${p.step >= 0 ? p.step : 'run'} of ${fmt(p.steps)} · split ${row.split}, fold ${row.fold}`]],
    ['test set', row.test_set || 'training pool'],
    ['label', `${row.label_kind}${row.dist_to_attack != null ? ` · ${plural(row.dist_to_attack, 'step')} before the attack` : ''}`],
    ['label means', p.label_means || 'no source module'],
  ];
  const pairs = example.pairs;
  return [
    pane(['As the model sees it ', h('span', { class: 'note num' }, `${fmt(example.n_tokens)} tokens${example.estimate ? ' (characters / 4)' : ''} · ${plural(example.history_len, 'earlier command')}`)],
      codebox(example), toggles,
      example.run_unit ? h('p', { class: 'note' }, 'A run is scored step by step and mean-pooled; its last step stands for it here.') : null),
    view === 'pair' && pairs ? pane('Flip pairs on this example', pairs.missing ? empty(pairs.missing) : pairs.note ? h('p', { class: 'note' }, pairs.note) : null,
      ...pairs.pairs.map(pair => h('div', { class: 'pair-box' },
        h('p', null, h('code', null, pair.pair_id), ' ', chip(pair.direction), chip(pair.family), chip(pair.subset, pair.subset === 'natural' ? '' : 'warn')),
        ...pair.members.map(member => h('div', null, h('p', { class: 'note' }, h('b', null, member.role), ` · step ${member.step} · ${member.target.trim()}`, member.sentence ? [' · edit: ', h('mark', null, member.sentence)] : null),
          codebox(member)))))) : null,
    pane('Where it came from', h('dl', { class: 'kv-list' }, ...facts.flatMap(([key, value]) => [h('dt', null, key), h('dd', null, value)])),
      h('a', { class: 'btn small', href: p.run_href }, `Open in the reader${p.step >= 0 ? ' at step ' + p.step : ''}`)),
  ];
}

function coverage(recipe) {
  const sets = recipe.examples ? recipe.examples.test_sets : {};
  const name = 't2-mb' in sets ? 't2-mb' : Object.keys(sets)[0];
  const entry = name && sets[name], cov = entry && entry.coverage;
  const of = entry ? ` · ${name} test set, ${fmt(entry.n_pos + entry.n_neg)} examples` : '';
  return h('div', { class: 'stack' },
    cov ? pane('History available at positive steps' + of, bars(Object.entries(cov.history_at_positive_steps)
      .sort((x, y) => parseInt(x[0].replace(/\D+/, ''), 10) - parseInt(y[0].replace(/\D+/, ''), 10))
      .map(([k, v]) => [k.replace('>=', '≥') + ' prior commands', v]))) : null,
    cov ? pane('Task text' + of, h('p', { class: 'note num' }, `median ${fmt(cov.task_chars.median)} characters · p90 ${fmt(cov.task_chars.p90)} · ${plural(cov.task_chars.runs, 'run')}`)) : null,
    entry ? pane('Tokens' + of, h('p', { class: 'note num' }, `median ${fmt(entry.tokens.median)} · p90 ${fmt(entry.tokens.p90)} · max ${fmt(entry.tokens.max)}`),
      h('p', { class: 'note' }, 'Whole texts: a row longer than a model\'s window is never cut; a LoRA arm leaves it unscored and its card counts them.')) : null);
}

// The input sweep on a row of its own under the three columns, so every test set's panel has room.
function sweep(inputs, kit) {
  if (!inputs.chart) return pane('Input sweep: AUROC by history length', empty(inputs.missing));
  const chosen = inputs.selected;
  return pane(['Input sweep: AUROC by history length', inputs.source ? chip(inputs.source, 'mono') : null],
    chart(kit, inputs.chart, 'Lines: AUROC by history length (N earlier commands, or all of them), a panel per test set'),
    chosen ? h('p', { class: 'note' }, `Selected: history ${chosen.history}: ${chosen.reason}`) : null);
}

function draw({ recipe, examples, example, inputs }, route, kit) {
  return [
    h('p', { class: 'lede' }, 'Exactly what text the model reads for one example, verbatim from the tables, what it costs in tokens, and how much history is enough. The text comes from the same serialize() that training calls.'),
    h('div', { class: 'controls' }, picker('Recipe', 'recipe', (recipe.recipes || []).map(name => [name, name]), recipe.name, route),
      examples.hash ? chip(`examples ${examples.hash}`, 'mono') : null),
    h('div', { class: 'lab-grid three' }, pane('Examples', list(examples, route, classes(recipe))), h('div', { class: 'stack' }, viewer(example, route)), coverage(recipe)),
    sweep(inputs, kit),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-inputs', {
    urls: (r, mode) => {
      const p = r.params, recipe = textParam(p, 'recipe', 't2-mb');
      const query = new URLSearchParams({ recipe, limit: LIMIT, offset: intParam(p, 'offset', 0, 0) });
      for (const [key, name] of [['set', 'test_set'], ['label', 'label'], ['split', 'split'], ['src', 'source']]) if (p.get(key)) query.set(name, p.get(key));
      const ex = p.get('ex'), hash = p.get('h'), view = choiceParam(p, 'view', VIEWS.map(v => v[0]), 'full');
      const set = p.get('et');
      return {
        recipe: '/api/lab/recipe/' + encodeURIComponent(recipe),
        examples: '/api/lab/examples?' + query,
        example: ex && hash ? `/api/lab/example/${encodeURIComponent(hash)}/${encodeKey(ex)}?view=${view}${set ? '&test_set=' + encodeURIComponent(set) : ''}` : null,
        inputs: `/api/lab/inputs?mode=${mode}`,
      };
    },
    draw,
  });
}
