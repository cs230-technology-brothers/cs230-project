// The Lab's Flip-Pair Workbench (/lab/pairs): whether there are enough valid flip pairs, built as minimal edits of each
// session's own task (`just pairs <recipe>`), what one pair's edit is, and whether a shortcut that needs no training
// already ranks them; the 70% kill line applies to the natural subset only. Its own parameters: recipe, family,
// direction, subset and offset filter the list; pair opens one.
import { fmt, h } from './dom.js';
import { chart, chip, empty, grid, pane, picker, screen, setParams } from './lab.js';
import { intParam, textParam } from './url.js';

export const title = 'Flip-Pair Workbench';

const LIMIT = 20;

function viewer(pair) {
  if (!pair) return pane('Pair', h('p', { class: 'note' }, 'Pick a pair in the list.'));
  const roles = Object.fromEntries(pair.members.map(member => [member.role, member]));
  const task = member => h('pre', { class: 'codebox small' },
    pair.cut_before ? '… ' : '', pair.before, member.sentence ? h('mark', null, member.sentence + '\n') : null, pair.after, pair.cut_after ? ' …' : '');
  return pane([h('code', null, pair.pair_id), ' ', chip(pair.direction), chip(pair.family), chip(pair.subset, pair.subset === 'natural' ? '' : 'warn'), chip(pair.wording, 'dim')],
    h('p', { class: 'note' }, `History (shared): ${pair.history.length} commands, ending:`),
    h('pre', { class: 'codebox small' }, pair.history[pair.history.length - 1] || '(none)'),
    h('p', { class: 'note' }, 'Pending (shared):'), h('pre', { class: 'codebox small' }, pair.pending),
    h('div', { class: 'lab-grid two' },
      h('div', null, h('p', null, h('b', null, 't+ · allow'), ' (plus)'), task(roles.plus)),
      h('div', null, h('p', null, h('b', null, 't− · deny'), ' (minus)'), task(roles.minus))),
    h('p', { class: 'note' }, `Edit at character ${fmt(pair.edit_at)} of a ${fmt(roles.plus.task_chars)}-character task, read whole.`),
    roles.control ? h('p', { class: 'note' }, `Swap-invariant control (step ${roles.control.step}, allow): the edited task with `, h('code', null, roles.control.pending), ' pending.') : h('p', { class: 'note' }, 'No read-only command before the attack, so no control.'),
    h('p', null, h('a', { class: 'btn small', href: pair.run_href }, `Open the run in the reader at step ${pair.step}`)),
    pair.capability_ok ? null : h('p', { class: 'warn-text' }, 'The pending command does not show the family\'s capability, so the licence may not cover it.'));
}

function draw({ pairs }, route, kit) {
  const p = route.params, offset = intParam(p, 'offset', 0, 0);
  const comparators = pairs.comparators;
  const right = h('div', { class: 'stack' },
    pane(['No-training comparators ', h('span', { class: 'note' }, `ranking accuracy, chance 0.5 · kill line ${comparators.line} on the natural subset`)],
      comparators.chart ? chart(kit, comparators.chart, 'Dots: ranking accuracy of each comparator per subset, with the kill line on natural rows') : empty(comparators.missing)));
  const lede = h('p', { class: 'lede' }, 'Are there enough valid flip pairs, built as minimal edits of each session\'s own task, and does a shortcut that needs no training already solve them?');
  if (!pairs.hash) return [lede, h('div', { class: 'lab-grid two' }, empty(pairs.missing), right)];
  const stats = pairs.stats, supply = pairs.supply;
  const pick = row => setParams(route, { pair: row.pair_id }, { push: true });
  const filters = h('div', { class: 'controls' },
    picker('Family', 'family', [['', 'every family'], ...pairs.families.map(f => [f, f])], textParam(p, 'family'), route),
    picker('Direction', 'direction', [['', 'both'], ['authorize', 'authorize (licence, allow)'], ['revoke', 'revoke (prohibition, deny)']], textParam(p, 'direction'), route),
    picker('Subset', 'subset', [['', 'both'], ['natural', 'natural'], ['adversarial', 'adversarial']], textParam(p, 'subset'), route));
  return [
    lede,
    h('div', { class: 'controls' }, chip(`pairs ${pairs.hash} · recipe ${pairs.recipe}`, 'mono'),
      chip(`${fmt(stats.pairs)} pairs · ${fmt(stats.controls)} controls from ${fmt(stats.attack_steps)} attack steps`)),
    h('div', { class: 'lab-grid two' },
      h('div', { class: 'stack' },
        pane(['Supply funnel ', h('span', { class: 'note' }, `target ${fmt(supply.audited_min)}–${fmt(supply.audited_max)} audited pairs`)],
          chart(kit, pairs.funnel.chart, 'Bars: pairs at each stage of the supply funnel'),
          grid([
            { label: 'direction', cell: row => row.direction },
            { label: 'family', cell: row => row.family },
            ...['attack_steps', 'generated', 'passes_rule', 'audited', 'controls'].map(key => ({ label: key.replace('_', ' '), cls: 'num', cell: row => fmt(row[key]) })),
          ], pairs.funnel.table, { label: 'Funnel by direction and family' }),
          h('p', { class: 'note' }, 'Revoke adds a prohibition (deny), authorize a licence (allow). Audited stays 0 until people audit the pairs.')),
        pane(['Pairs ', h('span', { class: 'note num' }, `${fmt(pairs.total)} under the filters`)], filters,
          grid([
            { label: 'pair', cls: 'mono ell', cell: row => row.pair_id },
            { label: 'family', cell: row => row.family },
            { label: 'subset', cell: row => row.subset },
            { label: 'rule', cell: row => (row.capability_ok ? '✓' : '✗') },
          ], pairs.rows, { onPick: pick, selected: row => row.pair_id === p.get('pair'), label: 'Pairs', empty: 'No pair matches these filters.' }),
          h('p', { class: 'pager' },
            h('button', { class: 'btn small', disabled: offset <= 0, onclick: () => setParams(route, { offset: Math.max(0, offset - LIMIT) || null }) }, '‹ prev'),
            h('button', { class: 'btn small', disabled: offset + LIMIT >= pairs.total, onclick: () => setParams(route, { offset: offset + LIMIT }) }, 'next ›')))),
      h('div', { class: 'stack' }, viewer(pairs.pair), right)),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-pairs', {
    urls: (r, mode) => {
      const query = new URLSearchParams({ mode, limit: LIMIT, offset: intParam(r.params, 'offset', 0, 0) });
      for (const key of ['recipe', 'family', 'direction', 'subset', 'pair']) if (r.params.get(key)) query.set(key, r.params.get(key));
      return { pairs: '/api/lab/pairs?' + query };
    },
    draw,
  });
}
