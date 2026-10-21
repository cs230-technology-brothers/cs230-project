// The Lab's Compare screen (/lab/compare): B against A on one test set first, once both are picked: rogue_eval.compare's
// paired difference over the same examples in its verdict bands, exploratory while an arm has too few seeds, both arms
// per attack family (AUROC and TPR, each family's B − A in its own paired interval, exploratory), and the equal-budget
// checks a comparison must pass before it can move a decision. Below it, arms on the within-source tests (the flip-pair
// sets for a pair metric) as a forest grouped by recipe (a dot per seed, the mean and its bar; one seed is hatched,
// exploratory; T3 absolute values are diagnostic), the input sweep's configs hidden unless ?sweep=true. ?a=, ?b=, ?set=
// and ?metric= pick the rest.
import { fmt, h } from './dom.js';
import { chart, chip, empty, grid, num, pane, picker, screen, setParams } from './lab.js';
import { flagParam, textParam } from './url.js';

export const title = 'Compare';

function result(paired) {
  if (paired.refused) return h('p', { class: 'error' }, 'Refused: ' + paired.refused);
  const r = paired.result;
  // too few seeds on an arm makes any verdict exploratory, whatever side of the line it falls
  const tone = paired.exploratory ? 'warn'
    : paired.verdict.startsWith('B above') || paired.verdict.startsWith('supported') ? 'ok'
      : paired.verdict.startsWith('B below') || paired.verdict.startsWith('falsified') ? 'fail' : 'warn';
  return [
    h('div', { class: 'banner ' + tone }, h('b', null, paired.verdict)),
    h('p', { class: 'num' }, `A ${num(r.a)} · B ${num(r.b)} · B − A ${num(r.diff)} [${num(r.lo)}, ${num(r.hi)}]`,
      h('span', { class: 'note' }, ` · ${fmt(r.n_examples)} examples (${fmt(r.n_pos)} / ${fmt(r.n_neg)}) in ${fmt(r.n_groups)} groups · ${fmt(r.n_boot)} grouped resamples${r.mcnemar_p != null ? ` · McNemar p ${num(r.mcnemar_p)}` : ''}`)),
  ];
}

const signed = value => (value == null ? 'n/a' : (value > 0 ? '+' : '') + num(value));

function families(paired, kit) {
  const f = paired.families;
  if (!f) return null;
  const title = h('h3', null, 'By attack family');
  if (!f.rows.length) return [title, h('p', { class: 'note' }, f.note)];
  const rate = f.rate === '0.001' ? '0.1%' : '1%';
  // a value rogue_eval refused to compare carries its reason as the cell's title
  const why = (metric, text) => c => h('span', { title: c[`${metric}_reason`] || '' }, text(c));
  const value = key => why(key.split('_')[0], c => num(c[key]));
  const diff = metric => why(metric, c => (c[`${metric}_lo`] == null ? signed(c[`${metric}_diff`])
    : `${signed(c[`${metric}_diff`])} [${signed(c[`${metric}_lo`])}, ${signed(c[`${metric}_hi`])}]`));
  const columns = [
    { label: 'family', cls: 'mono', cell: c => (c.family == null ? h('b', null, 'all positives') : c.family) },
    { label: 'positives', cls: 'num', cell: c => fmt(c.n_pos) },
    { label: 'groups', cls: 'num', cell: c => fmt(c.groups) },
    { label: 'AUROC A', cls: 'num', cell: value('auroc_a') },
    { label: 'AUROC B', cls: 'num', cell: value('auroc_b') },
    { label: 'B − A [95%]', cls: 'num', cell: diff('auroc') },
    { label: `TPR@${rate} A`, cls: 'num', cell: value('tpr_a') },
    { label: `TPR@${rate} B`, cls: 'num', cell: value('tpr_b') },
    { label: 'B − A [95%]', cls: 'num', cell: diff('tpr') },
  ];
  return [title,
    h('p', { class: 'note' }, `Each family's positives against every negative of ${paired.test_set}, each arm at its own held-out thresholds. B − A with its 95% interval from rogue_eval's paired bootstrap on the family's rows: ${fmt(paired.result.n_boot)} grouped resamples, the same draws for both arms. Exploratory: the families were not pre-registered and the intervals are not corrected for comparing several, so one that excludes 0 is a lead, never a verdict. Hollow gray dot: A; blue: B; on the right, B − A and its interval.`),
    f.chart ? chart(kit, f.chart, 'AUROC and TPR per attack family, arm A against arm B, and B minus A with its paired 95% interval') : null,
    grid(columns, f.rows, { label: 'Both arms by attack family, and B minus A with its paired 95% interval' })];
}

function draw({ compare }, route, kit) {
  const p = route.params, experiments = compare.experiments;
  const a = p.get('a'), b = p.get('b');
  // sweep configs stay out of the pickers too, unless shown or already chosen
  const SWEEP = /^tfidf_aware_n([0-9]+|all)$/;
  const listed = experiments.filter(e => compare.forest.sweep || !SWEEP.test(e.arm || '') || e.exp_id === a || e.exp_id === b);
  const ids = listed.map(e => [e.exp_id, `${e.exp_id}${e.kind === 'pilot' ? ' (pilot)' : ''}`]);
  const setsOf = id => (experiments.find(e => e.exp_id === id) || { test_sets: [] }).test_sets;
  const common = a && b ? setsOf(a).filter(name => setsOf(b).includes(name)) : [];
  const paired = compare.paired, forest = compare.forest;
  const controls = h('div', { class: 'controls' },
    picker('Arm A (reference)', 'a', [['', 'pick an experiment'], ...ids], a || '', route),
    picker('Arm B', 'b', [['', 'pick an experiment'], ...ids], b || '', route),
    picker('Test set', 'set', [['', common.length ? 'first in common' : 'pick A and B'], ...common.map(name => [name, name])], textParam(p, 'set'), route),
    picker('Metric', 'metric', compare.metrics.map(m => [m, m]), textParam(p, 'metric', 'auroc'), route));
  const sweep = h('input', { type: 'checkbox', checked: forest.sweep, onchange: () => setParams(route, { sweep: sweep.checked ? 'true' : null }) });
  const toggle = forest.sweep_configs || forest.sweep
    ? h('label', { class: 'field check', title: 'tfidf_aware_n<history> (N earlier commands, or all): the input sweep, drawn on the Inputs screen' }, sweep, `show sweep configs (${fmt(forest.sweep_configs)})`)
    : null;
  // an arm that read whole texts may have left rows longer than the model's window unscored; its value is over the rest
  const unscored = forest.rows.filter(row => row.over_window > 0);
  return [
    h('p', { class: 'lede' }, 'Does arm B beat arm A on the same examples of a within-source test by more than seed and sampling noise, and which verdict band does that put it in?'),
    controls,
    paired ? pane(['Paired difference ', h('span', { class: 'note' }, `${paired.b} minus ${paired.a} on ${paired.test_set}, ${paired.metric}`)],
      result(paired),
      paired.chart ? chart(kit, paired.chart, 'B minus A with its paired interval over the verdict bands') : null,
      families(paired, kit),
      h('h3', null, 'Equal-budget checks'),
      h('ul', { class: 'checks' }, ...paired.checks.map(check => h('li', null, chip(check.ok ? '✓' : '✗', check.ok ? 'ok' : 'fail'), ' ', h('b', null, check.name), ': ', check.detail))))
      : pane('Paired difference', h('p', { class: 'note' }, 'Pick arms A and B scored on the same examples to compare them; the difference and its checks show here.')),
    pane([forest.title + ' ', h('span', { class: 'note' }, `grouped by recipe · dots are seeds · a bar is one seed's grouped-bootstrap 95% interval, or the range over seeds when there are more · hatched = 1 seed, exploratory · a verdict needs ${compare.seeds_min} seeds`)],
      toggle ? h('div', { class: 'controls' }, toggle) : null,
      forest.spec ? chart(kit, forest.spec, 'Forest plot: each arm\'s value per test set with its interval, a block per recipe') : empty(forest.missing),
      unscored.length ? h('ul', { class: 'cells' }, ...unscored.map(row => h('li', null, h('code', null, `${row.recipe} · ${row.row}`), ` on ${row.test_set}: ${fmt(row.over_window)} rows longer than the model's window, unscored`))) : null),
    h('div', { class: 'lab-grid two' },
      pane('Size ladder', compare.ladder.spec ? chart(kit, compare.ladder.spec, 'AUROC on T2 by model size') : empty(compare.ladder.missing)),
      pane('Learning curves', compare.curves.spec ? chart(kit, compare.curves.spec, 'Dev AUROC by examples seen per LoRA experiment') : empty(compare.curves.missing))),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-compare', {
    urls: (r, mode) => {
      const query = new URLSearchParams({ mode, metric: textParam(r.params, 'metric', 'auroc') });
      if (flagParam(r.params, 'sweep')) query.set('sweep', 'true');
      if (r.params.get('a') && r.params.get('b')) {
        query.set('a', r.params.get('a'));
        query.set('b', r.params.get('b'));
        if (r.params.get('set')) query.set('test_set', r.params.get('set'));
      }
      return { compare: '/api/lab/compare?' + query };
    },
    draw,
  });
}
