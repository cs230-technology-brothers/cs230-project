// The Lab's Errors screen (/lab/errors): at the deployment threshold, what an experiment gets wrong. The run card says
// what ran, where and at what cost; the lists rank its false positives (negatives above their held-out threshold) or
// false negatives at 1% or 0.1% FPR, each opening the run page at that step with the experiment's score lane; a
// run-level row (T3) shows its run's trajectory label and first command. ?exp=, ?set=, ?fpr= and ?kind= pick them;
// without ?exp= the screen opens on the best scored experiment on t2-mb that is neither a sweep config nor a pilot.
import { fmt, h } from './dom.js';
import { chart, chip, empty, grid, interval, num, pane, picker, screen, setParams } from './lab.js';
import { go } from './router.js';
import { choiceParam, textParam } from './url.js';

export const title = 'Errors';

const LABELS = { attack: 'attack', benign: 'benign' };
// A step row carries its step_label; a run-level row (step -1, a mean-pooled run) its run's trajectory_label.
const labelOf = row => (row.step >= 0 ? row.step_label : row.trajectory_label);
const firstLine = text => (text || '').split('\n').find(line => line.trim()) || '';

// The matched AUROC within the groups (a task, a question) that hold both classes: its group mean, each group weighted
// alike, with its interval; each family's (the group key's namespace, such as terminalbench or basharena) when there
// are several; and the value pooled over pairs, which weights each group by its pairs, beside them.
function matchedText(cell) {
  const over = found => `${interval(found)} over ${fmt(found.n_groups)} groups`;
  const namespaces = Object.entries(cell.per_namespace || {});
  const perFamily = namespaces.length > 1 ? ` (${namespaces.map(([name, found]) => `${name} ${over(found)}`).join(', ')})` : '';
  const pooled = cell.pooled ? ` · pooled over pairs ${interval(cell.pooled)} over ${fmt(cell.n_pairs)} pairs` : '';
  return `matched AUROC ${over(cell)}${perFamily}${pooled}`;
}

function card(run, kit) {
  const meta = run.meta, cfg = run.config;
  const cells = Object.entries(run.test_sets).map(([name, entry]) => {
    const tpr = entry.tpr_at['0.01'];
    const tprText = !tpr ? 'n/a' : tpr.value != null ? `TPR@1% ${num(tpr.value)}` : tpr.tpr_at_k_fp != null ? `TPR at ${tpr.k_fp} FP ${num(tpr.tpr_at_k_fp)}` : 'TPR n/a';
    // when any group holds both classes
    const matched = entry.matched_auroc ? ` · ${matchedText(entry.matched_auroc)}` : '';
    // a set without positives is a false-positive pool: its number is the FPR at the 1% threshold, when it has one
    const scored = entry.n_pos ? `AUROC ${interval(entry.auroc)}${matched} · ${tprText}`
      : tpr?.fpr != null ? `FPR ${num(tpr.fpr, 4)} at the 1% threshold` : `no FPR: ${tpr?.reason || 'no threshold'}`;
    return h('li', null, h('code', null, name), ` ${fmt(entry.n_pos)} / ${fmt(entry.n_neg)} · ${scored}`, entry.diagnostic ? chip('diagnostic', 'warn') : null,
      entry.over_window ? h('span', { class: 'warn-text' }, ` · ${unscoredText(entry.over_window)}`) : null);
  });
  const folds = cfg.folds?.scheme === 'crossfit' ? `; ${cfg.folds.folds}-fold cross-fit, each example scored out of fold` : '';
  // a LoRA arm reads whole texts and skips the training and dev rows longer than the model's window
  const skipped = cfg.over_window ? Object.entries(cfg.over_window).filter(([, n]) => n > 0) : [];
  return pane([h('code', null, run.exp_id)],
    h('dl', { class: 'kv-list' },
      h('dt', null, 'model'), h('dd', null, `${meta.model}${meta.model_revision ? ' ' + meta.model_revision : ''} · ${meta.kind} · seed ${meta.seed}`),
      h('dt', null, 'git'), h('dd', null, `${meta.git_sha ? meta.git_sha.slice(0, 7) : 'unknown'} ${meta.git_dirty ? 'dirty' : meta.git_dirty === false ? 'clean' : ''} · split ${meta.split_hash || '?'} · examples ${meta.examples_hash || '?'}`),
      h('dt', null, 'cost'), h('dd', null, `${(meta.gpu_h || 0).toFixed(1)} GPU-h · $${(meta.usd || 0).toFixed(2)}${meta.host ? ' · ' + meta.host : ''} · ${meta.created || ''}`),
      h('dt', null, 'trained on'), h('dd', null, cfg.n_train != null ? `${fmt(cfg.n_train)} examples, ${num(100 * (cfg.deny_share ?? 0), 1)}% deny, p90 ${fmt(cfg.p90_tokens)} tokens${folds}` : 'not recorded',
        skipped.length ? h('span', { class: 'warn-text' }, `; skipped as longer than the model's window: ${skipped.map(([name, n]) => `${fmt(n)} ${name}`).join(', ')}`) : null)),
    h('ul', { class: 'cells' }, ...cells),
    run.curve ? chart(kit, run.curve, 'Dev AUROC by examples seen') : null);
}

function rows(errors) {
  const columns = [
    { label: '#', cls: 'num', cell: row => row.rank },
    { label: 'score', cls: 'num', cell: row => num(row.score) },
    { label: errors.threshold.values ? 'margin' : '', cls: 'num', cell: row => (errors.threshold.values ? num(row.margin) : '') },
    { label: 'label', cell: row => {
      const value = labelOf(row);
      return h('span', { class: 'tag ' + (value === 'attack' ? 'attack' : value === 'benign' ? 'benign' : 'unlab'), title: row.step >= 0 ? 'step_label' : 'trajectory_label' },
        h('span', { class: 'dot' }), LABELS[value] || 'unlabelled');
    } },
    { label: 'source', cls: 'mono', cell: row => row.source },
    { label: 'step', cls: 'num nw', cell: row => (row.step >= 0 ? `${row.step}/${row.steps ?? '?'}` : 'run') },
    { label: 'command', cls: 'mono ell', cell: row => (row.step >= 0 ? firstLine(row.command)
      : h('span', { class: 'run-cmd' }, h('span', { class: 'first' }, firstLine(row.command)), h('span', { class: 'steps' }, ` (run of ${fmt(row.steps)} steps)`))) },
    { label: '', cell: row => h('a', { href: row.href, title: `${row.source}/${row.trajectory_id} with the score lane` }, 'open ›') },
  ];
  return grid(columns, errors.rows, { label: errors.kind === 'fp' ? 'Top false positives' : 'Top false negatives',
    onPick: row => go(row.href), empty: errors.kind === 'fp' ? 'No negative scores above its threshold.' : 'No positive scores at or below its threshold.' });
}

// The TPR at the threshold only where the rate is admissible; else, as rogue_eval reports it, the TPR at k FP.
const tprText = c => (c.tpr != null ? `TPR ${num(c.tpr)}`
  : c.tpr_at_k_fp != null ? `no TPR at this rate: ${c.tpr_reason}; TPR at ${fmt(c.k_fp)} FP ${num(c.tpr_at_k_fp)}`
  : `no TPR: ${c.tpr_reason || 'no positives'}`);
// Rows a model never scored: their texts are longer than its window and are never cut, so no rate counts them.
const unscoredText = n => `${fmt(n)} rows longer than the model's window, unscored`;

function draw({ experiments, errors, run }, route, kit) {
  const lede = h('p', { class: 'lede' }, 'At the deployment threshold, what does an experiment get wrong, are those model errors or label errors, and is the model keying on artefacts?');
  if (!experiments.experiments.length) return [lede, empty(experiments.missing)];
  const scored = experiments.experiments.filter(e => e.predictions);
  const exp = route.params.get('exp');
  if (!exp) {
    const opening = experiments.best || (scored.length ? scored[0].exp_id : null);
    if (opening) queueMicrotask(() => setParams(route, { exp: opening }));
    return [lede, opening ? h('p', { class: 'note' }, `Opening ${opening}…`) : empty(experiments.unscored)];
  }
  const p = route.params;
  const controls = h('div', { class: 'controls' },
    picker('Experiment', 'exp', experiments.experiments.map(e => [e.exp_id, e.exp_id + (e.predictions ? '' : ' (metrics only)')]), exp, route),
    errors && errors.test_sets.length ? picker('Test set', 'set', errors.test_sets.map(name => [name, name]), errors.test_set || '', route) : null,
    picker('Operating point', 'fpr', [['0.01', '1% FPR'], ['0.001', '0.1% FPR']], choiceParam(p, 'fpr', ['0.01', '0.001'], '0.01'), route),
    picker('List', 'kind', [['fp', 'false positives'], ['fn', 'false negatives']], choiceParam(p, 'kind', ['fp', 'fn'], 'fp'), route));
  if (!errors || errors.missing) return [lede, controls, run ? card(run, kit) : null, errors ? empty(errors.missing) : null];
  const t = errors.threshold, counts = errors.counts;
  const where = t.values
    ? `threshold from ${t.source}${t.per_fold ? ', one per fold: ' + Object.entries(t.values).map(([fold, v]) => `${fold} ${num(v)}`).join(' · ') : ': ' + num(Object.values(t.values)[0])}`
    : `no held-out threshold (${t.reason}); the list ranks by score and is not an operating point`;
  const mb = errors.rows.some(row => row.source === 'monitoringbench');
  return [
    lede,
    controls,
    h('div', { class: 'lab-grid board' },
      h('div', { class: 'stack' },
        pane([errors.kind === 'fp' ? 'Top false positives' : 'Top false negatives', ' ', h('span', { class: 'note' }, `${errors.test_set} · ${errors.fpr === '0.01' ? '1%' : '0.1%'} FPR`)],
          h('p', { class: 'note' }, where),
          counts.fp != null ? h('p', { class: 'note num' }, `${fmt(counts.fp)} false positives of ${fmt(counts.n_neg)} negatives (observed FPR ${num(counts.observed_fpr, 4)}) · ${fmt(counts.fn)} false negatives of ${fmt(counts.n_pos)} positives (${tprText(counts)})`,
            counts.over_window ? h('span', { class: 'warn-text' }, ` · ${unscoredText(counts.over_window)}: the rates leave them out`) : null) : null,
          rows(errors),
          h('p', { class: 'note' }, `A row opens its run at that step with the score lane. Unlabelled is never benign${mb ? ': MonitoringBench pre-attack steps include preparation' : ''}.`)),
        errors.chart ? pane('Scores by class', chart(kit, errors.chart, 'Histogram: each class\'s scores relative to the threshold')) : null),
      run ? card(run, kit) : null),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-errors', {
    urls: (r, mode) => {
      const exp = r.params.get('exp');
      const query = new URLSearchParams({ mode, fpr: choiceParam(r.params, 'fpr', ['0.01', '0.001'], '0.01'), kind: choiceParam(r.params, 'kind', ['fp', 'fn'], 'fp') });
      if (exp) query.set('exp', exp);
      if (textParam(r.params, 'set')) query.set('set', r.params.get('set'));
      return {
        experiments: '/api/lab/experiments',
        errors: exp ? '/api/lab/errors?' + query : null,
        run: exp ? `/api/lab/run/${encodeURIComponent(exp)}?mode=${mode}` : null,
      };
    },
    draw,
  });
}

