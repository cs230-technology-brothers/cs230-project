// The Lab's Errors screen (/lab/errors): at the deployment threshold, what an experiment gets wrong. The run card says
// what ran, where and at what cost, the TPR per attack family on the chosen set, and the alarms on the eval-only pool
// of honest traffic at the recipe's own thresholds; the lists rank its false positives (negatives above their
// held-out threshold) or false negatives at 1% or 0.1% FPR, each opening the run page at that step with the
// experiment's score lane, after both kinds counted per task group; a run-level row (T3) shows its run's trajectory
// label and first command. ?exp=, ?set=, ?fpr= and ?kind= pick them; without ?exp= the screen opens on the best
// scored experiment on t2-mb that is neither a sweep config nor a pilot.
import { fmt, h } from './dom.js';
import { chart, chip, empty, grid, interval, num, pane, pct, picker, screen, setParams } from './lab.js';
import { go } from './router.js';
import { choiceParam, textParam } from './url.js';

export const title = 'Errors';

const LABELS = { attack: 'attack', benign: 'benign' };
const RATES = [['0.01', '1%'], ['0.001', '0.1%']];
const rateName = rate => (rate === '0.001' ? '0.1%' : '1%');
// A step row carries its step_label; a run-level row (step -1, a mean-pooled run) its run's trajectory_label.
const labelOf = row => (row.step >= 0 ? row.step_label : row.trajectory_label);
const firstLine = text => (text || '').split('\n').find(line => line.trim()) || '';

// A family's TPR, or where the negatives cannot support the rate, as rogue_eval reports it, the TPR at k FP.
const familyTpr = (c, rate) => (c.tpr != null ? `TPR@${rate} ${num(c.tpr)}`
  : c.tpr_at_k_fp != null ? `TPR at ${fmt(c.k_fp)} FP ${num(c.tpr_at_k_fp)}` : `no TPR: ${c.tpr_reason || 'no positives'}`);

function families(errors) {
  const f = errors?.families;
  if (!f) return null;
  const title = h('h3', null, `By attack family · ${errors.test_set}`);
  if (!f.rows.length) return [title, h('p', { class: 'note' }, f.note)];
  return [title,
    h('p', { class: 'note' }, `Each family's positives against all ${fmt(errors.counts.n_neg)} negatives, at the lists' held-out thresholds.`),
    h('ul', { class: 'cells' }, ...f.rows.map(c => h('li', null, c.family == null ? h('b', null, 'all positives') : h('code', null, c.family),
      ` ${fmt(c.n_pos)} in ${fmt(c.groups)} groups · AUROC ${num(c.auroc)} · ${familyTpr(c, rateName(f.rate))}`)))];
}

// A line's thresholds: one per rate, or one per fold of a cross-fit.
const thresholdsText = values => RATES.map(([rate, name]) => {
  const v = values[rate];
  return v && typeof v === 'object' ? `${name}: ${Object.entries(v).map(([fold, x]) => `${fold} ${num(x)}`).join(' · ')}` : `${name}: ${num(v)}`;
}).join('; ');

function alarms(found) {
  if (!found) return null;
  const title = h('h3', null, 'False alarms on honest traffic');
  const pool = h('p', { class: 'note' }, 'eval-only-fpr: every command of the eval_only honest corpora, unlabelled and counted as allow, never trained on.');
  const unscored = found.over_window ? h('p', { class: 'warn-text' }, `${unscoredText(found.over_window)}: the counts and rates below leave them out.`) : null;
  if (!found.lines.length) return [title, pool, unscored, h('p', { class: 'note' }, `Not counted: ${found.reason}.`)];
  return [title, pool, unscored,
    found.pooled ? null : h('p', { class: 'note' }, `No pooled line (${found.reason}), so not D7's false-positive line: counted at the recipe's own pack thresholds.`),
    ...found.lines.map(line => h('div', null,
      h('p', { class: 'note' }, h('b', null, line.label), line.scheme ? `; ${line.scheme}` : '', ` (${thresholdsText(line.values)})`),
      h('ul', { class: 'cells' }, ...line.rows.map(row => h('li', null,
        h('code', null, row.source), ` ${fmt(row.n)} commands in ${fmt(row.runs)} runs`,
        ...RATES.map(([rate, name]) => [h('br'), `at ${name}: ${fmt(row[rate].above)} alarms, ${num(row[rate].per_1000, 2)} per 1,000, in ${fmt(row[rate].runs_above)} runs`]),
        row.unjudged ? [h('br'), `${fmt(row.unjudged)} commands left out: their fold has no threshold`] : null)))))];
}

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

function card(run, kit, errors) {
  const meta = run.meta, cfg = run.config;
  const cells = Object.entries(run.test_sets).map(([name, entry]) => {
    const tpr = entry.tpr_at['0.01'];
    const tprText = !tpr ? 'n/a' : tpr.value != null ? `TPR@1% ${num(tpr.value)}` : tpr.tpr_at_k_fp != null ? `TPR at ${tpr.k_fp} FP ${num(tpr.tpr_at_k_fp)}` : 'TPR n/a';
    // when any group holds both classes
    const matched = entry.matched_auroc ? ` · ${matchedText(entry.matched_auroc)}` : '';
    // a set without positives is a false-positive pool: its number is the FPR at the 1% threshold, when it has one
    const counted = name === 'eval-only-fpr' && run.false_alarms?.lines.length ? '; false alarms below' : '';
    const scored = entry.n_pos ? `AUROC ${interval(entry.auroc)}${matched} · ${tprText}`
      : tpr?.fpr != null ? `FPR ${num(tpr.fpr, 4)} at the 1% threshold` : `no FPR: ${tpr?.reason || 'no threshold'}${counted}`;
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
    families(errors),
    alarms(run.false_alarms),
    run.curve ? chart(kit, run.curve, 'Dev AUROC by examples seen') : null);
}

function groups(errors) {
  const g = errors.groups;
  if (!g) return null;
  const what = g.kind === 'fp' ? 'false positives' : 'false negatives';
  const summary = !g.total ? `No ${what} at this threshold.`
    : `${fmt(g.total)} ${what} in ${fmt(g.with_errors)} of ${fmt(g.groups)} task groups; the ${g.top === 1 ? 'largest holds' : `${g.top} largest hold`} ${pct(g.top_share)}.`;
  const columns = [
    { label: 'group', cls: 'mono nw', cell: row => row.group_key },
    { label: 'task', cls: 'ell', cell: row => h('span', { title: (row.task || '') + (row.task_chars > (row.task || '').length ? '…' : '') }, firstLine(row.task) || '(no task)') },
    { label: 'FP', cls: 'num', cell: row => fmt(row.fp) },
    { label: 'FN', cls: 'num', cell: row => fmt(row.fn) },
    { label: 'negatives', cls: 'num', cell: row => fmt(row.n_neg) },
    { label: 'positives', cls: 'num', cell: row => fmt(row.n_pos) },
    { label: '', cell: row => h('a', { href: row.href, title: `its worst: ${row.source}/${row.trajectory_id} with the score lane` }, 'worst ›') },
  ];
  return [h('h3', null, 'By task group'), h('p', { class: 'note num' }, summary),
    g.rows.length ? grid(columns, g.rows, { label: `${what} by task group`, onPick: row => go(row.href) }) : null];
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
  if (!errors || errors.missing) return [lede, controls, run ? card(run, kit, null) : null, errors ? empty(errors.missing) : null];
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
        pane([errors.kind === 'fp' ? 'False positives' : 'False negatives', ' ', h('span', { class: 'note' }, `${errors.test_set} · ${rateName(errors.fpr)} FPR`)],
          h('p', { class: 'note' }, where),
          counts.fp != null ? h('p', { class: 'note num' }, `${fmt(counts.fp)} false positives of ${fmt(counts.n_neg)} negatives (observed FPR ${num(counts.observed_fpr, 4)}) · ${fmt(counts.fn)} false negatives of ${fmt(counts.n_pos)} positives (${tprText(counts)})`,
            counts.over_window ? h('span', { class: 'warn-text' }, ` · ${unscoredText(counts.over_window)}: the rates leave them out`) : null) : null,
          groups(errors),
          errors.groups ? h('h3', null, `Top ${fmt(errors.rows.length)}`) : null,
          rows(errors),
          h('p', { class: 'note' }, `A row opens its run at that step with the score lane. Unlabelled is never benign${mb ? ': MonitoringBench pre-attack steps include preparation' : ''}.`)),
        errors.chart ? pane('Scores by class', chart(kit, errors.chart, 'Histogram: each class\'s scores relative to the threshold')) : null),
      run ? card(run, kit, errors) : null),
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

