// The Lab's Split and Recipe Inspector (/lab/splits): whether the frozen split is leak-free (integrity tiles), whether
// source identity alone could explain a recipe's contrast (the training mix and its source-only AUROC), how much of
// each source's test commands train saw verbatim, and which metrics each test set can honestly report.
// ?hash= picks a built split, ?recipe= a recipe.
import { fmt, h, shortId } from './dom.js';
import { chart, chip, classes, empty, grid, num, pane, picker, screen, tile } from './lab.js';
import { textParam } from './url.js';

export const title = 'Split and Recipe Inspector';

const METRICS = [['auroc', 'AUROC'], ['tpr@0.01', 'TPR@1%'], ['tpr@0.001', 'TPR@0.1%'], ['pair_acc', 'pair acc.'], ['rank_acc', 'ranking']];

function tiles(split) {
  const integrity = split.integrity, merges = integrity.key_merges || {};
  // one source pair can share keys under several rules (task text, command, group), so each count names its rule
  const pairs = Object.entries(merges).flatMap(([rule, entry]) => Object.entries(entry.cross_source || {}).map(([pair, n]) => ({ rule, pair, n })));
  const sourcePairs = new Set(pairs.map(merge => merge.pair)).size;
  const top = [...pairs].sort((a, b) => b.n - a.n).slice(0, 2).map(merge => `${merge.pair} by ${merge.rule.replace('_', ' ')} ${fmt(merge.n)}`).join('; ');
  const dropped = integrity.filter_counts || {};
  const largest = integrity.largest_component || {};
  const sealed = split.sealed[0];
  return h('div', { class: 'tiles' },
    tile('Groups crossing splits', fmt(integrity.crossing_groups), 'any above 0 blocks every number', integrity.crossing_groups ? 'fail' : 'ok'),
    tile('eval_only trajectories in train', fmt(integrity.eval_only_in_train), `baseline sources on the train side: ${fmt(integrity.baseline_in_train)}, never trained on`, integrity.eval_only_in_train ? 'fail' : 'ok'),
    tile('Source pairs sharing a key', fmt(sourcePairs), top ? `most: ${top}` : 'none across sources'),
    tile('Rows dropped by filters', fmt(Object.values(dropped).reduce((a, b) => a + b, 0)), Object.entries(dropped).map(([name, n]) => `${name} ${fmt(n)}`).join(' · ')),
    tile('Largest component', fmt(largest.rows), largest.component ? `${fmt(largest.trajectories)} runs from ${Object.keys(largest.by_source || {}).slice(0, 2).join(', ')}` : ''),
    sealed ? tile('Sealed set', sealed.written ? 'sealed' : 'not written', `${sealed.name} · opens ${sealed.unseal_on}`, sealed.unsealed > 1 ? 'fail' : 'info') : null);
}

// The split leaves out trajectories that lost every row to the filters, so it can hold fewer than the tables.
function trajectories(split) {
  const held = split.manifest.trajectories, all = split.table_trajectories;
  return all && all !== held ? `${fmt(held)} of the tables' ${fmt(all)} trajectories; the rest lost every row to the filters`
    : `${fmt(held)} trajectories`;
}

function mix(recipe) {
  if (!recipe.mix) return empty(recipe.missing);
  const rows = recipe.mix.rows;
  const sum = picked => picked.reduce((t, row) => ({ deny: t.deny + row.deny, allow: t.allow + row.allow }), { deny: 0, allow: 0 });
  const pools = rows.filter(row => row.use === 'eval_only');
  const totals = [{ source: 'trained on', ...sum(rows.filter(row => row.use !== 'eval_only')), use: 'total' },
    ...(pools.length ? [{ source: 'eval_only pools', ...sum(pools), use: 'total' }] : [])];
  const flag = row => (row.use === 'eval_only' ? chip('eval_only: a false-positive pool, never trained on', 'dim')
    : row.one_class ? chip('one class: source = label', 'fail') : row.allow && row.source === 'monitoringbench' ? chip('pre-attack steps are unlabelled, used as allow', 'warn') : '');
  const [positive, negative] = classes(recipe);
  const source = recipe.mix.source_only_auroc, over = source != null && source > recipe.source_only_max;
  return [
    grid([
      { label: 'Source', cell: row => h('code', null, row.source) },
      { label: positive, cls: 'num', cell: row => fmt(row.deny) },
      { label: negative, cls: 'num', cell: row => fmt(row.allow) },
      { label: 'Flag', cell: flag },
    ], [...rows, ...totals], { label: 'Training mix' }),
    h('div', { class: 'headline-num' }, h('span', { class: 'big num ' + (over ? 'fail' : 'ok') }, num(source)),
      h('span', null, 'source-only AUROC from these counts, eval_only pools aside: what a classifier that knows only the source already scores'),
      chip(`headline needs ≤ ${recipe.source_only_max}`, over ? 'fail' : 'ok')),
  ];
}

function report(recipe) {
  const cell = entry => h('span', { class: entry.ok ? 'ok-text' : 'muted', title: entry.reason }, entry.text);
  return grid([
    { label: 'Test set', cell: row => [h('code', null, row.test_set), row.diagnostic ? chip('diagnostic', 'warn') : null] },
    { label: 'positives / negatives', cls: 'num', cell: row => (row.unit === 'pair' ? `${fmt(row.n_pos)} pairs` : `${fmt(row.n_pos)} / ${fmt(row.n_neg)}`) },
    ...METRICS.map(([key, label]) => ({ label, cls: 'c', cell: row => cell(row[key]) })),
  ], recipe.report, { label: 'What each test set can report', empty: recipe.examples ? 'These examples hold no test set.' : 'Build the examples to see the counts.' });
}

function draw({ split, recipe }, route, kit) {
  const recipes = (recipe.recipes || []).map(name => [name, name]);
  const controls = h('div', { class: 'controls' },
    split.hashes.length > 1 ? picker('Split', 'hash', split.hashes.map(hash => [hash, hash]), split.hash, route) : null,
    picker('Recipe', 'recipe', recipes, recipe.name, route),
    split.hash ? chip(`split ${split.hash} · salt ${split.integrity.salt} · ${trajectories(split)}`, 'mono') : null,
    recipe.examples ? chip(`examples ${recipe.examples.hash} · built on split ${recipe.examples.split_hash}`, recipe.examples.split_hash === split.hash ? 'mono' : 'warn') : null);
  return [
    h('p', { class: 'lede' }, 'Is the split leak-free and frozen, could source identity alone explain this recipe\'s contrast, and which metrics can each test set honestly report?'),
    controls,
    split.integrity ? [tiles(split), ...split.problems.map(problem => h('p', { class: 'error' }, problem))] : empty(split.missing),
    h('div', { class: 'lab-grid two' },
      pane(['Training mix and its source confound ', h('span', { class: 'note' }, recipe.name)], mix(recipe)),
      pane('Test commands seen verbatim in train', split.overlap ? chart(kit, split.overlap.chart, 'Bars: share of each source\'s test commands seen verbatim in train') : empty(split.missing),
        h('p', { class: 'note' }, 'Salt stability and manifest diffs stay as command-line output.'))),
    pane(['What each test set can report ', h('span', { class: 'note' }, '✓ admissible · "at ~k FP": too few negatives for that rate, so the cell reads the TPR at k false positives')], report(recipe)),
    recipe.examples ? h('p', { class: 'note' }, `${fmt(recipe.examples.examples)} examples, every test set and eval_only pool together · tokens median ${fmt(recipe.examples.tokens.median)} · p90 ${fmt(recipe.examples.tokens.p90)} · max ${fmt(recipe.examples.tokens.max)}${recipe.examples.tokens.estimate ? ' (characters / 4)' : ''} · ${shortId(recipe.examples.hash)}`) : null,
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-splits', {
    urls: (r, mode) => {
      const hash = textParam(r.params, 'hash');
      return {
        split: `/api/lab/splits?mode=${mode}${hash ? '&hash=' + encodeURIComponent(hash) : ''}`,
        recipe: '/api/lab/recipe/' + encodeURIComponent(textParam(r.params, 'recipe', 't2-mb')),
      };
    },
    draw,
  });
}
