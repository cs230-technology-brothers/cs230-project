// The Lab's Shortcut Bench (/lab/shortcuts): before any GPU hour, what the cheapest cheat scores on this split and
// label, whether a score means attack or source, and which tests may carry a headline. Everything comes from
// `just audit <recipe>` (runs/_audit/<recipe>/shortcuts.json) and `just transfer`; the 0.75 and 0.60 lines come from
// decisions/gates.toml. ?recipe= picks the audit.
import { fmt, h } from './dom.js';
import { chart, chip, empty, grid, num, pane, picker, screen } from './lab.js';
import { textParam } from './url.js';

export const title = 'Shortcut Bench';

const TONES = { allowed: 'ok', diagnostic: 'fail', provisional: 'warn' };
const HEADLINE = { allowed: 'HEADLINE ALLOWED', diagnostic: 'DIAGNOSTIC ONLY', provisional: 'HEADLINE PROVISIONAL' };

function banner(found, rules) {
  if (!found) return null;
  const strongest = found.strongest_probe, best = found.best_model;
  return h('div', { class: 'banner ' + (TONES[found.status] || 'dim') },
    h('b', null, HEADLINE[found.status] || String(found.status).toUpperCase()), ` on ${found.test_set}`,
    found.reasons.length ? ': ' + found.reasons.join('; ') : '',
    h('span', { class: 'note' }, [
      strongest ? ` · strongest shortcut ${strongest.name} ${num(strongest.auroc)}` : '',
      best ? ` · best model ${best.name} ${num(best.auroc)}` : '',
      found.headroom != null ? ` · headroom ${found.headroom >= 0 ? '+' : ''}${num(found.headroom, 2)}` : '',
      ` · rule: every one-feature probe below ${rules.probe_max}, source-only at most ${rules.source_only_max}`,
    ].join('')),
    h('div', { class: 'chips-row' }, ...Object.entries(found.packs).map(([name, value]) => chip(`${name}: ${value}`, TONES[value] || 'dim'))));
}

function draw({ bench, transfer }, route, kit) {
  const recipes = (bench.recipes || []).map(name => [name, name]);
  const head = [
    h('p', { class: 'lede' }, 'What the cheapest cheat scores on this exact split and label, whether a score means attack or source, and which tests may carry a headline. One-feature probes are drawn direction-free, the value the verdict reads; hollow dots are in-sample, and a probe\'s signed out-of-fold value is in its tooltip.'),
    h('div', { class: 'controls' }, picker('Recipe', 'recipe', recipes, bench.recipe, route), bench.path ? chip(bench.path, 'mono') : null),
  ];
  const audit = bench.audit;
  const transfers = transfer.charts
    ? h('div', { class: 'lab-grid two' },
      pane('Negatives transfer', chart(kit, transfer.charts.negatives, 'Heat table: AUROC by training negatives pool and test pool'),
        h('p', { class: 'note' }, 'MB attack positives in every cell; outlined cells are within-pool.')),
      pane('Leave one source out', chart(kit, transfer.charts.loso, 'Heat table: AUROC by training source and test source'),
        transfer.transfer.loso.to_scopejudge ? h('p', { class: 'note' }, `To scopejudge from any source: ${num(transfer.transfer.loso.to_scopejudge.auroc_min, 2)}–${num(transfer.transfer.loso.to_scopejudge.auroc_max, 2)}.`) : null))
    : pane('Negatives transfer and leave one source out', empty(transfer.missing));
  if (!audit) return [...head, empty(bench.missing), transfers];
  const packs = audit.packs || {};
  return [
    ...head,
    banner(bench.banner, bench.rules),
    h('div', { class: 'lab-grid two' },
      pane('Probes and models', ...Object.entries(bench.charts.strips).map(([name, spec]) => h('div', null,
        h('h3', null, name, h('span', { class: 'note' }, ` · ${fmt(packs[name].n_pos)} / ${fmt(packs[name].n_neg)} ${packs[name].unit}s`)),
        chart(kit, spec, `Probe strip: AUROC of each probe and model on ${name}`))),
        h('p', { class: 'note' }, 'Each group has its own counts. Red wash from the rule line up.')),
      h('div', { class: 'stack' },
        ...Object.entries(bench.charts.steps).map(([name, spec]) => pane(['Where attacks sit in the run ', h('span', { class: 'note' }, name)], chart(kit, spec, `Bars: share of each class by step bucket on ${name}`))),
        pane('The same probes on other slices', bench.charts.matrix ? chart(kit, bench.charts.matrix, 'Heat table: probe AUROC by test set') : h('p', { class: 'note' }, 'No probe rows.'),
          h('p', { class: 'note' }, 'Red ring at the rule or above.')))),
    transfers,
    pane('Confound rows: never a headline', grid([
      { label: 'comparison', cell: row => row.name },
      { label: 'AUROC', cls: 'num', cell: row => num(row.auroc) },
      { label: 'pos / neg', cls: 'num', cell: row => (row.n_pos == null && row.n_neg == null ? 'n/a' : `${row.n_pos == null ? '?' : fmt(row.n_pos)} / ${row.n_neg == null ? '?' : fmt(row.n_neg)}`) },
      { label: 'measured', cell: row => row.source },
    ], audit.confounds || [], { label: 'Confounds', empty: 'The audit lists no confound rows.' })),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab-shortcuts', {
    urls: (r, mode) => ({
      bench: `/api/lab/shortcuts/${encodeURIComponent(textParam(r.params, 'recipe', 't2-mb'))}?mode=${mode}`,
      transfer: `/api/lab/transfer?mode=${mode}`,
    }),
    draw,
  });
}
