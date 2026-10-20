// The Lab's Decision Board (/lab): rogue_eval's verdict on each of the thirteen pre-registered decisions in due order,
// read-only, with the decisions to take this week and the command that writes their evidence; spend, the sealed test
// set and the experiments registered. Decisions are recorded with `just decide <id> --record`, never from here.
import { fmt, h, plural } from './dom.js';
import { chip, command, grid, pane, screen, status, tile } from './lab.js';

export const title = 'Decision Board';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const day = iso => `${MONTHS[Number(iso.slice(5, 7)) - 1]} ${Number(iso.slice(8, 10))}`;

function details(item) {
  return h('details', { class: 'rules' }, h('summary', null, h('b', null, item.title)),
    item.note ? h('p', { class: 'note' }, item.note) : null,
    h('p', { class: 'note' }, 'Options: ', item.options.join(' · ')),
    h('ul', null, ...item.rules.map(rule => h('li', null, rule.text, ' ', ...rule.source.map(source => chip(source, 'src')), rule.check ? chip('checked: ' + rule.check, 'dim') : chip('judged by people', 'dim')))),
    item.evidence.length ? h('p', { class: 'note' }, 'Evidence: ', item.evidence.join(', ')) : null,
    ...item.warnings.map(warning => h('p', { class: 'warn-text' }, warning)),
    // a rule note (option "-") says the decision's rule changed; it records nothing and leaves the decision open
    ...item.log.map(entry => h('p', { class: 'note' }, entry.rule_note
      ? `Rule changed ${entry.date} by ${entry.by || '?'}: ${entry.note || ''}`
      : `Recorded ${entry.date} by ${entry.by || '?'}: ${entry.option || ''}`)),
    h('p', { class: 'note' }, 'Screens: ', item.screens.join(', ')));
}

function card(entry) {
  return h('div', { class: 'cardlet' },
    h('b', null, `${entry.ids.join(' ')} · ${entry.titles.join('; ')}, ${day(entry.due)}`),
    ...entry.items.map(item => h('span', { class: 'note' }, h('b', null, item.id), ' ', status(item.status), ' ', item.detail)),
    command(entry.command),
    entry.hint ? h('span', { class: 'note' }, 'then ', entry.hint) : null,
    entry.href ? h('a', { class: 'btn small', href: entry.href }, 'Open the next unmarked step ›') : null);
}

function draw({ board }) {
  const open = board.decisions.filter(item => !item.recorded).length;
  const table = grid([
    { label: '#', cls: 'mono', cell: item => item.id },
    { label: 'Due', cls: 'mono nw', cell: item => item.due.map(day).join(', ') },
    { label: 'Decision', cell: details },
    { label: 'Evidence in', cell: item => h('span', { class: 'detail' + (item.status === 'no evidence' ? ' muted' : '') }, item.detail) },
    { label: 'Verdict', cls: 'nw', cell: item => status(item.status) },
  ], board.decisions, { label: 'Decisions in due order' });
  const spend = board.spend, sealed = board.sealed[0], experiments = board.experiments;
  return [
    h('p', { class: 'lede' }, 'Which decisions are due this week, whether their evidence is in, and what the pre-registered rule says. The rules live in decisions/gates.toml (frozen ' + board.frozen_on + '); verdicts come from rogue_eval.gates as of ' + board.today + '.'),
    h('div', { class: 'lab-grid board' },
      pane(['Decisions ', h('span', { class: 'note' }, `in due order · ${open} open`)], table),
      h('div', { class: 'stack' },
        pane('Decide this week', ...(board.this_week.length ? board.this_week.map(card) : [h('p', { class: 'note' }, 'Nothing is due in the next seven days.')])),
        h('p', { class: 'note' }, 'Record a decision with ', command('just decide D4 --record --option "..."'), '; it appends to decisions/log.md with the experiment ids and the git sha.'))),
    h('div', { class: 'tiles' },
      tile('Spend', `$${spend.spent.toFixed(2)}`, `guard at $${spend.limit.toFixed(2)} · ${spend.gpu_h.toFixed(1)} GPU-h · ${plural(spend.runs, 'paid run')}`, spend.spent > spend.limit ? 'fail' : 'info'),
      sealed ? tile(sealed.name, sealed.written ? 'sealed' : 'not written', `opens ${sealed.unseal_on}${sealed.sha256 ? ' · sha256 ' + sealed.sha256.slice(0, 12) : ''}`) : null,
      tile('Experiments registered', fmt(experiments.total), experiments.pilot ? `${fmt(experiments.pilot)} pilot imports` : Object.entries(experiments.by_kind).map(([kind, n]) => `${n} ${kind}`).join(' · ') || 'none yet')),
  ];
}

export function mount(root, route) {
  return screen(root, route, 'lab', { urls: () => ({ board: '/api/lab/decisions' }), draw });
}
