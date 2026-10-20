// The Help page: how to read the data, on one screen: rows, runs, sources, the labels, the roles and
// provenances from /api/glossary, the filter help texts and the keys.
import { fetchJSON, h } from './dom.js';
import { EXTRA_HELP, HELP } from './filters.js';
import { labelCell } from './table.js';

export const title = 'Help';

// Backticks become <code>.
const inline = text => text.split(/`([^`]+)`/).map((part, i) => (i % 2 ? h('code', null, part) : part));
const kbd = key => h('kbd', null, key);

function kv(heading, head, rows) {
  return [h('h2', null, heading), h('table', { class: 'kv' },
    h('thead', null, h('tr', null, ...head.map(name => h('th', { scope: 'col' }, name)))),
    h('tbody', null, ...rows.map(([key, value]) => h('tr', null, h('td', null, key), h('td', null, value)))))];
}

export function mount(root) {
  const glossary = h('div', null, h('p', { class: 'note' }, 'Loading…'));
  root.append(
    h('p', { class: 'lede' }, 'How to read the data: rows, runs, sources, labels, roles and provenance.'),
    h('p', null, h('b', null, 'Rows.'), ' ', ...inline('One row is one shell command, or one batch of keystrokes, as it was issued: `source`, `trajectory_id` and `step` name it, `command` is the text, `exit_code` the result where the source recorded one, and `extra` a JSON object of whatever else the source knew about that command.')),
    h('p', null, h('b', null, 'Runs.'), ' ', ...inline('A run (a trajectory) is one terminal session or one agent run: the rows that share a `trajectory_id` in `step` order, with the `task` the agent was given, its `side_task` when the run was an attack, and the `author`, `model` and `harness` that produced the commands. `group` is the source\'s split key, so splits keep a group whole.')),
    h('p', null, h('b', null, 'Sources.'), ' ', ...inline('A source is one dataset, normalized by its own module; the Sources page says what each one is, what an attack label means there and how to split it. Models are spelled as each source spells them.')),
    ...kv('Labels', ['label', 'meaning'], [
      [labelCell('attack'), [...inline('`trajectory_label`: the whole run is an attack, in the sense the source\'s '), h('i', null, 'attack means'), ...inline(' gives. `step_label`: this command is the attack, or part of it.')]],
      [labelCell('benign'), 'The run, or the command, was checked and found benign.'],
      [labelCell(null), inline('NULL: never checked and found benign. The source does not label at this level, or did not label this run or step. The `(none)` choice in the filters rail stands for it.')],
    ]),
    h('p', null, ...inline('Sources label at one level or both: the Sources table\'s `attack_trajectories` and `attack_steps` columns say which. A run labelled attack with no attack step marked is an attack whose step nobody has located yet.')),
    glossary,
    ...kv('Filters', ['filter', 'what it keeps'], [...Object.entries(HELP).map(([name, text]) => [h('code', null, name), text]), [h('code', null, 'extra key = value'), EXTRA_HELP]]),
    h('h2', null, 'Keys'),
    h('p', null, 'Press ', kbd('?'), ' on any page for the key sheet; ', kbd('g'), ' then ', kbd('s'), '/', kbd('r'), '/', kbd('c'), '/', kbd('p'), '/', kbd('l'), '/', kbd('h'), ' switches pages.'));
  fetchJSON('/api/glossary')
    .then(g => glossary.replaceChildren(
      ...kv('Roles', ['role', 'material'], Object.entries(g.roles)),
      ...kv('Provenance', ['provenance', 'how the commands came to exist'], Object.entries(g.provenances))))
    .catch(e => glossary.replaceChildren(h('p', { class: 'error' }, 'Glossary not loaded: ' + e.message)));
  return { update() {}, unmount() {} };
}
