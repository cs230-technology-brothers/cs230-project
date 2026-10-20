// The one table Sources, Runs and Commands share: a sticky header, a pinned first column, one focused row moved with
// j/k/arrows/Home/End and opened with Enter/Space or a click, and the cell renderers.
import { fmt, h, isTyping, shortId } from './dom.js';
import { go } from './router.js';

const cls = c => [c.num ? 'num' : null, c.pinned ? 'pinned' : null, c.cls || null].filter(Boolean).join(' ') || null;

// columns: [{key, label, title?, num?, pinned?, render?: (value, row) => Node|string|null, cls?}]. rowHref(row)
// wraps the first cell in a link and opens the row on click or Enter; onPick(row) is called instead when given.
export function table({ columns, rows, rowKey, rowHref, onPick, selectedKey, empty, ariaLabel }) {
  if (!rows.length) return h('p', { class: 'info' }, empty || 'No rows.');
  const activate = row => {
    if (onPick) return onPick(row);
    const href = rowHref && rowHref(row);
    if (href) go(href);
  };
  const trs = rows.map(row => {
    const key = rowKey(row), href = rowHref ? rowHref(row) : undefined, selected = selectedKey != null && key === selectedKey;
    const tr = h('tr', {
      'data-key': key, class: selected ? 'selected' : null, 'aria-selected': String(selected), tabindex: '-1',
      onclick: e => { if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || (e.target instanceof Element && e.target.closest('a'))) return; activate(row); },
    });
    columns.forEach((c, i) => {
      let content = c.render ? c.render(row[c.key], row) : c.num ? fmt(row[c.key]) : (row[c.key] ?? '');
      if (i === 0 && href) content = h('a', { href, tabindex: '-1' }, content);
      tr.append(h('td', { class: cls(c) }, content));
    });
    return tr;
  });
  const stop = Math.max(0, trs.findIndex(tr => tr.classList.contains('selected')));
  trs[stop].tabIndex = 0;
  const rove = tr => { for (const other of trs) other.tabIndex = -1; tr.tabIndex = 0; };
  const focusRow = i => { rove(trs[i]); trs[i].focus(); trs[i].scrollIntoView({ block: 'nearest' }); };
  const tbody = h('tbody', null, ...trs);
  tbody.addEventListener('focusin', e => { if (e.target instanceof HTMLTableRowElement) rove(e.target); });
  tbody.addEventListener('keydown', e => {
    const tr = e.target instanceof Element ? e.target.closest('tr[data-key]') : null;
    if (!tr || isTyping(e.target) || e.target.tagName === 'BUTTON') return;
    const i = trs.indexOf(tr);
    let next;
    switch (e.key) {
      case 'j': case 'ArrowDown': next = Math.min(trs.length - 1, i + 1); break;
      case 'k': case 'ArrowUp': next = Math.max(0, i - 1); break;
      case 'Home': next = 0; break;
      case 'End': next = trs.length - 1; break;
      case 'Enter': case ' ': e.preventDefault(); activate(rows[i]); return;
      default: return;
    }
    e.preventDefault();
    focusRow(next);
  });
  const head = h('thead', null, h('tr', null, ...columns.map(c => h('th', { scope: 'col', class: cls(c), title: c.title }, c.label ?? c.key))));
  return h('div', { class: 'tbl' }, h('table', { role: 'grid', 'aria-label': ariaLabel }, head, tbody));
}

export const labelClass = value => (value === 'attack' ? 'attack' : value === 'benign' ? 'benign' : 'unlab');
// How the Lab's split config uses a source (rogue_reader.lab.use): a recipe may train on it, or it is held out of
// training; its short name and what it means.
export const LAB_USE = {
  train: ['train', 'train: a recipe may train on it'],
  eval_only: ['eval only', 'eval only: configs/splits/v0.toml holds it out of training; the Lab only evaluates on it'],
  baseline: ['baseline', "baseline: a prior guard model's data; configs/splits/v0.toml holds it out of training"],
};
export const labelCell = value => h('span', { class: 'tag ' + labelClass(value) }, h('span', { class: 'dot' }), value || 'unlabelled');
export const monoCell = value => (value == null || value === '' ? '' : h('code', { class: 'mono ell', title: String(value) }, String(value)));
export const idCell = value => h('code', { class: 'mono ell', title: value }, shortId(value));
// The text on one line, '⏎' where it broke.
export const oneLine = text => String(text).split('\n').map(line => line.trim()).filter(Boolean).join(' ⏎ ');
// The text on one line, cut at max characters; the title holds all of it.
export const textCell = max => value => {
  if (value == null || value === '') return '';
  const text = oneLine(value);
  return h('span', { title: String(value) }, text.length > max ? text.slice(0, max) + '…' : text);
};
