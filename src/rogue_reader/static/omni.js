// The omnibox: a dialog that opens a run by 'source/trajectory_id', by a reader link, or by a bare trajectory_id
// (resolved through /api/find), listing the sources as the text narrows them. Shared by every page.
import { el, fetchJSON, fmt, h, toast } from './dom.js';
import { go } from './router.js';
import { encodeKey, runHref } from './url.js';

let sources = null, opener = null;
const known = () => (sources ??= fetchJSON('/api/sources').catch(e => { sources = null; toast(e.message); return []; }));

export function initOmni() {
  el('open-btn').addEventListener('click', () => openOmni());
  el('omni').addEventListener('click', e => { if (e.target.id === 'omni') closeOmni(); });
  el('omni-form').addEventListener('submit', async e => { e.preventDefault(); if (await openRun(el('omni-input').value)) closeOmni(); });
  el('omni-input').addEventListener('input', e => draw(e.target.value));
}

export async function openOmni() {
  opener = document.activeElement;
  el('omni').hidden = false;
  const input = el('omni-input');
  input.value = '';
  input.focus();
  await draw(input.value);
}

// Closing gives the focus back to what had it, when that is still on the page.
export function closeOmni() {
  if (el('omni').hidden) return;
  el('omni').hidden = true;
  if (opener instanceof HTMLElement && opener.isConnected && opener !== document.body) opener.focus({ preventScroll: true });
  opener = null;
}

async function draw(q) {
  const text = q.trim().toLowerCase().split('/')[0];
  const hits = (await known()).filter(s => !text || s.source.includes(text));
  el('omni-list').replaceChildren(...hits.slice(0, 12).map(s => h('li', null,
    h('button', { type: 'button', onclick: () => { const i = el('omni-input'); i.value = s.source + '/'; i.focus(); draw(i.value); } }, s.source + '/'),
    h('span', { class: 'hint num' }, `${fmt(s.trajectories)} runs · ${s.provenance}${s.redistribute === false ? ' · local-only' : ''}`))));
}

// Open what was typed; true when it navigated. A reader link opens as it is; 'source/id' opens when the prefix is a
// source; anything else is a bare id looked up in every source, the first holder opening and the others toasted.
export async function openRun(ref) {
  const value = String(ref ?? '').trim();
  const link = value.match(/(\/run\/[^?#\s]+)(\?[^#\s]*)?/);
  if (link) { go(link[1] + (link[2] || '')); return true; }
  if (!value) { toast('Type source/trajectory_id, or a trajectory_id'); return false; }
  const prefix = value.split('/')[0];
  if (value.includes('/') && !value.endsWith('/') && (await known()).some(s => s.source === prefix)) { go(runHref(value)); return true; }
  let found;
  try { found = await fetchJSON('/api/find/' + encodeKey(value)); } catch (e) { toast(e.message); return false; }
  if (!found.length) { toast(`No run ${value}`); return false; }
  go(runHref(found[0].source + '/' + found[0].trajectory_id));
  if (found.length > 1) toast('Also in: ' + found.slice(1).map(f => f.source).join(', '));
  return true;
}
