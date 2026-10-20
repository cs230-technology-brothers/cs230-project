// Boot and shell: the router, the top nav with the current page marked, the filters rail, the page modules' lifecycle
// and the global keys. Each page is a module exporting title and mount(root, route) -> {update, unmount}.
import { el, h, isTyping, recall, remember, toggleHelp } from './dom.js';
import { mountRail } from './filters.js';
import { closeOmni, initOmni, openOmni } from './omni.js';
import { go, navHref, onRoute, route, start, visited } from './router.js';
import { initTheme } from './theme.js';
import { EXPLORE, buildUrl, isLab } from './url.js';
import * as commands from './commands.js';
import * as help from './help.js';
import * as labBoard from './lab-board.js';
import * as labCompare from './lab-compare.js';
import * as labErrors from './lab-errors.js';
import * as labInputs from './lab-inputs.js';
import * as labPairs from './lab-pairs.js';
import * as labShortcuts from './lab-shortcuts.js';
import * as labSplits from './lab-splits.js';
import * as provenance from './provenance.js';
import * as reader from './reader.js';
import * as runs from './runs.js';
import * as sources from './sources.js';

const PAGES = {
  home: reader, run: reader, sources, runs, commands, provenance, help,
  lab: labBoard, 'lab-splits': labSplits, 'lab-inputs': labInputs, 'lab-shortcuts': labShortcuts,
  'lab-pairs': labPairs, 'lab-compare': labCompare, 'lab-errors': labErrors,
};
const CHORDS = { s: 'sources', r: 'runs', c: 'commands', p: 'provenance', l: 'lab', h: 'help', g: 'home' }; // after g
const CHORD_MS = 1000;
const MODIFIERS = ['Shift', 'Control', 'Alt', 'Meta'];
let module = null, mounted = null, section = null, rail = null, chord = null;

function show(r) {
  const mod = PAGES[r.page];
  visited(r);
  if (mod === module) mounted.update(r);
  else {
    mounted?.unmount();
    section?.remove();
    section = null;
    module = mod;
    if (mod === reader) mounted = mod.mount(el('main'), r);
    else {
      section = h('section', { class: 'page' }, h('h1', { tabindex: -1 }, mod.title));
      el('main').append(section);
      mounted = mod.mount(section, r);
      section.firstChild.focus({ preventScroll: true });
    }
  }
  el('body').classList.toggle('with-rail', EXPLORE.includes(r.page));
  rail.update(r);
  el('annotator-wrap').hidden = r.page !== 'run';
  for (const a of document.querySelectorAll('.nav a[data-nav]')) {
    const page = a.dataset.nav;
    const here = page === r.page || (page === 'home' && r.page === 'run') || (page === 'lab' && isLab(r.page));
    if (here) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    if (EXPLORE.includes(page)) a.href = navHref(page);
  }
  if (r.page === 'home') document.title = 'Rogue reader';
  else if (r.page !== 'run') document.title = `${mod.title} · Rogue reader`; // the reader names its run itself
}

// The rail's choices go into the URL in place, without a history entry, and drop the page number.
function filtersChanged(filters) {
  const r = route(), local = new URLSearchParams(r.local);
  local.delete('page');
  go(buildUrl(r.path, filters, local), { replace: true });
}

// Global keys: Esc closes the omnibox, then the help sheet (the reader then closes its mark form); off while
// typing: / opens the omnibox, ? the sheet, g then s/r/c/p/l/h/g switches pages. A handled key is preventDefault'ed so
// the reader's own keys stay out of a chord.
function onKey(e) {
  if (MODIFIERS.includes(e.key)) return;
  const typing = isTyping(e.target);
  if (!el('omni').hidden) { if (e.key === 'Escape') { e.preventDefault(); closeOmni(); } return; }
  if (e.key === 'Escape') { if (!el('help').hidden) { e.preventDefault(); el('help').hidden = true; } return; }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  if (chord) {
    clearTimeout(chord);
    chord = null;
    const page = CHORDS[e.key];
    if (page) { e.preventDefault(); go(navHref(page)); }
    return;
  }
  if (e.key === 'g') { chord = setTimeout(() => { chord = null; }, CHORD_MS); return; }
  if (e.key === '/') { e.preventDefault(); openOmni(); return; }
  if (e.key === '?') { e.preventDefault(); toggleHelp(); }
}

function boot() {
  initTheme(el('theme-btn'));
  initOmni();
  const ann = el('annotator');
  ann.value = recall('annotator') || '';
  ann.addEventListener('change', () => remember('annotator', ann.value.trim() || null));
  el('help-btn').addEventListener('click', toggleHelp);
  rail = mountRail(el('filters'), filtersChanged);
  document.addEventListener('keydown', onKey); // before any page mounts, so the shell sees a key first
  start();
  onRoute(show);
  show(route());
}
boot();
