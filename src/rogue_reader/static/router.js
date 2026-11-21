// History-API router: the current Route built from the location, navigation that tells the shell, popstate, and
// same-origin link interception, so every internal <a href="/..."> switches pages without a reload.
import { EXPLORE, PAGE_PATHS, buildUrl, parsePath, splitParams } from './url.js';

let onChange = () => {};
const here = () => location.pathname + location.search;

// {page, run, path, params, filters, local, href}: page is one of home/run/sources/runs/commands/provenance/help,
// run the 'source/id' of a run page, filters the shared filters, local the page's own parameters.
export function route() {
  const { page, run } = parsePath(location.pathname);
  const params = new URLSearchParams(location.search);
  const { filters, local } = splitParams(params);
  return { page, run, path: location.pathname, params, filters, local, href: here() };
}

const notify = () => onChange(route());

// Change the URL and tell the shell; replace mirrors a control without a history entry. The reader's own focus
// mirroring calls history.replaceState directly, which tells nobody.
export function go(href, { replace = false } = {}) {
  if (href === here()) return;
  history[replace ? 'replaceState' : 'pushState'](null, '', href);
  notify();
}

export function onRoute(fn) { onChange = fn; }

export function start() {
  window.addEventListener('popstate', notify);
  document.addEventListener('click', e => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target instanceof Element ? e.target.closest('a[href]') : null;
    if (!a || a.target || a.hasAttribute('download')) return;
    const href = a.getAttribute('href');
    if (!href.startsWith('/') || href.startsWith('//') || href.startsWith('/api/') || href.startsWith('/static/')) return;
    e.preventDefault();
    go(href);
  }, true);
}

// Where the top nav points: an exploring page's last address, controls and all, so the nav takes a reader back to the
// list they came from; the other exploring pages get the shared filters alone, and Reader and Help are bare. A filter
// change on any exploring page drops the remembered addresses, so the filters always win.
let explored = {}, last = {};
export function visited(r) {
  if (!EXPLORE.includes(r.page)) return;
  if (buildUrl('/', r.filters) !== buildUrl('/', explored)) last = {};
  explored = r.filters;
  last[r.page] = r.href;
}
export const exploredFilters = () => explored;
export const navHref = page => (EXPLORE.includes(page) ? last[page] ?? buildUrl(PAGE_PATHS[page], explored) : PAGE_PATHS[page]);
