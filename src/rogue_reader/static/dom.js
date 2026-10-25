// DOM builders, small formatters, the toast, localStorage and fetch helpers shared by every page.

export function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === 'class') e.className = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? '' : v);
    }
  }
  append(e, kids);
  return e;
}

export function svg(tag, attrs, ...kids) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) if (v != null && v !== false) e.setAttribute(k, v);
  append(e, kids);
  return e;
}

function append(e, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
}

export const fmt = n => (n == null ? '' : Number(n).toLocaleString('en-US'));
export const plural = (n, word) => `${fmt(n)} ${word}${n === 1 ? '' : 's'}`;
export const shortId = id => (id.length > 24 ? id.slice(0, 10) + '…' + id.slice(-8) : id);
export const firstLine = text => text.split('\n').find(line => line.trim()) || '';
export const el = id => document.getElementById(id);

let timer;
// A short status message; with an action, a button beside it (undo) that stays for six seconds.
export function toast(message, action) {
  const t = el('toast');
  t.replaceChildren(message);
  if (action) t.append(h('button', { class: 'btn small', onclick: () => { t.classList.remove('show'); action.run(); } }, action.label));
  t.classList.add('show');
  clearTimeout(timer);
  timer = setTimeout(() => t.classList.remove('show'), action ? 6000 : 2200);
}

export function remember(key, value) {
  try { if (value == null) localStorage.removeItem('reader.' + key); else localStorage.setItem('reader.' + key, value); } catch { /* private window */ }
}
export function recall(key) {
  try { return localStorage.getItem('reader.' + key); } catch { return null; }
}

// JSON from the API; a failed request throws the body's `detail` (what FastAPI puts there) or the status text.
export async function fetchJSON(path, init) {
  const r = await fetch(path, init);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : body.detail ? JSON.stringify(body.detail) : r.statusText);
  return body;
}
export const postJSON = (path, body) => fetchJSON(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

const scripts = new Map();
// A classic script (an IIFE build that defines a global), appended once per src; the same promise on every call.
export function loadScript(src) {
  if (!scripts.has(src)) {
    scripts.set(src, new Promise((resolve, reject) => {
      const s = h('script', { src, onload: () => resolve(), onerror: () => { scripts.delete(src); s.remove(); reject(new Error('could not load ' + src)); } });
      document.head.append(s);
    }));
  }
  return scripts.get(src);
}

// Whether a key pressed with this element focused is text being typed, so single-letter shortcuts stay out of it.
export const isTyping = target => ['INPUT', 'TEXTAREA', 'SELECT'].includes(target?.tagName) || !!target?.isContentEditable;

export const toggleHelp = () => { el('help').hidden = !el('help').hidden; };
