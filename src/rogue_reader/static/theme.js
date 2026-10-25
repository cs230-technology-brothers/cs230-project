// The theme setting (system, light or dark) behind the topbar button, the mode it resolves to, and change events for
// what draws in colour itself (the Provenance charts).
import { remember, toast } from './dom.js';

const dark = matchMedia('(prefers-color-scheme: dark)');
const subscribers = new Set();
let button = null;

const setting = () => document.documentElement.dataset.theme || 'system';
export const mode = () => (setting() === 'system' ? (dark.matches ? 'dark' : 'light') : setting());

// fn(mode) after every change of the resolved mode: the button, or the OS scheme while the setting is system.
export function onTheme(fn) {
  subscribers.add(fn);
  return () => subscribers.delete(fn);
}

const emit = () => { for (const fn of subscribers) fn(mode()); };

function label() {
  const cur = setting();
  button.title = 'Theme: ' + cur + ' (click to change)';
  button.textContent = cur === 'dark' ? '●' : cur === 'light' ? '○' : '◐';
}

function cycle() {
  const cur = setting(), next = cur === 'system' ? 'light' : cur === 'light' ? 'dark' : 'system';
  if (next === 'system') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = next;
  remember('theme', next === 'system' ? null : next);
  label();
  toast('Theme: ' + next);
  emit();
}

// index.html stamps data-theme from localStorage before the stylesheet loads; this wires the button to it.
export function initTheme(btn) {
  button = btn;
  label();
  btn.addEventListener('click', cycle);
  dark.addEventListener('change', () => { if (setting() === 'system') emit(); });
}
