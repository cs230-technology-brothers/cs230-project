import { useSyncExternalStore } from "react";

export type ThemePref = "system" | "light" | "dark";
export const THEME_KEY = "rogue-theme";

const LIGHT_QUERY = "(prefers-color-scheme: light)";

function systemTheme(): "light" | "dark" {
  return window.matchMedia(LIGHT_QUERY).matches ? "light" : "dark";
}

function readPref(): ThemePref {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    return stored === "light" || stored === "dark" ? stored : "system";
  } catch {
    return "system";
  }
}

/** Same attributes as the inline script in index.html, so the two never disagree. */
function apply(pref: ThemePref): void {
  const root = document.documentElement;
  root.setAttribute("data-theme", pref === "system" ? systemTheme() : pref);
  root.setAttribute("data-theme-pref", pref);
}

// One store for every control (header toggle, user-menu radios), so they never disagree either.
// Storage is the source of truth; snapshots are primitives, so reading them each render is stable.
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  const query = window.matchMedia(LIGHT_QUERY);
  query.addEventListener("change", listener);
  return () => {
    listeners.delete(listener);
    query.removeEventListener("change", listener);
  };
}

export function setThemePref(next: ThemePref): void {
  try {
    if (next === "system") localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, next);
  } catch {
    // Storage may be blocked; the choice then lasts until reload.
  }
  apply(next);
  for (const listener of listeners) listener();
}

export function useTheme() {
  const pref = useSyncExternalStore(subscribe, readPref);
  const system = useSyncExternalStore(subscribe, systemTheme);
  const resolved: "light" | "dark" = pref === "system" ? system : pref;
  return { pref, system, resolved, setPref: setThemePref };
}
