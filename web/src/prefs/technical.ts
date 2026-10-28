import { useSyncExternalStore } from "react";

export const TECH_KEY = "rogue-tech-inline";

function read(): boolean {
  try {
    return localStorage.getItem(TECH_KEY) === "1";
  } catch {
    return false;
  }
}

// Storage is the source of truth; the snapshot is a boolean, so reading it each render is stable.
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  window.addEventListener("storage", listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", listener);
  };
}

export function setShowTechnical(on: boolean): void {
  try {
    if (on) localStorage.setItem(TECH_KEY, "1");
    else localStorage.removeItem(TECH_KEY);
  } catch {
    // Storage may be blocked; the choice then lasts until reload.
  }
  for (const listener of listeners) listener();
}

/** Whether per-command log-odds and the R and S summary show inline, outside the Technical details drawer. */
export function useShowTechnical(): boolean {
  return useSyncExternalStore(subscribe, read);
}
