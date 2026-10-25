import { useCallback, useEffect, useState } from "react";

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

export function useTheme() {
  const [pref, setPrefState] = useState<ThemePref>(readPref);
  const [system, setSystem] = useState(systemTheme);

  useEffect(() => {
    const query = window.matchMedia(LIGHT_QUERY);
    const onChange = () => {
      setSystem(systemTheme());
    };
    query.addEventListener("change", onChange);
    return () => {
      query.removeEventListener("change", onChange);
    };
  }, []);

  const setPref = useCallback((next: ThemePref) => {
    try {
      if (next === "system") localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, next);
    } catch {
      // Storage may be blocked; the choice then lasts until reload.
    }
    apply(next);
    setPrefState(next);
  }, []);

  return { pref, system, setPref };
}
