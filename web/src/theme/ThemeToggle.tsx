import { useEffect, useId, useState } from "react";
import { Icon, type IconName } from "../components/Icon";
import { useTheme, type ThemePref } from "./theme";

const NEXT: Record<ThemePref, ThemePref> = { system: "light", light: "dark", dark: "system" };
const ICON: Record<ThemePref, IconName> = { system: "monitor", light: "sun", dark: "moon" };

export function themeName(pref: ThemePref, system: "light" | "dark"): string {
  if (pref === "system") return `System (${system})`;
  return pref === "light" ? "Light" : "Dark";
}

/** Header control: one button that cycles System → Light → Dark. The menu holds the full three-way choice. */
export function ThemeToggle() {
  const { pref, system, setPref } = useTheme();
  const [hover, setHover] = useState(false);
  const [focus, setFocus] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const [announce, setAnnounce] = useState("");
  const now = themeName(pref, system);
  const next = themeName(NEXT[pref], system);
  const open = (hover || focus) && !dismissed;

  // WCAG 1.4.13: Escape hides the tooltip whether it came from hover or focus.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDismissed(true);
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <span
      className="tip-wrap"
      onPointerEnter={() => {
        setHover(true);
        setDismissed(false);
      }}
      onPointerLeave={() => {
        setHover(false);
      }}
    >
      <button
        type="button"
        className="icon-btn"
        aria-label={`Theme: ${now}. Switch to ${next}.`}
        onFocus={() => {
          setFocus(true);
          setDismissed(false);
        }}
        onBlur={() => {
          setFocus(false);
        }}
        onClick={() => {
          const to = NEXT[pref];
          setPref(to);
          setAnnounce(`Theme set to ${themeName(to, system)}.`);
        }}
      >
        <Icon name={ICON[pref]} />
      </button>
      {open && (
        <span className="tip" aria-hidden="true">
          <span>Theme: {now}</span>
          <span className="tip__sub">Switch to {next}</span>
        </span>
      )}
      <span className="sr-only" aria-live="polite">
        {announce}
      </span>
    </span>
  );
}

/** Full choice for the user menu; shares the store with the header toggle. */
export function ThemeChoice() {
  const { pref, system, setPref } = useTheme();
  const labelId = useId();
  const options: { value: ThemePref; label: string }[] = [
    { value: "system", label: "System" },
    { value: "light", label: "Light" },
    { value: "dark", label: "Dark" },
  ];
  return (
    <div className="menu-section">
      <span id={labelId} className="menu-k">
        Theme
      </span>
      <div className="theme-choice" role="radiogroup" aria-labelledby={labelId}>
        {options.map(({ value, label }) => (
          <label key={value}>
            <input
              type="radio"
              name="theme"
              value={value}
              aria-label={value === "system" ? `System (${system})` : label}
              checked={pref === value}
              onChange={() => {
                setPref(value);
              }}
            />
            <Icon name={ICON[value]} />
            {label}
          </label>
        ))}
      </div>
    </div>
  );
}
