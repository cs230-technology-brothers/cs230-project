import { useTheme, type ThemePref } from "./theme";

const OPTIONS: { value: ThemePref; label: string }[] = [
  { value: "system", label: "System" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

export function ThemeSwitch() {
  const { pref, system, setPref } = useTheme();
  return (
    <fieldset className="theme-switch">
      <legend className="sr-only">Color theme</legend>
      {OPTIONS.map(({ value, label }) => (
        <label key={value}>
          <input
            type="radio"
            name="theme"
            value={value}
            checked={pref === value}
            onChange={() => {
              setPref(value);
            }}
          />
          {label}
          {value === "system" && <span className="theme-hint">({system})</span>}
        </label>
      ))}
    </fieldset>
  );
}
