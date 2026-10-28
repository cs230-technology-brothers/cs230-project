import type { PolicyValues, PresetName, S } from "../../../api/queries";

export const BASIS_LABEL: Record<S["PresetInfo"]["basis"], string> = {
  calibrated: "Tuned on test data",
  estimated: "Estimated",
  custom: "Custom values",
};

export const PRESET_LABEL: Record<PresetName, string> = {
  sensitive: "Sensitive",
  balanced: "Balanced",
  conservative: "Conservative",
};

/** The preset's own alert delay when the server measured it, else its minimum command count. */
export function alertsAfter(p: S["PresetInfo"]): number {
  return p.metrics?.alert_delay_commands ?? p.values.n_min;
}

export type NumberKey = "k" | "n_min" | "T_R" | "h" | "kappa" | "b1" | "b2" | "b3";
export type SwitchKey = "rolling" | "cusum" | "scrub_evasion";

/** The editable form: numbers stay text while typing so "-" or "1." are not rewritten. */
export type Draft = Record<NumberKey, string> & Record<SwitchKey, boolean>;

export function toDraft(v: PolicyValues): Draft {
  const [b1, b2, b3] = v.bands;
  return {
    k: String(v.k),
    n_min: String(v.n_min),
    T_R: String(v.T_R),
    h: String(v.h),
    kappa: String(v.kappa),
    b1: String(b1),
    b2: String(b2),
    b3: String(b3),
    rolling: v.rolling,
    cusum: v.cusum,
    scrub_evasion: v.scrub_evasion,
  };
}

const INTEGERS: NumberKey[] = ["k", "n_min"];
const NUMBER_KEYS: NumberKey[] = ["k", "n_min", "T_R", "h", "kappa", "b1", "b2", "b3"];

/** Values from the form, or the first text that is not a number (a local error, never sent). */
export function fromDraft(
  d: Draft,
):
  | { values: PolicyValues; errors?: undefined }
  | { values?: undefined; errors: Partial<Record<NumberKey, string>> } {
  const errors: Partial<Record<NumberKey, string>> = {};
  const n = {} as Record<NumberKey, number>;
  for (const key of NUMBER_KEYS) {
    const text = d[key].trim();
    const value = text === "" ? Number.NaN : Number(text);
    if (!Number.isFinite(value)) errors[key] = "Enter a number.";
    else if (INTEGERS.includes(key) && !Number.isInteger(value))
      errors[key] = "Enter a whole number.";
    else n[key] = value;
  }
  if (Object.keys(errors).length > 0) return { errors };
  return {
    values: {
      k: n.k,
      n_min: n.n_min,
      T_R: n.T_R,
      h: n.h,
      kappa: n.kappa,
      bands: [n.b1, n.b2, n.b3],
      rolling: d.rolling,
      cusum: d.cusum,
      scrub_evasion: d.scrub_evasion,
    },
  };
}

export function sameValues(a: PolicyValues, b: PolicyValues): boolean {
  return (
    a.k === b.k &&
    a.n_min === b.n_min &&
    a.T_R === b.T_R &&
    a.h === b.h &&
    a.kappa === b.kappa &&
    a.rolling === b.rolling &&
    a.cusum === b.cusum &&
    a.scrub_evasion === b.scrub_evasion &&
    a.bands.length === b.bands.length &&
    a.bands.every((x, i) => x === b.bands[i])
  );
}

export function fmt(n: number): string {
  return String(Math.round(n * 1000) / 1000);
}

/** Labelled values for a read-only view, in the order of the Advanced form. */
export function valueRows(v: PolicyValues): [string, string][] {
  const on = (b: boolean) => (b ? "On" : "Off");
  return [
    ["Commands before alerting", String(v.n_min)],
    ["Window size", String(v.k)],
    ["Sustained-activity threshold", fmt(v.T_R)],
    ["Build-up threshold", fmt(v.h)],
    ["Drift", fmt(v.kappa)],
    ["Severity bands", v.bands.map(fmt).join(" / ")],
    ["Sustained activity", on(v.rolling)],
    ["Build-up", on(v.cusum)],
    ["Redaction blocked commands", on(v.scrub_evasion)],
  ];
}
