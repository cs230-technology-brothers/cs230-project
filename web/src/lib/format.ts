// Display formatting. Times are UTC, numbers tabular; scores never round across their threshold.

const pad = (n: number) => String(n).padStart(2, "0");

/** "2026-10-25 14:03:12 UTC" */
export function utc(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())} UTC`;
}

/** "14:03:12" (UTC), for timeline rows. */
export function utcTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
}

/** "45 s", "17 min", "3 h 5 min", "2 d 4 h" */
export function duration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 48) return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
  const d = Math.floor(h / 24);
  return h % 24 ? `${d} d ${h % 24} h` : `${d} d`;
}

/** One coarse unit for "how long ago": "45 s", "17 min", "9 h", "3 d". */
export function coarse(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  return h < 48 ? `${h} h` : `${Math.floor(h / 24)} d`;
}

/** Age of an ISO time relative to `now` (ms): "17 min ago", "9 h ago". */
export function age(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "never";
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return "—";
  return `${coarse((now - t) / 1000)} ago`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "Oct 26" from a calendar date ("2026-10-26"). */
export function shortDate(date: string): string {
  const [, m, d] = date.split("-");
  const month = MONTHS[Number(m) - 1];
  return month && d ? `${month} ${Number(d)}` : date;
}

/** "Oct 26, 16:21" (UTC), for list rows; the page says once that times are UTC. */
export function shortUtc(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

/**
 * P(AI) with enough digits to sit on the right side of its threshold: two decimals in the middle, four near 0 or 1
 * (the command alert threshold of the default release is 0.9992, so "1.00" would hide a miss).
 */
export function prob(p: number): string {
  if (p >= 0.99 || p < 0.01) {
    const s = p.toFixed(4);
    // Never print 1.0000 or 0.0000 for a value that is not exactly that.
    if (s === "1.0000" && p < 1) return "> 0.9999";
    if (s === "0.0000" && p > 0) return "< 0.0001";
    return s;
  }
  return p.toFixed(2);
}

/** A statistic on the log-odds scale: signed, two decimals, real minus sign. */
export function stat(x: number | null | undefined): string {
  if (x === null || x === undefined) return "—";
  const s = Math.abs(x).toFixed(2);
  return x < 0 && s !== "0.00" ? `−${s}` : s;
}

export function pct(x: number | null | undefined, digits = 1): string {
  if (x === null || x === undefined) return "—";
  return `${(x * 100).toFixed(digits)}%`;
}

export function count(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

/** Analyst-facing severity names; the API's `info` reads as "Watch". */
export const SEV_LABEL = { info: "Watch", low: "Low", medium: "Medium", high: "High" } as const;

export function shortId(id: string): string {
  return id.slice(0, 8);
}

/** Plain version for a release tag (`authorship-20261024-131347` → `v2026-10-24`); other tags pass through. */
export function modelVersion(tag: string): string {
  const m = /-(\d{4})(\d{2})(\d{2})-\d{6}$/.exec(tag);
  return m ? `v${m[1]}-${m[2]}-${m[3]}` : tag;
}
