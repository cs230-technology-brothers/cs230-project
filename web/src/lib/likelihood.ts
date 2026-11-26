// AI likelihood bands (DESIGN.md "AI likelihood bands"): plain labels for the session statistic and per-command P(AI).
import type { S } from "../api/queries";

export type Band = "very_likely" | "likely" | "unclear" | "unlikely";

export const BAND_LABEL: Record<Band, string> = {
  very_likely: "Very likely",
  likely: "Likely",
  unclear: "Unclear",
  unlikely: "Unlikely",
};

/** Shape and colour class of a band: ▲ AI-like, ◆ unclear, ● human-like. */
export const BAND_CLS: Record<Band, "ai" | "unc" | "human"> = {
  very_likely: "ai",
  likely: "ai",
  unclear: "unc",
  unlikely: "human",
};

/** Why a session has no band. */
export type NoBand = "too_short" | "not_enough_yet" | "scoring" | "uncalibrated";

export const NO_BAND_LABEL: Record<NoBand, string> = {
  too_short: "Too short to judge",
  not_enough_yet: "Not enough commands yet",
  scoring: "Scoring…",
  uncalibrated: "Not judged",
};

/** The session statistic fields a band needs; SessionScore and AlertSnapshot both carry them. */
export type SessionStats = {
  n_kept?: number | null;
  n_min?: number | null;
  rolling_max?: number | null;
  rolling_threshold?: number | null;
  cusum_max?: number | null;
  cusum_threshold?: number | null;
  /** The server's own severity margin, on an alert snapshot; used as is when present. */
  margin?: number | null;
};

export type SessionLikelihood =
  { band: Band; margin: number | null; by: "rolling" | "cusum" | null } | { none: NoBand };

function bandOf(margin: number): Band {
  return margin >= 0.5 ? "very_likely" : margin >= 0.25 ? "likely" : "unclear";
}

/**
 * One band per session from the severity margin the server uses (`rogue_server.aggregate.severity`):
 * margin = (R_max − T_R) / (A_ref − T_R). ≥ 0.5 very likely, ≥ 0.25 likely, ≥ 0 unclear; a CUSUM-only crossing is
 * unclear; never reaching the alert level is unlikely. Fewer than n_min scored commands has no band.
 */
export function sessionLikelihood(
  stats: SessionStats | null,
  opts: {
    aRef: number | null | undefined;
    nMin?: number | null;
    ended: boolean;
    nEvents: number;
    /** An alert fired on these stats, so the minimum count was met even if the snapshot omits it. */
    alerted?: boolean;
  },
): SessionLikelihood {
  const nMin = stats?.n_min ?? opts.nMin ?? null;
  const kept = stats?.n_kept ?? (opts.alerted ? Infinity : 0);
  if (!stats || kept === 0) {
    if (opts.ended && (nMin === null || opts.nEvents < nMin)) return { none: "too_short" };
    // A score row with nothing kept (all quarantined or unscorable) on an ended session never gets a band: the
    // server files it under "Too short to judge", so "still scoring" would be wrong for ever.
    if (opts.ended && stats) return { none: "too_short" };
    return { none: opts.nEvents === 0 ? "not_enough_yet" : "scoring" };
  }
  if (nMin !== null && kept < nMin) return { none: opts.ended ? "too_short" : "not_enough_yet" };
  const tr = stats.rolling_threshold ?? null;
  const aRef = opts.aRef ?? null;
  const r = stats.rolling_max ?? null;
  if (stats.margin != null && tr !== null && r !== null && r >= tr) {
    return { band: bandOf(stats.margin), margin: stats.margin, by: "rolling" };
  }
  if (tr === null || aRef === null || aRef <= tr) return { none: "uncalibrated" };
  if (r !== null && r >= tr) {
    const margin = (r - tr) / (aRef - tr);
    return { band: bandOf(margin), margin, by: "rolling" };
  }
  const margin = r === null ? null : (r - tr) / (aRef - tr);
  const h = stats.cusum_threshold ?? null;
  if (h !== null && stats.cusum_max != null && stats.cusum_max >= h) {
    return { band: "unclear", margin, by: "cusum" };
  }
  return { band: "unlikely", margin, by: null };
}

/** How many scored commands are very likely AI-written; the detail pages' "34 of 40" line. */
export function aiLikeCounts(
  events: {
    kind: string;
    scoring: string;
    p_ai: number | null;
    verdict: "ai" | "lean_ai" | "human" | null;
  }[],
  thresholds: S["Thresholds"] | null,
): { scored: number; aiLike: number } {
  let scored = 0;
  let aiLike = 0;
  for (const e of events) {
    if (e.kind === "exec" || e.scoring !== "scored" || e.p_ai === null) continue;
    scored += 1;
    if (commandBand(e.p_ai, e.verdict, thresholds) === "very_likely") aiLike += 1;
  }
  return { scored, aiLike };
}

/**
 * One command's band from the release thresholds, the same split as the server's verdict (`api/release.py`). One
 * command is weak evidence, so it is never "Likely".
 */
export function commandBand(
  p: number | null,
  verdict: "ai" | "lean_ai" | "human" | null,
  thresholds: S["Thresholds"] | null,
): Band | null {
  if (verdict === "ai") return "very_likely";
  if (verdict === "lean_ai") return "unclear";
  if (verdict === "human") return "unlikely";
  if (p === null || !thresholds) return null;
  if (p >= thresholds.alert) return "very_likely";
  return p >= thresholds.balanced ? "unclear" : "unlikely";
}
