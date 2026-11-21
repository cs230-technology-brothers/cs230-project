import { useMemo } from "react";
import { useEvents, type S } from "../api/queries";
import { count, modelVersion, stat } from "../lib/format";
import {
  aiLikeCounts,
  BAND_CLS,
  BAND_LABEL,
  NO_BAND_LABEL,
  sessionLikelihood,
  type Band,
  type NoBand,
  type SessionLikelihood,
  type SessionStats,
} from "../lib/likelihood";
import { Shape } from "./bits";
import { Toggletip } from "./Toggletip";

// Glossary names (DESIGN.md); the statistic's own name is technical detail.
const TRIGGER_LABEL = {
  rolling: "Sustained AI-like commands",
  cusum: "AI-like activity building up",
  scrub_evasion: "Redaction blocked commands",
} as const;

export function triggerLabel(t: keyof typeof TRIGGER_LABEL): string {
  return TRIGGER_LABEL[t];
}

/** The band as shape plus label, or the plain reason there is none. */
export function BandLabel({ lk }: { lk: SessionLikelihood }) {
  if ("none" in lk) return <span className="none">{NO_BAND_LABEL[lk.none]}</span>;
  return (
    <span className={`band band--${BAND_CLS[lk.band]}`}>
      <Shape cls={BAND_CLS[lk.band]} />
      {BAND_LABEL[lk.band]}
    </span>
  );
}

/** The raw session statistics behind a band, for the toggletip. */
export function StatLines({ stats, lk }: { stats: SessionStats; lk: SessionLikelihood }) {
  return (
    <>
      <span className="tip__line">
        Sustained AI-like commands (rolling mean): peak {stat(stats.rolling_max ?? null)}, alert
        level {stat(stats.rolling_threshold ?? null)}
      </span>
      <span className="tip__line">
        AI-like activity building up (CUSUM): peak {stat(stats.cusum_max ?? null)}, alert level{" "}
        {stat(stats.cusum_threshold ?? null)}
      </span>
      {"band" in lk && lk.margin !== null && (
        <span className="tip__line">
          Margin past the alert level: {stat(lk.margin)} (Likely from 0.25, Very likely from 0.50)
        </span>
      )}
      <span className="tip__line">
        {stats.n_kept ?? 0} commands scored
        {stats.n_min != null ? `, at least ${String(stats.n_min)} needed` : ""}
      </span>
    </>
  );
}

/**
 * A list row's AI likelihood: band label first, raw numbers behind a toggletip. A redaction-blocked alert is not model
 * evidence and says so.
 */
export function LikelihoodCell({
  score,
  aRef,
  ended,
  nEvents,
  quarantined = 0,
  trigger,
}: {
  score: S["SessionScore"] | null;
  aRef: number | null | undefined;
  ended: boolean;
  nEvents: number;
  quarantined?: number;
  trigger?: S["AlertItem"]["trigger"];
}) {
  if (trigger === "scrub_evasion") {
    return <span className="none">{quarantined} commands withheld, not scored</span>;
  }
  const lk = sessionLikelihood(score, { aRef, ended, nEvents });
  if ("none" in lk || !score) return <BandLabel lk={lk} />;
  return (
    <Toggletip label={<BandLabel lk={lk} />} className="tt__btn--band">
      <StatLines stats={score} lk={lk} />
    </Toggletip>
  );
}

// The AI bands read on from the band label: "Very likely" + " an AI agent ran these commands."
const VERDICT_SENTENCE: Record<Band, string> = {
  very_likely: "an AI agent ran these commands.",
  likely: "an AI agent ran these commands.",
  unclear: "Some commands look AI-written, but the pattern is not clear.",
  unlikely: "These commands look typed by a person.",
};

const NO_BAND_SENTENCE: Record<NoBand, string> = {
  too_short: "Too few commands to judge whether a person or an AI agent ran them.",
  not_enough_yet: "Not enough commands yet to judge.",
  scoring: "The commands are still being analysed.",
  uncalibrated: "This model is not tuned yet, so it does not judge sessions.",
};

/**
 * "34 of 40 commands look AI-written · AI-like activity flagged at command 2". Shares the timeline's events query;
 * null until every command is loaded, so the counts are never partial. `onset` is the server's `activity.onset_seq`,
 * the command the strip marks, so the sentence and the strip cannot disagree.
 */
export function useActivityLine(
  sessionId: number | undefined,
  release: S["ReleaseRef"] | null | undefined,
  onset: number | null | undefined,
): string | null {
  const q = useEvents(sessionId ?? 0, false);
  const events = useMemo(() => q.data?.pages.flatMap((p) => p.items) ?? [], [q.data]);
  const first = q.data?.pages[0];
  if (!first || q.hasNextPage) return null;
  const { scored, aiLike } = aiLikeCounts(
    events,
    first.command_thresholds ?? release?.thresholds?.commands ?? null,
  );
  if (scored === 0) return null;
  const parts = [`${aiLike} of ${count(scored, "command")} look AI-written`];
  if (onset !== null && onset !== undefined) {
    parts.push(`AI-like activity flagged at command ${onset}`);
  }
  return parts.join(" · ");
}

/** The plain verdict sentence at the top of a detail page. */
export function VerdictSentence({
  lk,
  trigger,
  activity,
}: {
  lk: SessionLikelihood;
  trigger?: S["AlertItem"]["trigger"];
  activity?: string | null;
}) {
  if (trigger === "scrub_evasion") {
    return (
      <p className="verdict-line">
        Some commands could not be safely redacted on the host and were held back. Review the host.
      </p>
    );
  }
  return (
    <p className="verdict-line">
      {"band" in lk ? (
        <>
          <BandLabel lk={lk} /> {VERDICT_SENTENCE[lk.band]}
        </>
      ) : (
        NO_BAND_SENTENCE[lk.none]
      )}
      {activity && <span className="verdict-line__activity"> · {activity}</span>}
    </p>
  );
}

/** Plain-language note on what preliminary tuning means for false alarms. */
export function tuningText(cal: S["CalibrationSummary"] | null | undefined): string {
  if (!cal) return "This model has no tuning yet: it analyses commands but opens no alerts.";
  if (!cal.provisional) return "Tuned on a held-out set of human sessions.";
  const n = cal.fa_n;
  const upper = cal.fa_upper95;
  return [
    `Tuned on a small test set${n !== null ? ` (${count(n, "human session")})` : ""}.`,
    upper !== null && upper >= 0.05
      ? `With so few tests, up to ${Math.round(upper * 100)}% of human sessions could still alert.`
      : "Expect more false alarms than usual.",
  ].join(" ");
}

/** "Balanced v1"; no version means the default setting applied because none had been saved. */
export function policyLabel(p: S["PolicyRef"]): string {
  return p.version === null ? p.name : `${p.name} v${String(p.version)}`;
}

/** "Model 20261114 · policy Balanced v1" next to the verdict, so it is on screen without scrolling to the footer. */
export function ModelLine({
  tag,
  policy,
}: {
  tag: string | null | undefined;
  policy?: S["PolicyRef"] | null;
}) {
  return (
    <p className="summary-card__model meta" data-testid="model-line">
      Model {tag ? modelVersion(tag) : "unknown"}
      {policy ? ` · policy ${policyLabel(policy)}` : null}
    </p>
  );
}

/**
 * The one honesty line per page: which model judged this, and whether its tuning is preliminary. Numbers are in
 * Technical details.
 */
export function ModelFooter({
  tag,
  cal,
  provisional,
  policy,
}: {
  tag: string | null | undefined;
  cal: S["CalibrationSummary"] | null | undefined;
  provisional?: boolean | null;
  policy?: S["PolicyRef"] | null;
}) {
  const prelim = provisional ?? cal?.provisional ?? !cal;
  return (
    <footer className="model-footer">
      Detection model {tag ? modelVersion(tag) : "unknown"}
      {prelim ? (
        <>
          {" · "}
          <Toggletip label="Preliminary tuning" name="Preliminary tuning: what it means">
            {tuningText(cal)}
          </Toggletip>
        </>
      ) : null}
      {policy ? ` · policy ${policyLabel(policy)}` : null}
    </footer>
  );
}

/** Context signals from the capture path, in plain words. Never part of the AI score. */
export function contextText(h: S["Heuristic"]): string {
  const parts: string[] = [];
  if (h.no_tty === true) parts.push("no terminal");
  if (h.harness_names.length > 0) parts.push("agent tool seen");
  if (parts.length === 0 && h.anchor_comm) parts.push(`started by ${h.anchor_comm}`);
  return parts.join(", ") || "flagged";
}

/** Shown only when the heuristic flags something; dashed and uncoloured so it never reads as a score. */
export function ContextBadge({ h }: { h: S["Heuristic"] }) {
  if (!h.flagged) return null;
  return (
    <span className="chip-heur">
      <span className="chip-heur__k">Context signal</span>
      <span className="chip-heur__v">{contextText(h)}</span>
      <span className="sr-only"> (not part of the AI score)</span>
    </span>
  );
}
