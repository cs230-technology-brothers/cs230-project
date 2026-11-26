import { Fragment, useSyncExternalStore, type ReactNode } from "react";
import { ApiError } from "../api/client";
import type { S, Severity as Sev } from "../api/queries";
import { age, prob, SEV_LABEL, stat, utc } from "../lib/format";
import { BAND_CLS, BAND_LABEL, commandBand } from "../lib/likelihood";
import { showInvisible, splitRedactions } from "../lib/redact";
import { Icon, type IconName } from "./Icon";

const SEV_LEVEL: Record<Sev, number> = { info: 1, low: 2, medium: 3, high: 4 };

/** Four pips plus the label; the label is the accessible value. */
export function Severity({ value }: { value: Sev }) {
  const on = SEV_LEVEL[value];
  return (
    <span className={`sev sev--${value}`}>
      <span className="pips" aria-hidden="true">
        {[1, 2, 3, 4].map((i) => (
          <i key={i} className={i <= on ? "on" : undefined} />
        ))}
      </span>
      {SEV_LABEL[value]}
    </span>
  );
}

// "triaged" stays the API value; analysts see "In review".
const STATUS: Record<"new" | "triaged" | "closed", { label: string; icon: IconName }> = {
  new: { label: "New", icon: "dot-filled" },
  triaged: { label: "In review", icon: "half-circle" },
  closed: { label: "Closed", icon: "check" },
};

export function Status({ value }: { value: keyof typeof STATUS }) {
  return (
    <span className={`status status--${value}`}>
      <Icon name={STATUS[value].icon} />
      {STATUS[value].label}
    </span>
  );
}

export type Cls = "ai" | "unc" | "human";

export function Shape({ cls }: { cls: Cls }) {
  return <span className={`shape shape--${cls}`} aria-hidden="true" />;
}

/**
 * One command's AI likelihood as a band ("▲ Very likely"). `raw` adds the P(AI) and the release threshold it was
 * judged against: "0.9981 · alert at 0.9964".
 */
export function CommandBand({
  p,
  verdict,
  thresholds,
  raw = false,
  logodds,
}: {
  p: number;
  verdict: "ai" | "lean_ai" | "human" | null;
  thresholds: S["Thresholds"] | null;
  raw?: boolean;
  logodds?: number | null;
}) {
  const band = commandBand(p, verdict, thresholds);
  let thr = "";
  if (thresholds) {
    thr =
      p >= thresholds.balanced
        ? ` · alert at ${prob(thresholds.alert)}`
        : ` · balanced at ${prob(thresholds.balanced)}`;
  }
  return (
    <span className={`score score--${band ? BAND_CLS[band] : "unc"}`}>
      {band && <Shape cls={BAND_CLS[band]} />}
      <span className="score__label">{band ? BAND_LABEL[band] : "Not judged"}</span>
      {raw && (
        <span className="score__thr">
          {logodds != null && `log-odds ${stat(logodds)} · P(AI) `}
          {prob(p)}
          {thr}
        </span>
      )}
    </span>
  );
}

/** Unix user: "root" is marked with a shield, since it changes what a session can do. */
export function UserLabel({ u }: { u: S["SessionUser"] }) {
  if (u.uid === null) return <span className="none">unknown user</span>;
  if (u.uid === 0) {
    return (
      <span className="user-root">
        <Icon name="shield" />
        root
      </span>
    );
  }
  return <span>uid {u.uid}</span>;
}

/** Replay hosts feed recorded sessions for testing; their alerts are not real activity. */
export function TestBadge() {
  return (
    <span className="tag tag--test" title="Replayed test data, not live activity">
      Test
    </span>
  );
}

const CLOCK_MS = 30_000;
let clockNow = Date.now();
let clockTimer: ReturnType<typeof setInterval> | undefined;
const clockListeners = new Set<() => void>();

function subscribeClock(listener: () => void): () => void {
  clockListeners.add(listener);
  clockNow = Date.now(); // a first subscriber after a quiet spell must not start from a stale reading
  clockTimer ??= setInterval(() => {
    clockNow = Date.now();
    clockListeners.forEach((l) => {
      l();
    });
  }, CLOCK_MS);
  return () => {
    clockListeners.delete(listener);
    if (clockListeners.size === 0) {
      clearInterval(clockTimer);
      clockTimer = undefined;
    }
  };
}

/** One shared clock that ticks every 30 s while any relative time is mounted, so "5 min ago" does not freeze. */
function useNow(): number {
  return useSyncExternalStore(subscribeClock, () => clockNow);
}

/**
 * "9 h ago" with the full UTC time for screen readers, and visible on keyboard focus of the row
 * (`tr:focus-within .when__full`), so it never depends on hover.
 */
export function RelTime({ iso, now }: { iso: string; now?: number }) {
  const clock = useNow();
  return (
    <time className="when" dateTime={iso} title={utc(iso)}>
      <span>{age(iso, now ?? clock)}</span>
      <span className="when__full"> {utc(iso)}</span>
    </time>
  );
}

function Redaction({ kind, text }: { kind: string; text: string }) {
  return (
    <span className="redact" title={`Redacted on the host before upload: ${kind}`}>
      {text}
    </span>
  );
}

/** Untrusted command text: React text nodes only, one block per source line, placeholders styled by splitting. */
export function CommandText({ text }: { text: string }) {
  return (
    <code>
      {text.split("\n").map((line, i) => (
        <span className="ln" key={i}>
          {splitRedactions(showInvisible(line)).map((p, j) =>
            "redacted" in p ? (
              <Redaction key={j} kind={p.redacted} text={p.text} />
            ) : (
              <Fragment key={j}>{p.text}</Fragment>
            ),
          )}
        </span>
      ))}
    </code>
  );
}

const ERROR_TEXT: Record<string, string> = {
  not_found: "it does not exist or was purged",
  forbidden: "your account may not do this",
  rate_limited: "too many requests; wait a moment",
  invalid_transition: "the alert changed meanwhile; reload it",
  invalid_assignee: "that person is disabled or no longer exists",
  preview_busy: "another preview is running; try again in a few seconds",
  preview_timeout: "the check took too long; narrow the conditions or try again in 30 seconds",
  pattern_needs_scope: "command text alone could match on any host; add a host, group or user ID",
  no_calibration: "the model has no calibration to preview against",
  other_calibration: "it was made for another model calibration",
  hash_mismatch: "its stored values no longer match their checksum",
  invalid_policy: "its values are no longer valid",
  name_taken: "that name is already used",
  too_many_groups: "the limit of 200 groups is reached",
  group_not_empty: "the group still has hosts; move them out first",
  group_not_found: "the group does not exist any more",
  no_override: "the group has no override of its own",
  too_many_rules: "the limit of 200 rules is reached",
  unknown_host: "that host does not exist",
  unknown_group: "that group does not exist",
  invalid_request: "the server refused the values",
};

export function describeError(error: unknown): string {
  if (error instanceof ApiError) {
    const why = error.code ? ERROR_TEXT[error.code] : undefined;
    return why ? `${why} (HTTP ${error.status})` : `the server returned ${error.status}`;
  }
  return "the server could not be reached";
}

/** Inline error above the affected content: plain cause plus the next step. */
export function ErrorNotice({
  what,
  error,
  retry,
}: {
  what: string;
  error: unknown;
  retry?: () => void;
}) {
  return (
    <div className="notice notice--row" role="alert">
      <span>
        Couldn't load {what}: {describeError(error)}.
      </span>
      {retry && (
        <button type="button" className="btn btn--sm" onClick={retry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Facts({ children }: { children: ReactNode }) {
  return <dl className="facts">{children}</dl>;
}

export function Fact({ k, children }: { k: string; children: ReactNode }) {
  return (
    <>
      <dt>{k}</dt>
      <dd>{children}</dd>
    </>
  );
}
