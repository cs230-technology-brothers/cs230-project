import { Fragment, type ReactNode } from "react";
import { ApiError } from "../api/client";
import type { S, Severity as Sev } from "../api/queries";
import { prob, SEV_LABEL } from "../lib/format";
import { splitRedactions } from "../lib/redact";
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

const VERDICT: Record<"ai" | "lean_ai" | "human", { cls: Cls; label: string }> = {
  ai: { cls: "ai", label: "AI" },
  lean_ai: { cls: "unc", label: "Lean AI" },
  human: { cls: "human", label: "Human" },
};

/**
 * One command's P(AI) with the release threshold it was judged against, always visible:
 * "▲ AI 0.9981 ≥ alert 0.9964". Without thresholds there is no class, only the number.
 */
export function CommandScore({
  p,
  verdict,
  thresholds,
}: {
  p: number;
  verdict: "ai" | "lean_ai" | "human" | null;
  thresholds: S["Thresholds"] | null;
}) {
  const v = verdict ? VERDICT[verdict] : null;
  let thr: string;
  if (!thresholds) thr = "no threshold";
  else if (verdict === "ai") thr = `≥ alert ${prob(thresholds.alert)}`;
  else if (verdict === "lean_ai") thr = `< alert ${prob(thresholds.alert)}`;
  else thr = `< balanced ${prob(thresholds.balanced)}`;
  return (
    <span className={`score score--${v?.cls ?? "unc"}`}>
      {v && <Shape cls={v.cls} />}
      {v && <span className="score__label">{v.label}</span>}
      <span className="score__num">{prob(p)}</span>
      <span className="score__thr">{thr}</span>
    </span>
  );
}

/** The capture-path heuristic: dashed, never score-coloured, never inside a score. */
export function HeuristicChip({ h }: { h: S["Heuristic"] }) {
  return (
    <span className="chip-heur">
      <span className="chip-heur__k">Heuristic, not model</span>
      <span className="chip-heur__v">{h.summary ?? (h.flagged ? "flagged" : "None")}</span>
    </span>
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
          {splitRedactions(line).map((p, j) =>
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
