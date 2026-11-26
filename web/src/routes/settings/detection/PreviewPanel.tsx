import { useId } from "react";
import { Link } from "react-router";
import type { S } from "../../../api/queries";
import { describeError } from "../../../components/bits";
import { count, SEV_LABEL } from "../../../lib/format";
import type { DetectionForm } from "./form";

const DAYS = [7, 30, 90];
const SEVERITIES = ["high", "medium", "low", "info"] as const;

function commands(n: number | null): string {
  return n === null ? "no alerts" : count(n, "command");
}

function Examples({ label, changed }: { label: string; changed: S["Changed"] }) {
  if (changed.count === 0) return null;
  const more = changed.count - changed.example_session_ids.length;
  return (
    <p className="preview__examples">
      {label}:{" "}
      {changed.example_session_ids.map((id, i) => (
        <span key={id}>
          {i > 0 && ", "}
          <Link to={`/sessions/${String(id)}`}>Session {id}</Link>
        </span>
      ))}
      {more > 0 && ` and ${count(more, "more session")}`}
    </p>
  );
}

function Mix({ now, candidate }: { now: S["AlertCounts"]; candidate: S["AlertCounts"] }) {
  const max = Math.max(
    1,
    ...SEVERITIES.flatMap((s) => [now.by_severity[s], candidate.by_severity[s]]),
  );
  const cell = (sev: (typeof SEVERITIES)[number], n: number) => (
    <td>
      <span className="mix">
        <span className="mix__track" aria-hidden="true">
          <span
            className={`mix__bar mix__bar--${sev}`}
            style={{ inlineSize: `${String((n / max) * 100)}%` }}
          />
        </span>
        <span className="mix__n">{n}</span>
      </span>
    </td>
  );
  return (
    <table className="preview__mix">
      <caption>Alerts by severity</caption>
      <thead>
        <tr>
          <th scope="col">Severity</th>
          <th scope="col">Current</th>
          <th scope="col">With this setting</th>
        </tr>
      </thead>
      <tbody>
        {SEVERITIES.map((sev) => (
          <tr key={sev}>
            <th scope="row">{SEV_LABEL[sev]}</th>
            {cell(sev, now.by_severity[sev])}
            {cell(sev, candidate.by_severity[sev])}
          </tr>
        ))}
        <tr>
          <th scope="row">Total</th>
          <td>{now.total}</td>
          <td>{candidate.total}</td>
        </tr>
      </tbody>
    </table>
  );
}

/** The partial-preview notice and the one-sentence result; the save dialog repeats it. */
export function ImpactHeadline({ impact }: { impact: S["Impact"] }) {
  const { added, removed } = impact;
  return (
    <>
      {impact.truncated && (
        <p className="notice" role="note">
          {impact.truncated_reason === "time_budget"
            ? "Partial preview: it stopped at its time limit, so these numbers cover only some of the sessions."
            : `Partial preview: only the newest ${impact.session_cap.toLocaleString("en-US")} sessions were compared.`}
        </p>
      )}
      {impact.compared === 0 ? (
        <p className="preview__sentence">
          No sessions in the last {count(impact.days, "day")} could be compared.
        </p>
      ) : (
        <>
          <p className="preview__sentence">
            <strong>{count(impact.candidate.total, "alert")}</strong> with this setting,{" "}
            <strong>{impact.now.total}</strong> with the current one (last{" "}
            {count(impact.days, "day")}, {count(impact.compared, "session")}).
          </p>
          <p className="meta">
            {added.count} new · {removed.count} fewer
          </p>
        </>
      )}
    </>
  );
}

function ImpactSummary({ impact }: { impact: S["Impact"] }) {
  const { added, removed, excluded } = impact;
  const changed = added.count + removed.count;
  const human =
    (impact.changed_verdicts["added"]?.human ?? 0) +
    (impact.changed_verdicts["removed"]?.human ?? 0);
  const left = [
    excluded.closed > 0 && `${count(excluded.closed, "session")} closed by analysts`,
    excluded.held > 0 &&
      `${count(excluded.held, "session")} already alerting under an earlier setting`,
    excluded.scoring > 0 && `${count(excluded.scoring, "session")} still being scored`,
  ].filter((x): x is string => x !== false);

  return (
    <div className="preview__result">
      <ImpactHeadline impact={impact} />
      <Mix now={impact.now} candidate={impact.candidate} />
      {changed > 0 && (
        <p>
          {human} of the {count(changed, "changed session")} {human === 1 ? "was" : "were"} marked
          human by analysts.
        </p>
      )}
      <p>
        Median delay before an alert: {commands(impact.median_delay_commands.now)} now,{" "}
        {commands(impact.median_delay_commands.candidate)} with this setting.
      </p>
      <Examples label="Newly alerting" changed={added} />
      <Examples label="No longer alerting" changed={removed} />
      <p className="meta preview__foot">
        Compared {impact.compared.toLocaleString("en-US")} of{" "}
        {impact.sessions_in_window.toLocaleString("en-US")} sessions active in this period.
        {left.length > 0 && ` Left out: ${left.join(", ")}.`}
      </p>
    </div>
  );
}

function hint(form: DetectionForm): string | null {
  if (Object.keys(form.localErrors).length > 0) return "Fix the marked values in Advanced first.";
  if (form.choice === null) return "Pick a preset or change a value to preview it.";
  if (form.unchanged)
    return "This is already in force. Pick another preset or change a value to preview it.";
  return null;
}

export function PreviewPanel({ form, scopeNote }: { form: DetectionForm; scopeNote?: string }) {
  const id = useId();
  const why = hint(form);
  const result = form.current;
  return (
    <section className="preview" aria-labelledby={`${id}-h`}>
      <h2 className="detection-h" id={`${id}-h`}>
        Preview impact
      </h2>
      <div className="preview__controls">
        <div className="field">
          <label htmlFor={`${id}-days`}>Look back</label>
          <select
            id={`${id}-days`}
            value={form.days}
            onChange={(e) => {
              form.setDays(Number(e.target.value));
            }}
          >
            {DAYS.map((d) => (
              <option key={d} value={d}>
                {d} days
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          className="btn"
          onClick={form.run}
          disabled={why !== null || form.running}
          aria-describedby={why ? `${id}-why` : undefined}
        >
          {form.running ? "Previewing…" : "Preview impact"}
        </button>
      </div>
      {why && (
        <p className="meta" id={`${id}-why`}>
          {why}
        </p>
      )}
      {form.runError && (
        <p className="notice" role="alert">
          Couldn&apos;t run the preview: {describeError(form.runError)}.
        </p>
      )}
      <div aria-live="polite">
        {result && !result.valid && (
          <p className="notice">Fix the marked values in Advanced to see the impact.</p>
        )}
        {result?.impact_warnings.map((w) => (
          <p className="notice" key={w.code}>
            {w.message}
          </p>
        ))}
        {result?.impact && <ImpactSummary impact={result.impact} />}
      </div>
      {scopeNote && <p className="meta">{scopeNote}</p>}
    </section>
  );
}
