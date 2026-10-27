import type { ReactNode } from "react";
import { Link } from "react-router";
import type { S } from "../../api/queries";
import { Fact, Facts, Severity, Status, TestBadge, UserLabel } from "../../components/bits";
import { contextText } from "../../components/Evidence";
import { CalibrationNote } from "../../components/Trace";
import { count, duration, stat, utc } from "../../lib/format";

const VERDICT_LABEL = { agent: "AI agent", human: "Human (false alarm)", mixed: "Both" } as const;
const END_REASON = { exit: "shell exited", idle: "idle timeout", rotate: "rotated" } as const;

export function verdictLabel(v: S["SessionSummary"]["verdict"]): string {
  return v ? VERDICT_LABEL[v] : "Not reviewed";
}

export function SessionFacts({ s }: { s: S["SessionDetail"] }) {
  const end = s.ended_at ?? s.last_event_at;
  return (
    <div className="side-block">
      <h2>Session</h2>
      <Facts>
        <Fact k="Host">
          {s.host.name}
          {s.host.kind === "replay" && <TestBadge />}
        </Fact>
        <Fact k="User">
          <UserLabel u={s.user} />
        </Fact>
        <Fact k="Started">{utc(s.started_at)}</Fact>
        <Fact k={s.ended_at ? "Ended" : "Last event"}>
          {utc(end)}
          {end && (
            <span className="cell-sub">
              {" "}
              · {duration((new Date(end).getTime() - new Date(s.started_at).getTime()) / 1000)}
              {s.end_reason && ` · ${END_REASON[s.end_reason]}`}
            </span>
          )}
        </Fact>
        <Fact k="Review">{verdictLabel(s.verdict)}</Fact>
        {s.alert && (
          <Fact k="Alert">
            <Link to={`/alerts/${s.alert.id}`}>
              <Severity value={s.alert.severity} />
            </Link>{" "}
            <Status value={s.alert.status} />
          </Fact>
        )}
        {s.purged && <Fact k="Retention">Commands deleted after the retention period</Fact>}
      </Facts>
    </div>
  );
}

/** One plain line of what was analysed; the breakdown lives in Technical details. */
export function analysedText(c: S["EventCounts"]): string {
  return `Analysed ${count(c.pieces_scored, "command")}`;
}

/** What the model saw and did not, for Technical details (DESIGN.md content rules). */
function ScoredFacts({ c }: { c: S["EventCounts"] }) {
  const lines = c.typed_line + c.shell_c;
  const notScored = [
    c.pieces_masked && `${c.pieces_masked} masked`,
    c.pieces_skipped && `${c.pieces_skipped} skipped`,
    c.pieces_failed && `${c.pieces_failed} failed`,
    c.unscored && `${c.unscored} unscored`,
    c.quarantined && `${c.quarantined} quarantined`,
    c.nested && `${c.nested} nested`,
  ].filter(Boolean);
  return (
    <>
      <Fact k="Scored">
        {count(c.pieces_scored, "command")} from {count(lines, "line")} ({c.typed_line} typed,{" "}
        {c.shell_c} via <code>sh -c</code>)
      </Fact>
      {notScored.length > 0 && <Fact k="Not scored">{notScored.join(" · ")}</Fact>}
      <Fact k="Context only">
        {count(c.exec, "child process", "child processes")}, never scored
      </Fact>
    </>
  );
}

/**
 * Raw numbers behind the plain summary, collapsed by default: session statistic, counts, model tag and tuning, ids.
 * `children` adds page-specific facts (the alert snapshot) at the top.
 */
export function TechnicalDetails({
  s,
  score,
  release,
  children,
}: {
  s: S["SessionDetail"] | null;
  score: S["SessionScore"] | null;
  release: S["ReleaseRef"] | null;
  children?: ReactNode;
}) {
  return (
    <details className="side-block tech">
      <summary>
        <h2>Technical details</h2>
      </summary>
      <Facts>
        {children}
        {score && !children && (
          <>
            <Fact k="Rolling mean">
              now {stat(score.rolling)} · peak {stat(score.rolling_max)} · alert ≥{" "}
              {stat(score.rolling_threshold)}
            </Fact>
            <Fact k="CUSUM">
              now {stat(score.cusum)} · peak {stat(score.cusum_max)} · alert ≥{" "}
              {stat(score.cusum_threshold)}
            </Fact>
          </>
        )}
        {score && (
          <Fact k="Kept">
            {count(score.n_kept, "command")}
            {score.n_min !== null && ` · can alert from ${score.n_min} scored`}
          </Fact>
        )}
        {s && <ScoredFacts c={s.counts} />}
        {release && (
          <Fact k="Model">
            <code>{release.tag}</code> · {release.runtime}
          </Fact>
        )}
        {s && (
          <Fact k="Session id">
            <code className="id">{s.session_id}</code>
          </Fact>
        )}
        {s?.user.name_hmac && (
          <Fact k="User hash">
            <code title="Keyed hash of the user name; the name never leaves the host">
              {s.user.name_hmac.slice(0, 12)}
            </code>
          </Fact>
        )}
      </Facts>
      <CalibrationNote cal={release?.calibration} />
    </details>
  );
}

/** Capture-path context, kept apart from the AI likelihood: it never enters the model. */
export function ContextBlock({ h }: { h: S["Heuristic"] }) {
  return (
    <div className="side-block">
      <h2>
        Context signals <span className="h-note">not part of the AI score</span>
      </h2>
      <Facts>
        <Fact k="Terminal">{h.no_tty === null ? "unknown" : h.no_tty ? "none" : "yes"}</Fact>
        <Fact k="Started by">{h.parent_comms.length ? h.parent_comms.join(" › ") : "—"}</Fact>
        <Fact k="Agent tools">
          {h.harness_names.length ? h.harness_names.join(", ") : "none seen"}
        </Fact>
        {h.flagged && <Fact k="Signal">{contextText(h)}</Fact>}
      </Facts>
    </div>
  );
}
