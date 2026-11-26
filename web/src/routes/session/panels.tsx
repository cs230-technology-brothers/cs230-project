import { Link } from "react-router";
import type { S } from "../../api/queries";
import { Fact, Facts, Severity, Status, TestBadge, UserLabel } from "../../components/bits";
import { contextText } from "../../components/Evidence";
import { count, duration, utc } from "../../lib/format";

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

/** One plain line of what was analysed; the breakdown lives in the Technical details drawer. */
export function analysedText(c: S["EventCounts"]): string {
  return `Analysed ${count(c.pieces_scored, "command")}`;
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
