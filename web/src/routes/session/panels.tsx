import { Link } from "react-router";
import type { S } from "../../api/queries";
import { Fact, Facts, HeuristicChip, Severity, Status } from "../../components/bits";
import { CalibrationNote } from "../../components/Trace";
import { count, duration, stat, utc } from "../../lib/format";

const VERDICT_LABEL = { agent: "Agent", human: "Human", mixed: "Mixed" } as const;
const END_REASON = { exit: "shell exited", idle: "idle timeout", rotate: "rotated" } as const;

export function verdictLabel(v: S["SessionSummary"]["verdict"]): string {
  return v ? VERDICT_LABEL[v] : "None yet";
}

function userText(u: S["SessionUser"]): string {
  return u.uid === null ? "unknown" : `uid ${u.uid}`;
}

export function SessionFacts({ s }: { s: S["SessionDetail"] }) {
  const end = s.ended_at ?? s.last_event_at;
  return (
    <div className="side-block">
      <h2>Session</h2>
      <Facts>
        <Fact k="Host">
          {s.host.name} <span className="tag">{s.host.kind}</span>
        </Fact>
        <Fact k="User">
          {userText(s.user)}
          {s.user.name_hmac && (
            <span
              className="cell-sub"
              title="Keyed hash of the user name; the name never leaves the host"
            >
              {" "}
              · <code>{s.user.name_hmac.slice(0, 12)}</code>
            </span>
          )}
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
        <Fact k="Verdict">{verdictLabel(s.verdict)}</Fact>
        {s.alert && (
          <Fact k="Alert">
            <Link to={`/alerts/${s.alert.id}`}>
              <Severity value={s.alert.severity} />
            </Link>{" "}
            <Status value={s.alert.status} />
          </Fact>
        )}
        <Fact k="Session id">
          <code>{s.session_id}</code>
        </Fact>
        {s.purged && <Fact k="Retention">Events purged after the retention period</Fact>}
      </Facts>
    </div>
  );
}

/** Says what the model saw and what it did not (DESIGN.md content rules). */
export function ScoredFacts({ c }: { c: S["EventCounts"] }) {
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
    <div className="side-block">
      <h2>What the model saw</h2>
      <Facts>
        <Fact k="Scored">
          {count(c.pieces_scored, "command")} from {count(lines, "line")} ({c.typed_line} typed,{" "}
          {c.shell_c} via <code>sh -c</code>)
        </Fact>
        {notScored.length > 0 && <Fact k="Not scored">{notScored.join(" · ")}</Fact>}
        <Fact k="Context only">
          {count(c.exec, "child execve argv", "child execve argv")}, never scored
        </Fact>
      </Facts>
    </div>
  );
}

export function SessionScoreBlock({
  score,
  release,
}: {
  score: S["SessionScore"] | null;
  release: S["ReleaseRef"] | null;
}) {
  return (
    <div className="side-block">
      <h2>Session statistic</h2>
      {!score ? (
        <p>Not scored yet under the active release.</p>
      ) : (
        <Facts>
          <Fact k="Rolling mean">
            now {stat(score.rolling)} · peak {stat(score.rolling_max)} · alert ≥{" "}
            {stat(score.rolling_threshold)}
          </Fact>
          <Fact k="CUSUM">
            now {stat(score.cusum)} · peak {stat(score.cusum_max)} · alert ≥{" "}
            {stat(score.cusum_threshold)}
          </Fact>
          <Fact k="Kept">
            {count(score.n_kept, "command")}
            {score.n_min !== null && ` · can alert from ${score.n_min} scored`}
          </Fact>
          {release && (
            <Fact k="Model">
              <code>{release.tag}</code> · {release.runtime}
            </Fact>
          )}
        </Facts>
      )}
      <CalibrationNote cal={release?.calibration} />
    </div>
  );
}

export function HeuristicBlock({ h }: { h: S["Heuristic"] }) {
  return (
    <div className="side-block">
      <h2>Capture heuristic</h2>
      <p>
        <HeuristicChip h={h} />
      </p>
      <p>
        Separate signal from capture metadata. It never enters the model and does not change the
        score.
      </p>
      <Facts>
        <Fact k="TTY">{h.no_tty === null ? "unknown" : h.no_tty ? "none" : "yes"}</Fact>
        <Fact k="Parents">{h.parent_comms.length ? h.parent_comms.join(" › ") : "—"}</Fact>
        <Fact k="Harness names">
          {h.harness_names.length ? h.harness_names.join(", ") : "none"}
        </Fact>
      </Facts>
    </div>
  );
}
