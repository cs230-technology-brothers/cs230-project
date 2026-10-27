import { useMemo, useState } from "react";
import { useEvents, type S } from "../../api/queries";
import { CommandBand, CommandText, ErrorNotice } from "../../components/bits";
import {
  TraceCell,
  TraceLegend,
  crossingLabel,
  crossingText,
  crossings,
  traceScale,
} from "../../components/Trace";
import { count, prob, utc, utcTime } from "../../lib/format";

const CAPTURE: Record<S["EventItem"]["kind"], string> = {
  typed_line: "typed",
  shell_c: "sh -c",
  exec: "exec",
};

const REASON: Record<string, string> = {
  context_only: "Context only: child exec argv, never scored",
  nested_unit: "Nested unit: scored as part of its parent",
  quarantined: "Quarantined by the scrubber, not scored",
  masked: "Masked: nothing left to score after cleaning",
  skipped: "Skipped",
  unwrap_failed: "Skipped: a wrapper matched but did not unwrap",
  unwrap_unmatched_marker: "Skipped: a harness wrapper marker, but no unwrap rule matched",
  scrubber_mismatch: "Not scored: scrubber version mismatch",
  unscored: "Not scored",
  failed: "Scoring failed",
  late_redaction: "Quarantined: redacted late on the server",
  scrub_timeout: "Quarantined: the scrubber timed out",
  scrub_budget: "Quarantined: over the scrub budget",
};

export function reasonText(reason: string | null): string {
  if (!reason) return "Not scored";
  return REASON[reason] ?? `Not scored (${reason})`;
}

function PieceList({
  pieces,
  thresholds,
}: {
  pieces: S["PieceScore"][];
  thresholds: S["Thresholds"] | null;
}) {
  return (
    <details className="parts">
      <summary>{count(pieces.length, "command")} in this line</summary>
      <ol>
        {pieces.map((p) => (
          <li key={p.part}>
            <span className="parts__n">Part {p.part + 1}</span>{" "}
            {p.status === "scored" && p.p_ai !== null ? (
              <CommandBand p={p.p_ai} verdict={p.verdict} thresholds={thresholds} raw />
            ) : (
              <span className="none">{reasonText(p.reason ?? p.status)}</span>
            )}
          </li>
        ))}
      </ol>
    </details>
  );
}

function ScoreCell({
  e,
  thresholds,
  raw,
}: {
  e: S["EventItem"];
  thresholds: S["Thresholds"] | null;
  raw: boolean;
}) {
  if (e.scoring === "scored" && e.p_ai !== null) {
    return (
      <>
        <CommandBand p={e.p_ai} verdict={e.verdict} thresholds={thresholds} raw={raw} />
        {raw && e.pieces.length > 1 && <PieceList pieces={e.pieces} thresholds={thresholds} />}
      </>
    );
  }
  if (e.scoring === "pending") return <span className="none">Waiting for the worker</span>;
  return <span className="none">{reasonText(e.reason)}</span>;
}

function CommandNotes({ e }: { e: S["EventItem"] }) {
  const rule = e.pieces.find((p) => p.unwrap_rule)?.unwrap_rule;
  const notes: string[] = [];
  if (rule) notes.push(`Wrapper removed by rule ${rule}; the inner command was scored`);
  if (e.nested_in_seq !== null) notes.push(`Runs inside #${e.nested_in_seq}`);
  if (e.truncated) notes.push("Truncated by the sensor");
  if (!notes.length) return null;
  return <span className="cmd-note">{notes.join(" · ")}</span>;
}

/** The session timeline with the trace gutter. Thresholds and release come from the events page itself. */
export function Timeline({
  sessionId,
  release,
  nScoredKinds,
  nAll,
}: {
  sessionId: number;
  release: S["ReleaseRef"] | null;
  nScoredKinds: number;
  nAll: number;
}) {
  const [withExec, setWithExec] = useState(false);
  const [raw, setRaw] = useState(false);
  const q = useEvents(sessionId, withExec);
  const events = useMemo(() => q.data?.pages.flatMap((p) => p.items) ?? [], [q.data]);
  const first = q.data?.pages[0];
  const thresholds = first?.command_thresholds ?? release?.thresholds?.commands ?? null;
  const cal = (first?.release ?? release)?.calibration;
  const scale = useMemo(() => traceScale(cal), [cal]);
  const cross = useMemo(() => crossings(events, scale), [events, scale]);
  const bySeq = useMemo(() => {
    const m = new Map<number, typeof cross>();
    for (const c of cross) m.set(c.seq, [...(m.get(c.seq) ?? []), c]);
    return m;
  }, [cross]);
  const total = withExec ? nAll : nScoredKinds;

  return (
    <section className="timeline-wrap" aria-labelledby="tl-h">
      <div className="timeline-head">
        <h2 id="tl-h">
          Timeline
          <span className="meta">
            {q.isPending
              ? "Loading…"
              : events.length < total
                ? `Showing 1–${events.length} of ${count(total, "line")}`
                : count(events.length, "line")}
          </span>
        </h2>
        <label className="check">
          <input
            type="checkbox"
            checked={raw}
            onChange={(e) => {
              setRaw(e.target.checked);
            }}
          />
          Show scores
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={withExec}
            onChange={(e) => {
              setWithExec(e.target.checked);
            }}
          />
          Show child processes (not scored)
        </label>
      </div>
      <TraceLegend scale={scale} />
      {cross.length > 0 && (
        <nav className="crossings" aria-label="Where the session crossed its alert level">
          <ul>
            {cross
              .filter((c, i) => cross.findIndex((d) => d.seq === c.seq && d.up === c.up) === i)
              .map((c) => (
                <li key={`${c.seq}-${c.stat}`}>
                  <a href={`#cmd-${c.seq}`} title={crossingText(c)}>
                    {crossingLabel(c)}
                    <span className="sr-only"> ({crossingText(c)})</span>
                  </a>
                </li>
              ))}
          </ul>
        </nav>
      )}
      {q.isError && (
        <ErrorNotice what="the timeline" error={q.error} retry={() => void q.refetch()} />
      )}
      <div className="panel timeline-panel">
        <table className="timeline">
          <caption className="sr-only">
            Commands of the session in order, with the model's P(AI) per command and the session
            trace.
          </caption>
          <thead>
            <tr>
              <th scope="col" className="trace-h">
                <span className="sr-only">
                  Trace: rolling mean and CUSUM of AI evidence against their alert levels; notches
                  mark crossings
                </span>
                <span aria-hidden="true">Trace</span>
              </th>
              <th scope="col" className="col-n">
                #
              </th>
              <th scope="col" className="col-time">
                Time (UTC)
              </th>
              <th
                scope="col"
                className="col-cap"
                title="How the line was captured. Shown for context; never model input."
              >
                Capture
              </th>
              <th scope="col">Command</th>
              <th scope="col" className="col-score">
                AI likelihood
                {raw && thresholds && (
                  <span className="th-note">
                    P(AI); alert at {prob(thresholds.alert)} · balanced at{" "}
                    {prob(thresholds.balanced)}
                  </span>
                )}
              </th>
            </tr>
          </thead>
          <tbody>
            {events.map((e, i) => (
              <tr key={e.seq} id={`cmd-${e.seq}`}>
                <TraceCell
                  prev={events[i - 1]?.trace ?? null}
                  cur={e.trace}
                  next={events[i + 1]?.trace ?? null}
                  scale={scale}
                  notches={bySeq.get(e.seq) ?? []}
                />
                <th scope="row" className="col-n" title={utc(e.ts)}>
                  {e.seq}
                </th>
                <td className="col-time" title={utc(e.ts)}>
                  {utcTime(e.ts)}
                </td>
                <td className="col-cap">{CAPTURE[e.kind]}</td>
                <td className={`cmd${e.kind === "exec" ? " cmd--context" : ""}`}>
                  <CommandText text={e.text} />
                  <CommandNotes e={e} />
                </td>
                <td className="col-score">
                  <ScoreCell e={e} thresholds={thresholds} raw={raw} />
                </td>
              </tr>
            ))}
            {!q.isPending && events.length === 0 && !q.isError && (
              <tr>
                <td className="trace" />
                <td colSpan={5} className="empty-row">
                  No commands recorded in this session yet. Typed lines and sh -c commands appear
                  here as they run.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {q.hasNextPage && (
        <button
          type="button"
          className="btn load-more"
          disabled={q.isFetchingNextPage}
          onClick={() => void q.fetchNextPage()}
        >
          {q.isFetchingNextPage ? "Loading…" : "Load the next 500 lines"}
        </button>
      )}
    </section>
  );
}
