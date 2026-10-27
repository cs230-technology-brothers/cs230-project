import { useState, type FormEvent } from "react";
import { useParams } from "react-router";
import {
  useAddNote,
  useAlert,
  useSessionDetail,
  useSetStatus,
  useSetVerdict,
  type S,
  type Verdict,
} from "../api/queries";
import { ErrorNotice, Fact, Facts, Severity, Status, describeError } from "../components/bits";
import { triggerLabel } from "../components/Evidence";
import { CalibrationNote } from "../components/Trace";
import { age, pct, stat, utc } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { HeuristicBlock, ScoredFacts, SessionFacts, verdictLabel } from "./session/panels";
import { Timeline } from "./session/Timeline";

const NOTE_MAX = 500;
const VERDICTS: Verdict[] = ["agent", "human", "mixed"];

function Triage({ a }: { a: S["AlertDetail"] }) {
  const status = useSetStatus(a.id);
  const verdict = useSetVerdict(a.id);
  const [said, setSaid] = useState("");
  const busy = status.isPending || verdict.isPending;
  const current = a.session.verdict;

  const setStatus = (to: "triaged" | "closed") => {
    status.mutate(to, {
      onSuccess: () => {
        setSaid(to === "closed" ? "Alert closed." : "Alert marked triaged.");
      },
      onError: (e) => {
        setSaid(`Couldn't change the status: ${describeError(e)}.`);
      },
    });
  };
  const setVerdict = (v: Verdict) => {
    verdict.mutate(v, {
      onSuccess: () => {
        setSaid(`Session marked ${verdictLabel(v).toLowerCase()}.`);
      },
      onError: (e) => {
        setSaid(`Couldn't record the verdict: ${describeError(e)}.`);
      },
    });
  };

  return (
    <div className="side-block">
      <h2>Triage</h2>
      <div className="triage-row">
        <Status value={a.status} />
        {a.status === "new" && (
          <button
            type="button"
            className="btn"
            disabled={busy}
            onClick={() => {
              setStatus("triaged");
            }}
          >
            Mark in review
          </button>
        )}
        {a.status !== "closed" && (
          <button
            type="button"
            className="btn"
            disabled={busy}
            onClick={() => {
              setStatus("closed");
            }}
          >
            Close alert
          </button>
        )}
      </div>
      {a.status === "closed" && (
        <p>Closed {age(a.closed_at)}. It reopens only if its severity later rises.</p>
      )}
      <div className="triage-row" role="group" aria-labelledby="verdict-h">
        <span id="verdict-h" className="triage-k">
          Verdict
        </span>
        {VERDICTS.map((v) => (
          <button
            key={v}
            type="button"
            className="btn"
            aria-pressed={current === v}
            disabled={busy}
            onClick={() => {
              setVerdict(v);
            }}
          >
            Mark {v}
          </button>
        ))}
      </div>
      <p className="triage-hint">
        The verdict labels the session for export and is independent of the status. Close a false
        alarm with verdict human; mixed means a human and an agent took turns.
      </p>
      <p className="verdict-status" role="status">
        {said}
      </p>
    </div>
  );
}

function Evidence({ a, release }: { a: S["AlertDetail"]; release: S["ReleaseRef"] | null }) {
  const s = a.snapshot;
  return (
    <div className="side-block">
      <h2>Why it alerted</h2>
      <Facts>
        <Fact k="Severity">
          <Severity value={a.severity} />
          {s.margin != null && <span className="cell-sub"> · margin {stat(s.margin)}</span>}
        </Fact>
        <Fact k="Trigger">
          {triggerLabel(a.trigger)} at <a href={`#cmd-${a.trigger_seq}`}>#{a.trigger_seq}</a>
        </Fact>
        {a.trigger === "scrub_evasion" ? (
          <Fact k="Quarantined">
            {s.scrub_quarantined ?? a.session.scrub_quarantined} events. Not model evidence: the
            scrubber refused text it could not clean.
          </Fact>
        ) : (
          <>
            <Fact k="Rolling mean">
              peak {stat(s.rolling_max)} · alert ≥ {stat(s.rolling_threshold)}
            </Fact>
            <Fact k="CUSUM">
              peak {stat(s.cusum_max)} · alert ≥ {stat(s.cusum_threshold)}
            </Fact>
          </>
        )}
        <Fact k="Model">
          <code>{s.release_tag ?? "—"}</code>
          {s.runtime && ` · ${s.runtime}`}
        </Fact>
        <Fact k="Calibration">
          {s.provisional ? "Provisional" : s.provisional === false ? "Calibrated" : "—"}
          {s.alpha != null && ` · target ${pct(s.alpha, 0)} false alarms`}
        </Fact>
        <Fact k="Opened">{utc(a.opened_at)}</Fact>
      </Facts>
      <CalibrationNote cal={release?.calibration} />
    </div>
  );
}

function Notes({ a }: { a: S["AlertDetail"] }) {
  const add = useAddNote(a.id);
  const [text, setText] = useState("");
  const [said, setSaid] = useState("");
  const notes = a.history.filter((h) => h.kind === "note" && h.note);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const note = text.trim();
    if (!note) return;
    add.mutate(note, {
      onSuccess: () => {
        setText("");
        setSaid("Note added.");
      },
      onError: (err) => {
        setSaid(`Couldn't add the note: ${describeError(err)}.`);
      },
    });
  };
  return (
    <div className="side-block notes">
      <h2>Notes</h2>
      {notes.length === 0 ? (
        <p className="empty">No notes yet. Record a verdict, then add what you checked.</p>
      ) : (
        <ol className="note-list">
          {notes.map((n) => (
            <li key={n.id}>
              <p className="note-text">{n.note}</p>
              <p className="meta">
                {n.actor_email ?? "system"} · {utc(n.created_at)}
              </p>
            </li>
          ))}
        </ol>
      )}
      <form className="form" onSubmit={submit}>
        <div className="field">
          <label htmlFor="note">Add a note</label>
          <textarea
            id="note"
            rows={3}
            maxLength={NOTE_MAX}
            value={text}
            aria-describedby="note-count"
            onChange={(e) => {
              setText(e.target.value);
            }}
          />
          <span id="note-count" className="field__hint">
            {text.length} / {NOTE_MAX} characters
          </span>
        </div>
        <div>
          <button type="submit" className="btn" disabled={add.isPending || !text.trim()}>
            Add note
          </button>
        </div>
        <p className="verdict-status" role="status">
          {said}
        </p>
      </form>
    </div>
  );
}

function historyText(h: S["AlertHistoryEntry"]): string {
  const d = h.data;
  const change =
    typeof d["from"] === "string" || typeof d["to"] === "string"
      ? `${String(d["from"] ?? "none")} → ${String(d["to"] ?? "none")}`
      : null;
  switch (h.kind) {
    case "opened":
      return `Opened${typeof d["severity"] === "string" ? ` (${d["severity"]})` : ""}`;
    case "severity":
      return `Severity ${change ?? "changed"}`;
    case "status":
      return `Status ${change ?? "changed"}`;
    case "verdict":
      return `Verdict ${change ?? "set"}`;
    case "note":
      return "Note added";
    case "reopened":
      return "Reopened: severity rose above its level at closing";
  }
}

function History({ items }: { items: S["AlertHistoryEntry"][] }) {
  return (
    <div className="side-block">
      <h2>History</h2>
      <ol className="history">
        {items.map((h) => (
          <li key={h.id}>
            <span>{historyText(h)}</span>
            <span className="meta">
              {h.actor_email ?? "worker"} · {utc(h.created_at)}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function AlertDetailPage() {
  const id = useParams().id ?? "";
  const q = useAlert(id);
  const a = q.data;
  const sq = useSessionDetail(a?.session.id ?? 0);
  const s = sq.data;
  usePageTitle(a ? `Alert on ${a.session.host.name}` : "Alert");

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">{a ? `Alert on ${a.session.host.name}` : "Alert"}</h1>
        {a ? (
          <p className="meta head-facts">
            <Severity value={a.severity} /> · {triggerLabel(a.trigger)} · opened {age(a.opened_at)}
          </p>
        ) : (
          <p className="meta">{q.isPending ? "Loading…" : null}</p>
        )}
      </div>
      {q.isError && <ErrorNotice what="the alert" error={q.error} retry={() => void q.refetch()} />}
      {a && (
        <div className="detail-grid">
          <div className="detail-side">
            <Triage a={a} />
            <Evidence a={a} release={s?.release ?? null} />
            {s && <SessionFacts s={s} />}
            {s && <ScoredFacts c={s.counts} />}
            <HeuristicBlock h={s?.heuristic ?? a.session.heuristic} />
            <Notes a={a} />
            <History items={a.history} />
          </div>
          {sq.isError ? (
            <ErrorNotice what="the session" error={sq.error} retry={() => void sq.refetch()} />
          ) : s ? (
            <Timeline
              sessionId={s.id}
              release={s.release}
              nScoredKinds={s.counts.typed_line + s.counts.shell_c}
              nAll={s.n_events}
            />
          ) : (
            <p className="meta">Loading the session…</p>
          )}
        </div>
      )}
    </section>
  );
}
