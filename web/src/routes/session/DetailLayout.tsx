import { useCallback, useMemo, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import {
  useAddNote,
  useSetStatus,
  useSetVerdict,
  useStrip,
  type S,
  type Verdict,
} from "../../api/queries";
import {
  ErrorNotice,
  Severity,
  Status,
  TestBadge,
  UserLabel,
  describeError,
  Fact,
} from "../../components/bits";
import {
  ModelFooter,
  VerdictSentence,
  triggerLabel,
  useActivityLine,
} from "../../components/Evidence";
import { Icon } from "../../components/Icon";
import { SessionStrip } from "../../components/SessionStrip";
import { age, pct, SEV_LABEL, shortUtc, stat, utc } from "../../lib/format";
import { sessionLikelihood } from "../../lib/likelihood";
import { ContextBlock, TechnicalDetails, analysedText, verdictLabel } from "./panels";
import { Timeline, type Jump } from "./Timeline";

const NOTE_MAX = 500;

const RESOLUTIONS: { v: Verdict; label: string; hint?: string }[] = [
  { v: "agent", label: "AI agent" },
  { v: "human", label: "Human (false alarm)" },
  { v: "mixed", label: "Both", hint: "A person and an AI agent took turns." },
];

/**
 * Header actions: Start review, "Close as ▾" (secondary, never the red or primary fill) and Reopen. Closing records the
 * review (verdict) first, then closes: two API calls, so a failure of the second says plainly that the first one
 * stuck. On a closed alert the same menu only relabels the session.
 */
function TriageActions({ a }: { a: S["AlertDetail"] }) {
  const status = useSetStatus(a.id);
  const verdict = useSetVerdict(a.id);
  const [said, setSaid] = useState("");
  const menu = useRef<HTMLDetailsElement>(null);
  const busy = status.isPending || verdict.isPending;
  const current = a.session.verdict;
  const closed = a.status === "closed";

  const review = () => {
    status.mutate("triaged", {
      onSuccess: () => {
        setSaid("Alert moved to In review.");
      },
      onError: (e) => {
        setSaid(`Couldn't change the status: ${describeError(e)}.`);
      },
    });
  };
  const reopen = () => {
    status.mutate("triaged", {
      onSuccess: () => {
        setSaid("Alert reopened. It is back In review.");
      },
      onError: (e) => {
        setSaid(`Couldn't reopen the alert: ${describeError(e)}.`);
      },
    });
  };
  const resolve = async (v: Verdict) => {
    if (menu.current) menu.current.open = false;
    const label = verdictLabel(v);
    try {
      await verdict.mutateAsync(v);
    } catch (e) {
      setSaid(`Couldn't record "${label}": ${describeError(e)}. The alert is still open.`);
      return;
    }
    if (closed) {
      setSaid(`Session labelled ${label}.`);
      return;
    }
    try {
      await status.mutateAsync("closed");
      setSaid(`Alert closed as ${label}.`);
    } catch (e) {
      setSaid(
        `Recorded "${label}", but couldn't close the alert: ${describeError(e)}. Choose Close as again to retry.`,
      );
    }
  };

  return (
    <div className="triage">
      <div className="triage-row">
        {a.status === "new" && (
          <button type="button" className="btn" disabled={busy} onClick={review}>
            Start review
          </button>
        )}
        {closed && (
          <button type="button" className="btn" disabled={busy} onClick={reopen}>
            Reopen
          </button>
        )}
        <details className="menu-btn" ref={menu}>
          <summary className="btn" aria-disabled={busy}>
            {closed ? "Relabel as" : "Close as"}
            <Icon name="chevron-down" />
          </summary>
          <div
            className="menu-btn__panel"
            role="group"
            aria-label={closed ? "Relabel as" : "Close as"}
          >
            {RESOLUTIONS.map((r) => (
              <button
                key={r.v}
                type="button"
                className="menu-item"
                disabled={busy}
                aria-pressed={current === r.v}
                onClick={() => void resolve(r.v)}
              >
                <span>{r.label}</span>
                {r.hint && <span className="menu-item__hint">{r.hint}</span>}
              </button>
            ))}
          </div>
        </details>
      </div>
      {closed && (
        <p className="meta">
          Closed {age(a.closed_at)}
          {current ? ` as ${verdictLabel(current)}` : ""}. It reopens by itself only if its severity
          later rises.
        </p>
      )}
      <p className="verdict-status" role="status">
        {said}
      </p>
    </div>
  );
}

/** The alert snapshot's raw numbers, at the top of Technical details. */
function SnapshotFacts({ a }: { a: S["AlertDetail"] }) {
  const s = a.snapshot;
  return (
    <>
      <Fact k="Trigger">
        {a.trigger} at <a href={`#cmd-${a.trigger_seq}`}>#{a.trigger_seq}</a>
        {s.margin != null && ` · margin ${stat(s.margin)}`}
      </Fact>
      {a.trigger === "scrub_evasion" ? (
        <Fact k="Quarantined">{s.scrub_quarantined ?? a.session.scrub_quarantined} commands</Fact>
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
      <Fact k="Tuning">
        {s.provisional ? "Preliminary" : s.provisional === false ? "Final" : "—"}
        {s.alpha != null && ` · target ${pct(s.alpha, 0)} false alarms`}
      </Fact>
      <Fact k="Opened">{utc(a.opened_at)}</Fact>
    </>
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
        <p className="empty">No notes yet.</p>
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
            placeholder="What did you check?"
            value={text}
            aria-describedby="note-count"
            onChange={(e) => {
              setText(e.target.value);
            }}
          />
          <span id="note-count" className="field__hint">
            {text.length > NOTE_MAX - 100 ? `${text.length} / ${NOTE_MAX} characters` : ""}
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

const WORD: Record<string, string> = {
  new: "New",
  triaged: "In review",
  closed: "Closed",
  agent: "AI agent",
  human: "Human (false alarm)",
  mixed: "Both",
  ...SEV_LABEL,
};
const word = (v: unknown) => (typeof v === "string" ? (WORD[v] ?? v) : "none");

function historyText(h: S["AlertHistoryEntry"]): string {
  const d = h.data;
  const change =
    typeof d["from"] === "string" || typeof d["to"] === "string"
      ? `${word(d["from"])} → ${word(d["to"])}`
      : null;
  switch (h.kind) {
    case "opened":
      return `Alert opened${typeof d["severity"] === "string" ? ` (${word(d["severity"])})` : ""}`;
    case "severity":
      return `Severity ${change ?? "changed"}`;
    case "status":
      return `Status ${change ?? "changed"}`;
    case "verdict":
      return `Review ${change ?? "set"}`;
    case "note":
      return "Note added";
    case "reopened":
      return "Reopened: severity rose above its level at closing";
  }
}

function Activity({ items }: { items: S["AlertHistoryEntry"][] }) {
  return (
    <div className="side-block">
      <h2>Activity</h2>
      <ol className="history">
        {items.map((h) => (
          <li key={h.id}>
            <span>{historyText(h)}</span>
            <span className="meta">
              {h.actor_email ?? "ROGUE"} · {utc(h.created_at)}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/**
 * The one detail page, for `/alerts/:id` (`a` set) and `/sessions/:id` (`a` unset): header, verdict sentence, session
 * strip and timeline, a right rail and the model footer. The alert parts show only when an alert is being viewed.
 */
export function DetailLayout({
  a,
  s,
  sessionError,
}: {
  a?: S["AlertDetail"];
  s?: S["SessionDetail"];
  sessionError?: { error: unknown; retry: () => void } | undefined;
}) {
  const base = a?.session ?? s;
  const activity = useActivityLine(s?.id, s?.release);
  const strip = useStrip(s?.id ?? 0);
  const [jump, setJump] = useState<Jump | null>(null);
  const onJump = useCallback((seq: number) => {
    setJump((j) => ({ seq, n: (j?.n ?? 0) + 1 }));
  }, []);
  const driving = useMemo(() => new Set(s?.activity?.driving_seqs ?? []), [s?.activity]);
  if (!base) return null;

  const snap = a?.snapshot;
  const cal = s?.release?.calibration;
  const lk = a
    ? sessionLikelihood(snap ?? null, {
        aRef: snap?.a_ref ?? cal?.a_ref,
        nMin: cal?.n_min,
        ended: base.ended_at !== null,
        nEvents: base.n_events,
        alerted: a.trigger !== "scrub_evasion",
      })
    : s
      ? sessionLikelihood(s.score, {
          aRef: cal?.a_ref,
          nMin: cal?.n_min,
          ended: s.ended_at !== null,
          nEvents: s.counts.typed_line + s.counts.shell_c,
        })
      : null;
  const alertSeq = a?.trigger_seq ?? s?.alert?.trigger_seq ?? null;

  return (
    <>
      <div className="section-head detail-head">
        <h1 id="page-h">{`${a ? "Alert" : "Session"} on ${base.host.name}`}</h1>
        <p className="meta head-facts">
          {a && (
            <>
              <Severity value={a.severity} /> <Status value={a.status} /> ·{" "}
              {triggerLabel(a.trigger)} ·{" "}
            </>
          )}
          <UserLabel u={base.user} /> ·{" "}
          {a
            ? `opened ${age(a.opened_at)} (${shortUtc(a.opened_at)} UTC)`
            : `started ${shortUtc(base.started_at)} UTC`}
          {base.host.kind === "replay" && (
            <>
              {" "}
              <TestBadge />
            </>
          )}
          {!a && s && <> · {analysedText(s.counts)}</>}
        </p>
        {a ? (
          <TriageActions a={a} />
        ) : (
          s?.alert && (
            <Link className="btn head-action" to={`/alerts/${s.alert.id}`}>
              View alert{" "}
              <span className="cell-pair">
                <Severity value={s.alert.severity} /> <Status value={s.alert.status} />
              </span>
            </Link>
          )
        )}
      </div>
      {lk && (
        <div className="summary-card">
          <VerdictSentence lk={lk} trigger={a?.trigger} activity={activity} />
        </div>
      )}
      <div className="detail-grid">
        <div className="detail-main">
          {s?.purged && <p className="meta">Commands deleted after the retention period.</p>}
          {strip.data && strip.data.items.length > 0 && (
            <section className="strip-wrap" aria-labelledby="strip-h">
              <h2 id="strip-h">Session strip</h2>
              <SessionStrip
                strip={strip.data}
                onset={s?.activity?.onset_seq ?? null}
                alertSeq={alertSeq}
                driving={driving}
                onJump={onJump}
              />
            </section>
          )}
          {strip.isError && (
            <ErrorNotice
              what="the session strip"
              error={strip.error}
              retry={() => void strip.refetch()}
            />
          )}
          {sessionError ? (
            <ErrorNotice what="the session" error={sessionError.error} retry={sessionError.retry} />
          ) : s ? (
            <Timeline
              sessionId={s.id}
              release={s.release}
              nScoredKinds={s.counts.typed_line + s.counts.shell_c}
              nAll={s.n_events}
              driving={driving}
              jump={jump}
            />
          ) : (
            <p className="meta">Loading the session…</p>
          )}
        </div>
        <div className="detail-side">
          <ContextBlock h={s?.heuristic ?? base.heuristic} />
          {a && <Notes a={a} />}
          {a && <Activity items={a.history} />}
          <TechnicalDetails s={s ?? null} score={s?.score ?? null} release={s?.release ?? null}>
            {a && <SnapshotFacts a={a} />}
          </TechnicalDetails>
        </div>
      </div>
      <ModelFooter
        tag={snap?.release_tag ?? s?.release?.tag}
        cal={cal}
        provisional={snap?.provisional}
      />
    </>
  );
}
