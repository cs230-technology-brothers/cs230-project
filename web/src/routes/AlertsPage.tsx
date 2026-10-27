import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { ALERT_POLL_MS, useAlerts, type AlertStatus, type S } from "../api/queries";
import { ErrorNotice, HeuristicChip, Severity, Status } from "../components/bits";
import { SessionEvidence, triggerLabel } from "../components/Evidence";
import { age, count, utc, utcTime } from "../lib/format";
import { usePageTitle } from "../lib/title";

const FILTERS: { key: string; label: string; status: AlertStatus[] | null }[] = [
  { key: "open", label: "Open", status: ["new", "triaged"] },
  { key: "new", label: "New", status: ["new"] },
  { key: "triaged", label: "In review", status: ["triaged"] },
  { key: "closed", label: "Closed", status: ["closed"] },
  { key: "all", label: "All", status: null },
];
const COLS = 8;

function userLabel(u: S["SessionUser"]): string {
  return u.uid === null ? "unknown user" : `uid ${u.uid}`;
}

function AlertRow({ a, fresh }: { a: S["AlertItem"]; fresh: boolean }) {
  const navigate = useNavigate();
  const to = `/alerts/${a.id}`;
  const cls = [a.status === "closed" ? "is-closed" : "", fresh ? "is-fresh" : ""].join(" ").trim();
  return (
    <tr
      className={cls || undefined}
      onClick={(e) => {
        // The host link is the keyboard target; a click elsewhere on the row follows it.
        if (!(e.target instanceof Element) || !e.target.closest("a, button")) void navigate(to);
      }}
    >
      <td>
        <Severity value={a.severity} />
      </td>
      <td>
        <Link className="row-link" to={to}>
          {a.session.host.name}
        </Link>
        {a.session.host.kind === "replay" && <span className="tag">replay</span>}
      </td>
      <td>
        {userLabel(a.session.user)}
        <span className="cell-sub" title={utc(a.session.started_at)}>
          {" "}
          · {utcTime(a.session.started_at)}
        </span>
      </td>
      <td>{triggerLabel(a.trigger)}</td>
      <td>
        <SessionEvidence
          score={a.session.score}
          trigger={a.trigger}
          quarantined={a.session.scrub_quarantined}
        />
      </td>
      <td>
        {a.session.heuristic.flagged || a.session.heuristic.summary ? (
          <HeuristicChip h={a.session.heuristic} />
        ) : (
          <span className="none">None</span>
        )}
      </td>
      <td title={utc(a.opened_at)}>{age(a.opened_at)}</td>
      <td>
        <Status value={a.status} />
      </td>
    </tr>
  );
}

export function AlertsPage() {
  const [params, setParams] = useSearchParams();
  const filter = FILTERS.find((f) => f.key === params.get("status")) ?? FILTERS[0]!;
  const q = useAlerts(filter.status);
  const page = q.data;
  const newCount = page?.new_count ?? 0;
  usePageTitle(newCount > 0 ? `(${newCount}) Alerts` : "Alerts");

  // Announce growth of the global `new` count; mark rows not seen before under the same filter.
  const [announce, setAnnounce] = useState("");
  const [fresh, setFresh] = useState<ReadonlySet<string>>(new Set());
  const lastNew = useRef<number | null>(null);
  const seen = useRef<{ key: string; ids: Set<string> } | null>(null);
  useEffect(() => {
    if (!page || q.isPlaceholderData) return;
    if (lastNew.current !== null && page.new_count > lastNew.current) {
      const n = page.new_count - lastNew.current;
      setAnnounce(`${count(n, "new alert")} at ${utcTime(new Date().toISOString())} UTC`);
    }
    lastNew.current = page.new_count;
    const ids = page.items.map((a) => a.id);
    if (seen.current?.key === filter.key) {
      const before = seen.current.ids;
      const added = ids.filter((id) => !before.has(id));
      if (added.length) setFresh(new Set(added));
      for (const id of ids) before.add(id);
    } else {
      seen.current = { key: filter.key, ids: new Set(ids) };
      setFresh(new Set());
    }
  }, [page, q.isPlaceholderData, filter.key]);

  const release = page?.release;
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Alerts</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : `${count(newCount, "new alert")} · sorted by severity, then age · refreshes every ${ALERT_POLL_MS / 1000} s`}
        </p>
        <fieldset className="segmented">
          <legend className="sr-only">Show alerts</legend>
          {FILTERS.map((f) => (
            <label key={f.key}>
              <input
                type="radio"
                name="alert-status"
                checked={f.key === filter.key}
                onChange={() => {
                  setParams(f.key === "open" ? {} : { status: f.key });
                }}
              />
              {f.label}
            </label>
          ))}
        </fieldset>
      </div>
      <p className="sr-only" role="status" aria-live="polite">
        {announce}
      </p>
      {q.isError && <ErrorNotice what="alerts" error={q.error} retry={() => void q.refetch()} />}
      <div className="table-scroll panel" role="region" aria-label="Alert queue" tabIndex={0}>
        <table className="alerts">
          <caption className="sr-only">
            {filter.label} alerts, highest severity first. Open an alert with its host link.
          </caption>
          <thead>
            <tr>
              <th scope="col">Severity</th>
              <th scope="col">Host</th>
              <th scope="col">Session</th>
              <th scope="col">Trigger</th>
              <th scope="col">
                Evidence <span className="th-note">peak vs alert level</span>
              </th>
              <th scope="col">Capture heuristic</th>
              <th scope="col">Opened</th>
              <th scope="col">Status</th>
            </tr>
          </thead>
          <tbody>
            {q.isPending &&
              [0, 1, 2].map((i) => (
                <tr key={i} className="is-loading" aria-hidden="true">
                  <td colSpan={COLS} />
                </tr>
              ))}
            {page?.items.map((a) => (
              <AlertRow key={a.id} a={a} fresh={fresh.has(a.id)} />
            ))}
            {page && page.items.length === 0 && (
              <tr>
                <td colSpan={COLS} className="empty-row">
                  No {filter.key === "all" ? "" : `${filter.label.toLowerCase()} `}alerts
                  {release ? (
                    <>
                      {" "}
                      · model <code>{release.tag}</code>
                    </>
                  ) : (
                    " · no model release is active"
                  )}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {page?.next_cursor && <p className="meta">Showing the first {page.items.length} alerts.</p>}
    </section>
  );
}
