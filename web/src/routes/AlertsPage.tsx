import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import {
  useAlerts,
  useHosts,
  type AlertStatus,
  type S,
  type Severity as Sev,
} from "../api/queries";
import { ErrorNotice, RelTime, Severity, Status, TestBadge, UserLabel } from "../components/bits";
import { ContextBadge, LikelihoodCell, triggerLabel } from "../components/Evidence";
import { age, count, SEV_LABEL, utcTime } from "../lib/format";
import { usePageTitle } from "../lib/title";

const FILTERS: { key: string; label: string; status: AlertStatus[] | null }[] = [
  { key: "open", label: "Open", status: ["new", "triaged"] },
  { key: "new", label: "New", status: ["new"] },
  { key: "triaged", label: "In review", status: ["triaged"] },
  { key: "closed", label: "Closed", status: ["closed"] },
  { key: "all", label: "All", status: null },
];
const SEVERITIES: Sev[] = ["high", "medium", "low", "info"];
const COLS = 6;
const SEARCH_DEBOUNCE_MS = 300;
// The server rejects longer searches.
const SEARCH_MAX = 64;

function isSev(v: string | null): v is Sev {
  return v !== null && (SEVERITIES as string[]).includes(v);
}

function AlertRow({
  a,
  fresh,
  aRef,
}: {
  a: S["AlertItem"];
  fresh: boolean;
  aRef: number | null | undefined;
}) {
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
      <td data-label="Severity">
        <Severity value={a.severity} />
      </td>
      <td data-label="Host / user">
        <Link className="row-link" to={to}>
          {a.session.host.name}
        </Link>
        {a.session.host.kind === "replay" && <TestBadge />}
        <span className="cell-sub">
          <UserLabel u={a.session.user} />
        </span>
      </td>
      <td data-label="Reason">
        {triggerLabel(a.trigger)}
        {a.session.heuristic.flagged && (
          <span className="cell-sub">
            <ContextBadge h={a.session.heuristic} />
          </span>
        )}
      </td>
      <td data-label="AI likelihood">
        <LikelihoodCell
          score={a.session.score}
          aRef={aRef}
          ended={a.session.ended_at !== null}
          nEvents={a.session.n_events}
          quarantined={a.session.scrub_quarantined}
          trigger={a.trigger}
        />
      </td>
      <td data-label="Opened">
        <RelTime iso={a.opened_at} />
      </td>
      <td data-label="Status">
        <Status value={a.status} />
      </td>
    </tr>
  );
}

/** Calm empty state: say what is being watched, so "nothing" reads as good news, not as a broken page. */
function AllQuiet({ what }: { what: string }) {
  const hosts = useHosts();
  const list = hosts.data?.items ?? [];
  const watched = list.filter((h) => h.status !== "disabled" && h.kind === "sensor");
  const reporting = watched.filter(
    (h) => h.health.status === "healthy" || h.health.status === "warning",
  );
  const last = list
    .map((h) => h.last_seen_at)
    .filter((t): t is string => t !== null)
    .sort()
    .at(-1);
  return (
    <>
      <strong>No {what}alerts.</strong>{" "}
      {hosts.data &&
        (watched.length === 0 ? (
          <>
            No sensor hosts are enrolled yet. <Link to="/hosts">Add a host</Link> to start
            monitoring.
          </>
        ) : (
          <>
            {reporting.length} of {count(watched.length, "host")} reporting
            {last ? ` · last report ${age(last)}` : ""}.
          </>
        ))}
    </>
  );
}

export function AlertsPage() {
  const [params, setParams] = useSearchParams();
  const filter = FILTERS.find((f) => f.key === params.get("status")) ?? FILTERS[0]!;
  const sevParam = params.get("sev");
  const sev = isSev(sevParam) ? sevParam : null;
  const search = (params.get("q") ?? "").slice(0, SEARCH_MAX);
  const [text, setText] = useState(search);
  const q = useAlerts(filter.status, sev, search);
  const pages = q.data?.pages;
  const first = pages?.[0];
  const items = useMemo(() => pages?.flatMap((p) => p.items), [pages]);
  const viewKey = `${filter.key}|${sev ?? ""}|${search}`;
  const newCount = first?.new_count ?? 0;
  usePageTitle(newCount > 0 ? `(${newCount}) Alerts` : "Alerts");

  // Announce growth of the global `new` count; mark rows not seen before under the same filter.
  const [announce, setAnnounce] = useState("");
  const [fresh, setFresh] = useState<ReadonlySet<string>>(new Set());
  const lastNew = useRef<number | null>(null);
  const seen = useRef<{ key: string; ids: Set<string> } | null>(null);
  useEffect(() => {
    if (!first || !items || q.isPlaceholderData) return;
    if (lastNew.current !== null && first.new_count > lastNew.current) {
      const n = first.new_count - lastNew.current;
      setAnnounce(`${count(n, "new alert")} at ${utcTime(new Date().toISOString())} UTC`);
    }
    lastNew.current = first.new_count;
    const ids = items.map((a) => a.id);
    if (seen.current?.key === viewKey) {
      const before = seen.current.ids;
      const added = ids.filter((id) => !before.has(id));
      if (added.length) setFresh(new Set(added));
      for (const id of ids) before.add(id);
    } else {
      seen.current = { key: viewKey, ids: new Set(ids) };
      setFresh(new Set());
    }
  }, [first, items, q.isPlaceholderData, viewKey]);

  const setParam = (k: string, v: string | null, replace = false) => {
    const next = new URLSearchParams(params);
    if (v === null) next.delete(k);
    else next.set(k, v);
    setParams(next, { replace });
  };
  // Typing updates the URL (and so the request) only after a pause.
  useEffect(() => {
    const wanted = text.trim();
    if (wanted === search) return;
    const t = setTimeout(() => {
      setParam("q", wanted || null, true);
    }, SEARCH_DEBOUNCE_MS);
    return () => {
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- setParam is rebuilt every render
  }, [text, search]);
  const counts = first?.counts;
  const filtered = sev !== null || search !== "";
  const aRef = first?.release?.calibration?.a_ref;
  const what = filter.key === "all" ? "" : `${filter.label.toLowerCase()} `;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Alerts</h1>
        <p className="meta">
          {q.isPending ? (
            "Loading…"
          ) : (
            <>
              {count(newCount, "new alert")} ·{" "}
              <span className="live">
                <span className="live__dot" aria-hidden="true" />
                Live<span className="sr-only">, updates every 10 seconds</span>
              </span>
            </>
          )}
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
                  setParam("status", f.key === "open" ? null : f.key);
                }}
              />
              {f.label}
            </label>
          ))}
        </fieldset>
      </div>
      {(counts || filtered) && (
        <div className="alert-tools">
          <div className="alert-search">
            <label htmlFor="alert-q">Search</label>
            <input
              id="alert-q"
              type="search"
              value={text}
              maxLength={SEARCH_MAX}
              placeholder="Host name or user ID"
              autoComplete="off"
              onChange={(e) => {
                setText(e.target.value);
              }}
            />
          </div>
          <div className="sev-strip" role="group" aria-label="Filter by severity">
            {SEVERITIES.map((s) => {
              const n = counts?.severity[s] ?? 0;
              return (
                <button
                  key={s}
                  type="button"
                  className={`sev-strip__btn sev-strip__btn--${s}`}
                  aria-pressed={sev === s}
                  disabled={n === 0 && sev !== s}
                  onClick={() => {
                    setParam("sev", sev === s ? null : s);
                  }}
                >
                  <span className="sev-strip__n">{n}</span> {SEV_LABEL[s]}
                </button>
              );
            })}
            <span className="meta">open alerts</span>
          </div>
        </div>
      )}
      <p className="sr-only" role="status" aria-live="polite">
        {announce}
      </p>
      {q.isError && <ErrorNotice what="alerts" error={q.error} retry={() => void q.refetch()} />}
      <div className="table-scroll panel" role="region" aria-label="Alert queue" tabIndex={0}>
        <table className="alerts alerts--queue">
          <caption className="sr-only">
            {filter.label} alerts{sev ? `, ${SEV_LABEL[sev]} only` : ""}
            {search ? `, matching “${search}”` : ""}, highest severity first. Open an alert with its
            host link.
          </caption>
          <thead>
            <tr>
              <th scope="col">Severity</th>
              <th scope="col">Host / user</th>
              <th scope="col">Reason</th>
              <th scope="col">AI likelihood</th>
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
            {items?.map((a) => (
              <AlertRow key={a.id} a={a} fresh={fresh.has(a.id)} aRef={aRef} />
            ))}
            {items && items.length === 0 && (
              <tr>
                <td colSpan={COLS} className="empty-row">
                  {filtered ? (
                    <>
                      <strong>No {what}alerts match.</strong>{" "}
                      <button
                        type="button"
                        className="btn btn--sm btn--ghost"
                        onClick={() => {
                          setText("");
                          setParams(filter.key === "open" ? {} : { status: filter.key });
                        }}
                      >
                        Clear search and severity
                      </button>
                    </>
                  ) : filter.key === "open" ? (
                    <AllQuiet what={what} />
                  ) : (
                    <strong>No {what}alerts.</strong>
                  )}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {q.hasNextPage && (
        <p className="load-more">
          <button
            type="button"
            className="btn"
            disabled={q.isFetchingNextPage}
            onClick={() => void q.fetchNextPage()}
          >
            {q.isFetchingNextPage ? "Loading…" : "Load more alerts"}
          </button>
        </p>
      )}
    </section>
  );
}
