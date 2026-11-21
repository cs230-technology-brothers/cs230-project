import { Link, useNavigate, useSearchParams } from "react-router";
import {
  useHosts,
  useSessions,
  type S,
  type SessionFilters,
  type Severity as Sev,
} from "../api/queries";
import { ErrorNotice, RelTime, Severity, Status, TestBadge, UserLabel } from "../components/bits";
import { ContextBadge, LikelihoodCell } from "../components/Evidence";
import { Select } from "../components/Select";
import { count, SEV_LABEL } from "../lib/format";
import { usePageTitle } from "../lib/title";

const VERDICTS = ["agent", "human", "mixed", "none"] as const;
const SEVERITIES: Sev[] = ["info", "low", "medium", "high"];
const BANDS: [NonNullable<SessionFilters["band"]>, string][] = [
  ["ai_like", "AI-like"],
  ["unclear", "Unclear"],
  ["human_like", "Human-like"],
  ["too_short", "Too short to judge"],
];
const REVIEW_LABEL = { agent: "AI agent", human: "Human (false alarm)", mixed: "Both" } as const;

function filtersFrom(p: URLSearchParams): SessionFilters {
  const f: SessionFilters = {};
  const host = p.get("host");
  if (host) f.host = host;
  const v = p.get("verdict");
  if (v && (VERDICTS as readonly string[]).includes(v)) f.verdict = v as SessionFilters["verdict"];
  const a = p.get("alert");
  if (a === "yes") f.has_alert = true;
  if (a === "no") f.has_alert = false;
  const sev = p.get("severity");
  if (sev && (SEVERITIES as string[]).includes(sev)) f.min_severity = sev as Sev;
  const band = BANDS.find(([b]) => b === p.get("band"));
  if (band) f.band = band[0];
  return f;
}

/** A column nobody has data in is left out rather than filled with dashes. */
type Cols = { alert: boolean; review: boolean };

function SessionRow({
  s,
  aRef,
  cols,
}: {
  s: S["SessionSummary"];
  aRef: number | null | undefined;
  cols: Cols;
}) {
  const navigate = useNavigate();
  const to = `/sessions/${s.id}`;
  return (
    <tr
      onClick={(e) => {
        if (!(e.target instanceof Element) || !e.target.closest("a, button")) void navigate(to);
      }}
    >
      <td data-label="Last activity">
        <RelTime iso={s.last_event_at ?? s.started_at} />
      </td>
      <td data-label="Host / user">
        <Link className="row-link" to={to}>
          {s.host.name}
        </Link>
        {s.host.kind === "replay" && <TestBadge />}
        <span className="cell-sub">
          <UserLabel u={s.user} />
        </span>
      </td>
      <td data-label="Commands" className="num">
        {s.n_events.toLocaleString("en-US")}
      </td>
      <td data-label="AI likelihood">
        <LikelihoodCell
          score={s.score}
          aRef={aRef}
          ended={s.ended_at !== null}
          nEvents={s.n_events}
        />
        {s.heuristic.flagged && (
          <span className="cell-sub">
            <ContextBadge h={s.heuristic} />
          </span>
        )}
      </td>
      {cols.alert && (
        <td data-label="Alert">
          {s.alert ? (
            <span className="cell-pair">
              <Severity value={s.alert.severity} /> <Status value={s.alert.status} />
            </span>
          ) : (
            <span className="none">—</span>
          )}
        </td>
      )}
      {cols.review && (
        <td data-label="Review" className={s.verdict ? undefined : "none"}>
          {s.verdict ? REVIEW_LABEL[s.verdict] : "Not reviewed"}
        </td>
      )}
      <td data-label="Started" className="col-started">
        <RelTime iso={s.started_at} />
      </td>
    </tr>
  );
}

export function SessionsPage() {
  usePageTitle("Activity");
  const [params, setParams] = useSearchParams();
  const filters = filtersFrom(params);
  const q = useSessions(filters);
  const hosts = useHosts();
  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  const aRef = q.data?.pages[0]?.release?.calibration?.a_ref;
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const filtered = Object.keys(filters).length > 0;
  const truncated = q.hasNextPage && q.data?.pages.at(-1)?.scan_truncated === true;
  const cols: Cols = {
    alert: items.some((x) => x.alert !== null),
    review: items.some((x) => x.verdict !== null),
  };
  const nCols = 5 + Number(cols.alert) + Number(cols.review);

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Activity</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : `${count(items.length, "session")}${q.hasNextPage ? " loaded" : ""}`}
        </p>
      </div>
      <form
        className="filters"
        aria-label="Filter sessions"
        onSubmit={(e) => {
          e.preventDefault();
        }}
      >
        <Select
          id="f-host"
          label="Host"
          value={filters.host ?? ""}
          options={[
            ["", "Any host"],
            ...(hosts.data?.items.map((h): [string, string] => [h.id, h.name]) ?? []),
          ]}
          onChange={(v) => {
            set("host", v);
          }}
        />
        <Select
          id="f-band"
          label="AI likelihood"
          value={filters.band ?? ""}
          options={[["", "Any"], ...BANDS]}
          onChange={(v) => {
            set("band", v);
          }}
        />
        <Select
          id="f-alert"
          label="Alert"
          value={params.get("alert") ?? ""}
          options={[
            ["", "Any"],
            ["yes", "With an alert"],
            ["no", "Without an alert"],
          ]}
          onChange={(v) => {
            set("alert", v);
          }}
        />
        <Select
          id="f-sev"
          label="Min. severity"
          value={filters.min_severity ?? ""}
          options={[["", "Any"], ...SEVERITIES.map((s): [string, string] => [s, SEV_LABEL[s]])]}
          onChange={(v) => {
            set("severity", v);
          }}
        />
        <Select
          id="f-verdict"
          label="Review"
          value={filters.verdict ?? ""}
          options={[
            ["", "Any"],
            ["agent", REVIEW_LABEL.agent],
            ["human", REVIEW_LABEL.human],
            ["mixed", REVIEW_LABEL.mixed],
            ["none", "Not reviewed"],
          ]}
          onChange={(v) => {
            set("verdict", v);
          }}
        />
        {filtered && (
          <button
            type="button"
            className="btn"
            onClick={() => {
              setParams({}, { replace: true });
            }}
          >
            Clear filters
          </button>
        )}
      </form>
      {q.isError && <ErrorNotice what="sessions" error={q.error} retry={() => void q.refetch()} />}
      <div className="table-scroll panel" role="region" aria-label="Session list" tabIndex={0}>
        <table className="alerts sessions">
          <caption className="sr-only">
            Activity, most recent first. Open a session with its host link.
          </caption>
          <thead>
            <tr>
              <th scope="col" aria-sort="descending">
                Last activity <span aria-hidden="true">↓</span>
              </th>
              <th scope="col">Host / user</th>
              <th scope="col" className="num">
                Commands
              </th>
              <th scope="col">AI likelihood</th>
              {cols.alert && <th scope="col">Alert</th>}
              {cols.review && <th scope="col">Review</th>}
              <th scope="col" className="col-started">
                Started
              </th>
            </tr>
          </thead>
          <tbody>
            {q.isPending &&
              [0, 1, 2].map((i) => (
                <tr key={i} className="is-loading" aria-hidden="true">
                  <td colSpan={nCols} />
                </tr>
              ))}
            {items.map((s) => (
              <SessionRow key={s.id} s={s} aRef={aRef} cols={cols} />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={nCols} className="empty-row">
                  {truncated ? (
                    "No matches in the sessions searched so far."
                  ) : filtered ? (
                    "No sessions match these filters."
                  ) : (
                    <>
                      <strong>No activity yet.</strong> Sessions appear here as soon as an enrolled
                      host runs a shell. <Link to="/hosts">Add a host</Link>
                    </>
                  )}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {truncated ? (
        <p className="notice notice--row" role="status">
          Still looking… The AI likelihood filter checks older sessions in batches, so more matches
          may be further back.
          <button
            type="button"
            className="btn"
            disabled={q.isFetchingNextPage}
            onClick={() => void q.fetchNextPage()}
          >
            {q.isFetchingNextPage ? "Loading…" : "Load more"}
          </button>
        </p>
      ) : (
        q.hasNextPage && (
          <button
            type="button"
            className="btn load-more"
            disabled={q.isFetchingNextPage}
            onClick={() => void q.fetchNextPage()}
          >
            {q.isFetchingNextPage ? "Loading…" : "Load more sessions"}
          </button>
        )
      )}
    </section>
  );
}
