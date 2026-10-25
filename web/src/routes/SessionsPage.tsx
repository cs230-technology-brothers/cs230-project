import { Link, useNavigate, useSearchParams } from "react-router";
import {
  useHosts,
  useSessions,
  type S,
  type SessionFilters,
  type Severity as Sev,
} from "../api/queries";
import { ErrorNotice, HeuristicChip, Severity, Status } from "../components/bits";
import { SessionEvidence } from "../components/Evidence";
import { count, utc } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { verdictLabel } from "./session/panels";

const COLS = 8;
const VERDICTS = ["agent", "human", "mixed", "none"] as const;
const SEVERITIES: Sev[] = ["info", "low", "medium", "high"];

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
  return f;
}

function SessionRow({ s }: { s: S["SessionSummary"] }) {
  const navigate = useNavigate();
  const to = `/sessions/${s.id}`;
  return (
    <tr
      onClick={(e) => {
        if (!(e.target instanceof Element) || !e.target.closest("a, button")) void navigate(to);
      }}
    >
      <td title={utc(s.started_at)}>
        <Link className="row-link" to={to}>
          {utc(s.started_at)}
        </Link>
      </td>
      <td>
        {s.host.name}
        {s.host.kind === "replay" && <span className="tag">replay</span>}
      </td>
      <td>{s.user.uid === null ? "unknown" : `uid ${s.user.uid}`}</td>
      <td className="num">{s.n_events.toLocaleString("en-US")}</td>
      <td>
        <SessionEvidence score={s.score} quarantined={s.scrub_quarantined} />
      </td>
      <td>
        {s.heuristic.flagged || s.heuristic.summary ? (
          <HeuristicChip h={s.heuristic} />
        ) : (
          <span className="none">None</span>
        )}
      </td>
      <td>
        {s.alert ? (
          <span className="cell-pair">
            <Severity value={s.alert.severity} /> <Status value={s.alert.status} />
          </span>
        ) : (
          <span className="none">None</span>
        )}
      </td>
      <td className={s.verdict ? undefined : "none"}>{verdictLabel(s.verdict)}</td>
    </tr>
  );
}

function Select({
  id,
  label,
  value,
  options,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  options: [string, string][];
  onChange: (v: string) => void;
}) {
  return (
    <div className="field field--inline">
      <label htmlFor={id}>{label}</label>
      <select
        id={id}
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
        }}
      >
        {options.map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </div>
  );
}

export function SessionsPage() {
  usePageTitle("Sessions");
  const [params, setParams] = useSearchParams();
  const filters = filtersFrom(params);
  const q = useSessions(filters);
  const hosts = useHosts();
  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  const release = q.data?.pages[0]?.release;
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };
  const filtered = Object.keys(filters).length > 0;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Sessions</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : `${count(items.length, "session")}${q.hasNextPage ? " loaded" : ""} · newest activity first`}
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
          label="Severity at least"
          value={filters.min_severity ?? ""}
          options={[
            ["", "Any"],
            ...SEVERITIES.map((s): [string, string] => [s, s[0]!.toUpperCase() + s.slice(1)]),
          ]}
          onChange={(v) => {
            set("severity", v);
          }}
        />
        <Select
          id="f-verdict"
          label="Verdict"
          value={filters.verdict ?? ""}
          options={[
            ["", "Any"],
            ["agent", "Agent"],
            ["human", "Human"],
            ["mixed", "Mixed"],
            ["none", "None yet"],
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
            Sessions, newest activity first. Open a session with its start time link.
          </caption>
          <thead>
            <tr>
              <th scope="col">Started (UTC)</th>
              <th scope="col">Host</th>
              <th scope="col">User</th>
              <th scope="col" className="num">
                Events
              </th>
              <th scope="col">
                Evidence <span className="th-note">peak vs alert level</span>
              </th>
              <th scope="col">Capture heuristic</th>
              <th scope="col">Alert</th>
              <th scope="col">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {q.isPending &&
              [0, 1, 2].map((i) => (
                <tr key={i} className="is-loading" aria-hidden="true">
                  <td colSpan={COLS} />
                </tr>
              ))}
            {items.map((s) => (
              <SessionRow key={s.id} s={s} />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={COLS} className="empty-row">
                  {filtered ? "No sessions match these filters" : "No sessions yet"}
                  {release ? (
                    <>
                      {" "}
                      · model <code>{release.tag}</code>
                    </>
                  ) : null}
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
          {q.isFetchingNextPage ? "Loading…" : "Load more sessions"}
        </button>
      )}
    </section>
  );
}
