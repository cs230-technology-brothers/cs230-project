import { useMemo } from "react";
import { Link, useSearchParams } from "react-router";
import { useAudit, useUsers, type AuditItem } from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice } from "../../components/bits";
import { Select } from "../../components/Select";
import { count, utc } from "../../lib/format";
import { usePageTitle } from "../../lib/title";
import {
  actorName,
  CATEGORIES,
  dayRange,
  prefixOf,
  splitSummary,
  targetLink,
  targetText,
} from "./audit/text";

function AuditRow({ item }: { item: AuditItem }) {
  const { label, detail } = splitSummary(item.summary);
  const link = targetLink(item);
  const target = targetText(item);
  return (
    <tr>
      <th scope="row">
        <time dateTime={item.when}>{utc(item.when)}</time>
      </th>
      <td data-label="Who">
        {actorName(item)}
        {item.ip && <span className="cell-sub">{item.ip}</span>}
      </td>
      <td data-label="Action">{label}</td>
      <td data-label="Target">{link ? <Link to={link}>{target}</Link> : target}</td>
      <td data-label="Summary">{detail || "–"}</td>
    </tr>
  );
}

export function AuditPage() {
  usePageTitle("Audit log");
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [params, setParams] = useSearchParams();
  const actor = params.get("actor") ?? "";
  const category = params.get("category") ?? "";
  const from = params.get("from") ?? "";
  const to = params.get("to") ?? "";
  const filters = useMemo(
    () => ({
      ...(actor && { actor }),
      ...(prefixOf(category) && { action: prefixOf(category) }),
      ...dayRange(from, to),
    }),
    [actor, category, from, to],
  );
  const users = useUsers(admin);
  const q = useAudit(filters, admin);

  if (!admin) {
    return (
      <section aria-labelledby="page-h">
        <div className="section-head">
          <h1 id="page-h">Audit log</h1>
        </div>
        <p className="notice" role="status">
          Only admins can read the audit log.
        </p>
      </section>
    );
  }

  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  const filtered = Boolean(actor || category || from || to);
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: true });
  };

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Audit log</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : `${count(items.length, "event")}${q.hasNextPage ? " loaded" : ""}`}
        </p>
      </div>
      <p className="meta groups-intro">
        Who changed what, newest first. The log is read only. Times are UTC.
      </p>
      <form
        className="filters"
        aria-label="Filter the audit log"
        onSubmit={(e) => {
          e.preventDefault();
        }}
      >
        <Select
          id="f-actor"
          label="Who"
          value={actor}
          options={[
            ["", "Anyone"],
            ...(users.data?.items.map((u): [string, string] => [u.id, u.email]) ?? []),
          ]}
          onChange={(v) => {
            set("actor", v);
          }}
        />
        <Select
          id="f-category"
          label="Area"
          value={category}
          options={[
            ["", "Everything"],
            ...CATEGORIES.map((c): [string, string] => [c.value, c.label]),
          ]}
          onChange={(v) => {
            set("category", v);
          }}
        />
        <div className="field field--inline">
          <label htmlFor="f-from">From (UTC)</label>
          <input
            id="f-from"
            type="date"
            value={from}
            max={to || undefined}
            onChange={(e) => {
              set("from", e.target.value);
            }}
          />
        </div>
        <div className="field field--inline">
          <label htmlFor="f-to">To (UTC)</label>
          <input
            id="f-to"
            type="date"
            value={to}
            min={from || undefined}
            onChange={(e) => {
              set("to", e.target.value);
            }}
          />
        </div>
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
      {q.isError && (
        <ErrorNotice what="the audit log" error={q.error} retry={() => void q.refetch()} />
      )}
      <div className="table-scroll panel" role="region" aria-label="Audit events" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">
            Audit events, newest first, with who did what and to which target.
          </caption>
          <thead>
            <tr>
              <th scope="col">When</th>
              <th scope="col">Who</th>
              <th scope="col">Action</th>
              <th scope="col">Target</th>
              <th scope="col">Summary</th>
            </tr>
          </thead>
          <tbody>
            {q.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={5} />
              </tr>
            )}
            {items.map((item) => (
              <AuditRow key={item.id} item={item} />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={5} className="empty-row">
                  {filtered ? "No events match these filters." : "Nothing recorded yet."}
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
          {q.isFetchingNextPage ? "Loading…" : "Load more events"}
        </button>
      )}
    </section>
  );
}
