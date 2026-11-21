import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { useHosts, useIssueEnrollment, useRevokeHost, type S } from "../api/queries";
import { useSession } from "../auth/session";
import { ErrorNotice, RelTime, TestBadge, describeError } from "../components/bits";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { Icon } from "../components/Icon";
import { count } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { AddHostWizard, type Issued } from "./hosts/AddHostWizard";
import { HostDrawer } from "./hosts/HostDrawer";
import { MoveGroupDialog } from "./hosts/MoveGroup";
import { STATE_FIX, STATE_GLYPH, STATE_LABEL, needsAttention, summarize } from "./hosts/state";

/** The `⋯` menu of a row: re-enroll with a new token, or disconnect after a confirmation. */
function RowMenu({
  h,
  onIssued,
  onSaid,
}: {
  h: S["Host"];
  onIssued: (i: Issued) => void;
  onSaid: (text: string) => void;
}) {
  const issue = useIssueEnrollment();
  const revoke = useRevokeHost();
  const [confirm, setConfirm] = useState(false);
  const [moving, setMoving] = useState(false);
  const [error, setError] = useState("");
  const menu = useRef<HTMLDetailsElement>(null);
  const summary = useRef<HTMLElement>(null);
  const close = () => {
    if (menu.current) menu.current.open = false;
    summary.current?.focus();
  };
  return (
    <>
      {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions -- Escape closes the native disclosure */}
      <details
        className="menu-btn row-menu"
        ref={menu}
        onKeyDown={(e) => {
          if (e.key === "Escape" && menu.current?.open) {
            e.stopPropagation();
            close();
          }
        }}
      >
        <summary className="btn btn--sm" ref={summary} aria-label={`Actions for ${h.name}`}>
          <Icon name="more" />
        </summary>
        <div className="menu-btn__panel" role="group" aria-label={`Actions for ${h.name}`}>
          <button
            type="button"
            className="menu-item"
            disabled={issue.isPending}
            onClick={() => {
              close();
              issue.mutate(h.id, {
                onSuccess: (data) => {
                  onIssued({ ...data, name: h.name });
                  issue.reset();
                },
                onError: (e) => {
                  onSaid(`Couldn't issue a token for ${h.name}: ${describeError(e)}.`);
                },
              });
            }}
          >
            <Icon name="key" />
            <span>Re-enroll</span>
            <span className="menu-item__hint">Issue a new one-time token</span>
          </button>
          <button
            type="button"
            className="menu-item"
            onClick={() => {
              close();
              setMoving(true);
            }}
          >
            <Icon name="folder" />
            <span>Move to group…</span>
            <span className="menu-item__hint">Change which detection setting applies</span>
          </button>
          <button
            type="button"
            className="menu-item"
            onClick={() => {
              close();
              setError("");
              setConfirm(true);
            }}
          >
            <Icon name="unplug" />
            <span>Disconnect…</span>
            <span className="menu-item__hint">Stop accepting its reports</span>
          </button>
        </div>
      </details>
      {moving && (
        <MoveGroupDialog
          host={h}
          onCancel={() => {
            setMoving(false);
          }}
          onDone={(text) => {
            onSaid(text);
            setMoving(false);
          }}
        />
      )}
      {confirm && (
        <ConfirmDialog
          title={`Disconnect ${h.name}?`}
          confirmLabel="Disconnect"
          danger
          busy={revoke.isPending}
          onCancel={() => {
            setConfirm(false);
          }}
          onConfirm={() => {
            revoke.mutate(h.id, {
              onSuccess: (r) => {
                onSaid(
                  `Disconnected ${h.name}: revoked ${count(r.host_tokens, "host token")} and ${count(r.enrollment_tokens, "enrollment token")}.`,
                );
                setConfirm(false);
              },
              onError: (e) => {
                setError(`Couldn't disconnect: ${describeError(e)}.`);
              },
            });
          }}
        >
          <p>
            The sensor&rsquo;s token stops working immediately, and {h.name} stops reporting until
            you re-enroll it. Sessions already recorded stay.
          </p>
          {error && (
            <p className="notice" role="alert">
              {error}
            </p>
          )}
        </ConfirmDialog>
      )}
    </>
  );
}

function HostRow({
  h,
  admin,
  grouped,
  onIssued,
  onSaid,
  onOpen,
}: {
  h: S["Host"];
  admin: boolean;
  grouped: boolean;
  onIssued: (i: Issued) => void;
  onSaid: (text: string) => void;
  onOpen: (id: string) => void;
}) {
  const fix = STATE_FIX[h.state];
  return (
    <tr className={h.state === "disabled" ? "is-closed" : undefined}>
      <th scope="row">
        <button
          type="button"
          className="link-btn"
          onClick={() => {
            onOpen(h.id);
          }}
        >
          {h.name}
        </button>
        {h.kind === "replay" && <TestBadge />}
      </th>
      <td data-label="Health">
        <span className={`health health--${STATE_GLYPH[h.state]}`}>{STATE_LABEL[h.state]}</span>
        {h.state !== "healthy" && <span className="cell-sub cause">{h.cause}</span>}
        {fix && (
          <span className="cell-sub cause">
            {fix.text}
            {fix.command && (
              <>
                {" "}
                <code>{fix.command}</code>
              </>
            )}
          </span>
        )}
      </td>
      {grouped && <td data-label="Group">{h.group?.name ?? <span className="none">—</span>}</td>}
      <td data-label="Last seen">{h.last_seen_at ? <RelTime iso={h.last_seen_at} /> : "never"}</td>
      <td className="num" data-label="Sessions">
        {h.n_sessions.toLocaleString("en-US")}
      </td>
      <td className="num" data-label="Open alerts">
        {h.open_alerts.toLocaleString("en-US")}
      </td>
      {admin && (
        <td className="row-actions-cell" data-label="Actions">
          <RowMenu h={h} onIssued={onIssued} onSaid={onSaid} />
        </td>
      )}
    </tr>
  );
}

function Tiles({ hosts }: { hosts: S["Host"][] }) {
  const s = summarize(hosts);
  const tiles: [string, number, boolean][] = [
    ["Reporting", s.reporting, false],
    ["Silent", s.silent, s.silent > 0],
    ["Pending", s.pending, false],
    ["Test", s.test, false],
  ];
  return (
    <ul className="tiles host-tiles" aria-label="Hosts by state">
      {tiles.map(([label, n, warn]) => (
        <li key={label} className="tile">
          <span className="tile__k">{label}</span>
          <span className={`tile__v${warn ? " is-warn" : ""}`}>{n}</span>
        </li>
      ))}
    </ul>
  );
}

export function HostsPage() {
  usePageTitle("Hosts");
  const q = useHosts();
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [params, setParams] = useSearchParams();
  // The Overview's "Add your first host" links here with ?add=1. `start` is a token already issued (re-enroll).
  const [wizard, setWizard] = useState<{ start: Issued | null } | null>(
    admin && params.get("add") === "1" ? { start: null } : null,
  );
  const [said, setSaid] = useState("");
  const closed = useRef(false);
  useEffect(() => {
    if (!wizard && closed.current) {
      closed.current = false;
      (opener.current ?? document.getElementById("main"))?.focus();
    }
  }, [wizard]);
  const opened = params.get("host");
  const opener = useRef<HTMLButtonElement>(null);
  const items = q.data?.items ?? [];
  // A column of dashes says nothing; show Group once any host is in one.
  const grouped = items.some((h) => h.group);
  const cols = (admin ? 7 : 6) - (grouped ? 0 : 1);
  const warn = items.filter(needsAttention);

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Hosts</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : `${count(items.length, "host")}${warn.length ? ` · ${warn.length} ${warn.length === 1 ? "needs" : "need"} attention` : ""}`}
        </p>
        {admin && !wizard && (
          <button
            type="button"
            className="btn btn--primary head-action"
            ref={opener}
            onClick={() => {
              setWizard({ start: null });
            }}
          >
            <Icon name="plus" />
            Add host
          </button>
        )}
        {!admin && <p className="meta head-action">Only admins can add hosts.</p>}
      </div>
      {wizard && (
        <AddHostWizard
          key={wizard.start ? `${wizard.start.host_id}-${wizard.start.expires_at}` : "new"}
          start={wizard.start}
          onClose={() => {
            closed.current = true;
            setWizard(null);
          }}
        />
      )}
      {q.isError && <ErrorNotice what="hosts" error={q.error} retry={() => void q.refetch()} />}
      <p className="verdict-status" role="status">
        {said}
      </p>
      {q.data && items.length > 0 && <Tiles hosts={items} />}
      <div className="table-scroll panel" role="region" aria-label="Host list" tabIndex={0}>
        <table className="alerts hosts">
          <caption className="sr-only">
            Hosts with their health, last report and open alerts.
          </caption>
          <thead>
            <tr>
              <th scope="col">Host</th>
              <th scope="col">Health</th>
              {grouped && <th scope="col">Group</th>}
              <th scope="col">Last seen</th>
              <th scope="col" className="num">
                Sessions
              </th>
              <th scope="col" className="num">
                Open alerts
              </th>
              {admin && (
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {q.isPending &&
              [0, 1].map((i) => (
                <tr key={i} className="is-loading" aria-hidden="true">
                  <td colSpan={cols} />
                </tr>
              ))}
            {items.map((h) => (
              <HostRow
                key={h.id}
                h={h}
                admin={admin}
                grouped={grouped}
                onIssued={(i) => {
                  setWizard({ start: i });
                }}
                onSaid={setSaid}
                onOpen={(id) => {
                  setParams((p) => {
                    const next = new URLSearchParams(p);
                    next.set("host", id);
                    return next;
                  });
                }}
              />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={cols} className="empty-row">
                  No hosts yet.{" "}
                  {admin
                    ? "Add your first host to start monitoring shell activity."
                    : "An admin can add the first host."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {opened && (
        <HostDrawer
          id={opened}
          onClose={() => {
            setParams((p) => {
              const next = new URLSearchParams(p);
              next.delete("host");
              return next;
            });
          }}
        />
      )}
    </section>
  );
}
