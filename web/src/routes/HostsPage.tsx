import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import { useSearchParams } from "react-router";
import { useCreateHost, useHosts, useIssueEnrollment, useRevokeHost, type S } from "../api/queries";
import { useSession } from "../auth/session";
import { ErrorNotice, RelTime, TestBadge, describeError } from "../components/bits";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { Icon } from "../components/Icon";
import { count, duration, utc } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { HostDrawer } from "./hosts/HostDrawer";
import { InstallSteps } from "./hosts/InstallSteps";
import { STATE_FIX, STATE_GLYPH, STATE_LABEL, needsAttention, summarize } from "./hosts/state";

type Issued = S["EnrollmentIssued"] & { name: string };

/** The one-time secret. It lives only in this component's state; leaving the page drops it. */
function TokenReveal({ issued, onDone }: { issued: Issued; onDone: () => void }) {
  const [copied, setCopied] = useState("");
  const [left] = useState(() => (new Date(issued.expires_at).getTime() - Date.now()) / 1000);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    heading.current?.focus();
  }, []);
  return (
    <div className="panel reveal" role="region" aria-labelledby="reveal-h">
      <h2 id="reveal-h" ref={heading} tabIndex={-1}>
        Enrollment token for {issued.name}
      </h2>
      <p className="reveal-warn">
        <strong>Shown once.</strong> Copy it now and use it to enroll the sensor on this host. ROGUE
        keeps only a hash and cannot show it again. It expires {utc(issued.expires_at)}
        {left > 0 && ` (in ${duration(left)})`}.
      </p>
      <div className="reveal-row">
        <input
          className="reveal-token"
          readOnly
          value={issued.enrollment_token}
          aria-label="Enrollment token"
          spellCheck={false}
          autoComplete="off"
          onFocus={(e) => {
            e.target.select();
          }}
        />
        <button
          type="button"
          className="btn"
          onClick={() => {
            navigator.clipboard.writeText(issued.enrollment_token).then(
              () => {
                setCopied("Copied to the clipboard.");
              },
              () => {
                setCopied("Couldn't copy: select the token and copy it by hand.");
              },
            );
          }}
        >
          Copy
        </button>
      </div>
      <p className="verdict-status" role="status">
        {copied}
      </p>
      <InstallSteps />
      <div className="reveal-done">
        <button type="button" className="btn" onClick={onDone}>
          Done, hide the token
        </button>
      </div>
    </div>
  );
}

function AddHost({
  onIssued,
  opener,
}: {
  onIssued: (i: Issued) => void;
  opener: RefObject<HTMLButtonElement | null>;
}) {
  const create = useCreateHost();
  // The Overview's "Add your first host" links here with ?add=1.
  const [params] = useSearchParams();
  const [open, setOpen] = useState(params.get("add") === "1");
  const [name, setName] = useState("");
  const cancelled = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (open) input.current?.focus();
    else if (cancelled.current) {
      cancelled.current = false;
      opener.current?.focus();
    }
  }, [open, opener]);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const n = name.trim();
    create.mutate(n, {
      onSuccess: (data) => {
        onIssued({ ...data, name: n });
        create.reset();
        setName("");
        setOpen(false);
      },
    });
  };
  if (!open) {
    return (
      <button
        type="button"
        className="btn btn--primary head-action"
        ref={opener}
        onClick={() => {
          setOpen(true);
        }}
      >
        <Icon name="plus" />
        Add host
      </button>
    );
  }
  return (
    <form className="panel add-host" onSubmit={submit} aria-labelledby="add-h">
      <h2 id="add-h">Add host</h2>
      <div className="field">
        <label htmlFor="host-name">Host name</label>
        <input
          id="host-name"
          ref={input}
          required
          maxLength={64}
          pattern="[A-Za-z0-9][A-Za-z0-9._ \-]*"
          aria-describedby="host-name-hint"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
          }}
        />
        <span id="host-name-hint" className="field__hint">
          Letters, digits, dot, dash, underscore and space; up to 64. Adding a host issues a
          one-time enrollment token.
        </span>
      </div>
      {create.isError && (
        <p className="notice" role="alert">
          Couldn't add the host:{" "}
          {create.error instanceof Error &&
          "code" in create.error &&
          create.error.code === "conflict"
            ? "that name is taken"
            : describeError(create.error)}
          .
        </p>
      )}
      <div className="form-actions">
        <button type="submit" className="btn btn--primary" disabled={create.isPending}>
          Add host and issue token
        </button>
        <button
          type="button"
          className="btn btn--ghost"
          onClick={() => {
            cancelled.current = true;
            setOpen(false);
            create.reset();
          }}
        >
          Cancel
        </button>
      </div>
    </form>
  );
}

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
  onIssued,
  onSaid,
  onOpen,
}: {
  h: S["Host"];
  admin: boolean;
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
  const [issued, setIssued] = useState<Issued | null>(null);
  const [said, setSaid] = useState("");
  const [params, setParams] = useSearchParams();
  const opened = params.get("host");
  const opener = useRef<HTMLButtonElement>(null);
  const items = q.data?.items ?? [];
  const cols = admin ? 6 : 5;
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
        {admin && <AddHost onIssued={setIssued} opener={opener} />}
      </div>
      {issued && (
        <TokenReveal
          key={`${issued.host_id}-${issued.expires_at}`}
          issued={issued}
          onDone={() => {
            setIssued(null);
            (opener.current ?? document.getElementById("main"))?.focus();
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
                onIssued={setIssued}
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
