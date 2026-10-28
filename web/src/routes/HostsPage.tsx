import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import { useSearchParams } from "react-router";
import { useCreateHost, useHosts, useIssueEnrollment, useRevokeHost, type S } from "../api/queries";
import { useSession } from "../auth/session";
import { ErrorNotice, Fact, Facts, RelTime, TestBadge, describeError } from "../components/bits";
import { Icon } from "../components/Icon";
import { count, duration, utc } from "../lib/format";
import { usePageTitle } from "../lib/title";
import {
  STATE_CAUSE,
  STATE_LABEL,
  conditionCause,
  hostState,
  needsAttention,
} from "./hosts/health";
import { InstallSteps } from "./hosts/InstallSteps";

type Issued = S["EnrollmentIssued"] & { name: string };

const TOKEN_LABEL: Record<S["TokenStatus"]["status"], string> = {
  none: "none",
  active: "active",
  grace: "rotating",
  unused: "not used yet",
  expired: "expired",
};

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

function HostActions({ h, onIssued }: { h: S["Host"]; onIssued: (i: Issued) => void }) {
  const issue = useIssueEnrollment();
  const revoke = useRevokeHost();
  const [confirm, setConfirm] = useState(false);
  const [said, setSaid] = useState("");
  return (
    <span className="row-actions">
      <button
        type="button"
        className="btn btn--sm"
        disabled={issue.isPending}
        onClick={() => {
          issue.mutate(h.id, {
            onSuccess: (data) => {
              onIssued({ ...data, name: h.name });
              issue.reset();
            },
            onError: (e) => {
              setSaid(`Couldn't issue a token: ${describeError(e)}.`);
            },
          });
        }}
      >
        New token<span className="sr-only"> for {h.name}</span>
      </button>
      {confirm ? (
        <>
          <button
            type="button"
            className="btn btn--sm btn--danger"
            disabled={revoke.isPending}
            onClick={() => {
              revoke.mutate(h.id, {
                onSuccess: (r) => {
                  setSaid(
                    `Revoked ${count(r.host_tokens, "host token")} and ${count(r.enrollment_tokens, "enrollment token")}.`,
                  );
                  setConfirm(false);
                },
                onError: (e) => {
                  setSaid(`Couldn't revoke: ${describeError(e)}.`);
                },
              });
            }}
          >
            <Icon name="unplug" />
            Confirm revoke<span className="sr-only"> of {h.name}</span>
          </button>
          <button
            type="button"
            className="btn btn--sm btn--ghost"
            onClick={() => {
              setConfirm(false);
            }}
          >
            Cancel
          </button>
        </>
      ) : (
        <button
          type="button"
          className="btn btn--sm btn--danger"
          onClick={() => {
            setConfirm(true);
          }}
        >
          <Icon name="unplug" />
          Revoke<span className="sr-only"> {h.name}</span>
        </button>
      )}
      <span className="cell-sub" role="status">
        {said}
      </span>
    </span>
  );
}

function HostDetails({ h }: { h: S["Host"] }) {
  const stats = Object.entries(h.capture_stats);
  return (
    <details className="host-details">
      <summary>
        Technical details<span className="sr-only"> for {h.name}</span>
      </summary>
      <Facts>
        <Fact k="Sensor">{h.sensor_version ?? "—"}</Fact>
        <Fact k="Scrubber">{h.scrubber_version ?? "—"}</Fact>
        <Fact k="Host token">{TOKEN_LABEL[h.host_token.status]}</Fact>
        <Fact k="Enrollment token">{TOKEN_LABEL[h.enrollment_token.status]}</Fact>
        <Fact k="Added">{utc(h.created_at)}</Fact>
        {h.last_seen_at && <Fact k="Last report">{utc(h.last_seen_at)}</Fact>}
        {h.health.conditions.map((c) => (
          <Fact key={c.code} k="Server note">
            {c.message}
          </Fact>
        ))}
        {stats.length > 0 && (
          <Fact k="Capture stats">
            {stats.map(([k, v]) => `${k} ${JSON.stringify(v)}`).join(" · ")}
          </Fact>
        )}
      </Facts>
    </details>
  );
}

function HostRow({
  h,
  admin,
  onIssued,
}: {
  h: S["Host"];
  admin: boolean;
  onIssued: (i: Issued) => void;
}) {
  const state = hostState(h);
  const causes = h.health.conditions.map((c) => ({ code: c.code, text: conditionCause(c, h) }));
  const fixed = STATE_CAUSE[state];
  return (
    <tr className={h.status === "disabled" ? "is-closed" : undefined}>
      <th scope="row">
        {h.name}
        {h.kind === "replay" && <TestBadge />}
      </th>
      <td data-label="Health">
        <span className={`health health--${h.health.status}`}>{STATE_LABEL[state]}</span>
        {fixed && <span className="cell-sub cause">{fixed}</span>}
        {causes.length > 0 && (
          <ul className="conditions">
            {causes.map((c) => (
              <li key={c.code}>{c.text}</li>
            ))}
          </ul>
        )}
        <HostDetails h={h} />
      </td>
      <td data-label="Last seen">{h.last_seen_at ? <RelTime iso={h.last_seen_at} /> : "never"}</td>
      <td className="num" data-label="Sessions">
        {h.n_sessions.toLocaleString("en-US")}
      </td>
      <td className="num" data-label="Open alerts">
        {h.open_alerts.toLocaleString("en-US")}
      </td>
      {admin && (
        <td data-label="Actions">
          <HostActions h={h} onIssued={onIssued} />
        </td>
      )}
    </tr>
  );
}

export function HostsPage() {
  usePageTitle("Hosts");
  const q = useHosts();
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [issued, setIssued] = useState<Issued | null>(null);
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
              {admin && <th scope="col">Actions</th>}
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
              <HostRow key={h.id} h={h} admin={admin} onIssued={setIssued} />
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
    </section>
  );
}
