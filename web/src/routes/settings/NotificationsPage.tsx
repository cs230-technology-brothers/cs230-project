import { useState } from "react";
import { Link } from "react-router";
import {
  useDeliveries,
  useNotifyRules,
  useNotifyStatus,
  useUpdateNotifyRule,
  type NotifyDelivery,
  type NotifyRule,
  type S,
} from "../../api/queries";
import { useSession } from "../../auth/session";
import { describeError, ErrorNotice, RelTime, Severity } from "../../components/bits";
import { Icon } from "../../components/Icon";
import { age, count, utc } from "../../lib/format";
import { usePageTitle } from "../../lib/title";
import { DeleteRuleDialog, RuleDialog, TestEmailDialog } from "./notifications/RuleDialogs";
import { ENV_VARS, eventsText, scheduleText, severityText } from "./notifications/text";

type Dialog =
  | { kind: "create" }
  | { kind: "edit"; rule: NotifyRule }
  | { kind: "delete"; rule: NotifyRule }
  | { kind: "test" }
  | null;

const SHOWN_RECIPIENTS = 2;

function StatusBanner({ s, admin }: { s: S["Status"]; admin: boolean }) {
  if (!s.configured) {
    return (
      <div className="notice notice--warn mail-status" role="status">
        <p className="notice__head">
          <Icon name="alert-triangle" />
          {admin
            ? "Email is off. Set the SMTP variables below and restart the server. Rules you add now start sending once it's on."
            : "Email is off. Ask an admin to set up the mail server; rules start sending once it's on."}
        </p>
        {admin && (
          <details>
            <summary>Technical details</summary>
            <p className="meta">Set these in the server environment, then restart the stack:</p>
            <dl className="env-list">
              {ENV_VARS.map(([name, what]) => (
                <div key={name}>
                  <dt>
                    <code>{name}</code>
                  </dt>
                  <dd>{what}</dd>
                </div>
              ))}
            </dl>
          </details>
        )}
      </div>
    );
  }
  const { sent, failed, queued } = s.counts;
  return (
    <div className="notice mail-status" role="status">
      <p>
        Sending from <strong>{s.from_address}</strong> via {s.host}
        {s.port !== null && `:${String(s.port)}`}.
      </p>
      <p className="meta">
        Last sent{" "}
        {s.last_sent_at ? <span title={utc(s.last_sent_at)}>{age(s.last_sent_at)}</span> : "never"}.
        In the last {s.window_hours} hours: {count(sent, "email")} sent, {failed} failed
        {queued > 0 && `, ${String(queued)} waiting`}.
      </p>
      {failed > 0 && (
        <p className="meta">
          Last failure{" "}
          {s.last_failed_at ? (
            <span title={utc(s.last_failed_at)}>{age(s.last_failed_at)}</span>
          ) : (
            ""
          )}
          {(s.last_error_text ?? s.last_error) && <>: {s.last_error_text ?? s.last_error}</>}.
        </p>
      )}
    </div>
  );
}

function Recipients({ list }: { list: string[] }) {
  const rest = list.slice(SHOWN_RECIPIENTS);
  return (
    <>
      {list.slice(0, SHOWN_RECIPIENTS).join(", ")}
      {rest.length > 0 && (
        <>
          {" "}
          <span className="tag" title={rest.join(", ")}>
            +{rest.length}
          </span>
        </>
      )}
    </>
  );
}

function RuleRow({
  rule,
  admin,
  onEdit,
  onDelete,
  onToggled,
}: {
  rule: NotifyRule;
  admin: boolean;
  onEdit: (r: NotifyRule) => void;
  onDelete: (r: NotifyRule) => void;
  onToggled: (text: string) => void;
}) {
  const update = useUpdateNotifyRule();
  return (
    <tr>
      <th scope="row">
        {rule.name}
        {rule.include_commands && <span className="tag">With commands</span>}
      </th>
      <td data-label="Recipients">
        <Recipients list={rule.recipients} />
      </td>
      <td data-label="Severity">{severityText(rule.min_severity)}</td>
      <td data-label="Hosts">{rule.group ? `Group ${rule.group.name}` : "All hosts"}</td>
      <td data-label="Events">{eventsText(rule.events)}</td>
      <td data-label="Delivery">{scheduleText(rule)}</td>
      <td data-label="Enabled">
        {admin ? (
          <>
            <label className="check">
              <input
                type="checkbox"
                checked={rule.enabled}
                disabled={update.isPending}
                onChange={(e) => {
                  const enabled = e.target.checked;
                  update.mutate(
                    { id: rule.id, body: { enabled } },
                    {
                      onSuccess: () => {
                        onToggled(`${rule.name} is now ${enabled ? "on" : "off"}.`);
                      },
                    },
                  );
                }}
              />
              <span className="sr-only">Enabled for {rule.name}</span>
              <span aria-hidden="true">{rule.enabled ? "On" : "Off"}</span>
            </label>
            {update.error && (
              <span className="cell-sub cause" role="alert">
                Couldn&apos;t change it: {describeError(update.error)}.
              </span>
            )}
          </>
        ) : rule.enabled ? (
          "On"
        ) : (
          "Off"
        )}
      </td>
      {admin && (
        <td className="row-actions-cell" data-label="Actions">
          <div className="row-buttons">
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => {
                onEdit(rule);
              }}
            >
              Edit <span className="sr-only">{rule.name}</span>
            </button>
            <button
              type="button"
              className="btn btn--sm btn--danger"
              onClick={() => {
                onDelete(rule);
              }}
            >
              Delete <span className="sr-only">{rule.name}</span>
            </button>
          </div>
        </td>
      )}
    </tr>
  );
}

function DeliveryRow({ d }: { d: NotifyDelivery }) {
  return (
    <tr>
      <th scope="row">
        <RelTime iso={d.created_at} />
      </th>
      <td data-label="Alert">
        {d.alert_id ? (
          <>
            <Link to={`/alerts/${d.alert_id}`}>{d.title}</Link>
            <span className="cell-sub">{d.rule.name}</span>
          </>
        ) : (
          <>Test email{d.recipient && <span className="cell-sub">{d.recipient}</span>}</>
        )}
      </td>
      <td data-label="Host">{d.host ?? "–"}</td>
      <td data-label="Severity">{d.severity ? <Severity value={d.severity} /> : "–"}</td>
      <td data-label="Status">
        <span className={`delivery delivery--${d.status}`}>{d.status_text}</span>
        {d.mode === "digest" && <span className="cell-sub">In a digest</span>}
      </td>
      <td className="num" data-label="Attempts">
        {d.attempts}
      </td>
      <td data-label="Error">{d.error_text ?? d.last_error ?? "–"}</td>
    </tr>
  );
}

function Deliveries() {
  const q = useDeliveries();
  const items = q.data?.pages.flatMap((p) => p.items) ?? [];
  return (
    <div className="mail-section">
      <h2>Recent deliveries</h2>
      {q.isError && (
        <ErrorNotice what="deliveries" error={q.error} retry={() => void q.refetch()} />
      )}
      <div className="table-scroll panel" role="region" aria-label="Recent deliveries" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">
            Emails the system sent or tried to send, newest first.
          </caption>
          <thead>
            <tr>
              <th scope="col">Time</th>
              <th scope="col">Alert</th>
              <th scope="col">Host</th>
              <th scope="col">Severity</th>
              <th scope="col">Status</th>
              <th scope="col" className="num">
                Attempts
              </th>
              <th scope="col">Error</th>
            </tr>
          </thead>
          <tbody>
            {q.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={7} />
              </tr>
            )}
            {items.map((d) => (
              <DeliveryRow key={d.id} d={d} />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={7} className="empty-row">
                  Nothing sent yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {q.hasNextPage && (
        <p>
          <button
            type="button"
            className="btn"
            disabled={q.isFetchingNextPage}
            onClick={() => void q.fetchNextPage()}
          >
            {q.isFetchingNextPage ? "Loading…" : "Load more deliveries"}
          </button>
        </p>
      )}
    </div>
  );
}

export function NotificationsPage() {
  usePageTitle("Notifications");
  const status = useNotifyStatus();
  const rules = useNotifyRules();
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [dialog, setDialog] = useState<Dialog>(null);
  const [said, setSaid] = useState("");
  const items = rules.data?.items ?? [];
  const mailOff = status.data?.configured === false;
  const cols = admin ? 8 : 7;
  const done = (text: string) => {
    setSaid(text);
    setDialog(null);
  };
  const open = (d: Dialog) => {
    setSaid("");
    setDialog(d);
  };

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Notifications</h1>
        <p className="meta">{rules.isPending ? "Loading…" : count(items.length, "rule")}</p>
        {admin ? (
          <div className="row-buttons head-action">
            <button
              type="button"
              className="btn"
              disabled={mailOff}
              aria-describedby={mailOff ? "test-off" : undefined}
              title={mailOff ? "Email is off" : undefined}
              onClick={() => {
                open({ kind: "test" });
              }}
            >
              Send test email
            </button>
            {mailOff && (
              <span id="test-off" className="sr-only">
                Email is off, so a test can&apos;t be sent.
              </span>
            )}
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => {
                open({ kind: "create" });
              }}
            >
              <Icon name="plus" />
              New rule
            </button>
          </div>
        ) : (
          <p className="meta head-action">Only admins can change email rules.</p>
        )}
      </div>
      <p className="meta groups-intro">
        An email rule tells people when the system raises or changes an alert. Emails never contain
        command text unless a rule asks for it.
      </p>
      {status.isError && (
        <ErrorNotice
          what="the email status"
          error={status.error}
          retry={() => void status.refetch()}
        />
      )}
      {status.data && <StatusBanner s={status.data} admin={admin} />}
      {rules.isError && (
        <ErrorNotice what="email rules" error={rules.error} retry={() => void rules.refetch()} />
      )}
      <p className="verdict-status" role="status">
        {said}
      </p>
      <div className="table-scroll panel" role="region" aria-label="Email rules" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">
            Email rules with who gets mail, for which alerts and when.
          </caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Recipients</th>
              <th scope="col">Severity</th>
              <th scope="col">Hosts</th>
              <th scope="col">Events</th>
              <th scope="col">Delivery</th>
              <th scope="col">Enabled</th>
              {admin && (
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {rules.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={cols} />
              </tr>
            )}
            {items.map((r) => (
              <RuleRow
                key={r.id}
                rule={r}
                admin={admin}
                onEdit={(rule) => {
                  open({ kind: "edit", rule });
                }}
                onDelete={(rule) => {
                  open({ kind: "delete", rule });
                }}
                onToggled={setSaid}
              />
            ))}
            {rules.data && items.length === 0 && (
              <tr>
                <td colSpan={cols} className="empty-row">
                  No email rules.{" "}
                  {admin ? "Add one to get mail when an alert opens." : "An admin can add one."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <Deliveries />
      {dialog?.kind === "create" && (
        <RuleDialog
          rule={null}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog?.kind === "edit" && (
        <RuleDialog
          rule={dialog.rule}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog?.kind === "delete" && (
        <DeleteRuleDialog
          rule={dialog.rule}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog?.kind === "test" && (
        <TestEmailDialog
          rules={items}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
    </section>
  );
}
