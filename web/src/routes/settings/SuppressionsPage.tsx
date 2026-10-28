import { useState } from "react";
import { useSearchParams } from "react-router";
import { useSuppressions, useUpdateSuppression, type SuppressionRule } from "../../api/queries";
import { useSession } from "../../auth/session";
import { describeError, ErrorNotice } from "../../components/bits";
import { Icon } from "../../components/Icon";
import { age, count, utc } from "../../lib/format";
import { usePageTitle } from "../../lib/title";
import { CreateRuleDialog, DeleteRuleDialog, EditRuleDialog } from "./suppressions/RuleDialogs";
import { ConditionsText, EFFECT_TEXT, expiryText, isExpired } from "./suppressions/text";

type Dialog =
  | { kind: "create" }
  | { kind: "edit"; rule: SuppressionRule }
  | { kind: "delete"; rule: SuppressionRule }
  | null;

function Row({
  rule,
  admin,
  linked,
  onEdit,
  onDelete,
  onToggled,
}: {
  rule: SuppressionRule;
  admin: boolean;
  linked: boolean;
  onEdit: (r: SuppressionRule) => void;
  onDelete: (r: SuppressionRule) => void;
  onToggled: (text: string) => void;
}) {
  const update = useUpdateSuppression();
  const expired = isExpired(rule);
  return (
    <tr
      id={`rule-${rule.id}`}
      className={expired ? "is-expired" : linked ? "is-linked" : undefined}
      aria-current={linked ? "true" : undefined}
    >
      <th scope="row">
        {rule.name}
        {expired && <span className="tag">Expired</span>}
        <span className="cell-sub">{rule.reason}</span>
      </th>
      <td data-label="Applies to">
        <ConditionsText rule={rule} />
      </td>
      <td data-label="Effect">{EFFECT_TEXT[rule.effect]}</td>
      <td data-label="Expires">
        <span title={utc(rule.expires_at)}>{expiryText(rule.expires_at)}</span>
      </td>
      <td className="num" data-label="Hits">
        {rule.hit_count.toLocaleString("en-US")}
      </td>
      <td data-label="Last hit">
        <span title={rule.last_hit_at ? utc(rule.last_hit_at) : undefined}>
          {age(rule.last_hit_at)}
        </span>
      </td>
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

export function SuppressionsPage() {
  usePageTitle("Suppressions");
  const q = useSuppressions();
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [params] = useSearchParams();
  const linked = params.get("rule");
  const [dialog, setDialog] = useState<Dialog>(null);
  const [said, setSaid] = useState("");
  const items = q.data?.items ?? [];
  const cols = admin ? 8 : 7;
  const done = (text: string) => {
    setSaid(text);
    setDialog(null);
  };

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Suppressions</h1>
        <p className="meta">{q.isPending ? "Loading…" : count(items.length, "rule")}</p>
        {admin ? (
          <button
            type="button"
            className="btn btn--primary head-action"
            onClick={() => {
              setSaid("");
              setDialog({ kind: "create" });
            }}
          >
            <Icon name="plus" />
            New rule
          </button>
        ) : (
          <p className="meta head-action">Only admins can change suppression rules.</p>
        )}
      </div>
      <p className="meta groups-intro">
        A rule keeps known, expected activity from raising alerts, such as an automation tool on one
        host. It only applies when every command in a session fits, and sessions with blocked
        commands are never suppressed. The session is still scored and stored. Every rule expires.
      </p>
      {q.isError && (
        <ErrorNotice what="suppression rules" error={q.error} retry={() => void q.refetch()} />
      )}
      <p className="verdict-status" role="status">
        {said}
      </p>
      <div className="table-scroll panel" role="region" aria-label="Suppression rules" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">
            Suppression rules with what they match, their effect, expiry and hits.
          </caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Applies to</th>
              <th scope="col">Effect</th>
              <th scope="col">Expires</th>
              <th scope="col" className="num">
                Hits
              </th>
              <th scope="col">Last hit</th>
              <th scope="col">Enabled</th>
              {admin && (
                <th scope="col">
                  <span className="sr-only">Actions</span>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {q.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={cols} />
              </tr>
            )}
            {items.map((r) => (
              <Row
                key={r.id}
                rule={r}
                admin={admin}
                linked={r.id === linked}
                onEdit={(rule) => {
                  setSaid("");
                  setDialog({ kind: "edit", rule });
                }}
                onDelete={(rule) => {
                  setSaid("");
                  setDialog({ kind: "delete", rule });
                }}
                onToggled={setSaid}
              />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={cols} className="empty-row">
                  No suppression rules.{" "}
                  {admin
                    ? "Add one to quiet an expected, harmless pattern."
                    : "An admin can add one."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {dialog?.kind === "create" && (
        <CreateRuleDialog
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog?.kind === "edit" && (
        <EditRuleDialog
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
    </section>
  );
}
