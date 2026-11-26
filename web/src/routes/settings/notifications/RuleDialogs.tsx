import { useId, useState, type KeyboardEvent } from "react";
import {
  useCreateNotifyRule,
  useDeleteNotifyRule,
  useGroups,
  useSendTestEmail,
  useUpdateNotifyRule,
  type NotifyRule,
} from "../../../api/queries";
import { useSession } from "../../../auth/session";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { SEV_LABEL } from "../../../lib/format";
import {
  EVENT_TEXT,
  EVENTS,
  hourText,
  MAX_COMMANDS,
  MAX_RECIPIENTS,
  NAME_MAX,
  parseRecipients,
  ruleError,
  SEVERITIES,
  testError,
  type NotifyEvent,
} from "./text";

// ---- recipients ---------------------------------------------------------------------------------

function RecipientsField({
  chips,
  onChips,
  pending,
  onPending,
}: {
  chips: string[];
  onChips: (c: string[]) => void;
  pending: string;
  onPending: (t: string) => void;
}) {
  const id = useId();
  const parsed = parseRecipients(chips, pending);
  const [shown, setShown] = useState(false);
  const problem = parsed.tooMany
    ? `At most ${String(MAX_RECIPIENTS)} recipients.`
    : shown && parsed.bad.length > 0
      ? `${parsed.bad.join(", ")} ${parsed.bad.length > 1 ? "aren't" : "isn't"} a valid email address.`
      : null;

  // Turns the valid typed entries into chips; the rest stays in the box.
  const commit = () => {
    const next = parseRecipients(chips, pending);
    if (next.tooMany) return;
    if (next.list.length > chips.length) onChips(next.list);
    onPending(next.bad.join(" "));
    setShown(next.bad.length > 0);
  };
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === "," || e.key === ";" || e.key === " ") {
      e.preventDefault();
      commit();
    } else if (e.key === "Backspace" && pending === "" && chips.length > 0) {
      onChips(chips.slice(0, -1));
    }
  };

  return (
    <div className="field">
      <label htmlFor={`${id}-in`}>Recipients</label>
      <div className="chip-input">
        {chips.length > 0 && (
          <ul className="addr-chips" aria-label="Recipients added">
            {chips.map((a) => (
              <li key={a} className="addr-chip">
                <span>{a}</span>
                <button
                  type="button"
                  className="addr-chip__x"
                  onClick={() => {
                    onChips(chips.filter((c) => c !== a));
                  }}
                >
                  <span aria-hidden="true">×</span>
                  <span className="sr-only">Remove {a}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
        <input
          id={`${id}-in`}
          type="text"
          inputMode="email"
          autoComplete="off"
          spellCheck={false}
          aria-invalid={problem !== null}
          aria-describedby={`${id}-d`}
          value={pending}
          onChange={(e) => {
            onPending(e.target.value);
            setShown(false);
          }}
          onKeyDown={onKey}
          onBlur={commit}
        />
      </div>
      <span className="field__hint" id={`${id}-d`}>
        {problem ?? `Press Enter or comma after each address. Up to ${String(MAX_RECIPIENTS)}.`}
      </span>
    </div>
  );
}

// ---- create and edit ----------------------------------------------------------------------------

const same = <T,>(a: T[], b: T[]) => a.length === b.length && a.every((x, i) => x === b[i]);

/** Create (no `rule`) or edit a notification rule. */
export function RuleDialog({
  rule,
  onDone,
  onCancel,
}: {
  rule: NotifyRule | null;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const groups = useGroups();
  const create = useCreateNotifyRule();
  const update = useUpdateNotifyRule();
  const op = rule ? update : create;
  const [name, setName] = useState(rule?.name ?? "");
  const [chips, setChips] = useState(rule?.recipients ?? []);
  const [pending, setPending] = useState("");
  const [minSev, setMinSev] = useState(rule?.min_severity ?? "medium");
  const [groupId, setGroupId] = useState(rule?.group?.id ?? "");
  const [events, setEvents] = useState<NotifyEvent[]>(rule?.events ?? [...EVENTS]);
  const [mode, setMode] = useState(rule?.mode ?? "immediate");
  const [hour, setHour] = useState(rule?.digest_hour ?? 8);
  const [commands, setCommands] = useState(rule?.include_commands ?? false);

  const nameTrim = name.trim();
  const rcpt = parseRecipients(chips, pending);
  const evs = EVENTS.filter((e) => events.includes(e));
  const withCommands = mode === "immediate" && commands;
  const body = {
    name: nameTrim,
    recipients: rcpt.list,
    min_severity: minSev,
    group_id: groupId || null,
    events: evs,
    mode,
    digest_hour: hour,
    include_commands: withCommands,
  };
  const changed =
    !rule ||
    nameTrim !== rule.name ||
    !same(rcpt.list, rule.recipients) ||
    minSev !== rule.min_severity ||
    (groupId || null) !== (rule.group?.id ?? null) ||
    !same(
      evs,
      EVENTS.filter((e) => rule.events.includes(e)),
    ) ||
    mode !== rule.mode ||
    (mode === "daily_digest" && hour !== rule.digest_hour) ||
    withCommands !== rule.include_commands;
  const valid =
    changed &&
    nameTrim.length >= 1 &&
    nameTrim.length <= NAME_MAX &&
    rcpt.list.length >= 1 &&
    !rcpt.tooMany &&
    rcpt.bad.length === 0 &&
    evs.length > 0;

  return (
    <ConfirmDialog
      title={rule ? `Edit ${rule.name}` : "New email rule"}
      confirmLabel={rule ? "Save" : "Create rule"}
      busy={op.isPending}
      canConfirm={valid}
      onCancel={onCancel}
      onConfirm={() => {
        const done = () => {
          onDone(rule ? `Saved ${nameTrim}.` : `Created the rule ${nameTrim}.`);
        };
        if (rule) update.mutate({ id: rule.id, body }, { onSuccess: done });
        else create.mutate({ ...body, enabled: true }, { onSuccess: done });
      }}
    >
      <div className="field">
        <label htmlFor={`${id}-name`}>Name</label>
        <input
          id={`${id}-name`}
          required
          maxLength={NAME_MAX}
          autoComplete="off"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
          }}
        />
      </div>
      <RecipientsField chips={chips} onChips={setChips} pending={pending} onPending={setPending} />
      <div className="field">
        <label htmlFor={`${id}-sev`}>Minimum severity</label>
        <select
          id={`${id}-sev`}
          value={minSev}
          onChange={(e) => {
            setMinSev(e.target.value as typeof minSev);
          }}
        >
          {SEVERITIES.map((s) => (
            <option key={s} value={s}>
              {s === "high" ? `${SEV_LABEL.high} only` : `${SEV_LABEL[s]} and above`}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label htmlFor={`${id}-group`}>Hosts</label>
        <select
          id={`${id}-group`}
          value={groupId}
          onChange={(e) => {
            setGroupId(e.target.value);
          }}
        >
          <option value="">All hosts</option>
          {groups.data?.items.map((g) => (
            <option key={g.id} value={g.id}>
              Group {g.name}
            </option>
          ))}
        </select>
      </div>
      <fieldset className="supp-effect">
        <legend>Send an email when</legend>
        {EVENTS.map((e) => (
          <label className="check" key={e}>
            <input
              type="checkbox"
              checked={events.includes(e)}
              onChange={(ev) => {
                setEvents(ev.target.checked ? [...events, e] : events.filter((x) => x !== e));
              }}
            />
            {EVENT_TEXT[e]}
          </label>
        ))}
      </fieldset>
      <fieldset className="supp-effect">
        <legend>Delivery</legend>
        <label className="check">
          <input
            type="radio"
            name={`${id}-mode`}
            checked={mode === "immediate"}
            onChange={() => {
              setMode("immediate");
            }}
          />
          Immediately
        </label>
        <label className="check">
          <input
            type="radio"
            name={`${id}-mode`}
            checked={mode === "daily_digest"}
            onChange={() => {
              setMode("daily_digest");
            }}
          />
          One daily digest
        </label>
        {mode === "daily_digest" && (
          <div className="field">
            <label htmlFor={`${id}-hour`}>Send the digest at</label>
            <select
              id={`${id}-hour`}
              value={hour}
              onChange={(e) => {
                setHour(Number(e.target.value));
              }}
            >
              {Array.from({ length: 24 }, (_, h) => (
                <option key={h} value={h}>
                  {hourText(h)}
                </option>
              ))}
            </select>
          </div>
        )}
      </fieldset>
      <div className="mail-cmd">
        <label className="check">
          <input
            type="checkbox"
            checked={withCommands}
            disabled={mode !== "immediate"}
            aria-describedby={`${id}-cmd-d`}
            onChange={(e) => {
              setCommands(e.target.checked);
            }}
          />
          Include up to {MAX_COMMANDS} redacted commands
        </label>
        <span className="field__hint" id={`${id}-cmd-d`}>
          Email leaves this system and may be stored by mail providers. Commands are redacted on the
          host first, but redaction can miss things. Turn this on only for people who may see what
          was run. {mode !== "immediate" && "Not available in a daily digest."}
        </span>
      </div>
      {op.error && (
        <p className="notice" role="alert">
          Couldn&apos;t save the rule: {ruleError(op.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

// ---- delete and test ----------------------------------------------------------------------------

export function DeleteRuleDialog({
  rule,
  onDone,
  onCancel,
}: {
  rule: NotifyRule;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const del = useDeleteNotifyRule();
  return (
    <ConfirmDialog
      title={`Delete ${rule.name}?`}
      confirmLabel="Delete rule"
      danger
      busy={del.isPending}
      onCancel={onCancel}
      onConfirm={() => {
        del.mutate(rule.id, {
          onSuccess: () => {
            onDone(`Deleted the rule ${rule.name}.`);
          },
        });
      }}
    >
      <p>
        Its recipients stop getting email. Emails already sent stay in the list of recent
        deliveries.
      </p>
      {del.error && (
        <p className="notice" role="alert">
          Couldn&apos;t delete: {ruleError(del.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

export function TestEmailDialog({
  rules,
  onDone,
  onCancel,
}: {
  rules: NotifyRule[];
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const { session } = useSession();
  const own = session?.user.email ?? "";
  const send = useSendTestEmail();
  const others = [...new Set(rules.flatMap((r) => r.recipients))].filter(
    (a) => a.toLowerCase() !== own.toLowerCase(),
  );
  const [to, setTo] = useState(own || others[0] || "");
  return (
    <ConfirmDialog
      title="Send test email"
      confirmLabel="Send"
      busy={send.isPending}
      canConfirm={to !== ""}
      onCancel={onCancel}
      onConfirm={() => {
        send.mutate(to, {
          onSuccess: () => {
            onDone(`Test email to ${to} is on its way. Its status shows under recent deliveries.`);
          },
        });
      }}
    >
      <div className="field">
        <label htmlFor={`${id}-to`}>Send to</label>
        <select
          id={`${id}-to`}
          value={to}
          onChange={(e) => {
            setTo(e.target.value);
          }}
        >
          {own && <option value={own}>{own} (you)</option>}
          {others.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </select>
        <span className="field__hint">
          Your own address or a recipient of a rule. Up to 5 test emails per hour.
        </span>
      </div>
      {send.error && (
        <p className="notice" role="alert">
          {testError(send.error)}
        </p>
      )}
    </ConfirmDialog>
  );
}
