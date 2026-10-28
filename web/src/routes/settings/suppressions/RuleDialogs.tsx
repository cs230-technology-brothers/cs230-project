import { useId, useState } from "react";
import { Link } from "react-router";
import {
  useCreateSuppression,
  useDeleteSuppression,
  useGroups,
  useHosts,
  useSuppressionPreview,
  useUpdateSuppression,
  type S,
  type SuppressionConditions,
  type SuppressionRule,
} from "../../../api/queries";
import { describeError } from "../../../components/bits";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { Icon } from "../../../components/Icon";
import { count, utc } from "../../../lib/format";
import { NoteField, noteOk } from "../detection/NoteField";
import {
  ConditionsText,
  dateIn,
  EFFECT_TEXT,
  expiryIn,
  expiryOn,
  expiryText,
  MAX_EXPIRY_DAYS,
  PATTERN_HELP,
} from "./text";

type Effect = SuppressionRule["effect"];
type Kind = NonNullable<SuppressionRule["pattern_kind"]>;

const NAME_MAX = 80;
const UID_MAX = 2 ** 32 - 1;
const PREVIEW_DAYS = 7;
const SHOWN = 10;

// ---- expiry -------------------------------------------------------------------------------------

type ExpiryChoice = { pick: "keep" | "7" | "30" | "90" | "date"; date: string };

/** The ISO time the choice stands for, `undefined` for "keep as it is", `null` when it isn't usable yet. */
function resolveExpiry(c: ExpiryChoice): string | null | undefined {
  if (c.pick === "keep") return undefined;
  if (c.pick === "date") return expiryOn(c.date);
  return expiryIn(Number(c.pick));
}

function ExpiryField({
  value,
  onChange,
  keepLabel,
}: {
  value: ExpiryChoice;
  onChange: (c: ExpiryChoice) => void;
  keepLabel?: string;
}) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={`${id}-pick`}>Expires</label>
      <select
        id={`${id}-pick`}
        aria-describedby={`${id}-d`}
        value={value.pick}
        onChange={(e) => {
          onChange({ ...value, pick: e.target.value as ExpiryChoice["pick"] });
        }}
      >
        {keepLabel && <option value="keep">{keepLabel}</option>}
        <option value="7">In 7 days</option>
        <option value="30">In 30 days</option>
        <option value="90">In 90 days</option>
        <option value="date">On a date…</option>
      </select>
      {value.pick === "date" && (
        <input
          type="date"
          aria-label="Expiry date"
          aria-describedby={`${id}-d`}
          min={dateIn(0)}
          max={dateIn(MAX_EXPIRY_DAYS)}
          value={value.date}
          onChange={(e) => {
            onChange({ ...value, date: e.target.value });
          }}
        />
      )}
      <span className="field__hint" id={`${id}-d`}>
        Every rule expires, at most {MAX_EXPIRY_DAYS} days from now (dates are UTC). Then its
        sessions are alerted on again.
      </span>
    </div>
  );
}

// ---- create -------------------------------------------------------------------------------------

function patternProblem(pattern: string): string | null {
  if (pattern === "") return null;
  if (pattern.length < 3) return "Use at least 3 characters.";
  if (pattern.length > 200) return "Use at most 200 characters.";
  if (!pattern.trim()) return "The text can't be only spaces.";
  return null;
}

function uidValue(text: string): number | null | "bad" {
  if (text.trim() === "") return null;
  if (!/^\d+$/.test(text.trim())) return "bad";
  const n = Number(text.trim());
  return n <= UID_MAX ? n : "bad";
}

function Preview({ conditions, enabled }: { conditions: SuppressionConditions; enabled: boolean }) {
  const preview = useSuppressionPreview();
  const key = JSON.stringify(conditions);
  const [shown, setShown] = useState<{ key: string; data: S["Preview"] } | null>(null);
  const data = shown?.key === key ? shown.data : null;
  const ids = data?.session_ids.slice(0, SHOWN) ?? [];
  return (
    <div className="supp-preview">
      <div>
        <button
          type="button"
          className="btn btn--sm"
          disabled={!enabled || preview.isPending}
          onClick={() => {
            preview.mutate(
              { ...conditions, days: PREVIEW_DAYS },
              {
                onSuccess: (d) => {
                  setShown({ key, data: d });
                },
              },
            );
          }}
        >
          {preview.isPending ? "Checking…" : "Preview"}
        </button>
      </div>
      <div role="status">
        {data && (
          <>
            <p>
              Would have matched {count(data.matched, "session")} in the last {PREVIEW_DAYS} days.
              {data.truncated && " The check stopped early, so there may be more."}
            </p>
            {ids.length > 0 && (
              <p className="meta">
                {ids.map((id, i) => (
                  <span key={id}>
                    {i > 0 && ", "}
                    <Link to={`/sessions/${String(id)}`}>Session {id}</Link>
                  </span>
                ))}
                {data.matched > ids.length && ` and ${String(data.matched - ids.length)} more`}
              </p>
            )}
          </>
        )}
      </div>
      {preview.error && (
        <p className="notice" role="alert">
          Couldn&apos;t run the preview: {describeError(preview.error)}.
        </p>
      )}
    </div>
  );
}

export function CreateRuleDialog({
  onDone,
  onCancel,
}: {
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const hosts = useHosts();
  const groups = useGroups();
  const create = useCreateSuppression();
  const [name, setName] = useState("");
  const [hostId, setHostId] = useState("");
  const [groupId, setGroupId] = useState("");
  const [uidText, setUidText] = useState("");
  const [pattern, setPattern] = useState("");
  const [kind, setKind] = useState<Kind>("contains");
  const [effect, setEffect] = useState<Effect>("suppress");
  const [reason, setReason] = useState("");
  const [expiry, setExpiry] = useState<ExpiryChoice>({ pick: "30", date: "" });

  const uid = uidValue(uidText);
  const uidBad = uid === "bad";
  const pProblem = patternProblem(pattern);
  const conditions: SuppressionConditions = {
    ...(hostId ? { host_id: hostId } : {}),
    ...(groupId ? { group_id: groupId } : {}),
    ...(typeof uid === "number" ? { uid } : {}),
    ...(pattern !== "" ? { pattern, pattern_kind: kind } : {}),
  };
  const hasCondition = Object.keys(conditions).length > 0;
  const needsScope = pattern !== "" && !hostId && !groupId && typeof uid !== "number";
  const conditionsOk = hasCondition && !uidBad && pProblem === null && !needsScope;
  const expiresAt = resolveExpiry(expiry);
  const nameTrim = name.trim();
  const valid =
    conditionsOk &&
    nameTrim.length >= 1 &&
    nameTrim.length <= NAME_MAX &&
    noteOk(reason) &&
    typeof expiresAt === "string";

  return (
    <ConfirmDialog
      title="New suppression rule"
      confirmLabel="Create rule"
      busy={create.isPending}
      canConfirm={valid}
      onCancel={onCancel}
      onConfirm={() => {
        if (typeof expiresAt !== "string") return;
        create.mutate(
          {
            name: nameTrim,
            effect,
            reason: reason.trim(),
            expires_at: expiresAt,
            enabled: true,
            ...conditions,
          },
          {
            onSuccess: () => {
              onDone(`Created the rule ${nameTrim}.`);
            },
          },
        );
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
      <fieldset className="supp-conditions">
        <legend>Applies to</legend>
        <p className="meta">Every condition you fill in must hold. Set at least one.</p>
        <div className="field">
          <label htmlFor={`${id}-host`}>Host</label>
          <select
            id={`${id}-host`}
            value={hostId}
            onChange={(e) => {
              setHostId(e.target.value);
            }}
          >
            <option value="">Any host</option>
            {hosts.data?.items.map((h) => (
              <option key={h.id} value={h.id}>
                {h.name}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-group`}>Host group</label>
          <select
            id={`${id}-group`}
            value={groupId}
            onChange={(e) => {
              setGroupId(e.target.value);
            }}
          >
            <option value="">Any group</option>
            {groups.data?.items.map((g) => (
              <option key={g.id} value={g.id}>
                {g.name}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-uid`}>User ID</label>
          <input
            id={`${id}-uid`}
            inputMode="numeric"
            autoComplete="off"
            aria-invalid={uidBad}
            aria-describedby={`${id}-uid-d`}
            value={uidText}
            onChange={(e) => {
              setUidText(e.target.value);
            }}
          />
          <span className="field__hint" id={`${id}-uid-d`}>
            {uidBad
              ? "Enter a whole number, 0 or more."
              : "The numeric Linux user, such as 1000. Leave empty for any."}
          </span>
        </div>
        <div className="supp-pattern">
          <div className="field">
            <label htmlFor={`${id}-kind`}>Commands</label>
            <select
              id={`${id}-kind`}
              value={kind}
              onChange={(e) => {
                setKind(e.target.value as Kind);
              }}
            >
              <option value="contains">contain</option>
              <option value="prefix">start with</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor={`${id}-pattern`}>Text</label>
            <input
              id={`${id}-pattern`}
              maxLength={200}
              autoComplete="off"
              spellCheck={false}
              aria-invalid={pProblem !== null || needsScope}
              aria-describedby={`${id}-pattern-d${needsScope ? ` ${id}-pattern-e` : ""}`}
              value={pattern}
              onChange={(e) => {
                setPattern(e.target.value);
              }}
            />
          </div>
        </div>
        <span className="field__hint" id={`${id}-pattern-d`}>
          {pProblem ?? "3 to 200 characters, matched literally and case-sensitively. "}
          {PATTERN_HELP}
        </span>
        {needsScope && (
          <ul className="field__errors" id={`${id}-pattern-e`}>
            <li>
              <Icon name="alert-circle" />
              Also pick a host, group or user ID: command text alone could match on any host.
            </li>
          </ul>
        )}
      </fieldset>
      <fieldset className="supp-effect">
        <legend>Effect</legend>
        {(["suppress", "lower"] as const).map((e) => (
          <label className="check" key={e}>
            <input
              type="radio"
              name={`${id}-effect`}
              checked={effect === e}
              onChange={() => {
                setEffect(e);
              }}
            />
            {EFFECT_TEXT[e]}
          </label>
        ))}
      </fieldset>
      <NoteField
        label="Reason"
        help="Why this is safe to ignore. Kept with the rule."
        value={reason}
        onChange={setReason}
      />
      <ExpiryField value={expiry} onChange={setExpiry} />
      <Preview conditions={conditions} enabled={conditionsOk} />
      {create.error && (
        <p className="notice" role="alert">
          Couldn&apos;t create the rule: {describeError(create.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

// ---- edit and delete ----------------------------------------------------------------------------

export function EditRuleDialog({
  rule,
  onDone,
  onCancel,
}: {
  rule: SuppressionRule;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const update = useUpdateSuppression();
  const [name, setName] = useState(rule.name);
  const [effect, setEffect] = useState<Effect>(rule.effect);
  const [reason, setReason] = useState(rule.reason);
  const [enabled, setEnabled] = useState(rule.enabled);
  const [expiry, setExpiry] = useState<ExpiryChoice>({ pick: "keep", date: "" });
  const nameTrim = name.trim();
  const expiresAt = resolveExpiry(expiry);
  const body = {
    ...(nameTrim !== rule.name && { name: nameTrim }),
    ...(effect !== rule.effect && { effect }),
    ...(reason.trim() !== rule.reason && { reason: reason.trim() }),
    ...(enabled !== rule.enabled && { enabled }),
    ...(typeof expiresAt === "string" && { expires_at: expiresAt }),
  };
  const valid =
    Object.keys(body).length > 0 &&
    nameTrim.length >= 1 &&
    nameTrim.length <= NAME_MAX &&
    noteOk(reason) &&
    expiresAt !== null;
  return (
    <ConfirmDialog
      title={`Edit ${rule.name}`}
      confirmLabel="Save"
      busy={update.isPending}
      canConfirm={valid}
      onCancel={onCancel}
      onConfirm={() => {
        update.mutate(
          { id: rule.id, body },
          {
            onSuccess: () => {
              onDone(`Saved ${nameTrim}.`);
            },
          },
        );
      }}
    >
      <p>
        <ConditionsText rule={rule} />
      </p>
      <p className="meta">
        The conditions can&apos;t be changed, so the audit trail always says what a rule matched. To
        change them, delete the rule and create a new one.
      </p>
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
      <fieldset className="supp-effect">
        <legend>Effect</legend>
        {(["suppress", "lower"] as const).map((e) => (
          <label className="check" key={e}>
            <input
              type="radio"
              name={`${id}-effect`}
              checked={effect === e}
              onChange={() => {
                setEffect(e);
              }}
            />
            {EFFECT_TEXT[e]}
          </label>
        ))}
      </fieldset>
      <NoteField
        label="Reason"
        help="Why this is safe to ignore. Kept with the rule."
        value={reason}
        onChange={setReason}
      />
      <ExpiryField
        value={expiry}
        onChange={setExpiry}
        keepLabel={`Keep (${expiryText(rule.expires_at)})`}
      />
      <label className="check">
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => {
            setEnabled(e.target.checked);
          }}
        />
        Enabled
      </label>
      {update.error && (
        <p className="notice" role="alert">
          Couldn&apos;t save: {describeError(update.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

export function DeleteRuleDialog({
  rule,
  onDone,
  onCancel,
}: {
  rule: SuppressionRule;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const del = useDeleteSuppression();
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
        New sessions that matched it are alerted on again. Alerts already raised, and sessions it
        suppressed earlier, stay as they are. Created {utc(rule.created_at)}.
      </p>
      {del.error && (
        <p className="notice" role="alert">
          Couldn&apos;t delete: {describeError(del.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}
