import { useId, useState } from "react";
import { useRemoveOverride, type S } from "../../../api/queries";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { describeError } from "../../../components/bits";
import { detectionText } from "../../../lib/groups";
import { NoteField, noteOk } from "./NoteField";

type Group = S["HostGroup"];

/** "Balanced v1", or "Balanced (default)" when nothing has been saved. */
export function policyLabel(active: S["ActivePolicy"]): string {
  return active.version === null
    ? `${active.name} (default)`
    : `${active.name} v${String(active.version)}`;
}

/** Global, or one group; the choice lives in the address (`?group=`) so a scope can be linked. */
export function ScopeSelect({
  groups,
  value,
  onChange,
}: {
  groups: Group[];
  value: string | null;
  onChange: (id: string | null) => void;
}) {
  const id = useId();
  return (
    <div className="field scope">
      <label htmlFor={id}>Applies to</label>
      <select
        id={id}
        value={value ?? ""}
        aria-describedby={`${id}-d`}
        onChange={(e) => {
          onChange(e.target.value === "" ? null : e.target.value);
        }}
      >
        <option value="">All hosts (default)</option>
        {groups.map((g) => (
          <option key={g.id} value={g.id}>
            {g.name} · {detectionText(g)}
          </option>
        ))}
      </select>
      <span className="field__hint" id={`${id}-d`}>
        The default covers every host that isn&apos;t in a group with its own setting.
      </span>
    </div>
  );
}

/** What a group with no setting of its own follows; admins can start an override from here. */
export function InheritedPanel({
  group,
  active,
  canEdit,
  creating,
  onCreate,
  onCancel,
}: {
  group: S["GroupRef"];
  active: S["ActivePolicy"];
  canEdit: boolean;
  creating: boolean;
  onCreate: () => void;
  onCancel: () => void;
}) {
  return (
    <div className="panel pad detection-now">
      <h2>In force now</h2>
      <p className="detection-now__line">
        <span>Inherits global ({policyLabel(active)})</span>
        {canEdit && !creating && (
          <button type="button" className="btn btn--sm" onClick={onCreate}>
            Create override
          </button>
        )}
        {canEdit && creating && (
          <button type="button" className="btn btn--sm" onClick={onCancel}>
            Cancel override
          </button>
        )}
      </p>
      <p className="meta">
        {creating
          ? `Pick a setting below and save it to give ${group.name} its own.`
          : `${group.name} has no setting of its own, so its hosts follow the global one.`}
      </p>
    </div>
  );
}

function RemoveDialog({
  group,
  onDone,
  onCancel,
}: {
  group: S["GroupRef"];
  onDone: (global: S["ActivePolicy"]) => void;
  onCancel: () => void;
}) {
  const [note, setNote] = useState("");
  const remove = useRemoveOverride();
  return (
    <ConfirmDialog
      title={`Remove the override of ${group.name}?`}
      confirmLabel="Remove override"
      danger
      busy={remove.isPending}
      canConfirm={noteOk(note)}
      onCancel={onCancel}
      onConfirm={() => {
        remove.mutate({ groupId: group.id, note: note.trim() }, { onSuccess: onDone });
      }}
    >
      <p>
        Hosts in <strong>{group.name}</strong> go back to the global setting right away. Alerts
        already raised keep the setting they fired under, and the override stays in the history.
      </p>
      <NoteField
        label="Why are you removing it?"
        help="Kept in the audit log."
        value={note}
        onChange={setNote}
      />
      {remove.error && (
        <p className="notice" role="alert">
          Couldn&apos;t remove it: {describeError(remove.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

/** Admin action under an override's summary. */
export function RemoveOverride({
  group,
  onDone,
}: {
  group: S["GroupRef"];
  onDone: (text: string) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <div>
        <button
          type="button"
          className="btn"
          onClick={() => {
            setOpen(true);
          }}
        >
          Remove override (back to global)
        </button>
      </div>
      {open && (
        <RemoveDialog
          group={group}
          onCancel={() => {
            setOpen(false);
          }}
          onDone={(global) => {
            setOpen(false);
            onDone(`${group.name} now follows the global setting, ${policyLabel(global)}.`);
          }}
        />
      )}
    </>
  );
}
