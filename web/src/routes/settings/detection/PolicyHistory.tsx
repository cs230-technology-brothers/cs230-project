import { Fragment, useId, useState } from "react";
import { useRestorePolicy, usePolicyHistory, type S, type Scope } from "../../../api/queries";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { describeError, ErrorNotice } from "../../../components/bits";
import { shortUtc, utc } from "../../../lib/format";
import { valueRows } from "./copy";
import { NoteField, noteOk } from "./NoteField";

type Version = S["PolicyVersion"];

function label(v: Version): string {
  return v.version === null ? "default" : `v${String(v.version)}`;
}

function setting(v: Version): string {
  return v.kind === "preset" ? v.name : "Advanced";
}

function RestoreDialog({
  version,
  onDone,
  onCancel,
}: {
  version: Version;
  onDone: (saved: S["ActivePolicy"]) => void;
  onCancel: () => void;
}) {
  const [note, setNote] = useState("");
  const restore = useRestorePolicy();
  return (
    <ConfirmDialog
      title={`Restore ${label(version)}?`}
      confirmLabel="Restore"
      busy={restore.isPending}
      canConfirm={noteOk(note) && version.id !== null}
      onCancel={onCancel}
      onConfirm={() => {
        if (version.id === null) return;
        restore.mutate({ id: version.id, note: note.trim() }, { onSuccess: onDone });
      }}
    >
      <p>
        This saves a new version with the values of <strong>{setting(version)}</strong>{" "}
        {label(version)} and makes it the setting in force. Alerts already raised keep the setting
        they fired under.
      </p>
      <NoteField
        label="Why are you restoring it?"
        help="Kept in the history."
        value={note}
        onChange={setNote}
      />
      {restore.error && (
        <p className="notice" role="alert">
          Couldn&apos;t restore: {describeError(restore.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

function Values({ v }: { v: Version }) {
  return (
    <details className="history__values">
      <summary>
        View values <span className="sr-only">of {label(v)}</span>
      </summary>
      <dl className="facts">
        {valueRows(v.values).map(([k, value]) => (
          <Fragment key={k}>
            <dt>{k}</dt>
            <dd>{value}</dd>
          </Fragment>
        ))}
      </dl>
    </details>
  );
}

export function PolicyHistory({ canEdit, groupId = null }: { canEdit: boolean; groupId?: Scope }) {
  const id = useId();
  const history = usePolicyHistory(groupId);
  const [restoring, setRestoring] = useState<Version | null>(null);
  const [said, setSaid] = useState<string | null>(null);
  const items = history.data?.items ?? [];

  return (
    <section className="history" aria-labelledby={`${id}-h`}>
      <h2 className="detection-h" id={`${id}-h`}>
        History
      </h2>
      <div role="status">{said && <p className="notice">{said}</p>}</div>
      {history.isError && (
        <ErrorNotice
          what="the history"
          error={history.error}
          retry={() => void history.refetch()}
        />
      )}
      {history.data && items.length === 0 && (
        <p className="meta">
          {groupId ? "This group has never had a setting of its own." : "No versions saved yet."}
        </p>
      )}
      {items.length > 0 && (
        <div
          className="table-scroll panel"
          role="region"
          aria-label="Saved detection settings"
          tabIndex={0}
        >
          <table className="alerts history__table">
            <caption className="sr-only">Saved detection settings, newest first</caption>
            <thead>
              <tr>
                <th scope="col">Version</th>
                <th scope="col">Setting</th>
                <th scope="col">By</th>
                <th scope="col">When</th>
                <th scope="col">Note</th>
                <th scope="col">Values</th>
                {canEdit && (
                  <th scope="col">
                    <span className="sr-only">Actions</span>
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {items.map((v) => (
                <tr key={v.id ?? "default"}>
                  <th scope="row">
                    {label(v)}
                    {v.active && <span className="tag tag--current">In force</span>}
                  </th>
                  <td>{setting(v)}</td>
                  <td>{v.created_by ?? "—"}</td>
                  <td>
                    <time dateTime={v.created_at ?? undefined} title={utc(v.created_at)}>
                      {shortUtc(v.created_at)} UTC
                    </time>
                  </td>
                  <td>{v.note ?? "—"}</td>
                  <td>
                    <Values v={v} />
                  </td>
                  {canEdit && (
                    <td>
                      {!v.active && v.id !== null && (
                        <button
                          type="button"
                          className="btn btn--sm"
                          onClick={() => {
                            setSaid(null);
                            setRestoring(v);
                          }}
                        >
                          Restore <span className="sr-only">{label(v)}</span>
                        </button>
                      )}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {restoring && (
        <RestoreDialog
          version={restoring}
          onCancel={() => {
            setRestoring(null);
          }}
          onDone={(done) => {
            setSaid(
              `Restored ${label(restoring)}: ${done.name}${done.version === null ? "" : ` v${String(done.version)}`} is now in force.`,
            );
            setRestoring(null);
          }}
        />
      )}
    </section>
  );
}
