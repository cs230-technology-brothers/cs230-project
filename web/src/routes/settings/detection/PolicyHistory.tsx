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

/** Every trigger off: the server's `detection_off` warning, so nothing would alert. */
function detectionOff(v: Version): boolean {
  return !(v.values.rolling || v.values.cusum || v.values.scrub_evasion);
}

/** The rows of `to` that differ from `from` as "old → new" (all of `to` without a `from`). */
function changedRows(from: Version | undefined, to: Version): [string, string][] {
  const before = new Map(from ? valueRows(from.values) : []);
  return valueRows(to.values).flatMap(([k, value]): [string, string][] => {
    const old = before.get(k);
    if (from && old === value) return [];
    return [[k, old === undefined ? value : `${old} → ${value}`]];
  });
}

function RestoreDialog({
  version,
  current,
  scope,
  onDone,
  onCancel,
}: {
  version: Version;
  /** The version in force in this scope, when the history lists one. */
  current: Version | undefined;
  /** Where it applies: the group's name, or null for the global setting. */
  scope: string | null;
  onDone: (saved: S["ActivePolicy"]) => void;
  onCancel: () => void;
}) {
  const [note, setNote] = useState("");
  const restore = useRestorePolicy();
  const rows = changedRows(current, version);
  const now = current ? `${setting(current)} ${label(current)}` : null;
  const target = `${setting(version)} ${label(version)}`;
  return (
    <ConfirmDialog
      title={`Restore ${label(version)}?`}
      confirmLabel="Restore"
      busyLabel="Restoring…"
      busy={restore.isPending}
      canConfirm={noteOk(note) && version.id !== null}
      onCancel={onCancel}
      onConfirm={() => {
        if (version.id === null) return;
        restore.mutate({ id: version.id, note: note.trim() }, { onSuccess: onDone });
      }}
    >
      <p>
        {now ? (
          <>
            Replace <strong>{now}</strong> with <strong>{target}</strong>
          </>
        ) : (
          <>
            Use <strong>{target}</strong> instead of the setting in force
          </>
        )}{" "}
        {scope ? (
          <>
            for hosts in <strong>{scope}</strong>
          </>
        ) : (
          "for all hosts that have no group setting of their own"
        )}
        . It is saved as a new version. New sessions are judged by it right away; alerts already
        raised keep the setting they fired under.
      </p>
      {detectionOff(version) && (
        <p className="notice" role="alert">
          Every trigger is off in {label(version)}: restoring it means nothing will alert.
        </p>
      )}
      {rows.length === 0 ? (
        <p className="meta">Its values are the same as the ones in force.</p>
      ) : (
        <>
          <p>{current ? "Values that change:" : "Its values:"}</p>
          <dl className="facts">
            {rows.map(([k, value]) => (
              <Fragment key={k}>
                <dt>{k}</dt>
                <dd>{value}</dd>
              </Fragment>
            ))}
          </dl>
        </>
      )}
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

export function PolicyHistory({
  canEdit,
  groupId = null,
  groupName = null,
}: {
  canEdit: boolean;
  groupId?: Scope;
  /** The group's name when `groupId` is set. */
  groupName?: string | null;
}) {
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
          current={items.find((v) => v.active)}
          scope={groupId === null ? null : (groupName ?? "this group")}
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
