import { useId, useState } from "react";
import {
  useCreateGroup,
  useDeleteGroup,
  useGroups,
  useUpdateGroup,
  type S,
} from "../../api/queries";
import { useSession } from "../../auth/session";
import { describeError, ErrorNotice } from "../../components/bits";
import { ConfirmDialog } from "../../components/ConfirmDialog";
import { Icon } from "../../components/Icon";
import { count } from "../../lib/format";
import { detectionText } from "../../lib/groups";
import { usePageTitle } from "../../lib/title";

type Group = S["HostGroup"];

const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._ -]*$/;
const DESCRIPTION_MAX = 500;

function nameOk(name: string): boolean {
  const n = name.trim();
  return n.length >= 1 && n.length <= 64 && NAME_RE.test(n);
}

/** Create (no `group`) or edit a group's name and description. */
function GroupDialog({
  group,
  onDone,
  onCancel,
}: {
  group: Group | null;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const create = useCreateGroup();
  const update = useUpdateGroup();
  const [name, setName] = useState(group?.name ?? "");
  const [description, setDescription] = useState(group?.description ?? "");
  const op = group ? update : create;
  const valid = nameOk(name) && description.length <= DESCRIPTION_MAX;
  const trimmed = name.trim();
  return (
    <ConfirmDialog
      title={group ? `Edit ${group.name}` : "New host group"}
      confirmLabel={group ? "Save" : "Create group"}
      busy={op.isPending}
      canConfirm={valid}
      onCancel={onCancel}
      onConfirm={() => {
        const body = { name: trimmed, description: description.trim() };
        const done = () => {
          onDone(group ? `Saved ${trimmed}.` : `Created the group ${trimmed}.`);
        };
        if (group) update.mutate({ id: group.id, ...body }, { onSuccess: done });
        else create.mutate(body, { onSuccess: done });
      }}
    >
      <div className="field">
        <label htmlFor={`${id}-name`}>Name</label>
        <input
          id={`${id}-name`}
          required
          maxLength={64}
          autoComplete="off"
          aria-describedby={`${id}-name-d`}
          value={name}
          onChange={(e) => {
            setName(e.target.value);
          }}
        />
        <span className="field__hint" id={`${id}-name-d`}>
          Letters, digits, dot, dash, underscore and space; up to 64. Names are unique ignoring
          case.
        </span>
      </div>
      <div className="field">
        <label htmlFor={`${id}-desc`}>Description (optional)</label>
        <textarea
          id={`${id}-desc`}
          rows={2}
          maxLength={DESCRIPTION_MAX}
          autoComplete="off"
          value={description}
          onChange={(e) => {
            setDescription(e.target.value);
          }}
        />
      </div>
      {op.error && (
        <p className="notice" role="alert">
          Couldn&apos;t save: {describeError(op.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

function DeleteDialog({
  group,
  onDone,
  onCancel,
}: {
  group: Group;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const del = useDeleteGroup();
  return (
    <ConfirmDialog
      title={`Delete ${group.name}?`}
      confirmLabel="Delete group"
      danger
      busy={del.isPending}
      onCancel={onCancel}
      onConfirm={() => {
        del.mutate(group.id, {
          onSuccess: () => {
            onDone(`Deleted the group ${group.name}.`);
          },
        });
      }}
    >
      <p>
        The group is removed
        {group.override ? ", together with its own detection setting" : ""}. Sessions and alerts
        already recorded stay.
      </p>
      {del.error && (
        <p className="notice" role="alert">
          Couldn&apos;t delete: {describeError(del.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

function Row({
  g,
  admin,
  onEdit,
  onDelete,
}: {
  g: Group;
  admin: boolean;
  onEdit: (g: Group) => void;
  onDelete: (g: Group) => void;
}) {
  const hint = useId();
  const blocked = g.n_hosts > 0;
  return (
    <tr>
      <th scope="row">{g.name}</th>
      <td data-label="Description">{g.description || <span className="none">—</span>}</td>
      <td className="num" data-label="Hosts">
        {g.n_hosts.toLocaleString("en-US")}
      </td>
      <td data-label="Detection">{detectionText(g)}</td>
      {admin && (
        <td className="row-actions-cell" data-label="Actions">
          <div className="row-buttons">
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => {
                onEdit(g);
              }}
            >
              Edit <span className="sr-only">{g.name}</span>
            </button>
            <button
              type="button"
              className="btn btn--sm btn--danger"
              aria-disabled={blocked}
              aria-describedby={blocked ? hint : undefined}
              onClick={() => {
                if (!blocked) onDelete(g);
              }}
            >
              Delete <span className="sr-only">{g.name}</span>
            </button>
          </div>
          {blocked && (
            <span className="cell-sub cause" id={hint}>
              Move its {count(g.n_hosts, "host")} to another group first.
            </span>
          )}
        </td>
      )}
    </tr>
  );
}

export function GroupsPage() {
  usePageTitle("Host groups");
  const q = useGroups();
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const [dialog, setDialog] = useState<
    { kind: "edit"; group: Group | null } | { kind: "delete"; group: Group } | null
  >(null);
  const [said, setSaid] = useState("");
  const items = q.data?.items ?? [];
  const cols = admin ? 5 : 4;
  const done = (text: string) => {
    setSaid(text);
    setDialog(null);
  };

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Host groups</h1>
        <p className="meta">{q.isPending ? "Loading…" : count(items.length, "group")}</p>
        {admin ? (
          <button
            type="button"
            className="btn btn--primary head-action"
            onClick={() => {
              setSaid("");
              setDialog({ kind: "edit", group: null });
            }}
          >
            <Icon name="plus" />
            New group
          </button>
        ) : (
          <p className="meta head-action">Only admins can change groups.</p>
        )}
      </div>
      <p className="meta groups-intro">
        A group gives its hosts their own detection setting and is a handy scope for suppression
        rules. Hosts in no group follow the global setting.
      </p>
      {q.isError && (
        <ErrorNotice what="host groups" error={q.error} retry={() => void q.refetch()} />
      )}
      <p className="verdict-status" role="status">
        {said}
      </p>
      <div className="table-scroll panel" role="region" aria-label="Host group list" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">Host groups with their hosts and detection setting.</caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">Description</th>
              <th scope="col" className="num">
                Hosts
              </th>
              <th scope="col">Detection</th>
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
            {items.map((g) => (
              <Row
                key={g.id}
                g={g}
                admin={admin}
                onEdit={(group) => {
                  setSaid("");
                  setDialog({ kind: "edit", group });
                }}
                onDelete={(group) => {
                  setSaid("");
                  setDialog({ kind: "delete", group });
                }}
              />
            ))}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={cols} className="empty-row">
                  No groups yet.{" "}
                  {admin
                    ? "Create one to give a set of hosts their own detection setting."
                    : "An admin can create the first group."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {dialog?.kind === "edit" && (
        <GroupDialog
          group={dialog.group}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
      {dialog?.kind === "delete" && (
        <DeleteDialog
          group={dialog.group}
          onDone={done}
          onCancel={() => {
            setDialog(null);
          }}
        />
      )}
    </section>
  );
}
