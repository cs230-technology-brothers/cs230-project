import { useId, useState } from "react";
import { useGroups, useSetHostGroup, type S } from "../../api/queries";
import { describeError } from "../../components/bits";
import { ConfirmDialog } from "../../components/ConfirmDialog";
import { detectionText } from "../../lib/groups";

/** Move a host into a group, or out of it. The host's detection setting is its group's override, if it has one. */
export function MoveGroupDialog({
  host,
  onDone,
  onCancel,
}: {
  host: S["Host"];
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const groups = useGroups();
  const move = useSetHostGroup();
  const current = host.group?.id ?? "";
  const [choice, setChoice] = useState<string | null>(null);
  const picked = choice ?? current;
  const target = groups.data?.items.find((g) => g.id === picked);
  return (
    <ConfirmDialog
      title={`Move ${host.name} to a group`}
      confirmLabel="Move host"
      busy={move.isPending}
      canConfirm={groups.isSuccess && picked !== current}
      onCancel={onCancel}
      onConfirm={() => {
        move.mutate(
          { hostId: host.id, groupId: picked === "" ? null : picked },
          {
            onSuccess: () => {
              onDone(
                target
                  ? `Moved ${host.name} to ${target.name}.`
                  : `Took ${host.name} out of its group.`,
              );
            },
          },
        );
      }}
    >
      <div className="field">
        <label htmlFor={`${id}-group`}>Group</label>
        <select
          id={`${id}-group`}
          value={picked}
          disabled={!groups.isSuccess}
          aria-describedby={`${id}-d`}
          onChange={(e) => {
            setChoice(e.target.value);
          }}
        >
          <option value="">No group</option>
          {groups.data?.items.map((g) => (
            <option key={g.id} value={g.id}>
              {g.name}
            </option>
          ))}
        </select>
        <span className="field__hint" id={`${id}-d`}>
          {groups.isError
            ? "The groups could not be loaded."
            : target
              ? `${target.name}: ${detectionText(target)}. New sessions on this host are judged by it.`
              : "With no group, the host follows the global detection setting."}
        </span>
      </div>
      {move.error && (
        <p className="notice" role="alert">
          Couldn&apos;t move the host: {describeError(move.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}
