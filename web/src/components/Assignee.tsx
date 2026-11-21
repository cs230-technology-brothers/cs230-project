import { useAssignable, type S } from "../api/queries";
import { useSession } from "../auth/session";

/** Two letters for the avatar mark: the first letters of the first two name parts of the email, else its first two. */
export function initials(email: string): string {
  const parts = (email.split("@")[0] ?? "").split(/[._+-]+/).filter(Boolean);
  const [first = "", second = ""] = parts;
  const letters = second ? first.charAt(0) + second.charAt(0) : first.slice(0, 2);
  return (letters || "?").toUpperCase();
}

/** Initials plus the full email as text, so a narrow card shows who without a hover. */
export function AssigneeLabel({ a }: { a: S["AssigneeRef"] | null }) {
  if (!a) return <span className="none">Unassigned</span>;
  return (
    <span className="assignee">
      <span className="assignee__mark" aria-hidden="true">
        {initials(a.email)}
      </span>
      <span className="assignee__email">{a.email}</span>
    </span>
  );
}

/**
 * Menu items for choosing an assignee: Unassigned, me, then the other active users. `current` marks the chosen item
 * (null is Unassigned); leave it out where there is no single current value.
 */
export function AssigneeItems({
  current,
  disabled = false,
  onPick,
}: {
  current?: string | null;
  disabled?: boolean;
  onPick: (userId: string | null) => void;
}) {
  const { session } = useSession();
  const me = session?.user.id;
  const users = useAssignable();
  const pressed = (id: string | null) => (current === undefined ? undefined : current === id);
  const others = users.data?.filter((u) => u.id !== me) ?? [];
  return (
    <>
      <button
        type="button"
        className="menu-item"
        disabled={disabled}
        aria-pressed={pressed(null)}
        onClick={() => {
          onPick(null);
        }}
      >
        Unassigned
      </button>
      {me && (
        <button
          type="button"
          className="menu-item"
          disabled={disabled}
          aria-pressed={pressed(me)}
          onClick={() => {
            onPick(me);
          }}
        >
          Assign to me
        </button>
      )}
      {others.map((u) => (
        <button
          key={u.id}
          type="button"
          className="menu-item"
          disabled={disabled}
          aria-pressed={pressed(u.id)}
          onClick={() => {
            onPick(u.id);
          }}
        >
          {u.email}
        </button>
      ))}
      {users.isError && <p className="menu-item__hint">Couldn't load the other users.</p>}
    </>
  );
}
