import { useState } from "react";
import {
  useResetPassword,
  useUnlockUser,
  useUsers,
  type UserItem,
  type UserWithPassword,
} from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice, RelTime } from "../../components/bits";
import { Icon, type IconName } from "../../components/Icon";
import { Menu } from "../../components/Menu";
import { count } from "../../lib/format";
import { usePageTitle } from "../../lib/title";
import { DisableDialog, InviteDialog, PasswordDialog, RoleDialog } from "./users/UserDialogs";
import { ROLE_LABEL, STATUS_LABEL, userError } from "./users/text";

type Dialog =
  | null
  | { kind: "invite" }
  | { kind: "role"; user: UserItem }
  | { kind: "disable"; user: UserItem };

type Reveal = { email: string; password: string; reset: boolean };

const STATUS_ICON: Record<UserItem["status"], IconName> = {
  active: "check",
  locked: "alert-triangle",
  disabled: "user-off",
  must_change_password: "key",
};

function StatusBadge({ user }: { user: UserItem }) {
  return (
    <span className={`ustatus ustatus--${user.status}`}>
      <Icon name={STATUS_ICON[user.status]} />
      {STATUS_LABEL[user.status]}
    </span>
  );
}

function UserRow({
  user,
  mine,
  onDialog,
  onReveal,
  onSaid,
}: {
  user: UserItem;
  mine: boolean;
  onDialog: (d: Dialog) => void;
  onReveal: (r: Reveal) => void;
  onSaid: (text: string) => void;
}) {
  const reset = useResetPassword();
  const unlock = useUnlockUser();
  return (
    <tr className={user.disabled ? "is-closed" : undefined}>
      <th scope="row">
        {user.email}
        {mine && <span className="tag">You</span>}
      </th>
      <td data-label="Role">{ROLE_LABEL[user.role]}</td>
      <td data-label="Status">
        <StatusBadge user={user} />
        {user.status === "locked" && <span className="cell-sub">Sign-in is blocked for now</span>}
      </td>
      <td data-label="Last sign-in">
        {user.last_login_at ? <RelTime iso={user.last_login_at} /> : "Never"}
      </td>
      <td className="row-actions-cell" data-label="Actions">
        <Menu
          className="row-menu"
          summaryClass="btn btn--sm"
          label={`Actions for ${user.email}`}
          summary={<Icon name="more" />}
        >
          <>
            <button
              type="button"
              className="menu-item"
              onClick={() => {
                onDialog({ kind: "role", user });
              }}
            >
              <Icon name="user" />
              <span>Change role…</span>
            </button>
            <button
              type="button"
              className="menu-item"
              disabled={reset.isPending}
              onClick={() => {
                reset.mutate(user.id, {
                  onSuccess: (data: UserWithPassword) => {
                    onReveal({
                      email: user.email,
                      password: data.temporary_password,
                      reset: true,
                    });
                    reset.reset();
                  },
                  onError: (e) => {
                    onSaid(`Couldn't reset the password of ${user.email}: ${userError(e)}.`);
                  },
                });
              }}
            >
              <Icon name="key" />
              <span>Reset password</span>
              <span className="menu-item__hint">A new one-time password; ends their sessions</span>
            </button>
            {user.locked && (
              <button
                type="button"
                className="menu-item"
                disabled={unlock.isPending}
                onClick={() => {
                  unlock.mutate(user.id, {
                    onSuccess: () => {
                      onSaid(`Unlocked ${user.email}.`);
                    },
                    onError: (e) => {
                      onSaid(`Couldn't unlock ${user.email}: ${userError(e)}.`);
                    },
                  });
                }}
              >
                <Icon name="shield" />
                <span>Unlock</span>
                <span className="menu-item__hint">Let them try signing in again</span>
              </button>
            )}
            <button
              type="button"
              className="menu-item"
              onClick={() => {
                onDialog({ kind: "disable", user });
              }}
            >
              <Icon name={user.disabled ? "user" : "user-off"} />
              <span>{user.disabled ? "Enable…" : "Disable…"}</span>
            </button>
          </>
        </Menu>
      </td>
    </tr>
  );
}

export function UsersPage() {
  usePageTitle("Users");
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  const users = useUsers(admin);
  const [dialog, setDialog] = useState<Dialog>(null);
  const [reveal, setReveal] = useState<Reveal | null>(null);
  const [said, setSaid] = useState("");
  const items = users.data?.items ?? [];

  if (!admin) {
    return (
      <section aria-labelledby="page-h">
        <div className="section-head">
          <h1 id="page-h">Users</h1>
        </div>
        <p className="notice" role="status">
          Only admins can manage users.
        </p>
      </section>
    );
  }

  const done = (text: string) => {
    setSaid(text);
    setDialog(null);
  };
  const close = () => {
    setDialog(null);
  };

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Users</h1>
        <p className="meta">{users.isPending ? "Loading…" : count(items.length, "user")}</p>
        <div className="row-buttons head-action">
          <button
            type="button"
            className="btn btn--primary"
            onClick={() => {
              setSaid("");
              setDialog({ kind: "invite" });
            }}
          >
            <Icon name="plus" />
            Invite user
          </button>
        </div>
      </div>
      <p className="meta groups-intro">
        Everyone who can sign in to ROGUE. Passwords are never shown after they are issued; reset
        one to get a new temporary password.
      </p>
      {users.isError && (
        <ErrorNotice what="users" error={users.error} retry={() => void users.refetch()} />
      )}
      <p className="verdict-status" role="status">
        {said}
      </p>
      <div className="table-scroll panel" role="region" aria-label="User list" tabIndex={0}>
        <table className="alerts groups">
          <caption className="sr-only">
            Users with their role, status and last sign-in. Use the actions button on a row to
            change it.
          </caption>
          <thead>
            <tr>
              <th scope="col">Email</th>
              <th scope="col">Role</th>
              <th scope="col">Status</th>
              <th scope="col">Last sign-in</th>
              <th scope="col">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {users.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={5} />
              </tr>
            )}
            {items.map((u) => (
              <UserRow
                key={u.id}
                user={u}
                mine={u.id === session.user.id}
                onDialog={(d) => {
                  setSaid("");
                  setDialog(d);
                }}
                onReveal={setReveal}
                onSaid={setSaid}
              />
            ))}
          </tbody>
        </table>
      </div>
      {dialog?.kind === "invite" && (
        <InviteDialog
          onCancel={close}
          onCreated={(u) => {
            setDialog(null);
            setSaid(`Created ${u.email}.`);
            setReveal({ email: u.email, password: u.temporary_password, reset: false });
          }}
        />
      )}
      {dialog?.kind === "role" && <RoleDialog user={dialog.user} onDone={done} onCancel={close} />}
      {dialog?.kind === "disable" && (
        <DisableDialog user={dialog.user} onDone={done} onCancel={close} />
      )}
      {reveal && (
        <PasswordDialog
          email={reveal.email}
          password={reveal.password}
          reset={reveal.reset}
          onDone={() => {
            setReveal(null);
          }}
        />
      )}
    </section>
  );
}
