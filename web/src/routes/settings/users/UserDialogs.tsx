import { useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  useCreateUser,
  useResetPassword,
  useUpdateUser,
  type Role,
  type UserItem,
  type UserWithPassword,
} from "../../../api/queries";
import { ConfirmDialog } from "../../../components/ConfirmDialog";
import { useDialogFocus } from "../../../components/useDialogFocus";
import { EMAIL_MAX, ROLE_LABEL, userError, validEmail } from "./text";

const ROLES: Role[] = ["analyst", "admin"];

function RoleSelect({
  id,
  value,
  onChange,
}: {
  id: string;
  value: Role;
  onChange: (r: Role) => void;
}) {
  return (
    <div className="field">
      <label htmlFor={id}>Role</label>
      <select
        id={id}
        value={value}
        onChange={(e) => {
          onChange(e.target.value as Role);
        }}
      >
        {ROLES.map((r) => (
          <option key={r} value={r}>
            {ROLE_LABEL[r]}
          </option>
        ))}
      </select>
      <span className="field__hint">
        Analysts review alerts. Admins also manage users, hosts and settings.
      </span>
    </div>
  );
}

export function InviteDialog({
  onCreated,
  onCancel,
}: {
  onCreated: (user: UserWithPassword) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const create = useCreateUser();
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<Role>("analyst");
  const address = email.trim();
  return (
    <ConfirmDialog
      title="Invite user"
      confirmLabel="Create user"
      busy={create.isPending}
      canConfirm={validEmail(address)}
      onCancel={onCancel}
      onConfirm={() => {
        create.mutate(
          { email: address, role },
          {
            onSuccess: (user) => {
              onCreated(user);
              create.reset();
            },
          },
        );
      }}
    >
      <p>
        This creates the account and shows a temporary password once. Share it with them securely;
        they must choose their own password at first sign-in.
      </p>
      <div className="field">
        <label htmlFor={`${id}-email`}>Email</label>
        <input
          id={`${id}-email`}
          type="text"
          inputMode="email"
          autoComplete="off"
          spellCheck={false}
          maxLength={EMAIL_MAX}
          value={email}
          onChange={(e) => {
            setEmail(e.target.value);
          }}
        />
      </div>
      <RoleSelect id={`${id}-role`} value={role} onChange={setRole} />
      {create.error && (
        <p className="notice" role="alert">
          Couldn&apos;t create the user: {userError(create.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

export function RoleDialog({
  user,
  onDone,
  onCancel,
}: {
  user: UserItem;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const update = useUpdateUser();
  const [role, setRole] = useState<Role>(user.role);
  return (
    <ConfirmDialog
      title={`Change role of ${user.email}`}
      confirmLabel="Save role"
      busy={update.isPending}
      canConfirm={role !== user.role}
      onCancel={onCancel}
      onConfirm={() => {
        update.mutate(
          { id: user.id, body: { role } },
          {
            onSuccess: () => {
              onDone(`${user.email} is now ${ROLE_LABEL[role].toLowerCase()}.`);
            },
          },
        );
      }}
    >
      <RoleSelect id={id} value={role} onChange={setRole} />
      {update.error && (
        <p className="notice" role="alert">
          Couldn&apos;t change the role: {userError(update.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

/** Reset is destructive (the user is signed out everywhere and their old password stops working): it asks first. */
export function ResetDialog({
  user,
  onReset,
  onCancel,
}: {
  user: UserItem;
  onReset: (data: UserWithPassword) => void;
  onCancel: () => void;
}) {
  const reset = useResetPassword();
  return (
    <ConfirmDialog
      title={`Reset the password of ${user.email}?`}
      confirmLabel="Reset password"
      busyLabel="Resetting…"
      danger
      busy={reset.isPending}
      onCancel={onCancel}
      onConfirm={() => {
        reset.mutate(user.id, { onSuccess: onReset });
      }}
    >
      <p>
        Their sessions and remembered browsers end right away and their current password stops
        working. You&apos;ll see a new one-time password once, and they must change it when they
        sign in.
      </p>
      {reset.error && (
        <p className="notice" role="alert">
          Couldn&apos;t reset the password: {userError(reset.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

export function DisableDialog({
  user,
  onDone,
  onCancel,
}: {
  user: UserItem;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const update = useUpdateUser();
  const enabling = user.disabled;
  return (
    <ConfirmDialog
      title={enabling ? `Enable ${user.email}?` : `Disable ${user.email}?`}
      confirmLabel={enabling ? "Enable user" : "Disable user"}
      danger={!enabling}
      busy={update.isPending}
      onCancel={onCancel}
      onConfirm={() => {
        update.mutate(
          { id: user.id, body: { disabled: !enabling } },
          {
            onSuccess: () => {
              onDone(`${user.email} is now ${enabling ? "enabled" : "disabled"}.`);
            },
          },
        );
      }}
    >
      {enabling ? (
        <p>They can sign in again with their current password.</p>
      ) : (
        <p>
          Their sessions end right away, and they can&apos;t sign in until you enable the account
          again. Their past activity stays in the audit log.
        </p>
      )}
      {update.error && (
        <p className="notice" role="alert">
          Couldn&apos;t {enabling ? "enable" : "disable"} the user: {userError(update.error)}.
        </p>
      )}
    </ConfirmDialog>
  );
}

/**
 * The one-time temporary password. It lives only in the parent's state and is dropped when this closes. Escape does not
 * close it, so the password isn't lost by a stray key; "Done" does.
 */
export function PasswordDialog({
  email,
  password,
  reset,
  onDone,
}: {
  email: string;
  password: string;
  reset: boolean;
  onDone: () => void;
}) {
  const titleId = useId();
  const panel = useRef<HTMLDivElement>(null);
  const [said, setSaid] = useState("");
  useDialogFocus(panel, () => undefined);
  return createPortal(
    <div className="dialog-scrim">
      <div
        ref={panel}
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <h2 id={titleId}>{reset ? `New password for ${email}` : `Account created for ${email}`}</h2>
        <div className="dialog__body">
          <div className="reveal" role="group" aria-label="Temporary password">
            <p className="reveal-warn">
              <strong>Shown once; share it securely.</strong> ROGUE keeps only a hash and cannot
              show it again.{" "}
              {reset
                ? "Their sessions have ended and they must choose a new password at their next sign-in."
                : "They must choose their own password at first sign-in."}
            </p>
            <div className="reveal-row">
              <input
                className="reveal-token"
                readOnly
                value={password}
                aria-label="Temporary password"
                spellCheck={false}
                autoComplete="off"
                onFocus={(e) => {
                  e.target.select();
                }}
              />
              <button
                type="button"
                className="btn"
                onClick={() => {
                  navigator.clipboard.writeText(password).then(
                    () => {
                      setSaid("Copied to the clipboard.");
                    },
                    () => {
                      setSaid("Couldn't copy: select the password and copy it by hand.");
                    },
                  );
                }}
              >
                Copy
              </button>
            </div>
            <p className="verdict-status" role="status">
              {said}
            </p>
          </div>
        </div>
        <div className="dialog__actions">
          <button type="button" className="btn btn--primary" onClick={onDone}>
            Done, hide the password
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}
