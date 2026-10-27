import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { passwordMessage } from "../auth/messages";
import { useChangePassword, useSession } from "../auth/session";

const MIN_LENGTH = 12;

export function ChangePasswordPage() {
  const { session } = useSession();
  const forced = session?.must_change_password === true;
  const change = useChangePassword();
  const navigate = useNavigate();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [local, setLocal] = useState<string | null>(null);
  const [done, setDone] = useState(false);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    setDone(false);
    if (next !== confirm) {
      setLocal("The new password and its confirmation differ.");
      return;
    }
    setLocal(null);
    change.mutate(
      { current_password: current, new_password: next },
      {
        onSuccess: () => {
          setCurrent("");
          setNext("");
          setConfirm("");
          if (forced) void navigate("/alerts", { replace: true });
          else setDone(true);
        },
      },
    );
  };

  const problem = local ?? (change.isError ? passwordMessage(change.error) : null);

  return (
    <section className="auth panel" aria-labelledby="password-h">
      <h1 id="password-h">{forced ? "Choose a new password" : "Change password"}</h1>
      <p>
        {forced
          ? "This account was created with a temporary password. Set your own to continue."
          : "Other sessions of this account end when the password changes."}{" "}
        Use at least {MIN_LENGTH} characters; there are no composition rules.
      </p>
      <form className="form" onSubmit={submit}>
        <div className="field">
          <label htmlFor="current">Current password</label>
          <input
            id="current"
            type="password"
            autoComplete="current-password"
            required
            maxLength={128}
            value={current}
            onChange={(e) => {
              setCurrent(e.target.value);
            }}
          />
        </div>
        <div className="field">
          <label htmlFor="new">New password</label>
          <input
            id="new"
            type="password"
            autoComplete="new-password"
            required
            minLength={MIN_LENGTH}
            maxLength={128}
            value={next}
            onChange={(e) => {
              setNext(e.target.value);
            }}
          />
        </div>
        <div className="field">
          <label htmlFor="confirm">Confirm new password</label>
          <input
            id="confirm"
            type="password"
            autoComplete="new-password"
            required
            maxLength={128}
            value={confirm}
            onChange={(e) => {
              setConfirm(e.target.value);
            }}
          />
        </div>
        {problem !== null && (
          <p className="notice" role="alert">
            {problem}
          </p>
        )}
        {done && (
          <p className="notice" role="status">
            Password changed.
          </p>
        )}
        <button className="btn btn--primary" type="submit" disabled={change.isPending}>
          {change.isPending ? "Saving…" : "Change password"}
        </button>
      </form>
    </section>
  );
}
