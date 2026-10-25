import { Link } from "react-router";
import { useLogout, type Session } from "../auth/session";

// Email and role are server text: rendered as text nodes only.
export function UserMenu({ session }: { session: Session }) {
  const logout = useLogout();
  return (
    <details className="user-menu">
      <summary aria-label={`Account menu, ${session.user.email}`}>{session.user.email}</summary>
      <div className="user-menu__panel">
        <p className="user-menu__who">
          <span>{session.user.email}</span>
          <span className="user-menu__role">{session.user.role}</span>
        </p>
        <Link className="btn" to="/password">
          Change password
        </Link>
        <button
          type="button"
          className="btn"
          disabled={logout.isPending}
          onClick={() => {
            logout.mutate();
          }}
        >
          Sign out
        </button>
      </div>
    </details>
  );
}
