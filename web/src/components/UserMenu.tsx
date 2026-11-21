import { useState } from "react";
import { Link } from "react-router";
import { useModel } from "../api/queries";
import { useLogout, type Session } from "../auth/session";
import { modelVersion } from "../lib/format";
import { setShowTechnical, useShowTechnical } from "../prefs/technical";
import { ThemeChoice } from "../theme/ThemeToggle";
import { describeError } from "./bits";
import { Icon } from "./Icon";

/** One quiet line naming the detection model; details live on the Model page. Fetched only while open. */
function MenuModel() {
  const { data } = useModel();
  if (!data) return null;
  const release = data.release;
  return (
    <div className="menu-section">
      <Link className="menu-model" to="/settings/model">
        <span className="menu-model__name">
          Detection model {release ? modelVersion(release.tag) : "not active"}
        </span>
        {release?.calibration?.provisional && <span>Preliminary tuning</span>}
        {data.worker.status === "none" && (
          <span className="menu-model__warn">Not scoring right now</span>
        )}
      </Link>
    </div>
  );
}

// Email and role are server text: rendered as text nodes only.
export function UserMenu({ session }: { session: Session }) {
  const logout = useLogout();
  const [open, setOpen] = useState(false);
  const inline = useShowTechnical();
  return (
    <details
      className="user-menu"
      onToggle={(e) => {
        setOpen(e.currentTarget.open);
      }}
    >
      <summary aria-label={`Account menu, ${session.user.email}`}>
        <Icon name="user" />
        <span className="user-menu__email">{session.user.email}</span>
        <Icon name="chevron-down" className="user-menu__chev" />
      </summary>
      <div className="user-menu__panel">
        <p className="menu-section user-menu__who">
          <span>{session.user.email}</span>
          <span className="user-menu__role">{session.user.role}</span>
        </p>
        <ThemeChoice />
        <div className="menu-section">
          <label className="check">
            <input
              type="checkbox"
              checked={inline}
              onChange={(e) => {
                setShowTechnical(e.target.checked);
              }}
            />
            Show technical details inline
          </label>
        </div>
        {open && <MenuModel />}
        <div className="menu-section">
          <Link className="menu-item" to="/password">
            <Icon name="key" />
            Change password
          </Link>
          <button
            type="button"
            className="menu-item"
            disabled={logout.isPending}
            onClick={() => {
              logout.mutate();
            }}
          >
            <Icon name="log-out" />
            Sign out
          </button>
          {logout.isError && (
            <p className="menu-model__warn" role="alert">
              Couldn't sign out: {describeError(logout.error)}. You are still signed in.
            </p>
          )}
        </div>
      </div>
    </details>
  );
}
