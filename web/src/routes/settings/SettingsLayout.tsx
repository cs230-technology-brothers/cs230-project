import { NavLink, Outlet } from "react-router";
import { useSession } from "../../auth/session";

// Add an entry when its page exists. `admin` entries are hidden from analysts.
const SECTIONS: { to: string; label: string; admin?: true }[] = [
  { to: "/settings/detection", label: "Detection" },
  { to: "/settings/groups", label: "Host groups" },
  { to: "/settings/suppressions", label: "Suppressions" },
  { to: "/settings/notifications", label: "Notifications" },
  { to: "/settings/model", label: "Model" },
  { to: "/settings/users", label: "Users", admin: true },
  { to: "/settings/audit", label: "Audit log", admin: true },
];

export function SettingsLayout() {
  const { session } = useSession();
  const admin = session?.user.role === "admin";
  return (
    <div className="settings">
      <nav className="settings-nav" aria-label="Settings sections">
        <p className="settings-nav__h">Settings</p>
        <ul>
          {SECTIONS.filter((s) => admin || !s.admin).map(({ to, label }) => (
            <li key={to}>
              <NavLink to={to}>{label}</NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <div className="settings-body">
        <Outlet />
      </div>
    </div>
  );
}
