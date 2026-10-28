import { NavLink, Outlet } from "react-router";

// Add an entry when its page exists (planned: Notifications, Suppressions, Users, Audit log).
const SECTIONS: { to: string; label: string }[] = [
  { to: "/settings/detection", label: "Detection" },
  { to: "/settings/model", label: "Model" },
];

export function SettingsLayout() {
  return (
    <div className="settings">
      <nav className="settings-nav" aria-label="Settings sections">
        <p className="settings-nav__h">Settings</p>
        <ul>
          {SECTIONS.map(({ to, label }) => (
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
