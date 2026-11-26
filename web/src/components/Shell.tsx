import type { ReactNode } from "react";
import { Link, NavLink, Outlet } from "react-router";
import { useNewAlertCount } from "../api/queries";
import { useSession } from "../auth/session";
import { count } from "../lib/format";
import { ThemeToggle } from "../theme/ThemeToggle";
import { Icon, type IconName } from "./Icon";
import { UserMenu } from "./UserMenu";
import { Wordmark } from "./Wordmark";

// Primary nav. The header grid and the narrow-screen scroller take any number of entries.
const NAV: { to: string; label: string; icon?: IconName }[] = [
  { to: "/overview", label: "Overview" },
  { to: "/alerts", label: "Alerts" },
  { to: "/sessions", label: "Activity" },
  { to: "/hosts", label: "Hosts" },
  { to: "/settings", label: "Settings", icon: "gear" },
];

/** Bell with the number of new alerts; links to the queue filtered to New. */
function AlertBell() {
  const { data } = useNewAlertCount();
  const label =
    data === undefined
      ? "Alerts"
      : data === 0
        ? "Alerts: none new"
        : `Alerts: ${count(data, "new alert")}`;
  return (
    <Link className="icon-btn bell" to="/alerts?status=new" aria-label={label}>
      <Icon name="bell" />
      {data !== undefined && data > 0 && (
        <span className="bell__n" aria-hidden="true">
          {data > 99 ? "99+" : data}
        </span>
      )}
    </Link>
  );
}

/** Header, primary nav and `main`. `nav` is off for the signed-out and forced-password-change screens. */
export function Shell({
  nav,
  signedIn,
  children,
}: {
  nav: boolean;
  signedIn: boolean;
  children?: ReactNode;
}) {
  const { session } = useSession();
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="app-header">
        <Link className="wordmark" to={signedIn ? "/overview" : "/login"} aria-label="ROGUE">
          <Wordmark />
        </Link>
        {nav && (
          <nav className="app-nav" aria-label="Primary">
            <ul>
              {NAV.map(({ to, label, icon }) => (
                <li key={to}>
                  <NavLink to={to}>
                    {icon && <Icon name={icon} />}
                    {label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
        )}
        <div className="header-end">
          {nav && <AlertBell />}
          <ThemeToggle />
          {signedIn && session && <UserMenu session={session} />}
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        {children ?? <Outlet />}
      </main>
    </>
  );
}
