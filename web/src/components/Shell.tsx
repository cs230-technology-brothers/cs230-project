import type { ReactNode } from "react";
import { Link, NavLink, Outlet } from "react-router";
import { useSession } from "../auth/session";
import { ThemeToggle } from "../theme/ThemeToggle";
import { Icon, type IconName } from "./Icon";
import { UserMenu } from "./UserMenu";
import { Wordmark } from "./Wordmark";

// Primary nav. Planned order: Overview · Alerts · Activity · Hosts · Settings; add an entry when its
// route exists. The header grid and the narrow-screen scroller take any number of entries.
const NAV: { to: string; label: string; icon?: IconName }[] = [
  { to: "/alerts", label: "Alerts" },
  { to: "/sessions", label: "Sessions" },
  { to: "/hosts", label: "Hosts" },
  { to: "/settings", label: "Settings", icon: "gear" },
];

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
        <Link className="wordmark" to={signedIn ? "/alerts" : "/login"} aria-label="ROGUE">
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
