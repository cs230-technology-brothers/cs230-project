import { Navigate, useLocation } from "react-router";
import { Shell } from "../components/Shell";
import { useSession } from "./session";

/** Where to go back to after login. Router state, not a URL parameter, and always an in-app path. */
export function returnPath(state: unknown): string {
  if (
    typeof state === "object" &&
    state !== null &&
    "from" in state &&
    typeof state.from === "string"
  ) {
    const from = state.from;
    if (from.startsWith("/") && !from.startsWith("//") && !from.startsWith("/login")) return from;
  }
  return "/overview";
}

function Pending({ failed }: { failed: boolean }) {
  return (
    <Shell nav={false} signedIn={false}>
      <p className="meta" role={failed ? "alert" : "status"}>
        {failed ? "Couldn't reach the server. Reload to try again." : "Loading…"}
      </p>
    </Shell>
  );
}

/** Everything behind login. Signed out goes to /login; a forced password change goes to /password. */
export function RequireSession() {
  const { session, isError } = useSession();
  const location = useLocation();

  if (session === undefined) return <Pending failed={isError} />;
  if (session === null) {
    const from = `${location.pathname}${location.search}${location.hash}`;
    return <Navigate to="/login" replace state={{ from }} />;
  }
  if (session.must_change_password && location.pathname !== "/password") {
    return <Navigate to="/password" replace />;
  }
  return <Shell nav={!session.must_change_password} signedIn />;
}

/** The login layout: no nav. A visitor who is already signed in is sent on. */
export function PublicOnly() {
  const { session, isError } = useSession();
  const location = useLocation();

  if (session === undefined) return <Pending failed={isError} />;
  if (session) {
    return (
      <Navigate
        to={session.must_change_password ? "/password" : returnPath(location.state)}
        replace
      />
    );
  }
  return <Shell nav={false} signedIn={false} />;
}
