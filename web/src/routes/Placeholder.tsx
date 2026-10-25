import { Link } from "react-router";

/** A screen that is not built yet; the screens work replaces these routes. */
export function Placeholder({ title }: { title: string }) {
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">{title}</h1>
      </div>
      <p className="empty">This screen is not built yet.</p>
    </section>
  );
}

export function NotFound() {
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Page not found</h1>
      </div>
      <p className="empty">
        There is nothing at this address. <Link to="/alerts">Go to alerts</Link>.
      </p>
    </section>
  );
}
