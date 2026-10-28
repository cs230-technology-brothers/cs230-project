import { Link } from "react-router";

export function NotFound() {
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Page not found</h1>
      </div>
      <p className="empty">
        There is nothing at this address. <Link to="/overview">Go to the overview</Link>.
      </p>
    </section>
  );
}
