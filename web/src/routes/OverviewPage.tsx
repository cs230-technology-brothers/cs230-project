import { usePageTitle } from "../lib/title";

export function OverviewPage() {
  usePageTitle("Overview");
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Overview</h1>
      </div>
    </section>
  );
}
