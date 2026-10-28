import { usePageTitle } from "../../lib/title";

export function DetectionPage() {
  usePageTitle("Detection settings");
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Detection</h1>
      </div>
    </section>
  );
}
