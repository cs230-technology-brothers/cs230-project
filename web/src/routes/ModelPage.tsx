import { useModel, useReleases, type S } from "../api/queries";
import { ErrorNotice, Fact, Facts } from "../components/bits";
import { CalibrationNote } from "../components/Trace";
import { count, duration, pct, prob, stat, utc } from "../lib/format";
import { usePageTitle } from "../lib/title";

const WORKER_LABEL: Record<S["WorkerStatus"]["status"], string> = {
  ok: "Running",
  stale: "Stale heartbeat",
  none: "No scoring worker",
};

function thr(t: S["Thresholds"] | null | undefined): string {
  return t ? `alert ≥ ${prob(t.alert)} · balanced ≥ ${prob(t.balanced)}` : "none";
}

function WorkerBlock({ m }: { m: S["ModelStatus"] }) {
  const w = m.worker;
  const q = m.queue;
  return (
    <div className="panel side-block pad">
      <h2>Scoring</h2>
      <p className={`worker worker--${w.status}`}>
        <span className="worker__dot" aria-hidden="true" />
        {WORKER_LABEL[w.status]}
        {w.status !== "none" && <span className="cell-sub"> · {count(w.workers, "worker")}</span>}
      </p>
      {w.status === "none" && (
        <p>
          Nothing is scoring: new commands wait in the queue and no alert can open until a worker
          starts.
        </p>
      )}
      <Facts>
        <Fact k="Heartbeat">
          {w.heartbeat_age_s === null ? "never" : `${duration(w.heartbeat_age_s)} ago`}
        </Fact>
        <Fact k="Worker model">
          {w.release_tag ? <code>{w.release_tag}</code> : "—"}
          {w.runtime && ` · ${w.runtime}`}
          {w.matches_release === false && (
            <span className="cell-sub"> · differs from the active release</span>
          )}
        </Fact>
        <Fact k="Model loaded">{w.model_loaded ? "yes" : "no"}</Fact>
        <Fact k="Queue">
          {count(q.queued, "job")} queued · {q.running} running · {q.failed} failed
        </Fact>
        <Fact k="Oldest queued">
          {q.oldest_queued_age_s === null ? "—" : duration(q.oldest_queued_age_s)}
        </Fact>
        <Fact k="Alerts">
          {m.alerts_enabled ? "enabled" : "disabled: the release has no calibration"}
        </Fact>
      </Facts>
    </div>
  );
}

function CalibrationFacts({ cal }: { cal: S["CalibrationSummary"] }) {
  return (
    <Facts>
      <Fact k="Rolling mean">
        alert ≥ {stat(cal.rolling_threshold)} (T<sub>R</sub>) over the last {cal.k ?? "—"} commands
      </Fact>
      <Fact k="CUSUM">
        alert ≥ {stat(cal.cusum_threshold)} (h)
        {cal.kappa !== null && ` · drift κ ${stat(cal.kappa)}`}
      </Fact>
      <Fact k="Severity reference">{stat(cal.a_ref)}</Fact>
      <Fact k="Minimum commands">{cal.n_min ?? "—"}</Fact>
      <Fact k="Target false alarms">{pct(cal.alpha, 1)} of human sessions</Fact>
      <Fact k="Held-out false alarms">
        {cal.fa_count !== null && cal.fa_n !== null
          ? `${cal.fa_count} of ${cal.fa_n} human sessions`
          : "—"}
        {cal.fa_upper95 !== null && ` · 95% upper bound ${pct(cal.fa_upper95, 1)}`}
      </Fact>
      <Fact k="Calibration">
        <code>{cal.calibration_hash.slice(0, 12)}</code> · {utc(cal.created_at)}
      </Fact>
    </Facts>
  );
}

function ReleaseBlock({ r }: { r: S["ReleaseRef"] | null }) {
  if (!r) {
    return (
      <div className="panel side-block pad">
        <h2>Active release</h2>
        <p className="empty">
          No model release is active. Nothing is scored and no alert can open.
        </p>
      </div>
    );
  }
  return (
    <div className="panel side-block pad">
      <h2>Active release</h2>
      <Facts>
        <Fact k="Tag">
          <code>{r.tag}</code>
          {r.fake && <span className="tag tag--prov">test model</span>}
        </Fact>
        <Fact k="Runtime">{r.runtime}</Fact>
        <Fact k="Activated">{utc(r.activated_at)}</Fact>
        <Fact k="Command thresholds">{thr(r.thresholds?.commands)}</Fact>
        <Fact k="Window thresholds">{thr(r.thresholds?.windows)}</Fact>
        <Fact k="Unwrap rules">{r.unwrap_version ?? "—"}</Fact>
        <Fact k="Scrubber">{r.scrubber_version ?? "—"}</Fact>
      </Facts>
      <h3>Session calibration</h3>
      <CalibrationNote cal={r.calibration} />
      {r.calibration && <CalibrationFacts cal={r.calibration} />}
    </div>
  );
}

function Releases() {
  const q = useReleases();
  if (q.isError)
    return <ErrorNotice what="releases" error={q.error} retry={() => void q.refetch()} />;
  const items = q.data?.items ?? [];
  return (
    <section aria-labelledby="rel-h">
      <h2 id="rel-h" className="block-h">
        Registered releases
      </h2>
      <div className="table-scroll panel" role="region" aria-label="Release list" tabIndex={0}>
        <table className="alerts releases">
          <thead>
            <tr>
              <th scope="col">Tag</th>
              <th scope="col">State</th>
              <th scope="col">Command thresholds</th>
              <th scope="col">Calibrations</th>
              <th scope="col">Unwrap</th>
              <th scope="col">Scrubber</th>
              <th scope="col">SHA-256</th>
              <th scope="col">Registered</th>
            </tr>
          </thead>
          <tbody>
            {items.map((r) => (
              <tr key={r.tag} className={r.active ? undefined : "is-closed"}>
                <th scope="row">
                  <code>{r.tag}</code>
                </th>
                <td>
                  {r.active ? <span className="status status--new">Active</span> : "Inactive"}
                </td>
                <td>{thr(r.thresholds?.commands)}</td>
                <td>
                  {r.calibrations.length === 0
                    ? "none"
                    : r.calibrations.map((c) => (
                        <span key={c.calibration_hash} className="cal-ref">
                          <code>{c.calibration_hash.slice(0, 8)}</code>
                          {c.provisional ? " provisional" : " calibrated"}
                          {c.calibration_hash === r.active_calibration_hash && " (active)"}
                        </span>
                      ))}
                </td>
                <td>{r.unwrap_version}</td>
                <td>{r.scrubber_version}</td>
                <td>
                  <code title={r.sha256}>{r.sha256.slice(0, 12)}</code>
                </td>
                <td title={utc(r.created_at)}>{utc(r.created_at).slice(0, 10)}</td>
              </tr>
            ))}
            {q.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={8} />
              </tr>
            )}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={8} className="empty-row">
                  No releases registered.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function ModelPage() {
  usePageTitle("Model");
  const q = useModel();
  const m = q.data;
  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Model</h1>
        <p className="meta">
          {q.isPending
            ? "Loading…"
            : "Every score and alert records the release and calibration it came from"}
        </p>
      </div>
      {q.isError && (
        <ErrorNotice what="the model status" error={q.error} retry={() => void q.refetch()} />
      )}
      {m && (
        <div className="model-grid">
          <ReleaseBlock r={m.release} />
          <WorkerBlock m={m} />
        </div>
      )}
      <Releases />
    </section>
  );
}
