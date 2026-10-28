import type { ReactNode } from "react";
import { useModel, useReleases, type S } from "../../api/queries";
import { ErrorNotice, Fact, Facts } from "../../components/bits";
import { tuningText } from "../../components/Evidence";
import { count, duration, modelVersion, pct, prob, stat, utc } from "../../lib/format";
import { usePageTitle } from "../../lib/title";

const WORKER_LABEL: Record<S["WorkerStatus"]["status"], string> = {
  ok: "Detection running",
  stale: "Detection delayed",
  none: "Detection stopped",
};

function thr(t: S["Thresholds"] | null | undefined): string {
  return t ? `alert ≥ ${prob(t.alert)} · balanced ≥ ${prob(t.balanced)}` : "none";
}

function Disclosure({ name, children }: { name: string; children: ReactNode }) {
  return (
    <details className="host-details">
      <summary>
        Technical details<span className="sr-only"> for {name}</span>
      </summary>
      {children}
    </details>
  );
}

function WorkerBlock({ m }: { m: S["ModelStatus"] }) {
  const w = m.worker;
  const q = m.queue;
  const waiting = count(q.queued, "command");
  const beat = w.heartbeat_age_s === null ? "never" : `${duration(w.heartbeat_age_s)} ago`;
  return (
    <div className="panel side-block pad">
      <h2>Detection</h2>
      <p className={`worker worker--${w.status}`}>
        <span className="worker__dot" aria-hidden="true" />
        {WORKER_LABEL[w.status]}
      </p>
      {w.status === "ok" && (
        <p>
          Last check {beat} · {waiting} waiting
          {q.failed > 0 && ` · ${q.failed} could not be scored`}
        </p>
      )}
      {w.status === "stale" && (
        <p>
          Last check {beat}. New commands wait in the queue ({waiting} now) and no alert can open
          until it resumes.
        </p>
      )}
      {w.status === "none" && (
        <p>
          Nothing is scoring: new commands wait in the queue and no alert can open until a worker
          starts.
        </p>
      )}
      {!m.alerts_enabled && (
        <p>Alerts are off: this model has no tuning yet, so it analyses commands but opens none.</p>
      )}
      <Disclosure name="detection">
        <Facts>
          <Fact k="Workers">{w.workers}</Fact>
          <Fact k="Heartbeat">{beat}</Fact>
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
          <Fact k="Alerts">{m.alerts_enabled ? "enabled" : "disabled (no calibration)"}</Fact>
        </Facts>
      </Disclosure>
    </div>
  );
}

function CalibrationFacts({ cal }: { cal: S["CalibrationSummary"] }) {
  return (
    <Facts>
      <Fact k="Sustained AI-like commands">
        rolling mean alert ≥ {stat(cal.rolling_threshold)} (T<sub>R</sub>) over the last{" "}
        {cal.k ?? "—"} commands
      </Fact>
      <Fact k="AI-like activity building up">
        CUSUM alert ≥ {stat(cal.cusum_threshold)} (h)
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
        <h2>Active model</h2>
        <p className="empty">
          No detection model is active. Nothing is scored and no alert can open.
        </p>
      </div>
    );
  }
  const cal = r.calibration;
  return (
    <div className="panel side-block pad">
      <h2>Active model</h2>
      <Facts>
        <Fact k="Version">
          {modelVersion(r.tag)}
          {r.fake && <span className="tag tag--prov">test model</span>}
        </Fact>
        <Fact k="Activated">{utc(r.activated_at)}</Fact>
        <Fact k="Tuning">
          {!cal ? (
            "None yet: no alerts open"
          ) : cal.provisional ? (
            <span className="tag tag--prov">Preliminary tuning</span>
          ) : (
            <span className="tag">Tuned</span>
          )}
        </Fact>
        {cal && (
          <>
            <Fact k="Alerts when">Sustained AI-like commands, or AI-like activity building up</Fact>
            <Fact k="Needs">{count(cal.n_min ?? 0, "command")} before it judges a session</Fact>
            <Fact k="Aim">
              About 1 false alarm per {Math.round(1 / (cal.alpha || 0.01))} human sessions
            </Fact>
          </>
        )}
      </Facts>
      <p className="meta">{tuningText(cal)}</p>
      <Disclosure name="the active model">
        <Facts>
          <Fact k="Release tag">
            <code>{r.tag}</code>
          </Fact>
          <Fact k="Runtime">{r.runtime}</Fact>
          <Fact k="Command thresholds">{thr(r.thresholds?.commands)}</Fact>
          <Fact k="Window thresholds">{thr(r.thresholds?.windows)}</Fact>
          <Fact k="Unwrap rules">{r.unwrap_version ?? "—"}</Fact>
          <Fact k="Scrubber">{r.scrubber_version ?? "—"}</Fact>
        </Facts>
        {cal && <CalibrationFacts cal={cal} />}
      </Disclosure>
    </div>
  );
}

function Releases() {
  const q = useReleases();
  if (q.isError)
    return <ErrorNotice what="model history" error={q.error} retry={() => void q.refetch()} />;
  const items = q.data?.items ?? [];
  return (
    <section aria-labelledby="rel-h">
      <h2 id="rel-h" className="block-h">
        Model history
      </h2>
      <div className="table-scroll panel" role="region" aria-label="Registered models" tabIndex={0}>
        <table className="alerts releases">
          <thead>
            <tr>
              <th scope="col">Version</th>
              <th scope="col">State</th>
              <th scope="col">Tuning</th>
              <th scope="col">Registered</th>
              <th scope="col">Details</th>
            </tr>
          </thead>
          <tbody>
            {items.map((r) => {
              const active = r.calibrations.find(
                (c) => c.calibration_hash === r.active_calibration_hash,
              );
              return (
                <tr key={r.tag} className={r.active ? undefined : "is-closed"}>
                  <th scope="row">{modelVersion(r.tag)}</th>
                  <td>
                    {r.active ? <span className="status status--new">Active</span> : "Inactive"}
                  </td>
                  <td>{!active ? "None yet" : active.provisional ? "Preliminary" : "Tuned"}</td>
                  <td>{utc(r.created_at).slice(0, 10)}</td>
                  <td>
                    <Disclosure name={modelVersion(r.tag)}>
                      <Facts>
                        <Fact k="Release tag">
                          <code>{r.tag}</code>
                        </Fact>
                        <Fact k="Command thresholds">{thr(r.thresholds?.commands)}</Fact>
                        <Fact k="Unwrap rules">{r.unwrap_version}</Fact>
                        <Fact k="Scrubber">{r.scrubber_version}</Fact>
                        <Fact k="SHA-256">
                          <code className="id">{r.sha256}</code>
                        </Fact>
                        <Fact k="Calibrations">
                          {r.calibrations.length === 0
                            ? "none"
                            : r.calibrations.map((c) => (
                                <span key={c.calibration_hash} className="cal-ref">
                                  <code>{c.calibration_hash.slice(0, 8)}</code>
                                  {c.provisional ? " provisional" : " calibrated"}
                                  {c.calibration_hash === r.active_calibration_hash && " (active)"}
                                </span>
                              ))}
                        </Fact>
                      </Facts>
                    </Disclosure>
                  </td>
                </tr>
              );
            })}
            {q.isPending && (
              <tr className="is-loading" aria-hidden="true">
                <td colSpan={5} />
              </tr>
            )}
            {q.data && items.length === 0 && (
              <tr>
                <td colSpan={5} className="empty-row">
                  No models registered yet. Pull a release to start detection.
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
            : m
              ? `${m.worker.status === "ok" ? "Detection is running." : "Detection is not running."} ${
                  m.release ? `Model ${modelVersion(m.release.tag)}.` : "No model is active."
                }`
              : "Every score and alert records the model it came from"}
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
