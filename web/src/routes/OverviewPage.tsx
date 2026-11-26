import { useState } from "react";
import { Link } from "react-router";
import { useOverview, type S } from "../api/queries";
import { ErrorNotice, RelTime, Severity } from "../components/bits";
import { Icon } from "../components/Icon";
import { Toggletip } from "../components/Toggletip";
import { coarse, count, modelVersion, SEV_LABEL, utcTime } from "../lib/format";
import { usePageTitle } from "../lib/title";
import { TrendChart } from "./overview/TrendChart";

type Overview = S["Overview"];
type Detection = S["DetectionStatus"];

const SEVERITIES = ["high", "medium", "low", "info"] as const;

function stalledWhy(d: Detection): string {
  switch (d.reason) {
    case "heartbeat_stale":
      return d.heartbeat_age_s === null
        ? "the detection worker stopped reporting"
        : `the detection worker has not reported for ${coarse(d.heartbeat_age_s)}`;
    case "queue_stuck":
      return d.oldest_queued_age_s === null
        ? "commands are waiting too long to be scored"
        : `commands have waited ${coarse(d.oldest_queued_age_s)} to be scored`;
    case "no_worker":
      return "no detection worker has reported";
    case null:
      return "the cause is not known";
  }
}

function modelLine(d: Detection): string {
  const model = d.model ? `Model ${modelVersion(d.model.tag)}` : "No model active";
  const policy = d.policy
    ? ` · policy ${d.policy.name}${d.policy.version === null ? "" : ` v${d.policy.version}`}`
    : "";
  return `${model}${policy}`;
}

function AlertsTile({ alerts, suppressed }: { alerts: Overview["alerts"]; suppressed: number }) {
  const shown = SEVERITIES.filter((s) => alerts.severity[s] > 0);
  return (
    <section className="tile" aria-labelledby="tile-alerts">
      <h2 id="tile-alerts" className="tile__k">
        <Link to="/alerts">Open alerts</Link>
      </h2>
      <p className="tile__v">{alerts.total}</p>
      {shown.length > 0 && (
        <ul className="chips" aria-label="Open alerts by severity">
          {shown.map((s) => (
            <li key={s}>
              <Link className={`chip chip--${s}`} to={`/alerts?sev=${s}`}>
                <span className="chip__n">{alerts.severity[s]}</span> {SEV_LABEL[s]}
              </Link>
            </li>
          ))}
        </ul>
      )}
      <p className="tile__sub">
        {alerts.status.new} new · {alerts.status.triaged} in review
      </p>
      {suppressed > 0 && (
        <p className="tile__sub">
          <Link to="/settings/suppressions">
            {count(suppressed, "session")} suppressed in the last 7 days
          </Link>
        </p>
      )}
    </section>
  );
}

function HostsTile({ hosts }: { hosts: Overview["hosts"] }) {
  return (
    <section className="tile" aria-labelledby="tile-hosts">
      <h2 id="tile-hosts" className="tile__k">
        <Link to="/hosts">Hosts</Link>
      </h2>
      <p className="tile__v">{hosts.total}</p>
      <ul className="tile__list">
        <li>
          <span className="chip__n">{hosts.reporting}</span> reporting
        </li>
        <li className={hosts.silent > 0 ? "is-warn" : undefined}>
          <span className="chip__n">{hosts.silent}</span> silent
        </li>
        <li>
          <span className="chip__n">{hosts.pending}</span> pending
        </li>
      </ul>
      {hosts.disabled > 0 && <p className="tile__sub">{hosts.disabled} disabled</p>}
    </section>
  );
}

function DetectionTile({ d }: { d: Detection }) {
  const running = d.worker === "running";
  return (
    <section className="tile" aria-labelledby="tile-detection">
      <h2 id="tile-detection" className="tile__k">
        <Link to="/settings/detection">Detection</Link>
      </h2>
      <p className={`tile__state ${running ? "is-ok" : "is-warn"}`}>
        <Icon name={running ? "check" : "alert-triangle"} />
        {running
          ? "Running"
          : `${d.worker === "stalled" ? "Stalled" : "Not running"}: ${stalledWhy(d)}`}
      </p>
      <p className="tile__sub">{modelLine(d)}</p>
      {!d.alerts_enabled && <p className="tile__sub">Alerts are paused.</p>}
    </section>
  );
}

function AiTile({ w }: { w: Overview["sessions"]["last_7d"] }) {
  const judged = w.ai_like + w.unclear + w.human_like;
  return (
    <section className="tile" aria-labelledby="tile-ai">
      <h2 id="tile-ai" className="tile__k">
        <Link to="/sessions?band=ai_like">AI-like sessions, 7 days</Link>
      </h2>
      <p className="tile__v">{w.ai_like}</p>
      <p className="tile__sub">
        of {count(judged, "session")} judged
        {w.too_short > 0 && ` · ${w.too_short} too short to judge`}
      </p>
    </section>
  );
}

function Attention({ items }: { items: Overview["attention"] }) {
  return (
    <section className="panel overview__block" aria-labelledby="attn-h">
      <h2 id="attn-h" className="block-h">
        Needs attention
      </h2>
      {items.length === 0 ? (
        <p className="tile__state is-ok">
          <Icon name="check" />
          Nothing needs attention right now.
        </p>
      ) : (
        <ul className="attn">
          {items.map((a) => {
            const to =
              a.type === "alert" && a.id
                ? `/alerts/${a.id}`
                : a.type === "host"
                  ? "/hosts"
                  : "/settings/model";
            return (
              <li key={`${a.type}-${a.id ?? "worker"}`}>
                <span className="attn__mark">
                  {a.type === "alert" && a.severity ? (
                    <Severity value={a.severity} />
                  ) : (
                    <Icon name={a.type === "host" ? "unplug" : "alert-triangle"} />
                  )}
                </span>
                <Link to={to}>{a.title}</Link>
                {a.assigned_to_you && <span className="attn__tag">Assigned to you</span>}
                {a.at && <RelTime iso={a.at} />}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export function OverviewPage() {
  usePageTitle("Overview");
  const [days, setDays] = useState<14 | 30>(14);
  const [test, setTest] = useState(false);
  const q = useOverview(days, test);
  const o = q.data;

  return (
    <section aria-labelledby="page-h">
      <div className="section-head">
        <h1 id="page-h">Overview</h1>
        <p className="meta">
          {o ? (
            <>
              <span className="live">
                <span className="live__dot" aria-hidden="true" />
                Live
              </span>{" "}
              <Toggletip label="" name="About updates">
                Updated {utcTime(o.generated_at)} UTC. This page refreshes every 30 seconds.
              </Toggletip>
            </>
          ) : (
            "Loading…"
          )}
        </p>
        <label className="overview__test">
          <input
            type="checkbox"
            checked={test}
            onChange={(e) => {
              setTest(e.target.checked);
            }}
          />
          Show test hosts
        </label>
      </div>
      {q.isError && (
        <ErrorNotice what="the overview" error={q.error} retry={() => void q.refetch()} />
      )}
      {o && o.hosts.total === 0 ? (
        <div className="panel overview__empty">
          <h2 className="block-h">No hosts yet</h2>
          <p>
            Add a host to start watching its shell commands.
            {!o.include_test &&
              o.hosts.test > 0 &&
              ` ${count(o.hosts.test, "test host")} hidden; use Show test hosts to include them.`}
          </p>
          <Link className="btn btn--primary" to="/hosts?add=1">
            <Icon name="plus" />
            Add your first host
          </Link>
        </div>
      ) : (
        o && (
          <>
            <div className="tiles">
              <AlertsTile alerts={o.alerts} suppressed={o.suppressed_sessions_7d} />
              <HostsTile hosts={o.hosts} />
              <DetectionTile d={o.detection} />
              <AiTile w={o.sessions.last_7d} />
            </div>
            <section className="panel overview__block" aria-labelledby="trend-h">
              <div className="overview__head">
                <h2 id="trend-h" className="block-h">
                  AI activity
                </h2>
                <fieldset className="segmented">
                  <legend className="sr-only">Period</legend>
                  {([14, 30] as const).map((n) => (
                    <label key={n}>
                      <input
                        type="radio"
                        name="trend-days"
                        checked={days === n}
                        onChange={() => {
                          setDays(n);
                        }}
                      />
                      {n} days
                    </label>
                  ))}
                </fieldset>
              </div>
              <TrendChart days={o.trend} />
            </section>
            <Attention items={o.attention} />
          </>
        )
      )}
    </section>
  );
}
