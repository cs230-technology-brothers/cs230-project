import { useState, type ReactNode } from "react";
import { useHost, type S } from "../../api/queries";
import { useSession } from "../../auth/session";
import { ErrorNotice, Fact, Facts, TestBadge } from "../../components/bits";
import { Drawer } from "../../components/Drawer";
import { age, utc } from "../../lib/format";
import { MoveGroupDialog } from "./MoveGroup";
import { CAPTURE_LABEL, STATE_LABEL, TOKEN_LABEL } from "./state";

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="drawer-group">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

function tokenText(t: S["TokenStatus"]) {
  const label = TOKEN_LABEL[t.status];
  return t.expires_at && (t.status === "active" || t.status === "unused" || t.status === "grace")
    ? `${label}, until ${utc(t.expires_at)}`
    : label;
}

/** The server stores its own time minus the host's send time: positive means the host clock is behind. */
function clockText(s: number | null) {
  if (s === null) return "—";
  if (Math.round(s) === 0) return "In step with the server";
  return `${Math.abs(Math.round(s))} s ${s > 0 ? "behind" : "ahead of"} the server`;
}

/** Enrollment history from what the host row records: when it was added, first heard from, and where its tokens stand. */
function History({ h }: { h: S["Host"] }) {
  const steps: { at: string | null; text: string }[] = [{ at: h.created_at, text: "Added" }];
  const et = h.enrollment_token;
  if (et.status === "unused") {
    const until = et.expires_at ? ` (expires ${utc(et.expires_at)})` : "";
    steps.push({ at: null, text: `Enrollment token issued, waiting for the sensor${until}` });
  }
  if (et.status === "expired") {
    steps.push({ at: null, text: "Enrollment token expired before the sensor used it" });
  }
  if (h.first_seen_at) steps.push({ at: h.first_seen_at, text: "Sensor first connected" });
  if (h.last_seen_at) steps.push({ at: h.last_seen_at, text: "Last report received" });
  return (
    <ol className="drawer-history">
      {steps.map((s) => (
        <li key={s.text}>
          <span>{s.text}</span>
          {s.at && (
            <time dateTime={s.at} title={age(s.at)}>
              {utc(s.at)}
            </time>
          )}
        </li>
      ))}
    </ol>
  );
}

function GroupFact({ h }: { h: S["Host"] }) {
  const { session } = useSession();
  const [moving, setMoving] = useState(false);
  const [said, setSaid] = useState("");
  return (
    <>
      <span>{h.group?.name ?? "No group"}</span>
      {session?.user.role === "admin" && (
        <>
          {" "}
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => {
              setSaid("");
              setMoving(true);
            }}
          >
            Move to group…
          </button>
        </>
      )}
      <span role="status" className="cell-sub">
        {said}
      </span>
      {moving && (
        <MoveGroupDialog
          host={h}
          onCancel={() => {
            setMoving(false);
          }}
          onDone={(text) => {
            setSaid(text);
            setMoving(false);
          }}
        />
      )}
    </>
  );
}

function Body({ h }: { h: S["Host"] }) {
  const extra = Object.entries(h.capture_stats).filter(([k]) => !(k in CAPTURE_LABEL));
  // The clock offset has its own fact under Sensor.
  const conditions = h.health.conditions.filter((c) => c.code !== "clock_skew");
  const problems =
    Object.values(h.capture_stats).some((v) => v !== 0) ||
    h.late_redactions + h.scrub_timeouts + h.scrub_budget_refusals + h.unresolved_causes > 0;
  return (
    <>
      <Group title="Status">
        <Facts>
          <Fact k="Health">{STATE_LABEL[h.state]}</Fact>
          <Fact k="Cause">{h.cause}</Fact>
          <Fact k="Group">
            <GroupFact h={h} />
          </Fact>
          <Fact k="Last seen">
            {h.last_seen_at ? `${age(h.last_seen_at)} (${utc(h.last_seen_at)})` : "never"}
          </Fact>
          <Fact k="Sessions">{h.n_sessions.toLocaleString("en-US")}</Fact>
          <Fact k="Open alerts">{h.open_alerts.toLocaleString("en-US")}</Fact>
        </Facts>
        {conditions.length > 0 && (
          <ul className="drawer-list">
            {conditions.map((c) => (
              <li key={c.code}>{c.message}</li>
            ))}
          </ul>
        )}
      </Group>
      <Group title="Sensor">
        <Facts>
          <Fact k="Sensor version">{h.sensor_version ?? "—"}</Fact>
          <Fact k="Scrubber version">{h.scrubber_version ?? "—"}</Fact>
          <Fact k="Clock offset">{clockText(h.clock_skew_s)}</Fact>
        </Facts>
      </Group>
      <Group title="Tokens">
        <Facts>
          <Fact k="Sensor token">{tokenText(h.host_token)}</Fact>
          <Fact k="Enrollment token">{tokenText(h.enrollment_token)}</Fact>
        </Facts>
      </Group>
      <Group title="Capture">
        {problems ? (
          <Facts>
            {Object.entries(CAPTURE_LABEL).map(([k, label]) => (
              <Fact key={k} k={label}>
                {JSON.stringify(h.capture_stats[k] ?? 0)}
              </Fact>
            ))}
            {extra.map(([k, v]) => (
              <Fact key={k} k={k}>
                {JSON.stringify(v)}
              </Fact>
            ))}
            <Fact k="Redacted late on the server">{h.late_redactions}</Fact>
            <Fact k="Scrub time-outs">{h.scrub_timeouts}</Fact>
            <Fact k="Scrub refusals">{h.scrub_budget_refusals}</Fact>
            <Fact k="Events without a cause">{h.unresolved_causes}</Fact>
          </Facts>
        ) : (
          <p className="drawer-ok">No capture problems: nothing lost, cut short or held back.</p>
        )}
        <details className="drawer-disclosure">
          <summary>Raw capture data</summary>
          <div className="drawer-raw" role="region" aria-label="Raw capture data" tabIndex={0}>
            <pre>{JSON.stringify(h.capture_stats, null, 2)}</pre>
          </div>
        </details>
      </Group>
      <Group title="Enrollment history">
        <History h={h} />
      </Group>
    </>
  );
}

/** Everything the list leaves out for one host. Mount it only while open. */
export function HostDrawer({ id, onClose }: { id: string; onClose: () => void }) {
  const q = useHost(id);
  const h = q.data;
  return (
    <Drawer title={h?.name ?? "Host"} onClose={onClose} closeLabel="Close host details">
      {q.isPending && <p className="meta">Loading…</p>}
      {q.isError && <ErrorNotice what="this host" error={q.error} retry={() => void q.refetch()} />}
      {h && (
        <>
          {h.kind === "replay" && (
            <p>
              <TestBadge />
            </p>
          )}
          <Body h={h} />
        </>
      )}
    </Drawer>
  );
}
