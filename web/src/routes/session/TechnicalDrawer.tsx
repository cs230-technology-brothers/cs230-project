import { useState, type ReactNode } from "react";
import { useStrip, type S } from "../../api/queries";
import { Fact, Facts } from "../../components/bits";
import { Drawer } from "../../components/Drawer";
import {
  CalibrationNote,
  TraceChart,
  TraceLegend,
  crossingLabel,
  crossingText,
  crossings,
  traceScale,
} from "../../components/Trace";
import { triggerLabel } from "../../components/Evidence";
import { count, prob, stat } from "../../lib/format";

const num = (v: number | null | undefined) => (v === null || v === undefined ? "—" : String(v));

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="drawer-group">
      <h3>{title}</h3>
      {children}
    </section>
  );
}

/** An identifier (rendered as text) with its own copy button; the status line says what happened. */
function CopyId({ label, value }: { label: string; value: string }) {
  const [said, setSaid] = useState("");
  return (
    <>
      <code className="id">{value}</code>{" "}
      <button
        type="button"
        className="btn btn--sm"
        aria-label={`Copy ${label}`}
        onClick={() => {
          navigator.clipboard.writeText(value).then(
            () => {
              setSaid("Copied");
            },
            () => {
              setSaid("Couldn't copy: select the text and copy it by hand.");
            },
          );
        }}
      >
        Copy
      </button>
      <span className="code-block__said" role="status">
        {said}
      </span>
    </>
  );
}

function Detection({
  a,
  s,
  cal,
}: {
  a: S["AlertDetail"] | undefined;
  s: S["SessionDetail"] | undefined;
  cal: S["CalibrationSummary"] | null | undefined;
}) {
  const strip = useStrip(s?.id ?? 0);
  const d = a?.snapshot ?? s?.score ?? null;
  const scale = traceScale(cal, d);
  const items = strip.data?.items ?? [];
  const cross = crossings(items, scale);
  return (
    <Group title="Detection">
      <Facts>
        {a && (
          <Fact k="Trigger">
            {triggerLabel(a.trigger)} at command {a.trigger_seq}
          </Fact>
        )}
        {a?.trigger === "scrub_evasion" ? (
          <Fact k="Quarantined">
            {a.snapshot.scrub_quarantined ?? a.session.scrub_quarantined} commands
          </Fact>
        ) : (
          <>
            <Fact k="R (rolling mean)">
              peak {stat(d?.rolling_max)} · alert ≥ {stat(d?.rolling_threshold)}
            </Fact>
            <Fact k="S (CUSUM)">
              peak {stat(d?.cusum_max)} · alert ≥ {stat(d?.cusum_threshold)}
            </Fact>
            <Fact k="Margin">{stat(d?.margin)}</Fact>
          </>
        )}
        <Fact k="Crossings">
          {cross.length === 0 ? (
            "none"
          ) : (
            <ul className="drawer-list">
              {cross.map((c) => (
                <li key={`${c.seq}-${c.stat}`} title={crossingText(c)}>
                  {crossingLabel(c)} ({c.stat === "rolling" ? "R" : "S"})
                </li>
              ))}
            </ul>
          )}
        </Fact>
      </Facts>
      {items.length > 0 && (
        <>
          <TraceChart points={items} scale={scale} />
          <TraceLegend scale={scale} />
        </>
      )}
    </Group>
  );
}

/**
 * The raw numbers behind the plain summary, for an analyst who wants them: detection, calibration, model, capture,
 * identifiers and the raw snapshot. Everything is rendered as text.
 */
export function TechnicalDrawer({
  a,
  s,
  onClose,
}: {
  a?: S["AlertDetail"];
  s?: S["SessionDetail"];
  onClose: () => void;
}) {
  const base = a?.session ?? s;
  if (!base) return null;
  const snap = a?.snapshot;
  const release = s?.release ?? null;
  const cal = release?.calibration;
  const score = s?.score;
  const c = s?.counts;
  const alertId = a?.id ?? s?.alert?.id;
  const raw = snap ?? score ?? null;
  const policy = a?.policy ?? s?.policy;
  const hash = snap?.calibration_hash ?? a?.calibration_hash ?? cal?.calibration_hash;
  const commands = release?.thresholds?.commands ?? null;
  return (
    <Drawer title="Technical details" onClose={onClose}>
      <Detection a={a} s={s} cal={cal} />
      <Group title="Calibration">
        <Facts>
          <Fact k="k">{num(snap?.k ?? score?.k ?? cal?.k)}</Fact>
          <Fact k="n_min">{num(score?.n_min ?? cal?.n_min)}</Fact>
          <Fact k="κ">{num(snap?.kappa ?? cal?.kappa)}</Fact>
          <Fact k="clip">{num(cal?.clip)}</Fact>
          <Fact k="A_ref">{num(snap?.a_ref ?? score?.a_ref ?? cal?.a_ref)}</Fact>
        </Facts>
      </Group>
      <Group title="Policy">
        {policy ? (
          <Facts>
            <Fact k="Name">{policy.name}</Fact>
            <Fact k="Version">
              {policy.version === null ? "default (none saved)" : `v${String(policy.version)}`}
            </Fact>
            <Fact k="Kind">{policy.kind === "preset" ? "Preset" : "Advanced"}</Fact>
            <Fact k="Hash">
              {snap?.policy_hash ? <code className="id">{snap.policy_hash}</code> : "—"}
            </Fact>
          </Facts>
        ) : (
          <p className="meta">No policy was recorded for this score.</p>
        )}
      </Group>
      <Group title="Model">
        <Facts>
          <Fact k="Release">
            <code>{snap?.release_tag ?? release?.tag ?? "—"}</code>
          </Fact>
          <Fact k="Runtime">{snap?.runtime ?? release?.runtime ?? "—"}</Fact>
          <Fact k="Command thresholds">
            {commands
              ? `alert ≥ ${prob(commands.alert)} · balanced ≥ ${prob(commands.balanced)}`
              : "—"}
          </Fact>
          <Fact k="Calibration hash">{hash ? <code className="id">{hash}</code> : "—"}</Fact>
        </Facts>
        <CalibrationNote cal={cal} />
      </Group>
      <Group title="Capture">
        {c ? (
          <Facts>
            <Fact k="Scored">{count(c.pieces_scored, "command")}</Fact>
            <Fact k="Skipped">{c.pieces_skipped + c.pieces_masked + c.unscored}</Fact>
            <Fact k="Quarantined">{c.quarantined}</Fact>
            <Fact k="Unwrap version">{release?.unwrap_version ?? "—"}</Fact>
            <Fact k="Scrubber version">{release?.scrubber_version ?? "—"}</Fact>
          </Facts>
        ) : (
          <p className="meta">Loading…</p>
        )}
      </Group>
      <Group title="Identifiers">
        <Facts>
          <Fact k="Session">
            <CopyId label="session ID" value={base.session_id} />
          </Fact>
          {alertId && (
            <Fact k="Alert">
              <CopyId label="alert ID" value={alertId} />
            </Fact>
          )}
          <Fact k="Host">
            <CopyId label="host ID" value={base.host.id} />
          </Fact>
        </Facts>
      </Group>
      <Group title="Raw snapshot">
        <div className="drawer-raw" role="region" aria-label="Raw snapshot" tabIndex={0}>
          <pre>{JSON.stringify(raw, null, 2)}</pre>
        </div>
      </Group>
    </Drawer>
  );
}
