import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { useQueryClient } from "@tanstack/react-query";
import { useCreateHost, useHost, type S } from "../../api/queries";
import { describeError } from "../../components/bits";
import { duration, utc } from "../../lib/format";
import { InstallSteps, NoPackageNotice, useNoSensorPackage } from "./InstallSteps";

export type Issued = S["EnrollmentIssued"] & { name: string };

const POLL_MS = 3_000;
const TROUBLESHOOT_AFTER_MS = 10 * 60_000;
const STEPS = ["Name", "Install", "Connect"] as const;

/** The sensor has used the enrollment token and holds its own token. */
export function sensorConnected(h: S["Host"]): boolean {
  const et = h.enrollment_token.status;
  const own = h.host_token.status;
  return et !== "unused" && et !== "expired" && (own === "active" || own === "grace");
}

function Progress({ at }: { at: number }) {
  return (
    <ol className="wizard__steps" aria-label="Progress">
      {STEPS.map((label, i) => (
        <li
          key={label}
          aria-current={i === at ? "step" : undefined}
          className={i < at ? "is-done" : undefined}
        >
          <span className="wizard__n" aria-hidden="true">
            {i < at ? "✓" : i + 1}
          </span>
          {label}
          {i < at && <span className="sr-only"> (done)</span>}
        </li>
      ))}
    </ol>
  );
}

function NameStep({ onIssued, onCancel }: { onIssued: (i: Issued) => void; onCancel: () => void }) {
  const create = useCreateHost();
  const noPackage = useNoSensorPackage();
  const [name, setName] = useState("");
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    input.current?.focus();
  }, []);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    const n = name.trim();
    create.mutate(n, {
      onSuccess: (data) => {
        onIssued({ ...data, name: n });
        create.reset();
      },
    });
  };
  return (
    <form className="wizard__body" onSubmit={submit} aria-label="Name the host">
      <div className="field">
        <label htmlFor="host-name">Host name</label>
        <input
          id="host-name"
          ref={input}
          required
          maxLength={64}
          pattern="[A-Za-z0-9][A-Za-z0-9._ \-]*"
          aria-describedby="host-name-hint"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
          }}
        />
        <span id="host-name-hint" className="field__hint">
          Letters, digits, dot, dash, underscore and space; up to 64. Adding a host issues a
          one-time enrollment token.
        </span>
      </div>
      {noPackage && <NoPackageNotice />}
      {create.isError && (
        <p className="notice" role="alert">
          Couldn't add the host:{" "}
          {create.error instanceof Error &&
          "code" in create.error &&
          create.error.code === "conflict"
            ? "that name is taken"
            : describeError(create.error)}
          .
        </p>
      )}
      <div className="form-actions">
        <button type="submit" className="btn btn--primary" disabled={create.isPending}>
          Add host and issue token
        </button>
        <button type="button" className="btn btn--ghost" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}

/** The one-time secret. It lives only in this component tree's state; closing the wizard drops it. */
function InstallStep({
  issued,
  onNext,
  onClose,
}: {
  issued: Issued;
  onNext: () => void;
  onClose: () => void;
}) {
  const [copied, setCopied] = useState("");
  const noPackage = useNoSensorPackage();
  const [left] = useState(() => (new Date(issued.expires_at).getTime() - Date.now()) / 1000);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    heading.current?.focus();
  }, []);
  return (
    <div className="wizard__body">
      <div className="reveal" role="region" aria-labelledby="reveal-h">
        <h3 id="reveal-h" ref={heading} tabIndex={-1}>
          Enrollment token for {issued.name}
        </h3>
        <p className="reveal-warn">
          <strong>Shown once.</strong> Copy it now and paste it when the install script asks for it.
          ROGUE keeps only a hash and cannot show it again. It expires {utc(issued.expires_at)}
          {left > 0 && ` (in ${duration(left)})`}.
        </p>
        <div className="reveal-row">
          <input
            className="reveal-token"
            readOnly
            value={issued.enrollment_token}
            aria-label="Enrollment token"
            spellCheck={false}
            autoComplete="off"
            onFocus={(e) => {
              e.target.select();
            }}
          />
          <button
            type="button"
            className="btn"
            onClick={() => {
              navigator.clipboard.writeText(issued.enrollment_token).then(
                () => {
                  setCopied("Copied to the clipboard.");
                },
                () => {
                  setCopied("Couldn't copy: select the token and copy it by hand.");
                },
              );
            }}
          >
            Copy
          </button>
        </div>
        <p className="verdict-status" role="status">
          {copied}
        </p>
      </div>
      <InstallSteps />
      <div className="form-actions reveal-done">
        <button type="button" className={noPackage ? "btn" : "btn btn--primary"} onClick={onNext}>
          Next: wait for the sensor
        </button>
        <button
          type="button"
          className={noPackage ? "btn btn--primary" : "btn btn--ghost"}
          onClick={onClose}
        >
          Done, hide the token
        </button>
      </div>
    </div>
  );
}

function Troubleshooting({ hostName, expired }: { hostName: string; expired: boolean }) {
  return (
    <div className="notice" role="group" aria-label="Troubleshooting">
      <p>
        <strong>{hostName} has not connected after 10 minutes.</strong> Check on the host:
      </p>
      <ul>
        <li>The install script finished without an error. Run it again if the checksum failed.</li>
        <li>
          The sensor service is running on the host (check it with the host&rsquo;s service
          manager).
        </li>
        <li>
          It can reach this server: <code>curl -fsS &lt;server URL&gt;/healthz</code>, or look for a
          firewall or proxy in between.
        </li>
        <li>
          {expired
            ? "The enrollment token has expired. "
            : "The enrollment token is valid for a limited time. "}
          Close this and use Re-enroll in the host&rsquo;s row menu for a new one.
        </li>
      </ul>
    </div>
  );
}

function WaitStep({
  issued,
  onBack,
  onClose,
}: {
  issued: Issued;
  onBack: () => void;
  onClose: () => void;
}) {
  const qc = useQueryClient();
  const q = useHost(issued.host_id, POLL_MS, sensorConnected);
  const connected = q.data ? sensorConnected(q.data) : false;
  const expired = q.data?.enrollment_token.status === "expired";
  const [late, setLate] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    heading.current?.focus();
  }, []);
  useEffect(() => {
    if (connected) {
      void qc.invalidateQueries({ queryKey: ["hosts"] });
      return;
    }
    const t = setTimeout(() => {
      setLate(true);
    }, TROUBLESHOOT_AFTER_MS);
    return () => {
      clearTimeout(t);
    };
  }, [connected, qc]);
  return (
    <div className="wizard__body">
      <h3 id="wait-h" ref={heading} tabIndex={-1}>
        Wait for the sensor
      </h3>
      <p role="status" className={connected ? "wizard__ok" : "wizard__wait"}>
        {connected
          ? `✓ Connected: ${issued.name} is reporting.`
          : "Waiting for the sensor to connect…"}
      </p>
      {!connected && q.isError && (
        <p className="notice" role="alert">
          Couldn't check the host: {describeError(q.error)}. Trying again.
        </p>
      )}
      {!connected && !late && (
        <p className="meta">
          Run the install script on the host, then paste the token. This page checks every 3
          seconds.
        </p>
      )}
      <div aria-live="polite">
        {!connected && late && <Troubleshooting hostName={issued.name} expired={expired} />}
      </div>
      <div className="form-actions">
        {connected && (
          <>
            <Link
              className="btn btn--primary"
              to={`/hosts?host=${issued.host_id}`}
              onClick={onClose}
            >
              Open {issued.name}
            </Link>
            <Link className="btn" to={`/sessions?host=${issued.host_id}`} onClick={onClose}>
              View its sessions
            </Link>
          </>
        )}
        {!connected && (
          <button type="button" className="btn" onClick={onBack}>
            Back to the token
          </button>
        )}
        <button type="button" className="btn btn--ghost" onClick={onClose}>
          {connected ? "Close" : "Done, hide the token"}
        </button>
      </div>
    </div>
  );
}

/**
 * Add a host in three steps: name, install, wait. `start` skips the name step (re-enroll).
 * The token exists only in this component's state.
 */
export function AddHostWizard({ start, onClose }: { start: Issued | null; onClose: () => void }) {
  const [issued, setIssued] = useState<Issued | null>(start);
  const [step, setStep] = useState<"install" | "wait">("install");
  const at = issued === null ? 0 : step === "install" ? 1 : 2;
  return (
    <section className="panel wizard" aria-labelledby="wizard-h">
      <h2 id="wizard-h">{start ? `Re-enroll ${start.name}` : "Add host"}</h2>
      <Progress at={at} />
      {issued === null && <NameStep onIssued={setIssued} onCancel={onClose} />}
      {issued && step === "install" && (
        <InstallStep
          issued={issued}
          onNext={() => {
            setStep("wait");
          }}
          onClose={onClose}
        />
      )}
      {issued && step === "wait" && (
        <WaitStep
          issued={issued}
          onBack={() => {
            setStep("install");
          }}
          onClose={onClose}
        />
      )}
    </section>
  );
}
