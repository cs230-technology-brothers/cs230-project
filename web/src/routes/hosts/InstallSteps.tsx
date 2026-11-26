import { useState } from "react";
import { useSensorPackages, type S } from "../../api/queries";
import { CodeBlock } from "../../components/CodeBlock";
import { describeError } from "../../components/bits";
import { utc } from "../../lib/format";

type Pkg = S["SensorPackage"];

const optionLabel = (p: Pkg) => `${p.version} · ${p.arch} · built ${utc(p.built_at)}`;

const LOOPBACK = new Set(["127.0.0.1", "[::1]", "::1", "localhost"]);

/** The sensor refuses plain http to a non-loopback server unless install.sh is run with --allow-insecure-http. */
export function needsInsecureHttpFlag(server: string) {
  try {
    const u = new URL(server);
    return u.protocol === "http:" && !LOOPBACK.has(u.hostname.toLowerCase());
  } catch {
    return false;
  }
}

/** The install commands for one package. The enrollment token is not in them: `rogue-sensor enroll` prompts for it. */
export function installCommands(server: string, p: Pkg, checksums: string) {
  const base = `${server}/downloads/sensor`;
  const flag = needsInsecureHttpFlag(server) ? " --allow-insecure-http" : "";
  const c = {
    download: `curl -fsSLO ${base}/${p.file}\ncurl -fsSLO ${base}/${checksums}`,
    verify: `sha256sum -c --ignore-missing ${checksums}`,
    unpack: `tar xzf ${p.file}`,
    install: `sudo ./rogue-sensor-${p.version}/install.sh${flag}`,
    enroll: `sudo rogue-sensor enroll --server ${server}`,
  };
  // `&&` stops at the first failure, so a checksum mismatch never reaches install.
  const script = [
    `curl -fsSLO ${base}/${p.file}`,
    `curl -fsSLO ${base}/${checksums}`,
    c.verify,
    c.unpack,
    c.install,
    c.enroll,
  ].join(" &&\n");
  return { ...c, script };
}

/** True once the server has answered and lists no sensor package (the same query as InstallSteps). */
export function useNoSensorPackage() {
  const q = useSensorPackages();
  return q.data !== undefined && q.data.packages.length === 0;
}

/** What to say when there is nothing to install yet. */
export function NoPackageNotice() {
  return (
    <p className="notice" role="status">
      No sensor package is published on this server yet. Ask the server&rsquo;s administrator to
      publish one. You can add the host now, but there is nothing to install on it yet.
    </p>
  );
}

/** Numbered steps shown with the one-time token. Packages and the server URL come from the API. */
export function InstallSteps() {
  const q = useSensorPackages();
  const [chosen, setChosen] = useState("");
  const [mode, setMode] = useState<"script" | "steps">("script");
  if (q.isPending) return <p className="cell-sub">Loading install steps…</p>;
  if (q.isError) {
    return (
      <p className="notice" role="alert">
        Couldn't load the install steps: {describeError(q.error)}. The token above is still valid.
      </p>
    );
  }
  const { packages, checksums_file: checksums, server_url } = q.data;
  const server = (server_url ?? window.location.origin).replace(/\/+$/, "");
  const pkg = packages.find((p) => p.file === chosen) ?? packages.at(0);
  const archs = new Set(packages.map((p) => p.arch));

  return (
    <div className="install">
      <h3 id="install-h">Install the sensor on the host</h3>
      {!pkg ? (
        <>
          <NoPackageNotice />
          <p className="steps__aside">Don&rsquo;t reload the page: that hides the token.</p>
          <div>
            <button
              type="button"
              className="btn"
              disabled={q.isFetching}
              onClick={() => void q.refetch()}
            >
              {q.isFetching ? "Checking…" : "Check again"}
            </button>
          </div>
        </>
      ) : (
        <>
          {packages.length > 1 && (
            <div className="field install__pkg">
              <label htmlFor="sensor-pkg">Package</label>
              <select
                id="sensor-pkg"
                aria-describedby="sensor-pkg-hint"
                value={pkg.file}
                onChange={(e) => {
                  setChosen(e.target.value);
                }}
              >
                {packages.map((p) => (
                  <option key={p.file} value={p.file}>
                    {optionLabel(p)}
                  </option>
                ))}
              </select>
              <span id="sensor-pkg-hint" className="field__hint">
                {packages.length} builds published, newest first.
                {archs.size > 1 &&
                  " Match the host's architecture: uname -m prints aarch64 for arm64, x86_64 for amd64."}
              </span>
            </div>
          )}
          <fieldset className="segmented install__mode">
            <legend className="sr-only">How to install</legend>
            {(
              [
                ["script", "One script"],
                ["steps", "Step by step"],
              ] as const
            ).map(([value, label]) => (
              <label key={value}>
                <input
                  type="radio"
                  name="install-mode"
                  checked={mode === value}
                  onChange={() => {
                    setMode(value);
                  }}
                />
                {label}
              </label>
            ))}
          </fieldset>
          {mode === "script" ? (
            <Script server={server} pkg={pkg} checksums={checksums} />
          ) : (
            <Steps server={server} pkg={pkg} checksums={checksums} />
          )}
        </>
      )}
    </div>
  );
}

function Script({ server, pkg, checksums }: { server: string; pkg: Pkg; checksums: string }) {
  const c = installCommands(server, pkg, checksums);
  return (
    <div className="install__script">
      <p>
        Paste this into a terminal on the host. It stops at the first error, including a failed
        checksum, and asks for the enrollment token above at the end.
      </p>
      <CodeBlock label="install script" text={c.script} />
      <p className="steps__aside">
        Expected SHA256 of {pkg.file} <code className="hash">{pkg.sha256}</code>
      </p>
      {needsInsecureHttpFlag(server) && (
        <p className="steps__aside">
          The script allows plain http to this server. Use it in the lab only; an https server URL
          needs no flag.
        </p>
      )}
    </div>
  );
}

function Steps({ server, pkg, checksums }: { server: string; pkg: Pkg; checksums: string }) {
  const c = installCommands(server, pkg, checksums);
  return (
    <ol className="steps" aria-labelledby="install-h">
      <li>
        <p>Download the package and its checksums on the host.</p>
        <CodeBlock label="download commands" text={c.download} />
      </li>
      <li>
        <p>
          Check the download. It must print <code>{pkg.file}: OK</code>.
        </p>
        <CodeBlock label="verify command" text={c.verify} />
        <p className="steps__aside">
          Expected SHA256 <code className="hash">{pkg.sha256}</code>
        </p>
      </li>
      <li>
        <p>Unpack it.</p>
        <CodeBlock label="unpack command" text={c.unpack} />
      </li>
      <li>
        <p>Install it.</p>
        <CodeBlock label="install command" text={c.install} />
        {needsInsecureHttpFlag(server) && (
          <p className="steps__aside">
            The flag allows plain http to this server. Use it in the lab only; an https server URL
            needs no flag.
          </p>
        )}
      </li>
      <li>
        <p>Enroll the host. Paste the enrollment token above when the command asks for it.</p>
        <CodeBlock label="enroll command" text={c.enroll} />
      </li>
      <li>
        <p>
          Continue to the next step, which waits for the sensor. The host shows as{" "}
          <strong>Not enrolled yet</strong> until the sensor enrolls, then as{" "}
          <strong>Healthy</strong> once it reports in.
        </p>
      </li>
    </ol>
  );
}
