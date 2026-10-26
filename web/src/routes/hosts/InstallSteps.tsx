import { useState } from "react";
import { useSensorPackages, type S } from "../../api/queries";
import { CodeBlock } from "../../components/CodeBlock";
import { describeError } from "../../components/bits";

type Pkg = S["SensorPackage"];

const optionLabel = (p: Pkg) => `${p.version} · ${p.arch}`;

/** The install commands for one package. The enrollment token is not in them: `rogue-sensor enroll` prompts for it. */
export function installCommands(server: string, p: Pkg, checksums: string) {
  const base = `${server}/downloads/sensor`;
  return {
    download: `curl -fsSLO ${base}/${p.file}\ncurl -fsSLO ${base}/${checksums}`,
    verify: `sha256sum -c --ignore-missing ${checksums}`,
    unpack: `tar xzf ${p.file}`,
    install: `sudo ./rogue-sensor-${p.version}/install.sh`,
    enroll: `sudo rogue-sensor enroll --server ${server}`,
  };
}

/** Numbered steps shown with the one-time token. Packages and the server URL come from the API. */
export function InstallSteps() {
  const q = useSensorPackages();
  const [chosen, setChosen] = useState("");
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

  return (
    <div className="install">
      <h3 id="install-h">Install the sensor on the host</h3>
      {!pkg ? (
        <>
          <p className="notice" role="status">
            No sensor package is published on this server, so there is nothing to download yet.
            Build one on the machine that runs the stack, then reload this page:
          </p>
          <CodeBlock label="build command" text="just sensor-package" />
        </>
      ) : (
        <>
          {packages.length > 1 && (
            <div className="field field--inline">
              <label htmlFor="sensor-pkg">Package</label>
              <select
                id="sensor-pkg"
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
            </div>
          )}
          <Steps server={server} pkg={pkg} checksums={checksums} />
        </>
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
          Check the download. It must print <code>{pkg.file}: OK</code>; the expected SHA256 is{" "}
          <code className="hash">{pkg.sha256}</code>.
        </p>
        <CodeBlock label="verify command" text={c.verify} />
      </li>
      <li>
        <p>Unpack it.</p>
        <CodeBlock label="unpack command" text={c.unpack} />
      </li>
      <li>
        <p>Install it.</p>
        <CodeBlock label="install command" text={c.install} />
      </li>
      <li>
        <p>Enroll the host. The command asks for the enrollment token above; paste it there.</p>
        <CodeBlock label="enroll command" text={c.enroll} />
      </li>
      <li>
        <p>
          After its first heartbeat or batch the host shows as active (<strong>Healthy</strong>) in
          the list below. It stays <strong>Pending</strong> until the sensor has enrolled.
        </p>
      </li>
    </ol>
  );
}
