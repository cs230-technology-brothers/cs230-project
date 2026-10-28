import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { HOST, signedIn } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

const SECRET = "rge_enroll_s3cr3t_value";
const SHA = "ab".repeat(32);
const PKG = {
  arch: "arm64" as const,
  built_at: "2026-10-26T07:49:00Z",
  file: "rogue-sensor-0.3.0-linux-arm64.tar.gz",
  sha256: SHA,
  size: 51_234_567,
  version: "0.3.0",
};
const PACKAGES = { checksums_file: "SHA256SUMS", packages: [PKG], server_url: "http://proxy:8080" };
const packages = (body: unknown) =>
  http.get("/api/v1/sensor/package", () => HttpResponse.json(body as Record<string, unknown>));
const created = http.post("/api/v1/hosts", () =>
  HttpResponse.json(
    { enrollment_token: SECRET, expires_at: "2099-01-01T00:00:00Z", host_id: "h9" },
    { status: 201 },
  ),
);

async function addHost(name: string) {
  await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
  await userEvent.type(screen.getByLabelText("Host name"), name);
  await userEvent.click(screen.getByRole("button", { name: "Add host and issue token" }));
  return screen.findByRole("region", { name: `Enrollment token for ${name}` });
}
const SILENT = {
  ...HOST,
  id: "h2",
  name: "lab-vm-2",
  health: {
    status: "silent" as const,
    conditions: [{ code: "silent" as const, message: "No contact for 2 h" }],
  },
};

describe("hosts", () => {
  it("shows health as a label with its condition, and no admin actions for an analyst", async () => {
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({ items: [HOST, SILENT], next_cursor: null }),
      ),
    );
    const { container } = renderApp("/hosts");
    const row = (await screen.findByRole("rowheader", { name: "lab-vm-2" })).closest("tr")!;
    expect(within(row).getByText("Silent")).toBeInTheDocument();
    expect(
      within(row).getByText(/Check that the sensor is running and can reach the server/),
    ).toBeInTheDocument();
    expect(screen.getByText(/1 needs attention/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add host" })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("splits pending into not enrolled, token revoked and test, each with a cause line", async () => {
    const pending = { status: "pending" as const, conditions: [] };
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({
          items: [
            {
              ...HOST,
              id: "n1",
              name: "fresh-vm",
              health: pending,
              last_seen_at: null,
              n_sessions: 0,
              host_token: { status: "none" },
            },
            { ...HOST, id: "n2", name: "old-vm", health: pending, host_token: { status: "none" } },
            {
              ...HOST,
              id: "n3",
              name: "replay",
              kind: "replay" as const,
              health: pending,
              host_token: { status: "none" },
            },
          ],
          next_cursor: null,
        }),
      ),
    );
    renderApp("/hosts");
    const row = async (name: string) =>
      (await screen.findByRole("rowheader", { name: new RegExp(name) })).closest("tr")!;
    const fresh = await row("fresh-vm");
    expect(within(fresh).getByText("Not enrolled yet")).toBeInTheDocument();
    expect(within(fresh).getByText(/Add a token and enroll the sensor/)).toBeInTheDocument();
    const old = await row("old-vm");
    expect(within(old).getByText("Token revoked")).toBeInTheDocument();
    expect(within(old).getByText(/Issue a new token to re-enroll/)).toBeInTheDocument();
    const test = await row("replay");
    expect(within(test).getByText("Test (replay)")).toBeInTheDocument();
    expect(within(test).getByText("Test")).toBeInTheDocument();
    expect(screen.queryByText("Pending")).not.toBeInTheDocument();
  });

  it("gives a cause and fix per condition, one coarse unit of time, and details on demand", async () => {
    const recent = new Date(Date.now() - 566 * 60_000).toISOString();
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({
          items: [
            {
              ...SILENT,
              last_seen_at: recent,
              health: {
                status: "silent" as const,
                conditions: [{ code: "silent" as const, message: "Nothing received for 566 min" }],
              },
            },
          ],
          next_cursor: null,
        }),
      ),
    );
    renderApp("/hosts");
    const row = (await screen.findByRole("rowheader", { name: /lab-vm-2/ })).closest("tr")!;
    expect(
      within(row).getByText(/No report for 9 h\. Check that the sensor is running/),
    ).toBeInTheDocument();
    expect(row.querySelector(".cause, .conditions")).not.toHaveTextContent("566 min");
    expect(screen.getByText(/1 needs attention/)).toBeInTheDocument();
    const details = row.querySelector("details.host-details")!;
    expect(details).not.toHaveAttribute("open");
    expect(details).toHaveTextContent("0.3.0");
    expect(details).toHaveTextContent("scrub-3");
    expect(details).toHaveTextContent("Nothing received for 566 min");
  });

  it("lets an admin add a host and shows the enrollment token once", async () => {
    let body: unknown;
    let csrf: string | null = null;
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      packages(PACKAGES),
      http.post("/api/v1/hosts", async ({ request }) => {
        body = await request.json();
        csrf = request.headers.get("x-csrf-token");
        return HttpResponse.json(
          { enrollment_token: SECRET, expires_at: "2099-01-01T00:00:00Z", host_id: "h9" },
          { status: 201 },
        );
      }),
    );
    const { container } = renderApp("/hosts");
    await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
    await userEvent.type(screen.getByLabelText("Host name"), "lab-vm-9");
    await userEvent.click(screen.getByRole("button", { name: "Add host and issue token" }));

    const reveal = await screen.findByRole("region", { name: "Enrollment token for lab-vm-9" });
    expect(within(reveal).getByRole("heading", { name: /Enrollment token/ })).toHaveFocus();
    expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
    expect(reveal).toHaveTextContent("Shown once.");
    expect(body).toEqual({ name: "lab-vm-9" });
    expect(csrf).toBe("csrf-1");
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(within(reveal).getByRole("button", { name: "Done, hide the token" }));
    expect(screen.queryByDisplayValue(SECRET)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add host" })).toHaveFocus();
  });

  it("focuses the name field on open and returns focus on cancel", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
    );
    renderApp("/hosts");
    await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
    expect(screen.getByLabelText("Host name")).toHaveFocus();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: "Add host" })).toHaveFocus();
  });

  describe("install steps after adding a host", () => {
    const hosts = http.get("/api/v1/hosts", () =>
      HttpResponse.json({ items: [], next_cursor: null }),
    );

    it("fills the steps from the API and copies each command", async () => {
      const user = userEvent.setup();
      server.use(...signedIn("admin"), hosts, created, packages(PACKAGES));
      const { container } = renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");

      const steps = await within(reveal).findByRole("list", {
        name: "Install the sensor on the host",
      });
      expect(within(steps).getAllByRole("listitem")).toHaveLength(6);
      const base = "http://proxy:8080/downloads/sensor";
      expect(within(steps).getByLabelText("download commands")).toHaveTextContent(
        `curl -fsSLO ${base}/${PKG.file} curl -fsSLO ${base}/SHA256SUMS`,
      );
      expect(within(steps).getByLabelText("verify command")).toHaveTextContent(
        "sha256sum -c --ignore-missing SHA256SUMS",
      );
      expect(within(steps).getByLabelText("unpack command")).toHaveTextContent(
        `tar xzf ${PKG.file}`,
      );
      expect(within(steps).getByLabelText("install command")).toHaveTextContent(
        "sudo ./rogue-sensor-0.3.0/install.sh --allow-insecure-http",
      );
      expect(steps).toHaveTextContent(/plain http .*lab only.*https .*no flag/is);
      expect(within(steps).getByLabelText("enroll command")).toHaveTextContent(
        "sudo rogue-sensor enroll --server http://proxy:8080",
      );
      expect(steps).toHaveTextContent(SHA);
      expect(steps).toHaveTextContent("shows as Not enrolled yet until the sensor enrolls");
      expect(steps).not.toHaveTextContent(SECRET);
      expect(await axe(container)).toHaveNoViolations();

      await user.click(within(steps).getByRole("button", { name: "Copy enroll command" }));
      expect(await navigator.clipboard.readText()).toBe(
        "sudo rogue-sensor enroll --server http://proxy:8080",
      );
      const block = within(steps).getByLabelText("enroll command").parentElement!;
      expect(within(block).getByRole("status")).toHaveTextContent("Copied");
    });

    it.each([
      "https://rogue.lab.example:8443",
      "http://127.0.0.1:8080",
      "http://localhost:8080",
      "http://[::1]:8080",
    ])("leaves out --allow-insecure-http for %s", async (server_url) => {
      server.use(...signedIn("admin"), hosts, created, packages({ ...PACKAGES, server_url }));
      renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");

      const install = await within(reveal).findByLabelText("install command");
      expect(install).toHaveTextContent(/^sudo \.\/rogue-sensor-0\.3\.0\/install\.sh$/);
      expect(reveal).not.toHaveTextContent("plain http");
    });

    it("falls back to the browser origin and lets the admin pick a package", async () => {
      server.use(
        ...signedIn("admin"),
        hosts,
        created,
        packages({
          ...PACKAGES,
          server_url: null,
          packages: [PKG, { ...PKG, arch: "amd64", file: "rogue-sensor-0.3.0-linux-amd64.tar.gz" }],
        }),
      );
      renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");
      const origin = window.location.origin;

      expect(await within(reveal).findByLabelText("enroll command")).toHaveTextContent(
        `--server ${origin}`,
      );
      expect(within(reveal).getByText(/2 builds published/)).toHaveTextContent("uname -m");
      await userEvent.selectOptions(
        within(reveal).getByLabelText("Package"),
        "rogue-sensor-0.3.0-linux-amd64.tar.gz",
      );
      expect(within(reveal).getByLabelText("download commands")).toHaveTextContent(
        `${origin}/downloads/sensor/rogue-sensor-0.3.0-linux-amd64.tar.gz`,
      );
    });

    it("says so when no package is published, and checks again without dropping the token", async () => {
      let list: (typeof PKG)[] = [];
      server.use(
        ...signedIn("admin"),
        hosts,
        created,
        http.get("/api/v1/sensor/package", () =>
          HttpResponse.json({ ...PACKAGES, packages: list }),
        ),
      );
      renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");

      expect(await within(reveal).findByText(/No sensor package is published/)).toBeInTheDocument();
      expect(within(reveal).getByLabelText("build command")).toHaveTextContent(
        "just sensor-package",
      );
      expect(within(reveal).queryByRole("list", { name: /Install the sensor/ })).toBeNull();

      list = [PKG];
      await userEvent.click(within(reveal).getByRole("button", { name: "Check again" }));
      expect(
        await within(reveal).findByRole("list", { name: "Install the sensor on the host" }),
      ).toBeInTheDocument();
      expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
    });

    it("keeps the token usable when the install steps fail to load", async () => {
      server.use(
        ...signedIn("admin"),
        hosts,
        created,
        http.get("/api/v1/sensor/package", () => HttpResponse.json({}, { status: 503 })),
      );
      renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");

      expect(await within(reveal).findByRole("alert")).toHaveTextContent("the server returned 503");
      expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
    });
  });

  it("states an empty fleet", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
    );
    renderApp("/hosts");
    expect(
      await screen.findByText(
        "No hosts yet. Add your first host to start monitoring shell activity.",
      ),
    ).toBeInTheDocument();
  });

  it("shows the cause and a retry when the server fails", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/hosts", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
    );
    renderApp("/hosts");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("the server returned 503");
    expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  it("opens the add-host form when linked with ?add=1", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
      packages(PACKAGES),
    );
    renderApp("/hosts?add=1");
    expect(await screen.findByLabelText("Host name")).toBeInTheDocument();
  });
});
