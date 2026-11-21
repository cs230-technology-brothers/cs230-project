import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it, vi } from "vitest";
import type { S } from "../api/queries";
import { GROUP, GROUP_EMPTY, HOST, groupsHandler, signedIn } from "../test/fixtures";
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
  await screen.findByRole("region", { name: `Enrollment token for ${name}` });
  return screen.getByRole("region", { name: "Add host" });
}
const SILENT = {
  ...HOST,
  id: "h2",
  name: "lab-vm-2",
  state: "silent" as const,
  cause: "No report for 2 h.",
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
    expect(within(row).getByText("No report for 2 h.")).toBeInTheDocument();
    expect(within(row).getByText(/Check that the sensor service is running/)).toBeInTheDocument();
    expect(within(row).getByText("sudo rogue-sensor status").tagName).toBe("CODE");
    expect(screen.getByText(/1 needs attention/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add host" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Actions for/ })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("counts reporting, silent, pending and test hosts from the server state", async () => {
    const row = (id: string, state: S["Host"]["state"]) => ({ ...HOST, id, name: id, state });
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({
          items: [
            row("a", "healthy"),
            row("b", "warning"),
            row("c", "silent"),
            row("d", "not_enrolled"),
            row("e", "revoked"),
            row("f", "test"),
          ],
          next_cursor: null,
        }),
      ),
    );
    renderApp("/hosts");
    const tiles = await screen.findByRole("list", { name: "Hosts by state" });
    const counts = within(tiles)
      .getAllByRole("listitem")
      .map((li) => li.textContent);
    expect(counts).toEqual(["Reporting2", "Silent1", "Pending2", "Test1"]);
  });

  it("splits pending into not enrolled, token revoked and test, each with a cause line", async () => {
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () =>
        HttpResponse.json({
          items: [
            {
              ...HOST,
              id: "n1",
              name: "fresh-vm",
              state: "not_enrolled",
              cause: "The enrollment token has not been used yet.",
              last_seen_at: null,
              n_sessions: 0,
              host_token: { status: "none" },
            },
            {
              ...HOST,
              id: "n2",
              name: "old-vm",
              state: "revoked",
              cause: "Disconnected by an admin.",
              host_token: { status: "none" },
            },
            {
              ...HOST,
              id: "n3",
              name: "replay",
              kind: "replay" as const,
              state: "test",
              cause: "Replayed sessions, no sensor.",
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
    expect(
      within(fresh).getByText("The enrollment token has not been used yet."),
    ).toBeInTheDocument();
    expect(within(fresh).getByText(/Install the sensor with a new token/)).toBeInTheDocument();
    const old = await row("old-vm");
    expect(within(old).getByText("Disconnected")).toBeInTheDocument();
    expect(within(old).getByText("Disconnected by an admin.")).toBeInTheDocument();
    expect(within(old).getByText(/use Re-enroll/)).toBeInTheDocument();
    const test = await row("replay");
    expect(within(test).getByText("Test (replay)")).toBeInTheDocument();
    expect(within(test).getByText("Test")).toBeInTheDocument();
  });

  it("opens a drawer with tokens, versions, capture stats, raw JSON on demand and history", async () => {
    const host = {
      ...SILENT,
      first_seen_at: "2026-10-20T08:00:00Z",
      clock_skew_s: 2,
      capture_stats: { lost: 3, truncated: 1, custom_counter: { a: 1 } },
      host_token: { status: "active" as const, expires_at: "2027-01-01T00:00:00Z" },
    };
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [host], next_cursor: null })),
      http.get("/api/v1/hosts/h2", () => HttpResponse.json(host)),
    );
    const { container } = renderApp("/hosts");
    await userEvent.click(await screen.findByRole("button", { name: "lab-vm-2" }));

    const drawer = await screen.findByRole("dialog", { name: "lab-vm-2" });
    expect(drawer).toHaveTextContent("Sensor version0.3.0");
    expect(drawer).toHaveTextContent("Scrubber versionscrub-3");
    expect(drawer).toHaveTextContent("Sensor tokenactive, until");
    expect(drawer).toHaveTextContent("Events lost by the kernel3");
    expect(drawer).toHaveTextContent("custom_counter");
    expect(within(drawer).getByRole("heading", { name: "Enrollment history" })).toBeInTheDocument();
    expect(within(drawer).getByText("Sensor first connected")).toBeInTheDocument();
    const raw = within(drawer).getByText("Raw capture data").closest("details")!;
    expect(raw).not.toHaveAttribute("open");
    expect(raw).toHaveTextContent('"lost": 3');
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.click(within(drawer).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("says no capture problems when every counter is zero, and the clock offset in words", async () => {
    const host = {
      ...SILENT,
      capture_stats: { lost: 0 },
      clock_skew_s: 42,
      health: {
        status: "healthy" as const,
        conditions: [{ code: "clock_skew", message: "Clock differs by 42 s" }],
      },
    };
    server.use(
      ...signedIn("analyst"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [host], next_cursor: null })),
      http.get("/api/v1/hosts/h2", () => HttpResponse.json(host)),
    );
    renderApp("/hosts");
    expect(screen.queryByRole("columnheader", { name: "Group" })).not.toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "lab-vm-2" }));
    const drawer = await screen.findByRole("dialog", { name: "lab-vm-2" });
    expect(drawer).toHaveTextContent("No capture problems");
    expect(drawer).not.toHaveTextContent("Events lost by the kernel");
    expect(drawer).toHaveTextContent("Clock offset42 s behind the server");
    expect(drawer).not.toHaveTextContent("Clock differs by");
  });

  it("re-enrolls from the row menu and shows the new token once", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      http.post("/api/v1/hosts/:id/enrollment-tokens", () =>
        HttpResponse.json({
          enrollment_token: SECRET,
          expires_at: "2099-01-01T00:00:00Z",
          host_id: HOST.id,
        }),
      ),
      packages(PACKAGES),
    );
    renderApp("/hosts");
    await userEvent.click(
      await screen.findByLabelText("Actions for lab-vm-1", { selector: "summary" }),
    );
    await userEvent.click(screen.getByText("Re-enroll"));
    const reveal = await screen.findByRole("region", { name: "Enrollment token for lab-vm-1" });
    expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
  });

  it("disconnects only after a confirmation that explains the consequence", async () => {
    let revoked = 0;
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      http.post("/api/v1/hosts/:id/revoke", () => {
        revoked++;
        return HttpResponse.json({ host_tokens: 1, enrollment_tokens: 0 });
      }),
    );
    renderApp("/hosts");
    await userEvent.click(
      await screen.findByLabelText("Actions for lab-vm-1", { selector: "summary" }),
    );
    await userEvent.click(screen.getByText("Disconnect…"));
    const dialog = await screen.findByRole("dialog", { name: "Disconnect lab-vm-1?" });
    expect(dialog).toHaveTextContent("stops working immediately");
    expect(dialog).toHaveTextContent("Sessions already recorded stay");
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(revoked).toBe(0);
    // focus is back on the menu button, not lost to the page
    expect(screen.getByLabelText("Actions for lab-vm-1", { selector: "summary" })).toHaveFocus();

    await userEvent.click(screen.getByText("Disconnect…"));
    await userEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: "Disconnect" }),
    );
    expect(
      await screen.findByText(/Disconnected lab-vm-1: revoked 1 host token/),
    ).toBeInTheDocument();
    expect(revoked).toBe(1);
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

    await userEvent.click(screen.getByRole("button", { name: "Done, hide the token" }));
    expect(screen.queryByDisplayValue(SECRET)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add host" })).toHaveFocus();
  });

  it("never writes the token to web storage or the query cache", async () => {
    const sets: string[] = [];
    const spy = vi.spyOn(Storage.prototype, "setItem").mockImplementation((k, v) => {
      sets.push(`${k}=${v}`);
    });
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
      created,
      packages(PACKAGES),
    );
    const { client } = renderApp("/hosts");
    await addHost("lab-vm-9");

    expect(sets.join("\n")).not.toContain(SECRET);
    expect(JSON.stringify(localStorage)).not.toContain(SECRET);
    expect(JSON.stringify(sessionStorage)).not.toContain(SECRET);
    expect(
      JSON.stringify(
        client
          .getQueryCache()
          .getAll()
          .map((q) => q.state.data),
      ),
    ).not.toContain(SECRET);
    expect(
      client
        .getMutationCache()
        .getAll()
        .map((m) => m.state.data),
    ).not.toContainEqual(expect.objectContaining({ enrollment_token: SECRET }));
    spy.mockRestore();
  });

  it("focuses the name field on open and returns focus on cancel", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      packages(PACKAGES),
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

    it("gives one copy-paste script by default, with the checksum check and the token left out", async () => {
      const user = userEvent.setup();
      server.use(...signedIn("admin"), hosts, created, packages(PACKAGES));
      const { container } = renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");

      const script = await within(reveal).findByLabelText("install script");
      const base = "http://proxy:8080/downloads/sensor";
      expect(script).toHaveTextContent(
        `curl -fsSLO ${base}/${PKG.file} && curl -fsSLO ${base}/SHA256SUMS && sha256sum -c --ignore-missing SHA256SUMS && tar xzf ${PKG.file} && sudo ./rogue-sensor-0.3.0/install.sh --allow-insecure-http && sudo rogue-sensor enroll --server http://proxy:8080`,
      );
      expect(script).not.toHaveTextContent(SECRET);
      expect(reveal).toHaveTextContent(SHA);
      expect(within(reveal).queryByRole("list", { name: /Install the sensor/ })).toBeNull();
      expect(within(reveal).getByRole("radio", { name: "One script" })).toBeChecked();
      expect(await axe(container)).toHaveNoViolations();

      await user.click(within(reveal).getByRole("button", { name: "Copy install script" }));
      expect(await navigator.clipboard.readText()).toContain("sha256sum -c");
    });

    it("fills the steps from the API and copies each command", async () => {
      const user = userEvent.setup();
      server.use(...signedIn("admin"), hosts, created, packages(PACKAGES));
      const { container } = renderApp("/hosts");
      const reveal = await addHost("lab-vm-9");
      await user.click(await within(reveal).findByRole("radio", { name: "Step by step" }));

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

      const script = await within(reveal).findByLabelText("install script");
      expect(script).toHaveTextContent(/sudo \.\/rogue-sensor-0\.3\.0\/install\.sh &&/);
      expect(script).not.toHaveTextContent("--allow-insecure-http");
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

      expect(await within(reveal).findByLabelText("install script")).toHaveTextContent(
        `--server ${origin}`,
      );
      expect(within(reveal).getByText(/2 builds published/)).toHaveTextContent("uname -m");
      await userEvent.selectOptions(
        within(reveal).getByLabelText("Package"),
        "rogue-sensor-0.3.0-linux-amd64.tar.gz",
      );
      expect(within(reveal).getByLabelText("install script")).toHaveTextContent(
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
      expect(within(reveal).getByText(/nothing to install on it yet/)).toBeInTheDocument();
      expect(within(reveal).queryByText(/just sensor-package/)).toBeNull();
      expect(within(reveal).queryByText(/Build one/)).toBeNull();
      expect(within(reveal).queryByRole("list", { name: /Install the sensor/ })).toBeNull();
      expect(within(reveal).getByRole("button", { name: "Done, hide the token" })).toHaveClass(
        "btn--primary",
      );
      expect(within(reveal).getByRole("button", { name: /Next: wait/ })).not.toHaveClass(
        "btn--primary",
      );

      list = [PKG];
      await userEvent.click(within(reveal).getByRole("button", { name: "Check again" }));
      expect(await within(reveal).findByLabelText("install script")).toBeInTheDocument();
      expect(within(reveal).getByLabelText("Enrollment token")).toHaveValue(SECRET);
    });

    it("tells the admin before issuing a token that there is no package, and not when there is one", async () => {
      server.use(...signedIn("admin"), hosts, created, packages({ ...PACKAGES, packages: [] }));
      renderApp("/hosts");
      await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
      const form = screen.getByRole("form", { name: "Name the host" });
      expect(await within(form).findByRole("status")).toHaveTextContent(
        "No sensor package is published on this server yet.",
      );
      // the host can still be added
      expect(within(form).getByRole("button", { name: "Add host and issue token" })).toBeEnabled();
    });

    it("shows no such notice on the name step when a package exists", async () => {
      let asked = false;
      server.use(
        ...signedIn("admin"),
        hosts,
        created,
        http.get("/api/v1/sensor/package", () => {
          asked = true;
          return HttpResponse.json(PACKAGES);
        }),
      );
      renderApp("/hosts");
      await userEvent.click(await screen.findByRole("button", { name: "Add host" }));
      const form = screen.getByRole("form", { name: "Name the host" });
      await vi.waitFor(() => {
        expect(asked).toBe(true);
      });
      expect(within(form).queryByText(/No sensor package/)).toBeNull();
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

  describe("groups", () => {
    const grouped = { ...HOST, group: { id: GROUP.id, name: GROUP.name } };

    it("shows each host's group in a column", async () => {
      server.use(
        ...signedIn("analyst"),
        http.get("/api/v1/hosts", () =>
          HttpResponse.json({ items: [grouped, { ...SILENT }], next_cursor: null }),
        ),
      );
      const { container } = renderApp("/hosts");
      const a = (await screen.findByRole("rowheader", { name: "lab-vm-1" })).closest("tr")!;
      expect(screen.getByRole("columnheader", { name: "Group" })).toBeInTheDocument();
      expect(within(a).getByText("web-servers")).toBeInTheDocument();
      const b = screen.getByRole("rowheader", { name: "lab-vm-2" }).closest("tr")!;
      expect(within(b).getByText("—")).toBeInTheDocument();
      expect(await axe(container)).toHaveNoViolations();
    });

    it("moves a host to a group from the row menu", async () => {
      let body: unknown = null;
      server.use(
        ...signedIn("admin"),
        groupsHandler(),
        http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
        http.put("/api/v1/hosts/:id/group", async ({ request }) => {
          body = await request.json();
          return HttpResponse.json(grouped);
        }),
      );
      renderApp("/hosts");
      await userEvent.click(
        await screen.findByLabelText("Actions for lab-vm-1", { selector: "summary" }),
      );
      await userEvent.click(screen.getByText("Move to group…"));
      const dialog = await screen.findByRole("dialog", { name: "Move lab-vm-1 to a group" });
      const move = within(dialog).getByRole("button", { name: "Move host" });
      expect(move).toBeDisabled();
      await userEvent.selectOptions(await within(dialog).findByLabelText("Group"), GROUP.id);
      expect(dialog).toHaveTextContent("web-servers: Inherits global");
      await userEvent.click(move);
      expect(await screen.findByText("Moved lab-vm-1 to web-servers.")).toBeInTheDocument();
      expect(body).toEqual({ group_id: GROUP.id });
    });

    it("takes a host out of its group and names the setting it then follows", async () => {
      let body: unknown = null;
      server.use(
        ...signedIn("admin"),
        groupsHandler(),
        http.get("/api/v1/hosts", () => HttpResponse.json({ items: [grouped], next_cursor: null })),
        http.put("/api/v1/hosts/:id/group", async ({ request }) => {
          body = await request.json();
          return HttpResponse.json(HOST);
        }),
      );
      renderApp("/hosts");
      await userEvent.click(
        await screen.findByLabelText("Actions for lab-vm-1", { selector: "summary" }),
      );
      await userEvent.click(screen.getByText("Move to group…"));
      const dialog = await screen.findByRole("dialog");
      const select = await within(dialog).findByLabelText("Group");
      expect(select).toHaveValue(GROUP.id);
      await userEvent.selectOptions(select, "");
      expect(dialog).toHaveTextContent("follows the global detection setting");
      await userEvent.click(within(dialog).getByRole("button", { name: "Move host" }));
      expect(await screen.findByText("Took lab-vm-1 out of its group.")).toBeInTheDocument();
      expect(body).toEqual({ group_id: null });
    });

    it("shows a refused move", async () => {
      server.use(
        ...signedIn("admin"),
        groupsHandler(),
        http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
        http.put("/api/v1/hosts/:id/group", () =>
          HttpResponse.json({ error: "group_not_found" }, { status: 404 }),
        ),
      );
      renderApp("/hosts");
      await userEvent.click(
        await screen.findByLabelText("Actions for lab-vm-1", { selector: "summary" }),
      );
      await userEvent.click(screen.getByText("Move to group…"));
      const dialog = await screen.findByRole("dialog");
      await userEvent.selectOptions(await within(dialog).findByLabelText("Group"), GROUP_EMPTY.id);
      await userEvent.click(within(dialog).getByRole("button", { name: "Move host" }));
      expect(await within(dialog).findByRole("alert")).toHaveTextContent(
        "the group does not exist any more",
      );
    });

    it("shows the group in the drawer, with the move action only for admins", async () => {
      const handlers = [
        groupsHandler(),
        http.get("/api/v1/hosts", () => HttpResponse.json({ items: [grouped], next_cursor: null })),
        http.get("/api/v1/hosts/:id", () => HttpResponse.json(grouped)),
        http.put("/api/v1/hosts/:id/group", () => HttpResponse.json(HOST)),
      ];
      server.use(...signedIn("analyst"), ...handlers);
      const { unmount } = renderApp("/hosts?host=" + HOST.id);
      const drawer = await screen.findByRole("dialog", { name: "lab-vm-1" });
      await within(drawer).findByText("web-servers");
      expect(
        within(drawer).queryByRole("button", { name: "Move to group…" }),
      ).not.toBeInTheDocument();
      unmount();

      server.use(...signedIn("admin"), ...handlers);
      renderApp("/hosts?host=" + HOST.id);
      const admin = await screen.findByRole("dialog", { name: "lab-vm-1" });
      await userEvent.click(await within(admin).findByRole("button", { name: "Move to group…" }));
      const move = await screen.findByRole("dialog", { name: "Move lab-vm-1 to a group" });
      await userEvent.selectOptions(await within(move).findByLabelText("Group"), "");
      await userEvent.click(within(move).getByRole("button", { name: "Move host" }));
      expect(await within(admin).findByText("Took lab-vm-1 out of its group.")).toBeInTheDocument();
    });
  });
});
