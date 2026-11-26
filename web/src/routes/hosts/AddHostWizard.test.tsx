import { act, fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import { HOST, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const SECRET = "rge_enroll_wizard_s3cr3t";
const WAITING = {
  ...HOST,
  id: "h9",
  name: "lab-vm-9",
  state: "not_enrolled" as const,
  cause: "No sensor has enrolled yet.",
  first_seen_at: null,
  last_seen_at: null,
  host_token: { status: "none" as const },
  enrollment_token: { status: "unused" as const, expires_at: "2099-01-01T00:00:00Z" },
};
const CONNECTED = {
  ...WAITING,
  state: "healthy" as const,
  host_token: { status: "active" as const },
  enrollment_token: { status: "none" as const },
};

function setup(role: "admin" | "analyst" = "admin") {
  const polls = { n: 0, host: WAITING as typeof WAITING | typeof CONNECTED };
  server.use(
    ...signedIn(role),
    http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
    http.get("/api/v1/hosts/h9", () => {
      polls.n++;
      return HttpResponse.json(polls.host);
    }),
    http.post("/api/v1/hosts", () =>
      HttpResponse.json(
        { enrollment_token: SECRET, expires_at: "2099-01-01T00:00:00Z", host_id: "h9" },
        { status: 201 },
      ),
    ),
    http.get("/api/v1/sensor/package", () =>
      HttpResponse.json({
        checksums_file: "SHA256SUMS",
        packages: [
          {
            arch: "arm64",
            built_at: "2026-10-26T07:49:00Z",
            file: "rogue-sensor-0.3.0-linux-arm64.tar.gz",
            sha256: "ab".repeat(32),
            size: 1,
            version: "0.3.0",
          },
        ],
        server_url: "https://rogue.lab.example",
      }),
    ),
  );
  return polls;
}

/** Name the host and go to the Wait step; fake timers start there so the poll runs on them. */
async function toWaitStep() {
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: "Add host" }));
  await user.type(screen.getByLabelText("Host name"), "lab-vm-9");
  await user.click(screen.getByRole("button", { name: "Add host and issue token" }));
  await screen.findByLabelText("Enrollment token");
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"] });
  fireEvent.click(screen.getByRole("button", { name: "Next: wait for the sensor" }));
}

afterEach(() => {
  vi.useRealTimers();
  localStorage.clear();
  sessionStorage.clear();
});

describe("add-host wizard", () => {
  it("tells an analyst that only admins add hosts", async () => {
    setup("analyst");
    renderApp("/hosts?add=1");
    expect(await screen.findByText("Only admins can add hosts.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add host" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Host name")).not.toBeInTheDocument();
  });

  it("walks name, install and wait with the step marked and focus moved each time", async () => {
    setup();
    const { container } = renderApp("/hosts");
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Add host" }));
    const progress = screen.getByRole("list", { name: "Progress" });
    expect(within(progress).getByText("Name").closest("li")).toHaveAttribute(
      "aria-current",
      "step",
    );
    expect(screen.getByLabelText("Host name")).toHaveFocus();

    await user.type(screen.getByLabelText("Host name"), "lab-vm-9");
    await user.click(screen.getByRole("button", { name: "Add host and issue token" }));
    expect(
      await screen.findByRole("heading", { name: /Enrollment token for lab-vm-9/ }),
    ).toHaveFocus();
    expect(screen.getByText("Shown once.")).toBeInTheDocument();
    expect(within(progress).getByText("Install").closest("li")).toHaveAttribute(
      "aria-current",
      "step",
    );
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole("button", { name: "Next: wait for the sensor" }));
    expect(screen.getByRole("heading", { name: "Wait for the sensor" })).toHaveFocus();
    expect(screen.getByText("Waiting for the sensor to connect…")).toHaveAttribute(
      "role",
      "status",
    );
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole("button", { name: "Back to the token" }));
    expect(screen.getByLabelText("Enrollment token")).toHaveValue(SECRET);
  });

  it("polls every 3 s in a live region, shows Connected with links, then stops polling", async () => {
    const polls = setup();
    renderApp("/hosts");
    await toWaitStep();

    const live = await vi.waitFor(() => screen.getByText("Waiting for the sensor to connect…"));
    expect(live).toHaveAttribute("role", "status");
    await vi.waitFor(() => {
      expect(polls.n).toBeGreaterThanOrEqual(1);
    });

    const before = polls.n;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_100);
    });
    await vi.waitFor(() => {
      expect(polls.n).toBeGreaterThan(before);
    });
    expect(screen.getByText("Waiting for the sensor to connect…")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Troubleshooting" })).not.toBeInTheDocument();

    polls.host = CONNECTED;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3_100);
    });
    const ok = await vi.waitFor(() => screen.getByText(/✓ Connected/));
    expect(ok).toHaveAttribute("role", "status");
    expect(screen.getByRole("link", { name: "Open lab-vm-9" })).toHaveAttribute(
      "href",
      "/hosts?host=h9",
    );
    expect(screen.getByRole("link", { name: "View its sessions" })).toHaveAttribute(
      "href",
      "/sessions?host=h9",
    );

    const settled = polls.n;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(12_000);
    });
    expect(polls.n).toBe(settled);
  });

  it("offers troubleshooting after 10 minutes without a connection", async () => {
    const polls = setup();
    renderApp("/hosts");
    await toWaitStep();
    await vi.waitFor(() => {
      expect(polls.n).toBeGreaterThanOrEqual(1);
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(9 * 60_000);
    });
    expect(screen.queryByRole("group", { name: "Troubleshooting" })).not.toBeInTheDocument();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(61_000);
    });
    const help = await vi.waitFor(() => screen.getByRole("group", { name: "Troubleshooting" }));
    expect(help).toHaveTextContent("Re-enroll");
    expect(help).toHaveTextContent("sudo rogue-sensor status");
    // announced politely: the group appears inside a live region that was already on the page
    expect(help.closest("[aria-live='polite']")).not.toBeNull();
  });

  it("never stores the token", async () => {
    setup();
    const set = vi.spyOn(Storage.prototype, "setItem");
    renderApp("/hosts");
    await toWaitStep();
    await vi.waitFor(() => {
      expect(screen.getByText("Waiting for the sensor to connect…")).toBeInTheDocument();
    });
    const written = set.mock.calls.map((c) => c.join("="));
    expect(written.join("\n")).not.toContain(SECRET);
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain(SECRET);
    set.mockRestore();
  });
});
