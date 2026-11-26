import { screen } from "@testing-library/react";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { MODEL, RELEASE, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const RELEASES = {
  items: [
    {
      active: true,
      active_calibration_hash: RELEASE.calibration!.calibration_hash,
      calibrations: [RELEASE.calibration!],
      created_at: "2026-10-24T13:13:47Z",
      scrubber_version: "scrub-3",
      sha256: "ab".repeat(32),
      tag: RELEASE.tag,
      thresholds: RELEASE.thresholds,
      unwrap_version: "unwrap-2",
    },
  ],
};

describe("model page", () => {
  it("shows the model in plain words with raw values under Technical details", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/model/releases", () => HttpResponse.json(RELEASES)),
    );
    const { container } = renderApp("/settings/model");
    const block = (await screen.findByRole("heading", { name: "Active model" })).parentElement!;
    expect(block).toHaveTextContent("v2026-10-24");
    expect(block).toHaveTextContent("Preliminary tuning");
    expect(block).toHaveTextContent("Sustained AI-like commands, or AI-like activity building up");
    expect(block).toHaveTextContent("alert ≥ 0.9964 · balanced ≥ 0.50");
    expect(block).toHaveTextContent("unwrap-2");
    expect(block).toHaveTextContent("0 of 120 human sessions · 95% upper bound 2.5%");
    expect(block.querySelector("details")).not.toHaveAttribute("open");
    expect(screen.getByText("Detection running")).toBeInTheDocument();
    expect(screen.getByText(/Last check 2 s ago · 3 commands waiting/)).toBeInTheDocument();
    expect(screen.getByText(/3 jobs queued · 1 running · 0 failed/)).toBeInTheDocument();
    expect(await screen.findByRole("rowheader", { name: "v2026-10-24" })).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says plainly when no scoring worker runs", async () => {
    server.use(
      http.get("/api/v1/model", () =>
        HttpResponse.json({
          ...MODEL,
          worker: {
            ...MODEL.worker,
            status: "none",
            workers: 0,
            heartbeat_age_s: null,
            model_loaded: false,
          },
        }),
      ),
      ...signedIn(),
      http.get("/api/v1/model/releases", () => HttpResponse.json({ items: [] })),
    );
    renderApp("/settings/model");
    expect(await screen.findByText("Detection stopped")).toBeInTheDocument();
    expect(screen.getByText(/Nothing is scoring/)).toBeInTheDocument();
    expect(screen.getByText(/No models registered yet/)).toBeInTheDocument();
  });

  it("shows the cause and a retry when the status call fails", async () => {
    server.use(
      http.get("/api/v1/model", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
      ...signedIn(),
      http.get("/api/v1/model/releases", () => HttpResponse.json(RELEASES)),
    );
    renderApp("/settings/model");
    const alerts = await screen.findAllByRole("alert");
    expect(alerts.some((a) => a.textContent.includes("the server returned 503"))).toBe(true);
  });
});
