import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../../api/queries";
import {
  ACTIVE_POLICY,
  BALANCED_VALUES,
  detectionHandlers,
  POLICY_VERSION,
  signedIn,
} from "../../../test/fixtures";
import { renderApp } from "../../../test/render";
import { server } from "../../../test/server";

const HISTORY = "/api/v1/detection/policy/history";

const V2: S["PolicyVersion"] = {
  ...POLICY_VERSION,
  id: 2,
  version: 2,
  active: true,
  kind: "advanced",
  name: "Advanced",
  preset: null,
  created_by: "ops@lab.example",
  created_at: "2026-10-27T11:30:00Z",
  note: "Quieter on build hosts",
  values: { ...BALANCED_VALUES, n_min: 7, rolling: false },
};
const V1: S["PolicyVersion"] = { ...POLICY_VERSION, active: false };

function withHistory(items: S["PolicyVersion"][]) {
  server.use(http.get(HISTORY, () => HttpResponse.json({ items })));
}

async function table() {
  return within(
    await screen.findByRole("table", { name: "Saved detection settings, newest first" }),
  );
}

describe("detection settings: history and restore", () => {
  it("lists every version with who, when and why, and the values on request", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    withHistory([V2, V1]);
    const { container } = renderApp("/settings/detection");
    const t = await table();

    const rows = t.getAllByRole("row");
    expect(rows).toHaveLength(3);
    const [, first, second] = rows as [HTMLElement, HTMLElement, HTMLElement];
    expect(first).toHaveTextContent("v2");
    expect(first).toHaveTextContent("In force");
    expect(first).toHaveTextContent("Advanced");
    expect(first).toHaveTextContent("ops@lab.example");
    expect(first).toHaveTextContent("Oct 27, 11:30");
    expect(first).toHaveTextContent("Quieter on build hosts");
    expect(second).toHaveTextContent("v1");
    expect(second).toHaveTextContent("Balanced");
    expect(second).toHaveTextContent("Initial setting");

    expect(within(first).queryByRole("button", { name: /Restore/ })).not.toBeInTheDocument();
    expect(within(second).getByRole("button", { name: "Restore v1" })).toBeInTheDocument();

    const details = within(first).getByText("View values").closest("details")!;
    expect(details).not.toHaveAttribute("open");
    await userEvent.click(within(first).getByText("View values"));
    expect(details).toHaveAttribute("open");
    const values = within(details);
    expect(values.getByText("Commands before alerting").nextSibling).toHaveTextContent("7");
    expect(values.getByText("Sustained activity").nextSibling).toHaveTextContent("Off");
    expect(values.getByText("Severity bands").nextSibling).toHaveTextContent("0.25 / 0.5 / 1");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("restores a version with a note after a confirmation", async () => {
    const bodies: { id: string; body: unknown }[] = [];
    let history = 0;
    server.use(
      ...signedIn("admin"),
      http.get(HISTORY, () => {
        history += 1;
        return HttpResponse.json({ items: [V2, V1] });
      }),
      http.post("/api/v1/detection/policy/:id/restore", async ({ params, request }) => {
        bodies.push({ id: String(params["id"]), body: await request.json() });
        return HttpResponse.json({ ...ACTIVE_POLICY, id: 3, version: 3 }, { status: 201 });
      }),
      ...detectionHandlers(),
    );
    const { container } = renderApp("/settings/detection");
    const t = await table();
    await userEvent.click(t.getByRole("button", { name: "Restore v1" }));

    const dialog = await screen.findByRole("dialog", { name: "Restore v1?" });
    expect(dialog).toHaveTextContent(
      "Replace Advanced v2 with Balanced v1 for all hosts that have no group setting",
    );
    // only what differs from the version in force, as old → new
    expect(within(dialog).getByText("Commands before alerting").nextSibling).toHaveTextContent(
      `7 → ${String(BALANCED_VALUES.n_min)}`,
    );
    expect(within(dialog).getByText("Sustained activity").nextSibling).toHaveTextContent(
      "Off → On",
    );
    expect(within(dialog).queryByText("Drift")).toBeNull();
    expect(dialog).not.toHaveTextContent("nothing will alert");
    const confirm = within(dialog).getByRole("button", { name: "Restore" });
    expect(confirm).toBeDisabled();
    expect(await axe(container)).toHaveNoViolations();
    await userEvent.type(within(dialog).getByLabelText("Why are you restoring it?"), "Rollback");
    expect(confirm).toBeEnabled();
    const before = history;
    await userEvent.click(confirm);

    expect(await screen.findByText(/Restored v1: Balanced v3 is now in force/)).toBeInTheDocument();
    expect(bodies).toEqual([{ id: "1", body: { note: "Rollback" } }]);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(history).toBeGreaterThan(before);
    });
  });

  it("warns in the restore dialog when the version has every trigger off, and shows Restoring… while it saves", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const OFF: S["PolicyVersion"] = {
      ...V1,
      values: { ...BALANCED_VALUES, rolling: false, cusum: false, scrub_evasion: false },
    };
    server.use(
      ...signedIn("admin"),
      ...detectionHandlers(),
      http.post("/api/v1/detection/policy/:id/restore", async () => {
        await gate;
        return HttpResponse.json({ ...ACTIVE_POLICY, id: 3, version: 3 }, { status: 201 });
      }),
    );
    withHistory([V2, OFF]);
    renderApp("/settings/detection");
    const t = await table();
    await userEvent.click(t.getByRole("button", { name: "Restore v1" }));
    const dialog = await screen.findByRole("dialog", { name: "Restore v1?" });
    expect(within(dialog).getByRole("alert")).toHaveTextContent(
      "Every trigger is off in v1: restoring it means nothing will alert.",
    );
    await userEvent.type(within(dialog).getByLabelText("Why are you restoring it?"), "Rollback");
    await userEvent.click(within(dialog).getByRole("button", { name: "Restore" }));
    expect(await within(dialog).findByRole("button", { name: "Restoring…" })).toBeDisabled();
    release();
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
  });

  it("keeps the dialog open when the restore is refused", async () => {
    server.use(
      ...signedIn("admin"),
      ...detectionHandlers(),
      http.post("/api/v1/detection/policy/:id/restore", () =>
        HttpResponse.json({ error: "other_calibration" }, { status: 409 }),
      ),
    );
    withHistory([V2, V1]);
    renderApp("/settings/detection");
    const t = await table();
    await userEvent.click(t.getByRole("button", { name: "Restore v1" }));
    const dialog = await screen.findByRole("dialog");
    await userEvent.type(within(dialog).getByLabelText("Why are you restoring it?"), "Rollback");
    await userEvent.click(within(dialog).getByRole("button", { name: "Restore" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(/another model calibration/);
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("shows analysts the history without Restore", async () => {
    server.use(...signedIn("analyst"), ...detectionHandlers());
    withHistory([V2, V1]);
    renderApp("/settings/detection");
    const t = await table();
    expect(t.getAllByRole("row")).toHaveLength(3);
    expect(t.queryByRole("button", { name: /Restore/ })).not.toBeInTheDocument();
    expect(t.queryByRole("columnheader", { name: "Actions" })).not.toBeInTheDocument();
    expect(t.getAllByText("View values")).toHaveLength(2);
  });

  it("says when nothing has been saved", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    withHistory([]);
    renderApp("/settings/detection");
    expect(await screen.findByText("No versions saved yet.")).toBeInTheDocument();
  });

  it("says when the history cannot load", async () => {
    server.use(
      ...signedIn("admin"),
      http.get(HISTORY, () => HttpResponse.json({ error: "oops" }, { status: 500 })),
      ...detectionHandlers(),
    );
    renderApp("/settings/detection");
    expect(await screen.findByText(/Couldn't load the history/)).toBeInTheDocument();
  });
});
