import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { ALERT, SUMMARY, alertPage, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const idOf = (n: number) => `${ALERT.id.slice(0, -1)}${n}`;
const host = (n: number) => ({ ...SUMMARY.host, name: `lab-vm-${n}` });
const alertN = (n: number) => ({
  ...ALERT,
  id: idOf(n),
  session: { ...SUMMARY, host: host(n) },
});
const THREE = [alertN(1), alertN(2), alertN(3)];

type Call = { url: string; body: Record<string, unknown> };

function queue(onBulk?: (c: Call) => Response) {
  const calls: Call[] = [];
  server.use(
    ...signedIn(),
    http.get("/api/v1/alerts", ({ request }) => {
      if (new URL(request.url).searchParams.get("limit") === "1")
        return HttpResponse.json(alertPage([], 3));
      return HttpResponse.json(alertPage(THREE, 3));
    }),
    http.post("/api/v1/alerts/bulk", async ({ request }) => {
      const body = (await request.json()) as Record<string, unknown>;
      const call = { url: request.url, body };
      calls.push(call);
      if (onBulk) return onBulk(call);
      const ids = body["ids"] as string[];
      return HttpResponse.json({
        results: ids.map((id) => ({ id, status: "triaged", assignee: null, changed: true })),
      });
    }),
  );
  return calls;
}

const checkbox = (n: number) =>
  screen.getByRole("checkbox", { name: `Select alert on lab-vm-${n}` });
const bar = () => screen.findByRole("region", { name: "Bulk actions" });
const openMenu = async (label: string) => {
  const group = within(await bar()).getByRole("group", { name: label });
  await userEvent.click(group.closest("details")!.querySelector("summary")!);
  return group;
};

describe("bulk triage", () => {
  it("selects rows and all rows, and shows the bar only while something is selected", async () => {
    queue();
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    expect(screen.queryByRole("region", { name: "Bulk actions" })).not.toBeInTheDocument();
    await userEvent.click(checkbox(1));
    expect(await bar()).toHaveTextContent("1 selected");
    const all = screen.getByRole("checkbox", { name: "Select all listed alerts" });
    expect(all).not.toBeChecked();
    expect(all).toHaveProperty("indeterminate", true);
    await userEvent.click(all);
    expect(await bar()).toHaveTextContent("3 selected");
    expect(all).toBeChecked();
    await userEvent.click(all);
    expect(screen.queryByRole("region", { name: "Bulk actions" })).not.toBeInTheDocument();
    await userEvent.click(checkbox(2));
    await userEvent.click(within(await bar()).getByRole("button", { name: "Clear" }));
    expect(checkbox(2)).not.toBeChecked();
  });

  it("starts a review for the selected alerts and clears the selection", async () => {
    const calls = queue();
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(checkbox(1));
    await userEvent.click(checkbox(3));
    await userEvent.click(within(await bar()).getByRole("button", { name: "Start review" }));
    expect(await screen.findByText("2 alerts moved to In review.")).toBeInTheDocument();
    expect(calls).toHaveLength(1);
    expect(calls[0]!.body).toEqual({ action: "start_review", ids: [idOf(1), idOf(3)] });
    expect(screen.queryByRole("region", { name: "Bulk actions" })).not.toBeInTheDocument();
  });

  it("asks before closing, then closes with the verdict", async () => {
    const calls = queue();
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(checkbox(2));
    const menu = await openMenu("Close as");
    await userEvent.click(within(menu).getByRole("button", { name: "Human (false alarm)" }));
    const dialog = await screen.findByRole("dialog", {
      name: "Close 1 alert as Human (false alarm)?",
    });
    expect(calls).toHaveLength(0);
    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(calls).toHaveLength(0);

    const again = await openMenu("Close as");
    await userEvent.click(within(again).getByRole("button", { name: "AI agent" }));
    await userEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: "Close alerts" }),
    );
    expect(await screen.findByText("1 alert closed as AI agent.")).toBeInTheDocument();
    expect(calls.map((c) => c.body)).toEqual([
      { action: "close", ids: [idOf(2)], verdict: "agent" },
    ]);
  });

  it("assigns to me and to nobody", async () => {
    const calls = queue((c) =>
      HttpResponse.json({
        results: (c.body["ids"] as string[]).map((id) => ({
          id,
          status: "new",
          changed: true,
          assignee: c.body["user_id"] ? { id: "u1", email: "ana@lab.example" } : null,
        })),
      }),
    );
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(screen.getByRole("checkbox", { name: "Select all listed alerts" }));
    const menu = await openMenu("Assign");
    await userEvent.click(await within(menu).findByRole("button", { name: "Assign to me" }));
    expect(await screen.findByText("3 alerts assigned to ana@lab.example.")).toBeInTheDocument();
    await userEvent.click(checkbox(1));
    const again = await openMenu("Assign");
    await userEvent.click(within(again).getByRole("button", { name: "Unassigned" }));
    expect(await screen.findByText("1 alert now unassigned.")).toBeInTheDocument();
    expect(calls.map((c) => c.body)).toEqual([
      { action: "assign", ids: [idOf(1), idOf(2), idOf(3)], user_id: "u1" },
      { action: "assign", ids: [idOf(1)], user_id: null },
    ]);
  });

  it("explains a bulk_failed 409 in plain words, names the alerts and keeps the selection", async () => {
    queue(() =>
      HttpResponse.json(
        {
          error: "bulk_failed",
          failures: [
            { id: idOf(2), error: "invalid_transition" },
            { id: idOf(3), error: "not_found" },
          ],
        },
        { status: 409 },
      ),
    );
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(screen.getByRole("checkbox", { name: "Select all listed alerts" }));
    await userEvent.click(within(await bar()).getByRole("button", { name: "Start review" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Nothing was changed. 2 alerts can't take this action:");
    expect(alert).toHaveTextContent("lab-vm-2");
    expect(alert).toHaveTextContent("can't move from New to In review");
    expect(alert).toHaveTextContent("it no longer exists");
    expect(alert).not.toHaveTextContent("bulk_failed");
    expect(await bar()).toHaveTextContent("3 selected");
    await userEvent.click(within(alert).getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("says plainly when the request fails outright", async () => {
    queue(() => HttpResponse.json({ error: "boom" }, { status: 503 }));
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(checkbox(1));
    await userEvent.click(within(await bar()).getByRole("button", { name: "Start review" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Couldn't update the alerts: .*Nothing was changed\./,
    );
  });

  it("has no accessibility violations with a selection, the open menu and the dialogs", async () => {
    queue();
    const { container } = renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.click(checkbox(1));
    await openMenu("Assign");
    expect(await axe(container)).toHaveNoViolations();
    await userEvent.keyboard("?");
    const dialog = await screen.findByRole("dialog", { name: "Keyboard shortcuts" });
    expect(await axe(document.body)).toHaveNoViolations();
    await userEvent.click(within(dialog).getByRole("button", { name: "Close" }));
  });
});

describe("queue keyboard shortcuts", () => {
  const row = (n: number) => screen.getByRole("link", { name: `lab-vm-${n}` }).closest("tr")!;

  it("moves with j and k, selects with x and opens with Enter", async () => {
    queue();
    let opened: string | undefined;
    server.use(
      http.get("/api/v1/alerts/:id", ({ params }) => {
        opened = String(params["id"]);
        return HttpResponse.json({ error: "x" }, { status: 404 });
      }),
    );
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.keyboard("j");
    expect(row(1)).toHaveFocus();
    await userEvent.keyboard("j");
    expect(row(2)).toHaveFocus();
    await userEvent.keyboard("k");
    expect(row(1)).toHaveFocus();
    await userEvent.keyboard("k");
    expect(row(1)).toHaveFocus();
    await userEvent.keyboard("jx");
    expect(checkbox(2)).toBeChecked();
    expect(await bar()).toHaveTextContent("1 selected");
    await userEvent.keyboard("x");
    expect(checkbox(2)).not.toBeChecked();
    await userEvent.keyboard("{Enter}");
    await waitFor(() => {
      expect(opened).toBe(idOf(2));
    });
  });

  it("shows the shortcuts with ? and from the button, and closes with Escape", async () => {
    queue();
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    await userEvent.keyboard("?");
    const dialog = await screen.findByRole("dialog", { name: "Keyboard shortcuts" });
    expect(dialog).toHaveTextContent("Next alert");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    await userEvent.click(screen.getByRole("button", { name: /Shortcuts/ }));
    expect(await screen.findByRole("dialog", { name: "Keyboard shortcuts" })).toBeInTheDocument();
  });

  it("does nothing while typing in a field or while a dialog is open", async () => {
    queue();
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    const search = screen.getByRole("searchbox", { name: "Search" });
    await userEvent.click(search);
    await userEvent.keyboard("jx?");
    expect(search).toHaveValue("jx?");
    expect(search).toHaveFocus();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Bulk actions" })).not.toBeInTheDocument();

    await userEvent.click(checkbox(1));
    const menu = await openMenu("Close as");
    await userEvent.click(within(menu).getByRole("button", { name: "AI agent" }));
    const dialog = await screen.findByRole("dialog");
    await userEvent.keyboard("jx?");
    expect(screen.getAllByRole("dialog")).toEqual([dialog]);
    expect(checkbox(1)).toBeChecked();
    expect(checkbox(2)).not.toBeChecked();
  });
});
