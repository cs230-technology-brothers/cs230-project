import { focusManager } from "@tanstack/react-query";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { ALERT, alertPage, signedIn } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

describe("alerts queue", () => {
  it("lists alerts with severity label, evidence against its level and the separate heuristic", async () => {
    let query = "";
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        query = new URL(request.url).search;
        return HttpResponse.json(alertPage([ALERT], 1));
      }),
    );
    const { container } = renderApp("/alerts");
    const link = await screen.findByRole("link", { name: "lab-vm-1" });
    const row = link.closest("tr")!;
    expect(within(row).getByText("High")).toBeInTheDocument();
    expect(row).toHaveTextContent("R peak 2.50≥ 1.20");
    expect(within(row).getByText("Heuristic, not model")).toBeInTheDocument();
    expect(within(row).getByText("New")).toBeInTheDocument();
    expect(query).toContain("status=new");
    expect(query).toContain("status=triaged");
    await waitFor(() => {
      expect(document.title).toBe("(1) Alerts · ROGUE");
    });
    expect(await axe(container)).toHaveNoViolations();
  });

  it("filters by status through the segmented control", async () => {
    const seen: string[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        seen.push(new URL(request.url).searchParams.getAll("status").join(","));
        return HttpResponse.json(alertPage([], 0));
      }),
    );
    renderApp("/alerts");
    await screen.findByText(/No open alerts/);
    await userEvent.click(screen.getByLabelText("Closed"));
    await screen.findByText(/No closed alerts/);
    expect(seen).toContain("closed");
  });

  it("states the empty queue with the release tag", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", () => HttpResponse.json(alertPage([], 0))),
    );
    renderApp("/alerts");
    const empty = await screen.findByText(/No open alerts/);
    expect(empty).toHaveTextContent("model authorship-20261024-131347");
    expect(document.title).toBe("Alerts · ROGUE");
  });

  it("announces new alerts from a poll in a status region and updates the title", async () => {
    let n = 1;
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", () =>
        HttpResponse.json(
          alertPage(
            Array.from({ length: n }, (_, i) => ({ ...ALERT, id: `${ALERT.id.slice(0, -1)}${i}` })),
            n,
          ),
        ),
      ),
    );
    renderApp("/alerts");
    await waitFor(() => {
      expect(document.title).toBe("(1) Alerts · ROGUE");
    });
    n = 3;
    focusManager.setFocused(false);
    focusManager.setFocused(true);
    await waitFor(() => {
      expect(document.title).toBe("(3) Alerts · ROGUE");
    });
    expect(screen.getByRole("status")).toHaveTextContent(/^2 new alerts at \d\d:\d\d/);
    focusManager.setFocused(undefined);
  });

  it("shows the cause and a retry when the server fails", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
    );
    renderApp("/alerts");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Couldn't load alerts: the server returned 503.");
    expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });
});
