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
  it("lists alerts with severity, a plain reason, the AI-likelihood band and a context signal", async () => {
    let query = "";
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        // The header bell asks for one row of `new`; the queue's own request is the one under test.
        if (new URL(request.url).searchParams.get("limit") !== "1")
          query = new URL(request.url).search;
        return HttpResponse.json(alertPage([ALERT], 1));
      }),
    );
    const { container } = renderApp("/alerts");
    const link = await screen.findByRole("link", { name: "lab-vm-1" });
    const row = link.closest("tr")!;
    expect(within(row).getByText("High")).toBeInTheDocument();
    expect(row).toHaveTextContent("Sustained AI-like commands");
    expect(row).not.toHaveTextContent("R peak");
    expect(within(row).getByText("Context signal")).toBeInTheDocument();
    expect(within(row).getByText("New")).toBeInTheDocument();
    // The band leads; the raw statistic is one press away, by keyboard as well as pointer.
    const band = within(row).getByRole("button", { name: /Likely/ });
    expect(band).toHaveAttribute("aria-expanded", "false");
    band.focus();
    await userEvent.keyboard("{Enter}");
    expect(band).toHaveAttribute("aria-expanded", "true");
    expect(row).toHaveTextContent("peak 2.50, alert level 1.20");
    await userEvent.keyboard("{Escape}");
    expect(band).toHaveAttribute("aria-expanded", "false");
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
        const u = new URL(request.url).searchParams;
        if (u.get("limit") !== "1") seen.push(u.getAll("status").join(","));
        return HttpResponse.json(alertPage([], 0));
      }),
    );
    renderApp("/alerts");
    await screen.findByText(/No open alerts/);
    await userEvent.click(screen.getByLabelText("Closed"));
    await screen.findByText(/No closed alerts/);
    expect(seen).toContain("closed");
  });

  it("reassures on an empty queue with how many hosts are reporting", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", () => HttpResponse.json(alertPage([], 0))),
    );
    renderApp("/alerts");
    const empty = (await screen.findByText(/No open alerts/)).closest("td")!;
    await waitFor(() => {
      expect(empty).toHaveTextContent("1 of 1 host reporting");
    });
    expect(document.title).toBe("Alerts · ROGUE");
  });

  it("shows the server's severity counts and filters through the severity query", async () => {
    const low = { ...ALERT, id: `${ALERT.id.slice(0, -1)}9`, severity: "low" as const };
    const counts = {
      severity: { high: 7, info: 0, low: 1, medium: 0 },
      status: { new: 8, triaged: 0 },
      total: 8,
    };
    const seen: string[][] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") === "1") return HttpResponse.json(alertPage([], 8));
        const sevs = u.getAll("severity");
        seen.push(sevs);
        return HttpResponse.json(alertPage(sevs.includes("low") ? [low] : [ALERT], 8, counts));
      }),
    );
    renderApp("/alerts");
    const strip = await screen.findByRole("group", { name: "Filter by severity" });
    // 7 high alerts exist although the loaded page holds one row.
    expect(within(strip).getByRole("button", { name: "7 High" })).toBeEnabled();
    expect(within(strip).getByRole("button", { name: "0 Medium" })).toBeDisabled();
    expect(seen[0]).toEqual([]);
    await userEvent.click(within(strip).getByRole("button", { name: "1 Low" }));
    await waitFor(() => {
      expect(seen.at(-1)).toEqual(["low"]);
    });
    expect(within(strip).getByRole("button", { name: "1 Low" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    // The counts stay put under a severity filter.
    expect(within(strip).getByRole("button", { name: "7 High" })).toBeEnabled();
  });

  it("opens with the severity from the link and keeps it when the status changes", async () => {
    const seen: URLSearchParams[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") !== "1") seen.push(u);
        return HttpResponse.json(alertPage([], 0));
      }),
    );
    renderApp("/alerts?sev=high");
    await screen.findByText(/No open alerts match/);
    expect(seen[0]!.getAll("severity")).toEqual(["high"]);
    await userEvent.click(screen.getByLabelText("Closed"));
    await screen.findByText(/No closed alerts match/);
    expect(seen.at(-1)!.getAll("severity")).toEqual(["high"]);
    expect(seen.at(-1)!.getAll("status")).toEqual(["closed"]);
  });

  it("searches after a pause, sending one request for what was typed", async () => {
    const queries: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") !== "1") queries.push(u.get("q"));
        return HttpResponse.json(alertPage([ALERT], 1));
      }),
    );
    renderApp("/alerts");
    await screen.findByRole("link", { name: "lab-vm-1" });
    expect(queries).toEqual([null]);
    await userEvent.type(screen.getByRole("searchbox", { name: "Search" }), "lab");
    await waitFor(() => {
      expect(queries.at(-1)).toBe("lab");
    });
    expect(queries.filter((q) => q !== null && q !== "lab")).toEqual([]);
  });

  it("keeps a filter chosen while the search is still waiting for its pause", async () => {
    const seen: URLSearchParams[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") !== "1") seen.push(u);
        return HttpResponse.json(alertPage([], 0));
      }),
    );
    renderApp("/alerts");
    await screen.findByText(/No open alerts/);
    await userEvent.type(screen.getByRole("searchbox", { name: "Search" }), "web");
    await userEvent.click(screen.getByLabelText("Closed")); // inside the 300 ms window
    await waitFor(() => {
      expect(seen.at(-1)?.get("q")).toBe("web");
    });
    expect(seen.at(-1)?.getAll("status")).toEqual(["closed"]);
  });

  it("starts from the search in the link and clears it from the empty state", async () => {
    const queries: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") !== "1") queries.push(u.get("q"));
        return HttpResponse.json(alertPage([], 0));
      }),
    );
    renderApp("/alerts?q=nope");
    expect(await screen.findByRole("searchbox", { name: "Search" })).toHaveValue("nope");
    await screen.findByText(/No open alerts match/);
    expect(queries[0]).toBe("nope");
    await userEvent.click(screen.getByRole("button", { name: "Clear search and severity" }));
    await screen.findByText(/No open alerts\./);
    expect(screen.getByRole("searchbox", { name: "Search" })).toHaveValue("");
    expect(queries.at(-1)).toBeNull();
  });

  it("shows who each alert is assigned to, and filters by it through the URL", async () => {
    const mine = { ...ALERT, assignee: { id: "u1", email: "ana@lab.example" } };
    const seen: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const u = new URL(request.url).searchParams;
        if (u.get("limit") === "1") return HttpResponse.json(alertPage([], 1));
        seen.push(u.get("assignee"));
        return HttpResponse.json(alertPage([u.get("assignee") === "none" ? ALERT : mine], 1));
      }),
    );
    renderApp("/alerts?assignee=me");
    const row = (await screen.findByRole("link", { name: "lab-vm-1" })).closest("tr")!;
    expect(row).toHaveTextContent("ana@lab.example");
    expect(seen[0]).toBe("me");
    const chips = screen.getByRole("group", { name: "Filter by assignee" });
    expect(within(chips).getByRole("button", { name: "Assigned to me" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await userEvent.click(within(chips).getByRole("button", { name: "Unassigned" }));
    await waitFor(() => {
      expect(seen.at(-1)).toBe("none");
    });
    expect(await screen.findByText("Unassigned", { selector: ".none" })).toBeInTheDocument();
    await userEvent.click(within(chips).getByRole("button", { name: "Unassigned" }));
    await waitFor(() => {
      expect(seen.at(-1)).toBeNull();
    });
  });

  it("loads the next page through the cursor", async () => {
    const second = { ...ALERT, id: `${ALERT.id.slice(0, -1)}8` };
    const cursors: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts", ({ request }) => {
        const c = new URL(request.url).searchParams.get("cursor");
        cursors.push(c);
        return HttpResponse.json(
          c ? alertPage([second], 2) : { ...alertPage([ALERT], 2), next_cursor: "c1" },
        );
      }),
    );
    renderApp("/alerts");
    await userEvent.click(await screen.findByRole("button", { name: "Load more alerts" }));
    await waitFor(() => {
      expect(screen.getAllByRole("link", { name: "lab-vm-1" })).toHaveLength(2);
    });
    expect(cursors).toContain("c1");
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
