import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import {
  DETAIL,
  EVENT_PAGE,
  HOST,
  SCRIPT_TEXT,
  SUMMARY,
  sessionPage,
  signedIn,
} from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

describe("sessions list", () => {
  it("lists sessions and sends the chosen filters", async () => {
    const queries: URLSearchParams[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      http.get("/api/v1/sessions", ({ request }) => {
        const q = new URL(request.url).searchParams;
        queries.push(q);
        return HttpResponse.json(sessionPage(q.get("verdict") === "human" ? [] : [SUMMARY]));
      }),
    );
    const { container } = renderApp("/sessions");
    const link = await screen.findByRole("link", { name: "lab-vm-1" });
    const row = link.closest("tr")!;
    expect(row).toHaveTextContent("uid 1000");
    expect(within(row).getByRole("button", { name: /Likely/ })).toBeInTheDocument();
    expect(within(row).getByText("Context signal")).toBeInTheDocument();
    expect(row).toHaveTextContent("2026-10-25 10:00:00 UTC");
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.selectOptions(screen.getByLabelText("Review"), "human");
    expect(await screen.findByText(/No sessions match these filters/)).toBeInTheDocument();
    expect(queries.at(-1)?.get("verdict")).toBe("human");

    await userEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(await screen.findByRole("link", { name: "lab-vm-1" })).toBeInTheDocument();
  });

  it("filters by AI likelihood band from the URL and the select", async () => {
    const bands: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [HOST], next_cursor: null })),
      http.get("/api/v1/sessions", ({ request }) => {
        bands.push(new URL(request.url).searchParams.get("band"));
        return HttpResponse.json(sessionPage([SUMMARY]));
      }),
    );
    renderApp("/sessions?band=ai_like");
    await screen.findByRole("link", { name: "lab-vm-1" });
    expect(bands[0]).toBe("ai_like");
    const select = screen.getByLabelText("AI likelihood");
    expect(select).toHaveValue("ai_like");
    await userEvent.selectOptions(select, "too_short");
    await waitFor(() => {
      expect(bands.at(-1)).toBe("too_short");
    });
    await userEvent.selectOptions(select, "");
    await waitFor(() => {
      expect(bands.at(-1)).toBeNull();
    });
  });

  it("marks root and replay hosts, and says a short ended session is too short to judge", async () => {
    const short = {
      ...SUMMARY,
      id: 7,
      host: { ...SUMMARY.host, kind: "replay" as const, name: "replay" },
      user: { name_hmac: null, uid: 0 },
      ended_at: SUMMARY.started_at,
      n_events: 1,
      score: null,
      heuristic: { ...SUMMARY.heuristic, flagged: false },
    };
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions", () => HttpResponse.json(sessionPage([short]))),
    );
    renderApp("/sessions");
    const row = (await screen.findByRole("link", { name: "replay" })).closest("tr")!;
    expect(within(row).getByText("Test")).toBeInTheDocument();
    expect(within(row).getByText("root")).toBeInTheDocument();
    expect(row).toHaveTextContent("Too short to judge");
    expect(within(row).queryByText("Context signal")).toBeNull();
  });

  it("leaves out the Alert and Review columns while nobody has data in them", async () => {
    const plain: typeof SUMMARY = { ...SUMMARY, alert: null, verdict: null };
    let rows: (typeof SUMMARY)[] = [plain];
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions", () => HttpResponse.json(sessionPage(rows))),
    );
    const first = renderApp("/sessions");
    await screen.findByRole("link", { name: "lab-vm-1" });
    expect(screen.queryByRole("columnheader", { name: "Alert" })).toBeNull();
    expect(screen.queryByRole("columnheader", { name: "Review" })).toBeNull();
    first.unmount();

    rows = [plain, { ...SUMMARY, id: 43, verdict: "agent" as const }];
    renderApp("/sessions");
    expect(await screen.findByRole("columnheader", { name: "Review" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Alert" })).toBeInTheDocument();
    expect(screen.getByText("Not reviewed", { selector: "td" })).toBeInTheDocument();
  });

  it("says it is still looking when a likelihood scan stops early", async () => {
    const cursors: (string | null)[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions", ({ request }) => {
        const c = new URL(request.url).searchParams.get("cursor");
        cursors.push(c);
        return HttpResponse.json(
          c
            ? sessionPage([SUMMARY])
            : { ...sessionPage([]), next_cursor: "c1", scan_truncated: true },
        );
      }),
    );
    renderApp("/sessions?band=ai_like");
    expect(
      await screen.findByText("No matches in the sessions searched so far."),
    ).toBeInTheDocument();
    expect(screen.getByText(/^Still looking/)).toHaveAttribute("role", "status");
    await userEvent.click(screen.getByRole("button", { name: "Load more" }));
    expect(await screen.findByRole("link", { name: "lab-vm-1" })).toBeInTheDocument();
    expect(cursors).toContain("c1");
    expect(screen.queryByText(/Still looking/)).toBeNull();
  });

  it("shows the error with a retry", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
      http.get("/api/v1/sessions", () => HttpResponse.error()),
    );
    renderApp("/sessions");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't load sessions: the server could not be reached.",
    );
  });
});

describe("session detail", () => {
  it("leads with a verdict sentence and keeps the numbers in Technical details", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions/:id", () => HttpResponse.json(DETAIL)),
      http.get("/api/v1/sessions/:id/events", () => HttpResponse.json(EVENT_PAGE)),
    );
    const { container } = renderApp("/sessions/42");
    await screen.findByText(SCRIPT_TEXT);
    expect(document.querySelector(".verdict-line")).toHaveTextContent(
      "Likely an AI agent ran these commands.",
    );
    expect(document.querySelector(".model-footer")).toHaveTextContent(
      "Detection model v2026-10-24 · Preliminary tuning",
    );
    expect(document.querySelector("details.tech")).toBeNull();
    expect(screen.queryByText(/peak 9\.10/)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Technical details" }));
    const drawer = screen.getByRole("dialog", { name: "Technical details" });
    expect(drawer).toHaveTextContent("peak 2.50 · alert ≥ 1.20");
    expect(drawer).toHaveTextContent("peak 9.10 · alert ≥ 8.00");
    expect(drawer).toHaveTextContent("Scored2 commands");
    await userEvent.click(within(drawer).getByRole("button", { name: "Close" }));
    expect(screen.getByRole("link", { name: /View alert/ })).toHaveAttribute(
      "href",
      `/alerts/${DETAIL.alert!.id}`,
    );
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says when no command was captured", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions/:id", () => HttpResponse.json(DETAIL)),
      http.get("/api/v1/sessions/:id/events", () =>
        HttpResponse.json({ ...EVENT_PAGE, items: [] }),
      ),
    );
    renderApp("/sessions/42");
    expect(await screen.findByText(/No commands recorded in this session yet/)).toBeInTheDocument();
  });

  it("rejects an address that is not a session id", async () => {
    server.use(...signedIn());
    renderApp("/sessions/abc");
    expect(await screen.findByText(/Session not found/)).toBeInTheDocument();
  });
});
