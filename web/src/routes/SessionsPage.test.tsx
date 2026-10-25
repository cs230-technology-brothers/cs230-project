import { screen, within } from "@testing-library/react";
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
    const link = await screen.findByRole("link", { name: "2026-10-25 10:00:00 UTC" });
    const row = link.closest("tr")!;
    expect(row).toHaveTextContent("lab-vm-1");
    expect(within(row).getByText("Heuristic, not model")).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();

    await userEvent.selectOptions(screen.getByLabelText("Verdict"), "human");
    expect(await screen.findByText(/No sessions match these filters/)).toBeInTheDocument();
    expect(queries.at(-1)?.get("verdict")).toBe("human");

    await userEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(
      await screen.findByRole("link", { name: "2026-10-25 10:00:00 UTC" }),
    ).toBeInTheDocument();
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
  it("shows what the model saw, the statistic against its levels and the timeline", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/sessions/:id", () => HttpResponse.json(DETAIL)),
      http.get("/api/v1/sessions/:id/events", () => HttpResponse.json(EVENT_PAGE)),
    );
    const { container } = renderApp("/sessions/42");
    await screen.findByText(SCRIPT_TEXT);
    const saw = screen.getByRole("heading", { name: "What the model saw" }).parentElement!;
    expect(saw).toHaveTextContent("2 commands from 3 lines (1 typed, 2 via sh -c)");
    expect(saw).toHaveTextContent("1 masked");
    expect(saw).toHaveTextContent("4 child execve argv, never scored");
    const stat = screen.getByRole("heading", { name: "Session statistic" }).parentElement!;
    expect(stat).toHaveTextContent("peak 2.50 · alert ≥ 1.20");
    expect(stat).toHaveTextContent("peak 9.10 · alert ≥ 8.00");
    expect(screen.getByRole("link", { name: "Open the alert" })).toHaveAttribute(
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
    expect(
      await screen.findByText("No commands in this session (typed or sh -c)."),
    ).toBeInTheDocument();
  });

  it("rejects an address that is not a session id", async () => {
    server.use(...signedIn());
    renderApp("/sessions/abc");
    expect(await screen.findByText("This is not a session address.")).toBeInTheDocument();
  });
});
