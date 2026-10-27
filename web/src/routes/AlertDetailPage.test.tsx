import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import {
  ALERT_DETAIL,
  DETAIL,
  EVENT_PAGE,
  REDACTED_TEXT,
  SCRIPT_TEXT,
  signedIn,
} from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

const PATH = `/alerts/${ALERT_DETAIL.id}`;

function detailHandlers() {
  return [
    ...signedIn(),
    http.get("/api/v1/alerts/:id", () => HttpResponse.json(ALERT_DETAIL)),
    http.get("/api/v1/sessions/:id", () => HttpResponse.json(DETAIL)),
    http.get("/api/v1/sessions/:id/events", () => HttpResponse.json(EVENT_PAGE)),
  ];
}

async function timeline() {
  return screen.findByText(SCRIPT_TEXT);
}

describe("alert detail", () => {
  it("renders command text as text, never as markup", async () => {
    server.use(...detailHandlers());
    const { container } = renderApp(PATH);
    await timeline();
    expect(screen.getByText(SCRIPT_TEXT)).toBeInTheDocument();
    expect(container.querySelector("script")).toBeNull();
  });

  it("styles redaction placeholders as their own tokens and keeps the literal text", async () => {
    server.use(...detailHandlers());
    const { container } = renderApp(PATH);
    await timeline();
    const token = screen.getByText("<REDACTED:bearer_token>");
    expect(token).toHaveClass("redact");
    expect(token).toHaveAttribute("title", "Redacted on the host before upload: bearer_token");
    expect(container.querySelector("#cmd-2 code")).toHaveTextContent(REDACTED_TEXT);
  });

  it("puts the release threshold beside every score and says why a line was not scored", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    await timeline();
    const row1 = document.getElementById("cmd-1")!;
    const row2 = document.getElementById("cmd-2")!;
    const row3 = document.getElementById("cmd-3")!;
    expect(row1).toHaveTextContent("Human0.12< balanced 0.50");
    expect(row2).toHaveTextContent("AI0.9981≥ alert 0.9964");
    expect(row3).toHaveTextContent("Masked: nothing left to score after cleaning");
    expect(screen.getByRole("columnheader", { name: /P\(AI\)/ })).toHaveTextContent(
      "alert ≥ 0.9964 · balanced ≥ 0.50",
    );
  });

  it("explains the trace with its provisional calibration and 95% upper bound", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    await timeline();
    const legend = document.querySelector(".trace-legend")!;
    expect(legend).toHaveTextContent("alerts at ≥ 1.20 (TR)");
    expect(legend).toHaveTextContent("alerts at ≥ 8.00 (h)");
    expect(legend).toHaveTextContent("Provisional");
    expect(legend).toHaveTextContent("95% upper bound, 0 of 120 held-out");
    expect(screen.getByRole("link", { name: "Rolling up at #2" })).toHaveAttribute(
      "href",
      "#cmd-2",
    );
  });

  it("keeps the capture heuristic in its own block", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    const h = await screen.findByRole("heading", { name: "Capture heuristic" });
    const block = h.parentElement!;
    expect(block).toHaveTextContent("Heuristic, not model");
    expect(block).toHaveTextContent("It never enters the model");
  });

  it("sends triage as JSON with the CSRF token and announces the result", async () => {
    const calls: { method: string; ct: string | null; csrf: string | null; body: unknown }[] = [];
    const record = async (request: Request) => {
      calls.push({
        method: request.method,
        ct: request.headers.get("content-type"),
        csrf: request.headers.get("x-csrf-token"),
        body: await request.json(),
      });
    };
    server.use(
      ...detailHandlers(),
      http.patch("/api/v1/alerts/:id", async ({ request }) => {
        await record(request);
        return HttpResponse.json({ ...ALERT_DETAIL, status: "triaged" });
      }),
      http.post("/api/v1/alerts/:id/verdict", async ({ request }) => {
        await record(request);
        return HttpResponse.json({
          ...ALERT_DETAIL,
          session: { ...ALERT_DETAIL.session, verdict: "agent" },
        });
      }),
      http.post("/api/v1/alerts/:id/notes", async ({ request }) => {
        await record(request);
        return HttpResponse.json(ALERT_DETAIL);
      }),
    );
    renderApp(PATH);
    await userEvent.click(await screen.findByRole("button", { name: "Mark in review" }));
    expect(await screen.findByText("Alert marked triaged.")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Mark agent" }));
    expect(await screen.findByText("Session marked agent.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Mark agent" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    const box = screen.getByLabelText("Add a note");
    expect(box).toHaveAttribute("maxlength", "500");
    await userEvent.type(box, "checked parent process");
    expect(screen.getByText("22 / 500 characters")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Add note" }));
    expect(await screen.findByText("Note added.")).toBeInTheDocument();

    expect(calls).toEqual([
      { method: "PATCH", ct: "application/json", csrf: "csrf-1", body: { status: "triaged" } },
      { method: "POST", ct: "application/json", csrf: "csrf-1", body: { verdict: "agent" } },
      {
        method: "POST",
        ct: "application/json",
        csrf: "csrf-1",
        body: { note: "checked parent process" },
      },
    ]);
  });

  it("has no accessibility violations", async () => {
    server.use(...detailHandlers());
    const { container } = renderApp(PATH);
    await timeline();
    await waitFor(() => {
      expect(within(container).getAllByText(/0.9981/).length).toBeGreaterThan(0);
    });
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says when the alert does not exist", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/alerts/:id", () =>
        HttpResponse.json({ error: "not_found" }, { status: 404 }),
      ),
    );
    renderApp(PATH);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't load the alert: it does not exist or was purged (HTTP 404).",
    );
  });
});
