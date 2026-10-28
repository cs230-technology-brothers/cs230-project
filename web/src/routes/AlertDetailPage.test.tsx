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

  it("shows a band per command, with the score and its release threshold on demand", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    await timeline();
    const row1 = document.getElementById("cmd-1")!;
    const row2 = document.getElementById("cmd-2")!;
    const row3 = document.getElementById("cmd-3")!;
    expect(row1).toHaveTextContent("Unlikely");
    expect(row2).toHaveTextContent("Very likely");
    expect(row2).not.toHaveTextContent("0.9981");
    expect(row3).toHaveTextContent("Masked: nothing left to score after cleaning");
    expect(screen.queryByLabelText("Show scores")).toBeNull();
    await userEvent.click(screen.getByLabelText(/^Account menu/));
    await userEvent.click(screen.getByLabelText("Show technical details inline"));
    expect(row1).toHaveTextContent(/Unlikely.*log-odds −2\.00 · P\(AI\) 0\.12 · balanced at 0\.50/);
    expect(row2).toHaveTextContent(
      /Very likely.*log-odds 6\.20 · P\(AI\) 0\.9981 · alert at 0\.9964/,
    );
  });

  it("leads with a verdict sentence and states preliminary tuning once", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    await timeline();
    expect(document.querySelector(".verdict-line")).toHaveTextContent(
      "Very likely An AI agent very likely ran these commands.",
    );
    await waitFor(() => {
      expect(document.querySelector(".verdict-line")).toHaveTextContent(
        "1 of 2 commands look AI-written · AI-like activity flagged at command 2",
      );
    });
    expect(screen.getAllByText("Preliminary tuning")).toHaveLength(1);
    const tip = screen.getByRole("button", { name: "Preliminary tuning: what it means" });
    await userEvent.click(tip);
    expect(document.querySelector(".model-footer")).toHaveTextContent(
      "Tuned on a small test set (120 human sessions).",
    );
    expect(document.querySelector("details.trace-legend")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Technical details" }));
    const drawer = screen.getByRole("dialog", { name: "Technical details" });
    const legend = drawer.querySelector("details.trace-legend")!;
    expect(legend).not.toHaveAttribute("open");
    expect(legend).toHaveTextContent("About this chart");
    expect(legend).toHaveTextContent("alert level 1.20 (TR)");
    expect(legend).toHaveTextContent("alert level 8.00 (h)");
    expect(drawer).toHaveTextContent("AI-like from #2");
    expect(drawer).toHaveTextContent("95% upper bound, 0 of 120 held-out");
  });

  it("keeps context signals in their own block, apart from the AI score", async () => {
    server.use(...detailHandlers());
    renderApp(PATH);
    const h = await screen.findByRole("heading", { name: /Context signals/ });
    const block = h.parentElement!;
    expect(block).toHaveTextContent("not part of the AI score");
    expect(block).toHaveTextContent("Terminalnone");
  });

  it("closes as a resolution: records the review, then closes, with the CSRF token", async () => {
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
        return HttpResponse.json({ ...ALERT_DETAIL, status: "closed" });
      }),
      http.post("/api/v1/alerts/:id/verdict", async ({ request }) => {
        await record(request);
        return HttpResponse.json({
          ...ALERT_DETAIL,
          session: { ...ALERT_DETAIL.session, verdict: "human" },
        });
      }),
      http.post("/api/v1/alerts/:id/notes", async ({ request }) => {
        await record(request);
        return HttpResponse.json(ALERT_DETAIL);
      }),
    );
    renderApp(PATH);
    expect(screen.queryByText(/The verdict labels the session/)).toBeNull();
    await userEvent.click(await screen.findByText("Close as"));
    await userEvent.click(screen.getByRole("button", { name: "Human (false alarm)" }));
    expect(await screen.findByText("Alert closed as Human (false alarm).")).toBeInTheDocument();

    const box = screen.getByLabelText("Add a note");
    expect(box).toHaveAttribute("maxlength", "500");
    await userEvent.type(box, "checked parent process");
    await userEvent.click(screen.getByRole("button", { name: "Add note" }));
    expect(await screen.findByText("Note added.")).toBeInTheDocument();

    expect(calls).toEqual([
      { method: "POST", ct: "application/json", csrf: "csrf-1", body: { verdict: "human" } },
      { method: "PATCH", ct: "application/json", csrf: "csrf-1", body: { status: "closed" } },
      {
        method: "POST",
        ct: "application/json",
        csrf: "csrf-1",
        body: { note: "checked parent process" },
      },
    ]);
  });

  it("says plainly when the review stuck but closing failed", async () => {
    server.use(
      ...detailHandlers(),
      http.post("/api/v1/alerts/:id/verdict", () =>
        HttpResponse.json({
          ...ALERT_DETAIL,
          session: { ...ALERT_DETAIL.session, verdict: "agent" },
        }),
      ),
      http.patch("/api/v1/alerts/:id", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
    );
    renderApp(PATH);
    await userEvent.click(await screen.findByText("Close as"));
    await userEvent.click(screen.getByRole("button", { name: "AI agent" }));
    expect(
      await screen.findByText(
        /^Recorded "AI agent", but couldn't close the alert: .*503.*retry\.$/,
      ),
    ).toBeInTheDocument();
  });

  it("starts a review from a new alert", async () => {
    let body: unknown = null;
    server.use(
      ...detailHandlers(),
      http.patch("/api/v1/alerts/:id", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ ...ALERT_DETAIL, status: "triaged" });
      }),
    );
    renderApp(PATH);
    await userEvent.click(await screen.findByRole("button", { name: "Start review" }));
    expect(await screen.findByText("Alert moved to In review.")).toBeInTheDocument();
    expect(body).toEqual({ status: "triaged" });
  });

  const pick = async (item: string) => {
    const group = await screen.findByRole("group", { name: /^Assignee:/ });
    await userEvent.click(group.closest("details")!.querySelector("summary")!);
    await userEvent.click(await within(group).findByRole("button", { name: item }));
  };

  it("assigns to me, to someone else, and back to nobody", async () => {
    const bodies: unknown[] = [];
    server.use(
      ...detailHandlers(),
      http.put("/api/v1/alerts/:id/assignee", async ({ request }) => {
        const body = (await request.json()) as { user_id: string | null };
        bodies.push(body);
        const email = body.user_id === "u2" ? "ben@lab.example" : "ana@lab.example";
        return HttpResponse.json({
          ...ALERT_DETAIL,
          assignee: body.user_id ? { id: body.user_id, email } : null,
        });
      }),
    );
    renderApp(PATH);
    await pick("Assign to me");
    expect(await screen.findByText("Assigned to ana@lab.example.")).toBeInTheDocument();
    await pick("ben@lab.example");
    expect(await screen.findByText("Assigned to ben@lab.example.")).toBeInTheDocument();
    await pick("Unassigned");
    expect(await screen.findByText("Alert is now unassigned.")).toBeInTheDocument();
    expect(bodies).toEqual([{ user_id: "u1" }, { user_id: "u2" }, { user_id: null }]);
  });

  it("says plainly when the chosen assignee is no longer valid", async () => {
    server.use(
      ...detailHandlers(),
      http.put("/api/v1/alerts/:id/assignee", () =>
        HttpResponse.json({ error: "invalid_assignee" }, { status: 422 }),
      ),
    );
    renderApp(PATH);
    await pick("Assign to me");
    expect(await screen.findByText(/Couldn't change the assignee: .*disabled/)).toBeInTheDocument();
  });

  it("has no accessibility violations", async () => {
    server.use(...detailHandlers());
    const { container } = renderApp(PATH);
    await timeline();
    await waitFor(() => {
      expect(within(container).getAllByText("Very likely").length).toBeGreaterThan(0);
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
