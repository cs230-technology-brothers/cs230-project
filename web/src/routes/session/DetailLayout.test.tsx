import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../api/queries";
import { ALERT_DETAIL, DETAIL, EVENT_PAGE, SCRIPT_TEXT, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const ALERT_PATH = `/alerts/${ALERT_DETAIL.id}`;
const SESSION_PATH = `/sessions/${DETAIL.id}`;

function handlers(alert = ALERT_DETAIL, session = DETAIL) {
  return [
    ...signedIn(),
    http.get("/api/v1/alerts/:id", () => HttpResponse.json(alert)),
    http.get("/api/v1/sessions/:id", () => HttpResponse.json(session)),
    http.get("/api/v1/sessions/:id/events", () => HttpResponse.json(EVENT_PAGE)),
  ];
}

const cell = (n: number) => screen.findByRole("button", { name: new RegExp(`^Command ${n}:`) });

describe("session strip", () => {
  it("labels each mark with its command, class and the alert marks", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    expect(await cell(1)).toHaveAccessibleName("Command 1: human likely");
    expect(await cell(2)).toHaveAccessibleName(
      "Command 2: AI likely, AI-like activity starts here, triggered the alert",
    );
    expect(await cell(3)).toHaveAccessibleName("Command 3: not scored");
    expect(await cell(7)).toHaveAccessibleName("Command 7: AI likely, alert opened here");
  });

  it("is one tab stop that moves with the arrow keys and jumps on Enter", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const first = await cell(1);
    const tabbable = screen
      .getAllByRole("button", { name: /^Command \d/ })
      .filter((b) => b.tabIndex === 0);
    expect(tabbable).toEqual([first]);

    await userEvent.tab();
    first.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(await cell(2)).toHaveFocus();
    await userEvent.keyboard("{End}");
    expect(await cell(8)).toHaveFocus();
    await userEvent.keyboard("{Home}{ArrowRight}{Enter}");
    expect(document.getElementById("cmd-2")).toHaveFocus();
  });

  it("goes to the command on click, even when the filter hides it", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    await userEvent.click(screen.getByRole("radio", { name: "Triggered the alert" }));
    expect(document.getElementById("cmd-1")).toBeNull();
    await userEvent.click(await cell(1));
    await waitFor(() => {
      expect(document.getElementById("cmd-1")).toHaveFocus();
    });
    expect(screen.getByRole("radio", { name: "All" })).toBeChecked();
  });
});

describe("timeline filter", () => {
  it("highlights the commands that drove the alert and filters to them", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const row2 = document.getElementById("cmd-2")!;
    expect(row2).toHaveClass("is-driving");
    expect(row2).toHaveTextContent("Triggered the alert");
    expect(document.getElementById("cmd-1")).not.toHaveClass("is-driving");

    await userEvent.click(screen.getByRole("radio", { name: "Triggered the alert" }));
    expect(document.getElementById("cmd-1")).toBeNull();
    expect(document.getElementById("cmd-2")).not.toBeNull();

    await userEvent.click(screen.getByRole("radio", { name: "AI-like only" }));
    expect(document.getElementById("cmd-1")).toBeNull();
    expect(document.getElementById("cmd-2")).not.toBeNull();
    expect(document.getElementById("cmd-3")).toBeNull();

    await userEvent.click(screen.getByRole("radio", { name: "All" }));
    expect(document.getElementById("cmd-1")).not.toBeNull();
    expect(document.getElementById("cmd-3")).not.toBeNull();
  });

  it("leaves out the alert filter when nothing drove the alert", async () => {
    server.use(
      http.get("/api/v1/sessions/:id", () =>
        HttpResponse.json({ ...DETAIL, activity: { ...DETAIL.activity!, driving_seqs: [] } }),
      ),
      ...handlers(),
    );
    renderApp(SESSION_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.getByRole("radio", { name: "AI-like only" })).toBeInTheDocument();
    expect(screen.queryByRole("radio", { name: "Triggered the alert" })).toBeNull();
  });
});

describe("close and reopen", () => {
  it("offers Close as with three choices in the secondary style, not the primary one", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    const summary = await screen.findByText("Close as");
    const btn = summary.closest("summary")!;
    expect(btn).toHaveClass("btn");
    expect(btn).not.toHaveClass("btn--primary", "btn--danger");
    for (const name of [/^AI agent$/, /^Human \(false alarm\)$/, /^Both/]) {
      expect(screen.getByRole("button", { name })).toBeInTheDocument();
    }
    expect(screen.queryByRole("button", { name: "Reopen" })).toBeNull();
  });

  it("reopens a closed alert back to In review", async () => {
    let body: unknown = null;
    const closed = {
      ...ALERT_DETAIL,
      status: "closed" as const,
      closed_at: ALERT_DETAIL.opened_at,
    };
    server.use(
      ...handlers(closed),
      http.patch("/api/v1/alerts/:id", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ ...closed, status: "triaged" });
      }),
    );
    renderApp(ALERT_PATH);
    expect(screen.queryByRole("button", { name: "Start review" })).toBeNull();
    await userEvent.click(await screen.findByRole("button", { name: "Reopen" }));
    expect(await screen.findByText("Alert reopened. It is back In review.")).toBeInTheDocument();
    expect(body).toEqual({ status: "triaged" });
  });
});

describe("one layout, two routes", () => {
  it("shows the alert parts on /alerts/:id", async () => {
    server.use(...handlers());
    const { container } = renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Alert on lab-vm-1");
    expect(screen.getByRole("button", { name: "Start review" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Notes" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Activity" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Context signals/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Session strip" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /View alert/ })).toBeNull();
    expect(document.querySelector(".model-footer")).toHaveTextContent(
      "Detection model v2026-10-24 · Preliminary tuning",
    );
    expect(await axe(container)).toHaveNoViolations();
  });

  it("shows the same layout on /sessions/:id without the alert parts", async () => {
    server.use(...handlers());
    const { container } = renderApp(SESSION_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Session on lab-vm-1");
    expect(screen.getByRole("link", { name: /View alert/ })).toHaveAttribute(
      "href",
      `/alerts/${DETAIL.alert!.id}`,
    );
    expect(screen.getByRole("heading", { name: "Session strip" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Context signals/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Start review" })).toBeNull();
    expect(screen.queryByText("Close as")).toBeNull();
    expect(screen.queryByRole("heading", { name: "Notes" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Activity" })).toBeNull();
    expect(document.querySelector(".model-footer")).toHaveTextContent(
      "Detection model v2026-10-24",
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("policy in the model footer", () => {
  const BALANCED: S["PolicyRef"] = { name: "Balanced", version: 1, kind: "preset" };

  it("puts the model and policy in the summary card next to the verdict, as well as in the footer", async () => {
    server.use(...handlers({ ...ALERT_DETAIL, policy: BALANCED }));
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const line = screen.getByTestId("model-line");
    expect(line).toHaveTextContent("Model v2026-10-24 · policy Balanced v1");
    expect(line.closest(".summary-card")).not.toBeNull();
    expect(document.querySelector(".model-footer")).toHaveTextContent("policy Balanced v1");
  });
  it("appends the policy an alert fired under", async () => {
    server.use(...handlers({ ...ALERT_DETAIL, policy: BALANCED }));
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(document.querySelector(".model-footer")).toHaveTextContent(
      "Detection model v2026-10-24 · Preliminary tuning · policy Balanced v1",
    );
  });

  it("appends the policy of a session, without a version for the implicit default", async () => {
    server.use(
      ...handlers(ALERT_DETAIL, {
        ...DETAIL,
        policy: { name: "Balanced", version: null, kind: "preset" },
      }),
    );
    renderApp(SESSION_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const footer = document.querySelector(".model-footer");
    expect(footer).toHaveTextContent(/policy Balanced$/);
  });

  it("leaves the policy out when none was recorded", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(document.querySelector(".model-footer")).not.toHaveTextContent("policy");
  });
});

describe("suppression notice", () => {
  const RULE = { id: "9f5f4b7e-0000-4000-8000-000000000001", name: "Nightly backup" };

  it("says a rule lowered the severity of an alert and links to the rule", async () => {
    server.use(...handlers({ ...ALERT_DETAIL, suppressed_by: RULE }));
    const { container } = renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const link = screen.getByRole("link", { name: "Nightly backup" });
    expect(link).toHaveAttribute("href", `/settings/suppressions?rule=${RULE.id}`);
    expect(link.parentElement).toHaveTextContent("Severity lowered by rule Nightly backup.");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says no alert was raised for a session without one", async () => {
    server.use(...handlers(ALERT_DETAIL, { ...DETAIL, alert: null, suppressed_by: RULE }));
    renderApp(SESSION_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.getByRole("link", { name: "Nightly backup" }).parentElement).toHaveTextContent(
      "Suppressed by rule Nightly backup: no alert raised.",
    );
  });

  it("says a rule lowered the severity of a session that has an alert", async () => {
    server.use(...handlers(ALERT_DETAIL, { ...DETAIL, suppressed_by: RULE }));
    renderApp(SESSION_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.getByRole("link", { name: "Nightly backup" }).parentElement).toHaveTextContent(
      "Severity lowered by rule Nightly backup.",
    );
  });

  it("shows nothing when no rule applied", async () => {
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.queryByText(/by rule/)).not.toBeInTheDocument();
  });
});
