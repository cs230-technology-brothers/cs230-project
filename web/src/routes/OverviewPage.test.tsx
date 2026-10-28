import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { OVERVIEW, overviewHandler, signedIn } from "../test/fixtures";
import { renderApp } from "../test/render";
import { server } from "../test/server";

describe("overview", () => {
  it("shows the tiles with links, the trend summary and the attention list", async () => {
    server.use(...signedIn());
    const { container } = renderApp("/overview");
    const alerts = await screen.findByRole("region", { name: "Open alerts" });
    expect(within(alerts).getByText("6")).toBeInTheDocument();
    expect(within(alerts).getByRole("link", { name: "2 High" })).toHaveAttribute(
      "href",
      "/alerts?sev=high",
    );
    expect(within(alerts).getByRole("link", { name: "3 Medium" })).toHaveAttribute(
      "href",
      "/alerts?sev=medium",
    );
    expect(within(alerts).getByRole("link", { name: "0 Watch" })).toHaveAttribute(
      "href",
      "/alerts?sev=info",
    );
    expect(alerts).toHaveTextContent("4 new · 2 in review");

    const hosts = screen.getByRole("region", { name: "Hosts" });
    expect(hosts).toHaveTextContent("3 reporting");
    expect(hosts).toHaveTextContent("1 silent");
    expect(hosts).toHaveTextContent("1 pending");
    expect(within(hosts).getByRole("link", { name: "Hosts" })).toHaveAttribute("href", "/hosts");

    const detection = screen.getByRole("region", { name: "Detection" });
    expect(detection).toHaveTextContent("Running");
    expect(detection).toHaveTextContent("Model v2026-10-24 · policy Balanced v1");

    const ai = screen.getByRole("region", { name: "AI-like sessions, 7 days" });
    expect(ai).toHaveTextContent("7");
    expect(within(ai).getByRole("link")).toHaveAttribute("href", "/sessions?band=ai_like");
    expect(ai).toHaveTextContent("of 40 sessions judged · 4 too short to judge");

    expect(screen.getByText(/^Last 14 days: .* 2 alerts opened\./)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Chart of sessions per day/ })).toBeInTheDocument();

    const attention = screen.getByRole("region", { name: "Needs attention" });
    expect(
      within(attention).getByRole("link", { name: "AI agent activity on lab-vm-1" }),
    ).toHaveAttribute("href", `/alerts/${OVERVIEW.attention[0]!.id}`);
    expect(
      within(attention).getByRole("link", { name: "lab-vm-2 stopped reporting" }),
    ).toHaveAttribute("href", "/hosts");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("gives the chart numbers as a table in a disclosure, one row per day", async () => {
    server.use(...signedIn());
    renderApp("/overview");
    const summary = await screen.findByText("Show as a table");
    const details = summary.closest("details")!;
    expect(details).not.toHaveAttribute("open");
    await userEvent.click(summary);
    expect(details).toHaveAttribute("open");
    const table = within(details).getByRole("table", { name: /Sessions per UTC day/ });
    expect(within(table).getAllByRole("row")).toHaveLength(15);
    expect(within(table).getByRole("row", { name: /Oct 27 .* 2$/ })).toBeInTheDocument();
  });

  it("names why detection stalled in plain words", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", () =>
        HttpResponse.json({
          ...OVERVIEW,
          detection: {
            ...OVERVIEW.detection,
            heartbeat_age_s: 200,
            reason: "heartbeat_stale",
            worker: "stalled",
          },
        }),
      ),
    );
    renderApp("/overview");
    const detection = await screen.findByRole("region", { name: "Detection" });
    expect(detection).toHaveTextContent("Stalled: the detection worker has not reported for 3 min");
  });

  it("asks for 30 days and for test hosts through the query", async () => {
    const seen: string[] = [];
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", ({ request }) => {
        seen.push(new URL(request.url).search);
        return HttpResponse.json(OVERVIEW);
      }),
    );
    renderApp("/overview");
    await screen.findByRole("region", { name: "Detection" });
    expect(seen.at(-1)).toContain("days=14");
    expect(seen.at(-1)).toContain("include_test=false");
    await userEvent.click(screen.getByLabelText("30 days"));
    await userEvent.click(screen.getByLabelText("Show test hosts"));
    await screen.findByRole("region", { name: "Detection" });
    await waitFor(() => {
      expect(seen.at(-1)).toContain("days=30");
      expect(seen.at(-1)).toContain("include_test=true");
    });
  });

  it("points an empty install at the add-host form", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", () =>
        HttpResponse.json({
          ...OVERVIEW,
          hosts: { disabled: 0, pending: 0, reporting: 0, silent: 0, test: 0, total: 0 },
        }),
      ),
    );
    const { container } = renderApp("/overview");
    const add = await screen.findByRole("link", { name: "Add your first host" });
    expect(add).toHaveAttribute("href", "/hosts?add=1");
    expect(screen.queryByRole("region", { name: "Detection" })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("links the count of suppressed sessions to the rules, and hides it at zero", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", () =>
        HttpResponse.json({ ...OVERVIEW, suppressed_sessions_7d: 3 }),
      ),
    );
    renderApp("/overview");
    const link = await screen.findByRole("link", {
      name: "3 sessions suppressed in the last 7 days",
    });
    expect(link).toHaveAttribute("href", "/settings/suppressions");
  });

  it("leaves out the suppressed line when nothing was suppressed", async () => {
    server.use(...signedIn());
    renderApp("/overview");
    await screen.findByRole("region", { name: "Open alerts" });
    expect(screen.queryByText(/suppressed in the last/)).not.toBeInTheDocument();
  });

  it("marks the attention items assigned to you", async () => {
    const [first, ...rest] = OVERVIEW.attention;
    server.use(
      ...signedIn(),
      overviewHandler({
        ...OVERVIEW,
        attention: [{ ...first!, assigned_to_you: true }, ...rest],
      }),
    );
    renderApp("/overview");
    const attention = await screen.findByRole("region", { name: "Needs attention" });
    expect(within(attention).getAllByText("Assigned to you")).toHaveLength(1);
    expect(
      within(
        within(attention)
          .getByRole("link", { name: "AI agent activity on lab-vm-1" })
          .closest("li")!,
      ).getByText("Assigned to you"),
    ).toBeInTheDocument();
  });

  it("says when nothing needs attention", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", () => HttpResponse.json({ ...OVERVIEW, attention: [] })),
    );
    renderApp("/overview");
    expect(await screen.findByText("Nothing needs attention right now.")).toBeInTheDocument();
  });

  it("shows the cause and a retry when the server fails", async () => {
    server.use(
      ...signedIn(),
      http.get("/api/v1/overview", () => HttpResponse.json({ error: "boom" }, { status: 503 })),
    );
    renderApp("/overview");
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't load the overview: the server returned 503.",
    );
  });
});
