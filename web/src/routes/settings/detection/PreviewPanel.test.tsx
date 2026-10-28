import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../../api/queries";
import { detectionHandlers, IMPACT, PREVIEW_RESULT, signedIn } from "../../../test/fixtures";
import { renderApp } from "../../../test/render";
import { server } from "../../../test/server";

const PREVIEW = "/api/v1/detection/policy/preview";

function replying(impact: Partial<S["Impact"]> = {}, over: Partial<S["PreviewResult"]> = {}) {
  const bodies: unknown[] = [];
  server.use(
    http.post(PREVIEW, async ({ request }) => {
      bodies.push(await request.json());
      return HttpResponse.json({ ...PREVIEW_RESULT, ...over, impact: { ...IMPACT, ...impact } });
    }),
  );
  return bodies;
}

function paragraph(text: string) {
  return screen.getByText(
    (_, el) => el?.tagName === "P" && el.textContent.replace(/\s+/g, " ") === text,
  );
}

async function panel() {
  const heading = await screen.findByRole("heading", { name: "Preview impact" });
  return within(heading.closest("section") as HTMLElement);
}

describe("detection settings: preview impact", () => {
  it("is for admins only", async () => {
    server.use(...signedIn("analyst"), ...detectionHandlers());
    renderApp("/settings/detection");
    await screen.findByText("Only admins can change detection settings.");
    expect(screen.queryByRole("heading", { name: "Preview impact" })).not.toBeInTheDocument();
  });

  it("needs a different setting to preview and says so", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    renderApp("/settings/detection");
    const p = await panel();
    const button = p.getByRole("button", { name: "Preview impact" });
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(/Pick a preset or change a value/);

    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    expect(button).toBeEnabled();

    await userEvent.click(screen.getByRole("radio", { name: /Balanced/ }));
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(/already in force/);
  });

  it("previews the selected preset over the chosen days and explains the result in words", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    const bodies = replying({ days: 90 });
    const { container } = renderApp("/settings/detection");
    const p = await panel();

    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    expect(p.getByLabelText("Look back")).toHaveDisplayValue("30 days");
    await userEvent.selectOptions(p.getByLabelText("Look back"), "90");
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));

    expect(
      await screen.findByText(
        (_, el) =>
          el?.tagName === "P" &&
          el.textContent ===
            "7 alerts with this setting, 3 with the current one (last 90 days, 40 sessions).",
      ),
    ).toBeInTheDocument();
    expect(paragraph("4 new · 1 fewer")).toBeInTheDocument();
    expect(bodies).toEqual([{ preset: "sensitive", days: 90 }]);

    expect(
      paragraph("1 of the 5 changed sessions was marked human by analysts."),
    ).toBeInTheDocument();
    expect(
      paragraph("Median delay before an alert: 5 commands now, 4 commands with this setting."),
    ).toBeInTheDocument();
    expect(
      paragraph(
        "Compared 40 of 40 sessions active in this period. Left out: 1 session closed by analysts, 2 sessions already alerting under an earlier setting.",
      ),
    ).toBeInTheDocument();

    const table = p.getByRole("table", { name: "Alerts by severity" });
    const rows = within(table)
      .getAllByRole("row")
      .map((r) => Array.from(r.children, (c) => c.textContent));
    expect(rows).toContainEqual(["High", "1", "1"]);
    expect(rows).toContainEqual(["Medium", "1", "4"]);
    expect(rows).toContainEqual(["Low", "1", "2"]);
    expect(rows).toContainEqual(["Watch", "0", "0"]);
    expect(rows).toContainEqual(["Total", "3", "7"]);

    expect(p.getByRole("link", { name: "Session 11" })).toHaveAttribute("href", "/sessions/11");
    expect(p.getByRole("link", { name: "Session 12" })).toHaveAttribute("href", "/sessions/12");
    expect(p.getByRole("link", { name: "Session 13" })).toHaveAttribute("href", "/sessions/13");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("previews the advanced values when they were edited", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    const bodies = replying();
    renderApp("/settings/detection");
    const p = await panel();

    await userEvent.click(screen.getByText("Advanced"));
    const n = screen.getByLabelText("Commands before alerting");
    await userEvent.clear(n);
    await userEvent.type(n, "7");
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));

    await p.findByText(/with the current one/);
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toMatchObject({ values: { n_min: 7, k: 10 }, days: 30 });
  });

  it("flags a partial preview, a null delay, no changed sessions and extra examples", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    replying({
      truncated: true,
      truncated_reason: "session_cap",
      session_cap: 5000,
      added: { count: 0, example_session_ids: [] },
      removed: { count: 0, example_session_ids: [] },
      median_delay_commands: { now: 5, candidate: null },
      excluded: { closed: 0, held: 0, scoring: 0 },
    });
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Conservative/ }));
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));

    expect(await p.findByText(/only the newest 5,000 sessions were compared/)).toBeInTheDocument();
    expect(p.queryByText(/marked human/)).not.toBeInTheDocument();
    expect(p.queryByText(/Left out/)).not.toBeInTheDocument();
    expect(
      paragraph("Median delay before an alert: 5 commands now, no alerts with this setting."),
    ).toBeInTheDocument();
    expect(p.queryByRole("link")).not.toBeInTheDocument();
  });

  it("says when the time limit cut the preview short and counts examples not shown", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    replying({
      truncated: true,
      truncated_reason: "time_budget",
      added: { count: 9, example_session_ids: [11, 12] },
    });
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));

    expect(await p.findByText(/stopped at its time limit/)).toBeInTheDocument();
    expect(
      paragraph("Newly alerting: Session 11, Session 12 and 7 more sessions"),
    ).toBeInTheDocument();
  });

  it("shows impact warnings, and asks to fix invalid values instead of showing numbers", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    server.use(
      http.post(PREVIEW, () =>
        HttpResponse.json({
          ...PREVIEW_RESULT,
          impact: IMPACT,
          impact_warnings: [
            {
              field: "impact",
              code: "many_added",
              message: "The candidate would alert on more than 5% of the compared sessions.",
            },
          ],
        }),
      ),
    );
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));
    expect(await p.findByText(/more than 5% of the compared sessions/)).toBeInTheDocument();

    server.use(
      http.post(PREVIEW, () =>
        HttpResponse.json({
          ...PREVIEW_RESULT,
          valid: false,
          impact: null,
          errors: [{ field: "h", code: "h_range", message: "bad" }],
        }),
      ),
    );
    await userEvent.selectOptions(p.getByLabelText("Look back"), "7");
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));
    expect(
      await p.findByText(/Fix the marked values in Advanced to see the impact/),
    ).toBeInTheDocument();
    expect(p.queryByText(/with the current one/)).not.toBeInTheDocument();
  });

  it("drops a stale result when the days change and reports a busy server", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    replying();
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));
    await p.findByText(/with the current one/);

    server.use(
      http.post(PREVIEW, () =>
        HttpResponse.json(
          { error: "preview_busy" },
          { status: 429, headers: { "Retry-After": "5" } },
        ),
      ),
    );
    await userEvent.selectOptions(p.getByLabelText("Look back"), "7");
    expect(p.queryByText(/with the current one/)).not.toBeInTheDocument();
    await userEvent.click(p.getByRole("button", { name: "Preview impact" }));
    expect(await p.findByRole("alert")).toHaveTextContent(/Couldn't run the preview/);
  });
});
