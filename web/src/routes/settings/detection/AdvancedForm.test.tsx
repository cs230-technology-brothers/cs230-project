import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../../api/queries";
import { detectionHandlers, PREVIEW_RESULT, signedIn } from "../../../test/fixtures";
import { renderApp } from "../../../test/render";
import { server } from "../../../test/server";

async function openAdvanced() {
  const summary = await screen.findByText("Advanced");
  await userEvent.click(summary);
  return screen
    .getByRole("group", { name: "Severity bands" })
    .closest(".advanced__body") as HTMLElement;
}

describe("detection settings: advanced", () => {
  it("is for admins only", async () => {
    server.use(...signedIn("analyst"), ...detectionHandlers());
    renderApp("/settings/detection");
    await screen.findByText("Only admins can change detection settings.");
    expect(screen.queryByText("Advanced")).not.toBeInTheDocument();
  });

  it("labels each field in plain words with its default and a help toggletip", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    const { container } = renderApp("/settings/detection");
    const body = await openAdvanced();

    for (const [label, value] of [
      ["Commands before alerting", "5"],
      ["Window size", "10"],
      ["Sustained-activity threshold", "-0.892"],
      ["Build-up threshold", "20.203"],
      ["Drift", "0.828"],
      ["Low severity from", "0.25"],
      ["Medium severity from", "0.5"],
      ["High severity from", "1"],
    ] as const) {
      const input = within(body).getByLabelText(label);
      expect(input).toHaveDisplayValue(
        value === "-0.892"
          ? "-0.892191"
          : value === "20.203"
            ? "20.203121"
            : value === "0.828"
              ? "0.828125"
              : value,
      );
    }
    expect(within(body).getAllByText(/^Default /)).toHaveLength(8);
    expect(within(body).getByText(/Default 5$/)).toBeInTheDocument();
    expect(
      within(body).getByText(/Fit from data: change it only if you know why/),
    ).toBeInTheDocument();
    for (const name of ["Sustained activity", "Build-up", "Redaction blocked commands"]) {
      expect(within(body).getByRole("checkbox", { name })).toBeChecked();
    }

    await userEvent.click(
      within(body).getByRole("button", { name: "About Commands before alerting" }),
    );
    expect(await screen.findByText(/needs at least this many scored commands/)).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("switches to advanced when a value is edited and resets to the preset", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    renderApp("/settings/detection");
    const body = await openAdvanced();
    expect(screen.getByRole("radio", { name: /Balanced/ })).toBeChecked();

    const n = within(body).getByLabelText("Commands before alerting");
    await userEvent.clear(n);
    await userEvent.type(n, "7");
    expect(screen.getByRole("radio", { name: /Balanced/ })).not.toBeChecked();

    await userEvent.click(within(body).getByRole("button", { name: /Reset to preset/ }));
    expect(within(body).getByLabelText("Commands before alerting")).toHaveDisplayValue("5");
    expect(screen.getByRole("radio", { name: /Balanced/ })).toBeChecked();

    await userEvent.click(screen.getByRole("radio", { name: /Conservative/ }));
    expect(within(body).getByLabelText("Commands before alerting")).toHaveDisplayValue("10");
    expect(within(body).getByText(/Default 10$/)).toBeInTheDocument();
  });

  it("flags text that is not a number without calling the server", async () => {
    let calls = 0;
    server.use(
      ...signedIn("admin"),
      ...detectionHandlers(),
      http.post("/api/v1/detection/policy/preview", () => {
        calls += 1;
        return HttpResponse.json(PREVIEW_RESULT);
      }),
    );
    renderApp("/settings/detection");
    const body = await openAdvanced();
    const h = within(body).getByLabelText("Build-up threshold");
    await userEvent.clear(h);
    await userEvent.type(h, "abc");
    await userEvent.click(within(body).getByRole("button", { name: "Check values" }));
    expect(await within(body).findByText("Enter a number.")).toBeInTheDocument();
    expect(h).toBeInvalid();
    const n = within(body).getByLabelText("Window size");
    await userEvent.clear(n);
    await userEvent.type(n, "2.5");
    expect(await within(body).findByText("Enter a whole number.")).toBeInTheDocument();
    expect(calls).toBe(0);
  });

  it("shows the server's errors next to the field and warnings as a checklist to tick", async () => {
    const bodies: unknown[] = [];
    const result = (over: Partial<S["PreviewResult"]>): S["PreviewResult"] => ({
      ...PREVIEW_RESULT,
      candidate_kind: "advanced",
      ...over,
    });
    server.use(
      ...signedIn("admin"),
      ...detectionHandlers(),
      http.post("/api/v1/detection/policy/preview", async ({ request }) => {
        const body = (await request.json()) as { values: S["PolicyValues"] };
        bodies.push(body);
        if (body.values.h <= 0) {
          return HttpResponse.json(
            result({
              valid: false,
              impact: null,
              errors: [
                {
                  field: "h",
                  code: "h_range",
                  message: "The streak level must be a number above 0 and at most 200.",
                },
              ],
            }),
          );
        }
        return HttpResponse.json(
          result({
            warnings: [
              {
                field: "n_min",
                code: "n_min_small",
                message: "One or two commands can raise an alert.",
              },
              {
                field: "switches",
                code: "detection_off",
                message: "Every trigger is off: nothing will alert.",
              },
            ],
            acknowledgements_required: [
              "detection_off",
              "n_min_small",
              "detection_off_confirmation",
            ],
          }),
        );
      }),
    );
    renderApp("/settings/detection");
    const body = await openAdvanced();

    const h = within(body).getByLabelText("Build-up threshold");
    await userEvent.clear(h);
    await userEvent.type(h, "0");
    await userEvent.click(within(body).getByRole("button", { name: "Check values" }));
    expect(
      await within(body).findByText(/streak level must be a number above 0/),
    ).toBeInTheDocument();
    expect(h).toBeInvalid();
    expect(bodies[0]).toMatchObject({ values: { h: 0, bands: [0.25, 0.5, 1] }, days: 30 });

    await userEvent.clear(h);
    await userEvent.type(h, "20");
    await userEvent.click(within(body).getByRole("button", { name: "Check values" }));
    const group = await within(body).findByRole("group", { name: /Tick each warning/ });
    const boxes = within(group).getAllByRole("checkbox");
    expect(boxes).toHaveLength(2);
    expect(boxes.every((b) => !(b as HTMLInputElement).checked)).toBe(true);
    await userEvent.click(within(group).getByRole("checkbox", { name: /One or two commands/ }));
    expect(within(group).getByRole("checkbox", { name: /One or two commands/ })).toBeChecked();

    const phrase = within(group).getByLabelText(/Type "turn off detection"/);
    await userEvent.type(phrase, "turn off detection");
    await waitFor(() => {
      expect(phrase).toHaveDisplayValue("turn off detection");
    });
    expect(await axe(body)).toHaveNoViolations();
  });
});
