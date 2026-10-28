import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../../api/queries";
import {
  ACTIVE_POLICY,
  detectionHandlers,
  POLICY_HISTORY,
  POLICY_OVERVIEW,
  PREVIEW_RESULT,
  signedIn,
} from "../../../test/fixtures";
import { renderApp } from "../../../test/render";
import { server } from "../../../test/server";

const PREVIEW = "/api/v1/detection/policy/preview";
const SAVE = "/api/v1/detection/policy";
const SENSITIVE: S["ActivePolicy"] = {
  ...ACTIVE_POLICY,
  id: 2,
  version: 2,
  name: "Sensitive",
  preset: "sensitive",
};

function recording(saveStatus = 201, saveBody: object = SENSITIVE) {
  const calls = { preview: 0, save: [] as unknown[], policy: 0, history: 0 };
  server.use(
    http.get(SAVE, () => {
      calls.policy += 1;
      return HttpResponse.json(POLICY_OVERVIEW);
    }),
    http.get(`${SAVE}/history`, () => {
      calls.history += 1;
      return HttpResponse.json(POLICY_HISTORY);
    }),
    http.post(PREVIEW, () => {
      calls.preview += 1;
      return HttpResponse.json(PREVIEW_RESULT);
    }),
    http.post(SAVE, async ({ request }) => {
      calls.save.push(await request.json());
      return HttpResponse.json(saveBody, { status: saveStatus });
    }),
  );
  return calls;
}

async function panel() {
  const heading = await screen.findByRole("heading", { name: "Save this setting" });
  return within(heading.closest("section") as HTMLElement);
}

describe("detection settings: save", () => {
  it("is for admins only", async () => {
    server.use(...signedIn("analyst"), ...detectionHandlers());
    renderApp("/settings/detection");
    await screen.findByText("Only admins can change detection settings.");
    expect(screen.queryByRole("heading", { name: "Save this setting" })).not.toBeInTheDocument();
  });

  it("needs a change and a note before it can save", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    renderApp("/settings/detection");
    const p = await panel();
    const button = p.getByRole("button", { name: "Save setting…" });
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(/Pick a preset or change a value/);

    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    expect(button).toHaveAccessibleDescription(/Write a short note/);
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "   ");
    expect(button).toBeDisabled();
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Too quiet on build hosts");
    expect(button).toBeEnabled();

    await userEvent.click(screen.getByRole("radio", { name: /Balanced/ }));
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(/already in force/);
  });

  it("previews if needed, confirms with the preview summary, saves and refreshes", async () => {
    server.use(...signedIn("admin"));
    const calls = recording();
    const { container } = renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.type(
      p.getByLabelText("Why are you changing it?"),
      "  Too quiet on build hosts ",
    );
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));

    const dialog = await screen.findByRole("dialog", { name: "Save this detection setting?" });
    expect(calls.preview).toBe(1);
    expect(dialog).toHaveTextContent("Replace Balanced v1 with Sensitive.");
    expect(dialog).toHaveTextContent(
      "With this setting, 7 of the last 30 days' 40 sessions would have alerted (today 3): +4 new, −1 fewer.",
    );
    expect(dialog).toHaveTextContent("Note: Too quiet on build hosts");
    expect(await axe(container)).toHaveNoViolations();
    const policyBefore = calls.policy;
    const historyBefore = calls.history;

    await userEvent.click(within(dialog).getByRole("button", { name: "Save and apply" }));
    expect(await screen.findByText(/Saved: Sensitive v2 is now in force/)).toBeInTheDocument();
    expect(calls.save).toEqual([
      {
        preset: "sensitive",
        note: "Too quiet on build hosts",
        acknowledged_warnings: [],
        confirmation: null,
      },
    ]);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(p.getByLabelText("Why are you changing it?")).toHaveDisplayValue("");
    await waitFor(() => {
      expect(calls.policy).toBeGreaterThan(policyBefore);
      expect(calls.history).toBeGreaterThan(historyBefore);
    });
  });

  it("reuses the preview the admin already ran and posts nothing on cancel", async () => {
    server.use(...signedIn("admin"));
    const calls = recording();
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.click(screen.getByRole("button", { name: "Preview impact" }));
    await screen.findByText(/would have alerted/);
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Because");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    const dialog = await screen.findByRole("dialog");
    expect(calls.preview).toBe(1);

    await userEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(calls.save).toEqual([]);
    expect(p.getByRole("button", { name: "Save setting…" })).toHaveFocus();
  });

  it("closes on Escape", async () => {
    server.use(...signedIn("admin"));
    recording();
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Because");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    await screen.findByRole("dialog");
    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("holds back until every warning is accepted, then sends the accepted codes", async () => {
    server.use(...signedIn("admin"));
    const calls = recording(201, {
      ...SENSITIVE,
      kind: "advanced",
      name: "Advanced",
      preset: null,
    });
    server.use(
      http.post(PREVIEW, () =>
        HttpResponse.json({
          ...PREVIEW_RESULT,
          candidate_kind: "advanced",
          warnings: [
            { field: "n_min", code: "n_min_small", message: "One or two commands can alert." },
          ],
          acknowledgements_required: ["n_min_small"],
        }),
      ),
    );
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByText("Advanced"));
    const n = screen.getByLabelText("Commands before alerting");
    await userEvent.clear(n);
    await userEvent.type(n, "2");
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Probe");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    expect(await p.findByRole("alert")).toHaveTextContent(/Accept every warning in Advanced/);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("checkbox", { name: /One or two commands/ }));
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("One or two commands can alert.");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save and apply" }));
    await screen.findByText(/Saved:/);
    expect(calls.save[0]).toMatchObject({
      values: { n_min: 2 },
      note: "Probe",
      acknowledged_warnings: ["n_min_small"],
    });
  });

  it("will not save values the preview found invalid", async () => {
    server.use(...signedIn("admin"));
    const calls = recording();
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
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Because");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    expect(await p.findByRole("alert")).toHaveTextContent(
      "Fix the marked values in Advanced first.",
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(calls.save).toEqual([]);
  });

  it("shows the server's reasons in the dialog and keeps it open", async () => {
    server.use(...signedIn("admin"));
    recording(422, {
      error: "invalid_policy",
      errors: [{ field: "h", code: "h_range", message: "The build-up level is out of range." }],
      missing_acknowledgements: [],
    });
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Because");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save and apply" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "The build-up level is out of range.",
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.queryByText(/Saved:/)).not.toBeInTheDocument();
  });

  it("reports a preview the server could not run", async () => {
    server.use(...signedIn("admin"));
    recording();
    server.use(
      http.post(PREVIEW, () => HttpResponse.json({ error: "no_calibration" }, { status: 409 })),
    );
    renderApp("/settings/detection");
    const p = await panel();
    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    await userEvent.type(p.getByLabelText("Why are you changing it?"), "Because");
    await userEvent.click(p.getByRole("button", { name: "Save setting…" }));
    expect(await p.findByRole("alert")).toHaveTextContent(/Couldn't run the preview/);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
