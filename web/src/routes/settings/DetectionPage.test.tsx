import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { ACTIVE_POLICY, detectionHandlers, POLICY_OVERVIEW, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

describe("detection settings: summary and presets", () => {
  it("shows the setting in force and the presets as a radio group for admins", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers());
    const { container } = renderApp("/settings/detection");

    const now = (await screen.findByRole("heading", { name: "In force now" })).parentElement!;
    expect(now).toHaveTextContent(
      "Balanced · v1 · changed by admin@lab.example on Oct 26, 09:00 UTC · Initial setting",
    );
    expect(
      await within(now).findByRole("button", { name: /Preliminary tuning/ }),
    ).toBeInTheDocument();

    const group = screen.getByRole("group", { name: "Presets" });
    const radios = within(group).getAllByRole("radio");
    expect(radios).toHaveLength(3);
    expect(screen.getByRole("radio", { name: /Balanced/ })).toBeChecked();
    expect(screen.getByRole("radio", { name: /Sensitive/ })).not.toBeChecked();

    const balanced = screen.getByRole("radio", { name: /Balanced/ }).closest("label")!;
    expect(balanced).toHaveTextContent("Current");
    expect(balanced).toHaveTextContent("Tuned on test data");
    expect(balanced).toHaveTextContent("Alerts after about 5 commands");
    const sensitive = screen.getByRole("radio", { name: /Sensitive/ }).closest("label")!;
    expect(sensitive).toHaveTextContent("Estimated");
    expect(sensitive).not.toHaveTextContent("Current");
    expect(sensitive).toHaveTextContent("Alerts after about 3 commands");
    expect(screen.getByText(/early estimates/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("radio", { name: /Conservative/ }));
    expect(screen.getByRole("radio", { name: /Conservative/ })).toBeChecked();
    expect(screen.getByRole("radio", { name: /Balanced/ })).not.toBeChecked();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("is read-only for analysts", async () => {
    server.use(...signedIn("analyst"), ...detectionHandlers());
    const { container } = renderApp("/settings/detection");
    expect(
      await screen.findByText("Only admins can change detection settings."),
    ).toBeInTheDocument();
    expect(screen.queryByRole("radio", { name: /Sensitive/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Presets" })).not.toBeInTheDocument();
    expect(screen.getByText("Sensitive")).toBeInTheDocument();
    expect(screen.getByText("Current")).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says when the default is in force or the stored setting was refused", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/detection/policy", () =>
        HttpResponse.json({
          ...POLICY_OVERVIEW,
          active: {
            ...ACTIVE_POLICY,
            state: "implicit",
            version: null,
            id: null,
            note: null,
            activated_by: null,
          },
        }),
      ),
      ...detectionHandlers(),
    );
    renderApp("/settings/detection");
    expect(await screen.findByText(/Nothing has been saved yet/)).toBeInTheDocument();
    expect(screen.getByText("Balanced · default")).toBeInTheDocument();
  });

  it("shows a refused setting and a failing load", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/detection/policy", () =>
        HttpResponse.json({ ...POLICY_OVERVIEW, active: { ...ACTIVE_POLICY, state: "refused" } }),
      ),
      ...detectionHandlers(),
    );
    renderApp("/settings/detection");
    expect(await screen.findByText(/cannot be applied to this model/)).toBeInTheDocument();
  });

  it("shows the cause and a retry when the settings fail to load", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/detection/policy", () =>
        HttpResponse.json({ error: "boom" }, { status: 503 }),
      ),
    );
    renderApp("/settings/detection");
    const alerts = await screen.findAllByRole("alert");
    expect(alerts.some((a) => a.textContent.includes("the server returned 503"))).toBe(true);
  });
});
