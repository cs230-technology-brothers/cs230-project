import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import type { S } from "../../api/queries";
import {
  ACTIVE_POLICY,
  detectionHandlers,
  GROUP,
  GROUP_EMPTY,
  groupsHandler,
  POLICY_HISTORY,
  POLICY_OVERVIEW,
  PREVIEW_RESULT,
  signedIn,
} from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const POLICY = "/api/v1/detection/policy";
const REF = { id: GROUP.id, name: GROUP.name };
const OVERRIDE: S["ActivePolicy"] = {
  ...ACTIVE_POLICY,
  id: 7,
  name: "Conservative",
  preset: "conservative",
  scope: "group",
  group_id: GROUP_EMPTY.id,
  version: 2,
};

const inheriting: S["PolicyOverview"] = { ...POLICY_OVERVIEW, group: REF, inherited: true };
const overriding: S["PolicyOverview"] = {
  ...POLICY_OVERVIEW,
  active: OVERRIDE,
  group: { id: GROUP_EMPTY.id, name: GROUP_EMPTY.name },
  inherited: false,
};

/** Answers the policy by `group_id`, and records every request that carries one. */
function scoped() {
  const seen = { policy: [] as (string | null)[], history: [] as (string | null)[] };
  server.use(
    groupsHandler(),
    http.get(POLICY, ({ request }) => {
      const id = new URL(request.url).searchParams.get("group_id");
      seen.policy.push(id);
      if (id === GROUP.id) return HttpResponse.json(inheriting);
      if (id === GROUP_EMPTY.id) return HttpResponse.json(overriding);
      return HttpResponse.json(POLICY_OVERVIEW);
    }),
    http.get(`${POLICY}/history`, ({ request }) => {
      seen.history.push(new URL(request.url).searchParams.get("group_id"));
      return HttpResponse.json(POLICY_HISTORY);
    }),
  );
  return seen;
}

describe("detection settings: scope", () => {
  it("offers All hosts and each group, and mentions groups that have their own setting", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers(), groupsHandler());
    const { container } = renderApp("/settings/detection");
    const select = await screen.findByRole("combobox", { name: "Applies to" });
    const options = within(select).getAllByRole("option");
    expect(options).toHaveLength(3);
    expect(options[0]).toHaveTextContent("All hosts (default)");
    expect(options[1]).toHaveTextContent("web-servers");
    expect(options[2]).toHaveTextContent("scratch");
    expect(
      await screen.findByText(
        (_, el) =>
          el?.tagName === "P" &&
          el.textContent.replace(/\s+/g, " ") ===
            "1 group (scratch) has its own setting and isn't affected.",
      ),
    ).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("shows an inheriting group with a Create override action and no form", async () => {
    server.use(...signedIn("admin"));
    const seen = scoped();
    renderApp("/settings/detection");
    await userEvent.selectOptions(
      await screen.findByRole("combobox", { name: "Applies to" }),
      GROUP.id,
    );
    expect(await screen.findByText("Inherits global (Balanced v1)")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create override" })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Presets" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Save this setting" })).not.toBeInTheDocument();
    await waitFor(() => {
      expect(seen.policy).toContain(GROUP.id);
      expect(seen.history).toContain(GROUP.id);
    });
  });

  it("creates an override: preview and save carry the group id", async () => {
    server.use(...signedIn("admin"));
    scoped();
    const bodies = { preview: [] as unknown[], save: [] as unknown[] };
    server.use(
      http.post(`${POLICY}/preview`, async ({ request }) => {
        bodies.preview.push(await request.json());
        return HttpResponse.json(PREVIEW_RESULT);
      }),
      http.post(POLICY, async ({ request }) => {
        bodies.save.push(await request.json());
        return HttpResponse.json(
          { ...OVERRIDE, name: "Sensitive", preset: "sensitive" },
          { status: 201 },
        );
      }),
    );
    renderApp(`/settings/detection?group=${GROUP.id}`);
    await userEvent.click(await screen.findByRole("button", { name: "Create override" }));
    expect(screen.getByRole("group", { name: "Presets" })).toBeInTheDocument();
    expect(
      screen.getByText("Only sessions on hosts in web-servers are compared."),
    ).toBeInTheDocument();

    await userEvent.click(screen.getByRole("radio", { name: /Sensitive/ }));
    const heading = await screen.findByRole("heading", { name: "Save this setting" });
    const panel = within(heading.closest("section")!);
    await userEvent.type(panel.getByLabelText("Why are you changing it?"), "Web tier is noisy");
    await userEvent.click(panel.getByRole("button", { name: "Save setting…" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Give web-servers its own setting");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save and apply" }));

    expect(await screen.findByText(/is now in force for web-servers/)).toBeInTheDocument();
    expect(bodies.save).toEqual([
      expect.objectContaining({
        preset: "sensitive",
        group_id: GROUP.id,
        note: "Web tier is noisy",
      }),
    ]);
    expect(bodies.preview.length).toBeGreaterThan(0);
    for (const b of bodies.preview) expect(b).toMatchObject({ group_id: GROUP.id });
  });

  it("shows an override with Remove override, which needs a note and goes back to global", async () => {
    server.use(...signedIn("admin"));
    scoped();
    const removed: unknown[] = [];
    server.use(
      http.post(`${POLICY}/inherit`, async ({ request }) => {
        removed.push(await request.json());
        return HttpResponse.json(ACTIVE_POLICY);
      }),
    );
    renderApp(`/settings/detection?group=${GROUP_EMPTY.id}`);
    expect(
      await screen.findByRole("button", { name: "Remove override (back to global)" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Create override" })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Save this setting" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Remove override (back to global)" }));
    const dialog = await screen.findByRole("dialog");
    const confirm = within(dialog).getByRole("button", { name: "Remove override" });
    expect(confirm).toBeDisabled();
    await userEvent.type(
      within(dialog).getByLabelText("Why are you removing it?"),
      "Back to default",
    );
    await userEvent.click(confirm);

    expect(
      await screen.findByText("scratch now follows the global setting, Balanced v1."),
    ).toBeInTheDocument();
    expect(removed).toEqual([{ group_id: GROUP_EMPTY.id, note: "Back to default" }]);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("is read-only for analysts in a group scope", async () => {
    server.use(...signedIn("analyst"));
    scoped();
    renderApp(`/settings/detection?group=${GROUP.id}`);
    expect(await screen.findByText("Inherits global (Balanced v1)")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Create override" })).not.toBeInTheDocument();
  });

  it("falls back to global when the linked group is gone", async () => {
    server.use(...signedIn("admin"), ...detectionHandlers(), groupsHandler());
    renderApp("/settings/detection?group=gone");
    const select = await screen.findByRole("combobox", { name: "Applies to" });
    await waitFor(() => {
      expect(select).toHaveValue("");
    });
    expect(await screen.findByRole("heading", { name: "In force now" })).toBeInTheDocument();
  });
});
