import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import {
  GROUP,
  groupsHandler,
  HOST,
  RULE,
  RULE_EXPIRED,
  rulesHandler,
  signedIn,
} from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const RULES = "/api/v1/suppressions";

function rowOf(name: string): HTMLElement {
  return screen.getByRole("rowheader", { name: new RegExp(name) }).closest("tr")!;
}

describe("suppression rules: list", () => {
  it("states each rule in plain words, read-only for analysts", async () => {
    server.use(...signedIn("analyst"), rulesHandler());
    const { container } = renderApp("/settings/suppressions");
    await screen.findByRole("rowheader", { name: /Ansible runs/ });

    const live = rowOf("Ansible runs");
    expect(live).toHaveTextContent("Nightly config management");
    expect(live).toHaveTextContent("On host web-01 · uid 1000 · every command contains ansible");
    expect(within(live).getByText("ansible").tagName).toBe("CODE");
    expect(within(live).getByText("Don't alert")).toBeInTheDocument();
    expect(within(live).getByText(/^in 1[12] d$/)).toBeInTheDocument();
    expect(within(live).getByText("14")).toBeInTheDocument();
    expect(within(live).getByText("3 h ago")).toBeInTheDocument();
    expect(within(live).getByText("On")).toBeInTheDocument();
    expect(within(live).queryByText("Expired")).not.toBeInTheDocument();

    const old = rowOf("Old backup job");
    expect(old).toHaveClass("is-expired");
    expect(within(old).getByText("Expired")).toBeInTheDocument();
    expect(old).toHaveTextContent("In group web-servers · every command starts with rsync -a");
    expect(within(old).getByText("Lower severity one level")).toBeInTheDocument();
    expect(within(old).getByText("3 d ago")).toBeInTheDocument();
    expect(within(old).getByText("never")).toBeInTheDocument();

    expect(screen.getByText("Only admins can change suppression rules.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /New rule|Edit|Delete/ })).not.toBeInTheDocument();
    expect(within(screen.getByRole("table")).queryByRole("checkbox")).not.toBeInTheDocument();
    const sub = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(sub).getByRole("link", { name: "Suppressions" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(await axe(container)).toHaveNoViolations();
  });

  it("states an empty list and a failing load", async () => {
    server.use(...signedIn("admin"), rulesHandler([]));
    renderApp("/settings/suppressions");
    expect(await screen.findByText(/No suppression rules\. Add one/)).toBeInTheDocument();

    server.use(http.get(RULES, () => HttpResponse.json({ error: "boom" }, { status: 503 })));
    renderApp("/settings/suppressions");
    const alerts = await screen.findAllByRole("alert");
    expect(alerts.some((a) => a.textContent.includes("the server returned 503"))).toBe(true);
  });

  it("marks the rule a link points at", async () => {
    server.use(...signedIn("analyst"), rulesHandler());
    renderApp(`/settings/suppressions?rule=${RULE.id}`);
    await screen.findByRole("rowheader", { name: /Ansible runs/ });
    expect(rowOf("Ansible runs")).toHaveAttribute("aria-current", "true");
    expect(rowOf("Old backup job")).not.toHaveAttribute("aria-current");
  });

  it("lets an admin switch a rule off", async () => {
    const bodies: unknown[] = [];
    server.use(
      ...signedIn("admin"),
      rulesHandler(),
      http.patch(`${RULES}/:id`, async ({ request, params }) => {
        bodies.push({ id: params.id, body: await request.json() });
        return HttpResponse.json({ ...RULE, enabled: false });
      }),
    );
    renderApp("/settings/suppressions");
    await userEvent.click(
      await screen.findByRole("checkbox", { name: "Enabled for Ansible runs" }),
    );
    expect(await screen.findByText("Ansible runs is now off.")).toBeInTheDocument();
    expect(bodies).toEqual([{ id: RULE.id, body: { enabled: false } }]);
  });
});

describe("suppression rules: create", () => {
  async function open() {
    await userEvent.click(await screen.findByRole("button", { name: "New rule" }));
    return within(await screen.findByRole("dialog", { name: "New suppression rule" }));
  }

  it("needs a condition, a name, a reason and a usable expiry, and explains the pattern", async () => {
    server.use(...signedIn("admin"), rulesHandler([]), groupsHandler());
    renderApp("/settings/suppressions");
    const d = await open();
    const create = d.getByRole("button", { name: "Create rule" });
    expect(create).toBeDisabled();
    expect(d.getByRole("button", { name: "Preview" })).toBeDisabled();
    expect(
      d.getByText(
        /Matches only when every command in the session contains this text\. One matching command isn't enough, so an agent can't switch this on by echoing it\./,
      ),
    ).toBeInTheDocument();
    expect(
      d.getByText(/Sessions with blocked commands are never suppressed\./),
    ).toBeInTheDocument();

    await userEvent.type(d.getByLabelText("Name"), "Ansible");
    await userEvent.type(d.getByLabelText("Reason"), "Expected");
    expect(create).toBeDisabled();

    await userEvent.type(d.getByLabelText("Text"), "an");
    expect(d.getByText(/Use at least 3 characters/)).toBeInTheDocument();
    expect(create).toBeDisabled();
    await userEvent.type(d.getByLabelText("Text"), "s");
    expect(
      d.getByText(/Also pick a host, group or user ID: command text alone could match/),
    ).toBeInTheDocument();
    expect(d.getByLabelText("Text")).toHaveAttribute("aria-invalid", "true");
    expect(create).toBeDisabled();

    await userEvent.type(d.getByLabelText("User ID"), "12x");
    expect(d.getByText("Enter a whole number, 0 or more.")).toBeInTheDocument();
    expect(create).toBeDisabled();
    await userEvent.clear(d.getByLabelText("User ID"));
    await userEvent.type(d.getByLabelText("User ID"), "1000");
    expect(d.queryByText(/Also pick a host/)).not.toBeInTheDocument();
    expect(create).toBeEnabled();

    await userEvent.selectOptions(d.getByLabelText("Expires"), "date");
    expect(create).toBeDisabled();
  });

  it("previews matches with links, then creates the rule", async () => {
    let created: Record<string, unknown> | null = null;
    let previewed: unknown = null;
    server.use(
      ...signedIn("admin"),
      groupsHandler(),
      http.get(RULES, () => HttpResponse.json({ items: [] })),
      http.post(`${RULES}/preview`, async ({ request }) => {
        previewed = await request.json();
        return HttpResponse.json({
          days: 7,
          limit: 100,
          matched: 12,
          session_ids: [41, 42, 43],
          truncated: false,
        });
      }),
      http.post(RULES, async ({ request }) => {
        created = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({ ...RULE, name: "Ansible" }, { status: 201 });
      }),
    );
    renderApp("/settings/suppressions");
    const d = await open();
    await d.findByRole("option", { name: "web-servers" });
    await userEvent.selectOptions(d.getByLabelText("Host group"), GROUP.id);
    await userEvent.selectOptions(d.getByLabelText("Host"), HOST.id);
    await userEvent.type(d.getByLabelText("User ID"), "1000");
    await userEvent.selectOptions(d.getByLabelText("Commands"), "prefix");
    await userEvent.type(d.getByLabelText("Text"), "ansible");
    await userEvent.type(d.getByLabelText("Name"), "  Ansible  ");
    await userEvent.type(d.getByLabelText("Reason"), "Nightly runs");
    await userEvent.click(d.getByLabelText("Lower severity one level"));
    await userEvent.selectOptions(d.getByLabelText("Expires"), "90");

    await userEvent.click(d.getByRole("button", { name: "Preview" }));
    expect(
      await d.findByText(/Would have matched 12 sessions in the last 7 days\./),
    ).toBeInTheDocument();
    expect(previewed).toEqual({
      days: 7,
      group_id: GROUP.id,
      host_id: HOST.id,
      pattern: "ansible",
      pattern_kind: "prefix",
      uid: 1000,
    });
    expect(d.getByRole("link", { name: "Session 42" })).toHaveAttribute("href", "/sessions/42");
    expect(d.getByText(/and 9 more/)).toBeInTheDocument();

    // Changing a condition drops the stale answer.
    await userEvent.type(d.getByLabelText("Text"), "x");
    expect(d.queryByText(/Would have matched/)).not.toBeInTheDocument();

    await userEvent.click(d.getByRole("button", { name: "Create rule" }));
    expect(await screen.findByText("Created the rule Ansible.")).toBeInTheDocument();
    expect(created).toMatchObject({
      name: "Ansible",
      effect: "lower",
      reason: "Nightly runs",
      host_id: HOST.id,
      group_id: GROUP.id,
      uid: 1000,
      pattern: "ansiblex",
      pattern_kind: "prefix",
    });
    const ahead = new Date(String(created!.expires_at)).getTime() - Date.now();
    expect(ahead).toBeGreaterThan(89 * 86_400_000);
    expect(ahead).toBeLessThanOrEqual(90 * 86_400_000);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("keeps the dialog open and says why when the server refuses", async () => {
    server.use(
      ...signedIn("admin"),
      rulesHandler([]),
      groupsHandler(),
      http.post(RULES, () => HttpResponse.json({ error: "too_many_rules" }, { status: 409 })),
    );
    renderApp("/settings/suppressions");
    const d = await open();
    await userEvent.type(d.getByLabelText("User ID"), "1000");
    await userEvent.type(d.getByLabelText("Name"), "Rule");
    await userEvent.type(d.getByLabelText("Reason"), "Why");
    await userEvent.click(d.getByRole("button", { name: "Create rule" }));
    expect(await d.findByRole("alert")).toHaveTextContent(
      "the limit of 200 rules is reached (HTTP 409)",
    );
  });

  it.each([
    [429, "preview_busy", "another preview is running; try again in a few seconds (HTTP 429)"],
    [503, "preview_timeout", "the check took too long; narrow the conditions"],
    [422, "pattern_needs_scope", "command text alone could match on any host"],
  ])("says a %i preview answer in plain words", async (status, error, text) => {
    server.use(
      ...signedIn("admin"),
      rulesHandler([]),
      groupsHandler(),
      http.post(`${RULES}/preview`, () => HttpResponse.json({ error }, { status })),
    );
    renderApp("/settings/suppressions");
    const d = await open();
    await userEvent.type(d.getByLabelText("User ID"), "1000");
    await userEvent.click(d.getByRole("button", { name: "Preview" }));
    expect(await d.findByRole("alert")).toHaveTextContent(text);
  });
});

describe("suppression rules: edit and delete", () => {
  it("edits only what changed and keeps the conditions read-only", async () => {
    const bodies: unknown[] = [];
    server.use(
      ...signedIn("admin"),
      rulesHandler(),
      http.patch(`${RULES}/:id`, async ({ request }) => {
        bodies.push(await request.json());
        return HttpResponse.json(RULE);
      }),
    );
    renderApp("/settings/suppressions");
    await userEvent.click(await screen.findByRole("button", { name: "Edit Ansible runs" }));
    const d = within(await screen.findByRole("dialog", { name: "Edit Ansible runs" }));
    expect(d.getByText(/On host web-01 · uid 1000/)).toBeInTheDocument();
    expect(d.getByText(/conditions can't be changed/)).toBeInTheDocument();
    const save = d.getByRole("button", { name: "Save" });
    expect(save).toBeDisabled();

    await userEvent.click(d.getByLabelText("Lower severity one level"));
    await userEvent.selectOptions(d.getByLabelText("Expires"), "7");
    await userEvent.click(d.getByLabelText("Enabled"));
    expect(save).toBeEnabled();
    await userEvent.click(save);

    expect(await screen.findByText("Saved Ansible runs.")).toBeInTheDocument();
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toMatchObject({ effect: "lower", enabled: false });
    expect(Object.keys(bodies[0] as object).sort()).toEqual(["effect", "enabled", "expires_at"]);
  });

  it("deletes after a confirm", async () => {
    const deleted: string[] = [];
    server.use(
      ...signedIn("admin"),
      rulesHandler(),
      http.delete(`${RULES}/:id`, ({ params }) => {
        deleted.push(String(params.id));
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderApp("/settings/suppressions");
    await userEvent.click(await screen.findByRole("button", { name: "Delete Old backup job" }));
    const d = within(await screen.findByRole("dialog", { name: "Delete Old backup job?" }));
    expect(deleted).toEqual([]);
    await userEvent.click(d.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Delete Old backup job" }));
    await userEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete rule" }),
    );
    expect(await screen.findByText("Deleted the rule Old backup job.")).toBeInTheDocument();
    expect(deleted).toEqual([RULE_EXPIRED.id]);
  });
});
