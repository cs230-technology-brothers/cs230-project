import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import {
  DELIVERY,
  DELIVERY_FAILED,
  DELIVERY_TEST,
  GROUP,
  groupsHandler,
  MAIL_OFF,
  MAIL_ON,
  MAIL_RULE,
  MAIL_RULE_DIGEST,
  mailHandlers,
  signedIn,
} from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const BASE = "/api/v1/notifications";
const rowOf = (name: string) =>
  screen.getByRole("rowheader", { name: new RegExp(name) }).closest("tr")!;

describe("notifications: status", () => {
  it("tells an analyst to ask an admin when email is off, without the settings", async () => {
    server.use(...signedIn("analyst"), ...mailHandlers(MAIL_OFF));
    const { container } = renderApp("/settings/notifications");
    expect(
      await screen.findByText(
        "Email is off. Ask an admin to set up the mail server; rules start sending once it's on.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText("Technical details")).not.toBeInTheDocument();
    expect(
      within(screen.getByRole("navigation", { name: "Settings sections" })).getByRole("link", {
        name: "Notifications",
      }),
    ).toHaveAttribute("aria-current", "page");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("tells an admin what to set when email is off, and can't send a test", async () => {
    server.use(...signedIn("admin"), ...mailHandlers(MAIL_OFF));
    renderApp("/settings/notifications");
    expect(await screen.findByText(/^Email is off\. Set the SMTP variables/)).toBeInTheDocument();
    const details = screen.getByText("Technical details").closest("details")!;
    expect(details).not.toHaveAttribute("open");
    expect(within(details).getByText("ROGUE_SMTP_HOST")).toBeInTheDocument();
    expect(within(details).getByText("ROGUE_SMTP_FROM")).toBeInTheDocument();
    const test = screen.getByRole("button", { name: "Send test email" });
    expect(test).toBeDisabled();
    expect(test).toHaveAccessibleDescription("Email is off, so a test can't be sent.");
  });

  it("shows the sender, the server and the counts when it is set up", async () => {
    server.use(...signedIn("analyst"), ...mailHandlers(MAIL_ON));
    renderApp("/settings/notifications");
    const banner = (await screen.findByText(/Sending from/)).closest(".mail-status")!;
    expect(banner).toHaveTextContent("Sending from rogue@lab.example via smtp.lab.example:587.");
    expect(banner).toHaveTextContent("Last sent 10 min ago");
    expect(banner).toHaveTextContent("11 emails sent, 2 failed");
    expect(banner).toHaveTextContent("Couldn't connect to the mail server");
    expect(screen.queryByText("Technical details")).not.toBeInTheDocument();
  });
});

describe("notifications: rules and deliveries", () => {
  it("lists each rule in plain words, read-only for analysts", async () => {
    server.use(...signedIn("analyst"), ...mailHandlers());
    const { container } = renderApp("/settings/notifications");
    await screen.findByRole("rowheader", { name: /SOC on call/ });
    const soc = within(rowOf("SOC on call"));
    expect(soc.getByText(/a@lab\.example, b@lab\.example/)).toBeInTheDocument();
    expect(soc.getByText("+2")).toHaveAttribute("title", "c@lab.example, d@lab.example");
    expect(soc.getByText("Medium and above")).toBeInTheDocument();
    expect(soc.getByText("All hosts")).toBeInTheDocument();
    expect(soc.getByText("New alert, Severity increased, Alert reopened")).toBeInTheDocument();
    expect(soc.getByText("Immediately")).toBeInTheDocument();
    const digest = within(rowOf("Web digest"));
    expect(digest.getByText("High only")).toBeInTheDocument();
    expect(digest.getByText(`Group ${GROUP.name}`)).toBeInTheDocument();
    expect(digest.getByText("New alert")).toBeInTheDocument();
    expect(digest.getByText("Daily digest at 07:00 UTC")).toBeInTheDocument();
    expect(digest.getByText("Off")).toBeInTheDocument();
    expect(screen.getByText("Only admins can change email rules.")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /New rule|Send test email|Edit|Delete/ }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /^Enabled for/ })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("states an empty list", async () => {
    server.use(...signedIn("admin"), ...mailHandlers(MAIL_ON, [], []));
    renderApp("/settings/notifications");
    expect(await screen.findByText(/No email rules\. Add one/)).toBeInTheDocument();
    expect(screen.getByText("Nothing sent yet.")).toBeInTheDocument();
  });

  it("shows recent deliveries with the alert link, status, attempts and error", async () => {
    server.use(...signedIn("analyst"), ...mailHandlers());
    renderApp("/settings/notifications");
    await screen.findAllByRole("link", { name: /^Possible AI agent on / });
    const table = within(screen.getByRole("region", { name: "Recent deliveries" }));
    const rows = table.getAllByRole("row").slice(1);
    expect(rows).toHaveLength(3);
    const sent = within(rows[0]!);
    expect(sent.getByRole("link", { name: "Possible AI agent on lab-vm-1" })).toHaveAttribute(
      "href",
      `/alerts/${DELIVERY.alert_id!}`,
    );
    expect(sent.getByText("lab-vm-1")).toBeInTheDocument();
    expect(sent.getByText("High")).toBeInTheDocument();
    expect(sent.getByText("Sent")).toBeInTheDocument();
    const failed = within(rows[1]!);
    expect(failed.getByText("Failed")).toBeInTheDocument();
    expect(failed.getByText("3")).toBeInTheDocument();
    expect(failed.getByText("Couldn't connect to the mail server")).toBeInTheDocument();
    expect(within(rows[2]!).getByText("Test email")).toBeInTheDocument();
    expect(within(rows[2]!).getByText("ana@lab.example")).toBeInTheDocument();
  });

  it("loads the next page of deliveries on request", async () => {
    const seen: (string | null)[] = [];
    server.use(
      ...signedIn("analyst"),
      http.get(`${BASE}/deliveries`, ({ request }) => {
        const cursor = new URL(request.url).searchParams.get("cursor");
        seen.push(cursor);
        return cursor
          ? HttpResponse.json({ items: [DELIVERY_TEST], next_cursor: null })
          : HttpResponse.json({ items: [DELIVERY, DELIVERY_FAILED], next_cursor: "c1" });
      }),
      ...mailHandlers(),
    );
    renderApp("/settings/notifications");
    await userEvent.click(await screen.findByRole("button", { name: "Load more deliveries" }));
    expect(await screen.findByText("Test email")).toBeInTheDocument();
    expect(seen).toEqual([null, "c1"]);
    expect(screen.queryByRole("button", { name: "Load more deliveries" })).not.toBeInTheDocument();
  });

  it("lets an admin switch a rule on or off", async () => {
    const bodies: unknown[] = [];
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      http.patch(`${BASE}/rules/:id`, async ({ request, params }) => {
        bodies.push({ id: params.id, body: await request.json() });
        return HttpResponse.json({ ...MAIL_RULE_DIGEST, enabled: true });
      }),
    );
    renderApp("/settings/notifications");
    await userEvent.click(await screen.findByRole("checkbox", { name: "Enabled for Web digest" }));
    expect(await screen.findByText("Web digest is now on.")).toBeInTheDocument();
    expect(bodies).toEqual([{ id: MAIL_RULE_DIGEST.id, body: { enabled: true } }]);
  });
});

describe("notifications: create and edit", () => {
  async function open() {
    await userEvent.click(await screen.findByRole("button", { name: "New rule" }));
    return within(await screen.findByRole("dialog", { name: "New email rule" }));
  }

  it("validates recipients as chips and creates the rule", async () => {
    let body: unknown = null;
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      groupsHandler(),
      http.post(`${BASE}/rules`, async ({ request }) => {
        body = await request.json();
        return HttpResponse.json(MAIL_RULE, { status: 201 });
      }),
    );
    const { container } = renderApp("/settings/notifications");
    const d = await open();
    const create = d.getByRole("button", { name: "Create rule" });
    expect(create).toBeDisabled();
    expect(d.getByLabelText("Minimum severity")).toHaveValue("medium");
    expect(d.getByLabelText("Hosts")).toHaveValue("");
    for (const name of ["New alert", "Severity increased", "Alert reopened"]) {
      expect(d.getByRole("checkbox", { name })).toBeChecked();
    }
    expect(d.getByRole("radio", { name: "Immediately" })).toBeChecked();
    const commands = d.getByRole("checkbox", { name: /Include up to 3 redacted commands/ });
    expect(commands).not.toBeChecked();
    expect(d.getByText(/Email leaves this system/)).toBeInTheDocument();

    await userEvent.type(d.getByLabelText("Name"), "Night shift");
    const rcpt = d.getByLabelText("Recipients");
    await userEvent.type(rcpt, "not-an-address{Enter}");
    expect(d.getByText("not-an-address isn't a valid email address.")).toBeInTheDocument();
    expect(create).toBeDisabled();
    await userEvent.clear(rcpt);
    await userEvent.type(rcpt, "one@lab.example,two@lab.example{Enter}");
    expect(d.getByRole("button", { name: "Remove one@lab.example" })).toBeInTheDocument();
    expect(d.getByRole("button", { name: "Remove two@lab.example" })).toBeInTheDocument();
    await userEvent.click(d.getByRole("button", { name: "Remove two@lab.example" }));
    expect(d.queryByRole("button", { name: "Remove two@lab.example" })).not.toBeInTheDocument();
    await userEvent.type(rcpt, "Three@lab.example");
    expect(create).toBeEnabled();
    await userEvent.selectOptions(d.getByLabelText("Minimum severity"), "high");
    await userEvent.selectOptions(d.getByLabelText("Hosts"), GROUP.id);
    await userEvent.click(d.getByRole("checkbox", { name: "Alert reopened" }));
    expect(await axe(container)).toHaveNoViolations();
    await userEvent.click(create);
    expect(await screen.findByText("Created the rule Night shift.")).toBeInTheDocument();
    expect(body).toEqual({
      name: "Night shift",
      recipients: ["one@lab.example", "Three@lab.example"],
      min_severity: "high",
      group_id: GROUP.id,
      events: ["opened", "severity_raised"],
      mode: "immediate",
      digest_hour: 8,
      include_commands: false,
      enabled: true,
    });
  });

  it("allows at most 20 recipients and at least one event", async () => {
    server.use(...signedIn("admin"), ...mailHandlers(), groupsHandler());
    renderApp("/settings/notifications");
    const d = await open();
    await userEvent.type(d.getByLabelText("Name"), "Big");
    await userEvent.click(d.getByLabelText("Recipients"));
    const many = Array.from({ length: 21 }, (_, i) => `u${String(i)}@lab.example`).join(",");
    await userEvent.paste(many);
    await userEvent.keyboard("{Enter}");
    expect(d.getByText("At most 20 recipients.")).toBeInTheDocument();
    expect(d.getByRole("button", { name: "Create rule" })).toBeDisabled();
    await userEvent.clear(d.getByLabelText("Recipients"));
    await userEvent.type(d.getByLabelText("Recipients"), "ok@lab.example");
    expect(d.getByRole("button", { name: "Create rule" })).toBeEnabled();
    for (const name of ["New alert", "Severity increased", "Alert reopened"]) {
      await userEvent.click(d.getByRole("checkbox", { name }));
    }
    expect(d.getByRole("button", { name: "Create rule" })).toBeDisabled();
  });

  it("sends a daily digest at an hour and turns the commands off for it", async () => {
    let body: Record<string, unknown> = {};
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      groupsHandler(),
      http.post(`${BASE}/rules`, async ({ request }) => {
        body = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(MAIL_RULE, { status: 201 });
      }),
    );
    renderApp("/settings/notifications");
    const d = await open();
    await userEvent.type(d.getByLabelText("Name"), "Digest");
    await userEvent.type(d.getByLabelText("Recipients"), "x@lab.example");
    const commands = d.getByRole("checkbox", { name: /Include up to 3 redacted commands/ });
    await userEvent.click(commands);
    expect(commands).toBeChecked();
    await userEvent.click(d.getByRole("radio", { name: "One daily digest" }));
    expect(commands).toBeDisabled();
    await userEvent.selectOptions(d.getByLabelText("Send the digest at"), "6");
    await userEvent.click(d.getByRole("button", { name: "Create rule" }));
    await screen.findByText("Created the rule Digest.");
    expect(body).toMatchObject({ mode: "daily_digest", digest_hour: 6, include_commands: false });
  });

  it("sends include_commands only when asked", async () => {
    let body: Record<string, unknown> = {};
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      groupsHandler(),
      http.post(`${BASE}/rules`, async ({ request }) => {
        body = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(MAIL_RULE, { status: 201 });
      }),
    );
    renderApp("/settings/notifications");
    const d = await open();
    await userEvent.type(d.getByLabelText("Name"), "With commands");
    await userEvent.type(d.getByLabelText("Recipients"), "x@lab.example");
    await userEvent.click(d.getByRole("checkbox", { name: /Include up to 3 redacted commands/ }));
    await userEvent.click(d.getByRole("button", { name: "Create rule" }));
    await screen.findByText("Created the rule With commands.");
    expect(body.include_commands).toBe(true);
  });

  it("says so when the rule limit is reached", async () => {
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      groupsHandler(),
      http.post(`${BASE}/rules`, () =>
        HttpResponse.json({ error: "too_many_rules" }, { status: 409 }),
      ),
    );
    renderApp("/settings/notifications");
    const d = await open();
    await userEvent.type(d.getByLabelText("Name"), "Late");
    await userEvent.type(d.getByLabelText("Recipients"), "x@lab.example");
    await userEvent.click(d.getByRole("button", { name: "Create rule" }));
    expect(await d.findByRole("alert")).toHaveTextContent(
      "Couldn't save the rule: the limit of 100 rules is reached (HTTP 409).",
    );
  });

  it("edits a rule, widening it to all hosts", async () => {
    let call: { id: string; body: Record<string, unknown> } | null = null;
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      groupsHandler(),
      http.patch(`${BASE}/rules/:id`, async ({ request, params }) => {
        call = { id: String(params.id), body: (await request.json()) as Record<string, unknown> };
        return HttpResponse.json(MAIL_RULE_DIGEST);
      }),
    );
    renderApp("/settings/notifications");
    await userEvent.click(await screen.findByRole("button", { name: "Edit Web digest" }));
    const d = within(await screen.findByRole("dialog", { name: "Edit Web digest" }));
    const save = d.getByRole("button", { name: "Save" });
    expect(save).toBeDisabled();
    expect(d.getByLabelText("Hosts")).toHaveValue(GROUP.id);
    expect(d.getByLabelText("Send the digest at")).toHaveValue("7");
    await userEvent.selectOptions(d.getByLabelText("Hosts"), "");
    expect(save).toBeEnabled();
    await userEvent.click(save);
    expect(await screen.findByText("Saved Web digest.")).toBeInTheDocument();
    expect(call!.id).toBe(MAIL_RULE_DIGEST.id);
    expect(call!.body).toMatchObject({ group_id: null, mode: "daily_digest", digest_hour: 7 });
  });

  it("asks before deleting a rule", async () => {
    const deleted: string[] = [];
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      http.delete(`${BASE}/rules/:id`, ({ params }) => {
        deleted.push(String(params.id));
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderApp("/settings/notifications");
    await userEvent.click(await screen.findByRole("button", { name: "Delete SOC on call" }));
    const d = within(await screen.findByRole("dialog", { name: "Delete SOC on call?" }));
    expect(deleted).toEqual([]);
    await userEvent.click(d.getByRole("button", { name: "Cancel" }));
    expect(deleted).toEqual([]);
    await userEvent.click(screen.getByRole("button", { name: "Delete SOC on call" }));
    await userEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete rule" }),
    );
    expect(await screen.findByText("Deleted the rule SOC on call.")).toBeInTheDocument();
    expect(deleted).toEqual([MAIL_RULE.id]);
  });
});

describe("notifications: test email", () => {
  async function open() {
    await userEvent.click(await screen.findByRole("button", { name: "Send test email" }));
    return within(await screen.findByRole("dialog", { name: "Send test email" }));
  }

  it("offers your own address and the rule recipients, and sends to the pick", async () => {
    let body: unknown = null;
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      http.post(`${BASE}/test`, async ({ request }) => {
        body = await request.json();
        return HttpResponse.json(DELIVERY_TEST, { status: 202 });
      }),
    );
    renderApp("/settings/notifications");
    const d = await open();
    const to = d.getByLabelText("Send to");
    expect(to).toHaveValue("ana@lab.example");
    expect(
      within(to)
        .getAllByRole("option")
        .map((o) => o.textContent),
    ).toEqual([
      "ana@lab.example (you)",
      "a@lab.example",
      "b@lab.example",
      "c@lab.example",
      "d@lab.example",
      "lead@lab.example",
    ]);
    await userEvent.selectOptions(to, "lead@lab.example");
    await userEvent.click(d.getByRole("button", { name: "Send" }));
    expect(
      await screen.findByText(/Test email to lead@lab\.example is on its way/),
    ).toBeInTheDocument();
    expect(body).toEqual({ recipient: "lead@lab.example" });
  });

  it.each([
    [409, "not_configured", /Email is off, so nothing can be sent/],
    [422, "recipient_not_allowed", /That address isn't on any rule and isn't yours/],
    [429, "rate_limited", /Up to 5 can be sent per hour/],
  ])("explains a %i answer in plain words", async (status, error, text) => {
    server.use(
      ...signedIn("admin"),
      ...mailHandlers(),
      http.post(`${BASE}/test`, () => HttpResponse.json({ error }, { status })),
    );
    renderApp("/settings/notifications");
    const d = await open();
    await userEvent.click(d.getByRole("button", { name: "Send" }));
    expect(await d.findByRole("alert")).toHaveTextContent(text);
    expect(screen.getByRole("dialog", { name: "Send test email" })).toBeInTheDocument();
  });
});
