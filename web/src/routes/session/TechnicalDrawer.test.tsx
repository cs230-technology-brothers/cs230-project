import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { afterEach, describe, expect, it } from "vitest";
import type { S } from "../../api/queries";
import { TECH_KEY } from "../../prefs/technical";
import { ALERT_DETAIL, DETAIL, EVENT_PAGE, SCRIPT_TEXT, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const ALERT_PATH = `/alerts/${ALERT_DETAIL.id}`;

function handlers(alert: S["AlertDetail"] = ALERT_DETAIL, session: S["SessionDetail"] = DETAIL) {
  return [
    ...signedIn(),
    http.get("/api/v1/alerts/:id", () => HttpResponse.json(alert)),
    http.get("/api/v1/sessions/:id", () => HttpResponse.json(session)),
    http.get("/api/v1/sessions/:id/events", () => HttpResponse.json(EVENT_PAGE)),
  ];
}

async function open(
  user: ReturnType<typeof userEvent.setup>,
  alert: S["AlertDetail"] = ALERT_DETAIL,
  session: S["SessionDetail"] = DETAIL,
  path = ALERT_PATH,
) {
  server.use(...handlers(alert, session));
  const view = renderApp(path);
  await screen.findByText(SCRIPT_TEXT);
  const opener = await screen.findByRole("button", { name: "Technical details" });
  await user.click(opener);
  return { ...view, opener, drawer: screen.getByRole("dialog", { name: "Technical details" }) };
}

afterEach(() => {
  localStorage.clear();
});

describe("Technical details drawer", () => {
  it("opens as a labelled dialog with grouped sections and no axe violations", async () => {
    const user = userEvent.setup();
    const { drawer } = await open(user);
    expect(drawer).toHaveAttribute("aria-modal", "true");
    expect(drawer).toHaveFocus();
    const heads = within(drawer)
      .getAllByRole("heading", { level: 3 })
      .map((h) => h.textContent);
    expect(heads).toEqual([
      "Detection",
      "Calibration",
      "Policy",
      "Model",
      "Capture",
      "Identifiers",
      "Raw snapshot",
    ]);
    expect(drawer).toHaveTextContent("peak 2.50 · alert ≥ 1.20");
    expect(drawer).toHaveTextContent("Margin1.30");
    expect(drawer).toHaveTextContent("AI-like from #2 (R)");
    expect(drawer.querySelector("svg.trace-chart")).not.toBeNull();
    expect(drawer).toHaveTextContent("n_min5");
    expect(drawer).toHaveTextContent("κ0.5");
    expect(drawer).toHaveTextContent("A_ref4");
    expect(drawer).toHaveTextContent("Calibration hashc0ffee1234567890");
    expect(drawer).toHaveTextContent("Unwrap versionunwrap-2");
    expect(drawer).toHaveTextContent("Scrubber versionscrub-3");
    expect(drawer).toHaveTextContent("Command thresholdsalert ≥ 0.9964 · balanced ≥ 0.5");
    expect(await axe(document.body)).toHaveNoViolations();
  });

  it("says when no policy was recorded", async () => {
    const user = userEvent.setup();
    const { drawer } = await open(user);
    expect(drawer).toHaveTextContent("No policy was recorded for this score.");
  });

  it("names the policy an alert fired under, with its kind and hash", async () => {
    const user = userEvent.setup();
    const alert: S["AlertDetail"] = {
      ...ALERT_DETAIL,
      policy: { name: "Balanced", version: 1, kind: "preset" },
      snapshot: { ...ALERT_DETAIL.snapshot, policy_hash: "ab12cd34ef56ab12cd34ef56" },
    };
    const { drawer } = await open(user, alert);
    const group = within(drawer).getByRole("heading", { name: "Policy" }).parentElement!;
    expect(group).toHaveTextContent("NameBalanced");
    expect(group).toHaveTextContent("Versionv1");
    expect(group).toHaveTextContent("KindPreset");
    expect(group).toHaveTextContent("Hashab12cd34ef56ab12cd34ef56");
  });

  it("shows an advanced policy on a session, and the default when none was saved", async () => {
    const user = userEvent.setup();
    const session: S["SessionDetail"] = {
      ...DETAIL,
      policy: { name: "Advanced", version: null, kind: "advanced" },
    };
    const { drawer } = await open(user, ALERT_DETAIL, session, `/sessions/${DETAIL.id}`);
    const group = within(drawer).getByRole("heading", { name: "Policy" }).parentElement!;
    expect(group).toHaveTextContent("NameAdvanced");
    expect(group).toHaveTextContent("Versiondefault (none saved)");
    expect(group).toHaveTextContent("KindAdvanced");
    expect(group).toHaveTextContent("Hash—");
  });

  it("keeps the raw numbers out of the page until opened", async () => {
    const user = userEvent.setup();
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(screen.queryByText(/peak 9\.10/)).toBeNull();
    expect(screen.queryByText(/Calibration hash/)).toBeNull();
    expect(screen.queryByLabelText("Show trace")).toBeNull();
    await user.click(screen.getByRole("button", { name: "Technical details" }));
    expect(screen.getByText(/peak 9\.10/)).toBeInTheDocument();
  });

  it("renders the raw snapshot as text, scrollable and focusable", async () => {
    const user = userEvent.setup();
    const { drawer } = await open(user);
    const raw = within(drawer).getByRole("region", { name: "Raw snapshot" });
    expect(raw).toHaveAttribute("tabindex", "0");
    expect(raw.querySelector("pre")).toHaveTextContent('"rolling_max": 2.5');
    expect(raw.querySelector("pre *")).toBeNull();
  });

  it("closes on Escape and returns focus to the opener", async () => {
    const user = userEvent.setup();
    const { opener } = await open(user);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(opener).toHaveFocus();
  });

  it("closes with the Close button and returns focus to the opener", async () => {
    const user = userEvent.setup();
    const { opener, drawer } = await open(user);
    await user.click(within(drawer).getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(opener).toHaveFocus();
  });

  it("keeps Tab inside the drawer", async () => {
    const user = userEvent.setup();
    const { drawer } = await open(user);
    const close = within(drawer).getByRole("button", { name: "Close" });
    await user.tab({ shift: true });
    expect(drawer.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).not.toBe(drawer);
    await user.tab();
    expect(close).toHaveFocus();
    for (let i = 0; i < 20; i++) {
      await user.tab();
      expect(drawer.contains(document.activeElement)).toBe(true);
    }
  });

  it("copies each identifier and says so", async () => {
    const user = userEvent.setup();
    const { drawer } = await open(user);
    const ids = {
      "session ID": ALERT_DETAIL.session.session_id,
      "alert ID": ALERT_DETAIL.id,
      "host ID": ALERT_DETAIL.session.host.id,
    };
    for (const [label, value] of Object.entries(ids)) {
      const button = within(drawer).getByRole("button", { name: `Copy ${label}` });
      expect(button.parentElement).toHaveTextContent(value);
      await user.click(button);
      expect(await navigator.clipboard.readText()).toBe(value);
      expect(within(button.parentElement!).getAllByRole("status")[0]).toHaveTextContent("Copied");
    }
  });
});

describe("Show technical details inline", () => {
  it("shows and hides per-command numbers and the R and S line, in sync with the menu", async () => {
    const user = userEvent.setup();
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    const row2 = document.getElementById("cmd-2")!;
    expect(row2).not.toHaveTextContent("log-odds");
    expect(document.querySelector(".verdict-tech")).toBeNull();

    await user.click(screen.getByLabelText(/^Account menu/));
    const toggle = screen.getByLabelText("Show technical details inline");
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(toggle).toBeChecked();
    expect(localStorage.getItem(TECH_KEY)).toBe("1");
    expect(row2).toHaveTextContent("log-odds 6.20 · P(AI) 0.9981");
    expect(document.querySelector(".verdict-tech")).toHaveTextContent(
      "R peak 2.50 (alert ≥ 1.20) · S peak 9.10 (alert ≥ 8.00) · margin 1.30",
    );

    await user.click(toggle);
    expect(toggle).not.toBeChecked();
    expect(localStorage.getItem(TECH_KEY)).toBeNull();
    expect(row2).not.toHaveTextContent("log-odds");
    expect(document.querySelector(".verdict-tech")).toBeNull();
  });

  it("starts on when it was saved on", async () => {
    localStorage.setItem(TECH_KEY, "1");
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await screen.findByText(SCRIPT_TEXT);
    expect(document.getElementById("cmd-2")).toHaveTextContent("log-odds 6.20");
    expect(document.querySelector(".verdict-tech")).not.toBeNull();
  });
});

describe("Close as menu", () => {
  const menu = () => document.querySelector<HTMLDetailsElement>("details.menu-btn")!;

  it("closes on Escape and returns focus to its trigger", async () => {
    const user = userEvent.setup();
    server.use(...handlers());
    renderApp(ALERT_PATH);
    const trigger = (await screen.findByText("Close as")).closest("summary")!;
    await user.click(trigger);
    expect(menu().open).toBe(true);
    await user.keyboard("{Escape}");
    expect(menu().open).toBe(false);
    expect(trigger).toHaveFocus();
  });

  it("closes on a click outside, and stays open for a click inside", async () => {
    const user = userEvent.setup();
    server.use(...handlers());
    renderApp(ALERT_PATH);
    await user.click(await screen.findByText("Close as"));
    expect(menu().open).toBe(true);
    await user.click(screen.getByRole("group", { name: "Close as" }));
    expect(menu().open).toBe(true);
    await user.click(document.body);
    expect(menu().open).toBe(false);
  });
});
