import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { AUDIT_ITEMS, audit, signedIn, usersHandler } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";
import { dayRange, prefixOf, targetText } from "./audit/text";

const page = (items = AUDIT_ITEMS, next_cursor: string | null = null) =>
  http.get("/api/v1/audit", () => HttpResponse.json({ items, next_cursor }));

describe("audit: access", () => {
  it("hides Audit log from analysts and says so on a direct visit", async () => {
    server.use(...signedIn("analyst"));
    renderApp("/settings/audit");
    expect(await screen.findByText("Only admins can read the audit log.")).toBeInTheDocument();
    const sub = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(sub).queryByRole("link", { name: "Audit log" })).not.toBeInTheDocument();
  });
});

describe("audit: table", () => {
  it("shows when, who, what happened and the target, with links where a page exists", async () => {
    server.use(...signedIn("admin"), usersHandler(), page());
    const { container } = renderApp("/settings/audit");
    await screen.findByText("Moved alert from New to In review");
    expect(screen.getByText("3 events")).toBeInTheDocument();
    const row = (name: RegExp) => screen.getByRole("rowheader", { name }).closest("tr")!;

    const created = row(/2026-10-25 10:00:00 UTC/);
    expect(within(created).getByText("ana@lab.example")).toBeInTheDocument();
    expect(within(created).getByText("Created user with the analyst role")).toBeInTheDocument();
    expect(within(created).getByRole("link", { name: "User ben@lab.example" })).toHaveAttribute(
      "href",
      "/settings/users",
    );

    const status = row(/09:00:00/);
    expect(within(status).getByRole("link", { name: "Alert" })).toHaveAttribute(
      "href",
      "/alerts/a1b2c3d4-0000-4000-8000-000000000000",
    );
    expect(status).not.toHaveTextContent("a1b2c3d4");

    const enrolled = row(/08:00:00/);
    expect(within(enrolled).getByText("A host sensor")).toBeInTheDocument();
    expect(within(enrolled).getByRole("link", { name: "Host lab-01" })).toHaveAttribute(
      "href",
      "/hosts?host=h1",
    );
    expect(await axe(container)).toHaveNoViolations();
  });

  it("says so when nothing matches", async () => {
    server.use(...signedIn("admin"), usersHandler(), page([]));
    renderApp("/settings/audit");
    expect(await screen.findByText("Nothing recorded yet.")).toBeInTheDocument();
  });

  it("names an alert target by its title, never its id", () => {
    const t = { target_type: "alert", target_id: "a1b2c3d4-0000" };
    expect(targetText({ ...t, target_label: "Possible AI agent on lab-vm-1" })).toBe(
      "Possible AI agent on lab-vm-1",
    );
    expect(targetText({ ...t, target_label: null })).toBe("Alert");
    expect(targetText({ ...t, target_id: null, target_label: null })).toBe("Several alerts");
  });
});

describe("audit: filters and paging", () => {
  it("sends the actor, the category prefix and the date range", async () => {
    const seen: URLSearchParams[] = [];
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.get("/api/v1/audit", ({ request }) => {
        seen.push(new URL(request.url).searchParams);
        return HttpResponse.json({ items: [], next_cursor: null });
      }),
    );
    const user = userEvent.setup();
    renderApp("/settings/audit");
    await screen.findByText("Nothing recorded yet.");
    await screen.findByRole("option", { name: "ben@lab.example" });

    await user.selectOptions(screen.getByLabelText("Who"), "u2");
    await user.selectOptions(screen.getByLabelText("Area"), "Alerts");
    await user.type(screen.getByLabelText("From (UTC)"), "2026-10-01");
    await user.type(screen.getByLabelText("To (UTC)"), "2026-10-31");
    expect(await screen.findByText("No events match these filters.")).toBeInTheDocument();

    const last = seen[seen.length - 1]!;
    expect(last.get("actor")).toBe("u2");
    expect(last.get("action")).toBe("alert.");
    expect(last.get("since")).toBe("2026-10-01T00:00:00Z");
    expect(last.get("until")).toBe("2026-11-01T00:00:00.000Z");

    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(await screen.findByText("Nothing recorded yet.")).toBeInTheDocument();
    expect(seen[seen.length - 1]!.has("action")).toBe(false);
  });

  it("loads more with the cursor", async () => {
    const cursors: (string | null)[] = [];
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.get("/api/v1/audit", ({ request }) => {
        const cursor = new URL(request.url).searchParams.get("cursor");
        cursors.push(cursor);
        return cursor
          ? HttpResponse.json({
              items: [
                audit({
                  id: 0,
                  action: "logout",
                  summary: "Signed out",
                  target_type: null,
                  target_id: null,
                  target_label: null,
                }),
              ],
              next_cursor: null,
            })
          : HttpResponse.json({ items: AUDIT_ITEMS, next_cursor: "page2" });
      }),
    );
    const user = userEvent.setup();
    renderApp("/settings/audit");
    await user.click(await screen.findByRole("button", { name: "Load more events" }));
    expect(await screen.findByText("Signed out")).toBeInTheDocument();
    expect(cursors).toEqual([null, "page2"]);
    expect(screen.getByText("4 events")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Load more events" })).not.toBeInTheDocument();
  });
});

describe("audit: helpers", () => {
  it("maps categories to action prefixes and dates to a UTC range", () => {
    expect(prefixOf("hosts")).toBe("host");
    expect(prefixOf("")).toBeUndefined();
    expect(dayRange("", "")).toEqual({});
    expect(dayRange("2026-12-31", "2026-12-31")).toEqual({
      since: "2026-12-31T00:00:00Z",
      until: "2027-01-01T00:00:00.000Z",
    });
  });
});
