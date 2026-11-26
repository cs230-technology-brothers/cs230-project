import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { GROUP, GROUP_EMPTY, groupsHandler, signedIn } from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

describe("host groups", () => {
  it("lists name, description, host count and detection, read-only for analysts", async () => {
    server.use(...signedIn("analyst"), groupsHandler());
    const { container } = renderApp("/settings/groups");
    const web = (await screen.findByRole("rowheader", { name: "web-servers" })).closest("tr")!;
    expect(within(web).getByText("Public web tier")).toBeInTheDocument();
    expect(within(web).getByText("2")).toBeInTheDocument();
    expect(within(web).getByText("Inherits global")).toBeInTheDocument();
    const scratch = screen.getByRole("rowheader", { name: "scratch" }).closest("tr")!;
    expect(within(scratch).getByText("Override: Conservative v2")).toBeInTheDocument();
    expect(screen.getByText("Only admins can change groups.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /New group|Edit|Delete/ })).not.toBeInTheDocument();
    const sub = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(sub).getByRole("link", { name: "Host groups" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(await axe(container)).toHaveNoViolations();
  });

  it("states an empty list", async () => {
    server.use(...signedIn("admin"), groupsHandler([]));
    renderApp("/settings/groups");
    expect(await screen.findByText(/No groups yet\. Create one/)).toBeInTheDocument();
  });

  it("creates a group from the dialog and refreshes the list", async () => {
    let body: unknown = null;
    let items = [GROUP];
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/host-groups", () => HttpResponse.json({ items })),
      http.post("/api/v1/host-groups", async ({ request }) => {
        body = await request.json();
        items = [...items, { ...GROUP_EMPTY, name: "db", override: null }];
        return HttpResponse.json(items[1], { status: 201 });
      }),
    );
    renderApp("/settings/groups");
    await userEvent.click(await screen.findByRole("button", { name: "New group" }));
    const dialog = await screen.findByRole("dialog", { name: "New host group" });
    const create = within(dialog).getByRole("button", { name: "Create group" });
    expect(create).toBeDisabled();
    await userEvent.type(within(dialog).getByLabelText("Name"), "-bad");
    expect(create).toBeDisabled();
    await userEvent.clear(within(dialog).getByLabelText("Name"));
    await userEvent.type(within(dialog).getByLabelText("Name"), "db");
    await userEvent.type(within(dialog).getByLabelText("Description (optional)"), "  data  ");
    await userEvent.click(create);
    expect(await screen.findByText("Created the group db.")).toBeInTheDocument();
    expect(body).toEqual({ name: "db", description: "data" });
    expect(await screen.findByRole("rowheader", { name: "db" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("says so when the name is taken", async () => {
    server.use(
      ...signedIn("admin"),
      groupsHandler(),
      http.post("/api/v1/host-groups", () =>
        HttpResponse.json({ error: "name_taken" }, { status: 409 }),
      ),
    );
    renderApp("/settings/groups");
    await userEvent.click(await screen.findByRole("button", { name: "New group" }));
    const dialog = await screen.findByRole("dialog");
    await userEvent.type(within(dialog).getByLabelText("Name"), "WEB-servers");
    await userEvent.click(within(dialog).getByRole("button", { name: "Create group" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent(
      "that name is already used (HTTP 409)",
    );
  });

  it("renames a group", async () => {
    let body: unknown = null;
    server.use(
      ...signedIn("admin"),
      groupsHandler(),
      http.patch("/api/v1/host-groups/:id", async ({ request, params }) => {
        body = { id: params["id"], ...((await request.json()) as object) };
        return HttpResponse.json({ ...GROUP, name: "web" });
      }),
    );
    renderApp("/settings/groups");
    await userEvent.click(await screen.findByRole("button", { name: "Edit web-servers" }));
    const dialog = await screen.findByRole("dialog", { name: "Edit web-servers" });
    const name = within(dialog).getByLabelText("Name");
    expect(name).toHaveValue("web-servers");
    await userEvent.clear(name);
    await userEvent.type(name, "web");
    await userEvent.click(within(dialog).getByRole("button", { name: "Save" }));
    expect(await screen.findByText("Saved web.")).toBeInTheDocument();
    expect(body).toEqual({ id: GROUP.id, name: "web", description: "Public web tier" });
  });

  it("disables delete while the group has hosts and explains why", async () => {
    server.use(...signedIn("admin"), groupsHandler());
    renderApp("/settings/groups");
    const del = await screen.findByRole("button", { name: "Delete web-servers" });
    expect(del).toHaveAttribute("aria-disabled", "true");
    expect(del).toHaveAccessibleDescription("Move its 2 hosts to another group first.");
    await userEvent.click(del);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("deletes an empty group after a confirmation", async () => {
    let deleted = "";
    server.use(
      ...signedIn("admin"),
      groupsHandler(),
      http.delete("/api/v1/host-groups/:id", ({ params }) => {
        deleted = String(params["id"]);
        return new HttpResponse(null, { status: 204 });
      }),
    );
    renderApp("/settings/groups");
    await userEvent.click(await screen.findByRole("button", { name: "Delete scratch" }));
    const dialog = await screen.findByRole("dialog", { name: "Delete scratch?" });
    expect(dialog).toHaveTextContent("together with its own detection setting");
    expect(deleted).toBe("");
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete group" }));
    expect(await screen.findByText("Deleted the group scratch.")).toBeInTheDocument();
    expect(deleted).toBe(GROUP_EMPTY.id);
  });

  it("shows why a delete failed", async () => {
    server.use(
      ...signedIn("admin"),
      groupsHandler(),
      http.delete("/api/v1/host-groups/:id", () =>
        HttpResponse.json({ error: "group_not_empty" }, { status: 409 }),
      ),
    );
    renderApp("/settings/groups");
    await userEvent.click(await screen.findByRole("button", { name: "Delete scratch" }));
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete group" }));
    expect(await within(dialog).findByRole("alert")).toHaveTextContent("still has hosts");
  });

  it("shows the cause and a retry when the list fails", async () => {
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/host-groups", () => HttpResponse.json({ error: "x" }, { status: 503 })),
    );
    renderApp("/settings/groups");
    expect(await screen.findByText(/the server returned 503/)).toBeInTheDocument();
  });
});
