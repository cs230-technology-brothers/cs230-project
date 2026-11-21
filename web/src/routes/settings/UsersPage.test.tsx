import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it, vi } from "vitest";
import {
  USER_BEN,
  USER_DISABLED,
  USER_LOCKED,
  USER_ME,
  USER_NEW,
  signedIn,
  usersHandler,
} from "../../test/fixtures";
import { renderApp } from "../../test/render";
import { server } from "../../test/server";

const rowOf = (email: string) =>
  screen.getByRole("rowheader", { name: new RegExp(email) }).closest("tr")!;

const openMenu = async (email: string, item: RegExp) => {
  const user = userEvent.setup();
  await user.click(rowOf(email).querySelector("summary")!);
  await user.click(within(rowOf(email)).getByRole("button", { name: item }));
  return user;
};

describe("users: access", () => {
  it("hides Users from analysts and says so on a direct visit", async () => {
    server.use(...signedIn("analyst"));
    renderApp("/settings/users");
    expect(await screen.findByText("Only admins can manage users.")).toBeInTheDocument();
    const sub = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(sub).queryByRole("link", { name: "Users" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Invite user/ })).not.toBeInTheDocument();
  });

  it("shows the Users section to admins", async () => {
    server.use(...signedIn("admin"), usersHandler());
    renderApp("/settings/users");
    const sub = await screen.findByRole("navigation", { name: "Settings sections" });
    expect(await within(sub).findByRole("link", { name: "Users" })).toHaveAttribute(
      "aria-current",
      "page",
    );
  });
});

describe("users: table", () => {
  it("lists email, role, status badges and last sign-in", async () => {
    server.use(...signedIn("admin"), usersHandler());
    const { container } = renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    expect(screen.getByText("5 users")).toBeInTheDocument();
    expect(within(rowOf(USER_ME.email)).getByText("You")).toBeInTheDocument();
    expect(within(rowOf(USER_ME.email)).getByText("Admin")).toBeInTheDocument();
    expect(within(rowOf(USER_BEN.email)).getByText("Active")).toBeInTheDocument();
    expect(within(rowOf(USER_BEN.email)).getByText("Analyst")).toBeInTheDocument();
    expect(within(rowOf(USER_LOCKED.email)).getByText("Locked")).toBeInTheDocument();
    expect(within(rowOf(USER_DISABLED.email)).getByText("Disabled")).toBeInTheDocument();
    expect(within(rowOf(USER_DISABLED.email)).getByText("Never")).toBeInTheDocument();
    expect(within(rowOf(USER_NEW.email)).getByText("Must change password")).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("offers Unlock only for a locked user and Enable for a disabled one", async () => {
    server.use(...signedIn("admin"), usersHandler());
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    expect(within(rowOf(USER_BEN.email)).queryByText("Unlock")).not.toBeInTheDocument();
    expect(within(rowOf(USER_LOCKED.email)).getByText("Unlock")).toBeInTheDocument();
    expect(within(rowOf(USER_DISABLED.email)).getByText("Enable…")).toBeInTheDocument();
    expect(within(rowOf(USER_BEN.email)).getByText("Disable…")).toBeInTheDocument();
  });
});

describe("users: invite", () => {
  it("creates a user and shows the one-time password once", async () => {
    let body: unknown;
    let created = false;
    server.use(
      ...signedIn("admin"),
      http.get("/api/v1/users", () =>
        HttpResponse.json({ items: created ? [USER_ME, USER_NEW] : [USER_ME] }),
      ),
      http.post("/api/v1/users", async ({ request }) => {
        body = await request.json();
        created = true;
        return HttpResponse.json(
          { ...USER_NEW, temporary_password: "Tmp-pass-123" },
          { status: 201 },
        );
      }),
    );
    const user = userEvent.setup();
    renderApp("/settings/users");
    await user.click(await screen.findByRole("button", { name: /Invite user/ }));
    const dialog = screen.getByRole("dialog", { name: "Invite user" });
    const create = within(dialog).getByRole("button", { name: "Create user" });
    expect(create).toBeDisabled();
    await user.type(within(dialog).getByLabelText("Email"), "new@lab.example");
    await user.selectOptions(within(dialog).getByLabelText("Role"), "analyst");
    expect(await axe(dialog)).toHaveNoViolations();
    await user.click(create);

    const reveal = await screen.findByRole("dialog", {
      name: /Account created for new@lab.example/,
    });
    expect(body).toEqual({ email: "new@lab.example", role: "analyst" });
    expect(within(reveal).getByLabelText("Temporary password", { selector: "input" })).toHaveValue(
      "Tmp-pass-123",
    );
    expect(within(reveal).getByText(/Shown once; share it securely/)).toBeInTheDocument();
    expect(await axe(reveal)).toHaveNoViolations();
    await user.click(within(reveal).getByRole("button", { name: "Done, hide the password" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByDisplayValue("Tmp-pass-123")).not.toBeInTheDocument();
    expect(await screen.findByRole("rowheader", { name: /new@lab.example/ })).toBeInTheDocument();
  });

  it("copies the password and does not close on Escape", async () => {
    server.use(
      ...signedIn("admin"),
      usersHandler([USER_ME]),
      http.post("/api/v1/users", () =>
        HttpResponse.json({ ...USER_NEW, temporary_password: "Tmp-pass-123" }, { status: 201 }),
      ),
    );
    const user = userEvent.setup();
    const copy = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue();
    renderApp("/settings/users");
    await user.click(await screen.findByRole("button", { name: /Invite user/ }));
    await user.type(screen.getByLabelText("Email"), "new@lab.example");
    await user.click(screen.getByRole("button", { name: "Create user" }));
    const reveal = await screen.findByRole("dialog", { name: /Account created/ });
    await user.click(within(reveal).getByRole("button", { name: "Copy" }));
    expect(copy).toHaveBeenCalledWith("Tmp-pass-123");
    expect(await within(reveal).findByText("Copied to the clipboard.")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.getByRole("dialog", { name: /Account created/ })).toBeInTheDocument();
    copy.mockRestore();
  });

  it("says the email is taken in plain words", async () => {
    server.use(
      ...signedIn("admin"),
      usersHandler([USER_ME]),
      http.post("/api/v1/users", () =>
        HttpResponse.json({ error: "email_taken" }, { status: 409 }),
      ),
    );
    const user = userEvent.setup();
    renderApp("/settings/users");
    await user.click(await screen.findByRole("button", { name: /Invite user/ }));
    await user.type(screen.getByLabelText("Email"), "ben@lab.example");
    await user.click(screen.getByRole("button", { name: "Create user" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't create the user: an account with that email already exists",
    );
  });
});

describe("users: row actions", () => {
  it("changes a role", async () => {
    let body: unknown;
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.patch("/api/v1/users/:id", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ ...USER_BEN, role: "admin" });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Change role/);
    const dialog = screen.getByRole("dialog", { name: /Change role of ben@lab.example/ });
    const save = within(dialog).getByRole("button", { name: "Save role" });
    expect(save).toBeDisabled();
    await user.selectOptions(within(dialog).getByLabelText("Role"), "admin");
    await user.click(save);
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(body).toEqual({ role: "admin" });
    expect(screen.getByText("ben@lab.example is now admin.")).toBeInTheDocument();
  });

  it("explains the last-admin refusal in plain words", async () => {
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.patch("/api/v1/users/:id", () =>
        HttpResponse.json({ error: "last_admin" }, { status: 409 }),
      ),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ana@lab.example/ });
    const user = await openMenu(USER_ME.email, /Change role/);
    await user.selectOptions(screen.getByLabelText("Role"), "analyst");
    await user.click(screen.getByRole("button", { name: "Save role" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't change the role: that would leave no active admin. Make someone else an admin first.",
    );
    expect(screen.getByRole("dialog", { name: /Change role/ })).toBeInTheDocument();
  });

  it("confirms before resetting a password, then shows the one-time dialog", async () => {
    let calls = 0;
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.post("/api/v1/users/:id/reset-password", () => {
        calls += 1;
        return HttpResponse.json({
          ...USER_BEN,
          must_change_password: true,
          temporary_password: "Reset-pw-9",
        });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Reset password/);
    expect(calls).toBe(0); // opening the menu item asks first, it does not reset
    const confirm = screen.getByRole("dialog", { name: "Reset the password of ben@lab.example?" });
    await user.click(within(confirm).getByRole("button", { name: "Reset password" }));
    const reveal = await screen.findByRole("dialog", { name: "New password for ben@lab.example" });
    expect(calls).toBe(1);
    expect(within(reveal).getByLabelText("Temporary password", { selector: "input" })).toHaveValue(
      "Reset-pw-9",
    );
    expect(within(reveal).getByText(/Their sessions have ended/)).toBeInTheDocument();
  });

  it("does not reset when the confirmation is cancelled", async () => {
    let calls = 0;
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.post("/api/v1/users/:id/reset-password", () => {
        calls += 1;
        return HttpResponse.json({});
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Reset password/);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(calls).toBe(0);
    // WCAG 2.4.3: focus goes back to the menu button, not to the page
    expect(rowOf(USER_BEN.email).querySelector("summary")).toHaveFocus();
  });

  it("says Resetting… on the confirm button while the reset is under way", async () => {
    let release: () => void = () => undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.post("/api/v1/users/:id/reset-password", async () => {
        await gate;
        return HttpResponse.json({
          ...USER_BEN,
          must_change_password: true,
          temporary_password: "Reset-pw-9",
        });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Reset password/);
    const confirm = screen.getByRole("dialog", { name: "Reset the password of ben@lab.example?" });
    await user.click(within(confirm).getByRole("button", { name: "Reset password" }));
    expect(await within(confirm).findByRole("button", { name: "Resetting…" })).toBeDisabled();
    release();
    await screen.findByRole("dialog", { name: "New password for ben@lab.example" });
  });

  it("offers no reset on your own row", async () => {
    server.use(...signedIn("admin"), usersHandler());
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ana@lab.example/ });
    const user = userEvent.setup();
    await user.click(rowOf(USER_ME.email).querySelector("summary")!);
    expect(
      within(rowOf(USER_ME.email)).queryByRole("button", { name: /Reset password/ }),
    ).not.toBeInTheDocument();
    expect(
      within(rowOf(USER_ME.email)).getByRole("button", { name: /Change role/ }),
    ).toBeInTheDocument();
  });

  it("explains a refused self-reset in plain words", async () => {
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.post("/api/v1/users/:id/reset-password", () =>
        HttpResponse.json({ error: "self_reset" }, { status: 409 }),
      ),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Reset password/);
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: "Reset password" }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(/can't reset your own password/);
  });

  it("unlocks a locked user", async () => {
    let called = "";
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.post("/api/v1/users/:id/unlock", ({ params }) => {
        called = String(params["id"]);
        return HttpResponse.json({ ...USER_LOCKED, locked: false, status: "active" });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /locked@lab.example/ });
    await openMenu(USER_LOCKED.email, /Unlock/);
    expect(await screen.findByText("Unlocked locked@lab.example.")).toBeInTheDocument();
    expect(called).toBe("u3");
  });

  it("confirms before disabling and says that sessions end", async () => {
    let body: unknown;
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.patch("/api/v1/users/:id", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ ...USER_BEN, disabled: true, status: "disabled" });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /ben@lab.example/ });
    const user = await openMenu(USER_BEN.email, /Disable/);
    const dialog = screen.getByRole("dialog", { name: "Disable ben@lab.example?" });
    expect(body).toBeUndefined();
    expect(within(dialog).getByText(/Their sessions end right away/)).toBeInTheDocument();
    expect(await axe(dialog)).toHaveNoViolations();
    await user.click(within(dialog).getByRole("button", { name: "Disable user" }));
    expect(await screen.findByText("ben@lab.example is now disabled.")).toBeInTheDocument();
    expect(body).toEqual({ disabled: true });
  });

  it("enables a disabled user after a confirm", async () => {
    let body: unknown;
    server.use(
      ...signedIn("admin"),
      usersHandler(),
      http.patch("/api/v1/users/:id", async ({ request }) => {
        body = await request.json();
        return HttpResponse.json({ ...USER_DISABLED, disabled: false, status: "active" });
      }),
    );
    renderApp("/settings/users");
    await screen.findByRole("rowheader", { name: /gone@lab.example/ });
    const user = await openMenu(USER_DISABLED.email, /Enable/);
    await user.click(screen.getByRole("button", { name: "Enable user" }));
    expect(await screen.findByText("gone@lab.example is now enabled.")).toBeInTheDocument();
    expect(body).toEqual({ disabled: false });
  });
});
