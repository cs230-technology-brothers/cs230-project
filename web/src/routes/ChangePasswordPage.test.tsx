import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "../test/server";
import { SESSION, renderApp } from "../test/render";
import { MODEL, alertPage } from "../test/fixtures";

const forced = { ...SESSION, must_change_password: true };

async function fill(current: string, next: string, confirm: string) {
  await userEvent.type(await screen.findByLabelText("Current password"), current);
  await userEvent.type(screen.getByLabelText("New password"), next);
  await userEvent.type(screen.getByLabelText("Confirm new password"), confirm);
  await userEvent.click(screen.getByRole("button", { name: "Change password" }));
}

describe("password change page", () => {
  it("has no accessibility violations", async () => {
    server.use(http.get("/api/v1/auth/session", () => HttpResponse.json(forced)));
    const { container } = renderApp("/password");
    await screen.findByRole("heading", { name: "Choose a new password" });
    expect(await axe(container)).toHaveNoViolations();
  });

  it("does not post when the confirmation differs", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      http.get("/api/v1/model", () => HttpResponse.json(MODEL)),
    );
    renderApp("/password");
    await fill("old-password-1234", "new-password-5678", "new-password-9999");
    expect(await screen.findByRole("alert")).toHaveTextContent("differ");
  });

  it("names the policy problem the server reports", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(forced)),
      http.post("/api/v1/auth/password", () =>
        HttpResponse.json({ error: "password_common_password" }, { status: 422 }),
      ),
    );
    renderApp("/password");
    await fill("old-password-1234", "password1234567", "password1234567");
    expect(await screen.findByRole("alert")).toHaveTextContent("common");
  });

  it("names a wrong current password", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(forced)),
      http.post("/api/v1/auth/password", () =>
        HttpResponse.json({ error: "wrong_password" }, { status: 403 }),
      ),
    );
    renderApp("/password");
    await fill("not-the-password", "new-password-5678", "new-password-5678");
    expect(await screen.findByRole("alert")).toHaveTextContent("current password is wrong");
  });

  it("takes the fresh CSRF token from the response and goes on to the app after a forced change", async () => {
    let signedState = forced;
    let token: string | null = null;
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(signedState)),
      http.post("/api/v1/auth/password", ({ request }) => {
        token = request.headers.get("x-csrf-token");
        signedState = { ...SESSION, csrf_token: "csrf-2" };
        return HttpResponse.json(signedState);
      }),
      http.post("/api/v1/auth/logout", ({ request }) => {
        token = request.headers.get("x-csrf-token");
        return new HttpResponse(null, { status: 204 });
      }),
      http.get("/api/v1/model", () => HttpResponse.json(MODEL)),
      http.get("/api/v1/alerts", () => HttpResponse.json(alertPage([]))),
    );
    renderApp("/password");
    await fill("old-password-1234", "new-password-5678", "new-password-5678");
    expect(token).toBe("csrf-1");
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeInTheDocument();

    await userEvent.click(screen.getByLabelText(`Account menu, ${SESSION.user.email}`));
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByRole("heading", { name: "Sign in" });
    expect(token).toBe("csrf-2");
  });
});
