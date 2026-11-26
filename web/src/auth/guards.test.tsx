import { QueryClient } from "@tanstack/react-query";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "../test/server";
import { SESSION, renderApp } from "../test/render";
import { MODEL, alertPage } from "../test/fixtures";

// What the signed-in shell fetches besides the session: the header's model chip and the landing screens.
const shell = [
  http.get("/api/v1/model", () => HttpResponse.json(MODEL)),
  http.get("/api/v1/alerts", () => HttpResponse.json(alertPage([]))),
  http.get("/api/v1/hosts", () => HttpResponse.json({ items: [], next_cursor: null })),
];

const signedOut = http.get("/api/v1/auth/session", () =>
  HttpResponse.json({ error: "unauthenticated" }, { status: 401 }),
);

describe("route guard", () => {
  it("redirects to the login page when the session is a 401", async () => {
    server.use(signedOut);
    renderApp("/alerts");
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Primary" })).not.toBeInTheDocument();
  });

  it("shows the shell with the five nav entries when signed in", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      ...shell,
    );
    renderApp("/alerts");
    const nav = await screen.findByRole("navigation", { name: "Primary" });
    expect(nav).toHaveTextContent(/Overview\s*Alerts\s*Activity\s*Hosts\s*Settings/);
    expect(within(nav).getByRole("link", { name: "Alerts" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(screen.getByRole("heading", { name: "Alerts" })).toBeInTheDocument();
  });

  it("lands on the overview from / and shows the new-alert count in the bell", async () => {
    let background: string | null = null;
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      http.get("/api/v1/alerts", ({ request }) => {
        expect(new URL(request.url).searchParams.getAll("status")).toEqual(["new"]);
        background = request.headers.get("x-rogue-background");
        return HttpResponse.json(alertPage([], 3));
      }),
    );
    renderApp("/");
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeInTheDocument();
    const bell = await screen.findByRole("link", { name: "Alerts: 3 new alerts" });
    expect(bell).toHaveAttribute("href", "/alerts?status=new");
    expect(bell).toHaveTextContent("3");
    // The unattended poll says so, so the server does not count it as activity for the idle timeout.
    expect(background).toBe("1");
  });

  it("sends a user who must change the password to /password and hides the nav", async () => {
    server.use(
      http.get("/api/v1/auth/session", () =>
        HttpResponse.json({ ...SESSION, must_change_password: true }),
      ),
    );
    renderApp("/sessions");
    expect(
      await screen.findByRole("heading", { name: "Choose a new password" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Primary" })).not.toBeInTheDocument();
  });

  it("returns to the page that was asked for after login", async () => {
    let signedIn = false;
    server.use(
      http.get("/api/v1/auth/session", () =>
        signedIn
          ? HttpResponse.json(SESSION)
          : HttpResponse.json({ error: "unauthenticated" }, { status: 401 }),
      ),
      http.post("/api/v1/auth/login", () => {
        signedIn = true;
        return HttpResponse.json(SESSION);
      }),
      ...shell,
    );
    renderApp("/hosts");
    await userEvent.type(await screen.findByLabelText("Email"), "ana@lab.example");
    await userEvent.type(screen.getByLabelText("Password"), "correct horse battery");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { name: "Hosts" })).toBeInTheDocument();
  });

  it("signs out in the UI when a later call is answered 401", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      http.post("/api/v1/auth/password", () =>
        HttpResponse.json({ error: "unauthenticated" }, { status: 401 }),
      ),
      ...shell,
    );
    renderApp("/password");
    await userEvent.type(await screen.findByLabelText("Current password"), "old-password-1234");
    await userEvent.type(screen.getByLabelText("New password"), "new-password-5678");
    await userEvent.type(screen.getByLabelText("Confirm new password"), "new-password-5678");
    await userEvent.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeInTheDocument();
  });

  it("has no accessibility violations on the signed-in shell", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      ...shell,
    );
    const { container } = renderApp("/alerts");
    await screen.findByRole("heading", { name: "Alerts" });
    expect(await axe(container)).toHaveNoViolations();
  });

  it("signs out through the user menu, sending the CSRF token, and clears the session", async () => {
    let signedIn = true;
    let csrf: string | null = null;
    server.use(
      http.get("/api/v1/auth/session", () =>
        signedIn
          ? HttpResponse.json(SESSION)
          : HttpResponse.json({ error: "unauthenticated" }, { status: 401 }),
      ),
      http.post("/api/v1/auth/logout", ({ request }) => {
        csrf = request.headers.get("x-csrf-token");
        signedIn = false;
        return new HttpResponse(null, { status: 204 });
      }),
      ...shell,
    );
    renderApp("/alerts");
    await userEvent.click(await screen.findByLabelText(`Account menu, ${SESSION.user.email}`));
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Sign in" })).toBeInTheDocument();
    });
    expect(csrf).toBe("csrf-1");
  });

  it("stays signed in and says so when the sign-out request fails", async () => {
    server.use(
      http.get("/api/v1/auth/session", () => HttpResponse.json(SESSION)),
      http.post("/api/v1/auth/logout", () => new HttpResponse(null, { status: 500 })),
      ...shell,
    );
    renderApp("/alerts");
    await userEvent.click(await screen.findByLabelText(`Account menu, ${SESSION.user.email}`));
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /couldn't sign out.*still signed in/i,
    );
    expect(screen.queryByRole("heading", { name: "Sign in" })).not.toBeInTheDocument();
  });

  it("drops the cached session details of the previous user on sign-out", async () => {
    const { endSession, sessionKey } = await import("./session");
    const qc = new QueryClient();
    qc.setQueryData(["session", 7], { id: 7 });
    qc.setQueryData(sessionKey, SESSION);
    endSession(qc);
    expect(qc.getQueryData(["session", 7])).toBeUndefined();
    expect(qc.getQueryData(sessionKey)).toBeNull();
  });
});
