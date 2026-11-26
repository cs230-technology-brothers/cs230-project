import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "../test/server";
import { renderApp } from "../test/render";

const signedOut = http.get("/api/v1/auth/session", () =>
  HttpResponse.json({ error: "unauthenticated" }, { status: 401 }),
);

describe("login page", () => {
  it("has no accessibility violations", async () => {
    server.use(signedOut);
    const { container } = renderApp("/login");
    await screen.findByRole("heading", { name: "Sign in" });
    expect(await axe(container)).toHaveNoViolations();
  });

  it("posts the credentials as JSON and shows a refusal in plain words", async () => {
    let body: unknown;
    let contentType: string | null = null;
    server.use(
      signedOut,
      http.post("/api/v1/auth/login", async ({ request }) => {
        contentType = request.headers.get("content-type");
        body = await request.json();
        return HttpResponse.json({ error: "invalid_credentials" }, { status: 401 });
      }),
    );
    renderApp("/login");
    await userEvent.type(await screen.findByLabelText("Email"), " ana@lab.example ");
    await userEvent.type(screen.getByLabelText("Password"), "wrong-password");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The email or password is wrong.");
    expect(contentType).toBe("application/json");
    expect(body).toEqual({ email: "ana@lab.example", password: "wrong-password" });
  });

  it("says so when the server is unreachable", async () => {
    server.use(
      signedOut,
      http.post("/api/v1/auth/login", () => HttpResponse.error()),
    );
    renderApp("/login");
    await userEvent.type(await screen.findByLabelText("Email"), "ana@lab.example");
    await userEvent.type(screen.getByLabelText("Password"), "whatever-password");
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn't reach the server");
  });
});
