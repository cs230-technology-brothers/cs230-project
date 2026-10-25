import { HttpResponse, http } from "msw";
import { describe, expect, it } from "vitest";
import { api, errorCode, setCsrfToken } from "./client";
import { server } from "../test/server";

describe("api client", () => {
  it("sends JSON and the CSRF token on unsafe calls, even without a body", async () => {
    let seen: Headers | undefined;
    server.use(
      http.post("/api/v1/auth/logout", ({ request }) => {
        seen = request.headers;
        return new HttpResponse(null, { status: 204 });
      }),
    );
    setCsrfToken("tok-123");
    await api.POST("/api/v1/auth/logout");
    expect(seen?.get("content-type")).toBe("application/json");
    expect(seen?.get("x-csrf-token")).toBe("tok-123");
  });

  it("sends no CSRF token on safe calls", async () => {
    let seen: Headers | undefined;
    server.use(
      http.get("/api/v1/auth/session", ({ request }) => {
        seen = request.headers;
        return HttpResponse.json({ error: "unauthenticated" }, { status: 401 });
      }),
    );
    setCsrfToken("tok-123");
    await api.GET("/api/v1/auth/session");
    expect(seen?.get("x-csrf-token")).toBeNull();
  });

  it("keeps the CSRF token out of web storage", () => {
    setCsrfToken("tok-in-memory-only");
    const dump = JSON.stringify({ ...localStorage }) + JSON.stringify({ ...sessionStorage });
    expect(dump).not.toContain("tok-in-memory-only");
    expect(document.cookie).not.toContain("tok-in-memory-only");
  });

  it("reads the error code of a server error body", () => {
    expect(errorCode({ error: "wrong_password" })).toBe("wrong_password");
    expect(errorCode({ detail: "x" })).toBeUndefined();
    expect(errorCode(undefined)).toBeUndefined();
  });
});
