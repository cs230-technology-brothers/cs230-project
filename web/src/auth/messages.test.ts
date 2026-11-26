import { describe, expect, it } from "vitest";

import { ApiError } from "../api/client";
import { loginMessage } from "./messages";

describe("loginMessage", () => {
  it("tells the user to use the usual address when the origin check fails", () => {
    const text = loginMessage(new ApiError(403, "csrf"));
    expect(text).toContain("different address");
    expect(text).toContain("usual address");
  });

  it("keeps the other texts", () => {
    expect(loginMessage(new ApiError(403, undefined))).toBe(
      "The server refused the request. Reload the page and try again.",
    );
    expect(loginMessage(new ApiError(401, "invalid_credentials"))).toBe(
      "The email or password is wrong.",
    );
    expect(loginMessage(new ApiError(429, undefined))).toBe(
      "Too many attempts. Wait a minute and try again.",
    );
  });
});
