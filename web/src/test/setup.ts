import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { toHaveNoViolations } from "jest-axe";
import { afterAll, afterEach, beforeAll, expect } from "vitest";
import { setCsrfToken, setUnauthenticatedHandler } from "../api/client";
import { THEME_KEY } from "../theme/theme";
import { server } from "./server";

expect.extend(toHaveNoViolations);

// jsdom has no matchMedia (node-environment tests have no window at all).
if (typeof window !== "undefined") {
  window.matchMedia = (query: string) =>
    ({
      matches: false,
      media: query,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    }) as unknown as MediaQueryList;
}

beforeAll(() => {
  server.listen({ onUnhandledFrame: "error" });
});
afterEach(() => {
  cleanup();
  server.resetHandlers();
  setCsrfToken(null);
  setUnauthenticatedHandler(null);
  if (typeof localStorage !== "undefined") localStorage.removeItem(THEME_KEY);
});
afterAll(() => {
  server.close();
});
