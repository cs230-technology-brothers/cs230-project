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

// The app swallows a failed fetch, so "error" alone only logs; collect the requests and fail the test in afterEach.
const unhandled: string[] = [];

beforeAll(() => {
  server.listen({
    onUnhandledFrame({ frame, defaults }) {
      const data = frame.data as { request?: Request } | undefined;
      const request = data?.request;
      unhandled.push(
        request
          ? `${request.method} ${new URL(request.url).pathname}${new URL(request.url).search}`
          : frame.protocol,
      );
      defaults.error();
    },
  });
});
afterEach(() => {
  cleanup();
  server.resetHandlers();
  setCsrfToken(null);
  setUnauthenticatedHandler(null);
  if (typeof localStorage !== "undefined") localStorage.removeItem(THEME_KEY);
  const missed = unhandled.splice(0);
  if (missed.length > 0) throw new Error(`Requests without a mock handler:\n${missed.join("\n")}`);
});
afterAll(() => {
  server.close();
});
