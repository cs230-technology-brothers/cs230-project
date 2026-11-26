import createClient, { type Middleware } from "openapi-fetch";
import type { paths } from "./schema";

const UNSAFE = new Set(["POST", "PUT", "PATCH", "DELETE"]);
const LOGIN_PATH = "/api/v1/auth/login";
const SESSION_PATH = "/api/v1/auth/session";

// The CSRF token lives only in this module variable: never in storage, the URL or the DOM. A reload gets a new one
// from GET /auth/session (the server derives it from the session id).
let csrfToken: string | null = null;
let onUnauthenticated: (() => void) | null = null;

export function setCsrfToken(token: string | null): void {
  csrfToken = token;
}

/** Called when a request other than login or session probing is answered 401 (expired or revoked session). */
export function setUnauthenticatedHandler(handler: (() => void) | null): void {
  onUnauthenticated = handler;
}

const middleware: Middleware = {
  onRequest({ request }) {
    if (UNSAFE.has(request.method)) {
      // The api answers 415 to any unsafe call without JSON, even one with no body (logout).
      request.headers.set("Content-Type", "application/json");
      if (csrfToken !== null) request.headers.set("X-CSRF-Token", csrfToken);
    }
    return request;
  },
  onResponse({ request, response }) {
    if (response.status === 401) {
      const path = new URL(request.url).pathname;
      if (path !== LOGIN_PATH && path !== SESSION_PATH) onUnauthenticated?.();
    }
    return response;
  },
};

// Same origin only (no CORS); the cookie is HttpOnly and sent by the browser.
// `fetch` is looked up per call so msw can patch it after this module loads; the fallback origin is for node-only tests.
export const api = createClient<paths>({
  baseUrl: globalThis.location?.origin ?? "http://localhost",
  fetch: (request) => globalThis.fetch(request),
});
api.use(middleware);

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string | undefined,
  ) {
    super(code === undefined ? `HTTP ${status}` : `HTTP ${status} ${code}`);
    this.name = "ApiError";
  }
}

/** The server's `{"error": code}` body, when the response had one. */
export function errorCode(body: unknown): string | undefined {
  if (
    typeof body === "object" &&
    body !== null &&
    "error" in body &&
    typeof body.error === "string"
  ) {
    return body.error;
  }
  return undefined;
}
