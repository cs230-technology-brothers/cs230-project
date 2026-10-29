import { ApiError } from "../api/client";

/** Plain, factual copy (DESIGN.md: Content and copy): what happened, then what to do. */
export function loginMessage(error: unknown): string {
  if (!(error instanceof ApiError))
    return "Couldn't reach the server. Check the connection and try again.";
  switch (error.status) {
    case 401:
      return "The email or password is wrong.";
    case 403:
      return error.code === "csrf"
        ? "This page was opened at a different address than the server expects. Open the console at its usual address and sign in there."
        : "The server refused the request. Reload the page and try again.";
    case 422:
      return "Enter an email and a password.";
    case 429:
      return "Too many attempts. Wait a minute and try again.";
    default:
      return `Couldn't sign in: the server returned ${error.status}. Try again.`;
  }
}

const PASSWORD_PROBLEMS: Record<string, string> = {
  password_too_short: "The new password must be at least 12 characters.",
  password_too_long: "The new password must be at most 128 characters.",
  password_too_repetitive: "The new password uses too few different characters.",
  password_common_password: "That password is common or has appeared in a breach. Choose another.",
  password_contains_email: "The new password must not contain your email name.",
  password_unchanged: "The new password must differ from the current one.",
};

export function passwordMessage(error: unknown): string {
  if (!(error instanceof ApiError))
    return "Couldn't reach the server. Check the connection and try again.";
  if (error.code !== undefined && error.code in PASSWORD_PROBLEMS)
    return PASSWORD_PROBLEMS[error.code] ?? "";
  switch (error.status) {
    case 401:
      return "The session ended. Sign in again.";
    case 403:
      return error.code === "wrong_password"
        ? "The current password is wrong."
        : "The server refused the request. Reload the page and try again.";
    case 429:
      return "Too many attempts. Wait a minute and try again.";
    default:
      return `Couldn't change the password: the server returned ${error.status}. Try again.`;
  }
}
