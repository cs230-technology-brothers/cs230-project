import { ApiError } from "../../../api/client";
import { describeError } from "../../../components/bits";
import type { Role, UserItem } from "../../../api/queries";

export const ROLE_LABEL: Record<Role, string> = { analyst: "Analyst", admin: "Admin" };

export const STATUS_LABEL: Record<UserItem["status"], string> = {
  active: "Active",
  locked: "Locked",
  disabled: "Disabled",
  must_change_password: "Must change password",
};

const CAUSE: Record<string, string> = {
  last_admin: "that would leave no active admin. Make someone else an admin first",
  self_reset: "you can't reset your own password here. Change it in your account settings",
  email_taken: "an account with that email already exists",
  not_found: "that user no longer exists",
  invalid_request: "the server refused those values",
};

/** The reason a user change failed, in plain words. */
export function userError(error: unknown): string {
  if (error instanceof ApiError && error.code && CAUSE[error.code]) return CAUSE[error.code]!;
  return describeError(error);
}

const EMAIL = /^[^\s@]+@[^\s@]+$/;
export const EMAIL_MAX = 254;

export const validEmail = (email: string) => email.length <= EMAIL_MAX && EMAIL.test(email);
