import { Fragment, type ReactNode } from "react";
import type { SuppressionRule } from "../../../api/queries";
import { coarse } from "../../../lib/format";

export const MAX_EXPIRY_DAYS = 90;
const DAY_MS = 86_400_000;

export const EFFECT_TEXT: Record<SuppressionRule["effect"], string> = {
  suppress: "Don't alert",
  lower: "Lower severity one level",
};

export const PATTERN_HELP =
  "Matches only when every command in the session contains this text. One matching command isn't enough, so an agent can't switch this on by echoing it. Sessions with blocked commands are never suppressed.";

export function isExpired(rule: SuppressionRule, now: number = Date.now()): boolean {
  return new Date(rule.expires_at).getTime() <= now;
}

/** "in 12 d" or "3 d ago"; the exact time goes in a tooltip. */
export function expiryText(iso: string, now: number = Date.now()): string {
  const secs = (new Date(iso).getTime() - now) / 1000;
  return secs > 0 ? `in ${coarse(secs)}` : `${coarse(-secs)} ago`;
}

type Scope = Pick<SuppressionRule, "host" | "group" | "uid" | "pattern" | "pattern_kind">;

/** "On host web-01 · user 1000 · every command contains `ansible`"; the pattern is untrusted text. */
export function ConditionsText({ rule }: { rule: Scope }) {
  const parts: ReactNode[] = [];
  if (rule.host) parts.push(`On host ${rule.host.name}`);
  if (rule.group) parts.push(`${rule.host ? "in" : "In"} group ${rule.group.name}`);
  if (rule.uid !== null) parts.push(`${parts.length ? "user" : "User"} ${String(rule.uid)}`);
  if (rule.pattern !== null) {
    const how = rule.pattern_kind === "prefix" ? "starts with" : "contains";
    parts.push(
      <Fragment>
        {parts.length ? "every" : "Every"} command {how} <code>{rule.pattern}</code>
      </Fragment>,
    );
  }
  return (
    <>
      {parts.map((p, i) => (
        <Fragment key={i}>
          {i > 0 && " · "}
          {p}
        </Fragment>
      ))}
    </>
  );
}

/** The latest expiry the server accepts, a minute inside its 90-day limit to absorb clock skew. */
export function latestExpiry(now: number = Date.now()): number {
  return now + MAX_EXPIRY_DAYS * DAY_MS - 60_000;
}

export function expiryIn(days: number, now: number = Date.now()): string {
  return new Date(Math.min(now + days * DAY_MS, latestExpiry(now))).toISOString();
}

/** End of that UTC calendar day, held to the server's limit; null when the date is not a day from today to day 90. */
export function expiryOn(date: string, now: number = Date.now()): string | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
  const end = new Date(`${date}T23:59:59Z`).getTime();
  if (Number.isNaN(end) || end <= now) return null;
  if (end - now > MAX_EXPIRY_DAYS * DAY_MS + DAY_MS) return null;
  return new Date(Math.min(end, latestExpiry(now))).toISOString();
}

/** A UTC calendar date, `days` from now, for a date input's `min` and `max`. */
export function dateIn(days: number, now: number = Date.now()): string {
  return new Date(now + days * DAY_MS).toISOString().slice(0, 10);
}
