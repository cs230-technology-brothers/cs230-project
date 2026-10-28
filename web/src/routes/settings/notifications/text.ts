import { ApiError } from "../../../api/client";
import type { NotifyDelivery, NotifyRule } from "../../../api/queries";
import { describeError } from "../../../components/bits";
import { SEV_LABEL } from "../../../lib/format";

export type NotifyEvent = NotifyRule["events"][number];
export type Sev = NotifyRule["min_severity"];

export const MAX_RECIPIENTS = 20;
export const MAX_COMMANDS = 3;
export const NAME_MAX = 80;

export const EVENT_TEXT: Record<NotifyEvent, string> = {
  opened: "New alert",
  severity_raised: "Severity increased",
  reopened: "Alert reopened",
};
export const EVENTS = Object.keys(EVENT_TEXT) as NotifyEvent[];
export const SEVERITIES = ["info", "low", "medium", "high"] as const;

export const STATUS_TEXT: Record<NotifyDelivery["status"], string> = {
  queued: "Waiting",
  sent: "Sent",
  failed: "Failed",
  skipped: "Skipped",
};

export const ENV_VARS = [
  ["ROGUE_SMTP_HOST", "the mail server; leave empty to switch email off"],
  ["ROGUE_SMTP_PORT", "optional; the default follows the security setting"],
  ["ROGUE_SMTP_SECURITY", "starttls, tls or none (none only for a private mail host)"],
  ["ROGUE_SMTP_USERNAME", "optional login"],
  ["ROGUE_SMTP_PASSWORD or ROGUE_SMTP_PASSWORD_FILE", "optional password, or a file holding it"],
  ["ROGUE_SMTP_FROM", "the sender address"],
] as const;

export const hourText = (h: number) => `${String(h).padStart(2, "0")}:00 UTC`;

export function severityText(s: Sev): string {
  return s === "high" ? `${SEV_LABEL.high} only` : `${SEV_LABEL[s]} and above`;
}

export function scheduleText(r: Pick<NotifyRule, "mode" | "digest_hour">): string {
  return r.mode === "immediate" ? "Immediately" : `Daily digest at ${hourText(r.digest_hour)}`;
}

export function eventsText(events: NotifyEvent[]): string {
  return events.length === 0
    ? "No events"
    : EVENTS.filter((e) => events.includes(e))
        .map((e) => EVENT_TEXT[e])
        .join(", ");
}

// Plain ASCII addresses only, as the server accepts them.
const ADDRESS_RE =
  /^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+$/;

export function addressOk(a: string): boolean {
  return a.length <= 254 && ADDRESS_RE.test(a);
}

/** Why a rule request failed, in words; the mail limits differ from the suppression ones. */
export function ruleError(e: unknown): string {
  if (e instanceof ApiError && e.code === "too_many_rules") {
    return "the limit of 100 rules is reached (HTTP 409)";
  }
  return describeError(e);
}

/** The test-email failures an admin can act on. */
export function testError(e: unknown): string {
  if (e instanceof ApiError) {
    if (e.status === 409)
      return "Email isn't set up yet, so nothing can be sent. Ask your administrator to configure the mail server.";
    if (e.status === 422)
      return "That address isn't on any rule and isn't yours. Pick one from the list.";
    if (e.status === 429)
      return "Too many test emails. Up to 5 can be sent per hour; try again later.";
  }
  return `Couldn't send the test email: ${describeError(e)}.`;
}

/** The chips plus whatever is still typed. `bad` are typed entries that aren't addresses. */
export function parseRecipients(
  chips: string[],
  pending: string,
): { list: string[]; bad: string[]; tooMany: boolean } {
  const list = [...chips];
  const bad: string[] = [];
  for (const t of pending.split(/[\s,;]+/).filter(Boolean)) {
    if (!addressOk(t)) bad.push(t);
    else if (!list.some((a) => a.toLowerCase() === t.toLowerCase())) list.push(t);
  }
  return { list, bad, tooMany: list.length > MAX_RECIPIENTS };
}
