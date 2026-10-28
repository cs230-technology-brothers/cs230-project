import type { AuditItem } from "../../../api/queries";

// Each category is one prefix of the server's action names (`GET /audit?action=`); `host` also covers `host_group.`.
export const CATEGORIES: { value: string; label: string; prefix: string }[] = [
  { value: "detection", label: "Detection", prefix: "policy." },
  { value: "hosts", label: "Hosts", prefix: "host" },
  { value: "suppressions", label: "Suppressions", prefix: "suppression." },
  { value: "notifications", label: "Notifications", prefix: "notification" },
  { value: "users", label: "Users", prefix: "user." },
  { value: "alerts", label: "Alerts", prefix: "alert." },
];

export function prefixOf(category: string | null): string | undefined {
  return CATEGORIES.find((c) => c.value === category)?.prefix;
}

/** The server writes "Label (detail; detail)": the label is the plain action, the rest is the summary. */
export function splitSummary(summary: string): { label: string; detail: string } {
  const at = summary.indexOf(" (");
  if (at < 0 || !summary.endsWith(")")) return { label: summary, detail: "" };
  return { label: summary.slice(0, at), detail: summary.slice(at + 2, -1) };
}

export function actorName(item: Pick<AuditItem, "actor_type" | "actor_email">): string {
  if (item.actor_type === "user") return item.actor_email ?? "A removed user";
  if (item.actor_type === "host") return "A host sensor";
  if (item.actor_type === "system") return "System";
  return item.actor_type.charAt(0).toUpperCase() + item.actor_type.slice(1);
}

/** Where a target can be looked at; null when there is no page for it. */
export function targetLink(item: Pick<AuditItem, "target_type" | "target_id">): string | null {
  const id = item.target_id;
  switch (item.target_type) {
    case "alert":
      return id ? `/alerts/${id}` : null;
    case "host":
      return id ? `/hosts?host=${id}` : null;
    case "user":
      return "/settings/users";
    case "host_group":
      return "/settings/groups";
    case "policy":
      return "/settings/detection";
    case "suppression_rule":
      return "/settings/suppressions";
    default:
      return null;
  }
}

const TARGET_NOUN: Record<string, string> = {
  alert: "Alert",
  host: "Host",
  user: "User",
  host_group: "Host group",
  policy: "Detection policy",
  suppression_rule: "Suppression rule",
  host_token: "Host token",
};

export function targetText(
  item: Pick<AuditItem, "target_type" | "target_id" | "target_label">,
): string {
  if (!item.target_type) return "–";
  const noun = TARGET_NOUN[item.target_type] ?? item.target_type.replace(/_/g, " ");
  const what = item.target_label ?? (item.target_id ? item.target_id.slice(0, 8) : "");
  return what ? `${noun} ${what}` : noun;
}

/** `from` and `to` are dates (UTC); `until` is exclusive, so the end date is included by moving a day on. */
export function dayRange(from: string, to: string): { since?: string; until?: string } {
  const out: { since?: string; until?: string } = {};
  if (/^\d{4}-\d{2}-\d{2}$/.test(from)) out.since = `${from}T00:00:00Z`;
  if (/^\d{4}-\d{2}-\d{2}$/.test(to)) {
    const next = new Date(`${to}T00:00:00Z`);
    next.setUTCDate(next.getUTCDate() + 1);
    out.until = next.toISOString();
  }
  return out;
}
