import type { S } from "../../api/queries";
import { coarse } from "../../lib/format";

/**
 * What an admin sees for a host. The API's `pending` covers three situations: never enrolled, token revoked
 * (revoke sets active → pending) and replay (test) hosts; the host's own data tells them apart.
 */
export type HostState = S["HostHealth"]["status"] | "not_enrolled" | "revoked" | "test";

export const STATE_LABEL: Record<HostState, string> = {
  healthy: "Healthy",
  warning: "Warning",
  silent: "Silent",
  pending: "Pending",
  disabled: "Disabled",
  not_enrolled: "Not enrolled yet",
  revoked: "Token revoked",
  test: "Test (replay)",
};

export function hostState(h: S["Host"]): HostState {
  const status = h.health.status;
  if (status !== "pending") return status;
  if (h.kind === "replay") return "test";
  return h.last_seen_at === null && h.n_sessions === 0 ? "not_enrolled" : "revoked";
}

/** One line of cause and fix per state; none for a healthy host. */
export const STATE_CAUSE: Partial<Record<HostState, string>> = {
  not_enrolled: "No sensor has reported yet. Add a token and enroll the sensor on the host.",
  revoked: "Its token was revoked, so it can't report. Issue a new token to re-enroll it.",
  test: "Replayed demo data. No sensor is expected.",
  disabled: "Reports are not accepted from this host.",
};

type Condition = S["HealthCondition"];

/** Cause and fix for one health condition, from the host's own data; the server's wording goes to the details. */
export function conditionCause(c: Condition, h: S["Host"], now: number = Date.now()): string {
  switch (c.code) {
    case "silent":
      return h.last_seen_at === null
        ? "Nothing received yet. Check that the sensor is running and can reach the server."
        : `No report for ${coarse((now - new Date(h.last_seen_at).getTime()) / 1000)}. Check that the sensor is running and can reach the server.`;
    case "capture_loss":
      return "The sensor dropped some events, so some activity may be missing.";
    case "gaps":
      return "Some commands were captured without their text.";
    case "scrubber_mismatch":
      return "The sensor redacts with a different rule set than the server expects. Update the sensor.";
    case "late_redaction":
      return "Some commands were redacted late, on the server. Update the sensor if this keeps happening.";
    case "clock_skew":
      return "The host clock is off. Check its time sync.";
  }
}

/** A host that needs an admin's attention. */
export function needsAttention(h: S["Host"]): boolean {
  return h.health.status === "warning" || h.health.status === "silent";
}
