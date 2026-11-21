import type { S } from "../../api/queries";

/** What the server says to show for a host (`Host.state`); the page never infers it. */
export type HostState = S["Host"]["state"];

export const STATE_LABEL: Record<HostState, string> = {
  healthy: "Healthy",
  warning: "Warning",
  silent: "Silent",
  not_enrolled: "Not enrolled yet",
  revoked: "Disconnected",
  disabled: "Disabled",
  test: "Test (replay)",
};

/** Which glyph of the health marker a state uses. */
export const STATE_GLYPH: Record<
  HostState,
  "healthy" | "warning" | "silent" | "pending" | "disabled"
> = {
  healthy: "healthy",
  warning: "warning",
  silent: "silent",
  not_enrolled: "pending",
  revoked: "pending",
  disabled: "disabled",
  test: "pending",
};

/** One short next step per state; `command` is shown as code after the text. None for a healthy or test host. */
export const STATE_FIX: Partial<Record<HostState, { text: string; command?: string }>> = {
  silent: {
    text: "Check that the sensor service is running:",
    command: "sudo rogue-sensor status",
  },
  warning: { text: "Open the host to see what is affected." },
  not_enrolled: { text: "Install the sensor with a new token: use Re-enroll in the row menu." },
  revoked: { text: "To report again, use Re-enroll in the row menu for a new token." },
};

/** A host that needs an admin's attention. */
export function needsAttention(h: S["Host"]): boolean {
  return h.state === "warning" || h.state === "silent";
}

export type Summary = { reporting: number; silent: number; pending: number; test: number };

/** The tile counts of the hosts page, from the server states. */
export function summarize(hosts: S["Host"][]): Summary {
  const out: Summary = { reporting: 0, silent: 0, pending: 0, test: 0 };
  for (const h of hosts) {
    if (h.state === "healthy" || h.state === "warning") out.reporting++;
    else if (h.state === "silent") out.silent++;
    else if (h.state === "not_enrolled" || h.state === "revoked") out.pending++;
    else if (h.state === "test") out.test++;
  }
  return out;
}

/** Capture counters with plain names; unknown keys fall back to the raw key. */
export const CAPTURE_LABEL: Record<string, string> = {
  lost: "Events lost by the kernel",
  dropped: "Events dropped by the sensor",
  truncated: "Commands cut short",
  commands_without_text: "Commands captured without text",
};

export const TOKEN_LABEL: Record<S["TokenStatus"]["status"], string> = {
  none: "none",
  active: "active",
  grace: "rotating",
  unused: "waiting for the sensor",
  expired: "expired",
};
