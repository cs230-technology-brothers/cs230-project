import type { S } from "../api/queries";

/** "Inherits global" or "Override: Conservative v2". */
export function detectionText(g: S["HostGroup"]): string {
  if (!g.override) return "Inherits global";
  const v = g.override.version === null ? "" : ` v${String(g.override.version)}`;
  return `Override: ${g.override.name}${v}`;
}
