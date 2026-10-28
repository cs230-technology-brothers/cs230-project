// Typed API fixtures and msw handlers for the screen tests. Shapes follow schema.d.ts, so a contract change breaks here.
import { HttpResponse, http } from "msw";
import type { S } from "../api/queries";
import { SESSION } from "./render";

export const T0 = "2026-10-25T10:00:00Z";

export const THRESHOLDS: S["Thresholds"] = { alert: 0.9964, balanced: 0.5 };

export const CALIBRATION: S["CalibrationSummary"] = {
  a_ref: 4,
  alpha: 0.01,
  calibration_hash: "c0ffee1234567890",
  clip: 6,
  created_at: T0,
  cusum_threshold: 8,
  fa_count: 0,
  fa_n: 120,
  fa_upper95: 0.0247,
  k: 10,
  kappa: 0.5,
  n_min: 5,
  provisional: true,
  rolling_threshold: 1.2,
};

export const RELEASE: S["ReleaseRef"] = {
  activated_at: T0,
  calibration: CALIBRATION,
  fake: false,
  registered: true,
  runtime: "onnx-cpu",
  scrubber_version: "scrub-3",
  tag: "authorship-20261024-131347",
  thresholds: { commands: THRESHOLDS, windows: { alert: 0.95, balanced: 0.5 } },
  unwrap_version: "unwrap-2",
};

export const HEURISTIC: S["Heuristic"] = {
  anchor_comm: "node",
  flagged: true,
  harness_names: ["claude"],
  kind: "heuristic",
  no_tty: true,
  parent_comms: ["node", "bash"],
  summary: "no TTY · parent node",
};

const SCORE: S["SessionScore"] = {
  a_ref: 4,
  calibration_hash: CALIBRATION.calibration_hash,
  cusum: 9.1,
  cusum_max: 9.1,
  cusum_threshold: 8,
  margin: 0.3,
  mean_logodds: 2.4,
  n_kept: 12,
  n_min: 5,
  rolling: 2.1,
  rolling_max: 2.5,
  rolling_threshold: 1.2,
  trigger_seq: 7,
  updated_at: T0,
};

const ALERT_REF: S["AlertRef"] = {
  closed_at: null,
  id: "a1b2c3d4-0000-4000-8000-000000000001",
  opened_at: T0,
  severity: "high",
  status: "new",
  trigger: "rolling",
  trigger_seq: 7,
  updated_at: T0,
};

export const SUMMARY: S["SessionSummary"] = {
  alert: ALERT_REF,
  end_reason: null,
  ended_at: null,
  heuristic: HEURISTIC,
  host: { id: "h0000000-0000-4000-8000-000000000001", kind: "sensor", name: "lab-vm-1" },
  id: 42,
  last_event_at: T0,
  n_events: 3,
  purged: false,
  recent_logodds: [1, 2, 3],
  score: SCORE,
  scrub_quarantined: 0,
  session_id: "5e550000-0000-4000-8000-000000000042",
  started_at: T0,
  user: { name_hmac: "abcdef0123456789", uid: 1000 },
  verdict: null,
};

export const ALERT: S["AlertItem"] = {
  assignee: null,
  calibration_hash: CALIBRATION.calibration_hash,
  closed_at: null,
  closed_severity: null,
  id: ALERT_REF.id,
  opened_at: T0,
  session: SUMMARY,
  severity: "high",
  status: "new",
  title: "Possible AI agent on lab-vm-1",
  trigger: "rolling",
  trigger_seq: 7,
  updated_at: T0,
};

export const ALERT_DETAIL: S["AlertDetail"] = {
  ...ALERT,
  policy: null,
  suppressed_by: null,
  history: [
    {
      actor_email: null,
      created_at: T0,
      data: { severity: "high" },
      id: 1,
      kind: "opened",
      note: null,
    },
  ],
  snapshot: {
    alpha: 0.01,
    cusum_max: 9.1,
    cusum_threshold: 8,
    margin: 1.3,
    provisional: true,
    release_tag: RELEASE.tag,
    rolling_max: 2.5,
    rolling_threshold: 1.2,
    runtime: "onnx-cpu",
  },
};

export const COUNTS: S["EventCounts"] = {
  exec: 4,
  nested: 0,
  pieces_failed: 0,
  pieces_masked: 1,
  pieces_scored: 2,
  pieces_skipped: 0,
  quarantined: 0,
  shell_c: 2,
  typed_line: 1,
  unscored: 0,
};

export const DETAIL: S["SessionDetail"] = {
  ...SUMMARY,
  policy: null,
  suppressed_by: null,
  activity: { driving_seqs: [2], onset_seq: 2, trigger: "rolling", trigger_seq: 7 },
  counts: COUNTS,
  parent_session_id: null,
  release: RELEASE,
  root_session_id: SUMMARY.session_id,
};

function event(seq: number, over: Partial<S["EventItem"]>): S["EventItem"] {
  return {
    kind: "shell_c",
    logodds: null,
    nested_in_seq: null,
    p_ai: null,
    pieces: [],
    reason: null,
    redactions: {},
    scoring: "scored",
    seq,
    status: "ok",
    text: "true",
    trace: { cusum: null, n_kept: 0, rolling: null },
    truncated: false,
    ts: T0,
    verdict: null,
    ...over,
  };
}

export const SCRIPT_TEXT = `echo "<script>alert(1)</script>" > /tmp/x.html`;
export const REDACTED_TEXT = "curl -H 'Authorization: <REDACTED:bearer_token>' https://api.example";

export const EVENTS: S["EventItem"][] = [
  event(1, {
    kind: "typed_line",
    text: SCRIPT_TEXT,
    p_ai: 0.12,
    logodds: -2,
    verdict: "human",
    trace: { cusum: 0, n_kept: 1, rolling: -2 },
  }),
  event(2, {
    text: REDACTED_TEXT,
    p_ai: 0.9981,
    logodds: 6.2,
    verdict: "ai",
    redactions: { bearer_token: 1 },
    trace: { cusum: 9.1, n_kept: 6, rolling: 2.1 },
  }),
  event(3, {
    text: "  ",
    scoring: "not_scored",
    reason: "masked",
    trace: { cusum: 9.1, n_kept: 6, rolling: 2.1 },
  }),
];

export const EVENT_PAGE: S["EventPage"] = {
  command_thresholds: THRESHOLDS,
  items: EVENTS,
  next_after_seq: null,
  release: RELEASE,
};

export const MODEL: S["ModelStatus"] = {
  alerts_enabled: true,
  queue: { failed: 0, oldest_queued_age_s: 4, queued: 3, running: 1 },
  release: RELEASE,
  worker: {
    heartbeat_age_s: 2,
    matches_release: true,
    model_loaded: true,
    release_tag: RELEASE.tag,
    runtime: "onnx-cpu",
    status: "ok",
    workers: 1,
  },
};

export const HOST: S["Host"] = {
  capture_stats: {},
  cause: "Reporting normally.",
  clock_skew_s: null,
  created_at: T0,
  enrollment_token: { status: "none" },
  first_seen_at: T0,
  health: { conditions: [], status: "healthy" },
  host_token: { status: "active" },
  id: SUMMARY.host.id,
  kind: "sensor",
  last_seen_at: T0,
  last_session_at: T0,
  late_redactions: 0,
  n_sessions: 12,
  name: "lab-vm-1",
  open_alerts: 1,
  scrub_budget_refusals: 0,
  scrub_timeouts: 0,
  scrubber_version: "scrub-3",
  sensor_version: "0.3.0",
  state: "healthy",
  status: "active",
  unresolved_causes: 0,
};

/** Eight commands so the alert's trigger (7) is on the strip; only 1-3 have timeline rows. */
export const STRIP: S["Strip"] = {
  items: (
    [
      "unlikely",
      "very_likely",
      "not_scored",
      "unclear",
      "very_likely",
      "very_likely",
      "very_likely",
      "very_likely",
    ] as const
  ).map((band, i) => ({
    band,
    seq: i + 1,
    trace: i === 0 ? { cusum: 0, n_kept: 1, rolling: -2 } : { cusum: 9.1, n_kept: 6, rolling: 2.1 },
  })),
  truncated: false,
};

/** Signed in plus the header's model chip and a default strip; add screen handlers with `server.use`. */
export function signedIn(role: "analyst" | "admin" = "analyst") {
  return [
    http.get("/api/v1/auth/session", () =>
      HttpResponse.json({ ...SESSION, user: { ...SESSION.user, role } }),
    ),
    http.get("/api/v1/model", () => HttpResponse.json(MODEL)),
    http.get("/api/v1/sessions/:id/strip", () => HttpResponse.json(STRIP)),
    http.get("/api/v1/users/assignable", () =>
      HttpResponse.json({
        items: [
          { id: SESSION.user.id, email: SESSION.user.email },
          { id: "u2", email: "ben@lab.example" },
        ],
      }),
    ),
  ];
}

export const alertPage = (
  items: S["AlertItem"][],
  newCount = items.length,
  counts: S["OpenAlertCounts"] = {
    severity: { high: 0, info: 0, low: 0, medium: 0 },
    status: { new: 0, triaged: 0 },
    total: 0,
  },
): S["AlertPage"] => ({
  counts,
  items,
  new_count: newCount,
  next_cursor: null,
  release: RELEASE,
});

export const sessionPage = (items: S["SessionSummary"][]): S["SessionPage"] => ({
  items,
  next_cursor: null,
  release: RELEASE,
  scan_truncated: false,
});

// Detection policy (Settings → Detection).
const BANDS = [0.25, 0.5, 1];

export const BALANCED_VALUES: S["PolicyValues"] = {
  k: 10,
  n_min: 5,
  T_R: -0.892191,
  h: 20.203121,
  kappa: 0.828125,
  bands: BANDS,
  rolling: true,
  cusum: true,
  scrub_evasion: true,
};

const METRICS = (delay: number, handoff: number): S["PresetMetrics"] => ({
  alert_delay_commands: delay,
  detection_with_half_human_looking_commands: 0.98,
  dev_ai_sessions_alerting_share: 0.99,
  dev_exercise_humans_alerting: { alerted: 0, n: 26 },
  false_alarm_estimate: { developer_like: 0.21 },
  handoff_delay_commands: handoff,
});

export const PRESETS: S["PresetInfo"][] = [
  {
    name: "sensitive",
    label: "Sensitive",
    one_liner:
      "Flags possible AI activity after about 3 commands. Catches more, but expect more alerts to review.",
    basis: "estimated",
    values: { ...BALANCED_VALUES, n_min: 3, T_R: -2, h: 10 },
    metrics: METRICS(3, 2),
  },
  {
    name: "balanced",
    label: "Balanced",
    one_liner: "The setting the model was tuned with: alerts after about 5 commands.",
    basis: "calibrated",
    values: BALANCED_VALUES,
    metrics: METRICS(5, 3),
  },
  {
    name: "conservative",
    label: "Conservative",
    one_liner: "Waits for about 10 commands and stronger evidence before alerting.",
    basis: "estimated",
    values: { ...BALANCED_VALUES, k: 20, n_min: 10, T_R: 0, h: 40 },
    metrics: METRICS(10, 5),
  },
];

export const ACTIVE_POLICY: S["ActivePolicy"] = {
  activated_at: "2026-10-26T09:00:00Z",
  activated_by: "admin@lab.example",
  active: true,
  base_calibration_hash: CALIBRATION.calibration_hash,
  basis: "calibrated",
  created_at: "2026-10-26T09:00:00Z",
  created_by: "admin@lab.example",
  id: 1,
  kind: "preset",
  name: "Balanced",
  note: "Initial setting",
  policy_hash: "ab12cd34ef56ab12cd34ef56",
  preset: "balanced",
  scope: "global",
  group_id: null,
  state: "stored",
  values: BALANCED_VALUES,
  version: 1,
};

export const POLICY_OVERVIEW: S["PolicyOverview"] = {
  active: ACTIVE_POLICY,
  advanced_one_liner:
    "Set each number yourself. Use the preview to see how past sessions would have been handled.",
  calibration_hash: CALIBRATION.calibration_hash,
  group: null,
  inherited: false,
  footnote:
    "All settings are early estimates based on limited test data. Check the preview before saving.",
  notes: [],
  presets: PRESETS,
  presets_hash: "f00d",
  preview_default_days: 30,
  preview_max_days: 90,
  release_tag: RELEASE.tag,
};

export const POLICY_VERSION: S["PolicyVersion"] = {
  ...ACTIVE_POLICY,
  version: 1,
};

export const POLICY_HISTORY: S["PolicyHistory"] = { items: [POLICY_VERSION] };

export const IMPACT: S["Impact"] = {
  added: { count: 4, example_session_ids: [11, 12] },
  candidate: { by_severity: { high: 1, info: 0, low: 2, medium: 4 }, total: 7 },
  changed_verdicts: {
    added: { agent: 1, human: 1, mixed: 0, unmarked: 2 },
    removed: { agent: 0, human: 0, mixed: 0, unmarked: 1 },
  },
  compared: 40,
  days: 30,
  elapsed_ms: 120,
  excluded: { closed: 1, held: 2, scoring: 0 },
  median_delay_commands: { candidate: 4, now: 5 },
  now: { by_severity: { high: 1, info: 0, low: 1, medium: 1 }, total: 3 },
  removed: { count: 1, example_session_ids: [13] },
  session_cap: 5000,
  sessions_evaluated: 40,
  sessions_in_window: 40,
  since: "2026-09-25T10:00:00Z",
  truncated: false,
  truncated_reason: null,
};

export const PREVIEW_RESULT: S["PreviewResult"] = {
  acknowledgements_required: [],
  candidate: PRESETS[0]!.values,
  candidate_kind: "preset",
  errors: [],
  impact: IMPACT,
  impact_warnings: [],
  valid: true,
  warnings: [],
};

export function detectionHandlers(overview: S["PolicyOverview"] = POLICY_OVERVIEW) {
  return [
    http.get("/api/v1/detection/policy", () => HttpResponse.json(overview)),
    http.get("/api/v1/detection/policy/history", () => HttpResponse.json(POLICY_HISTORY)),
  ];
}

export const OVERVIEW: S["Overview"] = {
  alerts: {
    severity: { high: 2, info: 0, low: 1, medium: 3 },
    status: { new: 4, triaged: 2 },
    total: 6,
  },
  attention: [
    {
      assigned_to_you: false,
      at: T0,
      id: ALERT_REF.id,
      severity: "high",
      title: "AI agent activity on lab-vm-1",
      type: "alert",
    },
    {
      assigned_to_you: false,
      at: T0,
      id: HOST.id,
      severity: null,
      title: "lab-vm-2 stopped reporting",
      type: "host",
    },
  ],
  detection: {
    alerts_enabled: true,
    failed_jobs: 0,
    heartbeat_age_s: 4,
    model: { fake: false, provisional: true, runtime: "onnx-cpu", tag: RELEASE.tag },
    oldest_queued_age_s: null,
    policy: { kind: "preset", name: "Balanced", version: 1 },
    queue_backlog: 0,
    reason: null,
    worker: "running",
  },
  generated_at: "2026-10-28T09:30:00Z",
  hosts: { disabled: 0, pending: 1, reporting: 3, silent: 1, test: 2, total: 5 },
  include_test: false,
  likelihood: { ai_like_margin: 0, very_likely_margin: 1 },
  suppressed_sessions_7d: 0,
  sessions: {
    last_30d: { ai_like: 20, human_like: 90, too_short: 12, unclear: 8 },
    last_7d: { ai_like: 7, human_like: 31, too_short: 4, unclear: 2 },
  },
  trend: Array.from({ length: 14 }, (_, i) => ({
    ai_like: i % 3,
    alerts_opened: i === 12 ? 2 : 0,
    date: `2026-10-${String(15 + i).padStart(2, "0")}`,
    human_like: 2 + (i % 4),
    too_short: i % 2,
    unclear: i % 2,
  })),
};

export const overviewHandler = (overview: S["Overview"] = OVERVIEW) =>
  http.get("/api/v1/overview", () => HttpResponse.json(overview));

// Host groups and suppression rules (Settings).
export const GROUP: S["HostGroup"] = {
  created_at: T0,
  created_by: "admin@lab.example",
  description: "Public web tier",
  id: "g0000000-0000-4000-8000-000000000001",
  n_hosts: 2,
  name: "web-servers",
  override: null,
};

export const GROUP_EMPTY: S["HostGroup"] = {
  ...GROUP,
  description: "",
  id: "g0000000-0000-4000-8000-000000000002",
  n_hosts: 0,
  name: "scratch",
  override: { kind: "preset", name: "Conservative", version: 2 },
};

export const groupsHandler = (items: S["HostGroup"][] = [GROUP, GROUP_EMPTY]) =>
  http.get("/api/v1/host-groups", () => HttpResponse.json({ items }));

const DAY = 86_400_000;
const inDays = (d: number) => new Date(Date.now() + d * DAY).toISOString();

export const RULE: S["rogue_server__api__suppressions__schema__Rule"] = {
  active: true,
  created_at: T0,
  created_by: "admin@lab.example",
  effect: "suppress",
  enabled: true,
  expires_at: inDays(12),
  group: null,
  hit_count: 14,
  host: { id: HOST.id, name: "web-01" },
  id: "r0000000-0000-4000-8000-000000000001",
  last_hit_at: new Date(Date.now() - 3 * 3_600_000).toISOString(),
  name: "Ansible runs",
  pattern: "ansible",
  pattern_kind: "contains",
  reason: "Nightly config management",
  uid: 1000,
};

export const RULE_EXPIRED: S["rogue_server__api__suppressions__schema__Rule"] = {
  ...RULE,
  active: false,
  effect: "lower",
  expires_at: inDays(-3),
  group: { id: GROUP.id, name: GROUP.name },
  hit_count: 0,
  host: null,
  id: "r0000000-0000-4000-8000-000000000002",
  last_hit_at: null,
  name: "Old backup job",
  pattern: "rsync -a",
  pattern_kind: "prefix",
  reason: "Backups before the migration",
  uid: null,
};

export const rulesHandler = (items = [RULE, RULE_EXPIRED]) =>
  http.get("/api/v1/suppressions", () => HttpResponse.json({ items }));

export const MAIL_OFF: S["Status"] = {
  configured: false,
  counts: { failed: 0, queued: 0, sent: 0, skipped: 0 },
  from_address: null,
  host: null,
  last_error: null,
  last_error_text: null,
  last_failed_at: null,
  last_sent_at: null,
  max_per_rule_hour: 10,
  port: null,
  security: null,
  window_hours: 24,
};

export const MAIL_ON: S["Status"] = {
  ...MAIL_OFF,
  configured: true,
  counts: { failed: 2, queued: 0, sent: 11, skipped: 1 },
  from_address: "rogue@lab.example",
  host: "smtp.lab.example",
  last_error: "connect_failed",
  last_error_text: "Couldn't connect to the mail server",
  last_failed_at: new Date(Date.now() - 2 * 3_600_000).toISOString(),
  last_sent_at: new Date(Date.now() - 600_000).toISOString(),
  port: 587,
  security: "starttls",
};

export const MAIL_RULE: S["rogue_server__api__notifications__schema__Rule"] = {
  created_at: T0,
  created_by: "admin@lab.example",
  digest_hour: 8,
  enabled: true,
  events: ["opened", "severity_raised", "reopened"],
  group: null,
  id: "n0000000-0000-4000-8000-000000000001",
  include_commands: false,
  min_severity: "medium",
  mode: "immediate",
  name: "SOC on call",
  recipients: ["a@lab.example", "b@lab.example", "c@lab.example", "d@lab.example"],
  updated_at: T0,
};

export const MAIL_RULE_DIGEST: S["rogue_server__api__notifications__schema__Rule"] = {
  ...MAIL_RULE,
  digest_hour: 7,
  enabled: false,
  events: ["opened"],
  group: { id: GROUP.id, name: GROUP.name },
  id: "n0000000-0000-4000-8000-000000000002",
  min_severity: "high",
  mode: "daily_digest",
  name: "Web digest",
  recipients: ["lead@lab.example"],
};

export const DELIVERY: S["Delivery"] = {
  alert_id: ALERT_REF.id,
  attempts: 1,
  created_at: T0,
  event: "opened",
  host: "lab-vm-1",
  id: "d0000000-0000-4000-8000-000000000001",
  error_text: null,
  kind: "alert",
  last_error: null,
  mode: "immediate",
  recipient: null,
  rule: { id: MAIL_RULE.id, name: MAIL_RULE.name },
  sent_at: T0,
  severity: "high",
  status: "sent",
  status_text: "Sent",
  title: "Possible AI agent on lab-vm-1",
};

export const DELIVERY_FAILED: S["Delivery"] = {
  ...DELIVERY,
  attempts: 3,
  host: "lab-vm-2",
  id: "d0000000-0000-4000-8000-000000000002",
  error_text: "Couldn't connect to the mail server",
  last_error: "connect_failed",
  sent_at: null,
  severity: "medium",
  status: "failed",
  status_text: "Failed",
  title: "Possible AI agent on lab-vm-2",
};

export const DELIVERY_TEST: S["Delivery"] = {
  ...DELIVERY,
  alert_id: null,
  event: null,
  host: null,
  id: "d0000000-0000-4000-8000-000000000003",
  kind: "test",
  recipient: "ana@lab.example",
  severity: null,
  title: "Test email",
};

export const mailHandlers = (
  status: S["Status"] = MAIL_ON,
  rules = [MAIL_RULE, MAIL_RULE_DIGEST],
  deliveries = [DELIVERY, DELIVERY_FAILED, DELIVERY_TEST],
) => [
  http.get("/api/v1/notifications/status", () => HttpResponse.json(status)),
  http.get("/api/v1/notifications/rules", () => HttpResponse.json({ items: rules })),
  http.get("/api/v1/notifications/deliveries", () =>
    HttpResponse.json({ items: deliveries, next_cursor: null }),
  ),
];

// Users (Settings → Users). `signedIn("admin")` is USER_ME.
const user = (u: Partial<S["UserItem"]> & Pick<S["UserItem"], "id" | "email">): S["UserItem"] => ({
  created_at: T0,
  disabled: false,
  last_login_at: T0,
  locked: false,
  must_change_password: false,
  role: "analyst",
  status: "active",
  ...u,
});

export const USER_ME = user({ id: "u1", email: "ana@lab.example", role: "admin" });
export const USER_BEN = user({ id: "u2", email: "ben@lab.example" });
export const USER_LOCKED = user({
  id: "u3",
  email: "locked@lab.example",
  locked: true,
  status: "locked",
});
export const USER_DISABLED = user({
  id: "u4",
  email: "gone@lab.example",
  disabled: true,
  last_login_at: null,
  status: "disabled",
});
export const USER_NEW = user({
  id: "u5",
  email: "new@lab.example",
  last_login_at: null,
  must_change_password: true,
  status: "must_change_password",
});
export const USERS = [USER_ME, USER_BEN, USER_LOCKED, USER_DISABLED, USER_NEW];

export const usersHandler = (items = USERS) =>
  http.get("/api/v1/users", () => HttpResponse.json({ items }));

// Audit log (Settings → Audit log).
export const audit = (a: Partial<S["AuditItem"]> & Pick<S["AuditItem"], "id">): S["AuditItem"] => ({
  action: "user.created",
  actor_email: "ana@lab.example",
  actor_id: "u1",
  actor_type: "user",
  detail: {},
  ip: "10.0.0.5",
  summary: "Created user (role analyst)",
  target_id: "u2",
  target_label: "ben@lab.example",
  target_type: "user",
  when: T0,
  ...a,
});

export const AUDIT_ITEMS = [
  audit({ id: 3 }),
  audit({
    id: 2,
    action: "alert.status",
    summary: "Changed alert status (from open; to in_review)",
    target_type: "alert",
    target_id: "a1b2c3d4-0000-4000-8000-000000000000",
    target_label: null,
    when: "2026-10-25T09:00:00Z",
  }),
  audit({
    id: 1,
    action: "host.enrolled",
    actor_type: "host",
    actor_id: "h1",
    actor_email: null,
    ip: null,
    summary: "Sensor enrolled",
    target_type: "host",
    target_id: "h1",
    target_label: "lab-01",
    when: "2026-10-25T08:00:00Z",
  }),
];
