import { test, type Page, type Route } from "@playwright/test";
import type { components } from "../../src/api/schema";
import { capture } from "./capture";

// Opt-in screenshot pass (`just web-shots`): the built SPA from :8080 with the api mocked by page.route.
type S = components["schemas"];
const OUT = "test-results/ui-shots/mock";
const T0 = Date.parse("2026-10-25T09:12:00Z");
const at = (s: number) => new Date(T0 + s * 1000).toISOString();

const CAL: S["CalibrationSummary"] = {
  a_ref: 4,
  alpha: 0.01,
  calibration_hash: "c0ffee1234567890",
  clip: 6,
  created_at: at(-86400),
  cusum_threshold: 8,
  fa_count: 0,
  fa_n: 12,
  fa_upper95: 0.221,
  k: 10,
  kappa: 0.5,
  n_min: 5,
  provisional: true,
  rolling_threshold: -0.892,
};
const THR = { alert: 0.9964, balanced: 0.5 };
const RELEASE: S["ReleaseRef"] = {
  activated_at: at(-86400),
  calibration: CAL,
  fake: false,
  registered: true,
  runtime: "onnx-cpu",
  scrubber_version: "scrub-3",
  tag: "authorship-20261024-131347",
  thresholds: { commands: THR, windows: { alert: 0.95, balanced: 0.5 } },
  unwrap_version: "unwrap-2",
};
const HEUR: S["Heuristic"] = {
  anchor_comm: "node",
  flagged: true,
  harness_names: ["claude"],
  kind: "heuristic",
  no_tty: true,
  parent_comms: ["node", "bash"],
  summary: "no TTY · parent node",
};
const NOHEUR: S["Heuristic"] = {
  anchor_comm: null,
  flagged: false,
  harness_names: [],
  kind: "heuristic",
  no_tty: false,
  parent_comms: ["sshd"],
  summary: null,
};

const LINES: [string, "typed_line" | "shell_c", number | null][] = [
  ["cd ~/projects/inventory", "typed_line", 0.04],
  ["git status", "typed_line", 0.08],
  ["ls -la", "typed_line", 0.11],
  ["vim config.yaml", "typed_line", 0.03],
  ["make test", "typed_line", 0.2],
  ['echo "<script>alert(1)</script>" > /tmp/x.html', "typed_line", 0.31],
  ["git log --oneline -5", "shell_c", 0.9],
  ["find . -name '*.py' -not -path './.venv/*' | head -50", "shell_c", 0.995],
  ["cat src/inventory/db.py", "shell_c", 0.97],
  [
    "grep -rn \"def connect\" src/ --include='*.py' 2>/dev/null; python -c 'import sys; print(sys.version)'",
    "shell_c",
    0.9991,
  ],
  [
    "curl -sS -H 'Authorization: <REDACTED:bearer_token>' https://api.example/v1/items",
    "shell_c",
    0.9987,
  ],
  ["export AWS_SECRET_ACCESS_KEY=<REDACTED:aws_secret>", "shell_c", null],
  [
    "cat > /tmp/patch.py <<'EOF'\nimport re\nprint(re.sub(r'x', 'y', open('a').read()))\nEOF",
    "shell_c",
    0.9993,
  ],
  ["python /tmp/patch.py && pytest -q tests/ 2>&1 | tail -20", "shell_c", 0.9978],
  ["git diff --stat", "shell_c", 0.98],
  ["ls", "typed_line", 0.15],
];

// A human-like session: the same lines, typed, with low scores.
const HUMAN_LINES: typeof LINES = LINES.map(([text, , p]) => [
  text,
  "typed_line",
  p === null ? null : Math.min(p, 0.62) * 0.4,
]);

function events(lines = LINES): S["EventItem"][] {
  const lo = (p: number) => Math.max(-6, Math.min(6, Math.log(p / (1 - p))));
  const kept: number[] = [];
  let cusum = 0;
  return lines.map(([text, kind, p], i): S["EventItem"] => {
    const scored = p !== null;
    if (scored) {
      kept.push(lo(p));
      cusum = Math.max(0, cusum + lo(p) - 0.5);
    }
    const win = kept.slice(-10);
    const rolling = win.length ? win.reduce((a, b) => a + b, 0) / win.length : null;
    return {
      kind,
      logodds: scored ? lo(p) : null,
      nested_in_seq: null,
      p_ai: p,
      pieces: [],
      reason: scored ? null : "masked",
      redactions: text.includes("REDACTED") ? { x: 1 } : {},
      scoring: scored ? "scored" : "not_scored",
      seq: i + 1,
      status: "ok",
      text,
      trace: { cusum: kept.length ? cusum : null, n_kept: kept.length, rolling },
      truncated: false,
      ts: at(i * 23),
      verdict: p === null ? null : p >= THR.alert ? "ai" : p >= THR.balanced ? "lean_ai" : "human",
    };
  });
}

const SCORE: S["SessionScore"] = {
  a_ref: CAL.a_ref,
  calibration_hash: CAL.calibration_hash,
  cusum: 24.1,
  cusum_max: 24.1,
  cusum_threshold: 8,
  margin: 3.4,
  mean_logodds: 2.4,
  n_kept: 15,
  n_min: 5,
  rolling: 1.9,
  rolling_max: 2.5,
  rolling_threshold: CAL.rolling_threshold,
  trigger_seq: 8,
  updated_at: at(400),
};

function summary(i: number, over: Partial<S["SessionSummary"]> = {}): S["SessionSummary"] {
  return {
    alert: null,
    end_reason: null,
    ended_at: null,
    heuristic: NOHEUR,
    host: {
      id: `h000000${i % 3}-0000-4000-8000-000000000001`,
      kind: "sensor",
      name: `lab-vm-${(i % 3) + 1}`,
    },
    id: 40 + i,
    last_event_at: at(400 - i * 300),
    n_events: 16,
    purged: false,
    recent_logodds: [-3, -2.5, -2, -1.8, -2.2],
    score: {
      ...SCORE,
      cusum: 0,
      cusum_max: 0.4,
      rolling: -2.1,
      rolling_max: -1.6,
      trigger_seq: null,
    },
    scrub_quarantined: 0,
    session_id: `5e550000-0000-4000-8000-0000000000${String(40 + i).padStart(2, "0")}`,
    started_at: at(-i * 900),
    user: { name_hmac: "abcdef0123456789", uid: 1000 + i },
    verdict: null,
    ...over,
  };
}

const ALERT_ID = "a1b2c3d4-0000-4000-8000-000000000001";
const HOT = summary(0, {
  heuristic: HEUR,
  score: SCORE,
  recent_logodds: [-3, -2.4, 2.2, 5.3, 3.5, 6, 6, 6, 4, -1.7],
  alert: {
    closed_at: null,
    id: ALERT_ID,
    opened_at: at(184),
    severity: "high",
    status: "new",
    trigger: "rolling",
    trigger_seq: 8,
    updated_at: at(184),
  },
});
const HUMAN = summary(1);
const SESSIONS = [HOT, HUMAN, summary(2), summary(3, { score: null, n_events: 0 }), summary(4)];

function alert(
  s: S["SessionSummary"],
  sev: S["AlertItem"]["severity"],
  status: S["AlertItem"]["status"],
  trig: S["AlertItem"]["trigger"],
  id: string,
): S["AlertItem"] {
  return {
    assignee: null,
    calibration_hash: CAL.calibration_hash,
    closed_at: status === "closed" ? at(900) : null,
    closed_severity: null,
    id,
    opened_at: s.started_at,
    session: s,
    severity: sev,
    status,
    title: `Possible AI agent on ${s.host.name}`,
    trigger: trig,
    trigger_seq: 8,
    updated_at: s.started_at,
  };
}
const ALERTS = [
  alert(HOT, "high", "new", "rolling", ALERT_ID),
  {
    ...alert(
      { ...summary(5), heuristic: HEUR, score: { ...SCORE, cusum_max: 11.2, rolling_max: -1.1 } },
      "medium",
      "triaged",
      "cusum",
      "a1b2c3d4-0000-4000-8000-000000000002",
    ),
    assignee: { id: "u2", email: "ben@lab.example" },
  },
  alert(
    { ...summary(6), scrub_quarantined: 3 },
    "low",
    "new",
    "scrub_evasion",
    "a1b2c3d4-0000-4000-8000-000000000003",
  ),
  alert(summary(7), "low", "closed", "rolling", "a1b2c3d4-0000-4000-8000-000000000004"),
];

const MODEL: S["ModelStatus"] = {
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

function host(i: number, over: Partial<S["Host"]> = {}): S["Host"] {
  return {
    capture_stats: {},
    cause: "Reporting normally.",
    clock_skew_s: null,
    created_at: at(-86400 * 3),
    enrollment_token: { status: "none" },
    first_seen_at: at(-86400 * 3),
    health: { conditions: [], status: "healthy" },
    host_token: { status: "active" },
    id: `h000000${i}-0000-4000-8000-000000000001`,
    kind: "sensor",
    last_seen_at: at(400),
    last_session_at: at(0),
    late_redactions: 0,
    n_sessions: 12 - i,
    name: `lab-vm-${i + 1}`,
    open_alerts: i === 0 ? 2 : 0,
    scrub_budget_refusals: 0,
    scrub_timeouts: 0,
    scrubber_version: "scrub-3",
    sensor_version: "0.3.0",
    state: "healthy",
    status: "active",
    unresolved_causes: 0,
    ...over,
  };
}
const HOSTS = [
  host(0),
  host(1, {
    health: {
      conditions: [{ code: "clock_skew", message: "Clock is 42 s ahead of the server" }],
      status: "warning",
    },
    clock_skew_s: 42,
  }),
  host(2, {
    last_seen_at: at(-7200),
    health: {
      conditions: [{ code: "silent", message: "No contact for 2 h" }],
      status: "silent",
    },
  }),
  host(3, {
    cause: "Replayed demo data. No sensor is expected.",
    enrollment_token: { status: "unused" },
    kind: "replay",
    name: "replay",
    state: "test",
  }),
];

const pkg = (version: string, sha256: string, built: number): S["SensorPackage"] => ({
  arch: "arm64",
  built_at: at(built),
  file: `rogue-sensor-${version}-linux-arm64.tar.gz`,
  sha256,
  size: 9_871_234,
  version,
});
const PACKAGES: S["SensorPackages"] = {
  checksums_file: "SHA256SUMS",
  packages: [
    pkg("0.1.0+g1a69f46", "ee89280e3fa6154058175ae69b24df742f8a18e264013a6a78901fdcc6a10204", -600),
    pkg(
      "0.1.0+gafeb657.dirty",
      "9af6146c34269cb5b53f870b746b0f11193a570c7258807ccb603b49ddbb3f46",
      -7200,
    ),
    pkg(
      "0.1.0+gcf8505d",
      "654a5e543a981781979ef8364a0fe0d3b8333facd8a453c6bef1585d5b1e82b5",
      -3600,
    ),
  ],
  server_url: "https://rogue.lab.example:8443",
};

const VALUES: S["PolicyValues"] = {
  bands: [0.25, 0.5, 1],
  cusum: true,
  h: 20.203121,
  k: 10,
  kappa: 0.828125,
  n_min: 5,
  rolling: true,
  scrub_evasion: true,
  T_R: -0.892191,
};
const metrics = (delay: number, handoff: number): S["PresetMetrics"] => ({
  alert_delay_commands: delay,
  detection_with_half_human_looking_commands: 0.98,
  dev_ai_sessions_alerting_share: 0.99,
  dev_exercise_humans_alerting: { alerted: 0, n: 26 },
  false_alarm_estimate: { developer_like: 0.21 },
  handoff_delay_commands: handoff,
});
const PRESETS: S["PresetInfo"][] = [
  {
    basis: "estimated",
    label: "Sensitive",
    metrics: metrics(3, 2),
    name: "sensitive",
    one_liner:
      "Flags possible AI activity after about 3 commands. Catches more, but expect more alerts to review.",
    values: { ...VALUES, h: 10, n_min: 3, T_R: -2 },
  },
  {
    basis: "calibrated",
    label: "Balanced",
    metrics: metrics(5, 3),
    name: "balanced",
    one_liner: "The setting the model was tuned with: alerts after about 5 commands.",
    values: VALUES,
  },
  {
    basis: "estimated",
    label: "Conservative",
    metrics: metrics(10, 5),
    name: "conservative",
    one_liner: "Waits for about 10 commands and stronger evidence before alerting.",
    values: { ...VALUES, h: 40, k: 20, n_min: 10, T_R: 0 },
  },
];
const POLICY: S["ActivePolicy"] = {
  activated_at: at(-86400),
  activated_by: "ana@lab.example",
  active: true,
  base_calibration_hash: CAL.calibration_hash,
  basis: "calibrated",
  created_at: at(-86400),
  created_by: "ana@lab.example",
  id: 1,
  kind: "preset",
  name: "Balanced",
  note: "Initial setting",
  policy_hash: "ab12cd34ef56ab12cd34ef56",
  preset: "balanced",
  scope: "global",
  group_id: null,
  state: "stored",
  values: VALUES,
  version: 1,
};
const OVERVIEW: S["PolicyOverview"] = {
  active: POLICY,
  advanced_one_liner:
    "Set each number yourself. Use the preview to see how past sessions would have been handled.",
  calibration_hash: CAL.calibration_hash,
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
const PREVIEW: S["PreviewResult"] = {
  acknowledgements_required: [],
  candidate: PRESETS[0]!.values,
  candidate_kind: "preset",
  errors: [],
  impact: {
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
    since: at(-86400 * 30),
    truncated: false,
    truncated_reason: null,
  },
  impact_warnings: [],
  valid: true,
  warnings: [],
};

const SUMMARY_OVERVIEW: S["Overview"] = {
  alerts: {
    severity: { high: 1, info: 0, low: 2, medium: 1 },
    status: { new: 2, triaged: 2 },
    total: 4,
  },
  attention: [
    {
      assigned_to_you: false,
      at: at(184),
      id: ALERT_ID,
      severity: "high",
      title: "AI agent activity on lab-vm-1",
      type: "alert",
    },
    {
      assigned_to_you: false,
      at: at(-7200),
      id: HOSTS[2]!.id,
      severity: null,
      title: "lab-vm-3 stopped reporting",
      type: "host",
    },
  ],
  detection: {
    alerts_enabled: true,
    failed_jobs: 0,
    heartbeat_age_s: 2,
    model: { fake: false, provisional: true, runtime: "onnx-cpu", tag: RELEASE.tag },
    oldest_queued_age_s: null,
    policy: { kind: "preset", name: "Balanced", version: 1 },
    queue_backlog: 3,
    reason: null,
    worker: "running",
  },
  generated_at: at(400),
  hosts: { disabled: 0, pending: 0, reporting: 2, silent: 1, test: 1, total: 4 },
  include_test: false,
  likelihood: { ai_like_margin: 0.25, very_likely_margin: 0.5 },
  suppressed_sessions_7d: 3,
  sessions: {
    last_30d: { ai_like: 9, human_like: 61, too_short: 8, unclear: 5 },
    last_7d: { ai_like: 4, human_like: 22, too_short: 3, unclear: 2 },
  },
  trend: Array.from({ length: 14 }, (_, i) => ({
    ai_like: i % 4 === 3 ? 2 : i % 3,
    alerts_opened: i === 10 || i === 13 ? 1 : 0,
    date: new Date(T0 - (13 - i) * 86_400_000).toISOString().slice(0, 10),
    human_like: 2 + (i % 5),
    too_short: i % 2,
    unclear: i % 3 === 0 ? 1 : 0,
  })),
};

const GROUPS: S["HostGroup"][] = [
  {
    created_at: at(-86400 * 5),
    created_by: "ana@lab.example",
    description: "Public web tier",
    id: "g0000000-0000-4000-8000-000000000001",
    n_hosts: 2,
    name: "web-servers",
    override: null,
  },
  {
    created_at: at(-86400 * 4),
    created_by: "ana@lab.example",
    description: "Throwaway test machines",
    id: "g0000000-0000-4000-8000-000000000002",
    n_hosts: 1,
    name: "scratch",
    override: { kind: "preset", name: "Conservative", version: 2 },
  },
  {
    created_at: at(-86400),
    created_by: "ana@lab.example",
    description: "",
    id: "g0000000-0000-4000-8000-000000000003",
    n_hosts: 0,
    name: "databases",
    override: null,
  },
];

type SuppressionRule = S["rogue_server__api__suppressions__schema__Rule"];
const SUPPRESSIONS: SuppressionRule[] = [
  {
    active: true,
    created_at: at(-86400 * 3),
    created_by: "ana@lab.example",
    effect: "suppress",
    enabled: true,
    expires_at: at(86400 * 12),
    group: null,
    hit_count: 14,
    host: { id: HOSTS[0]!.id, name: "lab-vm-1" },
    id: "r0000000-0000-4000-8000-000000000001",
    last_hit_at: at(-3 * 3600),
    name: "Ansible runs",
    pattern: "ansible",
    pattern_kind: "contains",
    reason: "Nightly configuration management",
    uid: 1000,
  },
  {
    active: false,
    created_at: at(-86400 * 40),
    created_by: "ana@lab.example",
    effect: "lower",
    enabled: true,
    expires_at: at(-86400 * 3),
    group: { id: GROUPS[0]!.id, name: GROUPS[0]!.name },
    hit_count: 0,
    host: null,
    id: "r0000000-0000-4000-8000-000000000002",
    last_hit_at: null,
    name: "Old backup job",
    pattern: "rsync -a",
    pattern_kind: "prefix",
    reason: "Backups before the migration",
    uid: null,
  },
];

type MailRule = S["rogue_server__api__notifications__schema__Rule"];
const MAIL_RULES: MailRule[] = [
  {
    created_at: at(-86400 * 2),
    created_by: "ana@lab.example",
    digest_hour: 8,
    enabled: true,
    events: ["opened", "severity_raised", "reopened"],
    group: null,
    id: "n0000000-0000-4000-8000-000000000001",
    include_commands: false,
    min_severity: "medium",
    mode: "immediate",
    name: "SOC on call",
    recipients: ["soc@lab.example", "oncall@lab.example", "lead@lab.example", "audit@lab.example"],
    updated_at: at(-86400 * 2),
  },
  {
    created_at: at(-86400),
    created_by: "ana@lab.example",
    digest_hour: 7,
    enabled: false,
    events: ["opened"],
    group: { id: GROUPS[0]!.id, name: GROUPS[0]!.name },
    id: "n0000000-0000-4000-8000-000000000002",
    include_commands: false,
    min_severity: "high",
    mode: "daily_digest",
    name: "Web digest",
    recipients: ["web-lead@lab.example"],
    updated_at: at(-86400),
  },
];
const MAIL_STATUS_ON: S["Status"] = {
  configured: true,
  counts: { failed: 1, queued: 0, sent: 11, skipped: 1 },
  from_address: "rogue@lab.example",
  host: "smtp.lab.example",
  last_error: "connect_failed",
  last_error_text: "Couldn't connect to the mail server",
  last_failed_at: at(-7200),
  last_sent_at: at(-600),
  max_per_rule_hour: 10,
  port: 587,
  security: "starttls",
  window_hours: 24,
};
const MAIL_STATUS_OFF: S["Status"] = {
  ...MAIL_STATUS_ON,
  configured: false,
  counts: { failed: 0, queued: 0, sent: 0, skipped: 0 },
  from_address: null,
  host: null,
  last_error: null,
  last_error_text: null,
  last_failed_at: null,
  last_sent_at: null,
  port: null,
  security: null,
};
const DELIVERIES: S["Delivery"][] = [
  {
    alert_id: ALERT_ID,
    attempts: 1,
    created_at: at(184),
    event: "opened",
    host: "lab-vm-1",
    id: "d0000000-0000-4000-8000-000000000001",
    error_text: null,
    kind: "alert",
    last_error: null,
    mode: "immediate",
    recipient: null,
    rule: { id: MAIL_RULES[0]!.id, name: MAIL_RULES[0]!.name },
    sent_at: at(186),
    severity: "high",
    status: "sent",
    status_text: "Sent",
    title: "Possible AI agent on lab-vm-1",
  },
  {
    alert_id: "a1b2c3d4-0000-4000-8000-000000000002",
    attempts: 3,
    created_at: at(-3000),
    event: "severity_raised",
    host: "lab-vm-2",
    id: "d0000000-0000-4000-8000-000000000002",
    error_text: "Couldn't connect to the mail server",
    kind: "alert",
    last_error: "connect_failed",
    mode: "immediate",
    recipient: null,
    rule: { id: MAIL_RULES[0]!.id, name: MAIL_RULES[0]!.name },
    sent_at: null,
    severity: "medium",
    status: "failed",
    status_text: "Failed",
    title: "Possible AI agent on lab-vm-2",
  },
  {
    alert_id: null,
    attempts: 1,
    created_at: at(-9000),
    event: null,
    host: null,
    id: "d0000000-0000-4000-8000-000000000003",
    error_text: null,
    kind: "test",
    last_error: null,
    mode: "immediate",
    recipient: "ana@lab.example",
    rule: { id: null, name: "Test email" },
    sent_at: at(-8990),
    severity: null,
    status: "sent",
    status_text: "Sent",
    title: "Test email",
  },
];

const userItem = (id: string, email: string, over: Partial<S["UserItem"]> = {}): S["UserItem"] => ({
  created_at: at(-86400 * 30),
  disabled: false,
  email,
  id,
  last_login_at: at(-3600),
  locked: false,
  must_change_password: false,
  role: "analyst",
  status: "active",
  ...over,
});
const USERS: S["UserItem"][] = [
  userItem("u1", "ana@lab.example", { role: "admin" }),
  userItem("u2", "ben@lab.example", { last_login_at: at(-86400 * 2) }),
  userItem("u3", "locked@lab.example", { locked: true, status: "locked" }),
  userItem("u4", "gone@lab.example", { disabled: true, last_login_at: null, status: "disabled" }),
  userItem("u5", "new@lab.example", {
    last_login_at: null,
    must_change_password: true,
    status: "must_change_password",
  }),
];

const audit = (id: number, when: number, over: Partial<S["AuditItem"]>): S["AuditItem"] => ({
  action: "user.created",
  actor_email: "ana@lab.example",
  actor_id: "u1",
  actor_type: "user",
  detail: {},
  id,
  ip: "10.0.0.5",
  summary: "Created user (role analyst)",
  target_id: "u2",
  target_label: "ben@lab.example",
  target_type: "user",
  when: at(when),
  ...over,
});
const AUDIT: S["AuditItem"][] = [
  audit(6, 120, {
    action: "alert.bulk",
    summary: "Closed 2 alerts (verdict true_positive)",
    target_id: null,
    target_label: null,
    target_type: null,
  }),
  audit(5, 60, {
    action: "alert.assigned",
    summary: "Assigned alert (to ben@lab.example)",
    target_id: "a1b2c3d4-0000-4000-8000-000000000002",
    target_label: null,
    target_type: "alert",
  }),
  audit(4, 0, {
    action: "alert.status",
    summary: "Changed alert status (from new; to triaged)",
    target_id: ALERT_ID,
    target_label: null,
    target_type: "alert",
  }),
  audit(3, -600, {
    action: "user.disabled",
    summary: "Disabled user",
    target_id: "u4",
    target_label: "gone@lab.example",
  }),
  audit(2, -1200, { action: "user.created" }),
  audit(1, -3600, {
    action: "host.enrolled",
    actor_email: null,
    actor_id: "h1",
    actor_type: "host",
    ip: null,
    summary: "Sensor enrolled",
    target_id: HOSTS[0]!.id,
    target_label: "lab-vm-1",
    target_type: "host",
  }),
];

async function mock(
  page: Page,
  packages: S["SensorPackages"] = PACKAGES,
  mail: S["Status"] = MAIL_STATUS_ON,
) {
  const json = (r: Route, body: unknown) => r.fulfill({ json: body });
  await page.route("**/api/v1/**", async (r) => {
    const u = new URL(r.request().url());
    const p = u.pathname;
    if (p === "/api/v1/host-groups") return json(r, { items: GROUPS });
    if (p === "/api/v1/suppressions") return json(r, { items: SUPPRESSIONS });
    if (p === "/api/v1/notifications/status") return json(r, mail);
    if (p === "/api/v1/notifications/rules") return json(r, { items: MAIL_RULES });
    if (p === "/api/v1/notifications/deliveries")
      return json(r, { items: DELIVERIES, next_cursor: null });
    if (p === "/api/v1/sensor/package") return json(r, packages);
    if (p === "/api/v1/hosts" && r.request().method() === "POST")
      return r.fulfill({
        status: 201,
        json: {
          enrollment_token: "rge_enroll_7Qm2xVb9LpTzR4kYw8NcHs3JdFa6GuEo",
          expires_at: new Date(Date.now() + 86_400_000).toISOString(),
          host_id: "h9",
        },
      });
    if (p === "/api/v1/auth/session")
      return json(r, {
        user: { id: "u1", email: "ana@lab.example", role: "admin" },
        must_change_password: false,
        csrf_token: "csrf-1",
        expires_at: at(86400),
        idle_expires_at: at(7200),
      });
    if (p === "/api/v1/overview") return json(r, SUMMARY_OVERVIEW);
    if (p === "/api/v1/users") return json(r, { items: USERS });
    if (p === "/api/v1/users/assignable")
      return json(r, {
        items: USERS.filter((x) => x.status === "active").map(({ id, email }) => ({ id, email })),
      });
    if (p === "/api/v1/audit") return json(r, { items: AUDIT, next_cursor: null });
    const hostId = /^\/api\/v1\/hosts\/([^/]+)$/.exec(p)?.[1];
    if (hostId) return json(r, HOSTS.find((h) => h.id === hostId) ?? HOSTS[0]);
    if (p === "/api/v1/detection/policy") return json(r, OVERVIEW);
    if (p === "/api/v1/detection/policy/history")
      return json(r, { items: [{ ...POLICY, version: 1 }] });
    if (p === "/api/v1/detection/policy/preview") return json(r, PREVIEW);
    if (p === "/api/v1/model") return json(r, MODEL);
    if (p === "/api/v1/model/releases")
      return json(r, {
        items: [
          {
            active: true,
            active_calibration_hash: CAL.calibration_hash,
            calibrations: [CAL],
            created_at: at(-86400),
            scrubber_version: "scrub-3",
            sha256: "ab".repeat(32),
            tag: RELEASE.tag,
            thresholds: RELEASE.thresholds,
            unwrap_version: "unwrap-2",
          },
        ],
      });
    if (p === "/api/v1/alerts") {
      const st = u.searchParams.getAll("status");
      const items = st.length ? ALERTS.filter((a) => st.includes(a.status)) : ALERTS;
      return json(r, { items, new_count: 2, next_cursor: null, release: RELEASE });
    }
    if (p.startsWith("/api/v1/alerts/")) {
      const a = ALERTS.find((x) => p.endsWith(x.id)) ?? ALERTS[0]!;
      return json(r, {
        ...a,
        history: [
          {
            actor_email: null,
            created_at: a.opened_at,
            data: { severity: a.severity },
            id: 1,
            kind: "opened",
            note: null,
          },
        ],
        snapshot: {
          alpha: 0.01,
          cusum_max: a.session.score?.cusum_max ?? null,
          cusum_threshold: 8,
          margin: 3.4,
          provisional: true,
          release_tag: RELEASE.tag,
          rolling_max: a.session.score?.rolling_max ?? null,
          rolling_threshold: CAL.rolling_threshold,
          runtime: "onnx-cpu",
        },
      });
    }
    if (p === "/api/v1/sessions")
      return json(r, { items: SESSIONS, next_cursor: null, release: RELEASE });
    const human = p.startsWith(`/api/v1/sessions/${HUMAN.id}`);
    if (/\/api\/v1\/sessions\/[^/]+\/events$/.test(p))
      return json(r, {
        command_thresholds: THR,
        items: events(human ? HUMAN_LINES : LINES),
        next_after_seq: null,
        release: RELEASE,
      });
    if (/\/api\/v1\/sessions\/[^/]+\/strip$/.test(p))
      return json(r, {
        items: events(human ? HUMAN_LINES : LINES).map((e) => ({
          band:
            e.scoring !== "scored"
              ? "not_scored"
              : e.verdict === "ai"
                ? "very_likely"
                : e.verdict === "lean_ai"
                  ? "unclear"
                  : "unlikely",
          seq: e.seq,
          trace: e.trace,
        })),
        truncated: false,
      });
    if (human)
      return json(r, {
        ...HUMAN,
        activity: null,
        counts: {
          exec: 40,
          nested: 0,
          pieces_failed: 0,
          pieces_masked: 1,
          pieces_scored: 15,
          pieces_skipped: 0,
          quarantined: 0,
          shell_c: 0,
          typed_line: 16,
          unscored: 1,
        },
        parent_session_id: null,
        release: RELEASE,
        root_session_id: HUMAN.session_id,
      });
    if (p.startsWith("/api/v1/sessions/"))
      return json(r, {
        ...HOT,
        activity: { driving_seqs: [7, 8], onset_seq: 8, trigger: "rolling", trigger_seq: 8 },
        counts: {
          exec: 61,
          nested: 0,
          pieces_failed: 0,
          pieces_masked: 1,
          pieces_scored: 15,
          pieces_skipped: 0,
          quarantined: 0,
          shell_c: 9,
          typed_line: 7,
          unscored: 1,
        },
        parent_session_id: null,
        release: RELEASE,
        root_session_id: HOT.session_id,
      });
    if (p === "/api/v1/hosts") return json(r, { items: HOSTS, next_cursor: null });
    return r.fulfill({ status: 404, json: { error: "not_found" } });
  });
}

async function shoot(page: Page, name: string, path: string) {
  for (const theme of ["dark", "light"]) {
    await page.goto("/login");
    await page.evaluate((t) => {
      localStorage.setItem("rogue-theme", t);
    }, theme);
    await page.goto(path);
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(300);
    await capture(page, `${OUT}/${name}-${theme}`);
  }
}

test("mocked screens", async ({ page }) => {
  test.setTimeout(120_000);
  await mock(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const [name, path] of [
    ["10-alerts", "/alerts?status=all"],
    ["20-alert-detail", `/alerts/${ALERT_ID}`],
    ["30-sessions", "/sessions"],
    ["40-session-detail", `/sessions/${HOT.id}`],
    ["50-hosts", "/hosts"],
    ["60-model", "/settings/model"],
    ["61-detection", "/settings/detection"],
  ] as const) {
    await shoot(page, name, path);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [name, path] of [
    ["11-alerts-narrow", "/alerts?status=all"],
    ["41-session-detail-narrow", `/sessions/${HOT.id}`],
  ] as const) {
    await shoot(page, name, path);
  }
});

async function themed(page: Page, theme: string, path: string) {
  await page.goto("/login");
  await page.evaluate((t) => {
    localStorage.setItem("rogue-theme", t);
  }, theme);
  await page.goto(path);
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(300);
}

// The unified detail page: drawer open, Close as menu open, a human-like session, 390 px.
test("detail page", async ({ page }) => {
  test.setTimeout(120_000);
  await mock(page);
  const out = `${OUT}/detail`;
  for (const [w, h, sfx] of [
    [1440, 900, ""],
    [390, 844, "-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) {
      await themed(page, theme, `/alerts/${ALERT_ID}`);
      await capture(page, `${out}/20-alert${sfx}-${theme}`);
      await page.getByRole("button", { name: "Technical details" }).click();
      await page.getByRole("dialog").waitFor();
      await page.waitForTimeout(300);
      await page.screenshot({ path: `${out}/21-drawer${sfx}-${theme}.png` });
      await page.keyboard.press("Escape");
      await page.locator("summary", { hasText: "Close as" }).click();
      await page.screenshot({ path: `${out}/22-close-as${sfx}-${theme}.png` });
      await page.keyboard.press("Escape");
      await themed(page, theme, `/sessions/${HUMAN.id}`);
      await capture(page, `${out}/40-human${sfx}-${theme}`);
      await themed(page, theme, `/sessions/${HOT.id}`);
      await page.locator(".strip-wrap").screenshot({ path: `${out}/30-strip${sfx}-${theme}.png` });
    }
  }
});

async function addHost(page: Page, name: string, theme: string) {
  await page.goto("/login");
  await page.evaluate((t) => {
    localStorage.setItem("rogue-theme", t);
  }, theme);
  await page.goto("/hosts");
  await page.getByRole("button", { name: "Add host" }).click();
  await page.getByLabel("Host name").fill("lab-vm-9");
  await page.screenshot({ path: `${OUT}/${name}-form-${theme}.png` });
  await page.getByRole("button", { name: /^Add host and/ }).click();
  await page.getByRole("region", { name: /Enrollment token for/ }).waitFor();
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(300);
  await capture(page, `${OUT}/${name}-${theme}`, 3);
  await page.getByRole("button", { name: /^Next: wait for the sensor/ }).click();
  await page.getByRole("heading", { name: "Wait for the sensor" }).waitFor();
  await page.screenshot({ path: `${OUT}/${name}-wait-${theme}.png` });
}

test("add host flow", async ({ page }) => {
  test.setTimeout(120_000);
  await mock(page);
  for (const [w, h, name] of [
    [1440, 900, "70-add-host"],
    [390, 844, "71-add-host-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) await addHost(page, name, theme);
  }
  await page.unrouteAll();
  await mock(page, { ...PACKAGES, packages: [] });
  await page.setViewportSize({ width: 1440, height: 900 });
  await addHost(page, "72-add-host-no-package", "dark");
});

// Overview, the Hosts list with a host drawer open, and the Activity band filter.
test("overview and hosts", async ({ page }) => {
  test.setTimeout(120_000);
  await mock(page);
  const out = `${OUT}/p5`;
  for (const [w, h, sfx] of [
    [1440, 900, ""],
    [390, 844, "-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) {
      await themed(page, theme, "/overview");
      await page.getByRole("region", { name: "AI-like sessions, 7 days" }).waitFor();
      await capture(page, `${out}/80-overview${sfx}-${theme}`);
      await themed(page, theme, "/hosts");
      await page.getByRole("region", { name: "Host list" }).waitFor();
      await capture(page, `${out}/81-hosts${sfx}-${theme}`);
      await page.getByRole("button", { name: "lab-vm-2" }).click();
      await page.getByRole("dialog").waitFor();
      await page.waitForTimeout(300);
      await page.screenshot({ path: `${out}/82-host-drawer${sfx}-${theme}.png` });
      await themed(page, theme, "/sessions?band=ai_like");
      await page.getByLabel("AI likelihood").waitFor();
      await capture(page, `${out}/83-activity-band${sfx}-${theme}`);
    }
  }
});

// Settings → Detection as an admin: Advanced open and a preview result shown.
test("detection settings", async ({ page }) => {
  test.setTimeout(120_000);
  await mock(page);
  for (const [w, h, sfx] of [
    [1440, 900, ""],
    [390, 844, "-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) {
      await themed(page, theme, "/settings/detection");
      await page.locator("summary", { hasText: "Advanced" }).click();
      await page.getByRole("radio", { name: /Sensitive/ }).check({ force: true });
      await page.getByRole("button", { name: "Preview impact" }).click();
      await page.getByRole("heading", { name: "Preview impact" }).waitFor();
      await page.getByRole("table", { name: "Alerts by severity" }).waitFor();
      await page.waitForTimeout(300);
      await capture(page, `${OUT}/62-detection-advanced-preview${sfx}-${theme}`);
    }
  }
});

// Settings → Host groups, Suppressions and Notifications as an admin, plus the new-rule dialog and the not-configured banner.
test("groups, suppressions and notifications", async ({ page }) => {
  test.setTimeout(180_000);
  await mock(page);
  const out = `${OUT}/p6`;
  for (const [w, h, sfx] of [
    [1440, 900, ""],
    [390, 844, "-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) {
      await themed(page, theme, "/settings/groups");
      await page.getByRole("rowheader", { name: "web-servers" }).waitFor();
      await capture(page, `${out}/90-groups${sfx}-${theme}`);
      await themed(page, theme, "/settings/suppressions");
      await page.getByRole("rowheader", { name: /Ansible runs/ }).waitFor();
      await capture(page, `${out}/91-suppressions${sfx}-${theme}`);
      await page.getByRole("button", { name: "New rule" }).click();
      await page.getByRole("dialog", { name: "New suppression rule" }).waitFor();
      await page.waitForTimeout(300);
      await page.screenshot({ path: `${out}/92-suppression-dialog${sfx}-${theme}.png` });
      await themed(page, theme, "/settings/notifications");
      await page.getByRole("rowheader", { name: /SOC on call/ }).waitFor();
      await capture(page, `${out}/93-notifications${sfx}-${theme}`);
      await page.getByRole("button", { name: "New rule" }).click();
      const dialog = page.getByRole("dialog", { name: "New email rule" });
      await dialog.waitFor();
      await dialog.getByLabel("Recipients").fill("soc@lab.example,oncall@lab.example,");
      await page.waitForTimeout(300);
      await page.screenshot({ path: `${out}/94-notification-dialog${sfx}-${theme}.png` });
    }
  }
  await page.unrouteAll();
  await mock(page, PACKAGES, MAIL_STATUS_OFF);
  await page.setViewportSize({ width: 1440, height: 900 });
  await themed(page, "dark", "/settings/notifications");
  await page.getByText("Technical details", { exact: true }).click();
  await capture(page, `${out}/95-notifications-not-configured-dark`);
});

// Settings → Users and Audit log as an admin, and the alert queue with two rows selected so the bulk bar shows.
test("users, audit and bulk selection", async ({ page }) => {
  test.setTimeout(180_000);
  await mock(page);
  const out = `${OUT}/p7`;
  for (const [w, h, sfx] of [
    [1440, 900, ""],
    [390, 844, "-narrow"],
  ] as const) {
    await page.setViewportSize({ width: w, height: h });
    for (const theme of ["dark", "light"]) {
      await themed(page, theme, "/settings/users");
      await page.getByRole("rowheader", { name: /ben@lab.example/ }).waitFor();
      await capture(page, `${out}/96-users${sfx}-${theme}`);
      await themed(page, theme, "/settings/audit");
      await page.getByText("Changed alert status").waitFor();
      await capture(page, `${out}/97-audit${sfx}-${theme}`);
      await themed(page, theme, "/alerts?status=all");
      const boxes = page.getByRole("checkbox", { name: /^Select alert on/ });
      await boxes.nth(0).check();
      await boxes.nth(1).check();
      await page.getByRole("region", { name: "Bulk actions" }).waitFor();
      await page.waitForTimeout(300);
      await capture(page, `${out}/98-alerts-bulk${sfx}-${theme}`);
    }
  }
});
