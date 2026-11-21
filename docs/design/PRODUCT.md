# Product

<!-- impeccable:product-schema 1 -->

> Written by impeccable `init` from the project instructions, plan and the user's brief of 2026-10-25. No interview round was possible in that session; facts marked *(inferred)* need the user's confirmation.

## Platform

web

## Stack

Status: built. Analyst UI: React + Vite + TypeScript (strict), in `web/`, wrapped by `just` recipes (from the project instructions). Brand-direction samples: static HTML/CSS, the design samples (kept outside the repo). + Vite + TypeScript (strict), in `web/`, wrapped by `just` recipes (from the project instructions). Brand-direction samples: static HTML/CSS, the design samples (kept outside the repo).

## Users

- **Primary (from 2026-10-27):** a security admin or SOC analyst at a company that runs Linux hosts and wants to know when an AI agent is operating on them. Fluent in alerts, hosts and triage; not a data scientist. Expects a commercial security product's conventions and vocabulary, and needs to explain an alert to a colleague in one sentence.
- They triage an alert queue, read session timelines of shell commands, decide whether a session was a human or an agent, and manage the sensors on their hosts.
- Secondary: the CS230 course staff and poster/demo audience, who judge whether the model's claims are shown honestly. They find the raw numbers in Technical details and on the Model page.

## Product Purpose

ROGUE (**R**ecognizing **O**perators vs. **G**enerative agents on **U**nix **E**ndpoints) classifies Linux shell commands as human-written or AI-generated. An eBPF endpoint sensor (PR B) is to capture shell commands per session, redact them on the host and ship them to a web application, which scores sessions with a pinned model release and raises alerts on likely AI-agent activity (built in this branch). Success: an analyst can tell within seconds why a session alerted, how sure the model is, and where in the session an agent took over.

## Positioning

The detector scores the command text itself, as typed or as handed to `sh -c`, with a stylometric authorship model trained on human and agent command corpora. Capture-path metadata (TTY, parent process, harness names) is deliberately kept out of the model and shown only as a separate heuristic.

## Operating Context

- Lab VMs and containers only, never personal or production machines.
- Batch scoring worker, not real-time.
- Analysts read long sessions (hundreds of commands) and long agent one-liners; command text is untrusted and may contain `<REDACTED:kind>` placeholders.
- Dark rooms and long shifts are the primary scene; screenshots for the report and poster also matter *(inferred)*.

## Capabilities and Constraints

- Status: this branch builds the server and the web UI (Overview, Alerts, Activity, Hosts, Settings). The eBPF sensor arrives with the sensor PR (PR B); until then no real host sends data, and the sections below that describe capture are the design it will meet.
- Views: Overview, Alerts, Activity (all sessions), Hosts, Settings (detection policy, host groups, suppressions, notifications, users, audit log, model). All are built.
- Every alert and session names the detection model ("Model v2026-11-14") and detection policy it was judged under. Thresholds, release tag and raw statistics are one click away in Technical details. The summary-card line and the drawer's command thresholds are being added to the app (see DESIGN.md "Session detail page").
- Only interactive lines and `sh -c` / `bash -c` strings are scored; execve argv is context only.
- Context signals (capture path) are a separate signal and never mix with the AI likelihood.
- Command text renders as literal text, never HTML. Redaction placeholders are typed and legible.
- Alert states: New / In review / Closed (API: `new` / `triaged` / `closed`). Undecided: retention period UI.

## Brand Commitments

- Name: **ROGUE**, the backronym above; "ROGUE" / "rogue" in wordmarks. The user accepted the overlap with Rogue Security.
- Commercial security product feel: Stanford-derived palette refined into a Cardinal ramp and UI-tuned neutrals; filled Cardinal for the one primary action per view.
- Dark theme first; a light theme must exist and be switchable, defaulting to the system setting.
- Self-hosted fonts only; no runtime CDN requests.

## Evidence on Hand

- The default model release `authorship-20261114-153013` and its release notes ([releases.md](../releases.md), [model.md](../model.md)). The previous release `authorship-20261024-131347` is still pinned.
- No real captured lab sessions yet; the sensor is not in this branch. Content in the design samples is invented sample data. Do not present it as measured results.

## Product Principles

1. **Honest and plain:** every alert names the model and detection policy it fired under, in one line; raw numbers (scores, thresholds, statistics) live in Technical details. Likelihood is shown as a band (Very likely / Likely / Unclear / Unlikely), never as a bare probability in a list.
2. Keep the model and the context signals visibly separate.
3. Never encode meaning in color alone.
4. Treat command text as untrusted data.
5. Density for the analyst over decoration.
6. Speak the admin's language: use the Vocabulary in [DESIGN.md](DESIGN.md#vocabulary); statistic names stay in Technical details.

## Accessibility & Inclusion

WCAG 2.2 AA contrast, full keyboard navigation with visible focus, `prefers-reduced-motion` respected, color-vision-safe score encoding (shape + label + color).
