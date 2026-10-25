# Product

<!-- impeccable:product-schema 1 -->

> Written by impeccable `init` from the project instructions, plan and the user's brief of 2026-10-25. No interview round was possible in that session; facts marked *(inferred)* need the user's confirmation.

## Platform

web

## Stack

Analyst UI: React + Vite + TypeScript (strict), in `web/`, wrapped by `just` recipes (from the project instructions). Brand-direction samples: static HTML/CSS, the design samples (kept outside the repo).

## Users

- Security analysts in a lab SOC setting who watch Linux hosts for AI-agent activity. They triage an alert queue, read session timelines of shell commands with per-command AI scores, and decide whether a session was driven by a human or an agent.
- Secondary: the CS230 course staff and poster/demo audience, who judge whether the model's claims are shown honestly *(inferred)*.

## Product Purpose

ROGUE (**R**ecognizing **O**perators vs. **G**enerative agents on **U**nix **E**ndpoints) classifies Linux shell commands as human-written or AI-generated. An eBPF endpoint sensor captures shell commands per session, redacts them on the host and ships them to a web application, which scores sessions with a pinned model release and raises alerts on likely AI-agent activity. Success: an analyst can tell within seconds why a session alerted, how sure the model is, and where in the session an agent took over.

## Positioning

The detector scores the command text itself, as typed or as handed to `sh -c`, with a stylometric authorship model trained on human and agent command corpora. Capture-path metadata (TTY, parent process, harness names) is deliberately kept out of the model and shown only as a separate heuristic.

## Operating Context

- Lab VMs and containers only, never personal or production machines.
- Batch scoring worker, not real-time.
- Analysts read long sessions (hundreds of commands) and long agent one-liners; command text is untrusted and may contain `<REDACTED:kind>` placeholders.
- Dark rooms and long shifts are the primary scene; screenshots for the report and poster also matter *(inferred)*.

## Capabilities and Constraints

- Views: Alerts, Sessions, Hosts, Model.
- Every score shows its threshold (alert or balanced) and the model release tag (e.g. `authorship-20261024-131347`, alert ≥ 0.80).
- Only interactive lines and `sh -c` / `bash -c` strings are scored; execve argv is context only.
- The capture-path heuristic is a separate signal and never mixes with the model score.
- Command text renders as literal text, never HTML. Redaction placeholders are typed and legible.
- Undecided: alert workflow states beyond new / triaged / closed; retention period UI.

## Brand Commitments

- Name: **ROGUE**, the backronym above; "ROGUE" / "rogue" in wordmarks. The user accepted the overlap with Rogue Security.
- Dark theme first; a light theme must exist and be switchable, defaulting to the system setting.
- Self-hosted fonts only; no runtime CDN requests.

## Evidence on Hand

- Released model `authorship-20261024-131347` and its release notes ([releases.md](../releases.md)).
- No real captured lab sessions yet; all UI content so far is invented sample data. Do not present it as measured results.

## Product Principles

1. Show uncertainty honestly: scores always travel with their threshold and model release.
2. Keep the model and the heuristic visibly separate.
3. Never encode meaning in color alone.
4. Treat command text as untrusted data.
5. Density for the analyst over decoration.

## Accessibility & Inclusion

WCAG 2.2 AA contrast, full keyboard navigation with visible focus, `prefers-reduced-motion` respected, color-vision-safe score encoding (shape + label + color).
