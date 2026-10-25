# ADR 0005: Authentication for hosts and analysts

Status: Proposed (2026-10-25). Owner: app-engineer. Related: 0001, 0004; ingest contract in `architecture.md` section 4.

## Context

Two kinds of callers: sensors (machines, bearer token, ingest only) and analysts (browsers, the SPA). Ingest carries redacted but still sensitive command text, so a stolen host token must be revocable and a stolen analyst session must not reach ingest. Lab deployment first; an external IdP is not assumed.

## Decision

### Host tokens

- Two token types with fixed prefixes so leaks are greppable and the scrubber can redact them: enrollment `rge_<id>.<secret>` and host `rgh_<id>.<secret>`. `id` is 12 random chars (lookup key), `secret` is 32 random bytes, base64url.
- Only `sha256(secret)` is stored, next to the `id`. The secret is high-entropy, so a fast hash is correct here (argon2id is for human passwords). Compared with `hmac.compare_digest`. A token is shown once.
- **Enrollment:** an admin creates a host (`POST /api/v1/hosts`); the server returns an enrollment token bound to that host (single use, TTL `ROGUE_ENROLLMENT_TTL_HOURS`, default 24). The sensor calls `POST /api/v1/ingest/enroll` with it as bearer. The server consumes it atomically (`UPDATE … WHERE used_at IS NULL AND expires_at > now() RETURNING`), activates the host and returns `host_id`, the host token, `expires_at` and `rotate_after`. Limits, the active scrubber version, server time and the per-deployment `name_hmac_key` come from `GET /api/v1/ingest/config` (host token). The sensor stores the token owned by `rogue`, mode 0600, in a 0700 directory, which is accepted for the lab: the threat is other non-root users, and root can read anything anyway. systemd `LoadCredential=` with a root-run rotation is a later hardening option.
- **Lifetime and rotation:** host token lifetime `ROGUE_HOST_TOKEN_TTL_DAYS` (default 90); `rotate_after` is 2/3 of it, and the sensor rotates proactively at that time. It sends a client-chosen `rotation_id` (saved to disk first) to `POST /api/v1/ingest/token/rotate` and gets a new token. The old token stays valid for `ROGUE_TOKEN_ROTATION_GRACE_HOURS` (default 24) so a crash between receiving and saving the new token does not lock the host out, then becomes `revoked`. At most one `active` token per host (partial unique index).
- **Theft detection:** two holders of one token lineage must show up on the first conflicting use.
  - A repeat call with the same `rotation_id` while the new token has never been used is the crash retry: the unused token is revoked and a fresh one issued. This is the only rotation a token in grace may make.
  - Any other rotation from a token in grace (a different `rotation_id`, or the new token was already used) means two holders: both tokens are revoked, the host goes back to `pending`, and an audit entry is written. An admin re-enrolls the host.
  - Any request (batch, config or rotate) with a token in grace after its successor has been used means the same: both are revoked and audited. This also catches a thief who rotates first, without waiting for the legitimate sensor to rotate or for the grace period to end. The sensor never overlaps its own requests, so it does not trip this itself.
  - A source IP different from `last_ip` at rotation is audited.
- **Re-enrollment:** an admin issues a fresh enrollment token for an existing host. Consuming it revokes all earlier host tokens of that host.
- **Revocation:** an admin revokes a token or disables a host; effective on the next request, because every request looks the token up in Postgres (no cache).
- **Responses:** unknown, expired and revoked tokens all return the same `401` with `WWW-Authenticate: Bearer`, doing the same work (a dummy hash comparison). A valid token for another `host_id` than the body's returns `403` and an audit entry. The sensor treats `401` and `403` alike: it stops shipping, keeps spooling, and needs re-enrollment. Rotation cannot help after a `401`, because a revoked or expired token cannot call `/token/rotate`.
- **Scope:** a host token reaches only `/api/v1/ingest/*` (`enroll`, `batches`, `token/rotate`, `config`). Analyst routes reject bearer tokens, and ingest routes ignore cookies.
- **Logging:** the `Authorization` header and token values are never logged. A logging filter masks `rg[eh]_[\w.-]+` as a backstop, and exceptions are logged without request headers.

### Analyst accounts

- Local accounts (email, password). Passwords use argon2id through `argon2-cffi` (library defaults, RFC 9106 low-memory profile), rehashed on login when parameters change. Minimum 12 and maximum 128 characters, no composition rules (NIST SP 800-63B). New passwords are checked against a bundled list of common and breached passwords (no external call; the `api` has no egress).
- **Bootstrap admin:** the `migrate` job creates the first admin from `ROGUE_BOOTSTRAP_ADMIN_EMAIL` and `ROGUE_BOOTSTRAP_ADMIN_PASSWORD` only while `users` is empty, with `must_change_password`. The variables are ignored afterwards and may be removed. In production a placeholder password is refused (ADR 0001).
- **Sessions:** server-side in Postgres (`auth_sessions`), not JWTs. The cookie `__Host-rogue_session` holds 32 random bytes (only the hash is stored) with `Secure; HttpOnly; SameSite=Lax; Path=/`. Idle timeout 2 h (`ROGUE_SESSION_IDLE_MINUTES`), absolute 12 h (`ROGUE_SESSION_ABSOLUTE_HOURS`). A new id is issued at login (fixation). Logout, password change, user disable and role change revoke sessions server-side.
- **CSRF:** four layers on every analyst route with an unsafe method:
  1. `SameSite=Lax`;
  2. header `X-CSRF-Token` = HMAC-SHA256(`ROGUE_SECRET_KEY`, session id), returned in the body of `GET /api/v1/auth/session` and kept in memory by the SPA (not in a cookie);
  3. the `Origin` header must equal the origin of `ROGUE_PUBLIC_URL` when present, and is required on `POST /auth/login` (login CSRF);
  4. JSON bodies only (`Content-Type: application/json`).

  Rotating `ROGUE_SECRET_KEY` invalidates CSRF tokens only (the SPA refetches), not sessions.
- **Roles:** `analyst` reads hosts, sessions, alerts, the model page; triages, labels and notes alerts. `admin` adds host and token management, users, export, audit log, system status. Checked by a router-level dependency; the default is deny, and a test enumerates all routes and fails on any without an auth dependency.
- **Throttling:** failed logins back off per account (5 failures, then lock 1 minute, doubling to 15) and per IP; the error and timing are identical for unknown users (a dummy hash runs). No self-service password reset in v1; an admin resets.
- **OIDC later:** `users` reserves `oidc_issuer` and `oidc_sub`. Cognito or Google Identity Platform would replace only the password step (authorization code with PKCE); the server-side session, CSRF and roles stay. Roles would come from a group claim.

### Rate limits

| Route | Limit | Key | Notes |
|---|---|---|---|
| `POST /auth/login` | 10/min | IP | plus per-account backoff |
| `POST /ingest/enroll` | 10/h | IP | failures count double |
| `POST /ingest/batches` | 60/min | host | counted from `ingest_batches`; `429` with `Retry-After` |
| `POST /ingest/token/rotate` | 5/h | host | |
| Analyst API | 600/min | user | coarse; exports 5/h |

Counters live in Postgres (`rate_limits`, fixed windows), because in-memory limiters break with several stateless replicas. Coarse per-IP limits and WAF rules belong to the edge in the cloud. Body size limits apply at the proxy and again in the app (see `architecture.md`).

## Alternatives considered

- JWT in localStorage or a cookie: cannot be revoked cheaply and is stealable through XSS.
- Signed-cookie sessions: stateless, but no server-side revocation.
- Static shared ingest key: no rotation or per-host revocation.
- mTLS for sensors: stronger channel binding but needs a CA and certificate lifecycle on lab VMs. Possible later on top of tokens.
- Host token as a JWT: lookup-free, but revocation needs a denylist anyway.
- OIDC only: needs an external IdP just to run the lab.
- bcrypt or scrypt: acceptable; argon2id is the current default recommendation.

## Consequences

- Every ingest request costs one indexed Postgres lookup; fine at this scale.
- The `__Host-` cookie prefix needs a secure context: HTTPS, or `http://localhost` (the loopback compose stack and Vite dev). Any other deployment must be behind a TLS front.
- Compromised hosts are contained by revoking one token; data already ingested stays and is flagged in the audit log.
- The CSRF key (`ROGUE_SECRET_KEY`) is a deployment secret, as is the bootstrap password until changed. The `name_hmac` key (`ROGUE_NAME_HMAC_KEY`) is not secret from enrolled hosts: `/ingest/config` serves it to each and they cache it. `name_hmac` is pseudonymity against readers of the database only, and one compromised lab VM can dictionary-reverse every user.
