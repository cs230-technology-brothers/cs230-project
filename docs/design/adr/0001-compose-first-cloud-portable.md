# ADR 0001: Docker compose first, cloud-portable by construction

Status: Proposed (2026-10-25). Owner: app-engineer. Related: 0004 (datastore, jobs), 0005 (auth), 0006 (model serving).

Implementation status: the decision is implemented for `db`, `migrate`, `models`, `api`, `worker`, `proxy`, `replay` (dev profile) and the `notifier` and `mail` (mailpit) services added since, and for the TLS and config rules below (`deploy/compose.yaml`, `deploy/Dockerfile`). Not built: `worker-gpu` and `just stack-gpu` (planned), the api metrics port `:9100` (planned; the worker serves `:9101/healthz`), `export` and the `/exports` download route (planned; the directory exists), the cloud mapping and Terraform (planned, unverified). The one image carries `rogue_sensor` only for `replay` (the sensor itself ships as a host package, not an image), and not the `gh` CLI: `models` runs `python -m rogue_server.models`, which downloads with `GH_TOKEN` over HTTPS and verifies and extracts the release. Paths below that start with `project/` are relative to the repository root.

## Context

Sensors run on separate lab VMs and send redacted sessions over the network, so the ingest endpoint is exposed beyond localhost and must use TLS whenever it crosses a network. The compose stack itself serves plain HTTP on loopback; TLS is terminated outside compose (see TLS below). The lab starts on one host with docker compose; AWS or GCP may follow. The model is a pinned private GitHub release (`rogue_authorship.release`; the `models` service downloads it), and the worker runs on CPU unless a GPU is present. Nothing in the app code may assume compose.

## Decision

### Compose project (`project/deploy/compose.yaml`, `project/deploy/.env.example`)

| Service | What | Profile |
|---|---|---|
| `db` | `postgres:17`, volume `pgdata`, no published port | default |
| `migrate` | one-shot: bootstraps the DB roles with `ROGUE_DB_ADMIN_URL`, runs Alembic as `rogue_owner`, applies the grants, then the bootstrap admin; the only service with the admin and `rogue_owner` URLs (0004) | default |
| `models` | one-shot: `python -m rogue_authorship pull $ROGUE_MODEL_RELEASE` into `${ROGUE_MODELS_SOURCE}` (default volume `model-cache`); the only service with `GH_TOKEN` | default |
| `api` | FastAPI on uvicorn, internal `:8000`, metrics `:9100` | default |
| `worker` | scoring, alert engine, retention, export; model volume `:ro`, no egress, `rogue_worker` DB role | default |
| `proxy` | Caddy: plain HTTP, static web build, `/api/*` to `api` | default |
| `replay` | `python -m rogue_sensor.replay` (ADR 0002) and the demo seed; enrolls a host of `kind=replay` (set server-side) and uses the same ingest API as a sensor | `dev` |
| `worker-gpu` | `worker` on the `-cu130` image with an NVIDIA device reservation | `gpu` |
| `db-test` | throwaway Postgres on `127.0.0.1:55432` for pytest | `test` |

- The sensor is not in the stack. Lab VMs enroll with a token from the UI and post to the proxy.
- `just stack-gpu` starts the GPU profile with `--scale worker=0`. v1 runs one runtime per deployment (`active_release.runtime`, 0006): the GPU worker replaces the CPU one, and a mixed CPU and GPU fleet is later work.
- Networks, healthchecks, start order and the variable inventory are in `architecture.md` section 8; the ingest contract is in section 4. Published ports bind to `ROGUE_BIND_ADDR` (default `127.0.0.1`, also the compose file's own default); it must stay loopback, since compose has no TLS (sensors over a network need a TLS front, architecture.md section 14, question 28).

### Images

- `rogue-server`: one image for every Python role (`api`, `worker`, `migrate`, `models`, `replay`); the role is the command. It also carries `rogue_sensor` (same wheel) for the replay client. Python 3.13-slim, deps from `uv.lock`, non-root UID, read-only root fs plus tmpfs `/tmp`, the `gh` CLI for the `models` role. Build arg `TORCH_FLAVOR=cpu|cu130`; linux/amd64 and arm64. The api never imports torch, so splitting an `api` target later is a Dockerfile change only.
- `rogue-web`: node build stage, then `caddy:2` with `dist/` and the Caddyfile. Cloud deployments use the same `dist/` from a bucket and CDN, or this image unchanged.
- `pyproject.toml` gains a `server` dependency group (FastAPI, uvicorn, SQLAlchemy 2, psycopg 3, Alembic, argon2-cffi, pydantic-settings, prometheus-client, httpx) and `src/rogue_server` in the wheel packages.
- The package must be installed editable (or `/app/src` on `PYTHONPATH`): `release.py` derives `ROOT` from its own path, and `/app/runs` must be the model volume.

### TLS

- The compose stack serves plain HTTP only (Caddy on container port 8080, `auto_https off`, no HSTS), published on `ROGUE_BIND_ADDR:ROGUE_HTTP_PORT`, loopback by default. It answers only for the expected `Host` values (`ROGUE_HOSTNAME`, `localhost`, `127.0.0.1`, each with the port or without one, and `proxy:8080` for containers on the `front` network), against DNS rebinding. `localhost` is a secure context in browsers, so `__Host-` and `Secure` cookies work over HTTP there.
- `ROGUE_PUBLIC_URL` may be `http` only when its host and `ROGUE_BIND_ADDR` are both loopback, so no token crosses a network in clear text; any other public URL must be `https`, terminated in front of the stack.
- Cloud: no proxy. The load balancer terminates TLS and re-encrypts to the container (AWS: an ALB HTTPS target group with a self-signed certificate, which the ALB does not validate, so an active attacker inside the VPC is an accepted risk; GCP: the hop from Google's front end to Cloud Run is Google-managed and unverified against this rule). The app honors `X-Forwarded-*` only from `FORWARDED_ALLOW_IPS`.
- Never run ingest over plain HTTP across a network, and not between a load balancer and the container. Sensors on lab VMs need a TLS front before they ship over a network (architecture.md section 14).

### Config and secrets

- Twelve-factor: one `Settings` class (pydantic-settings) reads env; nothing else touches `os.environ`; no `if compose` branches. Logs go to stdout as JSON. App containers hold no state (sessions, queue and audit are in Postgres) and handle SIGTERM by finishing the current batch.
- Secrets arrive as env, per service: each compose service lists its own `environment:` (no shared `env_file:`), with `${VAR:?}` for required variables and `${VAR:-}` for optional ones (an empty `GH_TOKEN` must not abort `compose up`), so `GH_TOKEN` reaches only `models` and each process gets only its own `DATABASE_URL` (`architecture.md` section 8). Locally `deploy/.env` (git-ignored); in the cloud Secrets Manager or Secret Manager injection, and for builds a BuildKit `--secret`, never an `ARG`. `.env.example` holds `CHANGE_ME` placeholders, and `just stack-env` generates random values, so no fixed credential exists.
- `ROGUE_ENV` is `production` (also when unset) or `development`. `just stack-env` writes production, which is also what the lab stack runs. `development` is accepted only with an `ROGUE_PUBLIC_URL` on loopback or `.localhost` (http or https) and a loopback `ROGUE_BIND_ADDR`, checked by the app itself (a plain `docker compose up` is covered), and relaxes only the list in `architecture.md` section 8 (fake scorer, debug logs, local model source, the dev enroll token, docs UI). In production every process refuses to start, naming the variables but never their values (an empty value counts as unset), if a secret is a placeholder, a `dev-only-` value or too short (the passwords are parsed out of each role's `DATABASE_URL`), `ROGUE_PUBLIC_URL` is neither https nor an http URL with a loopback host and bind address, the log level is `debug`, the model release is unset or not in `RELEASES`, `ROGUE_MODELS_SOURCE` is a local path, or a dev-only feature is on (`ROGUE_DEV_ENROLL_TOKEN`, `ROGUE_SCORER=fake`), or `api` or `worker` holds `ROGUE_DB_ADMIN_URL`.

### Migrations

`migrate` is a one-shot, idempotent job (advisory lock, so concurrent runs are safe). It connects first with `ROGUE_DB_ADMIN_URL` (the Postgres superuser in compose, the RDS or Cloud SQL admin in the cloud; given to no other service) to create or update the four roles (`rogue_owner`, `rogue_api`, `rogue_worker`, `rogue_notifier`) and their passwords from env, then runs Alembic as `rogue_owner` and applies the grants (0004). The path is the same in compose and in the cloud, with no `docker-entrypoint-initdb.d` script. `api` and `worker` start after it completes, and `/readyz` fails while the schema is not at head. Migrations stay compatible with the previous app version (expand, then contract) so a cloud rolling deploy can run `migrate` first.

### Cloud mapping

| Concern | AWS | GCP |
|---|---|---|
| `api`, `proxy` role | ECS Fargate service (or EKS) behind ALB with an HTTPS target group; `/api/*` to `api`, static from S3 and CloudFront or the `rogue-web` image | Cloud Run service (or GKE) behind an external Application LB; static from GCS and CDN |
| `worker` | ECS service without LB (GPU: ECS on EC2 or EKS) | GKE, a Cloud Run worker pool, or Cloud Run with CPU always allocated and min instances 1 (the last two unverified) |
| `migrate`, `models` | ECS RunTask before deploy | Cloud Run Job for `migrate`; `models` is baked into the worker image (a Job cannot easily populate a volume) |
| Postgres | RDS for PostgreSQL, `sslmode=verify-full` in each role's `DATABASE_URL` | Cloud SQL for PostgreSQL; `verify-full` needs a DNS-name server certificate (CAS-based instances) or the Auth Proxy (unverified) |
| Secrets | Secrets Manager into task `secrets` | Secret Manager into `--set-secrets` |
| Images, TLS, logs | ECR, ACM, CloudWatch | Artifact Registry, managed certificate, Cloud Logging |
| Exports, model mirror (later) | S3 | GCS |

Unchanged in the cloud: image, env variable names, ports, `/healthz` and `/readyz`, one-shot commands, the schema. Changed: values, where secrets come from, TLS termination (re-encrypted to the container), the model delivery step (below). `FORWARDED_ALLOW_IPS` lists the ALB subnets; behind Cloud Run's front end there is no such subnet, and the right value is unverified. Exports go to a compose bind mount (`/exports`) until `ROGUE_EXPORT_DIR` can be a bucket URL; the export-download route is compose-only until then.

Model delivery: bake the release into the worker image at build time (GitHub token as a BuildKit `--secret`) or populate a volume in a pre-start task. `ensure_run()` does not verify an existing run dir today, so the worker must verify every extracted file against the per-file SHA256 manifest that `pull` writes from the verified tarball at startup, whatever the delivery path (0006); the pin is not an integrity check by itself. (As built: the `models` service and the worker call `verify_run_against_release()`, which checks the serving dir against the pinned tarball itself.)

Terraform is deferred (`deploy/terraform/{aws,gcp}` later); it implements this contract, so adopting it needs no app change.

## Alternatives considered

- Kubernetes or Helm first: more moving parts than a lab needs, and compose maps onto it later.
- Traefik or nginx with mkcert: more configuration for the same result, and compose no longer terminates TLS.
- Separate `api` and `worker` images now: smaller api image, but two build pipelines. Deferred.
- Docker secrets files instead of env: not portable to ECS or Cloud Run without a shim (an optional `<NAME>_FILE` convention can come later).
- Plain HTTP across a network, including the lab network: rejected, tokens would cross it. Compose publishes HTTP on loopback only by default.

## Consequences

- One image and one config path from laptop to cloud. The cost is a larger api image (torch present, unused).
- Sensor VMs cannot reach the compose stack over a network until a TLS front exists (open question, architecture.md section 14).
- Cloud Run workers need always-on CPU (or a worker pool); GKE or ECS may suit the worker better (open question).
- Tokens, cookies and command text stay encrypted to the container in the cloud, at the cost of a certificate on the `api` container.
- The CPU torch wheel needs a different index from `pyproject.toml`'s `pytorch-cu130` source; the exact `uv` invocation is verified when the Dockerfile is written.
