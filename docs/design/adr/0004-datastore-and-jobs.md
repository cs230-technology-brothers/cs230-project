# ADR 0004: Postgres as the system of record and the job queue

Status: Proposed (2026-10-25). Owner: app-engineer. Related: 0001, 0006; table list in `architecture.md` section 5.

Implementation status (PR A): the decision is implemented for Postgres as the only datastore, the four database roles, the `jobs` queue for `score_session`, the model artifact cache and retention (`purge_expired_events`, `purge_audit`, `purge_ingest_batches`). The `jobs` table accepts the kinds `score_session`, `rescore`, `restat` and `export`, but only `score_session` is produced and run in this branch. Export (the job, the parquet writer, `just export-sweep`, `delete_after` housekeeping) is planned; the `exports` table exists. Retention keys on `sessions.last_received_at` (server receive time, migration 0014), not `last_event_at`, so a host with a wrong clock cannot make a session expire early or never. The role list also includes `rogue_notifier` (the notifier service, added after this ADR was written).

## Context

The server stores sessions and events, queues scoring work, keeps scores, alerts, users and an audit log, and later exports captured sessions as research data. Load is small: tens of hosts, a few hundred events per second at peak, batch (not real-time) scoring. It must run the same in compose and on RDS or Cloud SQL, with as few services as possible.

## Decision

### Postgres is the only datastore

- Postgres 17 locally, 15 or newer in the cloud; SQLAlchemy 2, psycopg 3, Alembic. Portable subset only: no extensions (email uniqueness is a `lower(email)` unique index, not `citext`; UUIDs use built-in `gen_random_uuid()`), no `pg_cron`. Used features: JSONB, partial indexes, `INSERT … ON CONFLICT`, `FOR UPDATE SKIP LOCKED`, transaction-level advisory locks (safe behind PgBouncer or RDS Proxy in transaction mode).
- All timestamps are `timestamptz`, UTC. Tests run on real Postgres (compose `test` profile or a CI service), not SQLite, because the queue and indexes depend on it.
- Logging is pinned so command text cannot reach the database log: `log_statement=none`, `log_parameter_max_length=0` and `log_parameter_max_length_on_error=0`.

### Database roles

One role per process, never a shared one (grants are in `architecture.md` section 5):

- `rogue_owner` owns the schema and is used only by `migrate`. `migrate` first connects with `ROGUE_DB_ADMIN_URL` (the Postgres superuser in compose, the RDS or Cloud SQL admin in the cloud; no other service has it), creates or updates the four roles (the three below and `rogue_notifier`) and their passwords from env idempotently, then runs Alembic as `rogue_owner` and applies the grants. Same path in compose and the cloud; no init script.
- `rogue_api` has DML but no DDL, only `INSERT` and `SELECT` on `audit_log`, and writes only `unscored` rows into `scores` at ingest.
- `rogue_worker` has no privilege on `event_context`, `session_context`, `ingest_batches` or the auth tables, and reads `events` through a column grant (no `batch_id`), so it never sees batch data. This enforces in the database that capture context never reaches the model (0006).
- Retention and the audit purge are `SECURITY DEFINER` functions owned by the owner role, executable by `rogue_worker` only. Because the runtime roles cannot alter `audit_log`, the append-only trigger cannot be dropped without the owner's credentials. Each role has its own `DATABASE_URL`; the production check parses the password out of each.

### Job queue: a `jobs` table

- Columns: `id, kind, key, state (queued|running|done|failed), priority, attempts, run_after, locked_by, locked_until, dirty, last_error, created_at, updated_at`; unique `(kind, key)`. Kinds: `score_session` (key = session), `rescore` (key = release), `export`.
- Enqueue happens in the same transaction that inserts the events, so an accepted batch always has its job and no dual write exists. One row per session coalesces bursts:

  ```sql
  INSERT INTO jobs (kind, key, state) VALUES ('score_session', :session, 'queued')
  ON CONFLICT (kind, key) DO UPDATE
    SET state = CASE WHEN jobs.state = 'running' THEN 'running' ELSE 'queued' END,
        attempts = CASE WHEN jobs.state = 'failed' THEN 0 ELSE jobs.attempts END,
        dirty = (jobs.state = 'running'), run_after = now();
  ```

  New events for a `failed` session re-queue it with `attempts` reset to 0, so the claim below picks it up again, and the same transaction writes an `audit_log` entry (`job.requeued`, the old `attempts`, the `last_error` class).

- Claim (each poll, default every 2 s, `ROGUE_WORKER_POLL_SECONDS`). Each claim increments `attempts`, so a job that kills its worker (an OOM, say) is retried at most 5 times:

  ```sql
  UPDATE jobs SET state = 'running', locked_by = :w, dirty = false, attempts = attempts + 1,
         locked_until = now() + interval '5 minutes'
  WHERE id IN (SELECT id FROM jobs
               WHERE attempts < 5
                 AND ((state = 'queued' AND run_after <= now()) OR (state = 'running' AND locked_until < now()))
               ORDER BY priority DESC, run_after LIMIT :n FOR UPDATE SKIP LOCKED)
  RETURNING *;
  ```

- Finish is fenced: `UPDATE jobs SET state = CASE WHEN dirty THEN 'queued' ELSE 'done' END, attempts = 0 WHERE id = :id AND state = 'running' AND locked_by = :w AND locked_until > now()`. The transaction that writes `session_scores` and alerts first locks its own job row with the same condition and rolls back if it finds none, so a slow worker whose lease was reclaimed cannot overwrite the reclaimer, and a session is processed by at most one worker at a time. Events that arrive during processing set `dirty` and are not lost. A crashed worker's lease expires and the job is retried; scoring is idempotent (`UNIQUE (event_id, part, model_tag, runtime)`). Failures retry with backoff; housekeeping marks a job `failed` once `attempts` reaches 5 (shown on the Model view; `last_error` holds an exception type and job id, never command text).
- Housekeeping (retention, expired auth sessions, rate-limit rows, lease reaping) runs in the worker loop under `pg_try_advisory_xact_lock`, so any number of workers is safe.
- No `LISTEN/NOTIFY`: poolers and some managed services break it, and 2 s of latency is fine for batch scoring.

### Why not Redis

A second stateful service to run, secure, back up and pay for in each cloud, with no gain at this scale: SKIP LOCKED handles thousands of claims per second, and we need at most hundreds. Redis cannot enqueue atomically with the event insert, which would need an outbox. Revisit only for more than about 1,000 jobs per second, many independent consumers, or sub-100 ms latency (then SQS or Cloud Tasks, not Redis).

### Object storage: not in v1

- Events and text stay in Postgres (text is capped at 16 KiB per event and a batch at 1000 events and 4 MiB decompressed; 1M events is about 1 GB with indexes, and 30-day retention bounds it).
- Models come from a GitHub release into a volume; exports are files in `data/local/` (bind mount `/exports` in the worker).
- Later, S3 or GCS can hold exports (`ROGUE_EXPORT_DIR` becomes a URL; until then the export download is compose-only) and a model mirror (populate the run dir before start). The worker verifies the extracted files against the per-file manifest at startup whatever the source (0006). No schema change is needed.

### Model artifact cache

- Named volume `model-cache` (`${ROGUE_MODELS_SOURCE}`) at `/app/runs` (`runs/releases/<tag>.tar.gz` plus `runs/authorship/<run>/`, about 1 GiB for the current release).
- Written only by the `models` one-shot (the only holder of `GH_TOKEN`); read-only in `worker`, which verifies the extracted files against the per-file manifest (0006) and fails fast if the run dir is missing or fails verification.
- In development `ROGUE_MODELS_SOURCE` may point to a bind mount of `../runs` to reuse a model pulled with `just models-pull`; production refuses a local source. Cloud: see ADR 0001.

### Retention and export

- Retention (`ROGUE_RETENTION_DAYS`, default 30): a daily sweep in worker housekeeping calls `purge_expired_events`, which deletes `events` (cascading to context, scores, window scores) of sessions whose `last_received_at` is older and clears the text of analyst notes (notes are capped at 500 characters, since they may quote commands). The session row stays with `purged_at`, counts and aggregates, as do alerts (numbers and verdicts, no text). `audit_log` is kept `ROGUE_AUDIT_RETENTION_DAYS` (default 365) and purged through `purge_audit`. `ingest_batches` rows (batch ids for idempotency and rate limits, no text) are kept `ROGUE_INGEST_BATCH_RETENTION_DAYS` (default 30, floor 7, the host spool's limit) and purged through `purge_ingest_batches`, which writes a `retention.purge_batches` audit row. The SQL floors are 7, 90 and 7 days for events, audit and batches.
- Export (planned, not in this branch; admin, audited): the `export` job writes a raw-table parquet (`rogue_data/schema.py` columns) to `$ROGUE_EXPORT_DIR/captured_<date>.parquet`, mounted from `data/local/`:
  - `source="rogue_lab"`, `provenance="captured"`, `trajectory_id` = session, `step` = position among scored-kind events (`typed_line`, `shell_c`), `command` = redacted `text`, `group` = `rogue_lab/<host>/<root session id>`, the root of the `parent_session_id` chain, so rotated segments of one session stay in one split;
  - `author` from the analyst verdict (`agent` to `ai`, `human` to `human`; `mixed` or none to `unknown`, because a takeover session has both authors under one verdict); `exit_code`, `task`, `model`, `harness` null;
  - only `typed_line` and `shell_c` events; never `exec`, quarantined events or replay hosts; capture-path context is not exported.
- Exported files outlive the retention sweep; each export records a `delete_after` in `exports`, and worker housekeeping removes expired files (`just export-sweep` runs the same function by hand).

## Alternatives considered

- **Redis with RQ, arq or Celery:** see above.
- **Procrastinate** (Postgres queue library): sound and close to this design, but adds a dependency, its own schema and worker conventions for roughly 80 lines of SQL. Reconsider if the hand-rolled queue grows.
- **SQS / Pub/Sub:** cloud-only; breaks compose parity.
- **SQLite:** no concurrent writers or SKIP LOCKED.
- **FastAPI `BackgroundTasks` or an in-process thread:** lost on restart and couples scoring to the API process.
- **Events in S3/Parquet, a time-series database:** unnecessary at this scale.

## Consequences

- One backup, and one connection string per role; queue state is queryable with SQL.
- `jobs` is update-heavy: keep it narrow and rely on autovacuum; worker pools stay small (2 to 4 connections each).
- The database is a single point of failure, acceptable for a lab; managed Postgres adds HA in the cloud.
- CI needs a Postgres service.
