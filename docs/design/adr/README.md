# Architecture decision records

All are Proposed; each ADR carries a status note saying what is implemented. The overall design is in [../architecture.md](../architecture.md).

- [0001](0001-compose-first-cloud-portable.md): docker compose first, cloud-portable by construction.
- [0002](0002-sensor-toolchain.md): sensor toolchain, a privileged Go and eBPF capture binary plus an unprivileged Python agent.
- [0003](0003-on-host-redaction-parity.md): on-host redaction with the training scrubber, and train/serve parity.
- [0004](0004-datastore-and-jobs.md): Postgres as the only datastore and the job queue.
- [0005](0005-authentication.md): host tokens (`rge_`, `rgh_`) and analyst accounts.
- [0006](0006-model-serving.md): model serving, session aggregation (rolling mean plus CUSUM) and calibration.
