#!/usr/bin/env bash
# Check an installed sensor end to end (development machine only; `just lab-install-check <distro>` after
# `just lab-install <distro>`). In lab host rogue-lab-<distro>: typed lines on a pty and `bash -c` commands with a
# redaction canary, the agent's uid excluded in-kernel, a restart of both units without duplicate events, then
# `rogue-sensor uninstall --yes` and nothing left behind; finally the host is revoked on the server (there is no
# delete). Server checks print counts only. Output: /tmp/install-<distro>.*
set -euo pipefail
distro=${1:-ubuntu}
out=/tmp/install-$distro
lab=rogue-lab-$distro
# An interactive bash on a pty whose parent is python, not a shell: script(1) would start it as $SHELL -c, a
# top-level -c that is scored like any other.
pty_bash=(python3 -c 'import pty; pty.spawn(["bash", "--norc", "-i"])')
canary="AKIA""IOSFODNN7EXAMPLE"  # AWS's documented example key; split so this file never matches a secret scan
compose=(docker compose -f deploy/compose.yaml)
failures=0

in_lab() { docker exec "$lab" "$@"; }
sql() { "${compose[@]}" exec -T db sh -c 'psql -X -q -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<<"$1"; }
expect() { # name actual op expected
    if [ "$2" "$3" "$4" ]; then echo "ok   $1: $2"; else echo "FAIL $1: $2 (want $3 $4)"; failures=$((failures + 1)); fi
}
status_field() { python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {"s": s}))' "$out.status.json" "$1"; }

curl -fsS -o /dev/null http://localhost:8080/healthz || { echo "dev stack is not up: run just stack-up" >&2; exit 1; }
docker ps -q --filter "name=^$lab\$" | grep -q . || { echo "no $lab: run just lab-install $distro" >&2; exit 1; }
host=$(cat "/tmp/lab-install-$distro.host" 2>/dev/null) || { echo "run just lab-install $distro first" >&2; exit 1; }
hid=$(sql "SELECT id FROM hosts WHERE name = '$host'")
[ -n "$hid" ] || { echo "host $host not on the server" >&2; exit 1; }
ev="events e JOIN sessions s ON s.id = e.session_pk WHERE s.host_id = '$hid'"
typed() { sql "SELECT count(*) FROM $ev AND e.kind = 'typed_line' AND e.text = \$t\$$1\$t\$"; }
shell_c() { sql "SELECT count(*) FROM $ev AND e.kind = 'shell_c' AND e.text = \$t\$$1\$t\$"; }
wait_shell_c() { # text: wait until it is on the server
    for _ in $(seq 60); do [ "$(shell_c "$1")" -ge 1 ] && return 0; sleep 1; done
    echo "timed out waiting for shell_c '$1' on the server" >&2
}
wait_scored() {
    for _ in $(seq 60); do
        pending=$(sql "SELECT count(*) FROM $ev AND e.kind <> 'exec' AND e.nested_in IS NULL AND e.status = 'ok'
            AND NOT EXISTS (SELECT 1 FROM scores c WHERE c.event_id = e.id)")
        [ "$pending" = 0 ] && return 0
        sleep 1
    done
}
in_lab sh -c 'id alice >/dev/null 2>&1 || useradd -m -s /bin/bash alice'

# --- Drive: a typed session (alice, pty), `bash -c` without a tty, and one as the excluded agent uid.
{ sleep 1; printf 'echo typed-M3\n'; sleep 0.5
  printf 'export AWS_ACCESS_KEY_ID=%s\n' "$canary"; sleep 0.5
  printf 'ls / | wc -l\n'; sleep 0.5
  printf 'exit\n'; sleep 0.5; } |
    docker exec -i -u alice -w /home/alice "$lab" "${pty_bash[@]}" >/dev/null
in_lab bash -c "echo agentlike-M3; AWS_ACCESS_KEY_ID=$canary true" >/dev/null
in_lab setpriv --reuid rogue --regid rogue --clear-groups bash -c 'echo excluded-M3' >/dev/null
in_lab bash -c 'echo last-M3' >/dev/null
wait_shell_c 'echo last-M3'
wait_scored

# --- Capture's unit hides /proc/sys (ProcSubset=pid), so its boot id comes from systemd's %b: it must be the kernel's.
in_lab rogue-sensor status --json >"$out.status.json" 2>/dev/null
expect "capture boot id is the kernel's" "$(status_field 's.get("boot_id")')" = "$(in_lab cat /proc/sys/kernel/random/boot_id)"
expect "capture /proc hardening" "$(in_lab systemctl show -P ProtectProc rogue-capture.service),$(in_lab systemctl show -P ProcSubset rogue-capture.service)" = "invisible,pid"
# Configured is not applied: systemd in a container without CAP_SYS_ADMIN skips all mount namespacing (ProtectSystem,
# ProtectProc, ProcSubset, PrivateTmp, ...). Report what capture really sees; only a VM can check it.
capture_proc=$(in_lab sh -c 'grep -E "^[^ ]+ [^ ]+ [^ ]+ [^ ]+ /proc " /proc/$(systemctl show -P MainPID rogue-capture.service)/mountinfo |
    tail -1 | sed "s/.* - //"')
case $capture_proc in
*subset=pid*) echo "ok   capture /proc applied: $capture_proc" ;;
*) echo "info capture /proc not restricted here (systemd skipped mount namespacing, as in a container): $capture_proc" ;;
esac

# --- Restart both units, then more commands: nothing sent twice.
in_lab systemctl restart rogue-capture.service rogue-agent.service
for _ in $(seq 30); do in_lab rogue-sensor status --json >"$out.status.json" 2>/dev/null &&
    [ "$(status_field '(s.get("agent") or {}).get("connected")' 2>/dev/null)" = True ] && break; sleep 1; done
in_lab bash -c 'echo after-restart-M3' >/dev/null
wait_shell_c 'echo after-restart-M3'
wait_scored
sleep 3
in_lab rogue-sensor status --json >"$out.status.json"
in_lab rogue-sensor status >"$out.status" 2>&1 || true

leaks=$(in_lab sh -c "grep -rlaF '$canary' /var/lib/rogue /etc/rogue /run/rogue /opt/rogue 2>/dev/null | wc -l")
journal_leaks=$(in_lab sh -c "journalctl -q -u rogue-capture -u rogue-agent --no-pager | grep -cF '$canary' || true")
in_lab journalctl -q -u rogue-capture -u rogue-agent --no-pager >"$out.journal" 2>&1 || true
usage=$(in_lab sh -c 'for u in rogue-capture rogue-agent; do printf "%s mem=%s cpu_ns=%s; " $u "$(systemctl show -P MemoryCurrent $u)" "$(systemctl show -P CPUUsageNSec $u)"; done')

{
    echo "host: $(sql "SELECT kind || ' ' || status || ' sensor=' || coalesce(sensor_version, '-') || ' scrubber=' || coalesce(scrubber_version, '-') FROM hosts WHERE id = '$hid'")"
    echo "sessions: $(sql "SELECT count(*) FROM sessions WHERE host_id = '$hid'")"
    echo "events by kind/status: $(sql "SELECT string_agg(k || '=' || n, ' ') FROM (SELECT e.kind || '/' || e.status AS k, count(*) AS n FROM $ev GROUP BY 1 ORDER BY 1) t")"
    echo "scores by status: $(sql "SELECT coalesce(string_agg(k || '=' || n, ' '), '-') FROM (SELECT c.status AS k, count(*) AS n FROM scores c WHERE c.event_id IN (SELECT e.id FROM $ev) GROUP BY 1 ORDER BY 1) t")"
    echo "units: $usage"
    echo "agent spool/capture: $(status_field 's["spool"], s["capture_stats"]')"
} | tee "$out.summary"

expect "host kind" "$(sql "SELECT kind FROM hosts WHERE id = '$hid'")" = sensor
expect "sessions" "$(sql "SELECT count(*) FROM sessions WHERE host_id = '$hid'")" -gt 0
expect "scores" "$(sql "SELECT count(*) FROM scores c WHERE c.event_id IN (SELECT e.id FROM $ev)")" -gt 0
expect "typed echo" "$(typed 'echo typed-M3')" = 1
expect "typed redacted export" "$(typed 'export AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key>')" = 1
expect "typed pipe" "$(typed 'ls / | wc -l')" = 1
expect "shell_c redacted" "$(shell_c 'echo agentlike-M3; AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key> true')" = 1
expect "agent uid excluded" "$(shell_c 'echo excluded-M3')" = 0
expect "after restart" "$(shell_c 'echo after-restart-M3')" = 1
expect "duplicate events" "$(sql "SELECT count(*) FROM (SELECT 1 FROM $ev GROUP BY e.session_pk, e.kind, e.text, e.ts HAVING count(*) > 1) d")" = 0
expect "quarantined events" "$(sql "SELECT count(*) FROM $ev AND e.status = 'quarantined'")" = 0
expect "unscored scorable events" "$pending" = 0
expect "canary on server" "$(sql "SELECT (SELECT count(*) FROM $ev AND e.text LIKE '%$canary%')
    + (SELECT count(*) FROM event_context x WHERE x.event_id IN (SELECT e.id FROM $ev) AND x.context::text LIKE '%$canary%')
    + (SELECT count(*) FROM session_context c JOIN sessions s ON s.id = c.session_pk WHERE s.host_id = '$hid' AND c.context::text LIKE '%$canary%')")" = 0
expect "canary in sensor files" "$leaks" = 0
expect "canary in journal" "$journal_leaks" = 0
expect "agent quarantine" "$(status_field 's["spool"]["quarantined_batches"] + s["quarantined_events"]')" = 0
expect "spool dropped" "$(status_field 's["spool"].get("spool_dropped", 0)')" = 0
expect "capture lost/dropped" "$(status_field 's["capture_stats"]["lost"] + s["capture_stats"]["dropped"]')" = 0
expect "errors in journal" "$(grep -c '"level":"error"' "$out.journal" || true)" = 0

# --- A re-install without the flags turns both opt-ins off, and the agent then refuses plain http to proxy.
in_lab sh -c 'cd /root/dl && ./rogue-sensor-*/install.sh' >"$out.reinstall" 2>&1
expect "opt-ins after a plain re-install" \
    "$(in_lab grep -cE '^(lab_host|allow_insecure_http) = false$' /etc/rogue/sensor.toml)" = 2
expect "plain http refused without the opt-in" \
    "$(in_lab rogue-sensor selftest 2>&1 | grep -c 'refusing plain http' || true)" -ge 1

# --- Uninstall: nothing left, including a state_dir configured in sensor.toml.
in_lab sh -c 'install -d -m 0700 -o rogue -g rogue /srv/rogue-state && touch /srv/rogue-state/marker &&
    sed -i "s|^state_dir *=.*|state_dir = \"/srv/rogue-state\"|" /etc/rogue/sensor.toml'
in_lab rogue-sensor uninstall --yes >"$out.uninstall" 2>&1
left=$(in_lab sh -c 'for p in /opt/rogue /etc/rogue /var/lib/rogue /srv/rogue-state /run/rogue /usr/local/bin/rogue-sensor \
    /etc/systemd/system/rogue-capture.service /etc/systemd/system/rogue-agent.service \
    /etc/systemd/system/rogue-capture.service.d /etc/systemd/system/rogue-agent.service.d \
    /etc/systemd/system/multi-user.target.wants/rogue-capture.service \
    /etc/systemd/system/multi-user.target.wants/rogue-agent.service; do
        if [ -e "$p" ] || [ -L "$p" ]; then echo "$p"; fi; done
    for n in rogue rogue-capture; do getent passwd "$n" >/dev/null && echo "user $n"; getent group "$n" >/dev/null && echo "group $n"; done
    ls -d /opt/.rogue.* 2>/dev/null
    pgrep -x rogue-capture >/dev/null && echo "rogue-capture running"
    systemctl list-units --all --no-legend "rogue-*" | grep . ; true' | tr '\n' ' ')
expect "left after uninstall" "${left:-none}" = none

# --- install.sh refuses an account it did not create (capture would exclude it and uninstall would delete it).
in_lab useradd --system --no-create-home --shell /usr/sbin/nologin rogue
refused=$(in_lab sh -c 'cd /root/dl && ./rogue-sensor-*/install.sh 2>&1; echo "exit=$?"' | tr '\n' ' ')
expect "pre-existing account refused" "$(grep -c 'not created by install.sh.*exit=1' <<<"$refused" || true)" = 1
expect "nothing installed after the refusal" "$(in_lab sh -c 'ls -d /etc/rogue /opt/rogue 2>/dev/null | wc -l')" = 0
in_lab userdel rogue
in_lab sh -c 'getent group rogue >/dev/null && groupdel rogue; true'

# --- Revoke the host (the API has no delete).
"${compose[@]}" exec -T api python -c "
import sys
from rogue_server.admin import CLI_ACTOR
from rogue_server.api.hosts import store
from rogue_server.db import make_engine
from rogue_server.settings import load_settings
engine = make_engine(load_settings('api').database_url, 'rogue-admin-cli', pool_size=1)
print('revoked', store.revoke_host(engine, sys.argv[1], CLI_ACTOR))
engine.dispose()" "$hid" | tee -a "$out.summary"
expect "host token live" "$(sql "SELECT count(*) FROM host_tokens WHERE host_id = '$hid' AND status <> 'revoked'")" = 0

[ "$failures" = 0 ] || { echo "$failures check(s) failed; logs in $out.*" >&2; exit 1; }
echo "install check passed ($distro)"
