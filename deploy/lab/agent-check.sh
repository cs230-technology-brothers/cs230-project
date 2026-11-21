#!/usr/bin/env bash
# rogue-agent lab check (M2b). Development machine only: needs the dev stack (`just stack-up`), `just sensor-build` and
# `just lab-host-up <distro>` (`just lab-agent-check <distro>` does the build). Installs rogue-capture and the stdlib
# agent (rogue_sensor + rogue_data.scrub, run by the distro python3) in lab host rogue-lab-<distro>, scoped in-kernel to
# that container's cgroup namespace root (--scope cgroup:/). Capture runs as rogue-capture with ambient
# CAP_BPF/CAP_PERFMON, the agent as rogue. A new sensor host is created on the stack and its one-time enroll token is
# piped straight into `enroll --token-stdin` (never printed or stored outside the agent's 0600 state). Drives typed and
# `bash -c` commands, then checks the spool and the server tables (counts only). Output: /tmp/agent-<distro>.*
set -euo pipefail
distro=${1:-ubuntu}
out=/tmp/agent-$distro
lab=rogue-lab-$distro
# An interactive bash on a pty whose parent is python, not a shell: script(1) would start it as $SHELL -c, a
# top-level -c that is scored like any other.
pty_bash=(python3 -c 'import pty; pty.spawn(["bash", "--norc", "-i"])')
host=lab-agent-$distro-$(date +%s)
canary="AKIA""IOSFODNN7EXAMPLE"  # AWS's documented example key; split so this file never matches a secret scan
compose=(docker compose -f deploy/compose.yaml)
failures=0

wait_for() { # file pattern
    for _ in $(seq 100); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
    echo "timed out waiting for $2 in $1" >&2
    return 1
}
in_lab() { docker exec "$lab" "$@"; }
as_agent=(setpriv --reuid rogue --regid rogue --clear-groups env PYTHONPATH=/opt/rogue python3 -m rogue_sensor)
sql() { "${compose[@]}" exec -T db sh -c 'psql -X -q -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<<"$1"; }
expect() { # name actual op expected
    if [ "$2" "$3" "$4" ]; then echo "ok   $1: $2"; else echo "FAIL $1: $2 (want $3 $4)"; failures=$((failures + 1)); fi
}

curl -fsS -o /dev/null http://localhost:8080/healthz || { echo "dev stack is not up: run just stack-up" >&2; exit 1; }
docker ps -q --filter "name=^$lab\$" | grep -q . || { echo "no $lab: run just lab-host-up $distro" >&2; exit 1; }

# --- Install: the capture binary, the agent's packages (stdlib only), users, dirs and the config.
docker cp -q sensor/bin/rogue-capture "$lab":/usr/local/sbin/rogue-capture
tar -C src --exclude=__pycache__ -cf - rogue_sensor rogue_data/__init__.py rogue_data/scrub.py \
    rogue_data/scrub_load.py rogue_data/scrub_stub.py | docker exec -i "$lab" sh -euc 'rm -rf /opt/rogue; mkdir -p /opt/rogue; tar -C /opt/rogue -xf -'
docker exec -i "$lab" sh -euc '
    getent group rogue >/dev/null || groupadd --system rogue
    id rogue >/dev/null 2>&1 || useradd --system -g rogue -M -s /usr/sbin/nologin rogue
    id rogue-capture >/dev/null 2>&1 || useradd --system -U -G rogue -M -s /usr/sbin/nologin rogue-capture
    id alice >/dev/null 2>&1 || useradd -m -s /bin/bash alice
    pkill -x rogue-capture || true
    pkill -f "[r]ogue_sensor agent run" || true
    rm -rf /var/lib/rogue
    install -d -m 0700 -o rogue -g rogue /var/lib/rogue
    install -d -m 0750 -o rogue-capture -g rogue /run/rogue
    install -d -m 0755 /etc/rogue
    cat >/etc/rogue/sensor.toml' <<'EOF'
server = "http://proxy:8080"
allow_insecure_http = true
socket = "/run/rogue/capture.sock"
state_dir = "/var/lib/rogue"
EOF
in_lab python3 --version >"$out.python"

# --- Capture, enroll, agent.
in_lab setpriv --reuid rogue-capture --regid rogue-capture --init-groups --inh-caps +bpf,+perfmon \
    --ambient-caps +bpf,+perfmon rogue-capture --scope cgroup:/ --agent-uid rogue --stats-interval 2s 2>"$out.capture.err" &
cap=$!
wait_for "$out.capture.err" '"msg":"listening"'

"${compose[@]}" exec -T api python -m rogue_server.admin create-host --name "$host" 2>/dev/null |
    docker exec -i "$lab" "${as_agent[@]}" enroll --no-service --token-stdin >"$out.enroll" 2>&1
in_lab "${as_agent[@]}" selftest >"$out.selftest" 2>&1

in_lab "${as_agent[@]}" agent run 2>"$out.agent.err" &
agent=$!
wait_for "$out.agent.err" 'connected'

# --- Drive: a typed session (alice, pty), then agent-like `bash -c` without a tty.
{ sleep 1; printf 'echo typed-M2b\n'; sleep 0.5
  printf 'export AWS_ACCESS_KEY_ID=%s\n' "$canary"; sleep 0.5
  printf 'echo cont-M2b \\\n'; sleep 0.3; printf 'second-M2b\n'; sleep 0.5
  printf 'read -e ans\n'; sleep 0.5; printf 'answer-M2b\n'; sleep 0.5
  printf 'ls / | wc -l\n'; sleep 0.5
  printf "bash -c 'echo nested-M2b; sh -c \"echo inner-M2b\"'\n"; sleep 0.5
  printf 'exit\n'; sleep 0.5; } |
    docker exec -i -u alice -w /home/alice "$lab" "${pty_bash[@]}" >/dev/null
in_lab bash -c 'echo agentlike-M2b; ls /tmp >/dev/null' >/dev/null
in_lab python3 -c 'import subprocess; subprocess.run(["bash", "-c", "echo harness-M2b | tr a-z A-Z"], check=True)' >/dev/null

# --- Wait on the server, not `status`: every docker exec in the lab host is captured as a session of its own.
hid=$(sql "SELECT id FROM hosts WHERE name = '$host'")
[ -n "$hid" ] || { echo "host $host not on the server" >&2; exit 1; }
ev="events e JOIN sessions s ON s.id = e.session_pk WHERE s.host_id = '$hid'"
for _ in $(seq 60); do
    [ "$(sql "SELECT count(*) FROM $ev AND e.kind = 'shell_c' AND e.text LIKE 'echo harness-M2b%'")" = 1 ] && break
    sleep 1
done
for _ in $(seq 60); do
    pending=$(sql "SELECT count(*) FROM $ev AND e.kind <> 'exec' AND e.nested_in IS NULL AND e.status = 'ok'
        AND NOT EXISTS (SELECT 1 FROM scores c WHERE c.event_id = e.id)")
    [ "$pending" = 0 ] && break
    sleep 1
done
in_lab "${as_agent[@]}" status --json >"$out.status.json"

# --- Stop, then look for the canary in everything the agent wrote.
usage=$(in_lab sh -c 'for p in $(pgrep -x rogue-capture) $(pgrep -f "^python3 -m [r]ogue_sensor agent run"); do ps -o comm=,rss=,cputime=,etime= -p "$p"; done | tr -s " " | tr "\n" ";"')
in_lab pkill -TERM -f 'rogue_sensor agent run' || true
wait "$agent" || true
in_lab pkill -TERM -x rogue-capture || true
wait "$cap" || true
leaks=$(in_lab sh -c "grep -rlaF '$canary' /var/lib/rogue /etc/rogue | wc -l")
modes=$(in_lab sh -c 'stat -c "%a %U %n" /var/lib/rogue /var/lib/rogue/* | tr "\n" ";"')

# --- Report and check.
{
    echo "python: $(cat "$out.python")"
    echo "host: $(sql "SELECT kind || ' ' || status || ' sensor=' || coalesce(sensor_version, '-') || ' scrubber=' || coalesce(scrubber_version, '-') || ' unresolved_causes=' || unresolved_causes FROM hosts WHERE id = '$hid'")"
    echo "sessions: $(sql "SELECT count(*) FROM sessions WHERE host_id = '$hid'")"
    echo "events by kind/status: $(sql "SELECT string_agg(k || '=' || n, ' ') FROM (SELECT e.kind || '/' || e.status AS k, count(*) AS n FROM $ev GROUP BY 1 ORDER BY 1) t")"
    echo "exec causes: $(sql "SELECT count(*) FILTER (WHERE EXISTS (SELECT 1 FROM event_context x WHERE x.event_id = e.id AND x.cause_seq IS NOT NULL)) || ' with / ' || count(*) || ' execs' FROM $ev AND e.kind = 'exec'")"
    echo "scores by status: $(sql "SELECT coalesce(string_agg(k || '=' || n, ' '), '-') FROM (SELECT c.status AS k, count(*) AS n FROM scores c WHERE c.event_id IN (SELECT e.id FROM $ev) GROUP BY 1 ORDER BY 1) t")"
    echo "agent files: $modes"
    echo "comm rss_kb cpu elapsed: $usage"
    echo "agent spool/last batch: $(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["spool"], s.get("last_batch", {}).get("outcome"), s["capture_stats"])' "$out.status.json")"
    echo "selftest: $(tr '\n' ' ' <"$out.selftest")"
} | tee "$out.summary"

typed() { sql "SELECT count(*) FROM $ev AND e.kind = 'typed_line' AND e.text = \$t\$$1\$t\$"; }
shell_c() { sql "SELECT count(*) FROM $ev AND e.kind = 'shell_c' AND e.text = \$t\$$1\$t\$ AND e.nested_in IS $2"; }
expect "host kind" "$(sql "SELECT kind FROM hosts WHERE id = '$hid'")" = sensor
expect "typed echo" "$(typed 'echo typed-M2b')" = 1
expect "typed redacted export" "$(typed 'export AWS_ACCESS_KEY_ID=<REDACTED:aws_access_key>')" = 1
expect "typed continuation" "$(typed $'echo cont-M2b \\\nsecond-M2b')" = 1
expect "typed read -e" "$(typed 'read -e ans')" = 1
expect "read -e answer discarded" "$(sql "SELECT count(*) FROM $ev AND e.text LIKE '%answer-M2b%'")" = 0
expect "typed pipe" "$(typed 'ls / | wc -l')" = 1
expect "typed bash -c" "$(typed "bash -c 'echo nested-M2b; sh -c \"echo inner-M2b\"'")" = 1
expect "shell_c nested in typed" "$(shell_c 'echo nested-M2b; sh -c "echo inner-M2b"' 'NOT NULL')" = 1
expect "shell_c nested in shell_c" "$(shell_c 'echo inner-M2b' 'NOT NULL')" = 1
expect "shell_c docker exec (scored)" "$(shell_c 'echo agentlike-M2b; ls /tmp >/dev/null' NULL)" = 1
expect "shell_c from python (scored)" "$(shell_c 'echo harness-M2b | tr a-z A-Z' NULL)" = 1
expect "canary on server" "$(sql "SELECT (SELECT count(*) FROM $ev AND e.text LIKE '%$canary%')
    + (SELECT count(*) FROM event_context x WHERE x.event_id IN (SELECT e.id FROM $ev) AND x.context::text LIKE '%$canary%')
    + (SELECT count(*) FROM session_context c JOIN sessions s ON s.id = c.session_pk WHERE s.host_id = '$hid' AND c.context::text LIKE '%$canary%')")" = 0
expect "canary in check logs" "$(grep -laF "$canary" "$out".* | wc -l)" = 0
expect "canary in agent files" "$leaks" = 0
expect "quarantined events" "$(sql "SELECT count(*) FROM $ev AND e.status = 'quarantined'")" = 0
expect "agent quarantine" "$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["spool"]["quarantined_batches"] + s["quarantined_events"])' "$out.status.json")" = 0
expect "unresolved causes" "$(sql "SELECT unresolved_causes FROM hosts WHERE id = '$hid'")" = 0
expect "execs with a cause" "$(sql "SELECT count(*) FROM $ev AND e.kind = 'exec' AND EXISTS (SELECT 1 FROM event_context x WHERE x.event_id = e.id AND x.cause_seq IS NOT NULL)")" -gt 0
expect "unscored scorable events" "$pending" = 0
expect "lost/dropped" "$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["spool"].get("spool_dropped", 0))' "$out.status.json")" = 0
expect "agent errors" "$(grep -c '"level":"error"' "$out.agent.err" || true)" = 0
[ "$failures" = 0 ] || { echo "$failures check(s) failed; logs in $out.*" >&2; exit 1; }
echo "agent check passed ($distro)"
