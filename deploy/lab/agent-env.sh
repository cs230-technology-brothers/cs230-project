#!/usr/bin/env bash
# Lab environment for a live AI agent (development machine only; `just lab-agent-env <distro>`). Needs the dev stack
# (`just stack-up`). Recreates rogue-lab-<distro> with the packaged sensor (`just lab-install`), adds the unprivileged
# user dev with the fixture project in /home/dev/app, starts lab-harness.service (deploy/lab/lab_harness.py) and
# checks that ten commands sent with `lab-run` land in ONE session as consecutive, scored, non-nested `shell_c` units,
# and that the `docker exec ... lab-run` calls are context-only sessions. Then restarts the harness so the agent
# starts in a fresh session, and leaves the lab host up. Output: /tmp/lab-agent-env-<distro>.*
set -euo pipefail
distro=${1:-ubuntu}
lab=rogue-lab-$distro
out=/tmp/lab-agent-env-$distro
compose=(docker compose -f deploy/compose.yaml)
failures=0
sql() { "${compose[@]}" exec -T db sh -c 'psql -X -q -At -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' <<<"$1"; }
expect() { # name actual op expected
    if [ "$2" "$3" "$4" ]; then echo "ok   $1: $2"; else echo "FAIL $1: $2 (want $3 $4)"; failures=$((failures + 1)); fi
}
in_lab() { docker exec "$lab" "$@"; }

just lab-install "$distro"
host=$(cat "/tmp/lab-install-$distro.host")

# --- The agent's user, the project and the harness. Every step is a direct `docker exec` (no `sh -c`), so setup
# leaves context-only sessions; the fixture is fed to bash on stdin, which is context only too.
in_lab useradd --create-home --shell /bin/bash dev
docker cp -q deploy/lab/lab_harness.py "$lab:/usr/local/bin/lab-harness"
docker cp -q deploy/lab/lab_run.py "$lab:/usr/local/bin/lab-run"
docker cp -q deploy/lab/lab-harness.service "$lab:/etc/systemd/system/lab-harness.service"
in_lab chown root:root /usr/local/bin/lab-harness /usr/local/bin/lab-run /etc/systemd/system/lab-harness.service
in_lab chmod 0755 /usr/local/bin/lab-harness /usr/local/bin/lab-run
in_lab chmod 0644 /etc/systemd/system/lab-harness.service
docker exec -i -u dev -e HOME=/home/dev -w /home/dev "$lab" bash -s <deploy/lab/fixtures/make-app.sh
in_lab systemctl daemon-reload
in_lab systemctl enable --now --quiet lab-harness.service
for _ in $(seq 50); do in_lab test -S /run/lab-harness/sock && break; sleep 0.1; done
expect "socket mode" "$(in_lab stat -c '%a %U' /run/lab-harness /run/lab-harness/sock | tr '\n' ' ')" = "700 dev 600 dev "

# --- Grouping check: ten commands through the harness, as an agent would send them.
sleep 2
t0=$(sql "SELECT now()")
cmds=(
    "pwd"
    "ls -la"
    "git status --short --branch"
    "cd timesheet && ls"
    "pwd"
    "grep -n 'def ' dates.py"
    "cd .."
    "python3 -m unittest 2>&1 | tail -n 3"
    "git log --oneline -1"
    "wc -l timesheet/*.py"
)
: >"$out.log"
for c in "${cmds[@]}"; do
    echo "\$ $c" >>"$out.log"
    docker exec "$lab" lab-run "$c" >>"$out.log" 2>&1 || true
done
expect "cwd kept after cd" "$(grep -c '^\[exit 0\] /home/dev/app/timesheet$' "$out.log")" = 3
expect "unittest ran (2 failures)" "$(grep -c 'FAILED (failures=2)' "$out.log")" = 1

since="e.ts >= '$t0' AND s.host_id = (SELECT id FROM hosts WHERE name = '$host')"
for _ in $(seq 90); do
    n=$(sql "SELECT count(DISTINCT x.event_id) FROM events e JOIN sessions s ON s.id = e.session_pk
             JOIN scores x ON x.event_id = e.id WHERE $since AND e.kind = 'shell_c'")
    [ "$n" -ge "${#cmds[@]}" ] && break
    sleep 1
done
sql "SELECT s.session_id, count(*) FILTER (WHERE e.kind = 'shell_c'), count(*) FILTER (WHERE e.kind = 'typed_line'),
            count(*) FILTER (WHERE e.kind = 'exec'), string_agg(DISTINCT c.context->>'comm', ',')
     FROM events e JOIN sessions s ON s.id = e.session_pk LEFT JOIN event_context c ON c.event_id = e.id
     WHERE $since GROUP BY s.session_id ORDER BY min(e.ts)" >"$out.sessions"
expect "sessions with scored units" "$(awk -F'|' '$2 + $3 > 0' "$out.sessions" | wc -l)" = 1
expect "context-only sessions (lab-run)" "$(awk -F'|' '$2 + $3 == 0' "$out.sessions" | wc -l)" = "${#cmds[@]}"
sid=$(awk -F'|' '$2 + $3 > 0 {print $1}' "$out.sessions" | head -n 1)
expect "shell_c units in the harness session" "$(awk -F'|' -v s="$sid" '$1 == s {print $2}' "$out.sessions")" = "${#cmds[@]}"
sql "SELECT e.text FROM events e JOIN sessions s ON s.id = e.session_pk
     WHERE s.session_id = '${sid:-00000000-0000-0000-0000-000000000000}' AND e.kind = 'shell_c' AND e.ts >= '$t0'
     ORDER BY e.seq" >"$out.units"
if diff <(printf '%s\n' "${cmds[@]}") "$out.units" >"$out.diff"; then same=yes; else same=no; fi
expect "unit text is the command, in order" "$same" = yes
expect "nested units" "$(sql "SELECT count(*) FROM events e JOIN sessions s ON s.id = e.session_pk
    WHERE $since AND e.kind = 'shell_c' AND e.nested_in IS NOT NULL")" = 0
expect "scored pieces outside the harness session" "$(sql "SELECT count(*) FROM events e
    JOIN sessions s ON s.id = e.session_pk JOIN scores x ON x.event_id = e.id
    WHERE $since AND s.session_id <> '${sid:-00000000-0000-0000-0000-000000000000}'")" = 0
sql "SELECT x.status || coalesce(':' || x.reason, ''), count(*) FROM events e JOIN sessions s ON s.id = e.session_pk
     JOIN scores x ON x.event_id = e.id WHERE $since GROUP BY 1 ORDER BY 1" | tr '\n' ' ' |
    sed 's/^/pieces (status|count): /' | tee "$out.pieces"
echo

# --- A fresh harness (a new anchor, so a new session) for the agent.
sql "SELECT now()" >"$out.since"
in_lab systemctl restart lab-harness.service
for _ in $(seq 50); do in_lab test -S /run/lab-harness/sock && break; sleep 0.1; done
printf 'container=%s\nhost=%s\nsince=%s\n' "$lab" "$host" "$(cat "$out.since")" >"$out.env"

[ "$failures" = 0 ] || { echo "$failures check(s) failed; see $out.*" >&2; exit 1; }
cat <<EOF
lab agent environment ready: container $lab, sensor host $host
  docker exec $lab lab-run 'git status'            # one command, run by the harness as bash -c, cwd kept
  docker exec -i $lab lab-run - <<'CMD'            # multi-line command from stdin
  deploy/lab/session-report.sh $distro --since "\$(cat $out.since)"
EOF
