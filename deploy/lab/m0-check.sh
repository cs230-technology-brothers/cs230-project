#!/usr/bin/env bash
# M0 spike check: runs the spike in lab host rogue-lab-<distro>, drives commands inside and outside its scope, and
# writes the events to <out>.jsonl. Development machine only; needs `just lab-host-up <distro>` and `just sensor-build`.
set -euo pipefail
distro=${1:-ubuntu}
out=${2:-/tmp/m0-$distro.jsonl}
lab=rogue-lab-$distro
image=rogue-lab:$distro

docker cp -q sensor/bin/m0spike "$lab":/usr/local/sbin/m0spike
docker exec "$lab" sh -euc '
    ln -f /usr/bin/dash /usr/local/bin/hl-dash
    ln -sf /bin/busybox /usr/local/bin/ash
    cp /usr/bin/bash /usr/local/bin/bash-copy'

docker exec "$lab" /usr/local/sbin/m0spike -duration 40s >"$out" 2>"$out.err" &
spike=$!
for _ in $(seq 50); do grep -q '"ready"' "$out.err" 2>/dev/null && break; sleep 0.2; done
cat "$out.err"

# In scope: the lab host itself.
{ sleep 1; printf 'echo typed-M0\n'; sleep 0.5; printf 'ls /tmp | wc -l\n'; sleep 0.5
  printf 'echo cont-M0 \\\n'; sleep 0.3; printf 'second-line\n'; sleep 0.5; printf 'exit\n'; sleep 0.5; } |
    docker exec -i "$lab" script -qfc 'bash --norc -i' /dev/null >/dev/null
docker exec "$lab" sh -c '
    bash -c "echo bash-c-M0"
    sh -c "echo sh-c-M0"
    dash -c "echo dash-c-M0"
    zsh -c "echo zsh-c-M0"
    hl-dash -c "echo hardlink-M0"
    bash -c "exec -a fakename bash -c \"echo exec-a-M0\""
    busybox sh -c "echo busybox-sh-M0"
    ash -c "echo busybox-ash-symlink-M0"
    bash -c "exec -a sh /bin/busybox -c \"echo busybox-exec-a-sh-M0\""
    busybox ls / >/dev/null
    bash-copy -c "echo copy-M0"
    tmux new -d -s m0 "bash --norc -i"; sleep 1; tmux send-keys -t m0 "echo tmux-M0" Enter; sleep 1; tmux kill-server
' >/dev/null

# Out of scope: another lab host, a plain container, a container sharing the lab image's bash inode, and this host.
other=rogue-lab-$([[ $distro == ubuntu ]] && echo debian || echo ubuntu)
if docker ps -q --filter "name=^$other\$" | grep -q .; then docker exec "$other" bash -c 'echo other-lab-M0' >/dev/null; fi
docker run --rm debian:12 bash -c 'echo outside-M0' >/dev/null
{ sleep 1; printf 'echo outside-readline-M0\n'; sleep 0.5; printf 'exit\n'; sleep 0.5; } |
    docker run --rm -i "$image" script -qfc 'bash --norc -i' /dev/null >/dev/null
/bin/true host-M0
bash -c 'echo host-M0' >/dev/null

wait "$spike" || true
echo "events in $out"
