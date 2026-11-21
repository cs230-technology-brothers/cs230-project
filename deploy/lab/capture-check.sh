#!/usr/bin/env bash
# rogue-capture lab check (M2a). Development machine only: needs `just lab-host-up <distro>` and `just sensor-build`
# (`just lab-capture-check <distro>` does the build). Runs rogue-capture inside lab host rogue-lab-<distro>, scoped
# in-kernel to that container's cgroup, drives commands inside and outside the scope, then checks the records with
# capture_check.py. Phase 1 uses --dump-json; phase 2 runs capture as user rogue-capture with ambient
# CAP_BPF/CAP_PERFMON (the systemd shape) and talks to it over the socket. Output: /tmp/capture-<distro>.*
set -euo pipefail
distro=${1:-ubuntu}
out=/tmp/capture-$distro
lab=rogue-lab-$distro
# An interactive bash on a pty whose parent is python, not a shell: script(1) would start it as $SHELL -c, a
# top-level -c that is scored like any other.
pty_bash=(python3 -c 'import pty; pty.spawn(["bash", "--norc", "-i"])')
image=rogue-lab:$distro
here=$(dirname "$0")

wait_for() { # file pattern
    for _ in $(seq 100); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
    echo "timed out waiting for $2 in $1" >&2
    return 1
}
in_lab() { docker exec "$lab" "$@"; }

docker cp -q sensor/bin/rogue-capture "$lab":/usr/local/sbin/rogue-capture
docker cp -q sensor/bin/capture-peek "$lab":/usr/local/sbin/capture-peek
in_lab sh -euc '
    ln -f /usr/bin/dash /usr/local/bin/hl-dash
    ln -sf /bin/busybox /usr/local/bin/ash
    cp /usr/bin/bash /usr/local/bin/bash-copy
    getent group rogue >/dev/null || groupadd --system rogue
    id rogue >/dev/null 2>&1 || useradd --system -g rogue -M -s /usr/sbin/nologin rogue
    id rogue-capture >/dev/null 2>&1 || useradd --system -U -G rogue -M -s /usr/sbin/nologin rogue-capture
    pkill -x rogue-capture || true'
in_lab find /sys/fs/cgroup -type d -printf '%i\n' >"$out.cgroups"

# --- Phase 1: --dump-json, the whole lab host (its cgroup namespace root).
in_lab rogue-capture --dump-json --scope cgroup:/ --stats-interval 2s >"$out.jsonl" 2>"$out.err" &
cap=$!
wait_for "$out.jsonl" '"type":"hello"'

{ sleep 1; printf 'echo typed-M2\n'; sleep 0.5; printf 'ls /tmp | wc -l\n'; sleep 0.5
  printf 'echo cont-M2 \\\n'; sleep 0.3; printf 'second-line\n'; sleep 0.5; printf 'exit\n'; sleep 0.5; } |
    docker exec -i "$lab" "${pty_bash[@]}" >/dev/null
in_lab sh -c '
    bash -c "echo bash-c-M2"
    sh -c "echo sh-c-M2"
    dash -c "echo dash-c-M2"
    zsh -c "echo zsh-c-M2"
    hl-dash -c "echo hardlink-M2"
    bash -c "exec -a fakename bash -c \"echo exec-a-M2\""
    busybox sh -c "echo busybox-sh-M2"
    ash -c "echo busybox-ash-symlink-M2"
    bash -c "exec -a sh /bin/busybox -c \"echo busybox-exec-a-sh-M2\""
    busybox ls / >/dev/null
    bash-copy -c "echo copy-M2"
    bash -c ": exit7-M2; exit 7" || true
    bash -c ": sig-M2; kill -TERM \$\$" || true
    bash -c ": long-argv-M2 $(head -c 20000 /dev/zero | tr "\0" a)"
    tmux new -d -s m2 "bash --norc -i"; sleep 1; tmux send-keys -t m2 "echo tmux-M2" Enter; sleep 1; tmux kill-server
' >/dev/null

# Out of scope: another lab host, a plain container, a container sharing this image's bash inode, and this host.
other=rogue-lab-$([[ $distro == ubuntu ]] && echo debian || echo ubuntu)
if docker ps -q --filter "name=^$other\$" | grep -q .; then docker exec "$other" bash -c 'echo other-lab-M2' >/dev/null; fi
docker run --rm debian:12 bash -c 'echo outside-M2' >/dev/null
{ sleep 1; printf 'echo outside-readline-M2\n'; sleep 0.5; printf 'exit\n'; sleep 0.5; } |
    docker run --rm -i "$image" "${pty_bash[@]}" >/dev/null
env true host-M2  # an exec on this host (a bare `true` is a builtin; macOS has no /bin/true)
bash -c 'echo host-M2' >/dev/null

sleep 2.5
in_lab pkill -TERM -x rogue-capture
wait "$cap"

# --- Phase 2: the socket, with capture as rogue-capture (ambient caps) and the agent as rogue.
as_agent=(setpriv --reuid rogue --regid rogue --clear-groups)
in_lab install -d -m 0750 -o rogue-capture -g rogue /run/rogue
in_lab setpriv --reuid rogue-capture --regid rogue-capture --init-groups --inh-caps +bpf,+perfmon \
    --ambient-caps +bpf,+perfmon rogue-capture --scope cgroup:/ --agent-uid rogue --stats-interval 2s 2>"$out.sock.err" &
cap=$!
wait_for "$out.sock.err" '"msg":"listening"'
in_lab stat -c '%a %U %G' /run/rogue/capture.sock >"$out.sock.mode"

# Root is not the agent uid: the connection is closed before hello. nobody is not in group rogue: EACCES.
if in_lab capture-peek -timeout 3s >/dev/null 2>&1; then echo "root peer was served" >&2; exit 1; fi
if in_lab setpriv --reuid nobody --regid nogroup --clear-groups capture-peek -timeout 3s >/dev/null 2>"$out.sock.nobody"; then
    echo "nobody peer was served" >&2; exit 1
fi

in_lab "${as_agent[@]}" capture-peek -match sock-M2 -timeout 20s >"$out.sock.jsonl" &
peek=$!
wait_for "$out.sock.jsonl" '"type":"hello"'
if in_lab "${as_agent[@]}" capture-peek -timeout 3s >/dev/null 2>&1; then echo "second agent was served" >&2; exit 1; fi
in_lab bash -c 'echo sock-M2' >/dev/null
wait "$peek"

# Self-exclusion: an agent that execs after the handshake keeps its tgid, so its exec and exit are dropped in-kernel.
in_lab "${as_agent[@]}" python3 -c '
import os, socket, struct, time
s = socket.socket(socket.AF_UNIX)
s.connect("/run/rogue/capture.sock")
n, t, _ = struct.unpack("<IHH", s.recv(8, socket.MSG_WAITALL))
assert t == 1 and s.recv(n, socket.MSG_WAITALL)[:4] == b"RGCP"
s.sendall(struct.pack("<IHH4sHH", 8, 2, 0, b"RGCP", 1, 0))
time.sleep(1)
os.set_inheritable(s.fileno(), True)
os.execv("/bin/sh", ["sh", "-c", ": self-excl-M2; sleep 1"])
'
sleep 3
in_lab pkill -TERM -x rogue-capture
wait "$cap"
in_lab test ! -e /run/rogue/capture.sock

uv run python "$here/capture_check.py" "$out"
