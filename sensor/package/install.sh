#!/bin/sh
# Install or upgrade the ROGUE sensor from this unpacked package. Run as root on a lab host:
#   sudo ./install.sh [--lab-host]
# Installs to /opt/rogue (root-owned), links /usr/local/bin/rogue-sensor, creates the users rogue-capture and rogue,
# writes /etc/rogue/sensor.toml (kept on upgrade) and the systemd units. It does not enable or start them:
# `sudo rogue-sensor enroll --server URL` does. Idempotent; on an upgrade, running units are restarted.
set -eu

PREFIX=/opt/rogue
CONF_DIR=/etc/rogue
CONF=$CONF_DIR/sensor.toml
STATE_DIR=/var/lib/rogue
UNIT_DIR=/etc/systemd/system
UNITS="rogue-capture.service rogue-agent.service"
LINK=/usr/local/bin/rogue-sensor

die() { echo "install.sh: $*" >&2; exit 1; }

lab_host=false
for arg in "$@"; do
    case $arg in
        --lab-host) lab_host=true ;;
        -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument $arg (usage: install.sh [--lab-host])" ;;
    esac
done

here=$(cd "$(dirname "$0")" && pwd)
version=$(sed -n 's/^version=//p' "$here/VERSION")
arch=$(sed -n 's/^arch=//p' "$here/VERSION")
[ -n "$version" ] && [ -x "$here/bin/rogue-capture" ] || die "run install.sh from the unpacked package directory"

# --- Checks.
[ "$(id -u)" = 0 ] || die "must run as root: sudo $0 $*"
case $(uname -m) in
    aarch64|arm64) machine=arm64 ;;
    x86_64|amd64) machine=amd64 ;;
    *) machine=$(uname -m) ;;
esac
[ "$machine" = "$arch" ] || die "this package is for linux-$arch, this machine is $(uname -m)"
kernel=$(uname -r)
major=${kernel%%.*}
minor=${kernel#*.}
minor=${minor%%[!0-9]*}
if [ "$major" -lt 6 ] || { [ "$major" -eq 6 ] && [ "${minor:-0}" -lt 6 ]; }; then
    die "kernel $kernel is too old: 6.6 or newer is needed (uprobe_multi)"
fi
[ -r /sys/kernel/btf/vmlinux ] || die "no kernel BTF (/sys/kernel/btf/vmlinux): a CONFIG_DEBUG_INFO_BTF kernel is needed"
[ -f /sys/fs/cgroup/cgroup.controllers ] || die "cgroup v2 is not mounted at /sys/fs/cgroup"
[ -d /run/systemd/system ] && command -v systemctl >/dev/null || die "systemd is not running"
for tool in useradd groupadd usermod getent install; do
    command -v "$tool" >/dev/null || die "$tool is missing"
done
nologin=$(command -v nologin || echo /usr/sbin/nologin)

# --- Users: rogue (the agent; group rogue) and rogue-capture (also in group rogue, for the socket directory).
getent group rogue >/dev/null || groupadd --system rogue
if ! getent passwd rogue >/dev/null; then
    useradd --system --gid rogue --no-create-home --home-dir /nonexistent --shell "$nologin" \
        --comment "ROGUE sensor agent" rogue
fi
if ! getent passwd rogue-capture >/dev/null; then
    useradd --system --user-group --groups rogue --no-create-home --home-dir /nonexistent --shell "$nologin" \
        --comment "ROGUE sensor capture" rogue-capture
else
    usermod --append --groups rogue rogue-capture
fi

# --- Files: a fresh tree next to the old one, then swapped in.
new=$(mktemp -d /opt/.rogue.new.XXXXXX)
trap 'rm -rf "$new"' EXIT
for part in VERSION README bin lib python systemd uninstall.sh; do
    cp -R "$here/$part" "$new/"
done
chown -R root:root "$new"
chmod -R u+rwX,go+rX,go-w "$new"
chmod 0755 "$new"
if [ -e "$PREFIX" ] || [ -L "$PREFIX" ]; then
    old=$(mktemp -d /opt/.rogue.old.XXXXXX)
    mv "$PREFIX" "$old/"
    mv "$new" "$PREFIX"
    rm -rf "$old"
else
    mv "$new" "$PREFIX"
fi
trap - EXIT
ln -sfn "$PREFIX/bin/rogue-sensor" "$LINK"

# --- Config (kept on upgrade). scope = the root of the visible cgroup tree: the container in a container with a
# private cgroup namespace; on a real host the true root, which rogue-capture refuses unless lab_host = true.
install -d -m 0750 -o root -g rogue "$CONF_DIR"
if [ ! -f "$CONF" ]; then
    tmp=$(mktemp "$CONF_DIR/.sensor.toml.XXXXXX")
    cat >"$tmp" <<EOF
# ROGUE sensor settings (rogue-capture reads scope and lab_host; the agent the rest).
scope = "cgroup:/"
lab_host = $lab_host
socket = "/run/rogue/capture.sock"
state_dir = "$STATE_DIR"
EOF
    chown root:rogue "$tmp"
    chmod 0640 "$tmp"
    mv "$tmp" "$CONF"
elif [ "$lab_host" = true ] && ! grep -q '^lab_host = true' "$CONF"; then
    sed -i 's/^lab_host = .*/lab_host = true/' "$CONF"
    grep -q '^lab_host = true' "$CONF" || echo 'lab_host = true' >>"$CONF"
fi
chown root:rogue "$CONF"
chmod 0640 "$CONF"
install -d -m 0700 -o rogue -g rogue "$STATE_DIR"

# --- Units: installed, not enabled or started.
for unit in $UNITS; do
    install -m 0644 -o root -g root "$PREFIX/systemd/$unit" "$UNIT_DIR/$unit"
done
systemctl daemon-reload
for unit in $UNITS; do
    systemctl try-restart "$unit"
done

echo "installed rogue-sensor $version in $PREFIX (lab_host = $(sed -n 's/^lab_host = //p' "$CONF"))"
if [ -s "$STATE_DIR/host.json" ]; then
    echo "already enrolled: sudo rogue-sensor status"
else
    echo "next: sudo rogue-sensor enroll --server https://SERVER   (the enrollment token is asked for, not echoed)"
fi
