#!/bin/sh
# Install or upgrade the ROGUE sensor from this unpacked package. Run as root on a lab host:
#   sudo ./install.sh [--lab-host] [--allow-insecure-http]
# Installs to /opt/rogue (root-owned), links /usr/local/bin/rogue-sensor, creates the users rogue-capture and rogue,
# writes /etc/rogue/sensor.toml (kept on upgrade; lab_host and allow_insecure_http are set from the flags on every run)
# and the systemd units. It does not enable or start them:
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
insecure_http=false
for arg in "$@"; do
    case $arg in
        --lab-host) lab_host=true ;;
        --allow-insecure-http) insecure_http=true ;;
        -h|--help) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument $arg (usage: install.sh [--lab-host] [--allow-insecure-http])" ;;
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
# Capture excludes the agent's uid in-kernel and uninstall.sh kills and deletes these accounts, so an account that
# install.sh did not create (and record in $ACCOUNTS with its id) is refused rather than reused.
ACCOUNTS=$CONF_DIR/accounts
ACCOUNT_LIST="group:rogue group:rogue-capture passwd:rogue passwd:rogue-capture"
id_of() { getent "$1" "$2" | cut -d: -f3; }
recorded() { [ -f "$ACCOUNTS" ] && grep -qx "$1 $2 $(id_of "$1" "$2")" "$ACCOUNTS"; }
for account in $ACCOUNT_LIST; do
    kind=${account%:*}
    name=${account#*:}
    if getent "$kind" "$name" >/dev/null && ! recorded "$kind" "$name"; then
        die "the $([ "$kind" = passwd ] && echo user || echo group) $name exists but was not created by install.sh; use a host without it"
    fi
done
[ -d "$CONF_DIR" ] || install -d -m 0750 -o root -g root "$CONF_DIR"
for account in $ACCOUNT_LIST; do
    kind=${account%:*}
    name=${account#*:}
    getent "$kind" "$name" >/dev/null && continue
    case $account in
        group:*) groupadd --system "$name" ;;
        passwd:rogue)
            useradd --system --gid rogue --no-create-home --home-dir /nonexistent --shell "$nologin" \
                --comment "ROGUE sensor agent" rogue ;;
        passwd:rogue-capture)
            useradd --system --gid rogue-capture --groups rogue --no-create-home --home-dir /nonexistent \
                --shell "$nologin" --comment "ROGUE sensor capture" rogue-capture ;;
    esac
    echo "$kind $name $(id_of "$kind" "$name")" >>"$ACCOUNTS"
    chmod 0644 "$ACCOUNTS"
done
usermod --append --groups rogue rogue-capture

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
# allow_insecure_http lets the agent use plain http to a non-loopback server (the lab compose network only).
install -d -m 0750 -o root -g rogue "$CONF_DIR"
if [ ! -f "$CONF" ]; then
    tmp=$(mktemp "$CONF_DIR/.sensor.toml.XXXXXX")
    cat >"$tmp" <<EOF
# ROGUE sensor settings (rogue-capture reads scope and lab_host; the agent the rest).
scope = "cgroup:/"
lab_host = $lab_host
allow_insecure_http = $insecure_http
socket = "/run/rogue/capture.sock"
state_dir = "$STATE_DIR"
EOF
    chown root:rogue "$tmp"
    chmod 0640 "$tmp"
    mv "$tmp" "$CONF"
fi
# The two opt-ins follow this run's flags, so a re-install without them narrows an existing config.
for setting in "lab_host $lab_host" "allow_insecure_http $insecure_http"; do
    key=${setting% *}
    value=${setting#* }
    if grep -q "^$key *=" "$CONF"; then
        sed -i "s/^$key *=.*/$key = $value/" "$CONF"
    else
        echo "$key = $value" >>"$CONF"
    fi
done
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

echo "installed rogue-sensor $version in $PREFIX (lab_host = $lab_host, allow_insecure_http = $insecure_http)"
if [ -s "$STATE_DIR/host.json" ]; then
    echo "already enrolled: sudo rogue-sensor status"
else
    echo "next: sudo rogue-sensor enroll --server https://SERVER   (the enrollment token is asked for, not echoed)"
fi
