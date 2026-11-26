#!/bin/sh
# Remove the ROGUE sensor: stop and disable the units, then delete them, /opt/rogue, /etc/rogue, the state directory
# (state_dir in sensor.toml, default /var/lib/rogue: the spool and the host token), /usr/local/bin/rogue-sensor and
# the users rogue-capture and rogue (only those install.sh created). Run as root:
#   sudo /opt/rogue/uninstall.sh [--yes]      (or: sudo rogue-sensor uninstall [--yes])
# The host stays listed on the server; revoke it there.
set -eu

UNITS="rogue-agent.service rogue-capture.service"
UNIT_DIR=/etc/systemd/system
ACCOUNTS=/etc/rogue/accounts
STATE_DIR=/var/lib/rogue

die() { echo "uninstall.sh: $*" >&2; exit 1; }

yes=false
for arg in "$@"; do
    case $arg in
        -y|--yes) yes=true ;;
        -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument $arg (usage: uninstall.sh [--yes])" ;;
    esac
done
[ "$(id -u)" = 0 ] || die "must run as root: sudo $0 $*"
if [ "$yes" != true ]; then
    printf 'Remove the ROGUE sensor, its spool and its host token from this machine? [y/N] '
    read -r answer || answer=
    case $answer in y|Y|yes|YES) ;; *) echo "nothing removed"; exit 1 ;; esac
fi

if command -v systemctl >/dev/null && [ -d /run/systemd/system ]; then
    for unit in $UNITS; do
        systemctl disable --now "$unit" >/dev/null 2>&1 || true
    done
fi
for unit in $UNITS; do
    rm -f "$UNIT_DIR/$unit"
    rm -rf "$UNIT_DIR/$unit.d"
done
if command -v systemctl >/dev/null && [ -d /run/systemd/system ]; then
    systemctl daemon-reload
    systemctl reset-failed $UNITS >/dev/null 2>&1 || true
fi

# Only accounts install.sh created and recorded with their current id are killed and deleted.
id_of() { getent "$1" "$2" | cut -d: -f3; }
ours() { [ -f "$ACCOUNTS" ] && getent "$1" "$2" >/dev/null && grep -qx "$1 $2 $(id_of "$1" "$2")" "$ACCOUNTS"; }

# The configured state directory, read with the bundled Python's tomllib (the parser the agent uses); it is removed
# only if it is a real directory owned by the rogue user, so a mistyped state_dir never deletes someone else's tree.
state_dirs=$STATE_DIR
if [ -f /etc/rogue/sensor.toml ] && [ -x /opt/rogue/python/bin/python3 ]; then
    configured=$(/opt/rogue/python/bin/python3 -I -B -c \
        'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb")).get("state_dir", ""))' \
        /etc/rogue/sensor.toml 2>/dev/null) || configured=
    case $configured in
        ""|"$STATE_DIR") ;;
        /*) state_dirs="$STATE_DIR
$configured" ;;
        *) echo "uninstall.sh: state_dir $configured in sensor.toml is not absolute; left in place" >&2 ;;
    esac
fi
remove_state=""
if ours passwd rogue; then
    rogue_uid=$(id_of passwd rogue)
    while IFS= read -r dir; do
        if [ -d "$dir" ] && [ ! -L "$dir" ] && [ "$(stat -c %u "$dir")" = "$rogue_uid" ]; then
            remove_state="$remove_state$dir
"
        elif [ -e "$dir" ] || [ -L "$dir" ]; then
            echo "uninstall.sh: $dir is not a directory owned by rogue; left in place" >&2
        fi
    done <<EOF
$state_dirs
EOF
else
    echo "uninstall.sh: no rogue user recorded by install.sh; state directories left in place: $state_dirs" >&2
fi

# Leftover processes of the service users (an admin's `rogue-sensor` run) would block userdel. Only those in this
# host's pid and user namespace: a container user with the same uid number (999 in the postgres image) is not ours.
for user in rogue rogue-capture; do
    if ours passwd "$user"; then
        pkill -KILL --ns 1 --nslist pid,user -u "$user" 2>/dev/null || true
        for _ in 1 2 3 4 5; do pgrep --ns 1 --nslist pid,user -u "$user" >/dev/null || break; sleep 1; done
    fi
done

if [ -L /usr/local/bin/rogue-sensor ] && [ "$(readlink /usr/local/bin/rogue-sensor)" = /opt/rogue/bin/rogue-sensor ]; then
    rm -f /usr/local/bin/rogue-sensor
fi
while IFS= read -r dir; do
    [ -n "$dir" ] && rm -rf -- "$dir"
done <<EOF
$remove_state
EOF
rm -rf /opt/rogue /run/rogue

for user in rogue-capture rogue; do
    if ours passwd "$user"; then
        userdel "$user"
    elif getent passwd "$user" >/dev/null; then
        echo "uninstall.sh: user $user was not created by install.sh; left in place" >&2
    fi
done
for group in rogue-capture rogue; do
    if ours group "$group"; then
        groupdel "$group"
    elif getent group "$group" >/dev/null; then
        echo "uninstall.sh: group $group was not created by install.sh; left in place" >&2
    fi
done
rm -rf /etc/rogue
echo "rogue sensor removed; revoke this host on the server"
