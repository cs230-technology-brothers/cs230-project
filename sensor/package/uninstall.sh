#!/bin/sh
# Remove the ROGUE sensor: stop and disable the units, then delete them, /opt/rogue, /etc/rogue, /var/lib/rogue (the
# spool and the host token), /usr/local/bin/rogue-sensor and the users rogue-capture and rogue. Run as root:
#   sudo /opt/rogue/uninstall.sh [--yes]      (or: sudo rogue-sensor uninstall [--yes])
# The host stays listed on the server; revoke it there.
set -eu

UNITS="rogue-agent.service rogue-capture.service"
UNIT_DIR=/etc/systemd/system

die() { echo "uninstall.sh: $*" >&2; exit 1; }

yes=false
for arg in "$@"; do
    case $arg in
        -y|--yes) yes=true ;;
        -h|--help) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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

# Leftover processes of the service users (an admin's `rogue-sensor` run) would block userdel.
for user in rogue rogue-capture; do
    if getent passwd "$user" >/dev/null; then
        pkill -KILL -u "$user" 2>/dev/null || true
        for _ in 1 2 3 4 5; do pgrep -u "$user" >/dev/null || break; sleep 1; done
    fi
done

if [ -L /usr/local/bin/rogue-sensor ] && [ "$(readlink /usr/local/bin/rogue-sensor)" = /opt/rogue/bin/rogue-sensor ]; then
    rm -f /usr/local/bin/rogue-sensor
fi
rm -rf /opt/rogue /etc/rogue /var/lib/rogue /run/rogue

for user in rogue-capture rogue; do
    if getent passwd "$user" >/dev/null; then
        userdel "$user"
    fi
done
for group in rogue-capture rogue; do
    if getent group "$group" >/dev/null; then
        groupdel "$group"
    fi
done
echo "rogue sensor removed; revoke this host on the server"
