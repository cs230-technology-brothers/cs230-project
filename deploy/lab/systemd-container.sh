#!/bin/sh
# Trim systemd to what boots in an unprivileged container: no udev, kernel mounts, gettys or first-boot prompts.
set -eu
systemctl mask \
    systemd-udevd.service systemd-udevd-control.socket systemd-udevd-kernel.socket systemd-udev-trigger.service \
    systemd-modules-load.service systemd-remount-fs.service systemd-firstboot.service systemd-sysctl.service \
    sys-kernel-config.mount sys-kernel-debug.mount sys-kernel-tracing.mount sys-fs-fuse-connections.mount \
    proc-sys-fs-binfmt_misc.automount dev-hugepages.mount getty.target console-getty.service \
    systemd-timesyncd.service apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1 || true
systemctl set-default multi-user.target
# Empty machine-id: systemd generates one per container at boot.
: > /etc/machine-id
