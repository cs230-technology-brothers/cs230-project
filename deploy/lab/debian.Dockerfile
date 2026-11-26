# Lab host: Debian 12 with systemd as PID 1 (`just lab-host-up debian`). Disposable; never a real host.
FROM debian:12
ENV container=docker DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        systemd systemd-sysv dbus bash zsh dash busybox tmux python3 git procps util-linux binutils ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
COPY systemd-container.sh /tmp/
RUN sh /tmp/systemd-container.sh && rm /tmp/systemd-container.sh
STOPSIGNAL SIGRTMIN+3
CMD ["/sbin/init"]
