# rogue-web: Caddy plus the static site. Build from deploy/: docker build -f proxy/Dockerfile .
# Phase 1 ships a placeholder page; the SPA build replaces proxy/site in phase 4. Plain HTTP only (no TLS).
FROM caddy:2.11.7-alpine
# Run as nobody-like uid 65532: drop the file capability (it would fail under cap_drop ALL). Compose mounts tmpfs
# over /data and /config.
RUN apk add --no-cache libcap-utils \
    && setcap -r /usr/bin/caddy \
    && apk del libcap-utils \
    && mkdir -p /data/caddy /config/caddy \
    && chown -R 65532:65532 /data /config
COPY Caddyfile /etc/caddy/Caddyfile
COPY proxy/site /srv/site
USER 65532:65532
EXPOSE 8080
