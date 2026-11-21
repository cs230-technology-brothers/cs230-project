# rogue-web: the SPA build (Node stage) served by Caddy. Build from the repository root: docker build -f deploy/proxy/Dockerfile .
# Plain HTTP only (no TLS). The runtime stage has no Node.
FROM node:22.23.4-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-fund --no-audit
COPY web/ ./
# Regenerate the client types from openapi.json so a stale schema.d.ts cannot ship; the vite build does not typecheck.
RUN npm run gen && npx tsc --noEmit && npm run build

FROM caddy:2.11.7-alpine
# Run as nobody-like uid 65532: drop the file capability (it would fail under cap_drop ALL). Compose mounts tmpfs
# (owned by 65532) over /data and /config.
RUN apk add --no-cache libcap-utils \
    && setcap -r /usr/bin/caddy \
    && apk del libcap-utils
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=web /web/dist /srv/site
USER 65532:65532
EXPOSE 8080
