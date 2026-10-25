# syntax=docker/dockerfile:1
# rogue-server: one image for every Python role (api, worker, migrate, models); the role is the command.
# Build from project/: docker build -f deploy/Dockerfile .   No `ml` group (no torch) until phase 3.

FROM ghcr.io/astral-sh/uv:0.13.0 AS uv

FROM python:3.13.17-slim-bookworm AS build
COPY --from=uv /uv /uvx /bin/
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group server --no-group ml --no-install-project
# Editable on purpose: rogue_authorship.release derives its root (/app/runs, the model volume) from its own path.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group server --no-group ml

FROM python:3.13.17-slim-bookworm
RUN useradd --system --uid 10001 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin rogue \
    && mkdir -p /app/runs /exports /state \
    && chown rogue:rogue /app/runs /exports /state \
    && chmod 0700 /state
COPY --from=build /app /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "rogue_server.api"]
