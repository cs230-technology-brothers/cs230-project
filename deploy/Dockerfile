# syntax=docker/dockerfile:1
# rogue-server: one image for every Python role (api, worker, migrate, models); the role is the command.
# Build from the repo root: docker build -f deploy/Dockerfile .   The `authorship` and `server` dependency groups come
# with CPU torch by default; --build-arg TORCH_FLAVOR=cu130 keeps the locked CUDA torch instead (architecture.md
# question 6).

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
# The lock pins torch to the cu130 index. For the CPU flavor the locked torch and every CUDA package are skipped and
# the CPU wheel (x86_64: +cpu, aarch64: the plain wheel) is installed from the CPU index. The training packages of
# the authorship group stay out: the serving path (Predictor(serving=True), rogue_authorship.text) imports none of them
# (tests/authorship/test_predict.py blocks them), so it needs torch, transformers, scipy, pandas and tokenizers only.
ARG TORCH_FLAVOR=cpu
ARG ML_SKIP="accelerate datasets duckdb evaluate matplotlib scikit-learn sentence-transformers setfit"
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; \
    skip=""; for p in $ML_SKIP; do skip="$skip --no-install-package $p"; done; \
    case "$TORCH_FLAVOR" in \
      cpu) for p in torch $(grep -oE '^name = "(nvidia-[a-z0-9-]+|cuda-[a-z-]+|triton)"' uv.lock | cut -d'"' -f2); do \
             skip="$skip --no-install-package $p"; done ;; \
      cu130) ;; \
      *) echo "TORCH_FLAVOR must be cpu or cu130" >&2; exit 1 ;; \
    esac; \
    echo "$skip" > /tmp/uv-skip; \
    uv sync --frozen --no-dev --group authorship --group server --no-install-project $skip
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$TORCH_FLAVOR" = cpu ]; then \
      version=$(sed -n '/^name = "torch"$/{n;s/^version = "\([0-9.]*\).*/\1/p;q}' uv.lock); \
      uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==$version"; \
    fi
# Editable on purpose: rogue_authorship.release derives its root (/app/runs, the model volume) from its own path.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --inexact --no-dev --group authorship --group server $(cat /tmp/uv-skip)

FROM python:3.13.17-slim-bookworm
RUN useradd --system --uid 10001 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin rogue \
    && mkdir -p /app/runs /exports /state \
    && chown rogue:rogue /app/runs /exports /state \
    && chmod 0700 /state
COPY --from=build /app /app
# The root fs is read-only: library caches go to the tmpfs.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/tmp/hf \
    XDG_CACHE_HOME=/tmp/cache
WORKDIR /app
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "rogue_server.api"]
