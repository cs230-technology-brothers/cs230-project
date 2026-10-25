"""Refuse a stack configuration the app would refuse anyway, before compose starts anything.

    python deploy/stack_check.py [PATH]

Reads deploy/.env (or PATH), repeats the development-mode and model-source rules of architecture.md section 8 with the
server's own helpers, and prints variable names only, never values.
"""

import sys
from pathlib import Path

from rogue_server.settings import is_loopback_bind, is_loopback_public_url, public_url_allowed

HERE = Path(__file__).resolve().parent


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            env[name.strip()] = value.strip()
    return env


def problems(env: dict[str, str]) -> list[str]:
    found = []
    if env.get("ROGUE_ENV", "production") == "development":
        if not is_loopback_bind(env.get("ROGUE_BIND_ADDR", "")):
            found.append("ROGUE_BIND_ADDR")
        if not is_loopback_public_url(env.get("ROGUE_PUBLIC_URL", "")):
            found.append("ROGUE_PUBLIC_URL")
    else:
        if env.get("ROGUE_PUBLIC_URL") and not public_url_allowed(
            env["ROGUE_PUBLIC_URL"], env.get("ROGUE_BIND_ADDR", "")
        ):
            found.append("ROGUE_PUBLIC_URL")
        source = env.get("ROGUE_MODELS_SOURCE", "model-cache")
        if "/" in source or source.startswith("."):
            found.append("ROGUE_MODELS_SOURCE")
    return found


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else HERE / ".env"
    if not path.exists():
        print(f"stack-check: {path} is missing; run `just stack-env` or `just stack-env-dev`", file=sys.stderr)
        return 1
    found = problems(read_env(path))
    if found:
        print(f"stack-check: refusing to start: fix these variables: {', '.join(found)}", file=sys.stderr)
        return 78
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
