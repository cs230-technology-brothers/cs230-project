"""Refuse a stack configuration the stack or the app would refuse anyway, before compose starts anything.

    python deploy/stack_check.py [PATH]

Reads deploy/.env (or PATH), repeats the app's development-mode and model-source rules (architecture.md section 8)
with the server's own helpers, and adds what only compose can know: it never has TLS, so the published port must be
on loopback in every profile, and the public URL, hostname and port must agree with the proxy's Host allow-list.
Prints variable names only, never values.
"""

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path

from rogue_server.settings import bare_origin, is_loopback_bind, is_loopback_public_url, public_url_allowed

HERE = Path(__file__).resolve().parent
HOSTNAME = re.compile(r"[A-Za-z0-9.-]+")  # reaches the Caddyfile's Host expression, so no quotes or brackets
DEFAULT_PORT = "8080"


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            env[name.strip()] = value.strip()
    return env


# Compose prefers a variable in the shell's environment over the same one in the file, so the checks see the shell's.
CHECKED = (
    "ROGUE_ENV",
    "ROGUE_HOSTNAME",
    "ROGUE_HTTP_PORT",
    "ROGUE_BIND_ADDR",
    "ROGUE_PUBLIC_URL",
    "ROGUE_MODELS_SOURCE",
    "ROGUE_SENSOR_SERVER_URL",
)
# Compose's dotenv parser accepts these spellings, read_env does not: a variable written that way would pass unseen.
OTHER_SPELLING = re.compile(r"(?:export\s+)?([A-Z][A-Z0-9_]*)\s*:\s*\S|export\s+([A-Z][A-Z0-9_]*)\s*=")


def other_spellings(path: Path) -> list[str]:
    found = (OTHER_SPELLING.match(line.strip()) for line in path.read_text().splitlines())
    return sorted({match[1] or match[2] for match in found if match})


def with_shell(env: dict[str, str], shell: Mapping[str, str]) -> dict[str, str]:
    return env | {name: shell[name] for name in CHECKED if name in shell}


def problems(env: dict[str, str]) -> list[str]:
    found: list[str] = []
    hostname = env.get("ROGUE_HOSTNAME", "")
    if not HOSTNAME.fullmatch(hostname):
        found.append("ROGUE_HOSTNAME")
    port = env.get("ROGUE_HTTP_PORT") or DEFAULT_PORT
    if not (port.isascii() and port.isdigit() and 0 < int(port) < 65536):
        found.append("ROGUE_HTTP_PORT")
    bind = env.get("ROGUE_BIND_ADDR", "")
    if not is_loopback_bind(bind):  # compose never has TLS; a TLS front on this host proxies to 127.0.0.1
        found.append("ROGUE_BIND_ADDR")
    url = env.get("ROGUE_PUBLIC_URL", "")
    if env.get("ROGUE_ENV", "production") == "development":
        if not is_loopback_public_url(url):
            found.append("ROGUE_PUBLIC_URL")
    else:
        if url and not public_url_allowed(url, bind):
            found.append("ROGUE_PUBLIC_URL")
        source = env.get("ROGUE_MODELS_SOURCE", "model-cache")
        if "/" in source or source.startswith("."):
            found.append("ROGUE_MODELS_SOURCE")
    origin = bare_origin(url)
    sensor_url = env.get("ROGUE_SENSOR_SERVER_URL", "")
    if sensor_url and bare_origin(sensor_url) is None:
        found.append("ROGUE_SENSOR_SERVER_URL")
    # The proxy answers http origins only for these Host values on the published port.
    wrong_host = origin and (
        origin.hostname not in (hostname, "localhost", "127.0.0.1") or str(origin.port or 80) != port
    )
    if origin and origin.scheme == "http" and wrong_host and "ROGUE_PUBLIC_URL" not in found:
        found.append("ROGUE_PUBLIC_URL")
    return found


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else HERE / ".env"
    if not path.exists():
        print(f"stack-check: {path} is missing; run `just stack-env` or `just stack-env-dev`", file=sys.stderr)
        return 1
    found = other_spellings(path) + problems(with_shell(read_env(path), os.environ))
    if found:
        print(f"stack-check: refusing to start: fix these variables: {', '.join(found)}", file=sys.stderr)
        return 78
    # Compose bind-mounts ../dist (sensor packages); a missing source would be created by the daemon as root.
    (HERE.parent / "dist").mkdir(exist_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
