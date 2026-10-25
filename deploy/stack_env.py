"""Write deploy/.env from deploy/.env.example with a random value for every CHANGE_ME secret.

    python deploy/stack_env.py [--dev] [--force] [--out PATH]

Refuses to overwrite an existing file without --force, writes it with mode 0600 and prints variable names only, never
values. --dev writes the development profile: a loopback origin, the fake scorer and a random dev enroll token.
"""

import argparse
import os
import re
import secrets
import string
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACEHOLDER = "CHANGE_ME"
TOKEN_ID_ALPHABET = string.ascii_letters + string.digits

# What `just stack-env-dev` changes besides the secrets (architecture.md section 8, "Development mode").
DEV_VALUES = {
    "ROGUE_ENV": "development",
    "ROGUE_PUBLIC_URL": "https://rogue.localhost:8443",
    "ROGUE_HOSTNAME": "rogue.localhost",
    "ROGUE_BIND_ADDR": "127.0.0.1",
    "ROGUE_HSTS_MAX_AGE": "0",
    "ROGUE_SCORER": "fake",
    "ROGUE_MODEL_RELEASE": "",  # the phase 1 `models` stub refuses a pinned release
}


def new_secret() -> str:
    """43 URL-safe characters (256 bits), so a value can sit in a DATABASE_URL without quoting."""
    return secrets.token_urlsafe(32)


def new_enroll_token() -> str:
    """rge_<id>.<secret>: a 12-character id and 32 random bytes, base64url (ADR 0005)."""
    token_id = "".join(secrets.choice(TOKEN_ID_ALPHABET) for _ in range(12))
    return f"rge_{token_id}.{new_secret()}"


def render(template: str, dev: bool) -> tuple[str, list[str]]:
    """Returns the new file text and the names of the generated variables."""
    overrides = dict(DEV_VALUES) if dev else {}
    generated: list[str] = []
    if dev:
        overrides["ROGUE_DEV_ENROLL_TOKEN"] = new_enroll_token()
        generated.append("ROGUE_DEV_ENROLL_TOKEN")
    lines = []
    for line in template.splitlines():
        match = re.fullmatch(r"([A-Z][A-Z0-9_]*)=(.*)", line)
        if match:
            name, value = match.groups()
            if name in overrides:
                line = f"{name}={overrides.pop(name)}"
            elif value == PLACEHOLDER:
                line = f"{name}={new_secret()}"
                generated.append(name)
        lines.append(line)
    if overrides:
        raise SystemExit(f"stack-env: the template lacks {', '.join(sorted(overrides))}")
    return "\n".join(lines) + "\n", generated


def write_private(path: Path, text: str, force: bool) -> None:
    """Mode 0600 from the first byte. With force the old file is replaced atomically."""
    if path.exists() and not force:
        raise SystemExit(f"stack-env: {path} exists; pass --force to replace it (this rotates every secret)")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.")  # mkstemp creates the file with mode 0600
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev", action="store_true", help="development profile (loopback, fake scorer, dev token)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file (rotates every secret)")
    parser.add_argument("--template", type=Path, default=HERE / ".env.example")
    parser.add_argument("--out", type=Path, default=HERE / ".env")
    args = parser.parse_args(argv)
    text, generated = render(args.template.read_text(), args.dev)
    write_private(args.out, text, args.force)
    mode = "development" if args.dev else "production"
    print(f"wrote {args.out} (0600, {mode}); generated: {', '.join(generated)}")
    if "ROGUE_BOOTSTRAP_ADMIN_PASSWORD" in generated:
        print("the first admin's password is ROGUE_BOOTSTRAP_ADMIN_PASSWORD in that file (changed at first login)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
