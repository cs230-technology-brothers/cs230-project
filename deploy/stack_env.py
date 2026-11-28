"""Write deploy/.env from deploy/.env.example with a random value for every CHANGE_ME secret.

    python deploy/stack_env.py [--dev] [--force] [--out PATH]

Safe to re-run. If the output file exists it is rebuilt from the template: every variable already in it keeps its
value (secrets are never rotated), CHANGE_ME variables it lacks get a new random value, optional variables the template
only shows as comments (SMTP settings and the like) keep an active value, and variables the template no longer has
are dropped. A changed file is first copied to <out>.bak (0600). --dev writes the development profile (a loopback
http origin, the real scorer on the local release cache and a random dev enroll token) and reapplies its non-secret
values over the old ones; an existing dev enroll token is kept.
Switching between the development and production profile is refused without --force, which regenerates everything
(rotates every secret). The file is written atomically with mode 0600 and only variable names are printed, never
values.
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
ENROLL_TOKEN = "ROGUE_DEV_ENROLL_TOKEN"
LINE = re.compile(r"([A-Z][A-Z0-9_]*)=(.*)")

# What `just stack-env-dev` changes besides the secrets (architecture.md section 8, "Development mode").
DEV_VALUES = {
    "ROGUE_ENV": "development",
    "ROGUE_PUBLIC_URL": "http://localhost:8080",
    "ROGUE_HOSTNAME": "localhost",
    "ROGUE_BIND_ADDR": "127.0.0.1",
    "ROGUE_SCORER": "real",
    "ROGUE_MODEL_RELEASE": "authorship-20261127-135749",
    "ROGUE_MODELS_SOURCE": "../runs",  # reuses the cached tarball; `models` writes runs/serving/
    "ROGUE_MODELS_USER": f"{os.getuid()}:{os.getgid()}",  # so `models` may write to the bind mount
    "COMPOSE_PROFILES": "mail",  # the dev mail catcher
}

# Optional variables that the template only shows commented: `--dev` appends them as active lines (the SMTP settings
# that point at the dev mail catcher).
DEV_APPEND = {
    "ROGUE_SMTP_HOST": "mailpit",
    "ROGUE_SMTP_PORT": "1025",
    "ROGUE_SMTP_SECURITY": "none",
    "ROGUE_SMTP_FROM": "rogue@rogue.localhost",
}


def new_secret() -> str:
    """43 URL-safe characters (256 bits), so a value can sit in a DATABASE_URL without quoting."""
    return secrets.token_urlsafe(32)


def new_enroll_token() -> str:
    """rge_<id>.<secret>: a 12-character id and 32 random bytes, base64url (ADR 0005)."""
    token_id = "".join(secrets.choice(TOKEN_ID_ALPHABET) for _ in range(12))
    return f"rge_{token_id}.{new_secret()}"


def parse(text: str) -> dict[str, str]:
    found = (LINE.fullmatch(line) for line in text.splitlines())
    return {match[1]: match[2] for match in found if match}


def profile(env: dict[str, str]) -> str:
    return "development" if env.get("ROGUE_ENV") == "development" else "production"


class Report:
    """Names of the variables per outcome; never values."""

    def __init__(self) -> None:
        self.kept: list[str] = []
        self.generated: list[str] = []
        self.updated: list[str] = []
        self.added: list[str] = []
        self.removed: list[str] = []


def render(template: str, dev: bool, old: dict[str, str] | None = None) -> tuple[str, Report]:
    """The new file text and what happened to each variable. `old` holds the existing file's variables, if any."""
    old = old or {}
    overrides = dict(DEV_VALUES) if dev else {}
    report = Report()
    lines = []
    seen = set()
    for line in template.splitlines():
        match = LINE.fullmatch(line)
        if match:
            name, default = match.groups()
            seen.add(name)
            previous = old.get(name)
            if name in overrides:
                value = overrides.pop(name)
                line = f"{name}={value}"
                if previous is not None:
                    (report.kept if previous == value else report.updated).append(name)
                else:
                    report.added.append(name)
            elif dev and name == ENROLL_TOKEN:
                keep = bool(previous) and previous != PLACEHOLDER
                line = f"{name}={previous if keep else new_enroll_token()}"
                (report.kept if keep else report.generated).append(name)
            elif previous is not None and not (default == PLACEHOLDER and previous in ("", PLACEHOLDER)):
                line = f"{name}={previous}"
                report.kept.append(name)
            elif default == PLACEHOLDER:
                line = f"{name}={new_secret()}"
                report.generated.append(name)
            else:
                report.added.append(name)
        lines.append(line)
    if dev:
        lines += ["", "# Development mail catcher (just stack-env-dev)"]
        for name, value in DEV_APPEND.items():
            seen.add(name)
            lines.append(f"{name}={value}")
            previous = old.get(name)
            if previous is None:
                report.added.append(name)
            else:
                (report.kept if previous == value else report.updated).append(name)
    missing = sorted((overrides.keys() | ({ENROLL_TOKEN} if dev else set())) - seen)
    if missing:
        raise SystemExit(f"stack-env: the template lacks {', '.join(missing)}")
    # Optional variables the template shows only as `# NAME=value`: an active value in the old file is kept.
    optional = set(re.findall(r"^# ([A-Z][A-Z0-9_]*)=", template, re.M)) - seen
    extra = [name for name in old if name in optional]
    if extra:
        lines += ["", "# Optional variables kept from the previous file", *(f"{name}={old[name]}" for name in extra)]
        report.kept += extra
    report.removed = [name for name in old if name not in seen and name not in optional]
    return "\n".join(lines) + "\n", report


def write_private(path: Path, text: str) -> None:
    """Mode 0600 from the first byte; an existing file is replaced atomically."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.")  # mkstemp creates the file with mode 0600
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def names(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dev", action="store_true", help="development profile (loopback, real scorer, dev token)")
    parser.add_argument("--force", action="store_true", help="regenerate an existing file (rotates every secret)")
    parser.add_argument("--template", type=Path, default=HERE / ".env.example")
    parser.add_argument("--out", type=Path, default=HERE / ".env")
    args = parser.parse_args(argv)
    mode = "development" if args.dev else "production"
    replaced = args.out.exists() and args.force
    old = parse(args.out.read_text()) if args.out.exists() and not args.force else None
    if old is not None and profile(old) != mode:
        raise SystemExit(
            f"stack-env: {args.out} is a {profile(old)} file and this is the {mode} profile;"
            " pass --force to replace it (this rotates every secret)"
        )
    text, report = render(args.template.read_text(), args.dev, old)
    previous = args.out.read_text() if args.out.exists() else None
    if previous is not None and previous != text:
        backup = args.out.with_name(args.out.name + ".bak")  # mode 0600 too: it holds the old secrets
        write_private(backup, previous)
    write_private(args.out, text)
    if previous is not None and previous != text:
        print(f"the previous file is kept as {backup.name} (0600); delete it once you no longer need it")
    if old is None:
        print(f"wrote {args.out} (0600, {mode}); generated: {names(report.generated)}")
    else:
        print(f"updated {args.out} (0600, {mode}); secrets kept, nothing rotated")
        print(f"  kept: {names(report.kept)}")
        print(f"  generated: {names(report.generated)}")
        print(f"  added from the template: {names(report.added)}")
        print(f"  dev values reapplied (changed): {names(report.updated)}")
        if report.removed:
            print(f"  removed (not in template): {names(report.removed)}")
    if replaced:
        print(
            "note: the database passwords changed, but an existing database volume keeps the old ones;"
            " run `just stack-down -v` (deletes the database) before `just stack-up`"
        )
    if "ROGUE_BOOTSTRAP_ADMIN_PASSWORD" in report.generated:
        print("the first admin's password is ROGUE_BOOTSTRAP_ADMIN_PASSWORD in that file (changed at first login)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
