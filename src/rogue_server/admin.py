"""`python -m rogue_server.admin create-host --name NAME`: the first host without a UI (run as the api role).

Stdout carries the enrollment token and nothing else, so it can be redirected to a file. Everything else goes to
stderr. The token is shown once; only its hash is stored. The action is audited as `system` / `cli`.
"""

import argparse
import sys

from pydantic import TypeAdapter, ValidationError

from rogue_server.api.hosts import schema, store
from rogue_server.db import make_engine
from rogue_server.settings import load_settings

CLI_ACTOR = store.Actor("system", "cli")


def create_host(name: str) -> int:
    try:
        valid = TypeAdapter(schema.HostName).validate_python(name)
    except ValidationError:
        print("invalid host name: 1 to 64 characters of letters, digits, '.', '_', '-' and spaces", file=sys.stderr)
        return 2
    settings = load_settings("api")
    assert settings.database_url is not None
    engine = make_engine(settings.database_url, "rogue-admin-cli", pool_size=1)
    try:
        issued = store.create_host(engine, settings, valid, CLI_ACTOR)
    except store.NameTakenError:
        print("a host with that name exists", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    print(f"enrollment token valid until {issued.expires_at.isoformat()}; shown once", file=sys.stderr)
    print(issued.token)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rogue_server.admin")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-host", help="create a sensor host and print its enrollment token")
    create.add_argument("--name", required=True)
    args = parser.parse_args(argv)
    return create_host(args.name)


if __name__ == "__main__":
    sys.exit(main())
