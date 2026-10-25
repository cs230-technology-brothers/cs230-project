"""`python -m rogue_server.admin create-host --name NAME` and `unlock-user --email EMAIL` (run as the api role).

`create-host`: stdout carries the enrollment token and nothing else, so it can be redirected to a file. Everything
else goes to stderr. The token is shown once; only its hash is stored. `unlock-user` clears the login lockout counters
of one user (the way back in for an admin who locked out before ever getting a device cookie). Both are audited as
`system` / `cli`.
"""

import argparse
import sys

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import text

from rogue_server.api.auth import lockout
from rogue_server.api.hosts import schema, store
from rogue_server.api.ingest.auth import audit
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


def unlock_user(email: str) -> int:
    settings = load_settings("api")
    assert settings.database_url is not None
    engine = make_engine(settings.database_url, "rogue-admin-cli", pool_size=1)
    try:
        with engine.begin() as conn:
            user_id = conn.execute(
                text("SELECT id FROM users WHERE lower(email) = lower(:email)"), {"email": email.strip()}
            ).scalar_one_or_none()
            if user_id is None:
                print("no such user", file=sys.stderr)
                return 1
            cleared = lockout.unlock_user(conn, str(user_id))
            audit(
                conn,
                "user.unlocked",
                actor_type=CLI_ACTOR.type,
                actor_id=CLI_ACTOR.id,
                target_type="user",
                target_id=str(user_id),
                ip=None,
                detail={"counters_cleared": cleared},
            )
    finally:
        engine.dispose()
    print(f"cleared {cleared} lockout counters", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rogue_server.admin")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-host", help="create a sensor host and print its enrollment token")
    create.add_argument("--name", required=True)
    unlock = commands.add_parser("unlock-user", help="clear the login lockout counters of a user")
    unlock.add_argument("--email", required=True)
    args = parser.parse_args(argv)
    if args.command == "unlock-user":
        return unlock_user(args.email)
    return create_host(args.name)


if __name__ == "__main__":
    sys.exit(main())
