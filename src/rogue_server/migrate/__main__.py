"""`python -m rogue_server.migrate`: the one-shot `migrate` service."""

import sys

from rogue_server.logs import configure_logging
from rogue_server.migrate import run
from rogue_server.migrate.roles import RoleError
from rogue_server.migrate.seed import BootstrapError
from rogue_server.settings import EX_CONFIG, load_settings


def main() -> None:
    settings = load_settings("migrate")
    configure_logging(settings.rogue_log_level)
    try:
        run(settings)
    except BootstrapError as exc:
        print(f"refusing to start ({settings.rogue_env}): fix these variables: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    except RoleError as exc:
        print(f"refusing to continue: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)


if __name__ == "__main__":
    main()
