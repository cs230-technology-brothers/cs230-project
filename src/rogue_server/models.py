"""`python -m rogue_server.models`: the one-shot `models` service. A stub until phase 3 (`ensure_run()`).

With no release pinned (development, fake scorer) it succeeds, so the worker can start. Anything else exits 78.
"""

import sys

from rogue_server.settings import EX_CONFIG, load_settings


def main() -> None:
    settings = load_settings("models")
    if settings.development and not settings.rogue_model_release:
        print("no model release pinned: nothing to fetch (fake scorer)")
        return
    print("refusing to start: model download is not part of this build (phase 3)", file=sys.stderr)
    sys.exit(EX_CONFIG)


if __name__ == "__main__":
    main()
