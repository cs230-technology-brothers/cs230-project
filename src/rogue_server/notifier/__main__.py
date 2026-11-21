"""`python -m rogue_server.notifier`: the `notifier` service."""

import logging
import signal
import threading

from rogue_server.db import make_engine
from rogue_server.logs import configure_logging
from rogue_server.notifier.service import Notifier
from rogue_server.settings import load_settings
from rogue_server.worker import health as health_server


def main() -> None:
    settings = load_settings("notifier")
    configure_logging(settings.rogue_log_level)
    logging.getLogger("rogue.notifier").info("starting %s", settings.summary())
    assert settings.database_url is not None
    engine = make_engine(settings.database_url, "rogue-notifier")
    health = health_server.WorkerHealth()
    server = health_server.serve(health)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    try:
        Notifier(settings, engine, health).run(stop)
    finally:
        server.shutdown()
        engine.dispose()


if __name__ == "__main__":
    main()
