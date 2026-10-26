"""`python -m rogue_server.worker`: the `worker` service."""

import logging
import signal
import sys
import threading

from rogue_server.db import make_engine
from rogue_server.logs import configure_logging
from rogue_server.settings import EX_CONFIG, load_settings
from rogue_server.worker import health as health_server
from rogue_server.worker.runner import Worker
from rogue_server.worker.scorer import RealScorerUnavailableError, build_scorer


def main() -> None:
    settings = load_settings("worker")
    configure_logging(settings.rogue_log_level)
    log = logging.getLogger("rogue.worker")
    log.info("starting %s", settings.summary())
    try:
        scorer = build_scorer(settings)
    except RealScorerUnavailableError as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    assert settings.database_url is not None
    engine = make_engine(settings.database_url, "rogue-worker")
    try:
        scorer.register(engine)
    except RealScorerUnavailableError as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    health = health_server.WorkerHealth()
    server = health_server.serve(health)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    try:
        Worker(settings, engine, scorer, health).run(stop)
    finally:
        server.shutdown()
        engine.dispose()


if __name__ == "__main__":
    main()
