"""`python -m rogue_server.api`: the `api` service."""

import logging

import uvicorn

from rogue_server.api.app import create_app
from rogue_server.logs import configure_logging
from rogue_server.settings import load_settings

PORT = 8000


def main() -> None:
    settings = load_settings("api")
    configure_logging(settings.rogue_log_level)
    logging.getLogger("rogue.api").info("starting %s", settings.summary())
    uvicorn.run(
        create_app(settings),
        host="0.0.0.0",  # inside the container, on the internal edge network; ports are published by the proxy only
        port=PORT,
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
        server_header=False,
        access_log=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()
