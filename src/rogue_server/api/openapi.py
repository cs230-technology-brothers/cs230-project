"""`python -m rogue_server.api.openapi [path]`: write the OpenAPI schema the web client is generated from.

Keys are sorted so the file only changes when the API does; a test fails when the committed copy has drifted.
"""

import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from rogue_server.api.app import create_app
from rogue_server.settings import Settings

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "web" / "openapi.json"


def build() -> dict[str, Any]:
    # No connection is made: the lifespan never runs, so an empty SQLite engine is enough to describe the routes.
    app = create_app(Settings.model_construct(rogue_env="development"), create_engine("sqlite://"))
    return app.openapi()


def render(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> None:
    path = Path(argv[0]) if argv else DEFAULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(build()), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
