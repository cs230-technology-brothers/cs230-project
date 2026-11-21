"""Dump the OpenAPI schema of the current app as JSON (the fallback behind `just web-gen`)."""

import json

from rogue_server.api.app import create_app
from rogue_server.settings import Settings

# Development settings only turn the schema on; no engine or secret is needed to build the document.
print(json.dumps(create_app(Settings.model_construct(rogue_env="development")).openapi(), indent=2, sort_keys=True))
