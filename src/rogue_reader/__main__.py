"""Start the app: `uv run python -m rogue_reader` (`just app`).

One uvicorn server on 127.0.0.1, port ROGUE_PORT or 8502; uvicorn prints the one URL to open.
"""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("rogue_reader.api:app", host="127.0.0.1", port=int(os.environ.get("ROGUE_PORT", "8502")))
