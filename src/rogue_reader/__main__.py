"""Start the pair reader and the data browser together: `uv run python -m rogue_reader` (`just app`).

Each is a child process on its own port, told where the other is: the reader (uvicorn) on ROGUE_READER_PORT, 8502
unless set, and the browser (a headless Streamlit) on ROGUE_BROWSER_PORT, 8501 unless set. One URL is printed, the
reader's. Ctrl-C stops both, and when either dies on its own the other is stopped too.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HOST = "127.0.0.1"
APP = Path(__file__).resolve().parents[1] / "rogue_browser" / "app.py"


def stop(children: list[subprocess.Popen]) -> None:
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()


def main() -> int:
    reader_port = os.environ.get("ROGUE_READER_PORT", "8502")
    browser_port = os.environ.get("ROGUE_BROWSER_PORT", "8501")
    reader, browser = f"http://{HOST}:{reader_port}", f"http://{HOST}:{browser_port}"
    env = os.environ | {"ROGUE_READER": reader, "ROGUE_BROWSER": browser}
    uvicorn = [sys.executable, "-m", "uvicorn", "rogue_reader.api:app", "--host", HOST, "--port", reader_port]
    streamlit = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true"]
    streamlit += ["--server.port", browser_port]
    # Streamlit's banner names its own URL on stdout; it is dropped so the reader's stays the one to open. Errors from
    # both keep arriving on stderr.
    children = [subprocess.Popen(uvicorn, env=env), subprocess.Popen(streamlit, env=env, stdout=subprocess.DEVNULL)]
    print(f"Reader: {reader} (the data browser is at {browser}). Ctrl-C stops both.", flush=True)
    try:
        while all(child.poll() is None for child in children):
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        stop(children)
    return 1  # one of them died on its own; its own output says why


if __name__ == "__main__":
    sys.exit(main())
