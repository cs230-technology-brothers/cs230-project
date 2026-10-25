"""A scrub target for pool tests: `SLEEP` waits, `HANG:<file>` writes its pid there and spins, `PID` answers its pid."""

import os
import time


def scrub(text: str) -> tuple[str, dict[str, int]]:
    if text.startswith("SLEEP"):
        time.sleep(0.6)
    elif text.startswith("HANG"):
        _, _, path = text.partition(":")
        if path:
            with open(path, "w") as f:
                f.write(str(os.getpid()))
        while True:  # a busy loop, as a runaway regex is
            pass
    elif text == "PID":
        return str(os.getpid()), {}
    return text, {}
