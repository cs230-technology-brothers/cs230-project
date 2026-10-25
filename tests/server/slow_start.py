"""A scrub target that takes a second to start, to show that start-up time counts against the batch budget."""

import time

time.sleep(1.0)


def scrub(text: str) -> tuple[str, dict[str, int]]:
    return text, {}
