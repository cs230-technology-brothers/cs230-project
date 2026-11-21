"""The docker CLI for the tests that build and run images."""

import subprocess

TAIL = 4000  # characters of stderr kept in the failure message


def docker(*args: str, check: bool = True, timeout: float = 600) -> str:
    """Run `docker <args>` and return stdout. A failure raises with the tail of stderr: `build -q` prints nothing
    else, so without it a CI log only says "exit status 1"."""
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode:
        raise RuntimeError(f"docker {args[0]} failed ({done.returncode}):\n{done.stderr[-TAIL:]}")
    return done.stdout.strip()
