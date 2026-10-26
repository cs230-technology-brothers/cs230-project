"""Which execs are shells, and the `-c` string they run (architecture.md section 3, "Shell identity").

A shell is learnt from its resolved path (`bash`, `dash`, `sh` or `zsh` under a canonical directory) and remembered
per `(mnt_ns, dev, ino)`, so a later exec of the same file under any name (symlink, hardlink, rename, `exec -a`) is a
shell too. Busybox applets share one inode: an exec of a busybox file is a shell only when its applet is `sh`, `ash`
or `bash`. Never decided by `argv[0]` or `comm` alone.
"""

import os
import posixpath
from collections import OrderedDict
from typing import Any

CANONICAL_DIRS = frozenset({"/bin", "/usr/bin", "/usr/local/bin"})
SHELL_NAMES = frozenset({"bash", "dash", "sh", "zsh"})
BUSYBOX_SHELL_APPLETS = frozenset({"sh", "ash", "bash"})
SHELL = "shell"
BUSYBOX = "busybox"
# Options that take the next argument, per shell family (clustered `-o`/`-O` are counted per letter)
LONG_WITH_ARG = frozenset({"--rcfile", "--init-file", "--emulate"})
SHORT_WITH_ARG = frozenset("oO")

Key = tuple[int, int, int, int]  # mnt_ns, dev_major, dev_minor, ino


def applet(argv: list[str]) -> tuple[str, int]:
    """(busybox applet, index of its first argument): basename(argv[0]), or argv[1] when that is `busybox`."""
    name = posixpath.basename(argv[0]).lstrip("-") if argv else ""
    if name == "busybox" and len(argv) > 1:
        return posixpath.basename(argv[1]), 2
    return name, 1


def path_verdict(path: str) -> str | None:
    directory, name = posixpath.split(path)
    if directory not in CANONICAL_DIRS:
        return None
    if name in SHELL_NAMES:
        return SHELL
    return BUSYBOX if name == "busybox" else None


class ShellIdentity:
    """A bounded LRU of verdicts per `(mnt_ns, dev, ino)`."""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = capacity
        self.cache: OrderedDict[Key, str] = OrderedDict()

    def learn(self, key: Key, verdict: str) -> None:
        self.cache[key] = verdict
        self.cache.move_to_end(key)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def seed_local(self, root: str = "/") -> int:
        """Learn the canonical shells of this process's own mount namespace up front, so a hardlink or rename run
        before any canonical exec is recognised too. Returns how many were learnt."""
        try:
            mnt_ns = os.stat("/proc/self/ns/mnt").st_ino
        except OSError:
            return 0
        found = 0
        for directory in sorted(CANONICAL_DIRS):
            for name in sorted(SHELL_NAMES | {"busybox"}):
                try:
                    info = os.stat(posixpath.join(root, directory.lstrip("/"), name))
                except OSError:
                    continue
                verdict = BUSYBOX if name == "busybox" else SHELL
                self.learn((mnt_ns, os.major(info.st_dev), os.minor(info.st_dev), info.st_ino), verdict)
                found += 1
        return found

    def classify(self, rec: dict[str, Any]) -> tuple[bool, int, str]:
        """(is_shell, index of the first shell argument in argv, shell family) for an exec record."""
        key = (rec["mnt_ns"], rec["dev_major"], rec["dev_minor"], rec["ino"])
        verdict = None if rec["path_missing"] else path_verdict(rec["path"])
        if verdict is not None:
            self.learn(key, verdict)
        else:
            verdict = self.cache.get(key)
            if verdict is not None:
                self.cache.move_to_end(key)
        if verdict == SHELL:
            return True, 1, posixpath.basename(rec["path"]) or rec["dentry"]
        if verdict == BUSYBOX:
            name, start = applet(rec["argv"])
            return name in BUSYBOX_SHELL_APPLETS, start, BUSYBOX
        return False, 1, ""


def parse_shell_args(args: list[str]) -> tuple[set[str], int]:
    """(single-letter `-` options given, index of the first operand) for shell options: clustered (`-lc`), `-c`
    anywhere among the options, `-o`/`+o`/`-O` with their argument, `--rcfile FILE`, other long flags, and `--` or `-`
    ending the options."""
    letters: set[str] = set()
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-"):
            return letters, i + 1
        if arg.startswith("--"):
            i += 2 if arg in LONG_WITH_ARG else 1
            continue
        if len(arg) > 1 and arg[0] in "-+":
            if arg[0] == "-":
                letters.update(arg[1:])
            i += 1 + sum(1 for ch in arg[1:] if ch in SHORT_WITH_ARG)
            continue
        break
    return letters, i


def command_index(argv: list[str], start: int) -> tuple[int | None, bool]:
    """(index of the `-c` string in argv, whether the shell runs a script file). The index is None when `-c` is
    absent or has no operand (the shell would fail)."""
    args = argv[start:]
    letters, operand = parse_shell_args(args)
    if "c" in letters:
        return (start + operand if operand < len(args) else None), False
    return None, operand < len(args) and "s" not in letters


def command_string(argv: list[str], start: int) -> tuple[str | None, bool]:
    """(the `-c` string, whether the shell runs a script file)."""
    index, script = command_index(argv, start)
    return (argv[index] if index is not None else None), script
