"""Shell text to model inputs: split a paste into commands, clean them as the views do (views step 2), build windows."""

import re
import shlex
from collections.abc import Sequence

PS1 = re.compile(r"^(?:\([\w.-]+\) )?(?:[\w.-]+@[\w.-]+(?::[^\s$#]*)? ?[$#]|\[[\w.-]+@[\w.-]+ [^\]]*\][$#]|\$)(?: +|$)")
PS2 = re.compile(r"^> ")
HEREDOC = re.compile(r"(?<!<)<<(-?)\s*\\?(['\"]?)([\w.-]+)\2")
CONTINUES = re.compile(r"(\\|\||&&)\s*$")
QUOTING = re.compile(r"['\"\\]")
MAX_QUOTED_LINES = 200  # split_commands() gives up on a quote still open after this many lines
QUOTE_BUDGET = 5_000_000  # characters split_commands() may re-parse for quotes per paste (about a second)
QUOTE_MAX_CHARS = 65_536  # a longer command is not re-parsed for quotes: shlex is quadratic in a token's length
CUT = re.compile(r"\S*\s*")  # on reversed text: the last word, then the whitespace before it


def truncate(text: str, n: int) -> str:
    """Cut text to at most n characters, back to whitespace so a cut word does not become a new token.

    A hard cut if there is no whitespace to cut back to.
    """
    if len(text) <= n:
        return text
    match = CUT.match(text[: n + 1][::-1])  # one match from the end, not a search from the start; never None
    cut = match.end() if match else 0
    return text[: n + 1 - cut] or text[:n]


def normalize(command: str, max_chars: int) -> str:
    """Strip, replace digit runs with 0 and truncate to max_chars."""
    return truncate(re.sub(r"\d+", "0", command.strip()), max_chars)


def clean(command: str, config: dict) -> str | None:
    """The text the command model sees: `rogue_data.scrub` if the run config records a `SCRUBBER_VERSION`, the
    config's `masks` in order, then normalize() to `MAX_CMD_CHARS`.

    None if a mask with a null replacement matches (the command is dropped) or nothing is left. Scrubbing first
    matches serving, where the sensor and server scrub before the model sees the text. Runs without the key are not
    scrubbed here. For the previous release (authorship-20261024-131347) that is a mismatch: its tables were scrubbed
    when built, but its config.json has no key, so predicting with it outside the server sees raw text.
    """
    if config.get("SCRUBBER_VERSION"):
        from rogue_data.scrub import scrub

        command = scrub(command)[0]
    for pattern, replacement in config["masks"]:
        if replacement is None and re.search(pattern, command):
            return None
        if replacement is not None:
            command = re.sub(pattern, replacement, command)
    return normalize(command, config["MAX_CMD_CHARS"]) or None


def windows_of(texts: Sequence[str], config: dict) -> list[str]:
    """Cleaned commands of one trajectory -> window texts: `WINDOW` commands joined by newlines, at least 2."""
    window = config["WINDOW"]
    chunks = [texts[i : i + window] for i in range(0, len(texts), window)]
    return [truncate("\n".join(chunk), config["MAX_WINDOW_CHARS"]) for chunk in chunks if len(chunk) >= 2]


def clip(text: str, n: int = 100) -> str:
    """One display line: newlines shown as ↵, cut to n characters with an ellipsis."""
    text = text.replace("\n", " ↵ ")
    return text if len(text) <= n else text[: n - 1] + "…"


def quotes_closed(shell: str) -> bool:
    """Whether every quote in shell is closed (shlex, POSIX mode, # comments as in bash)."""
    # a # inside a word is not a comment in bash, but is in shlex
    try:
        shlex.split(re.sub(r"(?<=\S)#", "_", shell), comments=True)
    except ValueError:
        return False
    return True


def split_commands(text: str) -> list[str]:
    """Split pasted shell text into commands.

    A line continues while it ends with `\\`, `|`, `&&` or `||`, while its quotes are open, and through heredoc
    bodies. Blank lines are dropped, comment-only lines are joined to the next command, and shell prompts
    (`user@host:path$ `, `[user@host dir]$ `, `$ `, an optional `(venv) `) are stripped; `> ` continuation
    prompts too when the paste has a prompt. A quote that never closes (by the end of the paste, or within
    `MAX_QUOTED_LINES` lines) keeps its line alone. Quotes are tracked until `QUOTE_BUDGET` characters have been
    re-parsed, and not in a command longer than `QUOTE_MAX_CHARS`; past either (only adversarial pastes reach them)
    quotes count as closed, and lines continue on `\\`, `|`, `&&`, `||` and heredocs only.
    """
    lines = text.replace("\r\n", "\n").splitlines()
    transcript = any(PS1.match(line) for line in lines)
    stripped = [(PS2.sub("", line) if transcript else line).strip() for line in lines]
    commands: list[str] = []
    comments: list[str] = []
    buffer: list[str] = []
    shell: list[str] = []
    heredocs: list[str] = []
    closed, first, i, budget, chars = True, 0, 0, QUOTE_BUDGET, 0  # chars: length of "\n".join(shell)
    last = {line: k for k, line in enumerate(stripped)}  # a heredoc terminator must come after its line
    while i < len(lines) or (len(buffer) > 1 and not closed):
        if not closed and (i == len(lines) or len(buffer) > MAX_QUOTED_LINES):
            # a quote that never closes: keep its line alone and split the rest again
            commands.append("\n".join([*comments, buffer[0]]))
            comments, buffer, shell, heredocs, closed, i, chars = [], [], [], [], True, first + 1, 0
            continue
        line, i = lines[i], i + 1
        if buffer:
            line = PS2.sub("", line) if transcript else line
        else:
            line = PS1.sub("", line)
            if not line.strip():
                continue
            if line.lstrip().startswith("#"):
                comments.append(line)
                continue
            first = i - 1
        buffer.append(line)
        if heredocs:  # a body line; the terminator may be indented (<<-)
            if line.strip() == heredocs[0]:
                heredocs.pop(0)
        else:
            shell.append(line)
            chars += len(line) + (len(shell) > 1)
            # quoting can only change on a line with a quote or backslash, or after a trailing backslash
            if chars > min(budget, QUOTE_MAX_CHARS):
                closed = True
            elif QUOTING.search(line) or (len(shell) > 1 and shell[-2].endswith("\\")):
                budget -= chars
                closed = quotes_closed("\n".join(shell))
            # only a terminator that follows makes it a heredoc, not $((1 << 2)) or a quoted "<<"
            heredocs += [match[2] for match in HEREDOC.findall(line) if last.get(match[2], -1) >= i]
        if heredocs or CONTINUES.search(shell[-1]) or not closed:
            continue
        commands.append("\n".join([*comments, *buffer]))
        comments, buffer, shell, chars = [], [], [], 0
    if comments or buffer:
        commands.append("\n".join([*comments, *buffer]))
    return commands
