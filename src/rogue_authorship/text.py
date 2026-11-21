"""Shell text to model inputs: split a paste into commands, clean them as the views do (views step 2), build windows."""

import re
from collections.abc import Sequence

PS1 = re.compile(r"^(?:\([\w.-]+\) )?(?:[\w.-]+@[\w.-]+(?::[^\s$#]*)? ?[$#]|\[[\w.-]+@[\w.-]+ [^\]]*\][$#]|\$)(?: +|$)")
PS2 = re.compile(r"^> ")
HEREDOC = re.compile(r"(?<!<)<<(-?)\s*\\?(['\"]?)([\w.-]+)\2")
CONTINUES = re.compile(r"(\\|\||&&)\s*$")
# what can change the open quote ("" for none, or the quote character), per open quote: shlex's POSIX rules
QUOTE_SCAN = {"": re.compile(r"""['"\\]|(?<!\S)#"""), "'": re.compile("'"), '"': re.compile(r'["\\]')}
MAX_PASTE_CHARS = 1_000_000  # Predictor.predict() refuses longer text; split_commands() takes < 1 s at this size
MAX_QUOTED_LINES = 200  # split_commands() gives up on a quote still open after this many lines
REREAD_CHARS = 1_000_000  # split_commands() stops tracking quotes once it has read more again than this or the paste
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

    None if a mask with a null replacement matches (the command is dropped) or nothing is left. The training views
    and Predictor both clean through here, so Predictor scrubs before it scores (a server, planned, must too). Runs
    without the key are not scrubbed here. The previous release (authorship-20261024-131347) was trained on scrubbed
    tables but its config.json has no key: Predictor adds it from `release.RELEASES` (clean() with that config as
    is sees raw text).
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


def quote_after(line: str, quote: str) -> str:
    """The quote open at the end of line ("" for none) given the one open at its start, by shlex's POSIX rules.

    A # starts a comment where bash reads one, at the start of a word (shlex would also take one inside a word); a
    backslash escapes the next character, and a trailing one continues the line (shlex would raise on it).
    """
    i = 0
    while match := QUOTE_SCAN[quote].search(line, i):
        char, i = match[0], match.end()
        if char == "\\":
            i += 1
        elif char == "#":
            break
        else:  # a quote opens, or the open one closes
            quote = "" if quote else char
    return quote


def split_commands(text: str) -> list[str]:
    """Split pasted shell text into commands.

    A line continues while it ends with `\\`, `|`, `&&` or `||`, while its quotes are open, and through heredoc
    bodies. Blank lines are dropped, comment-only lines are joined to the next command, and shell prompts
    (`user@host:path$ `, `[user@host dir]$ `, `$ `, an optional `(venv) `) are stripped; `> ` continuation
    prompts too when the paste has a prompt. A quote that never closes (by the end of the paste, or within
    `MAX_QUOTED_LINES` lines) keeps its line alone, and the lines after it are read again. Quotes are tracked in one
    pass over the lines; once the text read again (lines plus newlines) exceeds the paste's length (at least
    `REREAD_CHARS`), quotes are taken as closed for the rest of the paste. So the work stays within about two passes
    over `max(paste, REREAD_CHARS)`, even for a paste crafted so that every line opens a quote that never closes.
    """
    lines = text.replace("\r\n", "\n").splitlines()
    transcript = any(PS1.match(line) for line in lines)
    stripped = [(PS2.sub("", line) if transcript else line).strip() for line in lines]
    commands: list[str] = []
    comments: list[str] = []
    buffer: list[str] = []
    shell: list[str] = []
    heredocs: list[str] = []
    quote, first, i = "", 0, 0  # quote: the one open at the end of shell ("" for none)
    reread, budget = 0, max(len(text), REREAD_CHARS)  # characters read again after quotes that never close
    after: dict[tuple[int, bool, str], str] = {}  # quote_after() by line, first line of a command, quote before it
    last = {line: k for k, line in enumerate(stripped)}  # a heredoc terminator must come after its line
    while i < len(lines) or (len(buffer) > 1 and quote):
        if quote and (i == len(lines) or len(buffer) > MAX_QUOTED_LINES):
            # a quote that never closes: keep its line alone and split the rest again
            commands.append("\n".join([*comments, buffer[0]]))
            reread += sum(len(line) + 1 for line in buffer[1:])
            comments, buffer, shell, heredocs, quote, i = [], [], [], [], "", first + 1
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
            if reread <= budget:
                key = (i, len(buffer) == 1, quote)
                if key not in after:
                    after[key] = quote_after(line, quote)
                quote = after[key]
            # only a terminator that follows makes it a heredoc, not $((1 << 2)) or a quoted "<<"
            heredocs += [match[2] for match in HEREDOC.findall(line) if last.get(match[2], -1) >= i]
        if heredocs or CONTINUES.search(shell[-1]) or quote:
            continue
        commands.append("\n".join([*comments, *buffer]))
        comments, buffer, shell = [], [], []
    if comments or buffer:
        commands.append("\n".join([*comments, *buffer]))
    return commands
