"""Joining typed lines (architecture.md section 3, "Command boundary").

Capture sends every non-NULL `readline` return as a `line` and every `read_command` return as a `boundary`. The lines
since the last boundary form one command. Two things break that in practice, and capture cannot tell them apart from
real continuations:

- lines read by `read -e` or `select` while a command runs (they have no boundary of their own), and
- a continuation abandoned with Ctrl-C (bash longjmps out of the parser, so no boundary fires).

Both leave stale lines in front of the next command. Proto v1 carries no prompt, so instead of the prompt check the
agent replays bash's own rule: a command ends at the first line where it is complete. A complete prefix followed by
more lines cannot be what bash read (bash would have returned at that line), so it is discarded. If what remains is
still incomplete, the shortest complete suffix is kept. The checker errs towards "incomplete" (an unquoted keyword
anywhere counts), which only ever keeps more text.
"""

OPENERS = {"if": "fi", "case": "esac", "for": "done", "while": "done", "until": "done", "select": "done", "{": "}"}
CLOSERS = frozenset(OPENERS.values())
TRAILING_OPS = frozenset({"|", "&&", "||", "|&"})
OPERATOR_CHARS = frozenset(";&|()<>")


class _Scan:
    def __init__(self) -> None:
        self.quote: str | None = None  # "'", '"', "$'" or "`"
        self.stack: list[str] = []
        self.paren = 0
        self.continued = False
        self.heredocs: list[tuple[str, bool]] = []

    def _word(self, word: str, quoted: bool) -> None:
        if quoted or not word:
            return
        if word in OPENERS:
            self.stack.append(OPENERS[word])
        elif word in CLOSERS and self.stack and self.stack[-1] == word:
            self.stack.pop()

    def line(self, line: str) -> None:
        self.continued = False
        word, quoted, last = "", False, ""
        i, n = 0, len(line)
        while i < n:
            c = line[i]
            if self.quote is not None:
                if self.quote != "'" and c == "\\":
                    i += 2
                    continue
                if (self.quote in ("'", "$'") and c == "'") or c == self.quote:
                    self.quote = None
                i += 1
                continue
            if c == "\\":
                if i == n - 1:
                    self.continued = True
                word, quoted, last = word + line[i : i + 2], True, "word"
                i += 2
                continue
            if c == "$" and line[i + 1 : i + 2] == "'":
                self.quote, quoted, last = "$'", True, "word"
                i += 2
                continue
            if c in "'\"`":
                self.quote, quoted, last = c, True, "word"
                i += 1
                continue
            if c == "#" and not word:
                break
            if c in " \t" or c in OPERATOR_CHARS:
                self._word(word, quoted)
                word, quoted = "", False
                if c in " \t":
                    i += 1
                    continue
                op = line[i : i + 2] if line[i : i + 2] in ("&&", "||", "|&", "<<", ";;") else c
                if op == "<<":
                    i = self._heredoc(line, i + 2)
                    last = "word"
                    continue
                if c == "(":
                    self.paren += 1
                elif c == ")" and self.paren > 0:
                    self.paren -= 1
                last = op
                i += len(op)
                continue
            word, last = word + c, "word"
            i += 1
        if self.quote is None:
            self._word(word, quoted)
        if last in TRAILING_OPS:
            self.continued = True

    def _heredoc(self, line: str, i: int) -> int:
        if line[i : i + 1] == "<":  # <<< here-string
            return i + 1
        strip = line[i : i + 1] == "-"
        i += int(strip)
        while i < len(line) and line[i] in " \t":
            i += 1
        start = i
        while i < len(line) and line[i] not in " \t" and line[i] not in OPERATOR_CHARS:
            i += 1
        delimiter = line[start:i].replace("'", "").replace('"', "").replace("\\", "")
        if delimiter:
            self.heredocs.append((delimiter, strip))
        return i

    def complete(self) -> bool:
        return self.quote is None and not self.continued and not self.stack and not self.paren and not self.heredocs


def is_complete(lines: list[str]) -> bool:
    scan = _Scan()
    pending: list[tuple[str, bool]] = []
    for line in lines:
        if pending:
            delimiter, strip = pending[0]
            if (line.lstrip("\t") if strip else line) == delimiter:
                pending.pop(0)
            continue
        scan.line(line)
        pending, scan.heredocs = pending + scan.heredocs, []
    scan.heredocs = pending
    return scan.complete()


def command_lines(lines: list[str]) -> tuple[list[str], int]:
    """(the lines of the command a boundary ended, how many stale lines in front were discarded)."""
    start = 0
    for end in range(1, len(lines)):
        if is_complete(lines[start:end]):
            start = end
    if not is_complete(lines[start:]):
        for suffix in range(len(lines) - 1, start - 1, -1):
            if is_complete(lines[suffix:]):
                start = suffix
                break
    return lines[start:], start
