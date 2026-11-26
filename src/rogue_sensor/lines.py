"""Joining typed lines (architecture.md section 3, "Command boundary").

Capture sends every non-NULL `readline` return as a `line` and every `read_command` return as a `boundary`. The lines
since the last boundary form one command. Two things break that in practice, and capture cannot tell them apart from
real continuations:

- lines read by `read -e` or `select` while a command runs (they have no boundary of their own), and
- a continuation abandoned with Ctrl-C (bash longjmps out of the parser, so no boundary fires).

Both leave stale lines in front of the next command. Proto v1 carries no prompt, so instead of the prompt check the
agent replays bash's own rule: a command ends at the first line where it is complete. A complete prefix followed by
more lines cannot be what bash read (bash would have returned at that line), so it is discarded. If what remains is
still incomplete, the shortest complete suffix is kept (an abandoned continuation in front of a command).

That last rule drops the head of a command the checker wrongly judges incomplete, so a keyword opens a compound
command only where bash reads one: unquoted, in command position (the start of a line or of a command after an
operator, `then`, `do`, `else`, `!`, ...). `grep -n for notes.txt |` and `echo if \\` are not openers. The checker is
not a shell parser: what it still misreads (a `<<` shift inside `$(( ))`, an alias that expands to a keyword) is
counted in the agent's local `lines_discarded` (`rogue-sensor status`; the ingest schema has no field for it).
"""

OPENERS = {"if": "fi", "case": "esac", "for": "done", "while": "done", "until": "done", "select": "done", "{": "}"}
CLOSERS = frozenset(OPENERS.values())
TRAILING_OPS = frozenset({"|", "&&", "||", "|&"})
COMMAND_OPS = frozenset({";", "&", "&&", "||", "|", "|&", "(", ")", ";;"})  # the next word is in command position
LEADERS = frozenset({"then", "do", "else", "elif", "!", "time", "coproc"})  # so is the word after these
NAME_FIRST = frozenset({"for", "select", "case"})  # these are followed by a name or word, not a command
OPERATOR_CHARS = frozenset(";&|()<>")
MAX_WORD = 8  # longer than every keyword, so a longer word is kept only as a prefix
SUFFIX_BUDGET = 4  # the suffix search scans at most this many times the buffer's characters


class _Scan:
    def __init__(self) -> None:
        self.quote: str | None = None  # "'", '"', "$'" or "`"
        self.stack: list[str] = []
        self.paren = 0
        self.continued = False
        self.heredocs: list[tuple[str, bool]] = []
        self.command = True  # the next word is in command position
        self.redirect = False  # the next word is a redirection target
        self.function = False  # the next word is the name after `function`
        self.joined = False  # the last line ended in a backslash

    def _word(self, word: str, quoted: bool) -> None:
        if not word and not quoted:
            return
        if self.redirect:  # `> out`: the target leaves command position as it was
            self.redirect = False
            return
        if self.function:  # `function name {`
            self.function, self.command = False, True
            return
        if quoted or not self.command:
            self.command = False
            return
        if word in OPENERS:
            self.stack.append(OPENERS[word])
            self.command = word not in NAME_FIRST
        elif word in CLOSERS and self.stack and self.stack[-1] == word:
            self.stack.pop()
            self.command = False
        elif word == "function":
            self.function, self.command = True, False
        elif word in LEADERS or _assignment(word):
            self.command = True
        else:
            self.command = False

    def line(self, line: str) -> None:
        if self.quote is None and not self.joined:
            self.command, self.redirect = True, False  # a newline ends a command, as `;` does
        self.continued = self.joined = False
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
                    self.continued = self.joined = True
                word, quoted, last = (word + line[i : i + 2])[:MAX_WORD], True, "word"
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
                if c in "<>" or (c == "&" and last in ("<", ">")):
                    self.redirect = True
                elif op in COMMAND_OPS:
                    self.command, self.redirect = True, False
                if c == "(":
                    self.paren += 1
                elif c == ")" and self.paren > 0:
                    self.paren -= 1
                last = op
                i += len(op)
                continue
            word, last = (word + c if len(word) < MAX_WORD else word), "word"
            i += 1
        if self.quote is None:
            self._word(word, quoted)
        if last in TRAILING_OPS:
            self.continued = True

    def _heredoc(self, line: str, i: int) -> int:
        if line[i : i + 1] == "<":  # <<< here-string
            self.redirect = True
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


def _assignment(word: str) -> bool:
    """`NAME=value`, which leaves the next word in command position (only the first MAX_WORD characters are seen)."""
    name = word.split("=", 1)[0]
    return "=" in word and name.isidentifier() and name.isascii()


class _Command:
    """Lines added one at a time; `complete()` is `is_complete` of all lines so far."""

    def __init__(self) -> None:
        self.scan = _Scan()
        self.pending: list[tuple[str, bool]] = []

    def add(self, line: str) -> None:
        if self.pending:
            delimiter, strip = self.pending[0]
            if (line.lstrip("\t") if strip else line) == delimiter:
                self.pending.pop(0)
            return
        self.scan.line(line)
        self.pending += self.scan.heredocs
        self.scan.heredocs = []

    def complete(self) -> bool:
        return not self.pending and self.scan.complete()


def is_complete(lines: list[str]) -> bool:
    command = _Command()
    for line in lines:
        command.add(line)
    return command.complete()


def command_lines(lines: list[str]) -> tuple[list[str], int]:
    """(the lines of the command a boundary ended, how many stale lines in front were discarded). Linear in the
    buffer: one incremental pass, and a suffix search that gives up (keeping more text) past its budget."""
    start = 0
    command = _Command()
    for end in range(1, len(lines)):
        command.add(lines[end - 1])
        if command.complete():
            start, command = end, _Command()
    if lines:
        command.add(lines[-1])
    if not command.complete():
        budget = SUFFIX_BUDGET * sum(len(line) + 1 for line in lines[start:])
        size = 0
        for suffix in range(len(lines) - 1, start - 1, -1):
            size += len(lines[suffix]) + 1
            budget -= size
            if budget < 0:
                break
            if is_complete(lines[suffix:]):
                start = suffix
                break
    return lines[start:], start
