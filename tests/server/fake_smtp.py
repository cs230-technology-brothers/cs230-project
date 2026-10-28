"""A small in-process SMTP server for the notifier tests: plain text, no STARTTLS, no AUTH, one thread per connection.

`mode` picks how it answers: `ok`, `reject_rcpt` (550 for every recipient), `data_451` (transient failure after DATA),
`data_554` (permanent). Every command line is kept in `commands` so a test can assert what the client never sent.
"""

import socketserver
import threading
from dataclasses import dataclass, field
from email import message_from_bytes, policy
from email.message import EmailMessage


@dataclass
class Received:
    sender: str
    recipients: list[str]
    raw: bytes

    @property
    def message(self) -> EmailMessage:
        return message_from_bytes(self.raw, policy=policy.default)

    def body(self, kind: str) -> str:
        part = self.message.get_body(preferencelist=(kind,))
        return part.get_content() if part is not None else ""


@dataclass
class State:
    mode: str = "ok"
    messages: list[Received] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)


class _Handler(socketserver.StreamRequestHandler):
    server: "FakeSmtp"

    def reply(self, line: str) -> None:
        self.wfile.write(line.encode() + b"\r\n")

    def handle(self) -> None:
        state = self.server.state
        sender, recipients = "", []
        self.reply("220 fake.lab.test ESMTP")
        while line := self.rfile.readline():
            text = line.decode(errors="replace").rstrip("\r\n")
            state.commands.append(text)
            verb = text.split(" ", 1)[0].upper()
            if verb == "EHLO":
                self.wfile.write(b"250-fake.lab.test\r\n250 8BITMIME\r\n")
            elif verb == "HELO":
                self.reply("250 fake.lab.test")
            elif verb == "MAIL":
                sender, recipients = text.partition(":")[2].strip().strip("<>"), []
                self.reply("250 ok")
            elif verb == "RCPT":
                if state.mode == "reject_rcpt":
                    self.reply("550 no such user secret-mailbox@lab.test")
                else:
                    recipients.append(text.partition(":")[2].strip().strip("<>"))
                    self.reply("250 ok")
            elif verb == "DATA":
                self.reply("354 go ahead")
                chunks = []
                while (data := self.rfile.readline()) and data != b".\r\n":
                    chunks.append(data[1:] if data.startswith(b"..") else data)
                if state.mode == "data_451":
                    self.reply("451 try later for user secret-mailbox@lab.test")
                elif state.mode == "data_554":
                    self.reply("554 refused for user secret-mailbox@lab.test")
                else:
                    state.messages.append(Received(sender, recipients, b"".join(chunks)))
                    self.reply("250 queued")
            elif verb == "RSET":
                sender, recipients = "", []
                self.reply("250 ok")
            elif verb == "NOOP":
                self.reply("250 ok")
            elif verb == "QUIT":
                self.reply("221 bye")
                return
            else:
                self.reply("502 not implemented")


class FakeSmtp(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.state = State()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return self.server_address[1]

    def __enter__(self) -> "FakeSmtp":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:  # ty: ignore[invalid-method-override]
        self.shutdown()
        self.server_close()
