"""Talking to the ingest API (architecture.md section 4): transport, retry policy, enrollment, rotation and batch send.

Dependency-free (`urllib`), so the client runs without the `server` dependency group. It never prints or logs a token,
the name HMAC key or any text; errors carry a status or a reason code only.
"""

import contextlib
import gzip
import ipaddress
import json
import math
import random
import re
import ssl
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from rogue_sensor.state import State

USER_AGENT = "rogue-replay"
RETRY_AFTER_CAP_S = 300.0
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 300.0
QUARANTINE_STATUSES = frozenset({400, 413, 415, 422})
CODE_RE = re.compile(r"^[a-z0-9_]{1,64}$")
ROTATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ClientError(Exception):
    """A failure to report to the user; the message never contains a token or text."""


class ReenrollRequiredError(ClientError):
    def __init__(self, status: int) -> None:
        super().__init__(
            f"the server answered {status}: the host token is unknown, expired or revoked. Re-enrollment is required:"
            " get a new enrollment token (rge_...) from an admin and run again with --re-enroll"
        )
        self.status = status


@dataclass(frozen=True)
class Response:
    status: int
    headers: Mapping[str, str]  # lower-case names
    body: bytes

    def json(self) -> dict[str, Any]:
        try:
            data = json.loads(self.body)
        except ValueError:
            raise ClientError(f"the server sent a non-JSON body (status {self.status})") from None
        if not isinstance(data, dict):
            raise ClientError(f"the server sent an unexpected body (status {self.status})")
        return data

    def code(self) -> str:
        """The `error` code of a failure body, or a generic one; never other text from the body."""
        try:
            value = json.loads(self.body).get("error")
        except (ValueError, AttributeError):
            value = None
        return value if isinstance(value, str) and CODE_RE.match(value) else f"http_{self.status}"


Transport = Callable[[str, str, Mapping[str, str], bytes | None], Response]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # a redirect would carry the Authorization header to another origin


class UrllibTransport:
    def __init__(self, *, timeout: float = 30.0, ca_file: str | None = None) -> None:
        handlers: list[Any] = [urllib.request.ProxyHandler({}), _NoRedirect()]  # no env proxy, no redirects
        context = ssl.create_default_context(cafile=ca_file)  # verifies the chain and the host name
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        handlers.append(urllib.request.HTTPSHandler(context=context))
        self._opener = urllib.request.build_opener(*handlers)
        self._timeout = timeout

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None) -> Response:
        request = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
        try:
            with self._opener.open(request, timeout=self._timeout) as reply:
                return Response(reply.status, _lower(reply.headers), reply.read())
        except urllib.error.HTTPError as error:
            with error:
                return Response(error.code, _lower(error.headers), error.read())


def _lower(headers: Any) -> dict[str, str]:
    return {name.lower(): value for name, value in headers.items()}


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url: str, *, allow_insecure_http: bool = False) -> str:
    """A bare `scheme://host[:port]` origin. Plain http only for loopback (as the server's development mode) or with
    the explicit lab opt-in."""
    parts = urlsplit(url)
    try:
        parts.port  # noqa: B018 - raises on a bad port
    except ValueError:
        raise ClientError("the URL has an invalid port") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ClientError("the URL must be http(s)://host[:port]")
    if parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ClientError("the URL must be a bare origin: no credentials, path, query or fragment")
    if parts.scheme == "http" and not is_loopback_host(parts.hostname) and not allow_insecure_http:
        raise ClientError(
            "refusing plain http to a non-loopback host: tokens and text would cross the network unencrypted"
            " (use https, or opt in with allow_insecure_http = true / --allow-insecure-http inside the lab"
            " compose network)"
        )
    return f"{parts.scheme}://{parts.netloc}"


def retry_after_seconds(value: str | None) -> float:
    try:
        seconds = float(value) if value is not None else 1.0
    except ValueError:
        seconds = 1.0
    if not math.isfinite(seconds):  # "nan" would reach time.sleep and raise
        seconds = 1.0
    return min(max(seconds, 0.0), RETRY_AFTER_CAP_S)


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class Ingest:
    """One server and one state directory. `host.json` holds the token; it is rewritten on enroll and rotate."""

    def __init__(
        self,
        base_url: str,
        state: State,
        *,
        transport: Transport,
        sleep: Callable[[float], object] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        seed: int = 0,
        max_attempts: int = 8,
        log: Callable[[str], None] = lambda _message: None,
    ) -> None:
        self.base_url = base_url
        self.state = state
        self.transport = transport
        self.sleep = sleep
        self.now = now
        self.rng = random.Random(seed)
        self.max_attempts = max_attempts
        self.log = log
        self.user_agent = USER_AGENT
        self.host: dict[str, Any] | None = state.load_host()
        self.config: dict[str, Any] | None = None
        self.server_offset: timedelta | None = None  # server clock minus ours, from the last live reply

    # -- low level -------------------------------------------------------------------------------------------------

    def _backoff(self, attempt: int) -> float:
        return self.rng.uniform(0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt))  # full jitter

    def request(
        self, method: str, path: str, token: str, body: bytes | None = None, *, gzipped: bool = False
    ) -> Response:
        """One request with the retry policy: 429/503 wait `Retry-After`, other 5xx and network errors back off.
        Returns any other response (the caller judges 2xx and 4xx); gives up after `max_attempts`."""
        headers = {"Authorization": f"Bearer {token}", "User-Agent": self.user_agent}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if gzipped:
            headers["Content-Encoding"] = "gzip"
        reason = "no attempt"
        for attempt in range(self.max_attempts):
            try:
                reply = self.transport(method, self.base_url + path, headers, body)
            except OSError:  # URLError, timeouts and connection errors
                reason, delay = "network error", self._backoff(attempt)
            else:
                if reply.status in (429, 503):
                    reason, delay = f"status {reply.status}", retry_after_seconds(reply.headers.get("retry-after"))
                elif reply.status >= 500:
                    reason, delay = f"status {reply.status}", self._backoff(attempt)
                else:
                    return reply
            self.log(f"{method} {path}: {reason}, retrying in {delay:.1f}s")
            self.sleep(delay)
        raise ClientError(f"{method} {path} failed after {self.max_attempts} attempts ({reason})")

    def _observe(self, data: Mapping[str, Any]) -> None:
        """Note the server's clock from a live reply's `server_time` (config and batch replies carry it)."""
        value = data.get("server_time")
        if not isinstance(value, str):
            return
        with contextlib.suppress(ValueError, OverflowError):  # a malformed time leaves the last offset
            self.server_offset = parse_time(value) - self.now()

    def server_now(self) -> datetime:
        """Our estimate of the server's clock: ours until a live reply has shown the offset."""
        return self.now() + (self.server_offset or timedelta(0))

    def _token(self) -> str:
        if self.host is None:
            raise ClientError("not enrolled")
        return self.host["host_token"]

    def _auth_failed(self, reply: Response) -> None:
        if reply.status in (401, 403):
            raise ReenrollRequiredError(reply.status)

    # -- enrollment, config, rotation ------------------------------------------------------------------------------

    def enroll(self, enroll_token: str, sensor_version: str) -> None:
        reply = self.request(
            "POST", "/api/v1/ingest/enroll", enroll_token, json.dumps({"sensor_version": sensor_version}).encode()
        )
        if reply.status in (401, 403):
            raise ClientError(
                f"enrollment refused ({reply.status}): the enrollment token is unknown, used or expired;"
                " get a new one from an admin"
            )
        if reply.status != 200:
            raise ClientError(f"enrollment failed ({reply.code()})")
        issued = reply.json()
        self.host = {
            "url": self.base_url,
            "host_id": issued["host_id"],
            "host_token": issued["host_token"],
            "expires_at": issued["expires_at"],
            "rotate_after": issued["rotate_after"],
            "pending_rotation_id": None,
        }
        self.state.save_host(self.host)

    def fetch_config(self) -> dict[str, Any]:
        """Read `/ingest/config` and cache it; on a network failure fall back to the cache."""
        try:
            reply = self.request("GET", "/api/v1/ingest/config", self._token())
        except ClientError:
            cached = self.state.load_config()
            if cached is None:
                raise
            self.log("config unavailable, using the cached copy")
            self.config = cached
            return cached
        self._auth_failed(reply)
        if reply.status != 200:
            raise ClientError(f"/config failed ({reply.code()})")
        self.config = reply.json()
        self._observe(self.config)
        self.state.save_config(self.config)
        return self.config

    def rotation_due(self) -> bool:
        return self.host is not None and self.now() >= parse_time(self.host["rotate_after"])

    def rotate(self) -> None:
        """Swap the host token. The `rotation_id` is saved before the call, so after a crash the same id is retried
        and the server (which allows that) hands out the same successor instead of flagging theft."""
        assert self.host is not None
        rotation_id = self.host.get("pending_rotation_id")
        if not (isinstance(rotation_id, str) and ROTATION_ID_RE.match(rotation_id)):
            rotation_id = "rot-" + uuid.uuid4().hex
            self.host["pending_rotation_id"] = rotation_id
            self.state.save_host(self.host)
        reply = self.request(
            "POST", "/api/v1/ingest/token/rotate", self._token(), json.dumps({"rotation_id": rotation_id}).encode()
        )
        self._auth_failed(reply)
        if reply.status != 200:
            raise ClientError(f"token rotation failed ({reply.code()})")
        issued = reply.json()
        self.host.update(
            host_token=issued["host_token"],
            expires_at=issued["expires_at"],
            rotate_after=issued["rotate_after"],
            pending_rotation_id=None,
        )
        self.state.save_host(self.host)
        self.fetch_config()  # section 4: the sensor re-reads the config after each rotation

    # -- batches ---------------------------------------------------------------------------------------------------

    def send_batch(self, batch_id: str, body: bytes) -> tuple[str, dict[str, Any] | None]:
        """Send one stored gzip body. ("sent", response) on 200/202; ("quarantined", None) on a status the server will
        never accept (`QUARANTINE_STATUSES`); raises `ReenrollRequiredError` on 401/403 and `ClientError` on any other
        status, keeping the batch pending for a retry."""
        reply = self.request("POST", "/api/v1/ingest/batches", self._token(), body, gzipped=True)
        self._auth_failed(reply)
        if reply.status in (200, 202):
            self.state.drop_pending(batch_id)
            data = reply.json()
            self._observe(data)
            return "sent", data
        if reply.status in QUARANTINE_STATUSES:
            sessions, events = count_batch(body)
            self.state.quarantine(batch_id, reply.status, reply.code(), sessions=sessions, events=events)
            return "quarantined", None
        raise ClientError(f"unexpected status {reply.status} for a batch")


def count_batch(body: bytes) -> tuple[int, int]:
    try:
        sessions = json.loads(gzip.decompress(body))["sessions"]
        return len(sessions), sum(len(s["events"]) for s in sessions)
    except (OSError, ValueError, KeyError, TypeError):
        return 0, 0
