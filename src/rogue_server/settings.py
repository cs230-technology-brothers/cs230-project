"""Settings read from the environment, and the production and development-mode checks of architecture.md section 8.

Nothing else in the server reads `os.environ`. A check returns variable names, never values.
"""

import ipaddress
import sys
from typing import Literal
from urllib.parse import SplitResult, urlsplit

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

from rogue_server import scrub

EX_CONFIG = 78
PLACEHOLDER = "CHANGE_ME"
DEV_PREFIX = "dev-only-"
MIN_KEY_LEN = 32
MIN_PASSWORD_LEN = 24

Role = Literal["api", "worker", "migrate", "models"]
DB_USER: dict[str, str] = {"api": "rogue_api", "worker": "rogue_worker", "migrate": "rogue_owner"}


class Settings(BaseSettings):
    """Field names are the environment variable names in lower case. An empty variable counts as unset."""

    model_config = SettingsConfigDict(env_ignore_empty=True, extra="ignore", frozen=True)

    rogue_env: Literal["production", "development"] = "production"
    rogue_public_url: str = ""
    rogue_bind_addr: str = ""
    forwarded_allow_ips: str = "127.0.0.1"
    rogue_log_level: Literal["debug", "info", "warning", "error"] = "info"

    database_url: SecretStr | None = None
    rogue_db_admin_url: SecretStr | None = None
    rogue_db_owner_password: SecretStr | None = None
    rogue_db_api_password: SecretStr | None = None
    rogue_db_worker_password: SecretStr | None = None

    rogue_secret_key: SecretStr | None = None
    rogue_name_hmac_key: SecretStr | None = None
    rogue_bootstrap_admin_email: str = ""
    rogue_bootstrap_admin_password: SecretStr | None = None
    rogue_dev_enroll_token: SecretStr | None = None

    rogue_session_idle_minutes: int = Field(120, ge=1)
    rogue_session_absolute_hours: int = Field(12, ge=1)
    rogue_enrollment_ttl_hours: int = Field(24, ge=1)
    rogue_host_token_ttl_days: int = Field(90, ge=1)
    rogue_token_rotation_grace_hours: int = Field(24, ge=1)
    rogue_device_cookie_days: int = Field(90, ge=1)

    # Where enrolled hosts reach the server (shown in the Add host dialog; empty: the UI uses its own origin), and the
    # read-only directory with the sensor packages and SHA256SUMS (empty: none listed).
    rogue_sensor_server_url: str = ""
    rogue_sensor_dist_dir: str = ""

    rogue_model_release: str = ""
    rogue_models_source: str = "model-cache"
    rogue_device: Literal["cpu", "cuda", "auto"] = "cpu"
    rogue_scorer: Literal["real", "fake"] = "real"
    rogue_score_batch: int = Field(64, ge=1)
    rogue_worker_claim_sessions: int = Field(8, ge=1)
    rogue_worker_poll_seconds: float = Field(2.0, gt=0)

    # The floors match the minimums enforced in SQL by the purge functions (migration 0001).
    rogue_retention_days: int = Field(30, ge=7)
    rogue_audit_retention_days: int = Field(365, ge=90)
    rogue_ingest_batch_retention_days: int = Field(30, ge=7)
    rogue_export_dir: str = "/exports"

    # The limits are fixed by the ingest contract (section 4); a deployment may only lower them.
    rogue_ingest_max_body_kb: int = Field(1024, ge=1, le=1024)
    rogue_ingest_max_inflated_kb: int = Field(4096, ge=1, le=4096)
    rogue_ingest_max_events: int = Field(1000, ge=1, le=1000)
    rogue_scrub_pool_size: int = Field(4, ge=1, le=32)
    rogue_ingest_max_inflight_per_host: int = Field(2, ge=1, le=16)
    rogue_scrub_budget_retries: int = Field(3, ge=1, le=10)  # attempts of one batch_id before it is accepted

    @property
    def development(self) -> bool:
        return self.rogue_env == "development"

    def summary(self) -> dict[str, str | int | float | bool]:
        """Non-secret settings for the startup log."""
        return {
            "env": self.rogue_env,
            "public_url": self.rogue_public_url,
            "bind_addr": self.rogue_bind_addr or "127.0.0.1",
            "log_level": self.rogue_log_level,
            "scorer": self.rogue_scorer,
            "device": self.rogue_device,
            "model_release": self.rogue_model_release or "unset",
        }

    def check(self, role: Role) -> list[str]:
        """Names of the variables that make this process refuse to start (empty: fine)."""
        problems: set[str] = set()
        if role == "models":
            return []
        problems |= self._check_database(role)
        if not self.rogue_public_url:
            problems.add("ROGUE_PUBLIC_URL")
        if self.rogue_sensor_server_url and bare_origin(self.rogue_sensor_server_url) is None:
            problems.add("ROGUE_SENSOR_SERVER_URL")
        if role == "api":
            problems |= {name for name, key in self._keys() if key is None or not key.get_secret_value()}
        if role in ("api", "worker") and self.rogue_db_admin_url is not None:
            problems.add("ROGUE_DB_ADMIN_URL")
        if self.development:
            problems |= self._check_development()
        else:
            problems |= self._check_production(role)
        return sorted(problems)

    def _keys(self) -> list[tuple[str, SecretStr | None]]:
        return [("ROGUE_SECRET_KEY", self.rogue_secret_key), ("ROGUE_NAME_HMAC_KEY", self.rogue_name_hmac_key)]

    def _check_database(self, role: Role) -> set[str]:
        problems: set[str] = set()
        url = _parse_url(self.database_url)
        if url is None or url.get_backend_name() != "postgresql" or url.username != DB_USER[role]:
            problems.add("DATABASE_URL")
        if role == "migrate":
            admin = _parse_url(self.rogue_db_admin_url)
            if admin is None or admin.get_backend_name() != "postgresql" or not admin.password:
                problems.add("ROGUE_DB_ADMIN_URL")
            for name, secret in self._role_passwords():
                if secret is None or not secret.get_secret_value():
                    problems.add(name)
        return problems

    def _role_passwords(self) -> list[tuple[str, SecretStr | None]]:
        return [
            ("ROGUE_DB_OWNER_PASSWORD", self.rogue_db_owner_password),
            ("ROGUE_DB_API_PASSWORD", self.rogue_db_api_password),
            ("ROGUE_DB_WORKER_PASSWORD", self.rogue_db_worker_password),
        ]

    def _check_development(self) -> set[str]:
        problems: set[str] = set()
        if self.rogue_public_url and not is_loopback_public_url(self.rogue_public_url):
            problems.add("ROGUE_PUBLIC_URL")
        if not is_loopback_bind(self.rogue_bind_addr):
            problems.add("ROGUE_BIND_ADDR")
        return problems

    def _check_production(self, role: Role) -> set[str]:
        problems: set[str] = set()
        if self.rogue_public_url and not public_url_allowed(self.rogue_public_url, self.rogue_bind_addr):
            problems.add("ROGUE_PUBLIC_URL")
        if self.rogue_log_level == "debug":
            problems.add("ROGUE_LOG_LEVEL")
        for name, key in self._keys():
            if key is not None and weak(key, MIN_KEY_LEN):
                problems.add(name)
        url = _parse_url(self.database_url)
        if url is not None and weak(url.password, MIN_PASSWORD_LEN):
            problems.add("DATABASE_URL")
        if role == "migrate":
            admin = _parse_url(self.rogue_db_admin_url)
            if admin is not None and weak(admin.password, MIN_PASSWORD_LEN):
                problems.add("ROGUE_DB_ADMIN_URL")
            for name, secret in self._role_passwords():
                if secret is not None and weak(secret, MIN_PASSWORD_LEN):
                    problems.add(name)
        if not self.rogue_model_release or self.rogue_model_release not in _known_releases():
            problems.add("ROGUE_MODEL_RELEASE")
        if "/" in self.rogue_models_source or self.rogue_models_source.startswith("."):
            problems.add("ROGUE_MODELS_SOURCE")
        if self.rogue_dev_enroll_token is not None:
            problems.add("ROGUE_DEV_ENROLL_TOKEN")
        if self.rogue_scorer == "fake":
            problems.add("ROGUE_SCORER")
        if role == "api" and scrub.is_stub():
            problems.add("rogue_data.scrub")  # the api would re-scrub with the dev stub, not the training scrubber
        return problems


def _known_releases() -> set[str]:
    try:
        from rogue_authorship.release import RELEASES
    except ImportError:
        return set()
    return set(RELEASES)


def _parse_url(value: SecretStr | None) -> URL | None:
    if value is None:
        return None
    try:
        return make_url(value.get_secret_value())
    except Exception:
        return None


def weak(value: SecretStr | str | None, min_len: int) -> bool:
    """An unset, placeholder, dev-only or too short secret."""
    if value is None:
        return True
    text = value.get_secret_value() if isinstance(value, SecretStr) else value
    return len(text) < min_len or text.upper() == PLACEHOLDER or text.startswith(DEV_PREFIX)


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_loopback_bind(addr: str) -> bool:
    """Empty means the compose default, 127.0.0.1. Only an IP in 127.0.0.0/8 or ::1 counts."""
    addr = addr.strip().strip("[]")
    if not addr:
        return True
    try:
        return ipaddress.ip_address(addr).is_loopback
    except ValueError:
        return False


def bare_origin(url: str) -> SplitResult | None:
    """The parsed URL if it is exactly scheme://host[:port] (http or https, a lone "/" allowed), else None."""
    if "\\" in url or "?" in url or "#" in url or any(c.isspace() or not c.isprintable() for c in url):
        return None
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        return None
    return parts if parts.path in ("", "/") else None


def is_loopback_public_url(url: str) -> bool:
    """A bare loopback origin over http or https (development mode)."""
    parts = bare_origin(url)
    return parts is not None and _is_loopback_host(parts.hostname)


def public_url_allowed(url: str, bind_addr: str) -> bool:
    """A bare https origin, or a bare http one only if its host and the bind address are both loopback."""
    parts = bare_origin(url)
    if parts is None:
        return False
    if parts.scheme == "https":
        return True
    return is_loopback_public_url(url) and is_loopback_bind(bind_addr)


def load_settings(role: Role) -> Settings:
    """Read and check the settings, or print the offending names (never values) and exit 78."""
    try:
        settings = Settings()
    except ValidationError as exc:
        names = sorted({str(err["loc"][0]).upper() for err in exc.errors() if err["loc"]})
        print(f"refusing to start: invalid settings: {', '.join(names)}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    problems = settings.check(role)
    if problems:
        print(f"refusing to start ({settings.rogue_env}): fix these variables: {', '.join(problems)}", file=sys.stderr)
        sys.exit(EX_CONFIG)
    return settings
