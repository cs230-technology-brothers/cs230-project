"""Engines. One per process, with that process's own role in its DATABASE_URL."""

from pydantic import SecretStr
from sqlalchemy import Engine, create_engine


def make_engine(url: SecretStr | str, application_name: str, pool_size: int = 4) -> Engine:
    value = url.get_secret_value() if isinstance(url, SecretStr) else url
    return create_engine(
        value,
        pool_size=pool_size,
        max_overflow=2,
        pool_pre_ping=True,
        connect_args={"application_name": application_name, "connect_timeout": 3},
    )
