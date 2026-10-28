"""User management schemas. A temporary password appears only in `UserWithPassword`, once, and is never stored."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, field_validator, model_validator

from rogue_server import notify

Role = Literal["analyst", "admin"]
UserStatus = Literal["active", "locked", "disabled", "must_change_password"]
MAX_USERS = 500


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class UserItem(BaseModel):
    """`status` is the first that applies: disabled, locked, must_change_password, active. The booleans are the
    separate facts. `locked`: some source address is locked out right now, or the account's hourly limit is reached."""

    id: UUID
    email: str
    role: Role
    status: UserStatus
    disabled: bool
    locked: bool
    must_change_password: bool
    last_login_at: datetime | None
    created_at: datetime


class UserList(BaseModel):
    items: list[UserItem]


class AssignableUser(BaseModel):
    """The only fields an analyst may see of a colleague."""

    id: UUID
    email: str


class AssignableList(BaseModel):
    items: list[AssignableUser]


class UserWithPassword(UserItem):
    """Returned once by create and reset. The caller hands `temporary_password` to the user out of band."""

    temporary_password: str


class CreateUser(Strict):
    email: StrictStr
    role: Role

    @field_validator("email")
    @classmethod
    def plain_address(cls, value: str) -> str:
        try:
            return notify.check_address(value.strip())
        except notify.AddressError:
            raise ValueError("not an email address") from None


class UpdateUser(Strict):
    """Only the fields sent change; at least one."""

    role: Role | None = None
    disabled: StrictBool | None = None

    @model_validator(mode="after")
    def not_empty(self) -> "UpdateUser":
        if self.role is None and self.disabled is None:
            raise ValueError("nothing to change")
        return self
