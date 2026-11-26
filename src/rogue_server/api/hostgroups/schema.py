"""Host group schemas. A group is a name, a description and the hosts in it; its policy override is the detection
policy API's (`/detection/policy?group_id=`)."""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator, model_validator

from rogue_server.api.shared import PolicyRef

GroupName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._ -]*$"),
]
Description = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _no_nul(value: str | None) -> str | None:
    if value is not None and "\x00" in value:
        raise ValueError("NUL")
    return value


class CreateGroup(Strict):
    name: GroupName
    description: Description = ""

    _clean = field_validator("description")(_no_nul)


class UpdateGroup(Strict):
    """Only the fields sent change; at least one."""

    name: GroupName | None = None
    description: Description | None = None

    _clean = field_validator("description")(_no_nul)

    @model_validator(mode="after")
    def something(self) -> "UpdateGroup":
        if self.name is None and self.description is None:
            raise ValueError("nothing to change")
        return self


class HostGroup(BaseModel):
    """`override` is the group's own detection policy; null means its hosts inherit the global one."""

    id: UUID
    name: str
    description: str
    created_at: datetime
    created_by: str | None  # the admin's email
    n_hosts: int
    override: PolicyRef | None


class HostGroupList(BaseModel):
    items: list[HostGroup]


class SetGroup(BaseModel):
    """`group_id` null removes the host from its group."""

    model_config = ConfigDict(extra="forbid")

    group_id: UUID | None
