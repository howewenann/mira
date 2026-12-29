"""Logical teammate identity and lifecycle for one Lead session."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

TEAM_MEMBER = "team-member"
LEAD = "Lead"
RESERVED_NAMES = frozenset({LEAD.casefold(), "everyone", "you", TEAM_MEMBER})
ACTIVE = frozenset({"recruiting", "starting", "running"})


@dataclass(slots=True)
class Teammate:
    id: str
    name: str
    instructions: str
    thread_id: str | None = None
    run_id: str | None = None
    session_id: str | None = None
    turn_id: str | None = None
    status: Literal[
        "recruiting", "starting", "running", "idle", "error", "stopped", "interrupted", "waiting", "closed"
    ] = "recruiting"
    recruitment_index: int = 0
    deferred_task: str | None = None


class TeamRegistry:
    """Reserve names and capacity atomically on the owning session's event loop."""

    def __init__(self, max_teammates: int = 5) -> None:
        self._members: dict[str, Teammate] = {}
        self._next_recruitment_index = 0
        self.max_teammates = max_teammates

    @property
    def members(self) -> tuple[Teammate, ...]:
        return tuple(self._members.values())

    def resolve(self, name: str) -> Teammate | None:
        return self._members.get(name.strip().casefold())

    def by_id(self, member_id: str) -> Teammate | None:
        return next((member for member in self._members.values() if member.id == member_id), None)

    def restore(self, members: list[Teammate]) -> None:
        self._members = {member.name.casefold(): member for member in members}
        self._next_recruitment_index = max((member.recruitment_index for member in members), default=-1) + 1

    def reserve(self, name: str, instructions: str) -> Teammate:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,29}", name.strip()):
            raise ValueError("Use a name of 1–30 letters, digits, underscores or hyphens, starting with a letter.")
        name = name.strip()
        key = name.casefold()
        if key in RESERVED_NAMES or key in self._members:
            raise ValueError("That name is already taken or reserved.")
        if len(self._members) >= self.max_teammates:
            raise ValueError(f"The team already has {self.max_teammates} teammates.")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("Include an initial assignment.")
        member = Teammate(id=uuid4().hex, name=name, instructions=instructions,
                          recruitment_index=self._next_recruitment_index)
        self._next_recruitment_index += 1
        self._members[key] = member
        return member

    def release(self, member: Teammate) -> None:
        key = member.name.casefold()
        if self._members.get(key) is member:
            del self._members[key]
