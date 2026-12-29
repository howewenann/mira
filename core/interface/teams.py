"""Detached inspection and human interaction contracts for Agent Teams."""

from __future__ import annotations

from dataclasses import dataclass

from core.interface.events import ToolEvent
from core.interface.requests import SessionRequest


@dataclass(frozen=True, slots=True)
class TeammateRequest:
    id: str
    main_id: str
    member_id: str
    session_id: str
    run_id: str
    turn_id: str
    request: SessionRequest


@dataclass(frozen=True, slots=True)
class TeammateInspection:
    main_id: str
    member_id: str
    session_id: str
    name: str
    status: str
    run_id: str | None
    turn_id: str | None
    stoppable: bool
    steerable: bool
    recovery: str
    pending: TeammateRequest | None
    transcript: dict
    stream_event_id: int
    drafts: tuple[ToolEvent, ...]
    interrupted_tool: bool = False
    recruitment_index: int | None = None
