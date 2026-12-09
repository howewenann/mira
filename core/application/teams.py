"""Construct a private teammate session through MIRA's ordinary session path."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from core.interface import NullFrontend
from core.interface.events import FrontendEvent, MessageEvent, RuntimeEvent, ToolEvent
from core.interface.requests import ApprovalRequest, ArtifactReviewRequest, FrontendRequest, SessionRequest
from session.store import SessionStore

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from core.application.app import MiraApplication
    from core.application.session import MiraSession
    from core.application.team_delivery import TeamDelivery


def make_team(application: MiraApplication, main_id: str) -> TeamDelivery:
    from core.application.team_delivery import TeamDelivery

    async def open_member(member: Teammate) -> MiraSession:
        return await open_teammate(application, main_id, member, delivery)

    delivery = TeamDelivery(application.store.session_directory(main_id) / "team.json", open_member)
    return delivery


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


class _TeammateFrontend(NullFrontend):
    """Private delivery and one native interaction waiter for a teammate session."""

    def __init__(self, member: Teammate, delivery: TeamDelivery) -> None:
        self.member = member
        self.delivery = delivery
        self.pending: TeammateRequest | None = None
        self._answer: asyncio.Future | None = None
        self.stream_event_id = 0
        self.drafts: dict[tuple[str, str], ToolEvent] = {}

    def emit(self, event: FrontendEvent) -> None:
        member = self.member
        if event.session_id != member.session_id:
            return
        if isinstance(event, RuntimeEvent) and event.kind == "session":
            if event.state == "turn_started":
                member.turn_id = event.turn_id
                self.delivery.save()
            if event.state in {"turn_started", "ready", "closed"}:
                self.stream_event_id = 0
                self.drafts.clear()
        if event.turn_id != member.turn_id or self.delivery._closed:
            return
        if isinstance(event, MessageEvent):
            if event.phase in {"reasoning", "content"}:
                self.stream_event_id = event.event_id
            elif event.phase in {"end", "discard_reasoning"}:
                self.stream_event_id = 0
        elif isinstance(event, ToolEvent):
            key = (event.name, event.tool_call_id)
            if event.phase == "arguments_delta":
                self.drafts[key] = deepcopy(event)
            else:
                self.stream_event_id = 0
                self.drafts.pop(key, None)
                self.drafts.pop((event.name, ""), None)
        if dispatch := getattr(self.delivery.main.frontend, "emit_teammate", None):
            dispatch(self.delivery.main.id, member.id, deepcopy(event))

    async def request(self, request: FrontendRequest) -> Any:
        delivery, member = self.delivery, self.member
        # Teammate assignments run in Act. They can display retained artifacts,
        # but only the normal formal workflow can open an artifact review.
        if (isinstance(request, ArtifactReviewRequest)
                or not getattr(delivery.main.frontend, "teammate_interactions", False)):
            return await super().request(request)
        if (not isinstance(request, SessionRequest) or request.session_id != member.session_id
                or request.turn_id != member.turn_id or not member.run_id or delivery._closed
                or delivery.transport.registry.by_id(member.id) is not member or self.pending is not None):
            raise RuntimeError("The teammate interaction has no active owner.")
        pending = TeammateRequest(uuid4().hex, delivery.main.id, member.id,
                                  request.session_id, member.run_id, request.turn_id, request)
        answer = asyncio.get_running_loop().create_future()
        self.pending, self._answer = pending, answer
        member.status = "waiting"
        notice_id = None
        answered = False
        try:
            content = "approval" if isinstance(request, ApprovalRequest) else "your input"
            notice_id = delivery.public_notice(
                member.id, f"{member.name} requested {content}.",
                request_id=pending.id, waiting=f"{member.name} is waiting for {content}.",
            )["id"]
            delivery.save()
            response = await answer
            answered = True
            return response
        finally:
            answer.cancel()
            self.pending = self._answer = None
            member.status = "running"
            if notice_id is not None:
                delivery.settle_request(notice_id, pending.id, member, answered)
            if answered:
                delivery._dispatch(member.id)

    def respond(self, pending: TeammateRequest, response: Any) -> bool:
        active = self.pending
        if (active is None or self._answer is None or self._answer.done() or self.delivery._closed
                or (pending.id, pending.main_id, pending.member_id, pending.session_id, pending.run_id, pending.turn_id)
                != (active.id, active.main_id, active.member_id, active.session_id, active.run_id, active.turn_id)
                or active.run_id != self.member.run_id or active.turn_id != self.member.turn_id):
            return False
        self._answer.set_result(response)
        return True


async def open_teammate(
    application: MiraApplication, main_id: str, member: Teammate, delivery: TeamDelivery,
) -> MiraSession:
    store = SessionStore(application.store.session_directory(main_id) / "teammates")
    existing = member.session_id is not None
    session_id = member.session_id if existing else application.new_session_id()
    if existing and not store.path(session_id).is_file():
        raise FileNotFoundError("Private teammate session is unavailable.")
    member.session_id = session_id
    try:
        session = await application._open_session(
            session_id, teammate_store=store, frontend=_TeammateFrontend(member, delivery),
            team_delivery=delivery, team_member=member,
        )
    except BaseException:
        if session := application._sessions.get(session_id):
            await session.close(persist=False)
        if not existing:
            store.delete(session_id)
        raise
    return session
