"""Construct a private teammate session through MIRA's ordinary session path."""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.interface import NullFrontend
from core.interface.events import RuntimeEvent
from session.store import SessionStore

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from core.application.app import MiraApplication
    from core.application.session import MiraSession
    from core.application.team_delivery import TeamDelivery


class _TeammateFrontend(NullFrontend):
    def __init__(self, member: Teammate) -> None:
        self.member = member

    def emit(self, event) -> None:
        if isinstance(event, RuntimeEvent) and event.kind == "session" and event.state == "turn_started":
            self.member.turn_id = event.turn_id


async def open_teammate(
    application: MiraApplication, main_id: str, member: Teammate, delivery: TeamDelivery,
) -> MiraSession:
    store = SessionStore(application.store.session_directory(main_id) / "teammates")
    session_id = application.new_session_id()
    member.session_id = session_id
    try:
        session = await application._open_session(
            session_id, teammate_store=store, frontend=_TeammateFrontend(member),
            team_delivery=delivery, team_member=member,
        )
    except BaseException:
        if session := application._sessions.get(session_id):
            await session.close(persist=False)
        store.delete(session_id)
        raise
    return session
