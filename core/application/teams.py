"""Construct a private teammate session through MIRA's ordinary session path."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from core.interface import NullFrontend
from core.interface.events import RuntimeEvent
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


class _TeammateFrontend(NullFrontend):
    def __init__(self, member: Teammate, save: Callable[[], None]) -> None:
        self.member = member
        self.save = save

    def emit(self, event) -> None:
        if isinstance(event, RuntimeEvent) and event.kind == "session" and event.state == "turn_started":
            self.member.turn_id = event.turn_id
            self.save()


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
            session_id, teammate_store=store, frontend=_TeammateFrontend(member, delivery.save),
            team_delivery=delivery, team_member=member,
        )
    except BaseException:
        if session := application._sessions.get(session_id):
            await session.close(persist=False)
        if not existing:
            store.delete(session_id)
        raise
    return session
