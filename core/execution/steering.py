"""Own the active steering target and persist its delivery status."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage

from agent.execution.steering import SteeringRouter, SteeringStatus
from session.context import agent_state, append_event

if TYPE_CHECKING:
    from core.application.session import MiraSession
    from core.interface import FrontendEmitter
    from session.recorder import SessionRecorder


class SteeringTurn:
    """Bind the session's steer action to the current native execution."""

    def __init__(self) -> None:
        self.router: SteeringRouter | None = None

    def submit(self, text: str) -> str | None:
        inbox = self.router.inbox() if self.router is not None else None
        return inbox.submit(text) if inbox is not None else None

    def start(
        self, recorder: SessionRecorder, emitter: FrontendEmitter, thread_id: str,
    ) -> SteeringRouter:
        def record(message: HumanMessage, status: SteeringStatus) -> None:
            message_id = str(message.id)
            if status == "pending":
                event = append_event(recorder.record, {
                    "type": "steering", "mode": recorder.mode, "turn_id": emitter.turn_id,
                    "text": str(message.content), "message_id": message_id,
                    "metadata": {"thread_id": thread_id},
                })
            else:
                # Saving normalizes the record and replaces the event objects.
                event = next(
                    item for item in reversed(recorder.record["events"])
                    if item.get("message_id") == message_id
                )
            event["status"] = status
            recorder.save()
            emitter.steering_message(
                event["text"], status, mode=recorder.mode, message_id=message_id,
                event_id=event["id"], created_at=event["created_at"],
            )

        self.router = SteeringRouter()
        self.router.open("", record)
        return self.router

    async def finish(self, agent: Any, thread_id: str) -> None:
        router, self.router = self.router, None
        inbox = router.inbox() if router is not None else None
        if inbox is None:
            return
        messages = await checkpoint_messages(agent, thread_id) if inbox.waiting else []
        if messages is not None:
            inbox.acknowledge(messages)
        inbox.close(confirmed=messages is not None)


async def checkpoint_messages(agent: Any, thread_id: str) -> list[Any] | None:
    """Read committed messages, including when a cancelled stream missed values."""
    if not callable(getattr(agent, "aget_state", None)):
        return None
    try:
        return (await agent_state(agent, thread_id)).get("messages", [])
    except Exception:
        return None


async def restore_steering_status(session: MiraSession) -> None:
    """Resolve steering records left pending across process or session recovery."""
    by_thread: dict[str, set[str] | None] = {}
    changed = False
    for event in session.record.get("events", ()):
        if event.get("type") != "steering" or event.get("status") not in {"pending", "unconfirmed"}:
            continue
        thread_id = str(event.get("metadata", {}).get("thread_id") or "")
        if thread_id not in by_thread:
            agent = session.agent if thread_id == session.id else session.plan_agent
            messages = await checkpoint_messages(agent, thread_id) if thread_id else None
            by_thread[thread_id] = (
                {str(message.id) for message in messages if isinstance(message, HumanMessage)}
                if messages is not None else None
            )
        present = by_thread[thread_id]
        status = "unconfirmed" if present is None else (
            "incorporated" if event.get("message_id") in present else "undelivered"
        )
        if event["status"] != status:
            event["status"] = status
            changed = True
    if changed:
        session.application.store.save(session.record)
