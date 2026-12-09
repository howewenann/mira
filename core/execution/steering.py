"""Own the active steering target and persist its delivery status."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage

from agent.execution.steering import TEAM_MAIL_ID_PREFIX, STEERING_NAMESPACE, STEERING_NOTICE, SteeringRouter, SteeringStatus
from core.execution.inspection.live import InspectionEvent, LiveInspectionStore
from session.context import agent_state, append_event

if TYPE_CHECKING:
    from core.application.session import MiraSession
    from core.interface import FrontendEmitter
    from session.recorder import SessionRecorder


class SteeringTurn:
    """Bind the session's steer action to the current native execution."""

    def __init__(self) -> None:
        self.router: SteeringRouter | None = None
        self._cancelled = False

    def active(self, namespace: str = "") -> bool:
        inbox = self.router.inbox(namespace) if self.router is not None else None
        return inbox is not None and inbox.active

    def submit(self, text: str, namespace: str = "") -> str | None:
        inbox = self.router.inbox(namespace) if self.router is not None else None
        return inbox.submit(text) if inbox is not None else None

    def can_cancel(self, message_id: str, namespace: str = "") -> bool:
        inbox = self.router.inbox(namespace) if self.router is not None else None
        return inbox is not None and inbox.can_cancel(message_id)

    def cancel(self, message_id: str, namespace: str = "") -> bool:
        inbox = self.router.inbox(namespace) if self.router is not None else None
        return inbox is not None and inbox.cancel(message_id)

    def start(
        self, recorder: SessionRecorder, emitter: FrontendEmitter, thread_id: str,
        inspections: LiveInspectionStore | None = None, *, recovering: bool = False,
    ) -> SteeringRouter:
        def record(message: HumanMessage, status: SteeringStatus) -> None:
            message_id = str(message.id)
            if message_id.startswith(TEAM_MAIL_ID_PREFIX):
                return
            notice = message.additional_kwargs.get(STEERING_NOTICE)
            event = next((item for item in reversed(recorder.record.get("events", ()))
                          if item.get("message_id") == message_id
                          and item.get("type") in {"steering", "steering_notice"}), None)
            if event is None:
                metadata = {"thread_id": thread_id}
                if notice:
                    metadata[STEERING_NOTICE] = notice
                event = append_event(recorder.record, {
                    "type": "steering_notice" if notice else "steering",
                    "mode": recorder.mode, "turn_id": emitter.turn_id,
                    "text": str(message.content), "message_id": message_id,
                    "metadata": metadata,
                })
            elif status == "pending":
                return
            event["status"] = status
            if status == "unconfirmed" and self._cancelled:
                event["metadata"]["cancelled"] = True
            recorder.save()
            if not notice:
                emitter.steering_message(
                    event["text"], status, mode=recorder.mode, message_id=message_id,
                    event_id=event["id"], created_at=event["created_at"],
                )

        def child_status(namespace: str, message: HumanMessage, status: SteeringStatus) -> None:
            item = inspections.for_namespace(namespace) if inspections is not None else None
            if item is not None:
                kind = "steering_notice" if STEERING_NOTICE in message.additional_kwargs else "steering"
                metadata = dict(message.additional_kwargs)
                if status == "unconfirmed" and self._cancelled:
                    metadata["cancelled"] = True
                if status == "pending" and any(event.message_id == message.id for event in item.events):
                    return
                inspections.update_steering(item.id, InspectionEvent(
                    kind, text=str(message.content), message_id=str(message.id), steering_status=status,
                    metadata=metadata,
                ))

        def child_active(namespace: str) -> None:
            if inspections is None:
                return
            item = inspections.for_namespace(namespace)
            inbox = self.router.inbox(namespace) if self.router is not None else None
            if recovering and item is not None and inbox is not None and inbox.active:
                displayed = [key for event in item.events if event.kind == "steering_boundary" for key in event.message_ids]
                inbox.restore_presentation(displayed)
                inbox.recover([
                    HumanMessage(content=event.text, id=event.message_id,
                                 additional_kwargs={STEERING_NAMESPACE: namespace})
                    for event in item.events if event.kind == "steering" and event.steering_status == "incorporated"
                ])
                for event in item.events:
                    if event.kind == "steering_notice" and event.metadata.get(STEERING_NOTICE):
                        inbox.enqueue(HumanMessage(
                            content=event.text, id=event.message_id,
                            additional_kwargs={STEERING_NOTICE: event.metadata[STEERING_NOTICE]},
                        ))
            inspections.steering_changed(namespace)

        def boundary(namespace: str, messages: list[HumanMessage]) -> None:
            messages = [message for message in messages if not str(message.id).startswith(TEAM_MAIL_ID_PREFIX)]
            if not messages:
                return
            ids = [str(message.id) for message in messages]
            if namespace:
                item = inspections.for_namespace(namespace) if inspections is not None else None
                if item is not None:
                    inspections.append(item.id, InspectionEvent("steering_boundary", message_ids=tuple(ids)))
                return
            event = append_event(recorder.record, {
                "type": "steering_boundary", "turn_id": emitter.turn_id, "message_ids": ids,
            })
            recorder.save()
            notices = [str(message.content) for message in messages if STEERING_NOTICE in message.additional_kwargs]
            emitter.steering_boundary(notices, event_id=event["id"], message_id=ids[0])

        def handoff(namespace: str, message_ids: tuple[str, ...]) -> None:
            item = inspections.for_namespace(namespace) if namespace and inspections is not None else None
            if not namespace or item is not None:
                # The inbox is already protected. Frontend updates run outside the model hook.
                asyncio.get_running_loop().call_soon(emitter.steering_handoff, message_ids, item.id if item else "")

        self._cancelled = False
        self.router = SteeringRouter(
            on_child_status=child_status,
            on_child_active=child_active,
            on_boundary=boundary,
            on_handoff=handoff,
        )
        self.router.open("", record)
        if recovering:
            displayed = {key for entry in recorder.record.get("events", ())
                         if entry.get("type") == "steering_boundary" for key in entry.get("message_ids", ())}
            self.router.inbox().restore_presentation(tuple(displayed))
            for event in recorder.record.get("events", ()):
                if (event.get("type") == "steering_notice" and event.get("turn_id") == emitter.turn_id
                        and event.get("message_id") not in displayed
                        and event.get("metadata", {}).get("thread_id") == thread_id
                        and event["metadata"].get(STEERING_NOTICE)):
                    self.router.inbox().enqueue(HumanMessage(
                        content=event["text"], id=event["message_id"],
                        additional_kwargs={STEERING_NOTICE: event["metadata"][STEERING_NOTICE]},
                    ))
        return self.router

    async def finish(self, agent: Any, thread_id: str, *, cancelled: bool = False) -> None:
        router, self.router = self.router, None
        self._cancelled = cancelled
        if router is None:
            return
        router.begin_close()
        for namespace in router.scopes():
            inbox = router.inbox(namespace)
            if not inbox.active:
                continue
            messages = await checkpoint_messages(agent, thread_id, namespace) if inbox.waiting else []
            if messages is not None:
                inbox.acknowledge(messages)
            inbox.close(confirmed=messages is not None, cancelled=cancelled)
            if namespace and router.on_child_active is not None:
                router.on_child_active(namespace)


async def checkpoint_messages(agent: Any, thread_id: str, namespace: str = "") -> list[Any] | None:
    """Read committed messages, including when a cancelled stream missed values."""
    if not callable(getattr(agent, "aget_state", None)):
        return None
    try:
        if namespace:
            snapshot = await agent.aget_state({
                "configurable": {"thread_id": thread_id, "checkpoint_ns": namespace},
            })
            return snapshot.values.get("messages") if isinstance(snapshot.values, dict) else None
        return (await agent_state(agent, thread_id)).get("messages", [])
    except Exception:
        return None


async def restore_steering_status(session: MiraSession) -> None:
    """Resolve steering records left pending across process or session recovery."""
    receipts = [
        (event, "status", str(event.get("metadata", {}).get("thread_id") or ""), "")
        for event in session.record.get("events", ()) if event.get("type") == "steering"
    ]
    for run in session.record.get("runs", ()):
        receipts.extend(
            (event, "steering_status", run.get("thread_id", ""), run.get("namespace", ""))
            for event in run.get("events", ()) if event.get("kind") == "steering"
        )
    by_scope: dict[tuple[str, str], set[str] | None] = {}
    changed = False
    for event, field, thread_id, namespace in receipts:
        if event.get(field) not in {"pending", "unconfirmed"}:
            continue
        scope = thread_id, namespace
        if scope not in by_scope:
            agent = session.agent if thread_id == session.id else session.plan_agent
            messages = await checkpoint_messages(agent, thread_id, namespace) if thread_id else None
            by_scope[scope] = (
                {str(message.id) for message in messages if isinstance(message, HumanMessage)}
                if messages is not None else None
            )
        present = by_scope[scope]
        status = "unconfirmed" if present is None else (
            "incorporated" if event.get("message_id") in present else (
                "cancelled" if event.get("metadata", {}).get("cancelled") else "undelivered"
            )
        )
        if event[field] != status:
            event[field] = status
            changed = True
    if changed:
        session.application.store.save(session.record)
