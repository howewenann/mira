"""Small in-memory store for live inspection transcripts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from typing import Any


@dataclass
class InspectionEvent:
    """One renderable item in a live inspection transcript."""

    kind: str
    text: str = ""
    name: str = ""
    args: Any = None
    call_id: str = ""
    message_id: str = ""
    steering_status: str = ""
    message_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LiveInspection:
    """Process-local transcript for one running or completed child."""

    id: str
    title: str
    inspection_type: str = "subagent"
    events: list[InspectionEvent] = field(default_factory=list)
    status: str = "RUNNING"
    namespace: str = ""
    steerable: bool = False


@dataclass(frozen=True)
class InspectionUpdate:
    """Incremental notification delivered to an open Inspector."""

    operation: str
    event: InspectionEvent | None = None


InspectionListener = Callable[[str, InspectionUpdate], None]


class LiveInspectionStore:
    """Own live inspection state without persistence or session coupling."""

    def __init__(self, on_update: InspectionListener | None = None) -> None:
        self._items: dict[str, LiveInspection] = {}
        self._listeners: dict[str, set[InspectionListener]] = defaultdict(set)
        self._fallback_ids = count(1)
        self._on_update = on_update

    def clear(self) -> None:
        """Release process-local transcripts and subscriptions at session close."""
        self._items.clear()
        self._listeners.clear()

    def restore(self, inspection: LiveInspection) -> None:
        """Restore an existing durable transcript for explicit graph recovery."""
        self._items.setdefault(inspection.id, inspection)

    def allocate_id(self, hint: str = "") -> str:
        """Return a stable unused ID derived from native execution identity."""
        base = f"subagent:{hint}" if hint else f"subagent:live-{next(self._fallback_ids)}"
        candidate = base
        suffix = 2
        while candidate in self._items:
            candidate = f"{base}:{suffix}"
            suffix += 1
        return candidate

    def start(
        self,
        inspection_id: str,
        title: str,
        task: str = "",
        *,
        inspection_type: str = "subagent",
    ) -> LiveInspection:
        """Create a transcript whose first item is always the child request."""
        current = self._items.get(inspection_id)
        if current is None:
            current = LiveInspection(
                id=inspection_id,
                title=title,
                inspection_type=inspection_type,
                events=[InspectionEvent("user", text=str(task or ""))],
            )
            self._items[inspection_id] = current
            self._notify(inspection_id, InspectionUpdate("reset"))
            return current
        changed = False
        if current.status != "RUNNING":
            if current.status == "CANCELLED":
                # These completions are MIRA's interruption markers, not native
                # tool outcomes. A resumed native result must be able to replace them.
                current.events[:] = [event for event in current.events if not (
                    event.kind == "tool_error"
                    and event.text in {"cancelled", "interrupted by session restart"}
                )]
            current.status = "RUNNING"
            changed = True
        if title and current.title != title:
            current.title = title
            changed = True
        if inspection_type and current.inspection_type != inspection_type:
            current.inspection_type = inspection_type
            changed = True
        if task and current.events and current.events[0].kind == "user":
            if current.events[0].text != task:
                current.events[0].text = str(task)
                changed = True
        if changed:
            self._notify(inspection_id, InspectionUpdate("reset"))
        return current

    def update_task(self, inspection_id: str, task: str) -> None:
        """Fill a request that arrived after the native child handle."""
        current = self._items.get(inspection_id)
        if current is None or not task:
            return
        if not current.events:
            current.events.append(InspectionEvent("user", text=str(task)))
        elif current.events[0].kind == "user":
            current.events[0].text = str(task)
        else:
            current.events.insert(0, InspectionEvent("user", text=str(task)))
        self._notify(inspection_id, InspectionUpdate("reset"))

    def append(self, inspection_id: str, event: InspectionEvent) -> None:
        current = self._items.get(inspection_id)
        if current is None:
            return
        current.events.append(event)
        self._notify(inspection_id, InspectionUpdate("append", event))

    def for_namespace(self, namespace: str) -> LiveInspection | None:
        if not namespace:
            return None
        return next((item for item in self._items.values() if item.namespace == namespace), None)

    def bind_namespace(self, inspection_id: str, namespace: str) -> None:
        item = self.get(inspection_id)
        if item is not None and item.namespace != namespace:
            item.namespace = namespace
            self.steering_changed(namespace)

    def steering_changed(self, namespace: str) -> None:
        if (item := self.for_namespace(namespace)) is not None:
            self._notify(item.id, InspectionUpdate("steering"))

    def update_steering(self, inspection_id: str, event: InspectionEvent) -> None:
        current = self._items.get(inspection_id)
        if current is None:
            return
        for item in reversed(current.events):
            if item.message_id == event.message_id:
                item.steering_status = event.steering_status
                item.metadata.update(event.metadata)
                self._notify(inspection_id, InspectionUpdate("update_steering", item))
                return
        self.append(inspection_id, event)

    def upsert_tool_call(self, inspection_id: str, event: InspectionEvent) -> None:
        """Promote a streamed tool draft without creating a duplicate bubble."""
        current = self._items.get(inspection_id)
        if current is None:
            return
        if event.call_id:
            for existing in reversed(current.events):
                if existing.kind == "tool_call" and existing.call_id == event.call_id:
                    if existing.name == event.name and existing.args == event.args:
                        return
                    existing.name = event.name
                    existing.args = event.args
                    self._notify(inspection_id, InspectionUpdate("tool_call_updated", existing))
                    return
        self.append(inspection_id, event)

    def upsert_tool_completion(
        self,
        inspection_id: str,
        event: InspectionEvent,
    ) -> None:
        """Close one exact tool call, preserving transcript order after recovery."""
        current = self._items.get(inspection_id)
        if current is None:
            return
        if event.call_id:
            for index, existing in enumerate(current.events):
                if existing.call_id != event.call_id or existing.kind not in {"tool_result", "tool_error"}:
                    continue
                if current.status == "RUNNING" and existing.kind == "tool_error":
                    current.events[index] = event
                    self._notify(inspection_id, InspectionUpdate("reset"))
                return
            for index in range(len(current.events) - 1, -1, -1):
                existing = current.events[index]
                if existing.kind == "tool_call" and existing.call_id == event.call_id:
                    current.events.insert(index + 1, event)
                    self._notify(inspection_id, InspectionUpdate("append", event))
                    return
        self.append(inspection_id, event)

    def append_delta(self, inspection_id: str, kind: str, delta: str) -> None:
        """Append streamed text while retaining logical transcript bubbles."""
        current = self._items.get(inspection_id)
        text = str(delta or "")
        if current is None or not text:
            return
        # A receipt can arrive in the middle of the current response segment.
        previous = next((event for event in reversed(current.events)
                         if event.kind not in {"steering", "steering_notice"}), None)
        if previous is not None and previous.kind == kind:
            previous.text += text
            self._notify(
                inspection_id,
                InspectionUpdate("delta", InspectionEvent(kind, text=text)),
            )
            return
        event = InspectionEvent(kind, text=text)
        current.events.append(event)
        self._notify(inspection_id, InspectionUpdate("append", event))

    def finish(
        self,
        inspection_id: str,
        *,
        status: str,
        final_response: str | None = None,
        error: str = "",
    ) -> None:
        """Mark terminal and guarantee the parent-facing response is last."""
        current = self._items.get(inspection_id)
        if current is None:
            return
        if error:
            self.append(inspection_id, InspectionEvent("error", text=error))
        if final_response is not None:
            response = str(final_response)
            last = next((event for event in reversed(current.events)
                         if event.kind not in {"steering", "steering_notice"}), None)
            if last is not None and last.kind == "assistant":
                streamed = last.text
                if response == streamed:
                    pass
                elif response.startswith(streamed):
                    self.append_delta(
                        inspection_id,
                        "assistant",
                        response[len(streamed) :],
                    )
                else:
                    last.text = response
                    self._notify(inspection_id, InspectionUpdate("reset"))
            else:
                self.append(inspection_id, InspectionEvent("assistant", text=response))
        current.status = status
        self._notify(inspection_id, InspectionUpdate("status"))

    def get(self, inspection_id: str) -> LiveInspection | None:
        return self._items.get(inspection_id)

    def subscribe(self, inspection_id: str, listener: InspectionListener) -> None:
        self._listeners[inspection_id].add(listener)

    def unsubscribe(self, inspection_id: str, listener: InspectionListener) -> None:
        listeners = self._listeners.get(inspection_id)
        if listeners is None:
            return
        listeners.discard(listener)
        if not listeners:
            self._listeners.pop(inspection_id, None)

    def _notify(self, inspection_id: str, update: InspectionUpdate) -> None:
        for listener in tuple(self._listeners.get(inspection_id, ())):
            listener(inspection_id, update)
        if self._on_update is not None:
            self._on_update(inspection_id, update)
