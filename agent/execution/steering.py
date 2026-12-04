"""In-memory steering for one native graph execution, including its resumes."""

from __future__ import annotations

from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage


STEERING_ID_PREFIX = "mira-steer-"
SteeringStatus = Literal["pending", "incorporated", "undelivered", "unconfirmed"]


@dataclass
class SteeringInbox:
    """Hold messages in receipt order until native state confirms their IDs."""

    on_status: Callable[[HumanMessage, SteeringStatus], None]
    _pending: dict[str, HumanMessage] = field(default_factory=dict, init=False)
    _closed: bool = field(default=False, init=False)

    @property
    def waiting(self) -> bool:
        return bool(self._pending)

    def submit(self, text: str) -> str | None:
        if self._closed or not (text := text.strip()):
            return None
        message_id = f"{STEERING_ID_PREFIX}{uuid4().hex}"
        message = HumanMessage(content=text, id=message_id)
        self._pending[message_id] = message
        self.on_status(message, "pending")
        return message_id

    def pending(self, messages: Sequence[BaseMessage]) -> list[HumanMessage]:
        if not self._pending:
            return []
        present = {message.id for message in messages}
        return [message for key, message in self._pending.items() if key not in present]

    def acknowledge(self, messages: Sequence[BaseMessage]) -> None:
        if not self._pending:
            return
        present = {message.id for message in messages if isinstance(message, HumanMessage)}
        for key in tuple(self._pending):
            if key in present:
                self.on_status(self._pending[key], "incorporated")
                del self._pending[key]

    async def observe(self, values: AsyncIterable[dict[str, Any]]) -> None:
        """Acknowledge IDs after LangGraph applies the middleware update."""
        async for state in values:
            self.acknowledge(state.get("messages", ()))

    def close(self, *, confirmed: bool = True) -> None:
        self._closed = True
        status: SteeringStatus = "undelivered" if confirmed else "unconfirmed"
        for message in self._pending.values():
            self.on_status(message, status)
        self._pending.clear()


@dataclass
class SteeringRouter:
    """Map exact graph execution namespaces to explicitly opened inboxes.

    The root namespace is empty. A native child has a namespace containing
    its calling task's identity, including when sibling agents share a name.
    Each invocation gets a fresh router, so namespace reuse across turns is safe.
    """

    _inboxes: dict[str, SteeringInbox] = field(default_factory=dict, init=False)

    def open(
        self, namespace: str, on_status: Callable[[HumanMessage, SteeringStatus], None],
    ) -> SteeringInbox:
        if namespace in self._inboxes:
            raise ValueError(f"Steering inbox already exists for {namespace!r}")
        inbox = SteeringInbox(on_status)
        self._inboxes[namespace] = inbox
        return inbox

    def inbox(self, namespace: str = "") -> SteeringInbox | None:
        return self._inboxes.get(namespace)
