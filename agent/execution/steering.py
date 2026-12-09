"""In-memory steering for one native graph execution, including its resumes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage


STEERING_ID_PREFIX = "mira-steer-"
TEAM_MAIL_ID_PREFIX = f"{STEERING_ID_PREFIX}team-"
STEERING_NOTICE = "mira_steering_notice"
STEERING_NAMESPACE = "mira_steering_namespace"
SteeringStatus = Literal["pending", "incorporated", "undelivered", "cancelled", "unconfirmed"]


@dataclass
class SteeringInbox:
    """Hold messages in receipt order until native state confirms their IDs."""

    on_status: Callable[[HumanMessage, SteeringStatus], None]
    _pending: dict[str, HumanMessage] = field(default_factory=dict, init=False)
    _incorporated: dict[str, HumanMessage] = field(default_factory=dict, init=False)
    _presented: set[str] = field(default_factory=set, init=False)
    _handed_off: set[str] = field(default_factory=set, init=False)
    _closed: bool = field(default=False, init=False)
    namespace: str = field(default="", kw_only=True)
    on_handoff: Callable[[tuple[str, ...]], None] | None = field(default=None, kw_only=True, repr=False)

    @property
    def active(self) -> bool:
        return not self._closed

    @property
    def waiting(self) -> bool:
        return bool(self._pending)

    def submit(self, text: str) -> str | None:
        if not text.strip():
            return None
        message_id = f"{STEERING_ID_PREFIX}{uuid4().hex}"
        return self.enqueue(HumanMessage(
            content=text, id=message_id, additional_kwargs={STEERING_NAMESPACE: self.namespace},
        ))

    def enqueue(self, message: HumanMessage) -> str | None:
        message_id = str(message.id)
        if (self._closed or message_id in self._pending or message_id in self._incorporated
                or message_id in self._presented):
            return None
        self._pending[message_id] = message
        self.on_status(message, "pending")
        return message_id

    def pending(self, messages: Sequence[BaseMessage]) -> list[HumanMessage]:
        if not self._pending:
            return []
        present = {message.id for message in messages}
        return [message for key, message in self._pending.items() if key not in present]

    def can_cancel(self, message_id: str) -> bool:
        message = self._pending.get(message_id)
        return (self.active and message is not None and message_id not in self._handed_off
                and not message_id.startswith(TEAM_MAIL_ID_PREFIX)
                and STEERING_NOTICE not in message.additional_kwargs)

    def cancel(self, message_id: str) -> bool:
        # Like submission and before_model, this runs synchronously on the turn's event loop.
        if not self.can_cancel(message_id):
            return False
        self.on_status(self._pending.pop(message_id), "cancelled")
        return True

    def mark_handed_off(self, messages: Sequence[HumanMessage]) -> None:
        message_ids = tuple(str(message.id) for message in messages if self.can_cancel(str(message.id)))
        self._handed_off.update(message_ids)
        if message_ids and self.on_handoff is not None:
            self.on_handoff(message_ids)

    def acknowledge(self, messages: Sequence[BaseMessage]) -> None:
        if not self._pending:
            return
        present = {message.id for message in messages if isinstance(message, HumanMessage)}
        for key in tuple(self._pending):
            if key in present:
                message = self._pending.pop(key)
                self._incorporated[key] = message
                self.on_status(message, "incorporated")

    def presentation(self, ids: Sequence[str]) -> list[HumanMessage]:
        """Publish once, at the corresponding point in the ordered output stream."""
        messages = []
        for key in ids:
            if key not in self._presented and key in self._incorporated:
                messages.append(self._incorporated[key])
                self._presented.add(key)
        return messages

    def restore_presentation(self, ids: Sequence[str]) -> None:
        self._presented.update(ids)

    def unpresented(self) -> tuple[str, ...]:
        return tuple(key for key in self._incorporated if key not in self._presented)

    def direct_instructions(self, messages: Sequence[BaseMessage]) -> list[HumanMessage]:
        """Retain confirmed input through compaction and recover it from native state."""
        self.recover(messages)
        return [message for message in self._incorporated.values() if STEERING_NOTICE not in message.additional_kwargs]

    def recover(self, messages: Sequence[BaseMessage]) -> None:
        self.acknowledge(messages)
        for message in messages:
            if (isinstance(message, HumanMessage) and message.id
                    and message.additional_kwargs.get(STEERING_NAMESPACE) == self.namespace):
                self._incorporated.setdefault(message.id, message)

    def close(
        self, *, messages: Sequence[BaseMessage] = (), confirmed: bool = True, cancelled: bool = False,
    ) -> None:
        self._closed = True
        self.acknowledge(messages)
        status: SteeringStatus = (
            "unconfirmed" if not confirmed else ("cancelled" if cancelled else "undelivered")
        )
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

    on_child_status: Callable[[str, HumanMessage, SteeringStatus], None] | None = field(default=None, repr=False)
    on_child_active: Callable[[str], None] | None = field(default=None, repr=False)
    on_boundary: Callable[[str, list[HumanMessage]], None] | None = field(default=None, repr=False)
    on_handoff: Callable[[str, tuple[str, ...]], None] | None = field(default=None, repr=False)
    suppressed_team_inputs: frozenset[str] = field(default_factory=frozenset, init=False, repr=False)
    _inboxes: dict[str, SteeringInbox] = field(default_factory=dict, init=False)
    _closing: bool = field(default=False, init=False)

    def open(
        self, namespace: str, on_status: Callable[[HumanMessage, SteeringStatus], None],
    ) -> SteeringInbox:
        if namespace in self._inboxes:
            raise ValueError(f"Steering inbox already exists for {namespace!r}")
        inbox = SteeringInbox(
            on_status, namespace=namespace,
            on_handoff=partial(self.on_handoff, namespace) if self.on_handoff is not None else None,
        )
        self._inboxes[namespace] = inbox
        return inbox

    def inbox(self, namespace: str = "") -> SteeringInbox | None:
        return self._inboxes.get(namespace)

    def child(self, namespace: str) -> SteeringInbox | None:
        inbox = self.inbox(namespace)
        if inbox is None and namespace and self.on_child_status is not None and not self._closing:
            inbox = self.open(namespace, lambda message, status: self.on_child_status(namespace, message, status))
            if self.on_child_active is not None:
                self.on_child_active(namespace)
        return inbox

    def complete_child(self, namespace: str, name: str, messages: Sequence[BaseMessage]) -> None:
        inbox = self.inbox(namespace)
        if not namespace or inbox is None or not inbox.active or self.on_child_status is None or self._closing:
            return
        inbox.close(messages=messages)
        instructions = inbox.direct_instructions(messages)
        if self.on_child_active is not None:
            self.on_child_active(namespace)
        if not instructions:
            return
        prefix, _, tail = namespace.rpartition("|")
        parent = prefix.rpartition("|")[0] if tail.isdigit() else prefix
        while parent and parent not in self._inboxes:
            parent = parent.rpartition("|")[0]
        target = self.inbox(parent)
        if target is None:
            return
        identity = sha256(namespace.encode()).hexdigest()[:16]
        body = "\n\n".join(str(message.content) for message in instructions)
        label = "Steering instruction" if len(instructions) == 1 else "Steering instructions"
        target.enqueue(HumanMessage(
            id=f"{STEERING_ID_PREFIX}notice-{identity}",
            content=(
                f'The user steered subagent "{name}" ({identity}) during execution.\n\n'
                f"{label}:\n{body}\n\n"
                "This instruction has already been incorporated and applies only to that subagent execution. "
                "Use its returned result and continue your task. Do not redelegate solely because of this notification."
            ),
            additional_kwargs={STEERING_NOTICE: {"namespace": namespace, "name": name}},
        ))

    def present(self, namespace: str, ids: Sequence[str]) -> None:
        inbox = self.inbox(namespace)
        if inbox is not None and self.on_boundary is not None and (messages := inbox.presentation(ids)):
            self.on_boundary(namespace, messages)

    def scopes(self) -> tuple[str, ...]:
        return tuple(self._inboxes)

    def begin_close(self) -> None:
        self._closing = True
