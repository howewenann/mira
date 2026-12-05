"""Invocation metadata for LangGraph chat-model streams."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.stream import ProtocolEvent, StreamTransformer

from agent.execution.steering import SteeringRouter
from agent.planning.criteria import SUCCESS_CRITERIA_SOURCE


class MessageInvocationMetadata:
    """Record model-call metadata before message streams reach consumers."""

    def __init__(self, steering: SteeringRouter | None = None) -> None:
        self.steering = steering
        self._by_message: dict[tuple[str, str], tuple[dict[str, Any], tuple[str, ...]]] = {}

    def record(
        self, message_id: Any, metadata: Any, *, scope: str = "", model_output: bool = False,
    ) -> None:
        if message_id:
            key = scope, str(message_id)
            if key in self._by_message:
                return
            inbox = self.steering.inbox(scope) if self.steering is not None and model_output else None
            self._by_message[key] = dict(metadata or {}), inbox.unpresented() if inbox else ()

    def for_message(self, message: Any, scope: str = "") -> dict[str, Any]:
        message_id = getattr(message, "message_id", None) or getattr(message, "id", None)
        return self._by_message.get((scope, str(message_id or "")), ({}, ()))[0]

    def present_steering(self, message_id: str, scope: str) -> None:
        if self.steering is not None and (entry := self._by_message.get((scope, message_id))) is not None:
            if ids := entry[1]:
                self.steering.present(scope, ids)

    def is_summarization(self, message: Any, scope: str = "") -> bool:
        return self.for_message(message, scope).get("lc_source") == "summarization"

    def is_success_criteria(self, message: Any, scope: str = "") -> bool:
        """Return whether a message belongs to internal criteria generation."""
        return self.for_message(message, scope).get("lc_source") == SUCCESS_CRITERIA_SOURCE


class MessageInvocationMetadataTransformer(StreamTransformer):
    """Observe invocation metadata before LangGraph builds message streams."""

    before_builtins = True
    required_stream_modes = ("messages", "values")

    def __init__(self, scope: tuple[str, ...], registry: MessageInvocationMetadata) -> None:
        super().__init__(scope)
        self.registry = registry

    def init(self) -> dict[str, Any]:
        return {}

    def process(self, event: ProtocolEvent) -> bool:
        params = event["params"]
        if params["namespace"] != list(self.scope):
            return True

        # Values and messages arrive in graph order here. A middleware update
        # can be committed without appearing in the callback-based messages log.
        scope = "|".join(self.scope)
        if event["method"] == "values" and self.registry.steering is not None:
            inbox = self.registry.steering.inbox(scope)
            if inbox is not None and isinstance(values := params["data"], dict):
                inbox.acknowledge(values.get("messages", ()))
        elif event["method"] == "messages":
            payload, metadata = params["data"]
            if isinstance(payload, dict):
                if payload.get("event") == "message-start":
                    self.registry.record(
                        payload.get("message_id") or payload.get("id"), metadata, scope=scope,
                        model_output=payload.get("role") in {"ai", "assistant"},
                    )
            else:
                self.registry.record(
                    getattr(payload, "id", None), metadata, scope=scope,
                    model_output=isinstance(payload, AIMessage),
                )
        return True


__all__ = ["MessageInvocationMetadata", "MessageInvocationMetadataTransformer"]
