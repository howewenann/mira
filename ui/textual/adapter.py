"""Textual consumer of the supported MIRA API."""

from typing import Any

from contextlib import suppress

from textual.css.query import NoMatches

from mira.api import FrontendEvent, FrontendRequest, MessageEvent, RuntimeEvent, ToolEvent
from ui.shared.adapter import RendererAdapter
from ui.textual.widgets.chat_log import ChatLog


class TextualFrontend(RendererAdapter):
    """Connect typed Core events and requests to the Textual application."""

    def emit(self, event: FrontendEvent) -> None:
        if isinstance(event, RuntimeEvent) and event.kind == "inspection":
            self.renderer.inspection_updated(event)
            return
        if isinstance(event, RuntimeEvent) and event.kind == "steering_handoff":
            with suppress(NoMatches):
                self.renderer.steering_handoff(event)
            return
        if isinstance(event, RuntimeEvent) and event.kind == "configuration":
            if self.renderer.application is not None:
                self.renderer._refresh_runtime_view()
            return
        super().emit(event)

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Apply presentation and its provenance together in one projection."""
        event = kwargs.get("frontend_event")
        if (isinstance(event, FrontendEvent) and event.turn_id and self.renderer.is_mounted
                and (not event.session_id or event.session_id == str(self.renderer.session.get("id") or ""))):
            with suppress(NoMatches):
                chat = self.renderer.query_one(ChatLog)
                if isinstance(event, RuntimeEvent):
                    if event.kind == "session" and event.state == "turn_started":
                        chat.begin_turn(event.turn_id)
                elif isinstance(event, MessageEvent) and event.phase == "steering" and event.steering_status != "pending":
                    # A delivery update belongs to its existing receipt, even after cancellation.
                    pass
                elif chat._activity_turn is None or chat._activity_turn.turn_id != event.turn_id:
                    chat.begin_turn(event.turn_id)
        result = super()._call(method, *args, **kwargs)
        if isinstance(event, (MessageEvent, ToolEvent)) and self.renderer.is_mounted:
            with suppress(NoMatches):
                self.renderer.query_one(ChatLog).retain_frontend_event(event)
        return result

    async def request(self, request: FrontendRequest) -> Any:
        """Give every Core request the app's serialized foreground ownership."""
        parent_request = super().request
        async def interact() -> Any:
            chat = self.renderer.query_one(ChatLog)
            chat.activity_waiting(True)
            try:
                return await parent_request(request)
            finally:
                chat.activity_waiting(False)

        return await self.renderer.foreground_interrupt(interact)


__all__ = ["TextualFrontend"]
