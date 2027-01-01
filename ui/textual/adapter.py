"""Textual consumer of the supported MIRA API."""

from typing import Any

from contextlib import suppress

from textual.css.query import NoMatches

from mira.api import FrontendEvent, FrontendRequest, MessageEvent, RuntimeEvent, ToolEvent
from ui.shared.adapter import RendererAdapter
from ui.textual.widgets.inspector import Inspector


class TextualFrontend(RendererAdapter):
    """Connect typed Core events and requests to the Textual application."""

    teammate_interactions = True

    def emit_teammate(self, owner_id: str, member_id: str, event: FrontendEvent) -> None:
        with self.renderer._context(), suppress(NoMatches):
            self.renderer.team_ui.teammate_event(owner_id, member_id, event)

    def emit(self, event: FrontendEvent) -> None:
        # Native team executions intentionally start with an empty context.
        # Widgets mounted by their events still need Textual's app context.
        with self.renderer._context():
            self._emit_in_app(event)

    def _emit_in_app(self, event: FrontendEvent) -> None:
        self.renderer.team_ui.observe_background(event)
        current_session = getattr(self.renderer, "core_session", None)
        if event.session_id and current_session is not None and event.session_id != current_session.id:
            return
        if isinstance(event, RuntimeEvent) and event.kind == "team_view":
            with suppress(NoMatches):
                self.renderer.team_ui.team_changed(event)
            return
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
                chat = self.renderer.team_ui.execution_log
                # Team Inspectors can span independent turns with reused provider IDs.
                for key in ("call_id", "eval_id"):
                    if kwargs.get(key):
                        kwargs[key] = chat.transcript_call_id(event.turn_id, kwargs[key])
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
                team = self.renderer.team_ui
                log = team.conversation_log if isinstance(event, MessageEvent) and event.phase == "content" else team.execution_log
                log.retain_frontend_event(event)
        return result

    async def request(self, request: FrontendRequest) -> Any:
        """Give every Core request the app's serialized foreground ownership."""
        parent_request = super().request
        owner = getattr(request, "session_id", "")
        hidden = object()

        def visible() -> bool:
            current = self.renderer.core_session
            return not owner or (not self.renderer._loading_session and (current is None or current.id == owner))

        async def interact() -> Any:
            if not visible():
                return hidden
            chat = self.renderer.team_ui.execution_log
            session = self.renderer.core_session
            chat.activity_waiting(True)
            if session is not None and session.team_enabled:
                self.renderer.team_ui.refresh()
            try:
                return await self.renderer.team_ui.interact(request, parent_request)
            finally:
                chat.activity_waiting(False)
                if session is self.renderer.core_session and session is not None and session.team_enabled:
                    self.renderer.team_ui.refresh()
                    self.renderer.query_one(Inspector).refresh_teammate()

        with self.renderer._context():
            while True:
                if not visible():
                    current = self.renderer.core_session
                    if current is not None and current.id != owner:
                        application = self.renderer.application
                        background = application.active_team_session(owner) if application is not None else None
                        if background is None or not background.team_background_turn:
                            raise RuntimeError("Open the owning conversation to answer its pending request.")
                    await self.renderer._session_selected.wait()
                    continue
                result = await self.renderer.foreground_interrupt(interact)
                if result is not hidden:
                    return result


__all__ = ["TextualFrontend"]
