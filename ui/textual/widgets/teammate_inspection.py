"""Adapt a private MIRA session to the Inspector's existing widgets."""

from __future__ import annotations

from typing import Any

from mira.api import MessageEvent, RuntimeEvent, ToolEvent
from ui.shared.adapter import RendererAdapter
from ui.textual.prompt_interactions import PromptInteractions
from ui.textual.widgets.chat_log import ChatLog
from ui.textual.widgets.prompt_panel import PromptPanel


class TeammateTranscript(RendererAdapter):
    def __init__(self, log: ChatLog, cancel_steering) -> None:
        super().__init__(log)
        self.cancel_steering = cancel_steering

    def emit(self, event) -> None:
        log = self.renderer
        if isinstance(event, RuntimeEvent):
            if event.kind == "session" and event.state == "turn_started":
                log.begin_turn(event.turn_id)
            elif event.kind == "session" and event.state == "ready":
                log.finish_turn()
            elif event.kind == "steering_handoff" and not event.detail["inspection_id"]:
                log.steering_handoff(event.detail["message_ids"])
            else:
                super().emit(event)
            return
        if event.turn_id and (log._activity_turn is None or log._activity_turn.turn_id != event.turn_id):
            if not (isinstance(event, MessageEvent) and event.phase == "steering"
                    and event.steering_status != "pending"):
                log.begin_turn(event.turn_id)
        if isinstance(event, MessageEvent):
            if event.phase == "steering":
                cancel = self.cancel_steering(event.message_id) if event.steering_status == "pending" else None
                log.steering_message(event.message_id, event.text, event.steering_status,
                                     created_at=event.created_at, cancel=cancel)
                return
            if event.phase == "steering_boundary":
                log.steering_boundary(event.message_id, tuple(event.metadata["notices"]))
                return
            if event.phase == "user":
                log.timestamped_user_message(event.text, planning=event.mode == "planning",
                                             created_at=event.created_at, frontend_event=event)
                return
        super().emit(event)
        if isinstance(event, (MessageEvent, ToolEvent)):
            log.retain_frontend_event(event)

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        event = kwargs.get("frontend_event")
        if isinstance(event, ToolEvent) and "call_id" in kwargs:
            kwargs["call_id"] = self.renderer.transcript_call_id(event.turn_id, event.tool_call_id)
            if method == "tool_call":
                kwargs["origin_event_id"] = event.event_id
        if method == "stop_active_tools":
            method = "stop_live_tools"
        elif method == "model_stream_finished":
            method = "finish_stream_phase"
        return super()._call(method, *args, **kwargs)


class TeammatePrompts(PromptInteractions):
    """Present a single scoped request without claiming Main's composer."""

    ask_approvals = PromptInteractions._ask_approvals
    ask_user = PromptInteractions._ask_user
    answer_mcp_elicitation = PromptInteractions._answer_mcp_elicitation

    def __init__(self, panel: PromptPanel, log: ChatLog, transcript: dict) -> None:
        self.panel = panel
        self.log = log
        self.transcript = transcript

    def waiting_finished(self) -> None:
        self.log.hide_waiting()

    def system_message(self, text: str, *, kind: str) -> None:
        self.log.system_message(text, kind=kind)

    async def _prompt_choice(self, title, message, choices, *, vertical=False, allow_steering=False):
        return await self.panel.choose(title, message, choices, vertical=vertical)

    async def _prompt_text(self, title, message):
        return await self.panel.ask_text(title, message)

    async def _prompt_json(self, title, text):
        return await self.panel.edit_json(title, text)

    async def _prompt_mcp_form(self, message, schema):
        return await self.panel.ask_mcp_form("MCP Input", message, schema)

    async def show_plan(self, interrupt):
        return await self._show_artifact("plan")

    async def show_goal(self, interrupt):
        return await self._show_artifact("goal")

    async def _show_artifact(self, kind: str) -> str:
        artifact = self.transcript.get(f"current_{kind}")
        if artifact is None:
            message = f"No current {kind.title()}."
            self.log.system_message(message)
            return message
        getattr(self.log, f"present_{kind}")(artifact, active=False, status=artifact["status"])
        return f"Current {kind.title()} rendered."

    async def review_artifact(self, kind, interrupt, artifact):
        getattr(self.log, f"present_{kind}")(artifact, active=False, status="proposed")
        choices = [("i", "Implement"), ("c", "Close"), ("r", "Revise"), ("x", "Clear")]
        while True:
            answer = await self.panel.choose(f"Review {kind.title()}", "", choices)
            if answer is not None:
                return {"action": {"i": "implement", "c": "close", "r": "revise", "x": "clear"}[answer]}
