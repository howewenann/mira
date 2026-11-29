"""Read-only viewport for process-local live inspection transcripts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Click
from textual.message import Message
from textual.widgets import Button, Static

from mira.api import (
    InspectionEvent,
    InspectionUpdate,
    LiveInspection,
)
from ui.textual.widgets.chat_log import ChatLog, DEFAULT_TOOL_OUTPUT_CHARS


class Inspector(Vertical):
    """Presentation of detached public inspection payloads."""

    can_focus = True

    class Closed(Message):
        """Request restoration of the normal chat viewport."""

    def __init__(
        self,
        inspection: Callable[[str], LiveInspection | None],
        *,
        tool_output_chars: int = DEFAULT_TOOL_OUTPUT_CHARS,
        embedded: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._inspection = inspection
        self.tool_output_chars = tool_output_chars
        self.embedded = embedded
        self.title = "Inspector"
        self.inspection_id = ""
        self._snapshot: LiveInspection | None = None
        self.workflow_task_id = ""

    def compose(self) -> ComposeResult:
        if not self.embedded:
            with Horizontal(id="inspector-header"):
                yield Static("Inspector", id="inspector-title", markup=False)
                yield Button("x", id="inspector-close", compact=True)
        yield ChatLog(
            tool_output_chars=self.tool_output_chars,
            id="inspector-log",
            classes="inspection-transcript",
        )

    def open(self, inspection_id: str) -> bool:
        """Replay a detached selection; typed events provide subsequent updates."""
        inspection = self._inspection(inspection_id)
        if inspection is None:
            return False
        self._snapshot = inspection
        self.workflow_task_id = ""
        self.inspection_id = inspection.id
        self._update_header(inspection)
        self._replay()
        return True

    def open_workflow_state(
        self,
        name: str,
        final_state: Any,
        snapshot: dict[str, str] | None = None,
    ) -> None:
        """Show one retained Workflow final state value bubble."""
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""
        self._set_title(
            f"Inspector · workflow · {name} · Final state"
        )
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        log.workflow_value("Final state", final_state, frozen=snapshot)

    def open_workflow_node(self, view: Any) -> None:
        """Render Input, agent summaries, and the available terminal boundary."""
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = str(view.task_id)
        self._set_title(
            f"Inspector · workflow · {view.name}"
        )
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        log.workflow_value(
            "Input state",
            view.input_state,
            frozen=view.input_snapshot,
        )
        for agent in view.agents:
            log.workflow_agent_summary(agent)
        if view.result_available:
            log.workflow_value(
                "Result",
                view.result,
                frozen=view.result_snapshot,
            )
        elif view.status == "ERROR" and view.error:
            log.system_message(view.error, kind="error")

    def stop_inspection(self) -> None:
        """Stop displaying updates without changing captured state."""
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""

    def on_click(self, event: Click) -> None:
        """Give Escape ownership to the Inspector after a non-button click."""
        if not isinstance(event.widget, Button):
            self.query_one("#inspector-log", ChatLog).focus()

    @on(Button.Pressed, "#inspector-close")
    def close_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.post_message(self.Closed())

    def update_inspection(
        self,
        inspection_id: str,
        update: InspectionUpdate,
    ) -> None:
        if inspection_id != self.inspection_id:
            return
        if update.operation == "reset":
            inspection = self._inspection(inspection_id)
            if inspection is not None:
                self._snapshot = inspection
                self._update_header(inspection)
            self._replay()
        elif update.event is not None:
            self._render_event(update.event)
        if update.operation == "status":
            inspection = self._inspection(self.inspection_id)
            if inspection is not None:
                self._snapshot = inspection
                self._settle(inspection.status)

    def _replay(self) -> None:
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        inspection = self._snapshot or self._inspection(self.inspection_id)
        if inspection is None:
            return
        log._restoring = True
        for event in inspection.events:
            self._render_event(event)
        log._restoring = False
        self._settle(inspection.status)

    def _settle(self, status: str) -> None:
        log = self.query_one("#inspector-log", ChatLog)
        turn = log._activity_turn
        if turn is None:
            return
        if status in {"RUNNING", "WAITING"}:
            if status == "RUNNING" and turn.started_at is None:
                log.begin_turn(turn.turn_id)
            log.activity_waiting(status == "WAITING")
        else:
            log.finish_main()
            turn.finish({"ERROR": "failed", "FAILED": "failed", "CANCELLED": "cancelled"}.get(status, "completed"))

    def tick(self) -> None:
        """Use the same live clocks while observing another execution context."""
        if self.inspection_id and self._snapshot is not None and self._snapshot.status in {"RUNNING", "WAITING"}:
            self.query_one("#inspector-log", ChatLog).tick_tools()

    def _render_event(self, event: InspectionEvent) -> None:
        log = self.query_one("#inspector-log", ChatLog)
        if event.kind == "user":
            if log._activity_turn is not None:
                log._activity_turn.finish()
            log.user_message(event.text)
            # Inspection payloads have child identity and user boundaries, not
            # parent turn IDs. This key is local viewport state, never persisted.
            log.begin_turn(f"inspection:{self.inspection_id}:{len(log._turns)}", historical=log._restoring)
        elif event.kind == "reasoning":
            log.reasoning_delta(event.text)
        elif event.kind == "assistant":
            log.text_delta(event.text)
        elif event.kind == "tool_call":
            log.tool_call(event.name or "tool", event.args, call_id=event.call_id, start_timing=not log._restoring)
        elif event.kind == "tool_result":
            log.tool_result(event.name or "tool", event.text, call_id=event.call_id)
        elif event.kind == "tool_error":
            log.tool_error(event.name or "tool", event.text, call_id=event.call_id)
        elif event.kind == "error":
            log.system_message(event.text, kind="error")

    def _update_header(self, inspection: LiveInspection) -> None:
        self._set_title(
            f"Inspector · {inspection.inspection_type} · {inspection.title}"
        )

    def _set_title(self, title: str) -> None:
        self.title = title
        if not self.embedded:
            self.query_one("#inspector-title", Static).update(title)

__all__ = ["Inspector"]
