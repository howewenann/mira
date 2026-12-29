"""Viewport for live inspection transcripts and scoped steering."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Click
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Static

from mira.teams import TeammateInspection
from mira import MiraSession
from mira.api import (
    InspectionEvent,
    InspectionUpdate,
    LiveInspection,
)
from ui.textual.widgets.chat_log import ChatLog, DEFAULT_TOOL_OUTPUT_CHARS
from ui.textual.widgets.prompt_box import PromptBox
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.textual.widgets.teammate_inspection import LeadTranscript, TeammateInspector


class Inspector(Vertical):
    """Presentation of detached public inspection payloads."""

    can_focus = True

    class Closed(Message):
        """Request restoration of the normal chat viewport."""

    def __init__(
        self,
        inspection: Callable[[str], LiveInspection | None],
        *,
        steer: Callable[[str, str], str | None] | None = None,
        steering_cancel_action: Callable[[str, str], Callable[[], bool] | None] | None = None,
        tool_output_chars: int = DEFAULT_TOOL_OUTPUT_CHARS,
        embedded: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._inspection = inspection
        self._steer = steer
        self._steering_cancel_action = steering_cancel_action
        self.tool_output_chars = tool_output_chars
        self.embedded = embedded
        self.title = "Inspector"
        self.inspection_id = ""
        self._snapshot: LiveInspection | None = None
        self.workflow_task_id = ""
        self._steering_notices: dict[str, str] = {}
        self._prompt: PromptBox | None = None
        self.team_view = TeammateInspector(self)

    def compose(self) -> ComposeResult:
        if not self.embedded:
            with Horizontal(id="inspector-header"):
                yield Static("Inspector", id="inspector-title", markup=False)
                yield Button("x", id="inspector-close", compact=True)
        with Horizontal(id="teammate-inspector-header"):
            yield Static("", id="teammate-inspector-status", markup=False)
        yield ChatLog(
            tool_output_chars=self.tool_output_chars,
            id="inspector-log",
            classes="inspection-transcript",
        )
        yield LeadTranscript(self.tool_output_chars)

    @property
    def focus_target(self) -> Widget:
        panel = self.team_view.current_panel
        if panel is not None and panel.active and panel.display:
            return panel.focus_target
        prompt = self._prompt
        return prompt if prompt is not None and not prompt.disabled else self.transcript

    @on(PromptPanel.Changed)
    def panel_changed(self, event: PromptPanel.Changed) -> None:
        if event.panel is not self.team_view.current_panel:
            return
        focused_here = self.has_focus_within or self.screen.focused is None
        self.refresh_teammate()
        if focused_here and self.is_on_screen:
            self.focus_target.focus()

    @property
    def transcript(self) -> ChatLog:
        return self.query_one("#lead-log" if self.team_view.lead else "#inspector-log", ChatLog)

    def recovery_hint(self, name: str, recovery: str, busy: bool) -> None:
        if busy:
            text = f"{name} is busy. Stop the current turn before recovery."
        elif recovery == "abandon":
            text = "This execution cannot continue. Use /recover to abandon it."
        else:
            text = f"{name} has no unfinished execution to recover."
        log = self.transcript
        if log.children and log.children[-1].has_class("recovery-hint"):
            log.children[-1].update(text)
        else:
            log.system_message(text, kind="info", transient=True).add_class("recovery-hint")

    def _set_prompt(self, steerable: bool, *, clear: bool = False, recovery: str = "none",
                    conversational: bool = False, pending: bool = False) -> None:
        available = conversational or steerable or recovery != "none"
        prompt = self._prompt
        if prompt is None:
            if not available:
                return
            prompt = self._prompt = PromptBox(id="inspector-steer", local_files=False)
            self.mount(prompt)
        if clear or not available:
            prompt.value = ""
        prompt.inspection_id = self.inspection_id if available else ""
        prompt.set_running(steerable and recovery == "none")
        if recovery != "none":
            prompt.placeholder = "Enter /recover" if recovery == "abandon" else "Enter /continue or /recover"
        prompt.display = available
        panel = self.team_view.current_panel
        prompt.disabled = not available or pending or bool(panel and panel.active)

    def refresh_steering(self) -> None:
        if self.team_view.lead or self.teammate is not None:
            self.refresh_teammate()
            return
        if self.inspection_id:
            snapshot = self._inspection(self.inspection_id)
            self._set_prompt(bool(self._steer and snapshot and snapshot.steerable))

    @on(PromptBox.Submitted, "#inspector-steer")
    def submit_steering(self, event: PromptBox.Submitted) -> None:
        event.stop()
        if event.prompt.disabled:
            return
        if self.team_view.lead or self.teammate is not None:
            self.team_view.submit(event)
            return
        if (self._steer is not None and self.inspection_id
                and event.inspection_id == self.inspection_id and event.value.strip()):
            if self._steer(self.inspection_id, event.value):
                event.prompt.value = ""

    def open(self, inspection_id: str) -> bool:
        """Replay a detached selection; typed events provide subsequent updates."""
        inspection = self._inspection(inspection_id)
        if inspection is None:
            return False
        self.team_view.detach()
        changed_target = self.inspection_id != inspection.id
        self._snapshot = inspection
        self.workflow_task_id = ""
        self.inspection_id = inspection.id
        self._update_header(inspection)
        self._replay()
        self._set_prompt(bool(self._steer and inspection.steerable), clear=changed_target)
        return True

    @property
    def teammate(self) -> TeammateInspection | None:
        return self.team_view.selection

    def open_teammate(self, owner: MiraSession, member_id: str) -> bool:
        return self.team_view.open(owner, member_id)

    def teammate_event(self, owner_id: str, member_id: str, event) -> None:
        self.team_view.emit(owner_id, member_id, event)

    def refresh_teammate(self) -> None:
        self.team_view.refresh()

    def confirm_teammate_stop(self) -> None:
        self.team_view.confirm_stop()

    def open_workflow_state(
        self,
        name: str,
        final_state: Any,
        snapshot: dict[str, str] | None = None,
    ) -> None:
        """Show one retained Workflow final state value bubble."""
        self.team_view.detach()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""
        self._set_prompt(False)
        self._set_title(
            f"Inspector · workflow · {name} · Final state"
        )
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        log.workflow_value("Final state", final_state, frozen=snapshot)

    def open_workflow_node(self, view: Any) -> None:
        """Render Input, agent summaries, and the available terminal boundary."""
        self.team_view.detach()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = str(view.task_id)
        self._set_prompt(False)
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
        self.team_view.detach()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""
        self._set_prompt(False)

    def on_click(self, event: Click) -> None:
        """Give Escape ownership to the Inspector after a non-button click."""
        widget = event.widget
        if (widget is not None and not isinstance(widget, Button)
                and self._prompt not in (widget, *widget.ancestors)
                and not any(isinstance(parent, PromptPanel) for parent in (widget, *widget.ancestors))):
            self.transcript.focus()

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
            self.refresh_steering()
        elif update.operation == "steering":
            self.refresh_steering()
        elif update.operation == "tool_call_updated" and update.event is not None:
            event = update.event
            self.query_one(ChatLog).tool_call_updated(event.name, event.args, call_id=event.call_id)
        elif update.event is not None:
            self._render_event(update.event)
        if update.operation == "status":
            inspection = self._inspection(self.inspection_id)
            if inspection is not None:
                self._snapshot = inspection
                self._settle(inspection.status)
                self._set_prompt(bool(self._steer and inspection.steerable))

    def _replay(self) -> None:
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        self._steering_notices.clear()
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
        if ((self.teammate is not None and self.teammate.status == "running")
                or (self.inspection_id and self._snapshot is not None and self._snapshot.status in {"RUNNING", "WAITING"})):
            log = self.query_one("#inspector-log", ChatLog)
            log.tick_tools()
            log.tick_compaction()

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
        elif event.kind == "steering":
            cancel = (self._steering_cancel_action(event.message_id, self.inspection_id)
                      if event.steering_status == "pending" and self._steering_cancel_action is not None else None)
            log.steering_message(event.message_id, event.text, event.steering_status, cancel=cancel)
        elif event.kind == "steering_notice":
            self._steering_notices[event.message_id] = event.text
        elif event.kind == "steering_boundary":
            notices = tuple(self._steering_notices[key] for key in event.message_ids if key in self._steering_notices)
            if event.message_ids:
                log.steering_boundary(event.message_ids[0], notices)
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
