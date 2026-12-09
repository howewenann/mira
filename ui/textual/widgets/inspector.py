"""Viewport for live inspection transcripts and scoped steering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any
from uuid import uuid4

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Click
from textual.message import Message
from textual.widgets import Button, Static
from textual.worker import Worker

from core.application.teams import TeammateInspection, TeammateRequest
from core.execution.recovery import interrupted_tool_warning
from mira import MiraSession
from mira.api import (
    InspectionEvent,
    InspectionUpdate,
    LiveInspection,
)
from ui.textual.widgets.chat_log import ChatLog, DEFAULT_TOOL_OUTPUT_CHARS
from ui.textual.widgets.prompt_box import PromptBox
from ui.shared.adapter import RendererAdapter
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.textual.widgets.teammate_inspection import TeammatePrompts, TeammateTranscript


class TeammateAction(Button):
    def __init__(self, label: str, view: TeammateInspection, *, action: str) -> None:
        super().__init__(label, compact=True, classes="teammate-action")
        self.view = view
        self.teammate_operation = action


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
        self.teammate: TeammateInspection | None = None
        self._owner: MiraSession | None = None
        self._teammate_log: TeammateTranscript | None = None
        self._teammate_panel: PromptPanel | None = None
        self._teammate_worker: Worker | None = None
        self._teammate_action_key: tuple | None = None
        self._teammate_action: TeammateAction | None = None
        self._teammate_recover: TeammateAction | None = None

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

    @property
    def focus_target(self) -> PromptBox | ChatLog:
        prompt = self._prompt
        return prompt if prompt is not None and not prompt.disabled else self.query_one(ChatLog)

    def _set_steering(self, available: bool, *, clear: bool = False) -> None:
        prompt = self._prompt
        if prompt is None:
            if not available:
                return
            prompt = self._prompt = PromptBox(id="inspector-steer", local_files=False)
            self.mount(prompt)
        if clear or not available:
            prompt.value = ""
        prompt.inspection_id = self.inspection_id if available else ""
        prompt.set_running(available)
        prompt.display = available
        prompt.disabled = not available

    def refresh_steering(self) -> None:
        if self.teammate is not None:
            self.refresh_teammate()
            return
        if self.inspection_id:
            snapshot = self._inspection(self.inspection_id)
            self._set_steering(bool(self._steer and snapshot and snapshot.steerable))

    @on(PromptBox.Submitted, "#inspector-steer")
    def submit_steering(self, event: PromptBox.Submitted) -> None:
        event.stop()
        view = self.teammate
        if view is not None:
            if (event.inspection_id == self.inspection_id and event.value.strip()
                    and self._owner.steer_teammate(view.member_id, view.run_id, event.value)):
                event.prompt.value = ""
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
        self._detach_teammate()
        changed_target = self.inspection_id != inspection.id
        self._snapshot = inspection
        self.workflow_task_id = ""
        self.inspection_id = inspection.id
        self._update_header(inspection)
        self._replay()
        self._set_steering(bool(self._steer and inspection.steerable), clear=changed_target)
        return True

    def open_teammate(self, owner: MiraSession, member_id: str) -> bool:
        """Seed the private viewport from the ordinary session transcript."""
        if self._owner is owner and self.teammate and self.teammate.member_id == member_id:
            return True
        view = owner.teammate_inspection(member_id)
        if view is None:
            return False
        self.stop_inspection()
        self._owner = owner
        self._set_title(f"Inspector · teammate · {view.name}")
        log = self.query_one(ChatLog)
        log.clear_log()
        log.private_teammate = True

        def cancel(message_id: str):
            return owner.teammate_steering_cancel_action(member_id, message_id)

        self._teammate_log = TeammateTranscript(log, cancel)
        log.restore_session(view.transcript, live_turn_id=(view.turn_id or "") if view.stoppable else "",
                            stream_event_id=view.stream_event_id, cancel_steering=cancel)
        for draft in view.drafts:
            self._teammate_log.emit(draft)
        self._update_teammate(view)
        return True

    def teammate_event(self, owner_id: str, member_id: str, event) -> None:
        view = self.teammate
        if view is None or (owner_id, member_id, event.session_id) != (view.main_id, view.member_id, view.session_id):
            return
        if event.turn_id != view.turn_id:
            self.refresh_teammate()
            if self.teammate is None or event.turn_id != self.teammate.turn_id:
                return
        self._teammate_log.emit(event)

    def refresh_teammate(self) -> None:
        view = self.teammate
        if view is not None:
            current = self._owner.teammate_inspection(view.member_id, include_transcript=False)
            if current is None:
                self.post_message(self.Closed())
            else:
                self._update_teammate(current)

    def _update_teammate(self, view: TeammateInspection) -> None:
        previous = self.teammate
        self.teammate = replace(view, transcript={}, drafts=())
        self.inspection_id = f"teammate:{view.main_id}:{view.member_id}:{view.run_id}"
        self._set_steering(view.steerable, clear=previous is None or previous.run_id != view.run_id)
        status = {"waiting": "Waiting for input", "error": "Failed"}.get(view.status, view.status.title())
        recovery = ""
        if view.recovery == "incomplete":
            recovery = "\n\n" + interrupted_tool_warning(resume="Continue", abandon="Recover")
        elif view.recovery == "interaction":
            recovery = " · Restore the request or recover to abandon it."
        elif view.recovery == "abandon":
            recovery = " · Recover before assigning new work."
        if view.recovery in {"interaction", "abandon"}:
            recovery += " Completed actions will not be undone."
        header = self.query_one("#teammate-inspector-header", Horizontal)
        header.display = True
        header.query_one(Static).update(f"{view.name} · {status}{recovery}")
        key = (view.main_id, view.member_id, view.run_id, view.stoppable, view.recovery)
        if key != self._teammate_action_key:
            self._detach_teammate_action()
            self._teammate_action_key = key
            if view.stoppable or view.recovery in {"incomplete", "interaction"}:
                label = ("Stop" if view.stoppable else "Continue" if view.recovery == "incomplete"
                         else "Restore request")
                action = "stop" if view.stoppable else "resume"
                self._teammate_action = TeammateAction(label, self.teammate, action=action)
                header.mount(self._teammate_action)
            if view.recovery != "none":
                self._teammate_recover = TeammateAction("Recover", self.teammate, action="abandon")
                header.mount(self._teammate_recover)
        pending = view.pending
        previous_id = previous.pending.id if previous and previous.pending else None
        if previous is None or previous.status != view.status:
            self.query_one(ChatLog).activity_waiting(view.status == "waiting")
        if (pending.id if pending else None) != previous_id:
            self._detach_teammate_prompt()
            if pending is not None:
                panel = PromptPanel(id=f"teammate-prompt-{uuid4().hex}", auto_focus=False, classes="teammate-prompt")
                self._teammate_panel = panel
                self._teammate_worker = self.run_worker(
                    self._present_teammate_request(self._owner, pending, panel, {
                        key: view.transcript.get(key) for key in ("current_plan", "current_goal")
                    }),
                    name="teammate-interaction",
                )

    async def _present_teammate_request(self, owner, pending: TeammateRequest, panel, artifacts: dict) -> None:
        if panel is not self._teammate_panel:
            return
        try:
            await self.mount(panel)
            if panel is not self._teammate_panel:
                return
            # Keep this panel bound to the original request through its entire lifecycle.
            surface = TeammatePrompts(panel, self.query_one(ChatLog), artifacts)
            answer = await RendererAdapter(surface).request(pending.request)
            if panel is self._teammate_panel:
                owner.respond_to_teammate(pending, answer)
        finally:
            if panel.parent is not None:
                panel.remove()

    @on(Button.Pressed, ".teammate-action")
    def teammate_action(self, event: Button.Pressed) -> None:
        event.stop()
        button = event.button
        if button not in (self._teammate_action, self._teammate_recover) or self._owner is None:
            return
        for control in (self._teammate_action, self._teammate_recover):
            if control is not None:
                control.disabled = True
        self.run_worker(self._run_teammate_action(self._owner, button), name="teammate-action")

    async def _run_teammate_action(self, owner: MiraSession, button: TeammateAction) -> None:
        view = button.view
        operation = {"stop": owner.stop_teammate, "resume": owner.recover_teammate,
                     "abandon": owner.abandon_teammate}[button.teammate_operation]
        try:
            if await operation(view.member_id, run_id=view.run_id) and button.teammate_operation == "abandon":
                self.notify("Unfinished execution abandoned. Previous work and conversation history have been preserved.")
        except Exception:
            self.notify(f"Could not complete the action for {view.name}.", severity="error")
        finally:
            self.refresh_teammate()
            for control in (self._teammate_action, self._teammate_recover):
                if control is not None:
                    control.disabled = False

    def _detach_teammate_prompt(self) -> None:
        if self._teammate_panel is not None:
            self._teammate_panel.display = False
            self._teammate_panel = None
        if self._teammate_worker is not None:
            self._teammate_worker.cancel()
            self._teammate_worker = None

    def _detach_teammate_action(self) -> None:
        for button in (self._teammate_action, self._teammate_recover):
            if button is not None:
                button.display = False
                button.remove()
        self._teammate_action = None
        self._teammate_recover = None
        self._teammate_action_key = None

    def _detach_teammate(self) -> None:
        if self.teammate is None:
            return
        self._detach_teammate_prompt()
        self._detach_teammate_action()
        self.query_one("#teammate-inspector-header").display = False
        self.query_one(ChatLog).private_teammate = False
        self.teammate = self._owner = self._teammate_log = None

    def open_workflow_state(
        self,
        name: str,
        final_state: Any,
        snapshot: dict[str, str] | None = None,
    ) -> None:
        """Show one retained Workflow final state value bubble."""
        self._detach_teammate()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""
        self._set_steering(False)
        self._set_title(
            f"Inspector · workflow · {name} · Final state"
        )
        log = self.query_one("#inspector-log", ChatLog)
        log.clear_log()
        log.workflow_value("Final state", final_state, frozen=snapshot)

    def open_workflow_node(self, view: Any) -> None:
        """Render Input, agent summaries, and the available terminal boundary."""
        self._detach_teammate()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = str(view.task_id)
        self._set_steering(False)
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
        self._detach_teammate()
        self.inspection_id = ""
        self._snapshot = None
        self.workflow_task_id = ""
        self._set_steering(False)

    def on_click(self, event: Click) -> None:
        """Give Escape ownership to the Inspector after a non-button click."""
        widget = event.widget
        if (widget is not None and not isinstance(widget, Button)
                and self._prompt not in (widget, *widget.ancestors)
                and self._teammate_panel not in (widget, *widget.ancestors)):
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
                self._set_steering(bool(self._steer and inspection.steerable))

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
