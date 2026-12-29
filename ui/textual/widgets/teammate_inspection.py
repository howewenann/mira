"""Adapt a private MIRA session to the Inspector's existing widgets."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from textual.containers import Horizontal, Vertical
from textual.widgets import Static
from textual.worker import Worker

from mira.prompts import interrupted_tool_warning
from mira import MiraSession
from mira.teams import LEAD, TeammateInspection, TeammateRequest
from ui.textual.widgets.prompt_box import PromptBox

from mira.api import MessageEvent, RuntimeEvent, ToolEvent
from ui.shared.adapter import RendererAdapter
from ui.textual.prompt_interactions import PromptInteractions
from ui.textual.widgets.chat_log import ChatLog
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.textual.widgets.subagent_panel import SubagentsPanel
from ui.textual.widgets.team import identity_color


if TYPE_CHECKING:
    from ui.textual.widgets.inspector import Inspector


class LeadTranscript(Vertical):
    """Keep the main session's live widgets mounted when Inspector selection changes."""

    def __init__(self, tool_output_chars: int) -> None:
        self.transcript = ChatLog(tool_output_chars, id="lead-log", classes="inspection-transcript")
        self.transcript.inspector_sender = LEAD
        self.subagents = SubagentsPanel(id="subagents-panel")
        self.panel = PromptPanel(id="lead-prompt", auto_focus=False, classes="teammate-prompt")
        super().__init__(self.transcript)
        self.display = False

    def mount_controls(self) -> None:
        if self.panel.parent is None:
            self.mount(self.subagents, self.panel)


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
    """Present a single scoped request without claiming Lead's composer."""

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

    async def _prompt_choice(self, title, message, choices, *, vertical=False, focus_first=True):
        return await self.panel.choose(title, message, choices, vertical=vertical, focus_first=focus_first)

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


class TeammateInspector:
    """Keep the selected private transcript and its controls scoped to their owner."""

    def __init__(self, inspector: Inspector) -> None:
        self.inspector = inspector
        self.selection: TeammateInspection | None = None
        self.lead = False
        self._owner: MiraSession | None = None
        self._log: TeammateTranscript | None = None
        self.panel: PromptPanel | None = None
        self.worker: Worker | None = None
        self._stop_confirmation: PromptPanel | None = None
        self._recovery_command: TeammateInspection | None = None
        self._recovery_warning = None

    @property
    def current_panel(self) -> PromptPanel | None:
        if self._stop_confirmation is not None:
            return self._stop_confirmation
        if self.lead:
            return self.inspector.query_one(LeadTranscript).panel
        return self.panel

    def submit(self, event: PromptBox.Submitted) -> None:
        if self.lead:
            if self._owner is not None and event.inspection_id == self.inspector.inspection_id:
                self.inspector.app.team_ui.submit_lead(self._owner, event)
            return
        view = self.selection
        if view is not None:
            text = event.value.strip()
            if event.inspection_id != self.inspector.inspection_id or not text or self._owner is None:
                return
            command = text.split(maxsplit=1)[0].casefold()
            if command in {"/continue", "/recover"}:
                self._submit_recovery(view, command, text)
            elif view.recovery == "none" and self._owner is self.inspector.app.core_session:
                self.inspector.app.team_ui.address(event, recipient=view.name)
            return

    def open(self, owner: MiraSession, member_id: str) -> bool:
        """Seed the private viewport from the ordinary session transcript."""
        if member_id == LEAD:
            if self.lead and self._owner is owner:
                return True
            self.inspector.stop_inspection()
            self._owner = owner
            self.lead = True
            self.inspector.query_one("#inspector-log").display = False
            self.inspector.query_one(LeadTranscript).display = True
            self.inspector._set_title(f"Inspector · teammate · {LEAD}")
            self.refresh()
            return True
        if self._owner is owner and self.selection and self.selection.member_id == member_id:
            return True
        view = owner.teammate_inspection(member_id)
        if view is None:
            return False
        self.inspector.stop_inspection()
        self._owner = owner
        self.inspector._set_title(f"Inspector · teammate · {view.name}")
        log = self.inspector.query_one(ChatLog)
        log.clear_log()
        log.inspector_sender = view.name
        log.inspector_color = identity_color(view.member_id, view.recruitment_index)

        def cancel(message_id: str):
            return owner.teammate_steering_cancel_action(member_id, message_id)

        self._log = TeammateTranscript(log, cancel)
        log.restore_session(view.transcript, team_board=owner.team_inspector_mail(member_id),
                            live_turn_id=(view.turn_id or "") if view.stoppable else "",
                            stream_event_id=view.stream_event_id, cancel_steering=cancel)
        for draft in view.drafts:
            self._log.emit(draft)
        self._update(view)
        return True

    def emit(self, owner_id: str, member_id: str, event) -> None:
        view = self.selection
        if view is None or (owner_id, member_id, event.session_id) != (view.main_id, view.member_id, view.session_id):
            return
        if event.turn_id != view.turn_id:
            self.refresh()
            if self.selection is None or event.turn_id != self.selection.turn_id:
                return
        self._log.emit(event)

    def refresh(self) -> None:
        if self.lead:
            owner = self._owner
            member = owner.team_snapshot(include_board=False).get("lead", {})
            status = member.get("status", "history")
            if self.inspector.transcript.activity_is_waiting:
                status = "waiting"
            self._header(LEAD, status)
            identity = f"lead:{owner.id}"
            changed = self.inspector.inspection_id != identity
            self.inspector.inspection_id = identity
            recovery = member.get("pending", "none") if owner.runtime_state == "ready" else "none"
            self.inspector._set_prompt(owner.team_enabled and owner.can_steer(), clear=changed,
                                       recovery=recovery, conversational=owner.team_enabled)
            return
        view = self.selection
        if view is not None:
            current = self._owner.teammate_inspection(view.member_id, include_transcript=False)
            if current is None:
                self.inspector.post_message(self.inspector.Closed())
            else:
                self._update(current)

    def _update(self, view: TeammateInspection) -> None:
        previous = self.selection
        self.selection = replace(view, transcript={}, drafts=())
        self.inspector.inspection_id = f"teammate:{view.main_id}:{view.member_id}"
        self.inspector._set_prompt(
            view.steerable, recovery=view.recovery,
            clear=previous is None, conversational=True, pending=view.pending is not None,
        )
        self._header(view.name, view.status)
        if previous is None or (previous.recovery, previous.interrupted_tool) != (view.recovery, view.interrupted_tool):
            self._show_recovery_warning(view)
        pending = view.pending
        previous_id = previous.pending.id if previous and previous.pending else None
        if previous is None or previous.status != view.status:
            self.inspector.query_one(ChatLog).activity_waiting(view.status == "waiting")
        if (pending.id if pending else None) != previous_id:
            self._detach_prompt()
            if pending is not None:
                panel = PromptPanel(id=f"teammate-prompt-{uuid4().hex}", auto_focus=False, classes="teammate-prompt")
                self.panel = panel
                self.worker = self.inspector.run_worker(
                    self._present_request(self._owner, pending, panel, {
                        key: view.transcript.get(key) for key in ("current_plan", "current_goal")
                    }),
                    name="teammate-interaction",
                )

    def _header(self, name: str, status: str) -> None:
        label = {"waiting": "Waiting for input", "waiting_for_teammates": "Waiting for teammates",
                 "error": "Failed"}.get(status, status.title())
        header = self.inspector.query_one("#teammate-inspector-header", Horizontal)
        header.display = True
        header.query_one(Static).update(f"{name} · {label}")

    async def _present_request(self, owner, pending: TeammateRequest, panel, artifacts: dict) -> None:
        if panel is not self.panel:
            return
        try:
            await self.inspector.mount(panel, before=self.inspector._prompt)
            if panel is not self.panel:
                return
            # Keep this panel bound to the original request through its entire lifecycle.
            surface = TeammatePrompts(panel, self.inspector.query_one(ChatLog), artifacts)
            answer = await RendererAdapter(surface).request(pending.request)
            if panel is self.panel:
                owner.respond_to_teammate(pending, answer)
        finally:
            if panel.parent is not None:
                panel.remove()

    def _show_recovery_warning(self, view: TeammateInspection) -> None:
        if self._recovery_warning is not None:
            self._recovery_warning.display = False
            self._recovery_warning.remove()
            self._recovery_warning = None
        if view.recovery == "none":
            return
        abandon = "- /recover — Abandon unfinished execution without replaying tools."
        if view.recovery == "abandon":
            message = "Checkpoint recovery is required before assigning new work.\n\n" + abandon
        elif view.recovery == "interaction":
            message = "A saved request is waiting.\n\n- /continue — Restore the request.\n" + abandon
        elif view.interrupted_tool:
            message = interrupted_tool_warning()
        else:
            message = "Interrupted execution\n\n- /continue — Resume execution.\n" + abandon
        self._recovery_warning = self.inspector.query_one(ChatLog).system_message(message, kind="warning", transient=True)

    def _submit_recovery(self, view: TeammateInspection, command: str, text: str) -> None:
        if self._recovery_command is not None or self._owner is None:
            return
        if text.casefold() != command:
            self.inspector.notify(f"Enter {command} without arguments.", severity="warning")
            return
        if view.recovery == "none" or (view.recovery == "abandon" and command == "/continue"):
            self.inspector._prompt.value = ""
            self.inspector.recovery_hint(view.name, view.recovery, view.stoppable)
            return
        self.inspector._prompt.value = ""
        self._recovery_command = view
        self.inspector.run_worker(
            self._run_action(self._owner, view, "resume" if command == "/continue" else "abandon"),
            name="teammate-recovery",
        )

    def confirm_stop(self) -> None:
        view = self.selection
        if self._owner is None or self._stop_confirmation is not None:
            return
        if not self.lead and (view is None or not view.stoppable):
            return
        panel = PromptPanel(id="teammate-stop-confirmation", classes="teammate-prompt")
        self._stop_confirmation = panel
        # Conversation identity survives a new run. Stop confirmation must not.
        lead_turn = self.inspector.app.team_ui.turn_id
        self.inspector.run_worker(self._confirm_stop(self._owner, view, panel, lead_turn),
                                  name="confirm-teammate-stop")

    async def _confirm_stop(self, owner: MiraSession, view: TeammateInspection | None, panel: PromptPanel,
                            lead_turn: str) -> None:
        if panel is not self._stop_confirmation:
            return
        request_panel = self.panel
        if request_panel is not None:
            request_panel.display = False
        focused = self.inspector.screen.focused
        try:
            await self.inspector.mount(panel, before=self.inspector._prompt)
            if panel is not self._stop_confirmation:
                return
            answer = await panel.choose(
                "Cancel Turn?", f"{view.name if view else LEAD} is still working. Cancel this turn?",
                [("y", "Yes (y)"), ("n", "No (n)")],
            )
            current = self.selection
            if answer != "y" or self._owner is not owner or panel is not self._stop_confirmation:
                return
            if (self.lead and owner is self.inspector.app.core_session and owner.runtime_state == "running"
                    and self.inspector.app.team_ui.turn_id == lead_turn):
                self.inspector.app._cancel_turn()
            elif (view is not None and current is not None and current.stoppable
                    and (current.member_id, current.run_id) == (view.member_id, view.run_id)):
                panel.display = False
                await self._run_action(owner, view, "stop")
        finally:
            if panel.parent is not None:
                panel.remove()
            if self._stop_confirmation is panel:
                self._stop_confirmation = None
                if request_panel is not None and request_panel is self.panel:
                    request_panel.display = request_panel.active
                if self.inspector.display and self.inspector.query("#inspector-log"):
                    self.refresh()
                    target = focused if (
                        focused is not None and focused.is_mounted and not focused.disabled
                        and request_panel is self.panel
                    ) else self.inspector.focus_target
                    target.focus()

    async def _run_action(self, owner: MiraSession, view: TeammateInspection, action: str) -> None:
        operation = {"stop": owner.stop_teammate, "resume": owner.recover_teammate,
                     "abandon": owner.abandon_teammate}[action]
        try:
            if not await operation(view.member_id, run_id=view.run_id):
                self.inspector.notify(f"{action.capitalize()} unavailable for {view.name}. Check the current run.", severity="warning")
        except Exception as exc:
            with suppress(OSError):
                owner.application.report_error(
                    exc, source=f"team.{action}", session_id=view.session_id,
                    context={"lead": owner.id, "teammate": view.name, "member_id": view.member_id, "run_id": view.run_id},
                )
            message = f"Could not {action} {view.name}: {exc}"
            if self._owner is owner and self.selection and self.selection.member_id == view.member_id:
                self.inspector.query_one(ChatLog).system_message(message, kind="error")
            else:
                self.inspector.notify(message, severity="error")
        finally:
            if self._recovery_command is view:
                self._recovery_command = None
            if self._owner is owner and self.inspector.query("#teammate-inspector-header"):
                self.refresh()

    def _detach_prompt(self) -> None:
        if self.panel is not None:
            self.panel.display = False
            self.panel = None
        if self.worker is not None:
            self.worker.cancel()
            self.worker = None

    def detach(self) -> None:
        if self.lead:
            self.lead = False
            self.inspector.query_one(LeadTranscript).display = False
            self.inspector.query_one("#inspector-log").display = True
        elif self.selection is None:
            return
        self._detach_prompt()
        if self._stop_confirmation is not None:
            panel, self._stop_confirmation = self._stop_confirmation, None
            panel.display = False
            if panel.parent is not None:
                panel.remove()
        self._recovery_command = None
        self._recovery_warning = None
        self.inspector.query_one("#teammate-inspector-header").display = False
        log = self.inspector.query_one("#inspector-log", ChatLog)
        log.inspector_sender = ""
        log.inspector_color = None
        self.selection = self._owner = self._log = None
