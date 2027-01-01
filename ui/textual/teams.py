"""Team drawer, public board interactions and private Inspector selection."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual.css.query import NoMatches
from textual.widgets import ListView

from mira.api import (
    ApprovalRequest, ArtifactReviewRequest, AskUserRequest, CompactionEvent, FrontendEvent, MCPElicitationRequest,
    MessageEvent, RuntimeEvent, ToolEvent,
)
from mira.teams import LEAD
from ui.shared.adapter import RendererAdapter
from ui.textual.widgets import AutocompleteInput, ChatLog, Inspector, PromptBox, SubagentsPanel
from ui.textual.widgets.team import TeamActivity, TeamNotice, TeamRoster, TeamRosterItem, TeammateSelected, split_team_history
from ui.textual.widgets.teammate_inspection import LeadTranscript, TeammatePrompts

if TYPE_CHECKING:
    from ui.textual.app import MiraApp


class TeamUI:
    def __init__(self, app: MiraApp) -> None:
        self.app = app
        self.toggling = False
        self.enabled = False
        self.turn_id = ""
        self.recovery_notice: TeamNotice | None = None
        self._background_streams: dict[tuple[str, str], int] = {}
        self._background_drafts: dict[tuple[str, str], dict[tuple[str, str], ToolEvent]] = {}

    def observe_background(self, event: FrontendEvent) -> None:
        """Keep only what a session snapshot lacks when switching conversations mid-wake."""
        key = event.session_id, event.turn_id
        if isinstance(event, RuntimeEvent) and event.kind == "session":
            if event.state == "turn_started" and (event.detail or {}).get("team_background"):
                self._background_streams[key] = 0
                self._background_drafts[key] = {}
            elif event.state in {"ready", "closed"}:
                self._background_streams.pop(key, None)
                self._background_drafts.pop(key, None)
        elif key in self._background_streams:
            if isinstance(event, MessageEvent):
                if event.phase in {"reasoning", "content"}:
                    self._background_streams[key] = event.event_id
                elif event.phase in {"end", "discard_reasoning"}:
                    self._background_streams[key] = 0
            elif isinstance(event, ToolEvent):
                drafts = self._background_drafts[key]
                if event.phase == "arguments_delta":
                    drafts[event.name, event.tool_call_id] = event
                else:
                    drafts.pop((event.name, event.tool_call_id), None)
                    drafts.pop((event.name, ""), None)
                if event.phase in {"arguments_delta", "start", "recovered_start"}:
                    self._background_streams[key] = 0

    def session_state_changed(self, event: RuntimeEvent) -> None:
        if not self.enabled:
            return
        if event.state == "turn_started":
            self.turn_id = event.turn_id
            self.recovery_changed("none")
        elif event.state == "ready":
            self.app.query_one(TeamActivity).compacting.discard(LEAD)
            self.turn_id = ""
        self.refresh()

    @property
    def lead(self) -> LeadTranscript:
        return self.app.query_one(LeadTranscript)

    @property
    def execution_log(self) -> ChatLog:
        return self.lead.transcript if self.enabled else self.app.query_one("#chat-log", ChatLog)

    @property
    def conversation_log(self) -> ChatLog:
        """Lead replies directly in Chat during planning. Execution stays in the Inspector."""
        if self.enabled and self.app.mode.get("planning"):
            return self.app.query_one("#chat-log", ChatLog)
        return self.execution_log

    @property
    def subagents(self) -> SubagentsPanel:
        return self.lead.subagents if self.enabled else self.app.query_one(SubagentsPanel)

    def history_panel(self, origin_event_id: int) -> SubagentsPanel:
        """A historical tool keeps its own panel even after a mode transition."""
        if self.lead.transcript.has_tool_origin(origin_event_id):
            return self.lead.subagents
        return self.app.query_one(SubagentsPanel)

    @property
    def inspector_active(self) -> bool:
        return self.enabled and self.app.query_one(Inspector).display

    async def interact(self, request, respond):
        """Keep the original foreground request alive independently of Inspector selection."""
        if not self.enabled or self.app.mode.get("planning") or not isinstance(request, (
            ApprovalRequest, AskUserRequest, MCPElicitationRequest, ArtifactReviewRequest,
        )):
            return await respond(request)
        session = self.app.core_session
        with session.lead_request_notice(request):
            if isinstance(request, ArtifactReviewRequest):
                return await respond(request)
            self.app.waiting_finished()
            surface = TeammatePrompts(self.lead.panel, self.lead.transcript, self.app.session)
            return await RendererAdapter(surface).request(request)

    def submit_lead(self, owner, event: PromptBox.Submitted) -> None:
        text = event.value.strip()
        if not text or owner is not self.app.core_session or not owner.team_enabled:
            return
        command = text.split(maxsplit=1)[0].casefold()
        if command in {"/continue", "/recover"}:
            if text.casefold() != command:
                self.app.notify(f"Enter {command} without arguments.", severity="warning")
                return
            pending = owner.pending_recovery
            if self.app.busy or pending == "none" or (pending == "abandon" and command == "/continue"):
                event.prompt.value = ""
                self.app.query_one(Inspector).recovery_hint(LEAD, pending, self.app.busy)
                return
            event.prompt.value = ""
            self.app._start_recovery(command, restore_request=command == "/continue" and pending == "interaction")
        elif owner.pending_recovery == "none":
            self.address(event, recipient=LEAD)

    def recovery_changed(self, pending: str) -> None:
        if self.recovery_notice is not None:
            self.recovery_notice.remove()
            self.recovery_notice = None
        if self.enabled and pending != "none":
            self.recovery_notice = TeamNotice(self.app.core_session.id, LEAD)
            message = "Lead has a saved request." if pending == "interaction" else "Lead's execution was interrupted."
            self.recovery_notice.update(message + " Open the Inspector to recover.")
            board = self.app.query_one("#chat-log", ChatLog)
            board.mount(self.recovery_notice)
            if board.follow_tail:
                self.recovery_notice.call_after_refresh(self.recovery_notice.scroll_visible, animate=False)
        if self.enabled:
            self.app.query_one(Inspector).refresh_teammate()

    def stop_lead(self) -> bool:
        if not self.enabled or not self.app.busy:
            return False
        if self.lead.panel.active or self.app._pending_artifact_review is not None:
            self.app._cancel_turn()
        elif self.turn_id:
            inspector = self.app.query_one(Inspector)
            if not inspector.display or not inspector.team_view.lead:
                self.open_teammate_inspector(TeammateSelected(self.app.core_session.id, LEAD))
            inspector.confirm_teammate_stop()
        else:
            return False
        return True

    def address(self, event: PromptBox.Submitted, *, recipient: str = "", history: str = "") -> bool:
        prompt = event.prompt
        if recipient and event.value.lstrip().startswith("/"):
            self.app.notify("Use Chat for slash commands. Inspectors accept /continue and /recover.", severity="warning")
            return True
        try:
            addressed, operation = self.app.core_session.route_team_prompt(
                event.value, recipient=recipient, default_lead=True,
            )
        except (ValueError, RuntimeError, OSError) as error:
            self.app.notify(str(error), title="Team message", severity="warning")
            return True
        if addressed:
            prompt.value = ""
            text = event.value.strip()
            self.app._record_prompt_history(history or (f"@{recipient} {text}" if recipient else text))
            if recipient:
                prompt.remember(text)
            if operation is not None:
                self.subagents.prepare_turn()
                self.app.busy = True
                self.app._main_stream_active = False
                self.app._set_status(state="running")
                self.app.query_one("#prompt", PromptBox).disabled = True
                self.app.turn_worker = self.app.run_worker(self.app._run_operation(operation), name="turn", exclusive=True)
            elif not recipient:
                self.app.action_focus_prompt()
            return True
        return False

    async def toggle(self, *, enable_only: bool = False) -> None:
        if self.toggling or not self.app.core_session or (enable_only and self.enabled):
            return
        session = self.app.core_session
        self.toggling = True
        try:
            if not session.team_enabled:
                if self.app.busy:
                    raise RuntimeError("Only an idle Lead session can enable a team.")
                await session.enable_team()
                if session is self.app.core_session:
                    self.app.sidebar_kind = "team"
                    self.app.history_collapsed = False
                    self.app._sync_sidebar_visibility()
            else:
                confirm = session.team_disband_needs_confirmation()
                if self.app.busy:
                    raise RuntimeError("Lead must be idle before disbanding the team.")
                if confirm:
                    answer = await self.app.foreground_interrupt(lambda: self.app._prompt_choice(
                        "Force disband team?",
                        "Work, delivery or shutdown acknowledgements are unsettled. Forcing disband stops teammates "
                        "and discards shared tasks and undelivered messages. Public history is retained.",
                        [("d", "Force disband (d)"), ("c", "Cancel (c)")],
                    ))
                    if answer != "d" or session is not self.app.core_session:
                        return
                await session.disband_team(confirmed=confirm)
        except (RuntimeError, OSError, ValueError) as error:
            self.app.notify(str(error), title="Team mode", severity="warning")
        finally:
            self.toggling = False
            if session is self.app.core_session and not self.app.busy:
                with suppress(NoMatches):
                    self.app._refresh_session_view()
                    self.app._set_ready_unless_error()
                    self.app.action_focus_prompt()

    def restore_transcript(self, chat: ChatLog, team: Mapping[str, Any]) -> None:
        self.turn_id = self.app._team_background_turn
        self.recovery_notice = None
        lead = self.lead
        lead.transcript.clear_log()
        lead.subagents.reset()
        lead.transcript.subagent_runs_provider = chat.subagent_runs_provider
        public, private = split_team_history(self.app.session.get("events", ()))
        pending = frozenset(team.get("pending_requests", ()))
        self.refresh(team)
        chat.restore_session({**self.app.session, "events": public}, team_board=team.get("board", ()),
                             pending_requests=pending)
        incoming = ()
        if self.app.core_session and (team.get("enabled") or team.get("board") or private):
            incoming = self.app.core_session.team_inspector_mail(LEAD)
        if private or self.turn_id or incoming:
            lead.mount_controls()
            key = self.app.session["id"], self.turn_id
            lead.transcript.restore_session(
                {**self.app.session, "events": private}, live_turn_id=self.turn_id, team_board=incoming,
                stream_event_id=self._background_streams.get(key, 0),
                cancel_steering=self.app._steering_cancel_action,
            )
            for draft in self._background_drafts.get(key, {}).values():
                call_id = lead.transcript.transcript_call_id(draft.turn_id, draft.tool_call_id)
                lead.transcript.tool_call_delta(draft.name, draft.arguments, call_id=call_id)
                lead.transcript.retain_frontend_event(draft)

    def refresh(self, team: Mapping[str, Any] | None = None) -> None:
        if team is None:
            team = self.app.core_session.team_snapshot(include_board=False)
        enabled = bool(team.get("enabled"))
        self.enabled = enabled
        members = (*team["members"], *team.get("recruiting", ())) if enabled else ()
        chat = self.app.query_one("#chat-log", ChatLog)
        roster = ()
        if enabled:
            self.lead.mount_controls()
            lead = team["lead"]
            if lead["status"] == "running" and self.lead.transcript.activity_is_waiting:
                lead = {**lead, "status": "waiting"}
            roster = (lead, *members)
        self.app.query_one(TeamRoster).reconcile(roster, owner_id=self.app.core_session.id if self.app.core_session else "")
        if self.app.sidebar_kind == "team":
            self.app._sync_sidebar_heading()
        self.app.query_one(TeamActivity).reconcile(roster)
        if chat.team_enabled != enabled:
            chat.set_team_mode(enabled)
            self.app._refresh_startup_splash()
            self.app._sync_artifact_button()
        recipients = self.app.core_session.team_recipient_names() if enabled else ()
        self.app.query_one(AutocompleteInput).set_team_members(recipients)

    def team_changed(self, event: RuntimeEvent) -> None:
        if self.app.core_session is None or event.session_id != self.app.core_session.id:
            return
        chat = self.app.query_one("#chat-log", ChatLog)
        if event.state in {"published", "internal_mail"}:
            sequence = event.detail["sequence"]
            inspector = self.app.query_one(Inspector)
            logs = {LEAD: self.lead.transcript}
            if inspector.teammate:
                logs[inspector.teammate.member_id] = inspector.transcript
            for member_id, log in logs.items():
                for mail in self.app.core_session.team_inspector_mail(member_id, sequence):
                    if mail["id"] == event.detail["message_id"]:
                        log.team_message(mail)
            if event.state == "internal_mail":
                return
            entry = self.app.core_session.team_public_message(sequence)
            if entry is not None and entry["id"] == event.detail["message_id"]:
                chat.team_message(entry)
            return
        if event.state == "notice":
            metadata = event.detail["metadata"]
            pending = metadata.get("request_id") in self.app.core_session.team_pending_requests()
            chat.team_notice(event.detail, self.app.core_session.id, waiting=pending)
            self.refresh()
            self.app.query_one(Inspector).refresh_teammate()
            return
        self.refresh()
        self.app.query_one(Inspector).refresh_teammate()
        if event.state == "changed":
            for sequence in event.detail["receipts"]:
                if entry := self.app.core_session.team_public_message(sequence):
                    chat.update_team_delivery(entry)
        if event.state in {"enabled", "disbanded"}:
            chat.team_mode_notice(event.detail, self.app.core_session.id)
            self.app.query_one(SubagentsPanel).reset()
        if event.state == "disbanded":
            for entry in self.app.core_session.team_snapshot()["board"]:
                chat.update_team_delivery(entry)
            if self.app.sidebar_kind == "team":
                self.app.history_collapsed = True
                self.app._sync_sidebar_visibility()

    def select_teammate(self, event: ListView.Selected) -> None:
        if isinstance(event.item, TeamRosterItem):
            event.stop()
            if event.item.member_id != "disabled":
                self.open_teammate_inspector(TeammateSelected(event.item.owner_id, event.item.member_id))

    def open_teammate_inspector(self, event: TeammateSelected) -> None:
        event.stop()
        session = self.app.core_session
        if session is not None and session.id == event.owner_id:
            inspector = self.app.query_one(Inspector)
            if inspector.open_teammate(session, event.member_id):
                self.app._show_inspector(inspector)

    def compaction_changed(self, member_id: str, active: bool) -> None:
        if not self.enabled:
            return
        activity = self.app.query_one(TeamActivity)
        if active == (member_id in activity.compacting):
            return
        if active:
            activity.compacting.add(member_id)
        else:
            activity.compacting.discard(member_id)
        self.refresh()

    def teammate_event(self, owner_id: str, member_id: str, event) -> None:
        if self.app.core_session is not None and self.app.core_session.id == owner_id:
            if isinstance(event, CompactionEvent):
                self.compaction_changed(member_id, event.phase == "start")
            elif isinstance(event, RuntimeEvent) and event.kind == "session" and event.state in {"ready", "closed"}:
                self.compaction_changed(member_id, False)
            self.app.query_one(Inspector).teammate_event(owner_id, member_id, event)
