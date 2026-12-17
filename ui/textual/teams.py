"""Team drawer, public board interactions and private Inspector selection."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual.css.query import NoMatches
from textual.widgets import ListView

from mira.api import RuntimeEvent
from mira.teams import LEAD
from ui.textual.widgets import AutocompleteInput, ChatLog, Inspector, PromptBox, SubagentsPanel
from ui.textual.widgets.team import TeamActivity, TeamRoster, TeamRosterItem, TeammateSelected
from ui.textual.widgets.workspace import Workspace

if TYPE_CHECKING:
    from ui.textual.app import MiraApp


class TeamUI:
    def __init__(self, app: MiraApp) -> None:
        self.app = app
        self.toggling = False

    def address(self, event: PromptBox.Submitted) -> bool:
        prompt = event.prompt
        try:
            addressed, operation = self.app.core_session.route_team_prompt(event.value)
        except (ValueError, RuntimeError, OSError) as error:
            self.app.notify(str(error), title="Team message", severity="warning")
            return True
        if addressed:
            prompt.value = ""
            self.app._record_prompt_history(event.value.strip())
            if operation is not None:
                self.app.query_one(SubagentsPanel).prepare_turn()
                self.app.busy = True
                self.app._main_stream_active = False
                self.app._set_status(state="running")
                prompt.disabled = True
                self.app.turn_worker = self.app.run_worker(self.app._run_operation(operation), name="turn", exclusive=True)
            else:
                self.app.action_focus_prompt()
            return True
        return False

    async def toggle(self) -> None:
        if self.toggling:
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
        self.refresh(team)
        pending = frozenset(team.get("pending_requests", ()))
        chat.restore_session(self.app.session, team_board=team.get("board", ()), pending_requests=pending)

    def refresh(self, team: Mapping[str, Any] | None = None) -> None:
        if team is None:
            team = self.app.core_session.team_snapshot(include_board=False)
        enabled = bool(team.get("enabled"))
        members = (*team["members"], *team.get("recruiting", ())) if enabled else ()
        chat = self.app.query_one(ChatLog)
        roster = ()
        if enabled:
            lead = team["lead"]
            if lead["status"] == "running" and chat.activity_is_waiting:
                lead = {**lead, "status": "waiting"}
            roster = (lead, *members)
        self.app.query_one(TeamRoster).reconcile(roster, owner_id=self.app.core_session.id if self.app.core_session else "")
        if self.app.sidebar_kind == "team":
            self.app._sync_sidebar_heading()
        self.app.query_one(TeamActivity).reconcile(members)
        chat.team_enabled = enabled
        recipients = self.app.core_session.team_recipient_names() if enabled else ()
        self.app.query_one(AutocompleteInput).set_team_members(recipients)

    def team_changed(self, event: RuntimeEvent) -> None:
        if self.app.core_session is None or event.session_id != self.app.core_session.id:
            return
        chat = self.app.query_one(ChatLog)
        if event.state == "published":
            entry = self.app.core_session.team_public_message(event.detail["sequence"])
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
            chat.system_message(event.detail["text"], kind="info", created_at=event.detail["created_at"])
        if event.state == "disbanded":
            for entry in self.app.core_session.team_snapshot()["board"]:
                chat.update_team_delivery(entry)
            if self.app.sidebar_kind == "team":
                self.app.history_collapsed = True
                self.app._sync_sidebar_visibility()

    def select_teammate(self, event: ListView.Selected) -> None:
        if isinstance(event.item, TeamRosterItem):
            event.stop()
            if event.item.member_id == LEAD:
                if self.app.core_session is not None and self.app.core_session.id == event.item.owner_id:
                    self.app.query_one(Workspace).activate("chat")
            else:
                self.open_teammate_inspector(TeammateSelected(event.item.owner_id, event.item.member_id))

    def open_teammate_inspector(self, event: TeammateSelected) -> None:
        event.stop()
        session = self.app.core_session
        if session is not None and session.id == event.owner_id:
            inspector = self.app.query_one(Inspector)
            if inspector.open_teammate(session, event.member_id):
                self.app._show_inspector(inspector)

    def teammate_event(self, owner_id: str, member_id: str, event) -> None:
        if self.app.core_session is not None and self.app.core_session.id == owner_id:
            self.app.query_one(Inspector).teammate_event(owner_id, member_id, event)
