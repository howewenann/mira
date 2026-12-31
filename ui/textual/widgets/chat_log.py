"""Scrollable chat output for the Textual TUI."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import datetime
from itertools import count
from typing import Any

from rich.markup import escape
from rich.text import Text
from textual.app import ComposeResult
from textual.content import Content
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.dom import NoScreen
from textual.events import Click, DescendantFocus, Key, Resize
from textual.geometry import Region, Size
from textual.widgets import Button, Collapsible, ContentSwitcher, Input, Markdown, Static, TextArea
from textual.widget import Widget

from mira.teams import LEAD, TEAM_COORDINATION_RESPONSES
from mira.api import rubric_inspection_id
from ui.shared.rubric import (
    elapsed_ms,
    format_elapsed,
    rubric_result_body_text,
    rubric_result_text,
)
from ui.shared.corrections import correction_text, correction_title
GOAL_STATUSES = {"proposed", "active", "paused", "completed", "max_iterations_reached"}
from ui.shared.terminal.names import generate_slug
from ui.shared.terminal.spinners import SPINNER_FRAMES
from ui.shared.terminal.colors import (
    RUBRIC_BODY_COLOR,
    RUBRIC_HEADER_COLOR,
)
from ui.textual.splash import loading_splash_text, splash_text
from ui.textual.widgets.rubric_bubble import RubricGraderBubble, RubricVerifierBubble
from ui.textual.widgets.mcp_activity import MCPActivityCell
from ui.textual.widgets.tool_bubble import ToolBubble, compact_tool_args, tool_lifecycle_status
from ui.textual.widgets.activity import ActivityDetail, ActivityLabel, ActivityTurn
from ui.textual.widgets.transcript_preview import TranscriptPreview
from ui.textual.widgets.team import (
    LEAD_COLOR, MENTION, MENTION_COLOR, BoardReplay, ReplyPreview, TeamNotice, identity_color,
    task_board_table, team_message_text,
)
from ui.textual.widgets.workflow_bubble import (
    WorkflowAgentView,
    WorkflowTaskView,
    WorkflowTreeBubble,
    WorkflowValueBubble,
)
from mira.api import FrontendEvent, MessageEvent, ToolEvent

DEFAULT_TOOL_OUTPUT_CHARS = 240


class ChatLog(VerticalScroll):
    """A small scrollable chat transcript with streaming message updates."""

    def retain_frontend_event(self, event: FrontendEvent) -> None:
        """Keep provenance beside its presentation, without another transcript cache."""
        widget = None
        if isinstance(event, MessageEvent):
            if event.phase == "content":
                widget = self._assistant_block
            elif event.phase == "reasoning":
                widget = self._reasoning_block
        elif isinstance(event, ToolEvent):
            call_id = self.transcript_call_id(event.turn_id, event.tool_call_id)
            block = self._tool_blocks.get(f"id:{call_id}") if call_id else None
            if block is None and event.origin_event_id:
                block = next((item for item in self._tool_blocks.values()
                              if item.get("origin_event_id") == event.origin_event_id), None)
            if block is not None:
                widget = block["widget"]
        if widget is not None:
            widget.frontend_event = event

    def __init__(
        self,
        tool_output_chars: int = DEFAULT_TOOL_OUTPUT_CHARS,
        *,
        subagent_runs_provider: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.follow_tail = True
        self.team_enabled = False
        self._team_bubbles: dict[str, Widget] = {}
        self._team_notices: dict[int, TeamNotice | Collapsible] = {}
        self._after_call: dict[str, list[dict]] = defaultdict(list)
        self.inspector_sender = ""
        self.inspector_color: str | None = None
        self._programmatic_tail_scroll = False
        self._artifact_tail_anchor: tuple[str, str] | None = None
        self._last_region_size: Size | None = None
        super().__init__(**kwargs)
        self.can_focus = True
        self.tool_output_chars = int(tool_output_chars)
        self.subagent_runs_provider = subagent_runs_provider
        self._turns: dict[str, ActivityTurn] = {}
        self._activity_turn: ActivityTurn | None = None
        self._activity_scroll_target: ActivityDetail | None = None
        self._activity_details: dict[Widget, ActivityDetail] = {}
        self._restoring = False
        self._assistant_text = ""
        self._assistant_block: AssistantBubble | None = None
        self._reasoning_text = ""
        self._reasoning_block: Static | TranscriptPreview | None = None
        self._waiting_block: Static | None = None
        self._delegation_block: Static | None = None
        self._delegation_draft_block: Static | None = None
        self._delegation_calls: list[dict[str, Any]] = []
        self._delegation_keys: set[tuple[str, str]] = set()
        self._startup_block: Static | None = None
        self._startup_state = "starting"
        self._startup_workspace = ""
        self._startup_spinner_index = 0
        self._startup_loading = False
        self._mcp_activity_widgets: dict[str, MCPActivityCell] = {}
        self._steering_blocks: dict[str, SteeringBubble] = {}
        self._subagent_labels: dict[int, str] = {}
        self._subagent_blocks: dict[str, dict[str, Any]] = {}
        self._subagent_widgets: dict[str, Static] = {}
        self._compaction_block: Static | None = None
        self._compaction_spinner_index = 0
        self._compaction_running = False
        self._plan_widgets: dict[str, PlanBubble] = {}
        self._goal_widgets: dict[str, GoalBubble] = {}
        self._rubric_verifier_widgets: dict[tuple[str, int], RubricVerifierBubble] = {}
        self._rubric_grader_widgets: dict[tuple[str, int], RubricGraderBubble] = {}
        self._rubric_evaluations: dict[tuple[str, int], dict[str, Any]] = {}
        self._rubric_activity: dict[tuple[str, int], dict[str, Any]] = {}
        self._fallback_suffixes = count(1)
        self._waiting_spinner_index = 0
        self._waiting_label = "working..."
        self._waiting_elapsed = False
        self._waiting_started_at = 0.0
        self._subagent_spinner_index = 0
        self._tool_sequence = count(1)
        self._tool_blocks: dict[str, dict[str, Any]] = {}
        self._tool_name_queues: dict[str, deque[str]] = defaultdict(deque)
        self._pending_tool_results_by_id: dict[str, str] = {}
        self._pending_tool_results_by_name: dict[str, deque[str]] = defaultdict(deque)
        self._subagent_aliases: dict[str, deque[str]] = {}
        self._workflow_bubbles: dict[str, WorkflowTreeBubble] = {}

    def on_click(self, event: Click) -> None:
        """Move keyboard focus to the transcript when its content is clicked."""
        if not isinstance(event.widget, Button) and not any(
            parent.has_class("activity-detail") or parent.has_class("activity-summary")
            for parent in (event.widget, *event.widget.ancestors)
        ):
            self.focus()

    def begin_turn(self, turn_id: str, *, historical: bool = False) -> None:
        """Select the public outer identity without starting another execution."""
        if not turn_id:
            return
        turn = self._turns.get(turn_id)
        if turn is None:
            turn = self._turns[turn_id] = ActivityTurn(
                turn_id, self.pause_activity, self.reveal_activity, historical=historical,
                show_summary=not self.inspector_sender,
            )
        elif not historical:
            turn.state, turn.expanded, turn.duration_ms = "running", True, None
            if turn.started_at is None:
                turn.started_at = time.monotonic()
            turn._visibility()
        self._activity_turn = turn

    def pause_activity(self) -> None:
        """Keep disclosure/preview interactions from restarting tail following."""
        self.follow_tail = False
        self._activity_scroll_target = None
        self.anchor(False)

    def reveal_activity(self, detail: ActivityDetail, opened: bool) -> None:
        """Follow a live detail, or reveal only a completed detail's beginning."""
        if opened:
            self.pause_activity()
            self._activity_scroll_target = detail
            self.follow_tail = detail.describe().state in {"preparing", "running"}
        elif self._activity_scroll_target is not detail:
            return
        self.call_after_refresh(self._reveal_activity, detail)

    def _reveal_activity(self, detail: ActivityDetail) -> None:
        if (self._activity_scroll_target is not detail or not detail.is_attached
                or detail.collapsed or not detail.turn.expanded or not self.scrollable_content_region):
            return
        if not detail.source.is_attached or not detail.source.virtual_region:
            return
        if self.follow_tail and detail.describe().state not in {"preparing", "running"}:
            self.pause_activity()
            return
        # The native preview callback retries after projection and layout, rather
        # than first scrolling to an empty or previously expanded placeholder.
        if any(preview.display and preview.projection_pending
               for preview in detail.query(TranscriptPreview)):
            return
        if detail.describe().state in {"preparing", "running"}:
            self._scroll_to_end()
            return
        self._programmatic_tail_scroll = True
        try:
            region = self._activity_region(detail).crop_size(self.scrollable_content_region.size)
            self.scroll_to_region(
                region, animate=False, force=True, immediate=True, x_axis=False,
            )
        finally:
            self._programmatic_tail_scroll = False

    def _activity_region(self, widget: Widget) -> Region:
        """Use native virtual coordinates, even before a scroll has repainted."""
        region = widget.virtual_region
        for parent in widget.ancestors:
            if parent is self:
                break
            region = region.translate(parent.virtual_region.offset + parent.content_offset - parent.scroll_offset)
        return region

    @property
    def activity_is_waiting(self) -> bool:
        return self._activity_turn is not None and self._activity_turn.state == "waiting"

    def activity_waiting(self, waiting: bool) -> None:
        """Project a public blocking request without changing tool execution state."""
        turn = self._activity_turn
        if turn is None:
            return
        turn.state = "waiting" if waiting else "running"
        if waiting:
            turn.expanded = True
            turn._visibility()
        for block in self._tool_blocks.values():
            widget = block["widget"]
            detail = self._activity_details.get(widget)
            if detail is not None and detail.turn is turn and not block.get("terminal"):
                widget.activity_state = "waiting" if waiting else ("preparing" if block.get("draft") else "running")
                if waiting:
                    detail.collapsed = False
                detail.refresh_title()
        turn.refresh_summary()

    def _mount_message(self, widget: Widget) -> None:
        if self._activity_turn is None:
            self.mount(widget)
        else:
            if not self._activity_turn.is_attached:
                self.mount(self._activity_turn)
            self._activity_turn.add_message(widget)

    def _mount_activity(self, widget: Widget, category: str, describe: Callable[[], ActivityLabel]) -> None:
        if self._activity_turn is None:
            self.mount(widget)
            return
        if not self._activity_turn.is_attached:
            self.mount(self._activity_turn)
        detail = self._activity_turn.add_activity(widget, category, describe)
        self._activity_details[widget] = detail

    def _remove_activity(self, widget: Widget) -> None:
        detail = self._activity_details.pop(widget, None)
        if detail is not None:
            detail.turn.remove_item(detail)
        else:
            widget.remove()

    def _refresh_activity(self, widget: Widget) -> None:
        if detail := self._activity_details.get(widget):
            if detail.describe().state == "waiting":
                detail.collapsed = False
                detail.turn.expanded = True
                detail.turn._visibility()
            detail.refresh_title()
            detail.turn.refresh_summary()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle the action owned by an assistant-bubble footer button."""
        if not (
            event.button.has_class("assistant-copy")
            or event.button.has_class("assistant-display")
        ):
            return
        bubble = event.button.parent
        while bubble is not None and not isinstance(bubble, AssistantBubble):
            bubble = bubble.parent
        if bubble is None:
            return
        event.stop()
        if event.button.has_class("assistant-copy"):
            self.app.copy_to_clipboard(bubble.text)
            bubble.show_copied()
        else:
            bubble.toggle_display()

    def _scroll_update(self, virtual_size: Size) -> None:
        # Native layout clamps offsets when previews shrink or rewrap. That is
        # not a manual scroll and must retain the selected activity and follow flag.
        scrolling = self._programmatic_tail_scroll
        self._programmatic_tail_scroll = True
        try:
            super()._scroll_update(virtual_size)
        finally:
            self._programmatic_tail_scroll = scrolling
        # Textual can resize a visible log during a scroll reflow without
        # delivering Resize. Check the final viewport after layout settles.
        if self._last_region_size is not None and self.outer_size != self._last_region_size:
            self.call_after_refresh(self._sync_viewport_size)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Pause or resume tail-following when the user moves the viewport."""
        super().watch_scroll_y(old_value, new_value)
        if not self._programmatic_tail_scroll and not self._layout_resize_pending():
            self.follow_tail = self.is_vertical_scroll_end
            self._activity_scroll_target = None

    def watch_scroll_target_y(self, old_value: float, new_value: float) -> None:
        """Pause before an animated manual scroll starts moving the viewport."""
        if (
            not self._programmatic_tail_scroll
            and not self._layout_resize_pending()
            and new_value < self.max_scroll_y
        ):
            self.follow_tail = False
            self._activity_scroll_target = None

    def on_resize(self, _event: Resize) -> None:
        """Preserve tail anchoring when surrounding panels resize the transcript."""
        self._sync_viewport_size()

    def _sync_viewport_size(self) -> None:
        if self._last_region_size == self.outer_size:
            return
        self._last_region_size = self.outer_size
        if self.follow_tail:
            self._scroll_to_end()
            return
        self.scroll_to(y=self.scroll_y, animate=False, force=True, immediate=True)

    def resume_tail_following(self) -> None:
        """Resume following new output and move to the current transcript end."""
        self._activity_scroll_target = None
        self.follow_tail = True
        self._apply_tail_scroll()
        self._scroll_to_end()

    def _layout_resize_pending(self) -> bool:
        """Return whether Textual is applying a new outer size to the transcript."""
        return self._last_region_size is not None and self.region.size != self._last_region_size

    def startup(self, *, model_name: str, session_id: str, workspace: str) -> None:
        """Show session metadata when the app opens."""
        self._startup_loading = False
        text = splash_text(model_name=model_name, session_id=session_id, workspace=workspace)
        if self._startup_block is None:
            self._startup_block = self._add_block("mira", text, "message startup")
            return
        self._style_block(self._startup_block, title="mira", classes="message startup")
        self._startup_block.update(text)
        self._scroll_to_end()

    def append_splash(self, *, model_name: str, session_id: str, workspace: str) -> Static:
        """Append a fresh splash without changing the owned startup block."""
        text = splash_text(model_name=model_name, session_id=session_id, workspace=workspace)
        block = self._add_block("mira", text, "message startup")
        return block

    def startup_loading(self, *, workspace: str, state: str = "starting") -> None:
        """Show a startup splash before the session is ready."""
        self._startup_loading = True
        self._startup_workspace = workspace
        self._startup_state = state
        text = loading_splash_text(
            workspace=workspace,
            state=state,
            frame=SPINNER_FRAMES[self._startup_spinner_index],
        )
        if self._startup_block is None:
            self._startup_block = self._add_block("mira", text, "message startup")
            return
        self._startup_block.update(text)
        self._scroll_to_end()

    def startup_progress(self, state: str) -> None:
        """Update the startup splash status line."""
        if self._startup_block is None:
            self.startup_loading(workspace=self._startup_workspace or ".", state=state)
            return
        self._startup_state = state
        self.startup_loading(workspace=self._startup_workspace, state=state)

    def show_mcp_activity(self, snapshot: dict[str, Any]) -> None:
        """Mount or update one runtime-only MCP lifecycle batch."""
        batch_id = str(snapshot.get("batch_id") or "")
        if not batch_id:
            return
        cell = self._mcp_activity_widgets.get(batch_id)
        if cell is None:
            cell = MCPActivityCell(snapshot)
            self._mcp_activity_widgets[batch_id] = cell
            self.mount(cell)
        else:
            cell.update_snapshot(snapshot)
        self._scroll_to_end()

    def tick_mcp_activity(self) -> None:
        """Advance active MCP spinners and elapsed startup clocks."""
        for cell in self._mcp_activity_widgets.values():
            cell.tick()

    def user_message(self, text: str, *, planning: bool = False) -> None:
        """Append a submitted user message."""
        self._reset_delegation_group()
        title = "you (plan)" if planning else "you"
        self._add_block(title, team_message_text(text) if self.team_enabled else Text(text), "message user")

    def timestamped_user_message(
        self, text: str, *, planning: bool = False, created_at: str = "",
        frontend_event: MessageEvent | None = None,
    ) -> None:
        """Append a persisted user message with its session timestamp."""
        self._reset_delegation_group()
        title = "you (plan)" if planning else "you"
        # The native recruitment prompt is the teammate session's only recorded
        # user event. Later human inputs arrive as addressed mail.
        assignment = bool(self.inspector_sender and self.inspector_sender != LEAD)
        if assignment:
            title = f"{LEAD} · Assignment"
        body = team_message_text(text) if self.team_enabled or self.inspector_sender else Text(text)
        block = self._add_block(title, body, "message user", created_at=created_at)
        if assignment:
            block.styles.border = ("solid", LEAD_COLOR)
        if frontend_event is not None:
            block.frontend_event = frontend_event

    def assistant_message(self, text: str, *, created_at: str = "", sender: str = "assistant") -> None:
        """Append a completed assistant message."""
        self._add_assistant_block(text, created_at=created_at, sender=sender)

    def team_message(self, entry: dict) -> None:
        message_id = entry["id"]
        if message_id in self._team_bubbles:
            if not self.inspector_sender:
                self.update_team_delivery(entry)
            return
        if self.inspector_sender:
            if anchor := entry.get("after_call"):
                turn_id, origin = anchor
                call_id = self.transcript_call_id(turn_id, origin)
                active = self._activity_turn
                if (f"id:{call_id}" not in self._tool_blocks and
                        (self._restoring or (active and active.turn_id == turn_id))):
                    self._after_call[call_id].append(entry)
                    return
            label = {"result": "Assignment result", "work": "Shared work"}.get(entry["kind"])
            title = entry["sender"]
            if label:
                title += f" · {label}"
            # A notice stays visible inside the active turn, ahead of subsequent
            # replies, without splitting the turn or closing its tool activity.
            block = self._add_block(title, team_message_text(entry["content"]), "message team-incoming",
                                    created_at=entry["created_at"])
            if "sender_key" in entry:
                color = identity_color(entry["sender_key"], entry["sender_index"])
                if color:
                    block.styles.border = ("solid", color)
                elif entry["sender_key"] == "human":
                    block.add_class("user")
            block.team_message_id = message_id
            self._team_bubbles[message_id] = block
            return
        sender, recipient, content = entry["sender"], entry["recipient"], entry["content"]
        if "deliveries" in entry:
            block = self._add_block(sender, team_message_text(content), "message user", created_at=entry["created_at"])
        else:
            mention = rf"(?<![\w@-])@(?ai:{re.escape(recipient)})(?![\w-])"
            if entry["state"] == "board-only" and recipient == "You":
                body = f"Progress — {content}" if entry.get("progress") else content
            else:
                body = content if re.search(mention, content) else f"@{recipient} {content}"
            preview = None
            source = self._team_bubbles.get(entry.get("reply_to"))
            if isinstance(source, AssistantBubble):
                preview = ReplyPreview(source.team_sender, source.team_content, lambda: self._jump_to_reply(source))
            block = self._add_assistant_block(body, created_at=entry["created_at"], sender=sender,
                                              team_color=identity_color(entry["sender_key"], entry["sender_index"]),
                                              preview=preview)
            block.team_sender = sender
            block.team_content = content
        block.team_message_id = message_id
        self._team_bubbles[message_id] = block
        self.update_team_delivery(entry)

    def _jump_to_reply(self, source: Widget) -> None:
        if source.is_attached:
            self.pause_activity()
            self.scroll_to_widget(source, top=True, animate=False, force=True)
            source.add_class("reply-source")
            self.set_timer(1.5, lambda: source.remove_class("reply-source"))

    def _flush_team_mail(self, call_id: str | None = None) -> None:
        for key in ([call_id] if call_id else list(self._after_call)):
            for entry in self._after_call.pop(key, ()):
                self.team_message({**entry, "after_call": None})

    def update_team_delivery(self, entry: dict) -> None:
        block = self._team_bubbles.get(entry["id"])
        if block is None:
            return
        if (entry["state"] == "board-only" and entry["recipient"] == "You"
                and not entry.get("progress") and block.text != entry["content"]):
            block.update(entry["content"])

    def team_notice(self, event: dict, owner_id: str, *, waiting: bool = False) -> None:
        metadata = event["metadata"]
        if "team_assignment" in metadata or "team_board" in metadata:
            if event["id"] in self._team_notices:
                return
            if "team_board" in metadata:
                content = Static(task_board_table(metadata["team_board"]), classes="team-task-board")
                title = event["text"]
            else:
                content = Static(metadata["team_assignment"], markup=False)
                title = f"✓ {event['text']}"
            disclosure = Collapsible(content, title=title, classes="message info tool-args-collapsible")
            disclosure.border_title = "info"
            if timestamp := timestamp_text(event["created_at"]):
                disclosure.border_subtitle = escape(timestamp)
            self._team_notices[event["id"]] = disclosure
            self.mount(disclosure)
            self._scroll_to_end()
            return
        if (block := self._team_notices.get(event["id"])) is None:
            block = TeamNotice(owner_id, metadata["team_member_id"])
            if timestamp := timestamp_text(event["created_at"]):
                block.border_subtitle = escape(timestamp)
            self._team_notices[event["id"]] = block
            self.mount(block)
            self._scroll_to_end()
        block.update(metadata["waiting"] if waiting else event["text"])

    def team_mode_notice(self, event: dict, owner_id: str) -> None:
        if event["metadata"]["team_mode"]:
            self.system_message(event["text"], kind="info", created_at=event["created_at"])
        else:
            self.team_notice({**event, "metadata": {"team_member_id": LEAD},
                              "text": event["text"] + " Open Lead history."}, owner_id)

    def steering_message(
        self, message_id: str, text: str, status: str, *, created_at: str = "",
        cancel: Callable[[], bool] | None = None,
    ) -> Static:
        label = {
            "pending": "pending", "incorporated": "incorporated",
            "undelivered": "undelivered", "cancelled": "cancelled",
            "unconfirmed": "delivery unconfirmed",
        }.get(status, status)
        title = f"steer · {label}"
        block = self._steering_blocks.get(message_id)
        if block is None:
            # Keep any response already in progress inside the preceding Activity.
            if self._activity_turn is not None and not self._activity_turn.is_attached:
                self.mount(self._activity_turn)
            body = team_message_text(text) if self.team_enabled or self.inspector_sender else Text(text)
            block = SteeringBubble(body, cancel)
            block.border_title = title
            if timestamp := timestamp_text(created_at):
                block.border_subtitle = escape(timestamp)
            self.mount(block)
            self._scroll_to_end()
            self._steering_blocks[message_id] = block
        else:
            block.border_title = title
            if status != "pending":
                block.hide_cancel()
        return block

    def steering_handoff(self, message_ids: tuple[str, ...]) -> None:
        for message_id in message_ids:
            if (block := self._steering_blocks.get(message_id)) is not None:
                block.hide_cancel()

    def steering_boundary(self, identity: str, notices: tuple[str, ...] = ()) -> None:
        """Close one Activity segment and retain the same logical turn."""
        self.finish_stream_phase()
        self.hide_waiting()
        previous = self._activity_turn
        if previous is not None:
            previous.finish()
            self._turns[f"{previous.turn_id}:{identity}"] = self._turns.pop(previous.turn_id)
            self._activity_turn = None
        for text in notices:
            self._add_block("info · subagent steering", Text(text), "message info")
        if previous is not None:
            self.begin_turn(previous.turn_id, historical=self._restoring)

    def workflow_started(
        self,
        workflow_id: str,
        workflow_name: str,
    ) -> WorkflowTreeBubble:
        """Mount one transcript-owned live Workflow tree."""
        self.finish_stream_phase()
        bubble = WorkflowTreeBubble(workflow_id, workflow_name)
        self._workflow_bubbles[workflow_id] = bubble
        self._mount_workflow(bubble)
        self._scroll_to_end()
        return bubble

    def restore_workflow(self, snapshot: dict[str, Any]) -> WorkflowTreeBubble:
        """Mount one frozen Workflow tree from its normalized session event."""
        self.finish_stream_phase()
        bubble = WorkflowTreeBubble.from_snapshot(snapshot)
        self._workflow_bubbles[bubble.workflow_id] = bubble
        self._mount_workflow(bubble)
        self._scroll_to_end()
        return bubble

    def _mount_workflow(self, bubble: WorkflowTreeBubble) -> None:
        self._mount_activity(bubble, "Workflows", lambda: ActivityLabel(
            "workflow", bubble.workflow_name,
            "waiting" if bubble.status == "RUNNING" and any(
                task.status == "WAITING" for task in bubble.task_views.values()
            ) else {"RUNNING": "running", "WAITING": "waiting", "ERROR": "failed",
             "CANCELLED": "cancelled", "INTERRUPTED": "interrupted"}.get(bubble.status, "completed"),
            bubble.duration_ms,
        ))

    def workflow_task_started(
        self,
        workflow_id: str,
        task_id: str,
        name: str,
        step: int,
        input_state: Any,
    ) -> WorkflowTaskView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        view = bubble.start_task(task_id, name, step, input_state)
        self._scroll_to_end()
        return view

    def workflow_task_waiting(
        self,
        workflow_id: str,
        task_id: str,
    ) -> WorkflowTaskView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        view = bubble.wait_task(task_id)
        self._refresh_activity(bubble)
        return view

    def workflow_task_resumed(
        self,
        workflow_id: str,
        task_id: str,
    ) -> WorkflowTaskView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        view = bubble.resume_task(task_id)
        self._refresh_activity(bubble)
        return view

    def workflow_task_finished(
        self,
        workflow_id: str,
        task_id: str,
        *,
        status: str,
        error: str,
        result: Any,
        result_available: bool,
    ) -> WorkflowTaskView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        return bubble.finish_task(
            task_id,
            status=status,
            error=error,
            result=result,
            result_available=result_available,
        )

    def workflow_agent_started(
        self,
        workflow_id: str,
        task_id: str,
        inspection_id: str,
        name: str,
        task_input: str,
        *,
        resumed: bool,
    ) -> WorkflowAgentView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        view = bubble.start_agent(
            task_id,
            inspection_id,
            name,
            task_input,
            resumed,
        )
        self._scroll_to_end()
        return view

    def workflow_agent_waiting(
        self,
        workflow_id: str,
        inspection_id: str,
    ) -> WorkflowAgentView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        return bubble.wait_agent(inspection_id) if bubble is not None else None

    def workflow_agent_finished(
        self,
        workflow_id: str,
        inspection_id: str,
        *,
        status: str,
        result: str,
        error: str,
    ) -> WorkflowAgentView | None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is None:
            return None
        return bubble.finish_agent(
            inspection_id,
            status=status,
            result=result,
            error=error,
        )

    def workflow_finished(
        self,
        workflow_id: str,
        final_state: Any,
        *,
        available: bool,
    ) -> None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is not None:
            bubble.complete(final_state, available=available)
            self._refresh_activity(bubble)
            self._scroll_to_end()

    def workflow_cancelled(self, workflow_id: str, error: str = "") -> None:
        bubble = self._workflow_bubbles.get(workflow_id)
        if bubble is not None:
            bubble.cancel(error)
            self._refresh_activity(bubble)

    def workflow_task_view(
        self,
        workflow_id: str,
        task_id: str,
    ) -> WorkflowTaskView | None:
        """Return one process-local task view for live Inspector refresh."""
        bubble = self._workflow_bubbles.get(workflow_id)
        return bubble.task_views.get(task_id) if bubble is not None else None

    def workflow_value(
        self,
        title: str,
        value: Any = None,
        *,
        frozen: dict[str, str] | None = None,
    ) -> WorkflowValueBubble:
        """Mount one retained Workflow object with its own Copy action."""
        self.finish_stream_phase()
        bubble = WorkflowValueBubble(title, value, frozen=frozen)
        self.mount(bubble)
        self._scroll_to_end()
        return bubble

    def workflow_agent_summary(self, agent: WorkflowAgentView) -> None:
        """Render a read-only agent summary using the subagent bubble language."""
        text = Text()
        if agent.task:
            text.append("request: ", style="bold cyan")
            text.append(self.truncate(agent.task))
            text.append("\n")
        text.append("status: ", style="bold cyan")
        if agent.status == "RUNNING":
            text.append("RUNNING", style="bold yellow")
        elif agent.status == "WAITING":
            text.append("WAITING", style="bold yellow")
        elif agent.status == "CANCELLED":
            text.append("CANCELLED", style="bold yellow")
        elif agent.status == "ERROR":
            text.append("ERROR", style="bold red")
        else:
            text.append("DONE", style="bold green")
        output = agent.error or agent.result
        if output:
            text.append("\n\noutput:\n", style="bold cyan")
            text.append(self.truncate_multiline(output), style="dim")
        self._add_block(
            f"subagent - {agent.name}",
            text,
            "message subagent",
        )

    def restore_session(
        self, session: dict[str, Any], *, team_board: tuple[dict, ...] = (),
        pending_requests: frozenset[str] = frozenset(), live_turn_id: str = "", stream_event_id: int = 0,
        cancel_steering: Callable[[str], Callable[[], bool] | None] | None = None,
    ) -> None:
        """Replay persisted visible session events."""
        self.finish_main()
        self._restoring = True
        retained = session.get("current_plan")
        retained_id = str(retained.get("id") or "") if isinstance(retained, dict) else ""
        retained_goal = session.get("current_goal")
        retained_goal_id = str(retained_goal.get("id") or "") if isinstance(retained_goal, dict) else ""
        events = session.get("events", ())
        board = BoardReplay(team_board, events)
        notices = {item.get("message_id"): item["text"] for item in events
                   if item["type"] == "steering_notice" and item.get("status") == "incorporated"}
        for event in events:
            created_at = str(event.get("created_at") or "")
            for entry in board.through(created_at):
                self.team_message(entry)
            turn_id = str(event.get("turn_id") or "")
            self._activity_turn = None
            event_type = event["type"]
            # Human bubbles and board references stand alone, even when the
            # corresponding execution is being replayed in a different log.
            if turn_id and event_type not in {"user", "team_message"}:
                self.begin_turn(turn_id, historical=True)
            stream_open = stream_event_id and event["id"] == stream_event_id
            if event_type == "team_message":
                if entry := board.entries.get(event.get("message_id")):
                    self.team_message(entry)
            elif event_type == "user":
                self.timestamped_user_message(event["text"], planning=event.get("mode") == "planning", created_at=created_at)
            elif event_type == "steering":
                message_id = str(event.get("message_id") or event["id"])
                self.steering_message(
                    message_id, event["text"], event["status"], created_at=created_at,
                    cancel=cancel_steering(message_id) if cancel_steering and event["status"] == "pending" else None,
                )
            elif event_type == "steering_boundary":
                messages = event.get("message_ids", ())
                self.steering_boundary(str(event["id"]), tuple(notices[key] for key in messages if key in notices))
            elif event_type == "assistant":
                coordination = event.get("team_coordination")
                if stream_open:
                    self.text_delta(event["text"], created_at=created_at)
                elif not (coordination and event["text"].strip() in TEAM_COORDINATION_RESPONSES):
                    sender = self.inspector_sender or (LEAD if coordination else "assistant")
                    self.assistant_message(event["text"], created_at=created_at, sender=sender)
            elif event_type == "reasoning":
                text = str(event.get("text") or "")
                if stream_open:
                    self.reasoning_delta(text, created_at=created_at)
                elif text.strip():
                    self._add_block("thinking", Text(text), "message reasoning", created_at=created_at)
            elif event_type == "tool_call":
                self.tool_call(
                    event["name"],
                    event.get("args", {}),
                    call_id=self.transcript_call_id(turn_id, str(event.get("call_id") or "")),
                    created_at=created_at,
                    start_timing=bool(live_turn_id and turn_id == live_turn_id and not event.get("status")),
                    terminal_status=str(event.get("status") or ""),
                    duration_ms=event.get("duration_ms"),
                    origin_event_id=int(event.get("id") or 0),
                )
            elif event_type == "tool_result":
                callback = self.tool_error if event.get("status") == "error" else self.tool_result
                callback(
                    event["name"],
                    event["output"],
                    call_id=self.transcript_call_id(turn_id, str(event.get("call_id") or "")),
                    created_at=created_at,
                    duration_ms=event.get("duration_ms"),
                )
            elif event_type == "subagent":
                if event.get("status") == "DONE":
                    self.subagent_finished(
                        event["name"],
                        event.get("output", ""),
                        event.get("task_input", ""),
                        origin=str(event.get("origin") or ""),
                        created_at=created_at,
                    )
                elif event.get("status") == "CANCELLED":
                    self.subagent_cancelled(
                        event["name"],
                        event.get("output", ""),
                        event.get("task_input", ""),
                        origin=str(event.get("origin") or ""),
                        created_at=created_at,
                    )
                else:
                    self.subagent_started(
                        event["name"],
                        event.get("task_input", ""),
                        origin=str(event.get("origin") or ""),
                        created_at=created_at,
                    )
            elif event_type == "workflow":
                self.timestamped_user_message(
                    event["command"],
                    created_at=created_at,
                )
                self.restore_workflow(event)
            elif event_type == "compaction":
                self._add_block("session compacted", self._compaction_text(event), "message summary", created_at=created_at)
            elif event_type == "plan":
                event_plan = event["plan"]
                plan_id = str(event_plan.get("id") or "")
                is_current = bool(retained_id and plan_id == retained_id)
                event_status = str(event.get("status") or "resolved")
                if event_status in {"closed", "cleared"}:
                    continue
                is_actionable = is_current and event_status not in {
                    "cleared",
                    "closed",
                    "completed",
                    "revision requested",
                    "superseded",
                }
                self.present_plan(
                    retained if is_current else event_plan,
                    active=is_actionable,
                    status=(
                        str(retained.get("status") or "proposed")
                        if is_current
                        else event_status
                    ),
                    created_at=created_at,
                )
            elif event_type == "goal":
                event_goal = event["goal"]
                goal_id = str(event_goal.get("id") or "")
                is_current = bool(retained_goal_id and goal_id == retained_goal_id)
                event_status = str(event.get("status") or "resolved")
                if event_status in {"closed", "cleared"}:
                    continue
                is_actionable = is_current and event_status not in {
                    "cleared", "closed", "revision requested", "superseded"
                }
                self.present_goal(
                    retained_goal if is_current else event_goal,
                    active=is_actionable,
                    status=str(retained_goal.get("status") or "proposed") if is_current else event_status,
                    created_at=created_at,
                )
            elif event_type == "rubric":
                self.rubric_evaluation_finished(
                    event["evaluation"],
                    int(event.get("max_iterations") or 1),
                    created_at=created_at,
                )
            elif event_type == "correction":
                self.correction(event, created_at=created_at)
            elif event_type in {"info", "system_error", "interrupted"}:
                if event_type == "info" and "team_mode" in event.get("metadata", {}):
                    self.team_mode_notice(event, session["id"])
                    continue
                if event_type == "info" and (metadata := event.get("metadata", {})).get("team_member_id"):
                    self.team_notice(event, session["id"], waiting=metadata.get("request_id") in pending_requests)
                    continue
                kind = {"info": "info", "system_error": "error", "interrupted": "warning"}[event_type]
                self.system_message(event["text"], kind=kind, created_at=created_at)
                if self._activity_turn is not None and event_type != "info":
                    self._activity_turn.state = "failed" if event_type == "system_error" else "interrupted"
        for entry in board.unlinked:
            self.team_message(entry)
        self._flush_team_mail()
        for turn_id, turn in self._turns.items():
            if turn_id != live_turn_id:
                turn.finish(turn.state)
        self._activity_turn = None
        self._restoring = False
        if live_turn_id:
            self.begin_turn(live_turn_id)

    def has_tool_origin(self, event_id: int) -> bool:
        return any(block.get("origin_event_id") == event_id for block in self._tool_blocks.values())

    def transcript_call_id(self, turn_id: str, call_id: str) -> str:
        if self.inspector_sender and turn_id and call_id:
            return f"{turn_id}:{call_id}"
        return call_id

    def reasoning_delta(self, delta: str, *, created_at: str = "") -> None:
        """Append streamed reasoning text to the current reasoning block."""
        cleaned = re.sub(r"</?[^>]+>", "", delta)
        if not cleaned.strip() and not self._reasoning_text:
            return
        self.hide_waiting()
        self._close_assistant_phase()

        if self._reasoning_block is None:
            self._reasoning_text = ""
            self._reasoning_block = self._add_block("thinking", Text(""), "message reasoning", created_at=created_at)
        elif created_at:
            self._style_block(self._reasoning_block, title="thinking", classes="message reasoning", created_at=created_at)

        self._reasoning_text += cleaned
        self._reasoning_block.update(Text(self._reasoning_text))
        self._refresh_activity(self._reasoning_block)
        self._scroll_to_end()

    def text_delta(self, delta: str, *, created_at: str = "") -> None:
        """Append streamed assistant text to the current response block."""
        if not self._assistant_text:
            delta = re.sub(r"^\s*\n+\s*", "", delta)
            if not delta.strip():
                return
        if not delta:
            return
        self.hide_waiting()
        self._close_reasoning_phase()

        if self._assistant_block is None:
            self._assistant_text = ""
            sender = self.inspector_sender or "assistant"
            self._assistant_block = self._add_assistant_block("", created_at=created_at, sender=sender)

        self._assistant_text += delta
        self._assistant_block.update(self._assistant_text)
        self._scroll_to_end()

    def correction(self, event: dict[str, Any], *, created_at: str = "") -> None:
        """Append a technical correction bubble after rejected assistant prose."""
        self.hide_waiting()
        self._close_assistant_phase()
        self._close_reasoning_phase()
        self._add_block(
            correction_title(event),
            Text(correction_text(event)),
            "message correction",
            created_at=created_at,
        )

    def finish_main(self) -> None:
        """Close the current streamed blocks so the next turn starts fresh."""
        self._close_assistant_phase()
        self._close_reasoning_phase()

    def finish_stream_phase(self) -> None:
        """Close the current model-message phase without ending the turn."""
        self._close_assistant_phase()
        self._close_reasoning_phase()

    def _close_assistant_phase(self) -> None:
        self._assistant_block = None
        self._assistant_text = ""

    def _close_reasoning_phase(self) -> None:
        previous = self._reasoning_block
        self._reasoning_block = None
        self._reasoning_text = ""
        if isinstance(previous, TranscriptPreview):
            previous.tail = False
            previous._project()
        if previous is not None:
            self._refresh_activity(previous)

    def finish_turn(self, *, cancelled: bool = False, tool_status: str = "cancelled") -> None:
        """Close live turn state without clearing persisted transcript history."""
        self.finish_main()
        self.hide_waiting()
        self._discard_delegation_draft()
        if cancelled:
            self.subagents_cancelled()
            self._discard_tool_drafts()
            self.stop_live_tools(tool_status)
            self._cancel_compaction()
            self._reset_delegation_group()
        if self._activity_turn is not None:
            self._flush_team_mail()
            self._activity_turn.finish(tool_status if cancelled else "completed")
            self._activity_turn = None

    def discard_reasoning(self) -> None:
        """Remove the current streamed reasoning block."""
        if self._reasoning_block is not None:
            self._remove_activity(self._reasoning_block)
        self._reasoning_block = None
        self._reasoning_text = ""
        self._scroll_to_end()

    def system_message(
        self, text: str, *, kind: str = "system", created_at: str = "", transient: bool = False,
    ) -> Static | TranscriptPreview:
        """Append a notification with its transcript styling."""
        self.finish_stream_phase()
        kind = "info" if kind == "system" else kind
        title = "mira" if kind == "startup" else kind
        return self._add_block(title, Text(text), f"message {kind}", created_at=created_at, transient=transient)

    def command_output(self, renderable: Any) -> None:
        """Append command output, including Rich renderables such as tables."""
        self.finish_stream_phase()
        self._add_block("output", renderable, "message command")

    def compaction_started(self) -> None:
        """Show that DeepAgents is compacting conversation context."""
        self.hide_waiting()
        self.finish_main()
        self._compaction_running = True
        text = self._render_compaction()
        if self._compaction_block is None:
            self._compaction_block = self._add_block("mira", text, "message status")
        else:
            self._compaction_block.update(text)
            self._scroll_to_end()

    def compaction_finished(self, message: str = "", *, success: bool = True) -> None:
        """Mark the compaction status as complete."""
        if self._compaction_block is None:
            return
        self._compaction_running = False
        message = message or ("context compacted" if success else "context compaction interrupted")
        self._compaction_block.update(Text(message, style="bold green" if success else "dim"))
        self._compaction_block = None
        self._scroll_to_end()

    def tick_compaction(self) -> None:
        """Advance the spinner on an active compaction status."""
        if self._compaction_block is None or not self._compaction_running:
            return
        self._compaction_spinner_index = (self._compaction_spinner_index + 1) % len(SPINNER_FRAMES)
        self._compaction_block.update(self._render_compaction())
        self._scroll_to_end()

    def tool_call(
        self,
        name: str,
        args: Any,
        call_id: str = "",
        *,
        created_at: str = "",
        start_timing: bool = True,
        terminal_status: str = "",
        duration_ms: int | None = None,
        origin_event_id: int = 0,
    ) -> None:
        """Append a coordinator-level tool call in transcript order."""
        self.hide_waiting()
        self.finish_main()
        key = self._tool_update_key(name, call_id)
        block = self._tool_blocks.get(key)
        if block is None:
            widget = self._add_tool_block(name, args, created_at=created_at)
            block = {
                "name": name,
                "args": args,
                "result": "",
                "widget": widget,
                "draft": False,
                "is_error": False,
                "started_at": time.monotonic() if start_timing else None,
                "duration_ms": duration_ms,
                "terminal_status": terminal_status,
                "terminal": bool(terminal_status),
                "frame": 0,
                "origin_event_id": origin_event_id,
            }
            self._tool_blocks[key] = block
            self._tool_name_queues[name].append(key)
        else:
            block["name"] = name
            block["args"] = args
            block["draft"] = False
            if (
                start_timing and not terminal_status
                and block.get("terminal_status") in {"cancelled", "interrupted"}
            ):
                block["terminal_status"] = ""
                block["duration_ms"] = None
                block["started_at"] = time.monotonic()
                block["terminal"] = False
            if terminal_status in {"cancelled", "interrupted"}:
                block["terminal_status"] = terminal_status
                block["duration_ms"] = duration_ms
                block["terminal"] = True
            if origin_event_id:
                block["origin_event_id"] = origin_event_id

        pending_found, pending, pending_is_error, pending_duration_ms = self._take_pending_tool_result(
            name,
            call_id,
        )
        if pending_found:
            block["result"] = pending
            block["is_error"] = pending_is_error
            block["terminal"] = True
            self._finish_tool_timing(block, pending_duration_ms)
        self._update_tool_block(key)
        if self.inspector_sender and call_id:
            self._flush_team_mail(call_id)

    def tool_call_updated(
        self,
        name: str,
        args: Any,
        call_id: str = "",
        *,
        created_at: str = "",  # noqa: ARG002
    ) -> None:
        """Replace the args on an existing edited approval call."""
        key = f"id:{call_id}" if call_id else self._next_open_tool_key(name)
        if key is None or key not in self._tool_blocks:
            self.tool_call(name, args, call_id=call_id)
            return
        block = self._tool_blocks[key]
        original_name = str(block.get("name") or "tool")
        if original_name != name:
            original_queue = self._tool_name_queues.get(original_name)
            if original_queue and key in original_queue:
                original_queue.remove(key)
            self._tool_name_queues.setdefault(name, []).append(key)
        block["name"] = name
        block["args"] = args
        block["draft"] = False
        self._update_tool_block(key)

    def tool_call_approval_resolved(self, name: str, call_id: str = "") -> None:
        """Mark an unchanged approval as consumed for idless edit matching."""
        if call_id:
            block = self._tool_blocks.get(f"id:{call_id}")
            if block is not None:
                block["approval_updated"] = True
            return
        self._next_open_tool_key(name)

    def tool_call_delta(self, name: str, args: Any, call_id: str = "") -> None:
        """Create or update a live draft of a streamed tool call."""
        self.hide_waiting()
        self.finish_main()
        key = self._tool_update_key(name, call_id)
        block = self._tool_blocks.get(key)
        if block is None:
            widget = self._add_tool_block(name, args, draft=True)
            block = {
                "name": name,
                "args": args,
                "result": "",
                "widget": widget,
                "draft": True,
                "is_error": False,
                "started_at": time.monotonic(),
                "duration_ms": None,
                "terminal_status": "",
                "terminal": False,
                "frame": 0,
            }
            self._tool_blocks[key] = block
            self._tool_name_queues[name].append(key)
        else:
            block["name"] = name
            block["args"] = args
            block["draft"] = True
        self._update_tool_block(key)

    def tool_result(
        self,
        name: str,
        result: str,
        call_id: str = "",
        *,
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Append a coordinator-level tool result in transcript order."""
        self.hide_waiting()
        self.finish_main()
        key = self._resolve_tool_key(name, call_id)
        if key is None:
            self._queue_pending_tool_result(
                name,
                result,
                call_id,
                created_at=created_at,
                duration_ms=duration_ms,
            )
            return
        block = self._tool_blocks[key]
        block["result"] = result
        block["is_error"] = False
        block["draft"] = False
        block["terminal_status"] = ""
        block["terminal"] = True
        self._finish_tool_timing(block, duration_ms)
        self._update_tool_block(key)

    def tool_error(
        self,
        name: str,
        error: str,
        call_id: str = "",
        *,
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Attach a failed result to its coordinator-level tool call."""
        self.hide_waiting()
        self.finish_main()
        key = self._resolve_tool_key(name, call_id)
        if key is None:
            self._queue_pending_tool_result(
                name,
                error,
                call_id,
                created_at=created_at,
                is_error=True,
                duration_ms=duration_ms,
            )
            return
        block = self._tool_blocks[key]
        block["result"] = error
        block["is_error"] = True
        block["draft"] = False
        block["terminal_status"] = ""
        block["terminal"] = True
        self._finish_tool_timing(block, duration_ms)
        self._update_tool_block(key)

    def completed_tool_result(
        self,
        name: str,
        result: str,
        call_id: str = "",
        *,
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Update an existing tool block without disturbing active model output."""
        key = self._resolve_tool_key(name, call_id)
        if key is None:
            self._queue_pending_tool_result(
                name,
                result,
                call_id,
                created_at=created_at,
                duration_ms=duration_ms,
            )
            return
        block = self._tool_blocks[key]
        block["result"] = result
        block["is_error"] = False
        block["draft"] = False
        block["terminal_status"] = ""
        block["terminal"] = True
        self._finish_tool_timing(block, duration_ms)
        self._update_tool_block(key, scroll=False)

    def completed_tool_error(
        self,
        name: str,
        error: str,
        call_id: str = "",
        *,
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Update an existing tool block with a failure without disturbing model output."""
        key = self._resolve_tool_key(name, call_id)
        if key is None:
            self._queue_pending_tool_result(
                name,
                error,
                call_id,
                created_at=created_at,
                is_error=True,
                duration_ms=duration_ms,
            )
            return
        block = self._tool_blocks[key]
        block["result"] = error
        block["is_error"] = True
        block["draft"] = False
        block["terminal_status"] = ""
        block["terminal"] = True
        self._finish_tool_timing(block, duration_ms)
        self._update_tool_block(key, scroll=False)

    def tool_call_stopped(
        self,
        name: str,
        call_id: str = "",
        *,
        status: str = "cancelled",
        duration_ms: int | None = None,
    ) -> None:
        """Freeze one invoked tool that ended without a result."""
        if status not in {"cancelled", "interrupted"}:
            return
        key = f"id:{call_id}" if call_id else self._next_live_tool_key(name)
        if key is None or key not in self._tool_blocks:
            return
        block = self._tool_blocks[key]
        if block.get("result"):
            return
        block["draft"] = False
        block["terminal_status"] = status
        block["terminal"] = True
        self._finish_tool_timing(block, duration_ms)
        self._remove_tool_queue_key(name, key)
        self._update_tool_block(key, scroll=False)

    def stop_live_tools(self, status: str = "cancelled") -> None:
        """Freeze every promoted tool still owned by the ending turn."""
        if status not in {"cancelled", "interrupted"}:
            status = "interrupted"
        for key, block in list(self._tool_blocks.items()):
            if block.get("draft") or block.get("result") or block.get("duration_ms") is not None:
                continue
            if block.get("started_at") is None:
                continue
            block["terminal_status"] = status
            block["terminal"] = True
            self._finish_tool_timing(block, None)
            self._remove_tool_queue_key(str(block.get("name") or "tool"), key)
            self._update_tool_block(key, scroll=False)

    def delegation_started(self, calls: list[dict[str, Any]], *, created_at: str = "") -> None:
        """Append a compact task delegation summary."""
        new_calls = self._new_delegation_calls(calls)
        if not new_calls:
            return
        self._delegation_calls.extend(new_calls)
        text = self._render_delegation(self._delegation_calls, draft=False)
        if text is None:
            return

        self.hide_waiting()
        self.finish_main()
        if self._delegation_draft_block is not None:
            self._delegation_draft_block.update(text)
            self._scroll_to_end()
            self._delegation_block = self._delegation_draft_block
            self._delegation_draft_block = None
            return
        if self._delegation_block is not None:
            self._delegation_block.update(text)
            self._scroll_to_end()
            return
        self._delegation_block = self._add_block("task", text, "message delegation", created_at=created_at)

    def delegation_delta(self, calls: list[dict[str, Any]]) -> None:
        """Create or update a live draft of streamed task delegation input."""
        text = self._render_delegation(calls, draft=True)
        if text is None:
            self.hide_waiting()
            self.finish_main()
            placeholder = Text("preparing subagent tasks...")
            if self._delegation_draft_block is None:
                self._delegation_draft_block = self._add_block("info", placeholder, "message info")
                return
            self._style_block(self._delegation_draft_block, title="info", classes="message info")
            self._delegation_draft_block.update(placeholder)
            self._scroll_to_end()
            return

        self.hide_waiting()
        self.finish_main()
        if self._delegation_draft_block is None:
            self._delegation_draft_block = self._add_block("task", text, "message delegation")
            return
        self._style_block(self._delegation_draft_block, title="task", classes="message delegation")
        self._delegation_draft_block.update(text)
        self._scroll_to_end()

    def start_subagent_live(self) -> None:
        """Reset subagent state for a new delegation group."""
        self.discard_delegation_summary()
        self._subagent_blocks = {}
        self._subagent_widgets = {}
        self._subagent_aliases = {}

    def discard_delegation_summary(self) -> None:
        """Remove the current live delegation summary from the transcript."""
        blocks = [self._delegation_draft_block, self._delegation_block]
        removed = False
        for block in blocks:
            if block is None or (block not in self.children and block not in self._activity_details):
                continue
            self._remove_activity(block)
            removed = True
        self._reset_delegation_group()
        if removed:
            self._scroll_to_end()

    def stop_subagent_live(self) -> None:
        """Finalize subagent display."""
        for label in list(self._subagent_blocks):
            self._update_subagent(label)

    def subagents_cancelled(self) -> None:
        """Mark all running subagents as cancelled."""
        for label, block in list(self._subagent_blocks.items()):
            if block.get("status") == "RUNNING":
                block["status"] = "CANCELLED"
                self._update_subagent(label)

    def tick_subagents(self) -> None:
        """Advance the spinner on running subagents."""
        if not self.has_running_subagents():
            return

        self._subagent_spinner_index = (self._subagent_spinner_index + 1) % len(SPINNER_FRAMES)
        for label, block in self._subagent_blocks.items():
            if block.get("status") == "RUNNING":
                self._update_subagent(label)

    def has_running_subagents(self) -> bool:
        """Return whether a subagent is still running."""
        return any(block.get("status") == "RUNNING" for block in self._subagent_blocks.values())

    def subagent_label(self, subagent: Any) -> str:
        """Return a stable readable label for a subagent object."""
        key = id(subagent)
        if key not in self._subagent_labels:
            name = getattr(subagent, "name", "subagent")
            self._subagent_labels[key] = f"{name} [{self._next_suffix()}]"
        return self._subagent_labels[key]

    def subagent_started(
        self,
        subagent: str,
        task_input: str = "",
        *,
        origin: str = "",
        created_at: str = "",
    ) -> None:
        """Create or replace the block for a running subagent."""
        self.hide_waiting()
        self.finish_main()
        subagent = self._new_subagent_display_label(subagent)
        self._subagent_blocks[subagent] = {
            "request": task_input,
            "status": "RUNNING",
            "output": "",
            "origin": origin,
        }
        self._update_subagent(subagent, created_at=created_at)

    def subagent_request_updated(self, subagent: str, task_input: str) -> None:
        """Fill request text into an existing running subagent block."""
        if not task_input:
            return
        subagent = self._resolve_subagent_display_label(subagent, prefer_blank_request=True)
        block = self._subagent_blocks.get(subagent)
        if block is None:
            return
        if block.get("request"):
            return
        block["request"] = task_input
        block["origin"] = ""
        self._update_subagent(subagent)

    def subagent_finished(
        self,
        subagent: str,
        result: str = "",
        task_input: str = "",
        *,
        origin: str = "",
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Mark a subagent block as done and attach its final output."""
        self.hide_waiting()
        subagent = self._resolve_subagent_display_label(subagent, consume=True, create=True)
        block = self._subagent_blocks.setdefault(
            subagent,
            {
                "request": task_input,
                "status": "RUNNING",
                "output": "",
                "origin": origin,
            },
        )
        if task_input and not block.get("request"):
            block["request"] = task_input
        if origin and not block.get("origin"):
            block["origin"] = origin
        block["status"] = "DONE"
        block["output"] = result
        block["duration_ms"] = duration_ms
        self._update_subagent(subagent, created_at=created_at)

    def subagent_cancelled(
        self,
        subagent: str,
        result: str = "",
        task_input: str = "",
        *,
        origin: str = "",
        created_at: str = "",
        duration_ms: int | None = None,
    ) -> None:
        """Mark a subagent block as cancelled."""
        self.hide_waiting()
        subagent = self._resolve_subagent_display_label(subagent, consume=True, create=True)
        block = self._subagent_blocks.setdefault(
            subagent,
            {
                "request": task_input,
                "status": "RUNNING",
                "output": "",
                "origin": origin,
            },
        )
        if task_input and not block.get("request"):
            block["request"] = task_input
        if origin and not block.get("origin"):
            block["origin"] = origin
        block["status"] = "CANCELLED"
        block["output"] = result
        block["duration_ms"] = duration_ms
        self._update_subagent(subagent, created_at=created_at)

    def present_plan(
        self,
        plan: dict[str, Any],
        *,
        active: bool,
        status: str = "pending",
        created_at: str = "",
    ) -> None:
        """Append a structured plan bubble."""
        self.finish_main()
        plan_id = str(plan.get("id") or "")
        self.dismiss_plan(plan_id)
        bubble = PlanBubble(plan, active=active, status=status)
        if timestamp := timestamp_text(created_at):
            bubble.border_subtitle = escape(timestamp)
        self._mount_activity(bubble, "Plans", lambda: ActivityLabel(
            "plan", str(bubble.plan.get("title") or ""), "waiting" if bubble.active else "completed",
        ))
        if plan_id:
            self._plan_widgets[plan_id] = bubble
        self._scroll_to_end()
        if active:
            self.call_after_refresh(
                lambda: self.call_after_refresh(bubble._focus_implement)
            )

    def resolve_plan(self, plan_id: str, status: str) -> None:
        """Mark an existing plan bubble as resolved."""
        bubble = self._plan_widgets.get(plan_id)
        if bubble is not None:
            bubble.resolve(status)
            self._refresh_activity(bubble)
            self._scroll_to_end()
        self._release_artifact_tail_anchor("plan", plan_id)

    def dismiss_plan(self, plan_id: str) -> None:
        """Remove one Plan bubble from the visible transcript."""
        bubble = self._plan_widgets.pop(plan_id, None)
        if bubble is not None:
            self._remove_activity(bubble)
            self._scroll_to_end()

    def present_goal(
        self,
        value: dict[str, Any],
        *,
        active: bool,
        status: str = "pending",
        created_at: str = "",
    ) -> None:
        """Append a dedicated Goal bubble."""
        self.finish_main()
        goal_id = str(value.get("id") or "")
        self.dismiss_goal(goal_id)
        bubble = GoalBubble(value, active=active, status=status)
        if timestamp := timestamp_text(created_at):
            bubble.border_subtitle = escape(timestamp)
        self._mount_activity(bubble, "Goals", lambda: ActivityLabel(
            "goal", str(bubble.value.get("title") or ""), "waiting" if bubble.active else "completed",
        ))
        if goal_id:
            self._goal_widgets[goal_id] = bubble
        self._scroll_to_end()
        if active:
            self.call_after_refresh(
                lambda: self.call_after_refresh(bubble._focus_implement)
            )

    def resolve_goal(self, goal_id: str, status: str) -> None:
        """Mark an existing Goal bubble as resolved."""
        bubble = self._goal_widgets.get(goal_id)
        if bubble is not None:
            bubble.resolve(status)
            self._refresh_activity(bubble)
            self._scroll_to_end()
        self._release_artifact_tail_anchor("goal", goal_id)

    def dismiss_goal(self, goal_id: str) -> None:
        """Remove one Goal bubble from the visible transcript."""
        bubble = self._goal_widgets.pop(goal_id, None)
        if bubble is not None:
            self._remove_activity(bubble)
            self._scroll_to_end()

    def rubric_evaluation_started(
        self,
        run_id: str,
        pass_number: int,
        max_iterations: int,
        *,
        grader_model: str = "",
        phase: str = "verifying",
    ) -> None:
        """Record Rubric activity; the first phase event exposes its bubble."""
        self.finish_main()
        key = (run_id, pass_number)
        self._rubric_activity.setdefault(
            key,
            {
                "started_at": time.monotonic(),
                "grader_model": grader_model,
                "max_iterations": max_iterations,
                "phase": phase,
            },
        )

    def rubric_lifecycle_event(self, event: dict[str, Any]) -> None:
        """Project one nested verifier/grader event inside its Rubric bubble."""
        key = (
            str(event.get("grading_run_id") or ""),
            int(event.get("iteration") or 0) + 1,
        )
        event_type = str(event.get("type") or "")
        if event_type == "rubric_verification_start":
            widget = self._ensure_verifier_bubble(
                key,
                inspection_id=str(event.get("inspection_id") or ""),
            )
            widget.start(str(event.get("inspection_id") or ""))
        elif event_type == "rubric_tool_start":
            self._ensure_verifier_bubble(key).tool_started(
                str(event.get("tool_call_id") or "")
            )
        elif event_type == "rubric_verification_end":
            self._ensure_verifier_bubble(key).finish(
                succeeded=bool(event.get("succeeded")),
                duration_ms=event.get("duration_ms"),
            )
        elif event_type == "rubric_grading_start":
            widget = self._ensure_grader_bubble(
                key,
                inspection_id=str(event.get("inspection_id") or ""),
            )
            widget.start(str(event.get("inspection_id") or ""))
        elif event_type == "rubric_grading_end":
            self._ensure_grader_bubble(key).finish(
                succeeded=bool(event.get("succeeded")),
                duration_ms=event.get("duration_ms"),
            )
        self._scroll_to_end()

    def tick_rubrics(self) -> None:
        """Advance live rubric spinners and elapsed clocks."""
        for key, activity in list(self._rubric_activity.items()):
            verifier = self._rubric_verifier_widgets.get(key)
            grader = self._rubric_grader_widgets.get(key)
            if verifier is not None:
                verifier.tick()
                self._refresh_activity(verifier)
            if grader is not None:
                grader.tick()
                self._refresh_activity(grader)

    def rubric_evaluations_cancelled(self) -> None:
        """Stop any rubric animations left active by an interrupted invocation."""
        for key in list(self._rubric_activity):
            verifier = self._rubric_verifier_widgets.get(key)
            grader = self._rubric_grader_widgets.get(key)
            if verifier is not None:
                verifier.interrupt()
                self._refresh_activity(verifier)
            if grader is not None:
                grader.interrupt()
                self._refresh_activity(grader)
        self._rubric_activity.clear()

    def rubric_evaluation_finished(
        self,
        evaluation: dict[str, Any],
        max_iterations: int,
        *,
        created_at: str = "",
    ) -> None:
        """Replace live rubric activity with a concise evaluation result."""
        pass_number = int(evaluation.get("iteration") or 0) + 1
        key = (str(evaluation.get("grading_run_id") or ""), pass_number)
        self._rubric_activity.pop(key, None)
        self._rubric_evaluations[key] = dict(evaluation)
        body = self._render_rubric(evaluation, max_iterations, include_heading=False)
        verifier_inspection_id = self._persisted_rubric_inspection_id(
            evaluation,
            "verifier",
        )
        verifier = self._ensure_verifier_bubble(
            key,
            inspection_id=verifier_inspection_id,
            evaluation=evaluation,
            max_iterations=max_iterations,
        )
        tools = evaluation.get("verifier_tools")
        verifier.set_tool_count(len(tools) if isinstance(tools, list) else 0)
        verifier.finish(
            succeeded=str(evaluation.get("verifier_status") or "complete") != "failed",
            duration_ms=evaluation.get("verifier_duration_ms"),
        )
        grader = None
        if (
            str(evaluation.get("verifier_status") or "complete") != "failed"
            or evaluation.get("grader_status")
        ):
            grader_inspection_id = self._persisted_rubric_inspection_id(
                evaluation,
                "grader",
            )
            grader = self._ensure_grader_bubble(
                key,
                inspection_id=grader_inspection_id,
                evaluation=evaluation,
                max_iterations=max_iterations,
            )
            grader.finish(
                succeeded=str(evaluation.get("grader_status") or "complete") != "failed",
                duration_ms=evaluation.get("grader_duration_ms"),
            )
            grader.set_result(body)
        if timestamp := timestamp_text(created_at):
            verifier.border_subtitle = escape(timestamp)
            if grader is not None:
                grader.border_subtitle = escape(timestamp)
        self._refresh_activity(verifier)
        if grader is not None:
            self._refresh_activity(grader)
        self._scroll_to_end()

    def _persisted_rubric_inspection_id(
        self,
        evaluation: dict[str, Any],
        phase: str,
    ) -> str:
        """Expose historical Inspect only when its durable transcript exists."""
        if self.subagent_runs_provider is None:
            return ""
        inspection_id = rubric_inspection_id(
            str(evaluation.get("grading_run_id") or ""),
            int(evaluation.get("iteration") or 0),
            phase,
        )
        try:
            run = next((run for run in self.subagent_runs_provider()
                        if run.get("inspection_id") == inspection_id), None)
        except Exception:
            return ""
        return inspection_id if run is not None else ""

    def rubric_evaluation_status(
        self,
        run_id: str,
        pass_number: int,
        status: str,
        max_iterations: int,
    ) -> None:
        """Reconcile a streamed verdict with the completed checkpoint status."""
        key = (run_id, pass_number)
        evaluation = self._rubric_evaluations.get(key)
        if evaluation is None:
            return
        evaluation["result"] = status
        widget = self._rubric_grader_widgets.get(key)
        if widget is not None:
            widget.set_result(
                self._render_rubric(evaluation, max_iterations, include_heading=False)
            )
            self._scroll_to_end()

    def _ensure_verifier_bubble(
        self,
        key: tuple[str, int],
        *,
        inspection_id: str = "",
        evaluation: dict[str, Any] | None = None,
        max_iterations: int | None = None,
    ) -> RubricVerifierBubble:
        widget = self._rubric_verifier_widgets.get(key)
        if widget is not None:
            widget.set_inspection_id(inspection_id)
            return widget
        activity = self._rubric_activity.get(key, {})
        widget = RubricVerifierBubble(
            key[0],
            key[1],
            max(1, int(max_iterations or activity.get("max_iterations") or 1)),
            inspection_id=inspection_id,
            grader_model=str(
                (evaluation or {}).get("grader_model")
                or activity.get("grader_model")
                or ""
            ),
        )
        self._mount_rubric(widget)
        self._rubric_verifier_widgets[key] = widget
        return widget

    def _ensure_grader_bubble(
        self,
        key: tuple[str, int],
        *,
        inspection_id: str = "",
        evaluation: dict[str, Any] | None = None,
        max_iterations: int | None = None,
    ) -> RubricGraderBubble:
        widget = self._rubric_grader_widgets.get(key)
        if widget is not None:
            widget.set_inspection_id(inspection_id)
            return widget
        activity = self._rubric_activity.get(key, {})
        grader_model = str(
            (evaluation or {}).get("grader_model")
            or activity.get("grader_model")
            or ""
        )
        widget = RubricGraderBubble(
            key[0],
            key[1],
            max(1, int(max_iterations or activity.get("max_iterations") or 1)),
            inspection_id=inspection_id,
            grader_model=grader_model,
        )
        self._mount_rubric(widget)
        self._rubric_grader_widgets[key] = widget
        return widget

    def _mount_rubric(self, widget: RubricVerifierBubble | RubricGraderBubble) -> None:
        self._mount_activity(widget, "Rubric", lambda: ActivityLabel(
            widget.phase_name.lower(), f"pass {widget.pass_number}/{widget.max_iterations}",
            {"Complete": "completed", "Failed": "failed", "Interrupted": "interrupted"}.get(
                widget._terminal_label, "running"), widget._duration_ms,
        ))

    def _render_rubric(
        self,
        evaluation: dict[str, Any],
        max_iterations: int,
        *,
        include_heading: bool = True,
    ) -> Text:
        text = Text()
        lines = (
            rubric_result_text(evaluation, max_iterations).splitlines()
            if include_heading
            else rubric_result_body_text(evaluation).splitlines()
        )
        for index, line in enumerate(lines):
            if index:
                text.append("\n")
            if line.startswith("✓ "):
                text.append("✓ ", style="bold green")
                text.append(line[2:], style=RUBRIC_BODY_COLOR)
            elif line.startswith("✗ "):
                text.append("✗ ", style="bold red")
                text.append(line[2:], style=RUBRIC_BODY_COLOR)
            elif index == 0 and include_heading:
                text.append(line, style=f"bold {RUBRIC_HEADER_COLOR}")
            else:
                text.append(line, style=RUBRIC_BODY_COLOR)
        return text

    def clear_log(self, *, preserve_startup_activity: bool = False) -> None:
        """Remove all chat messages."""
        preserved_startup = self._startup_block if preserve_startup_activity else None
        preserved_mcp = (
            {
                key: cell
                for key, cell in self._mcp_activity_widgets.items()
                if cell.snapshot.get("kind") == "startup"
            }
            if preserve_startup_activity
            else {}
        )
        self.finish_main()
        self._waiting_block = None
        self._waiting_elapsed = False
        self._waiting_started_at = 0.0
        self._reset_delegation_group()
        self._startup_block = preserved_startup
        self._startup_state = "starting"
        self._startup_workspace = ""
        self._startup_spinner_index = 0
        self._startup_loading = False
        self._mcp_activity_widgets = preserved_mcp
        self._steering_blocks.clear()
        self._team_bubbles.clear()
        self._team_notices.clear()
        self._after_call.clear()
        self._subagent_labels = {}
        self._subagent_blocks = {}
        self._subagent_widgets = {}
        self._compaction_block = None
        self._compaction_spinner_index = 0
        self._compaction_running = False
        self._plan_widgets = {}
        self._goal_widgets = {}
        self._rubric_verifier_widgets = {}
        self._rubric_grader_widgets = {}
        self._rubric_evaluations = {}
        self._rubric_activity = {}
        self._tool_blocks = {}
        self._tool_name_queues = defaultdict(deque)
        self._pending_tool_results_by_id = {}
        self._pending_tool_results_by_name = defaultdict(deque)
        self._subagent_aliases = {}
        self._workflow_bubbles = {}
        self._turns = {}
        self._activity_turn = None
        self._activity_details = {}
        self._activity_scroll_target = None
        self._restoring = False
        preserved_widgets = {
            widget
            for widget in (preserved_startup, *preserved_mcp.values())
            if widget is not None
        }
        for child in list(self.children):
            if child not in preserved_widgets:
                child.remove()

    def show_waiting(self, label: str = "working...", *, elapsed: bool | None = None) -> None:
        """Show the transient thinking status while MIRA is idle."""
        if elapsed is None:
            elapsed = bool(
                self._waiting_block is not None
                and label == self._waiting_label
                and self._waiting_elapsed
            )
        if self._waiting_block is None or label != self._waiting_label or elapsed != self._waiting_elapsed:
            self._waiting_started_at = time.monotonic()
            self._waiting_spinner_index = 0
        self._waiting_label = label
        self._waiting_elapsed = elapsed
        text = self._render_waiting()
        if self._waiting_block is None:
            self._waiting_block = self._add_block("mira", text, "message status", transient=True)
            return
        self._waiting_block.update(text)
        self._scroll_to_end()

    def hide_waiting(self) -> None:
        """Remove the transient thinking status block."""
        if self._waiting_block is None:
            return
        self._waiting_block.remove()
        self._waiting_block = None
        self._waiting_elapsed = False
        self._waiting_started_at = 0.0

    def tick_waiting(self) -> None:
        """Advance the spinner on the transient thinking block."""
        if self._waiting_block is None:
            return
        self._waiting_spinner_index = (self._waiting_spinner_index + 1) % len(SPINNER_FRAMES)
        self._waiting_block.update(self._render_waiting())
        self._scroll_to_end()

    def tick_tools(self) -> None:
        """Advance live tool spinners and elapsed clocks in place."""
        for key, block in list(self._tool_blocks.items()):
            if block.get("duration_ms") is not None or block.get("started_at") is None:
                continue
            block["frame"] = int(block.get("frame") or 0) + 1
            self._update_tool_block(key, scroll=False)
        if self._activity_turn is not None:
            self._activity_turn.refresh_summary()

    def tick_workflows(self) -> None:
        """Advance live Workflow task and agent status rendering."""
        for bubble in self._workflow_bubbles.values():
            bubble.tick()
            if bubble.status == "RUNNING":
                self._refresh_activity(bubble)

    def has_live_tools(self) -> bool:
        """Return whether any tool bubble currently owns live activity."""
        return any(
            block.get("started_at") is not None and block.get("duration_ms") is None
            for block in self._tool_blocks.values()
        )

    def tick_startup(self) -> None:
        """Advance the spinner on the startup splash."""
        if self._startup_block is None or not self._startup_loading:
            return
        self._startup_spinner_index = (self._startup_spinner_index + 1) % len(SPINNER_FRAMES)
        self._startup_block.update(
            loading_splash_text(
                workspace=self._startup_workspace,
                state=self._startup_state,
                frame=SPINNER_FRAMES[self._startup_spinner_index],
            )
        )
        self._scroll_to_end()

    def truncate(self, value: Any) -> str:
        """Return a compact one-line display string."""
        text = re.sub(r"\s+", " ", str("" if value is None else value)).strip()
        if self.tool_output_chars == 0 or len(text) <= self.tool_output_chars:
            return text
        return text[: self.tool_output_chars].rstrip() + " ... truncated ..."

    def truncate_multiline(self, value: Any) -> str:
        """Return text shortened to the configured display size, preserving line breaks."""
        text = str("" if value is None else value).strip()
        if self.tool_output_chars == 0 or len(text) <= self.tool_output_chars:
            return text
        return text[: self.tool_output_chars].rstrip() + "\n... truncated ..."

    def _add_block(self, title: str, renderable: Any, classes: str, *, created_at: str = "", transient: bool = False) -> Static | TranscriptPreview:
        """Mount one bordered transcript block."""
        thinking = "reasoning" in classes.split() and self._activity_turn is not None
        block = (TranscriptPreview(renderable, label="thinking", tail=not self._restoring, classes=classes)
                 if thinking else Static(renderable, classes=classes))
        block.border_title = escape(title)
        if timestamp := timestamp_text(created_at):
            block.border_subtitle = escape(timestamp)
        category = next((category for kind, category in (
            ("reasoning", "Thinking"), ("subagent", "Subagents"),
            ("delegation", "Subagents"), ("correction", "Activity"),
        ) if kind in classes.split()), None)
        if category is not None:
            self._mount_activity(block, category, lambda: ActivityLabel(
                title, state="running" if block is self._reasoning_block else "completed",
            ))
        elif self._activity_turn is not None and self._activity_turn.is_attached and not transient and not (
            {"user", "startup"} & set(classes.split())
        ):
            self._activity_turn.add_notice(block)
        else:
            self.mount(block)
        self._scroll_to_end()
        return block

    def _add_assistant_block(
        self, text: str, *, created_at: str = "", sender: str = "assistant", team_color: str | None = None,
        preview: ReplyPreview | None = None,
    ) -> AssistantBubble:
        """Mount an assistant response with its compact Copy footer."""
        block = AssistantBubble(
            text, sender=sender, timestamp=timestamp_text(created_at), team_color=team_color,
            team_mentions=team_color is not None or sender == LEAD or bool(self.inspector_sender), preview=preview,
        )
        if self.inspector_color and sender == self.inspector_sender:
            block.styles.border = ("solid", self.inspector_color)
        self._mount_message(block)
        self._scroll_to_end()
        return block

    def _add_tool_block(
        self,
        name: str,
        args: Any,
        *,
        draft: bool = False,
        created_at: str = "",
    ) -> ToolBubble:
        """Mount one expandable tool-call transcript block."""
        block = ToolBubble(name, args, draft=draft, inline=self._activity_turn is not None)
        if isinstance(block.output, TranscriptPreview):
            block.output.limit = self.tool_output_chars
        if timestamp := timestamp_text(created_at):
            block.border_subtitle = escape(timestamp)
        self._mount_activity(block, "Tools", lambda: ActivityLabel(
            block.tool_name, compact_tool_args(block.arguments, limit=None),
            block.activity_state, block.duration_ms,
        ))
        self._scroll_to_end()
        return block

    def _style_block(self, block: Static | TranscriptPreview, *, title: str, classes: str, created_at: str = "") -> None:
        """Update a transcript block's title and style classes in place."""
        block.border_title = escape(title)
        if timestamp := timestamp_text(created_at):
            block.border_subtitle = escape(timestamp)
        block.set_classes(classes)
        if block in self._activity_details:
            block.add_class("activity-content")

    def _scroll_to_end(self) -> None:
        """Keep new output visible."""
        if self.follow_tail:
            self.call_after_refresh(self._scroll_follow_tail)

    def begin_artifact_implementation(self, kind: str, artifact_id: str) -> None:
        """Keep a followed transcript at its tail throughout Implement layout."""
        if not self.follow_tail:
            return
        self._artifact_tail_anchor = (kind, artifact_id)
        self.anchor()

    def _release_artifact_tail_anchor(self, kind: str, artifact_id: str) -> None:
        """Release a matching Implement anchor after its final layout is painted."""
        identity = (kind, artifact_id)
        if self._artifact_tail_anchor != identity:
            return

        def release() -> None:
            if self._artifact_tail_anchor != identity:
                return
            self.anchor(False)
            self._artifact_tail_anchor = None

        self.call_after_refresh(release)

    def _scroll_follow_tail(self) -> None:
        """Wait for new content to finish layout before applying a tail scroll."""
        if not self.follow_tail:
            return
        self.call_after_refresh(self._apply_tail_scroll)

    def _apply_tail_scroll(self) -> None:
        """Apply a pending tail scroll without treating it as user input."""
        if not self.follow_tail:
            return
        if not self.scrollable_content_region:
            return
        self._programmatic_tail_scroll = True
        try:
            detail = self._activity_scroll_target
            if detail is None:
                self.scroll_end(animate=False, force=True, immediate=True)
            elif (detail.collapsed or not detail.turn.expanded or not detail.is_attached
                  or detail.describe().state not in {"preparing", "running"}):
                self.pause_activity()
            else:
                region = self._activity_region(detail.source)
                if not region:
                    return
                end = Region(region.x, region.bottom - 1, region.width, 1)
                self.scroll_to_region(
                    end, animate=False, force=True, immediate=True, x_axis=False,
                )
        finally:
            self._programmatic_tail_scroll = False

    def _preserve_screen_y(self, current_y: int, target_y: int) -> None:
        """Keep a transcript control on the same screen row after layout."""
        offset = current_y - target_y
        if not offset:
            return
        self._programmatic_tail_scroll = True
        try:
            self.scroll_to(
                y=self.scroll_y + offset,
                animate=False,
                force=True,
                immediate=True,
                release_anchor=False,
            )
        finally:
            self._programmatic_tail_scroll = False

    def _delegation_details(self, calls: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        """Return valid task descriptions and compact parse errors."""
        descriptions: list[str] = []
        errors: list[str] = []
        for call in calls:
            raw_args = call.get("args", {}) if isinstance(call, dict) else {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except (TypeError, json.JSONDecodeError):
                    errors.append(f"could not parse args: {str(raw_args)[:60]}")
                    continue
            args = raw_args if isinstance(raw_args, dict) else {}
            description = args.get("description")
            if description:
                descriptions.append(str(description))
            else:
                errors.append(f"missing description in args: {str(args)[:60]}")
        return descriptions, errors

    def _new_delegation_calls(self, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        new_calls = []
        for call in calls:
            key = self._delegation_key(call)
            if key in self._delegation_keys:
                continue
            self._delegation_keys.add(key)
            new_calls.append(call)
        return new_calls

    def _reset_delegation_group(self) -> None:
        self._delegation_block = None
        self._delegation_draft_block = None
        self._delegation_calls = []
        self._delegation_keys = set()

    def _discard_delegation_draft(self) -> None:
        if self._delegation_draft_block is not None:
            self._remove_activity(self._delegation_draft_block)
            self._delegation_draft_block = None

    def _discard_tool_drafts(self) -> None:
        draft_keys = [
            key
            for key, block in self._tool_blocks.items()
            if block.get("draft") and not block.get("result")
        ]
        for key in draft_keys:
            block = self._tool_blocks.pop(key, None)
            if block is None:
                continue
            widget = block.get("widget")
            if widget is not None:
                self._remove_activity(widget)
        if draft_keys:
            draft_key_set = set(draft_keys)
            for name, queue in list(self._tool_name_queues.items()):
                self._tool_name_queues[name] = deque(key for key in queue if key not in draft_key_set)

    def _cancel_compaction(self) -> None:
        if self._compaction_block is None or not self._compaction_running:
            return
        self._compaction_running = False
        self._compaction_block.update(Text("context compaction cancelled", style="bold yellow"))
        self._compaction_block = None
        self._scroll_to_end()

    def _delegation_key(self, call: dict[str, Any]) -> tuple[str, str]:
        call_id = str(call.get("id") or call.get("call_id") or call.get("tool_call_id") or "")
        if call_id:
            return ("id", call_id)
        raw_args = call.get("args", call.get("input", {}))
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except (TypeError, json.JSONDecodeError):
                raw_args = {"raw": raw_args}
        args = raw_args if isinstance(raw_args, dict) else {"raw": str(raw_args)}
        return (
            "request",
            json.dumps(
                [
                    str(call.get("name") or call.get("tool_name") or "task"),
                    str(args.get("description") or ""),
                    str(args.get("subagent_type") or ""),
                ],
                sort_keys=True,
            ),
        )

    def _render_delegation(self, calls: list[dict[str, Any]], *, draft: bool) -> Text | None:
        """Render a task delegation summary or live draft."""
        descriptions, errors = self._delegation_details(calls)
        if not descriptions and not errors:
            return None
        if draft and not descriptions:
            return None

        text = Text()
        label = "subagent" if len(descriptions) == 1 else "subagents"
        if descriptions:
            verb = "preparing" if draft else "delegating to"
            text.append(f"{verb} {len(descriptions)} {label}\n", style="bold yellow")
        for description in descriptions:
            text.append("request: ", style="bold cyan")
            text.append(self.truncate(description) + "\n")
        if draft:
            for _ in errors:
                text.append("request: ", style="bold cyan")
                text.append("drafting request...\n", style="dim")
        if not draft:
            for error in errors:
                text.append(f"failed: {error}\n", style="red")
        return text

    def _compaction_text(self, compaction: dict[str, Any]) -> Text:
        """Render a DeepAgents compaction marker."""
        text = Text()
        if compaction.get("summary"):
            text.append("summary", style="bold cyan")
            text.append(": ")
            text.append(str(compaction["summary"]))
            text.append("\n")
        if compaction.get("file_path"):
            text.append("archive", style="bold cyan")
            text.append(": ")
            text.append(str(compaction["file_path"]))
            text.append("\n")
        text.append("cutoff", style="bold cyan")
        text.append(": ")
        text.append(str(compaction.get("cutoff_index", 0)))
        return text

    def _render_subagent(self, label: str) -> Text:
        """Render one subagent status block."""
        block = self._subagent_blocks[label]
        status = block["status"]
        text = Text()

        if block.get("request"):
            text.append("request: ", style="bold cyan")
            text.append(self.truncate(block["request"]))
            text.append("\n")

        text.append("status: ", style="bold cyan")
        if status == "RUNNING":
            text.append(f"{SPINNER_FRAMES[self._subagent_spinner_index]} RUNNING", style="bold yellow")
        elif status == "CANCELLED":
            text.append("CANCELLED", style="bold yellow")
        else:
            text.append("DONE", style="bold green")

        if block.get("output"):
            text.append("\n\noutput:\n", style="bold cyan")
            text.append(self.truncate_multiline(block["output"]), style="dim")

        return text

    def _update_subagent(self, label: str, *, created_at: str = "") -> None:
        """Update an existing subagent widget."""
        widget = self._subagent_widgets.get(label)
        if widget is None:
            widget = self._add_block(
                self._subagent_title(label),
                self._render_subagent(label),
                "message subagent",
                created_at=created_at,
            )
            self._subagent_widgets[label] = widget
        if detail := self._activity_details.get(widget):
            detail.describe = lambda: ActivityLabel(
                self._subagent_title(label), str(self._subagent_blocks[label].get("request") or ""),
                {"RUNNING": "running", "CANCELLED": "cancelled", "ERROR": "failed"}.get(
                    self._subagent_blocks[label]["status"], "completed"),
                self._subagent_blocks[label].get("duration_ms"),
            )
            detail.refresh_title()
        if timestamp := timestamp_text(created_at):
            widget.border_subtitle = escape(timestamp)
        widget.border_title = escape(self._subagent_title(label))
        widget.update(self._render_subagent(label))
        self._scroll_to_end()

    def _next_suffix(self) -> str:
        """Return a short cute suffix for delegated workers."""
        return generate_slug(fallback=self._fallback_suffixes)

    def _new_subagent_display_label(self, label: str, *, track: bool = True) -> str:
        """Return a fresh visible label for a newly started subagent."""
        if self._has_subagent_suffix(label):
            return label
        display = f"{label} [{self._next_suffix()}]"
        if track:
            self._subagent_aliases.setdefault(label, deque()).append(display)
        return display

    def _resolve_subagent_display_label(
        self,
        label: str,
        *,
        consume: bool = False,
        create: bool = False,
        prefer_blank_request: bool = False,
    ) -> str:
        """Resolve an unsuffixed lifecycle update to its active display label."""
        if self._has_subagent_suffix(label):
            return label

        queue = self._subagent_aliases.get(label)
        if queue:
            fallback = ""
            for candidate in list(queue):
                block = self._subagent_blocks.get(candidate)
                if block is None:
                    continue
                if block.get("status") != "RUNNING":
                    continue
                if prefer_blank_request and block.get("request"):
                    fallback = fallback or candidate
                    continue
                if consume:
                    self._remove_subagent_alias(label, candidate)
                return candidate
            if fallback:
                return fallback

        if label in self._subagent_blocks:
            return label
        if create:
            return self._new_subagent_display_label(label, track=False)
        return label

    def _remove_subagent_alias(self, label: str, display: str) -> None:
        """Forget a consumed display label from an unsuffixed subagent queue."""
        queue = self._subagent_aliases.get(label)
        if not queue:
            return
        self._subagent_aliases[label] = deque(candidate for candidate in queue if candidate != display)

    def _has_subagent_suffix(self, label: str) -> bool:
        """Return whether a subagent label already includes a generated suffix."""
        return bool(re.search(r"\[[^\]]+\]\s*$", label))

    def _subagent_title(self, label: str) -> str:
        """Return a visible title for a subagent block."""
        return f"subagent - {label}"

    def _render_waiting(self) -> Text:
        text = Text()
        text.append(f"{SPINNER_FRAMES[self._waiting_spinner_index]} ", style="bold yellow")
        text.append(self._waiting_label, style="bold yellow")
        if self._waiting_elapsed:
            duration = elapsed_ms(self._waiting_started_at)
            text.append(f" · {format_elapsed(duration)} elapsed", style="bold yellow")
        return text

    def _render_compaction(self) -> Text:
        text = Text()
        text.append(f"{SPINNER_FRAMES[self._compaction_spinner_index]} ", style="bold yellow")
        text.append("compacting context...", style="bold yellow")
        return text

    def _tool_key(self, name: str, call_id: str = "") -> str:
        if call_id:
            return f"id:{call_id}"
        return f"name:{name}:{next(self._tool_sequence)}"

    def _tool_update_key(self, name: str, call_id: str = "") -> str:
        if call_id:
            key = f"id:{call_id}"
            if key in self._tool_blocks:
                return key
            draft_key = self._oldest_draft_tool_key(name)
            if draft_key is not None:
                self._rekey_tool_block(name, draft_key, key)
            return key
        draft_key = self._oldest_draft_tool_key(name)
        return draft_key or self._tool_key(name, call_id)

    def _oldest_draft_tool_key(self, name: str) -> str | None:
        queue = self._tool_name_queues.get(name)
        if not queue:
            return None
        for key in queue:
            block = self._tool_blocks.get(key)
            if block is not None and block.get("draft") and not block.get("result"):
                return key
        return None

    def _next_open_tool_key(self, name: str) -> str | None:
        candidates = [
            key
            for key, block in self._tool_blocks.items()
            if key.startswith("name:")
            and not block.get("draft")
            and not block.get("result")
            and not block.get("approval_updated")
        ]
        for key in candidates:
            block = self._tool_blocks[key]
            if str(block.get("name") or "tool") == name:
                block["approval_updated"] = True
                return key
        if candidates:
            self._tool_blocks[candidates[0]]["approval_updated"] = True
            return candidates[0]
        return None

    def _resolve_tool_key(self, name: str, call_id: str = "") -> str | None:
        if call_id:
            key = f"id:{call_id}"
            if key in self._tool_blocks:
                self._remove_tool_queue_key(name, key)
                return key
            draft_key = self._oldest_draft_tool_key(name)
            if draft_key is None:
                return None
            self._rekey_tool_block(name, draft_key, key)
            self._remove_tool_queue_key(name, key)
            return key

        queue = self._tool_name_queues.get(name)
        if not queue:
            return None
        while queue:
            key = queue.popleft()
            block = self._tool_blocks.get(key)
            if block is not None and not block.get("result"):
                return key
        return None

    def _rekey_tool_block(self, name: str, old_key: str, new_key: str) -> None:
        """Promote one provisional draft to its stable call identifier."""
        block = self._tool_blocks.pop(old_key)
        self._tool_blocks[new_key] = block
        queue = self._tool_name_queues.get(name)
        if queue:
            self._tool_name_queues[name] = deque(new_key if item == old_key else item for item in queue)

    def _queue_pending_tool_result(
        self,
        name: str,
        result: str,
        call_id: str = "",
        *,
        created_at: str = "",
        is_error: bool = False,
        duration_ms: int | None = None,
    ) -> None:
        value = json.dumps(
            {
                "result": result,
                "created_at": created_at,
                "is_error": is_error,
                "duration_ms": duration_ms,
            }
        )
        if call_id:
            self._pending_tool_results_by_id[call_id] = value
            return
        self._pending_tool_results_by_name[name].append(value)

    def _take_pending_tool_result(
        self,
        name: str,
        call_id: str = "",
    ) -> tuple[bool, str, bool, int | None]:
        if call_id:
            result = self._pending_tool_results_by_id.pop(call_id, "")
            if result:
                pending, is_error, duration_ms = pending_result(result)
                return True, pending, is_error, duration_ms
        queue = self._pending_tool_results_by_name.get(name)
        if not queue:
            return False, "", False, None
        pending, is_error, duration_ms = pending_result(queue.popleft())
        return True, pending, is_error, duration_ms

    def _remove_tool_queue_key(self, name: str, key: str) -> None:
        queue = self._tool_name_queues.get(name)
        if not queue:
            return
        self._tool_name_queues[name] = deque(item for item in queue if item != key)

    def _next_live_tool_key(self, name: str) -> str | None:
        """Return the oldest invoked, unfinished tool for an idless stop event."""
        for key, block in self._tool_blocks.items():
            if block.get("name") != name or block.get("draft") or block.get("result"):
                continue
            if block.get("duration_ms") is None:
                return key
        return None

    def _update_tool_block(self, key: str, *, scroll: bool = True) -> None:
        block = self._tool_blocks[key]
        widget: ToolBubble = block["widget"]
        output = Text()
        if block.get("result"):
            if widget.inline:
                output.append(block["result"], style="red" if block.get("is_error") else "dim")
            else:
                output.append("-" * 12, style="dim")
                output.append("\nerror:\n" if block.get("is_error") else "\noutput:\n", style="bold red" if block.get("is_error") else "bold cyan")
                output.append(self.truncate_multiline(block["result"]), style="red" if block.get("is_error") else "dim")
        status = tool_lifecycle_status(
            draft=bool(block.get("draft")),
            started_at=block.get("started_at"),
            duration_ms=block.get("duration_ms"),
            is_error=bool(block.get("is_error")),
            terminal_status=str(block.get("terminal_status") or ""),
            frame=int(block.get("frame") or 0),
            clock=time.monotonic,
        )
        widget.activity_state = (str(block.get("terminal_status") or "") or
                                 ("failed" if block.get("is_error") else "completed")) if block.get("terminal") else (
                                     "preparing" if block.get("draft") else "running")
        if not block.get("terminal") and (detail := self._activity_details.get(widget)) and detail.turn.state == "waiting":
            widget.activity_state = "waiting"
        widget.duration_ms = block.get("duration_ms")
        if widget.duration_ms is None and block.get("started_at") is not None:
            widget.duration_ms = elapsed_ms(float(block["started_at"]))
        widget.update_call(block["name"], block["args"], draft=bool(block.get("draft")))
        widget.update_details(output, status)
        origin_event_id = int(block.get("origin_event_id") or 0)
        terminal = bool(block.get("terminal"))
        count = 0
        if terminal and self.subagent_runs_provider is not None and origin_event_id:
            try:
                count = sum(run.get("origin_event_id") == origin_event_id
                            for run in self.subagent_runs_provider())
            except Exception:
                count = 0
        widget.update_subagents(origin_event_id, count, terminal=terminal)
        self._refresh_activity(widget)
        if scroll:
            self._scroll_to_end()

    def _finish_tool_timing(self, block: dict[str, Any], duration_ms: int | None) -> None:
        """Freeze a tool's total duration without resetting its preparation clock."""
        if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
            block["duration_ms"] = max(0, round(duration_ms))
            return
        started_at = block.get("started_at")
        if started_at is not None:
            block["duration_ms"] = elapsed_ms(float(started_at))


def timestamp_text(value: Any) -> str:
    """Format a persisted event timestamp for chat bubble titles."""
    text = str(value or "")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return ""
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M")


def pending_result(value: str) -> tuple[str, bool, int | None]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return value, False, None
    if isinstance(payload, dict):
        duration_ms = payload.get("duration_ms")
        duration = (
            max(0, round(duration_ms))
            if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool)
            else None
        )
        return str(payload.get("result") or ""), bool(payload.get("is_error")), duration
    return value, False, None


class SteeringBubble(Static):
    """A steering receipt with an optional inline withdrawal control."""

    def __init__(self, body: Text, cancel: Callable[[], bool] | None) -> None:
        super().__init__(body, classes="message user steering")
        self._cancel = cancel
        self._cancel_button = (Button("\u00d7", compact=True, classes="steering-cancel")
                               if cancel is not None else None)

    def compose(self) -> ComposeResult:
        yield Static(self.content, classes="steering-content")
        if self._cancel_button is not None:
            yield self._cancel_button

    def render(self) -> str:
        # The inner text widget reserves space beside the control when it is visible.
        return ""

    def hide_cancel(self) -> None:
        if self._cancel_button is not None:
            self._cancel_button.display = False
            self._cancel = None

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button is self._cancel_button:
            event.stop()
            if self._cancel is not None:
                self._cancel()


class AssistantBubble(Vertical):
    """Assistant response text with a compact clipboard footer action."""

    FEEDBACK_SECONDS = 1.5

    def __init__(
        self, text: str, *, sender: str = "assistant", timestamp: str = "",
        team_color: str | None = None, team_mentions: bool = False,
        preview: ReplyPreview | None = None,
    ) -> None:
        super().__init__(classes="message assistant")
        self.text = text
        self._reply_preview = preview
        self.team_mentions = team_mentions
        self._team_title = self._team_timestamp = None
        if team_color is not None:
            self.add_class("team-board-message")
            self.styles.border = ("solid", team_color)
            self._team_title = Static(Text(sender, style=f"bold {team_color}"), classes="team-board-title")
            if timestamp:
                self._team_timestamp = Static(Text(timestamp, style=team_color), classes="team-board-timestamp")
        else:
            self.border_title = escape(sender)
            if sender == LEAD:
                self.styles.border_title_color = identity_color(LEAD, None)
            if timestamp:
                self.border_subtitle = escape(timestamp)
        self._body = Static(self.renderable, id="assistant-text", classes="assistant-body")
        self._markdown_body = Markdown(text, id="assistant-markdown", classes="assistant-body")
        self._body_switcher = ContentSwitcher(
            initial="assistant-text", classes="assistant-body-switcher"
        )
        self._copy_button = Button(
            "Copy",
            classes="assistant-copy",
            compact=True,
        )
        self._display_button = Button(
            "Markdown",
            classes="assistant-display",
            compact=True,
        )
        self._display_anchor_y: int | None = None
        self._feedback_version = 0

    @property
    def renderable(self) -> Any:
        """Expose the body renderable for transcript consumers and tests."""
        return team_message_text(self.text) if self.team_mentions else Text(self.text)

    def compose(self) -> Any:
        if self._team_title is not None:
            yield self._team_title
        if self._reply_preview is not None:
            yield self._reply_preview
        with self._body_switcher:
            yield self._body
            yield self._markdown_body
        if self._team_timestamp is not None:
            yield self._team_timestamp
        with Horizontal(classes="assistant-actions"):
            yield self._copy_button
            yield self._display_button

    def update(self, text: str) -> None:
        """Update streamed assistant text without replacing the footer."""
        self.text = text
        if self._body_switcher.current == "assistant-markdown":
            self._markdown_body.update(self.text)
        else:
            self._body.update(self.renderable)

    def on_resize(self, event: Resize) -> None:
        """Preserve the active viewport anchor as this bubble changes size."""
        chat_log = next((parent for parent in self.ancestors if isinstance(parent, ChatLog)), None)
        if chat_log is not None:
            if self._display_anchor_y is not None:
                chat_log.follow_tail = False
            elif chat_log.follow_tail:
                chat_log._scroll_to_end()

    def toggle_display(self) -> None:
        """Toggle this response between plain text and native Markdown."""
        chat_log = next((parent for parent in self.ancestors if isinstance(parent, ChatLog)), None)
        self._display_anchor_y = (
            self._display_button.region.y
            if chat_log is not None and not chat_log.follow_tail
            else None
        )
        if self._body_switcher.current == "assistant-text":
            self._markdown_body.update(self.text)
            self._body_switcher.current = "assistant-markdown"
            self._display_button.label = "Text"
        else:
            self._body.update(self.renderable)
            self._body_switcher.current = "assistant-text"
            self._display_button.label = "Markdown"
        if self._body_switcher.current == "assistant-text" and self._display_anchor_y is not None:
            self.call_after_refresh(self._finish_display_transition_after_refresh)

    def on_markdown_table_of_contents_updated(
        self,
        event: Markdown.TableOfContentsUpdated,
    ) -> None:
        """Style team mentions and release the temporary anchor after Markdown layout."""
        if event.markdown is not self._markdown_body:
            return
        if self.team_mentions:
            for block in event.markdown.query(Static):
                if isinstance(block.content, Content):
                    block.content = block.content.highlight_regex(MENTION, style=MENTION_COLOR)
        if self._body_switcher.current == "assistant-markdown" and self._display_anchor_y is not None:
            self.call_after_refresh(self._finish_display_transition_after_refresh)

    def _finish_display_transition_after_refresh(self) -> None:
        self.call_after_refresh(self._finish_display_transition)

    def _finish_display_transition(self) -> None:
        chat_log = next((parent for parent in self.ancestors if isinstance(parent, ChatLog)), None)
        if chat_log is not None and self._display_anchor_y is not None:
            chat_log.follow_tail = False
            chat_log._preserve_screen_y(
                self._display_button.region.y,
                self._display_anchor_y,
            )
        self._display_anchor_y = None

    def show_copied(self) -> None:
        """Show transient feedback, restarting its timer on every click."""
        self._feedback_version += 1
        version = self._feedback_version
        self._copy_button.label = "Copied"
        self.set_timer(self.FEEDBACK_SECONDS, lambda: self._restore_copy_label(version))

    def _restore_copy_label(self, version: int) -> None:
        if self._feedback_version == version and self._copy_button.is_mounted:
            self._copy_button.label = "Copy"


def artifact_primary_label(status: str) -> str:
    """Return the shared primary action for a retained Goal or Plan."""
    normalized = str(status or "").strip().lower()
    if normalized == "proposed":
        return "Implement"
    if normalized == "completed":
        return "Run again"
    return "Resume"


class PlanActionButton(Button):
    """Compact plan control with shortcuts matching its visible label."""

    SHORTCUT_ACTIONS = {"i": "implement", "r": "revise", "c": "close"}

    def on_key(self, event: Key) -> None:
        bubble = self._plan_bubble()
        if event.key in {"left", "right"} and bubble is not None:
            event.stop()
            bubble.focus_action_offset(self, -1 if event.key == "left" else 1)
            return

        if event.key == "enter":
            event.stop()
            self.press()
            return

        action = self.SHORTCUT_ACTIONS.get(event.key.lower())
        if action is None:
            return

        bubble = self._plan_bubble()
        if bubble is None:
            return

        event.stop()
        bubble.query_one(f"#plan-{action}-{bubble.plan_id}", Button).press()

    def _plan_bubble(self) -> PlanBubble | None:
        """Return the plan bubble containing this action button."""
        bubble: Any = self.parent
        while bubble is not None and not isinstance(bubble, PlanBubble):
            bubble = bubble.parent
        return bubble


class PlanBubble(Vertical):
    """Structured plan transcript block with optional action buttons."""

    def __init__(self, plan: dict[str, Any], *, active: bool, status: str = "pending") -> None:
        super().__init__(classes="message plan")
        self.plan = plan
        self.status = status
        self.active = active
        self._last_action_id = f"plan-implement-{self.plan_id}"
        self.border_title = "plan" if status == "pending" else f"plan - {status}"

    def compose(self) -> Any:
        yield Static(self._render_plan(), classes="plan-body")
        if self.active:
            with Horizontal(classes="plan-actions"):
                yield PlanActionButton(
                    artifact_primary_label(str(self.plan.get("status") or self.status)),
                    id=f"plan-implement-{self.plan_id}",
                    classes="plan-action",
                    compact=True,
                )
                yield PlanActionButton(
                    "Revise", id=f"plan-revise-{self.plan_id}", classes="plan-action", compact=True
                )
                yield PlanActionButton(
                    "Close", id=f"plan-close-{self.plan_id}", classes="plan-action", compact=True
                )
                yield PlanActionButton(
                    "Clear", id=f"plan-clear-{self.plan_id}", classes="plan-action", compact=True
                )

    def _focus_implement(self) -> None:
        """Focus Implement after composed children are available."""
        try:
            focused = self.screen.focused
            if isinstance(focused, (Input, TextArea)) and focused.id != "prompt":
                # A Revise/HITL editor may already own input when this deferred
                # mount callback runs in the tabbed workspace.
                return
            self.query_one(f"#plan-implement-{self.plan_id}", Button).focus()
        except (NoMatches, NoScreen):
            return

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Remember the most recently focused plan action."""
        if isinstance(event.widget, PlanActionButton) and event.widget.id:
            self._last_action_id = event.widget.id

    def on_click(self, event: Click) -> None:
        """Restore the last plan action when the active bubble is clicked."""
        if not self.active or isinstance(event.widget, Button):
            return
        event.stop()
        self.query_one(f"#{self._last_action_id}", Button).focus()

    def focus_action_offset(self, focused: Button, offset: int) -> None:
        """Move focus through the one-row plan actions with wrapping."""
        buttons = list(self.query(PlanActionButton))
        if not buttons or focused not in buttons:
            return
        buttons[(buttons.index(focused) + offset) % len(buttons)].focus()

    @property
    def plan_id(self) -> str:
        return str(self.plan.get("id") or "plan")

    def resolve(self, status: str) -> None:
        """Disable actions and update the displayed status."""
        self.status = status
        self.active = False
        self.border_title = f"plan - {status}"
        for button in self.query(Button):
            button.disabled = True
            button.display = False
        body = self.query_one(".plan-body", Static)
        body.update(self._render_plan())

    def _render_plan(self) -> Text:
        text = Text()
        text.append(str(self.plan.get("title") or "Plan"), style="bold #A0B86B")
        text.append("\n\n")
        for heading, key in (
            ("Objective", "objective"),
            ("Context and Constraints", "context_and_constraints"),
        ):
            value = str(self.plan.get(key) or "").strip()
            if not value:
                continue
            text.append(f"{heading}\n", style="bold #A0B86B")
            text.append(f"{value}\n\n")
        for heading, key in (
            ("Key Changes", "key_changes"),
            ("Test Plan", "test_plan"),
            ("Assumptions", "assumptions"),
        ):
            items = self.plan.get(key)
            if not isinstance(items, list) or not items:
                continue
            text.append(f"{heading}\n", style="bold #A0B86B")
            for item in items:
                text.append(f"- {item}\n")
            text.append("\n")
        criteria = str(self.plan.get("success_criteria") or "").strip()
        if criteria:
            text.append("Success Criteria\n", style=f"bold {RUBRIC_HEADER_COLOR}")
            text.append(criteria, style=RUBRIC_BODY_COLOR)
            text.append("\n\n")
        if self.plan.get("rubric_enabled"):
            iterations = int(self.plan.get("rubric_iterations") or 3)
            policy = (
                "Automatic evaluation enabled. Success Criteria will be evaluated "
                f"after implementation, up to {iterations} iterations."
            )
        else:
            policy = (
                "Automatic evaluation disabled. Success Criteria will guide "
                "implementation but will not be automatically evaluated."
            )
        last_result = str(self.plan.get("last_rubric_status") or "").strip()
        actual_status = str(self.plan.get("status") or self.status or "proposed")
        completion = str(self.plan.get("completion_source") or "").strip()
        details = [policy, f"Status: {actual_status}"]
        if last_result:
            details.append(f"Last result: {last_result.replace('_', ' ')}")
        if completion:
            details.append(f"Completion: {completion}")
        text.append(" · ".join(details), style="dim #9AA0A6")
        return text


class GoalActionButton(Button):
    """Compact Goal control with the same review shortcuts as plans."""

    SHORTCUT_ACTIONS = {"i": "implement", "r": "revise", "c": "close"}

    def on_key(self, event: Key) -> None:
        bubble = self._goal_bubble()
        if event.key in {"left", "right"} and bubble is not None:
            event.stop()
            bubble.focus_action_offset(self, -1 if event.key == "left" else 1)
            return
        if event.key == "enter":
            event.stop()
            self.press()
            return
        action = self.SHORTCUT_ACTIONS.get(event.key.lower())
        if action is None or bubble is None:
            return
        event.stop()
        bubble.query_one(f"#goal-{action}-{bubble.goal_id}", Button).press()

    def _goal_bubble(self) -> GoalBubble | None:
        bubble: Any = self.parent
        while bubble is not None and not isinstance(bubble, GoalBubble):
            bubble = bubble.parent
        return bubble


class GoalBubble(Vertical):
    """Criteria-only Goal with lifecycle status and review actions."""

    def __init__(self, value: dict[str, Any], *, active: bool, status: str = "proposed") -> None:
        super().__init__(classes="message goal")
        self.value = dict(value)
        self.status = status
        if status in GOAL_STATUSES:
            self.value["status"] = status
        self.active = active
        self._last_action_id = f"goal-implement-{self.goal_id}"
        self.border_title = "goal" if status == "proposed" else f"goal - {status}"

    @property
    def goal_id(self) -> str:
        return str(self.value.get("id") or "goal")

    def compose(self) -> Any:
        yield Static(self._render_goal(), classes="goal-body")
        if self.active:
            with Horizontal(classes="goal-actions"):
                for action, label in (
                    ("implement", artifact_primary_label(str(self.value.get("status") or self.status))),
                    ("revise", "Revise"),
                    ("close", "Close"),
                    ("clear", "Clear"),
                ):
                    yield GoalActionButton(
                        label,
                        id=f"goal-{action}-{self.goal_id}",
                        classes="goal-action",
                        compact=True,
                    )

    def _focus_implement(self) -> None:
        """Focus the primary Goal action after tail layout settles."""
        try:
            focused = self.screen.focused
            if isinstance(focused, (Input, TextArea)) and focused.id != "prompt":
                return
            self.query_one(f"#goal-implement-{self.goal_id}", Button).focus()
        except (NoMatches, NoScreen):
            return

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        if isinstance(event.widget, GoalActionButton) and event.widget.id:
            self._last_action_id = event.widget.id

    def on_click(self, event: Click) -> None:
        if not self.active or isinstance(event.widget, Button):
            return
        event.stop()
        self.query_one(f"#{self._last_action_id}", Button).focus()

    def focus_action_offset(self, focused: Button, offset: int) -> None:
        buttons = list(self.query(GoalActionButton))
        if buttons and focused in buttons:
            buttons[(buttons.index(focused) + offset) % len(buttons)].focus()

    def resolve(self, status: str) -> None:
        self.status = status
        if status in GOAL_STATUSES:
            self.value["status"] = status
        self.active = False
        self.border_title = f"goal - {status}"
        for button in self.query(Button):
            button.disabled = True
            button.display = False
        self.query_one(".goal-body", Static).update(self._render_goal())

    def _render_goal(self) -> Text:
        text = Text()
        text.append("GOAL\n", style=f"bold {RUBRIC_HEADER_COLOR}")
        text.append(str(self.value.get("title") or "Goal"), style="bold")
        text.append("\n\n")
        text.append("Objective\n", style=f"bold {RUBRIC_HEADER_COLOR}")
        text.append(str(self.value.get("objective") or ""))
        text.append("\n\nSuccess Criteria\n", style=f"bold {RUBRIC_HEADER_COLOR}")
        text.append(str(self.value.get("success_criteria") or ""), style=RUBRIC_BODY_COLOR)
        text.append("\n\n")
        if self.value.get("rubric_enabled"):
            policy = f"Automatic evaluation enabled, up to {int(self.value.get('rubric_iterations') or 3)} iterations."
        else:
            policy = "Automatic evaluation disabled; completion is agent-declared."
        details = [policy, f"Status: {self.value.get('status') or self.status or 'proposed'}"]
        if self.value.get("last_rubric_status"):
            details.append(f"Last result: {str(self.value['last_rubric_status']).replace('_', ' ')}")
        if self.value.get("completion_source"):
            details.append(f"Completion: {self.value['completion_source']}")
        text.append(" · ".join(details), style="dim #9AA0A6")
        return text
