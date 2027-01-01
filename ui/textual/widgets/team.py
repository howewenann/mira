"""Roster and composer activity for the current conversation's team."""

import re
from collections import deque
from collections.abc import Callable

from rich import box
from rich.table import Table
from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal
from textual.events import Click
from textual.message import Message
from textual.widgets import Button, ListItem, ListView, Static

from mira.teams import LEAD
from ui.shared.terminal.colors import TOOL_COMPLETED_COLOR, TOOL_FAILED_COLOR
from ui.shared.terminal.spinners import SPINNER_FRAMES


LEAD_COLOR = "#5BB8B1"
TEAM_PALETTE = (
    "#B7A4E8", "#7FBE72", "#AFBFCE", "#78A9E8", "#E58FAA",
    "#D9956A", "#D0A1CA", "#8897E8", "#A0B86B", "#D96B66",
)
MENTION_COLOR = "#6CB6FF"
MENTION = re.compile(r"(?<![\w@-])@[A-Za-z][A-Za-z0-9_-]*(?![\w/-]|\.[\w]|://)")
ROSTER_VALUE_COLORS = {
    "Idle": "#AEB8BE", "Running": "#7CE3DC", "Error": TOOL_FAILED_COLOR,
    "Ready": TOOL_COMPLETED_COLOR, "Recovery pending": "#D9956A",
    "Input recovery pending": "#D9956A",
}


def identity_color(member_id: str, index: int | None) -> str | None:
    if member_id == LEAD:
        return LEAD_COLOR
    return TEAM_PALETTE[index % len(TEAM_PALETTE)] if index is not None else None


def team_message_text(body: str) -> Text:
    text = Text(body)
    text.highlight_regex(MENTION, MENTION_COLOR)
    return text


class TeammateSelected(Message):
    def __init__(self, owner_id: str, member_id: str) -> None:
        super().__init__()
        self.owner_id = owner_id
        self.member_id = member_id


class ReplyPreview(Static):
    """A single-line link to another public bubble in this chat."""

    can_focus = True
    BINDINGS = [Binding("enter,space", "jump", "Show original", show=False)]

    def __init__(self, sender: str, content: str, jump: Callable[[], None]) -> None:
        excerpt = " ".join(content.split())
        super().__init__(Text(f"↳ {sender} · {excerpt}", no_wrap=True, overflow="ellipsis"),
                         classes="team-reply-preview")
        self._jump = jump

    def action_jump(self) -> None:
        self._jump()

    def on_click(self, event: Click) -> None:
        event.stop()
        self.action_jump()


def task_board_table(rows: list[dict]) -> Table:
    table = Table(box=box.SIMPLE, expand=True, show_edge=False, pad_edge=False,
                  header_style="bold #dceeff", border_style="#51696c")
    table.add_column("ID", no_wrap=True)
    table.add_column("Task")
    table.add_column("Owner", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    labels = {"completed": "Done", "pending": "Pending", "in_progress": "In progress"}
    for row in rows:
        status = "Blocked" if row["unresolvedBlockers"] else labels[row["status"]]
        table.add_row(f"#{row['id']}", Text(row["subject"]), Text(row["owner"] or "Unassigned"), status,
                      style="#94aab7" if row["status"] == "completed" else "bold #dceeff")
    return table


class TeamNotice(Static):
    """An Info bubble that opens the private Inspector for its member."""

    can_focus = True
    BINDINGS = [Binding("enter", "inspect_member", "Inspect teammate", show=False)]

    def __init__(self, owner_id: str, member_id: str) -> None:
        super().__init__(classes="message info team-notice", markup=False)
        self.owner_id = owner_id
        self.member_id = member_id
        self.border_title = "info"

    def on_click(self) -> None:
        self.action_inspect_member()

    def action_inspect_member(self) -> None:
        self.post_message(TeammateSelected(self.owner_id, self.member_id))


class TeamRosterItem(ListItem):
    def __init__(self, owner_id: str, member: dict | None) -> None:
        self.owner_id = owner_id
        self.member_id = member["id"] if member else "disabled"
        self.label = Static(classes="team-member-label", markup=False)
        if member is None:
            super().__init__(
                Static("Let agents share tasks and work together in parallel."),
                Button("Enable Team mode", compact=True, classes="team-enable"), classes="team-empty",
            )
        else:
            self.unread = Static(classes="team-member-unread", markup=False)
            self.execution = Static(classes="team-member-value", markup=False)
            self.health = Static(classes="team-member-value", markup=False)
            super().__init__(
                Horizontal(self.label, self.unread, classes="team-member-line"),
                Horizontal(Static("Status", classes="team-member-field"), self.execution, classes="team-member-line"),
                Horizontal(Static("Health", classes="team-member-field"), self.health, classes="team-member-line"),
                classes="team-member-card",
            )
            self.update_member(member)

    def update_member(self, member: dict) -> None:
        color = identity_color(self.member_id, member.get("recruitment_index"))
        if color is not None:
            self.styles.border = ("solid", color)
        self.label.update(Text(member["name"], style=color or ""))
        self.unread.update(f"{member['unread']} unread" if member["unread"] else "")
        status = member["status"]
        execution = {"waiting": "Waiting for input", "waiting_for_teammates": "Waiting for teammates",
                     "error": "Error"}.get(status, status.capitalize())
        health = {"error": "Error", "interrupted": "Interrupted", "closed": "Closed",
                  "recruiting": "Unknown", "starting": "Unknown"}.get(status, "Ready")
        pending = member["pending"]
        if pending == "interaction":
            health = "Input recovery pending"
        elif pending in {"incomplete", "abandon"}:
            health = "Recovery pending"
        self.execution.update(Text(execution, style=ROSTER_VALUE_COLORS.get(execution, "")))
        self.health.update(Text(health, style=ROSTER_VALUE_COLORS.get(health, "")))


class TeamRoster(ListView):
    """Native drawer selection carries the registry's logical member ID."""

    def __init__(self) -> None:
        super().__init__(id="team-panel", initial_index=None)
        self._rows: dict[str, TeamRosterItem] = {}

    @property
    def member_count(self) -> int:
        return sum(row.member_id != "disabled" for row in self._rows.values())

    def reconcile(self, members: tuple[dict, ...], *, owner_id: str = "") -> None:
        cards = {member["id"]: member for member in members} or {"disabled": None}
        for member_id in tuple(self._rows):
            if member_id in cards and self._rows[member_id].owner_id == owner_id:
                continue
            row = self._rows.pop(member_id)
            if self.highlighted_child is row:
                self.index = None
            row.display = False
            row.remove()
        for member_id, member in cards.items():
            if row := self._rows.get(member_id):
                if member is not None:
                    row.update_member(member)
            else:
                row = TeamRosterItem(owner_id, member)
                self._rows[member_id] = row
                self.append(row)


class TeamActivity(Static):
    """Animate the current running roster without consulting the backend."""

    def __init__(self) -> None:
        super().__init__(id="team-activity", markup=False)
        self.running: tuple[str, ...] = ()
        self.compacting: set[str] = set()
        self._compacting_names: tuple[str, ...] = ()
        self._frame = 0
        self.display = False

    def reconcile(self, members: tuple[dict, ...]) -> None:
        running = tuple(member["name"] for member in members
                        if member["status"] == "running" and member["pending"] == "none")
        self.compacting.intersection_update(member["id"] for member in members)
        compacting = tuple(member["name"] for member in members if member["id"] in self.compacting)
        if self.running == running and self._compacting_names == compacting:
            return
        self.running = running
        self._compacting_names = compacting
        self.display = bool(running or compacting)
        self.tick()

    def tick(self) -> None:
        if not self.display:
            return
        self._frame = (self._frame + 1) % len(SPINNER_FRAMES)
        active = self._compacting_names or self.running
        names = " and ".join(filter(None, (", ".join(active[:-1]), active[-1])))
        verb = "is" if len(active) == 1 else "are"
        action = "working" if LEAD in active else "running"
        if self._compacting_names:
            action = "compacting context"
        self.update(f"{SPINNER_FRAMES[self._frame]} {names} {verb} {action}...")


TEAM_PLAN_NOTICE = "Lead received the Plan for implementation."


def split_team_history(events):
    """Keep ordinary turns in Chat across any number of enable/disband cycles."""
    public, private = [], []
    team_turns = {event["turn_id"] for event in events if event.get("team_coordination") and event.get("turn_id")}
    enabled = False
    for event in events:
        metadata = event.get("metadata", {})
        if metadata.get("team_plan_implementation"):
            private.append(event)
            public.append({**event, "type": "info", "text": TEAM_PLAN_NOTICE, "metadata": {}})
            continue
        if "team_mode" in metadata:
            enabled = metadata["team_mode"]
        elif (
            event["type"] not in {"user", "team_message"}
            and not (event.get("mode") == "planning" and event["type"] in {
                "assistant", "plan", "steering", "steering_boundary",
            })
            and not metadata.get("team_member_id")
        ):
            if enabled or event.get("turn_id") in team_turns or event.get("team_coordination"):
                private.append(event)
                continue
        public.append(event)
    return public, private


class BoardReplay:
    """Prefer durable transcript references. Merge older unlinked entries by time."""

    def __init__(self, board: tuple[dict, ...], events) -> None:
        self.entries = {entry["id"]: entry for entry in board}
        referenced = {event.get("message_id") for event in events if event["type"] == "team_message"}
        calls = {(e.get("turn_id"), e.get("call_id")) for e in events if e["type"] == "tool_call"}
        self.unlinked = deque()
        for entry in board:
            if entry["id"] in referenced:
                continue
            # An interruption can save mail before the sending tool is recorded.
            # Keep timestamp ordering when there is no call to wait for.
            if entry.get("after_call") and tuple(entry["after_call"]) not in calls:
                entry = {**entry, "after_call": None}
            self.unlinked.append(entry)

    def through(self, created_at: str):
        while self.unlinked and self.unlinked[0]["created_at"] <= created_at:
            yield self.unlinked.popleft()
