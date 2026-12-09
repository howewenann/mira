"""Roster and composer activity for the current conversation's team."""

import re

from rich.text import Text
from textual.binding import Binding
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import ListItem, ListView, Static

from agent.teams.registry import LEAD
from ui.shared.terminal.spinners import SPINNER_FRAMES


LEAD_COLOR = "#5BB8B1"
TEAM_PALETTE = (
    "#7FBE72", "#B7A4E8", "#D6B35A", "#78A9E8", "#E58FAA",
    "#D9956A", "#7CE3DC", "#8897E8", "#A0B86B", "#D96B66",
)
MENTION_COLOR = "#6CB6FF"
MENTION = re.compile(r"(?<![\w@-])@[A-Za-z][A-Za-z0-9_-]*(?![\w/-]|\.[\w]|://)")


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
            super().__init__(self.label, disabled=True)
            self.label.update("Team mode is off")
        else:
            self.unread = Static(classes="team-member-unread", markup=False)
            self.execution = Static(classes="team-member-execution", markup=False)
            self.health = Static(classes="team-member-health", markup=False)
            super().__init__(Horizontal(self.label, self.unread, classes="team-member-identity"),
                             self.execution, self.health, classes="team-member-card")
            self.update_member(member)

    def update_member(self, member: dict) -> None:
        color = identity_color(self.member_id, member.get("recruitment_index"))
        self.label.update(Text(member["name"], style=color or ""))
        self._unread_text = f" · {member['unread']} unread" if member["unread"] else ""
        self.unread.update(self._unread_text)
        self._fit_identity()
        status = member["status"]
        execution = {"waiting": "Waiting for input", "waiting_for_teammates": "Waiting for teammates",
                     "error": "Failed"}.get(status, status.capitalize())
        health = {"error": "Error", "interrupted": "Interrupted", "closed": "Closed",
                  "recruiting": "Unknown", "starting": "Unknown"}.get(status, "Healthy")
        pending = member["pending"]
        if pending == "interaction":
            health = "Input recovery pending"
        elif pending in {"incomplete", "abandon"}:
            health = "Recovery pending"
        self.execution.update(execution)
        self.health.update(health)

    def on_resize(self) -> None:
        if not self.disabled:
            self._fit_identity()

    def _fit_identity(self) -> None:
        if self.content_size.width:
            self.label.styles.max_width = max(1, self.content_size.width - len(self._unread_text))


class TeamRoster(ListView):
    """Native drawer selection carries the registry's logical member ID."""

    def __init__(self) -> None:
        super().__init__(id="team-panel", initial_index=None)
        self._rows: dict[str, TeamRosterItem] = {}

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
        self._frame = 0
        self.display = False

    def reconcile(self, members: tuple[dict, ...]) -> None:
        running = tuple(member["name"] for member in members
                        if member["status"] == "running" and member["pending"] == "none")
        if self.running == running:
            return
        self.running = running
        self.display = bool(self.running)
        self.tick()

    def tick(self) -> None:
        if not self.running:
            return
        self._frame = (self._frame + 1) % len(SPINNER_FRAMES)
        names = " and ".join(filter(None, (", ".join(self.running[:-1]), self.running[-1])))
        verb = "is" if len(self.running) == 1 else "are"
        self.update(f"{SPINNER_FRAMES[self._frame]} {names} {verb} running...")
