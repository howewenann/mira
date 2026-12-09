"""Roster and composer activity for the current conversation's team."""

from rich.text import Text
from textual.widgets import ListItem, ListView, Static

from agent.teams.registry import ACTIVE
from ui.shared.terminal.spinners import SPINNER_FRAMES


class TeamRosterItem(ListItem):
    def __init__(self, member_id: str, label: str) -> None:
        self.member_id = member_id
        self.label_text = label
        self.label = Static(Text(label), classes="team-member-label")
        super().__init__(self.label, disabled=member_id == "disabled")


class TeamRoster(ListView):
    """Native drawer selection carries the registry's logical member ID."""

    def __init__(self) -> None:
        super().__init__(id="team-panel", initial_index=None)
        self._rows: dict[str, TeamRosterItem] = {}

    def reconcile(self, members: tuple[dict, ...]) -> None:
        labels = {}
        for member in members:
            status = member["status"]
            if member["pending"] == "interaction" or status == "waiting":
                status = "waiting for input"
            elif member["pending"] == "incomplete":
                status += " · recovery pending"
            unread = f" · {member['unread']} unread" if member["unread"] else ""
            labels[member["id"]] = f"{member['name']} · {status}{unread}"
        if not labels:
            labels["disabled"] = "Team mode is off"
        for member_id in self._rows.keys() - labels.keys():
            row = self._rows.pop(member_id)
            if self.highlighted_child is row:
                self.index = None
            row.display = False
            row.remove()
        for member_id, label in labels.items():
            if row := self._rows.get(member_id):
                if row.label_text != label:
                    row.label_text = label
                    row.label.update(Text(label))
            else:
                row = TeamRosterItem(member_id, label)
                self._rows[member_id] = row
                self.append(row)


class TeamActivity(Static):
    """Animate the current working roster without consulting the backend."""

    def __init__(self) -> None:
        super().__init__(id="team-activity", markup=False)
        self.working: tuple[str, ...] = ()
        self._frame = 0
        self.display = False

    def reconcile(self, members: tuple[dict, ...]) -> None:
        working = tuple(member["name"] for member in members
                        if member["status"] in ACTIVE and member["pending"] == "none")
        if self.working == working:
            return
        self.working = working
        self.display = bool(self.working)
        self.tick()

    def tick(self) -> None:
        if not self.working:
            return
        self._frame = (self._frame + 1) % len(SPINNER_FRAMES)
        names = " and ".join(filter(None, (", ".join(self.working[:-1]), self.working[-1])))
        verb = "is" if len(self.working) == 1 else "are"
        self.update(f"{SPINNER_FRAMES[self._frame]} {names} {verb} working...")
