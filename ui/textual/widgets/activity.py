"""Presentation-only activity groups shared by Chat and the Inspector.

Execution state stays in ChatLog's existing projections and the source widgets.
Disclosures retain those widgets; they never reconstruct completed content.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import time

from rich.table import Table
from rich.text import Text
from textual import on
from textual.containers import Vertical
from textual.events import Click, Resize
from textual.widget import Widget
from textual.widgets import Collapsible, Static
from textual.widgets._collapsible import CollapsibleTitle

from ui.shared.rubric import format_elapsed
from ui.shared.terminal.spinners import SPINNER_FRAMES
from ui.textual.widgets.transcript_preview import TranscriptPreview


CATEGORY_COLORS = {
    "Thinking": "#82909A", "Tools": "#8FA3B8", "Subagents": "#B7A4E8",
    "Rubric": "#C58FD6", "Plans": "#A0B86B", "Goals": "#C58FD6",
    "Workflows": "#5BB8B1", "Activity": "#7D9BD1",
}
STATUS = {"completed": ("✓", "#7FBE72"), "failed": ("×", "#D96B66"),
          "interrupted": ("×", "#D96B66"), "cancelled": ("–", "#D6B35A"),
          "waiting": ("!", "#D6B35A")}


@dataclass(frozen=True)
class ActivityLabel:
    name: str
    preview: str = ""
    state: str = "completed"
    duration_ms: int | None = None


def activity_line(glyph: str, text: Text, duration: str) -> Table:
    line = Table.grid(expand=True, padding=0)
    line.add_column(width=2, no_wrap=True)
    line.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    line.add_column(width=max(6, len(duration)), justify="right", no_wrap=True)
    line.add_row(glyph + " ", text, Text(duration, style="#82909a"))
    return line


class ActivityTitle(CollapsibleTitle):
    """Native disclosure handling with a Rich grid for the right-hand clock."""

    BINDINGS = [("space", "toggle_collapsible", "Toggle activity"),
                ("up", "previous_activity", "Previous activity"),
                ("down", "next_activity", "Next activity")]

    def _update_label(self) -> None:
        # CollapsibleTitle owns the disclosure state and Enter/click events.
        if isinstance(self.parent, ActivityDetail):
            self.parent.refresh_title()

    def action_previous_activity(self) -> None:
        self.screen.focus_previous("ActivityTitle")

    def action_next_activity(self) -> None:
        self.screen.focus_next("ActivityTitle")


class ActivityDetail(Collapsible):
    """One native Collapsible at its chronological position inside a keyline.

    Closed details compose on first expansion. This avoids mounting hundreds of
    TextAreas/Markdowns just to restore a collapsed transcript. Once mounted they
    remain in place: native display changes preserve editors, focus and identity.
    """

    def __init__(self, source: Widget, category: str, describe: Callable[[], ActivityLabel],
                 turn: ActivityTurn) -> None:
        self.source, self.category, self.describe, self.turn = source, category, describe, turn
        self.group: Vertical | None = None
        self.started_at = None if turn.started_at is None else time.monotonic()
        self.duration_ms: int | None = None
        super().__init__(collapsed=describe().state != "waiting", classes="activity-detail")
        self._title = ActivityTitle(label="", collapsed_symbol="▸", expanded_symbol="▾",
                                    collapsed=self.collapsed)
        source.add_class("activity-content")

    def compose(self):
        yield self._title
        with self.Contents():
            if not self.collapsed:
                yield self.source

    def on_mount(self) -> None:
        self.refresh_title()

    @on(Collapsible.Expanded)
    async def mount_detail(self, event: Collapsible.Expanded) -> None:
        if event.collapsible is self:
            self.turn.reveal(self, True)
            if not self.source.is_attached:
                await self.query_one(self.Contents).mount(self.source)
            self.refresh_title()

    def on_resize(self, event: Resize) -> None:
        self.turn.reveal(self, False)

    @on(Collapsible.Collapsed)
    def reset_previews(self, event: Collapsible.Collapsed) -> None:
        if event.collapsible is self:
            for preview in self.query(TranscriptPreview):
                preview.expanded = False
                # Hidden contents defer projection until their next reveal.
                preview._project()

    @on(CollapsibleTitle.Toggle)
    def preserve_disclosure_anchor(self, event: CollapsibleTitle.Toggle) -> None:
        self.anchor_title()

    def anchor_title(self) -> None:
        self.turn.pause()
        self._title.focus(scroll_visible=False)

    def reveal_title(self) -> None:
        self._title.scroll_visible(animate=False, immediate=True)

    def scroll_visible(self, *args, **kwargs):
        # Expanded handles scrolling after lazy composition. Suppress the native
        # whole-widget reveal, including callbacks from hidden child collapses.
        return None

    def refresh_title(self) -> None:
        value = self.describe()
        symbol, color = STATUS.get(value.state, (SPINNER_FRAMES[self.turn.frame % len(SPINNER_FRAMES)], "#5BB8B1"))
        text = Text(symbol + " ", style=color)
        text.append(value.name, style=CATEGORY_COLORS[self.category])
        if value.preview:
            text.append("  " + " ".join(value.preview.split()), style="#82909a")
        duration_ms = value.duration_ms
        if duration_ms is None and self.started_at is not None:
            if value.state in STATUS and value.state != "waiting" and self.duration_ms is None:
                self.duration_ms = round((time.monotonic() - self.started_at) * 1000)
            duration_ms = self.duration_ms
            if duration_ms is None:
                duration_ms = round((time.monotonic() - self.started_at) * 1000)
        duration = format_elapsed(duration_ms) if duration_ms is not None else ""
        glyph = self._title.collapsed_symbol if self.collapsed else self._title.expanded_symbol
        self._title.update(activity_line(glyph, text, duration), layout=False)


class ActivitySummary(Static, can_focus=True):
    BINDINGS = [("enter,space", "toggle", "Toggle activity")]

    def __init__(self) -> None:
        super().__init__(classes="activity-summary")

    def on_click(self, event: Click) -> None:
        event.stop()
        self.focus(scroll_visible=False)
        self.action_toggle()

    def action_toggle(self) -> None:
        self.parent.toggle()


class ActivityTurn(Vertical):
    """A user interaction's presentation, with messages kept between activities."""

    def __init__(self, turn_id: str, pause: Callable[[], None],
                 reveal: Callable[[ActivityDetail, bool], None], *, historical: bool = False,
                 show_summary: bool = True) -> None:
        self.summary = ActivitySummary()
        self.show_summary = show_summary
        self.summary.display = show_summary
        self.body = Vertical(classes="activity-body")
        super().__init__(self.summary, self.body, classes="activity-turn")
        self.turn_id, self.pause, self.reveal = turn_id, pause, reveal
        self.items: list[Widget] = []
        self.notices: set[Widget] = set()
        self.group: Vertical | None = None
        self.final: Widget | None = None
        self.state = "completed" if historical else "running"
        self.started_at = None if historical else time.monotonic()
        self.duration_ms: int | None = None
        self.expanded = not historical or not show_summary
        self.frame = 0

    @staticmethod
    def append(container: Widget, widget: Widget) -> None:
        if container.is_attached:
            container.mount(widget)
        else:
            # Native composition queues children until their parent attaches.
            container.compose_add_child(widget)

    def add_message(self, widget: Widget) -> None:
        self.display = True
        self.group = None
        self.final = widget
        self.items.append(widget)
        self.append(self.body, widget)
        self.refresh_summary()

    def add_notice(self, widget: Widget) -> None:
        self.group = None
        self.notices.add(widget)
        self.append(self.body, widget)

    def add_activity(self, source: Widget, category: str,
                     describe: Callable[[], ActivityLabel]) -> ActivityDetail:
        self.display = True
        detail = ActivityDetail(source, category, describe, self)
        if category != "Rubric":
            self.final = None
        if self.group is None:
            self.group = Vertical(classes="activity-keylines")
            self.append(self.body, self.group)
        self.append(self.group, detail)
        detail.group = self.group
        self.items.append(detail)
        self.refresh_summary()
        return detail

    def remove_item(self, item: Widget) -> None:
        if item in self.items:
            self.items.remove(item)
        if self.final is item:
            self.final = None
        if isinstance(item, ActivityDetail) and not any(
            isinstance(other, ActivityDetail) and other.group is item.group for other in self.items
        ):
            item.group.display = False
            if self.group is item.group:
                self.group = None
        item.display = False
        item.remove()
        self.display = bool(self.items or self.notices)
        self.refresh_summary()

    def finish(self, state: str = "completed") -> None:
        required = [item for item in self.items if isinstance(item, ActivityDetail)
                    and item.describe().state == "waiting"]
        self.state = "waiting" if required else state
        if self.started_at is not None:
            self.duration_ms = round((time.monotonic() - self.started_at) * 1000)
        self.expanded = not self.show_summary or self.state != "completed"
        for item in required:
            item.collapsed = False
        self._visibility()
        self.refresh_summary()

    def toggle(self) -> None:
        if not self.show_summary:
            return
        self.pause()
        if self.state == "waiting" or any(
            isinstance(item, ActivityDetail) and item.describe().state == "waiting" for item in self.items
        ):
            return
        self.expanded = not self.expanded
        self._visibility()
        self.refresh_summary()

    def _visibility(self) -> None:
        if not self.expanded:
            for item in self.items:
                if isinstance(item, ActivityDetail):
                    item.collapsed = True
        for child in self.body.children:
            child.display = self.expanded or (
                child is self.final and self.state not in {"running", "waiting", "cancelling"}
            ) or child in self.notices
            if child.has_class("activity-keylines") and not any(
                isinstance(item, ActivityDetail) and item.group is child for item in self.items
            ):
                child.display = False

    def refresh_summary(self) -> None:
        if not self.show_summary:
            return
        counts = Counter(item.category if isinstance(item, ActivityDetail) else "Messages"
                         for item in self.items if item is not self.final or self.state not in {"completed", "failed", "cancelled"})
        symbol, color = STATUS.get(self.state, (SPINNER_FRAMES[self.frame % len(SPINNER_FRAMES)], "#5BB8B1"))
        text = Text(symbol, style=color)
        text.append(" Activity", style="#5BB8B1")
        for index, (category, count) in enumerate(counts.items()):
            text.append("   " if index == 0 else " · ", style="#82909a")
            name = category.lower()
            if count == 1:
                name = name.rstrip("s")
            text.append(f"{count} {name}", style="#98A5AC")
        duration = self.duration_ms
        if duration is None and self.started_at is not None:
            duration = round((time.monotonic() - self.started_at) * 1000)
        clock = format_elapsed(duration) if duration is not None else "Completed"
        self.summary.update(activity_line("▾" if self.expanded else "▸", text, clock), layout=False)
        self.frame += 1

    def on_mount(self) -> None:
        self._visibility()
        self.refresh_summary()
