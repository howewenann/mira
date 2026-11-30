"""Bounded transcript text with the complete Rich content retained for expansion."""
from __future__ import annotations

from rich.console import Console
from rich.text import Text
from textual import on
from textual.containers import Vertical
from textual.events import Resize
from textual.widgets import Button, Static


class TranscriptPreview(Vertical):
    """Share thinking/output previews without truncating their underlying content."""

    def __init__(self, text: Text, *, label: str, limit: int = 0, tail: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.content = text.copy()
        self.label, self.limit = label, limit
        self.tail = tail
        self.expanded = False
        self.body = Static(classes="transcript-preview-text")
        self.hint = Static(classes="transcript-preview-hint")
        self.more = Button(f"Show full {label}", compact=True, classes="transcript-more")
        self._projection = None

    def compose(self):
        yield self.body
        yield self.hint
        yield self.more

    def update(self, text: Text) -> None:
        if text == self.content:
            return
        self.content = text.copy()
        self._project()

    def on_mount(self) -> None:
        self.call_after_refresh(self._project)

    def on_resize(self, event: Resize) -> None:
        self._project()

    def on_show(self) -> None:
        self.call_after_refresh(self._project)

    @property
    def projection_pending(self) -> bool:
        width = max(1, self.body.content_size.width or self.content_size.width)
        return self._projection != (self.content, width, self.expanded, self.tail)

    def _projection_finished(self) -> None:
        detail = next((parent for parent in self.ancestors if parent.has_class("activity-detail")), None)
        if detail is not None:
            detail.turn.reveal(detail, False)

    def _project(self) -> None:
        if (not self.is_mounted or not self.display or self.content_size.width <= 0
                or any(not parent.display for parent in self.ancestors)):
            return
        width = max(1, self.body.content_size.width or self.content_size.width)
        key = (self.content.copy(), width, self.expanded, self.tail)
        if key == self._projection:
            return
        self._projection = key
        if self.expanded:
            self.body.update(self.content)
            self.hint.display = False
            self.more.display = True
            self.more.label = "Show less"
            self._projection_finished()
            return
        # Native Rich wrapping counts rendered rows, including long single lines.
        # Historical text is processed only when its contents/width/view changes.
        lines = self.content.wrap(Console(width=width), width, overflow="fold", no_wrap=False)
        preview = Text("\n").join(lines[-10:] if self.tail else lines[:10])
        if self.limit:
            preview = preview[:self.limit]
        truncated = len(lines) > 10 or (self.limit and len(self.content) > self.limit)
        self.body.update(self.content if not truncated else preview)
        self.more.display = bool(truncated)
        self.hint.display = bool(truncated)
        hidden = max(0, len(lines) - len(preview.wrap(Console(width=width), width)))
        self.hint.update(f"… {hidden} more wrapped lines" if hidden else "… output truncated")
        self.more.label = f"Show full {self.label}"
        self._projection_finished()

    @on(Button.Pressed, ".transcript-more")
    def toggle_content(self, event: Button.Pressed) -> None:
        if event.button is not self.more:
            return
        event.stop()
        # Return focus to the stable disclosure before shrinking a long detail.
        detail = next(parent for parent in self.ancestors if parent.has_class("activity-detail"))
        live = detail.describe().state in {"preparing", "running"}
        if live:
            detail._title.focus(scroll_visible=False)
            detail.turn.reveal(detail, True)
        else:
            detail.anchor_title()
        self.expanded = not self.expanded
        self._project()
        if not self.expanded and not live:
            self.call_after_refresh(detail.reveal_title)
