"""Compare native Textual Activity header styles (no MIRA imports).

Place in MIRA/probe/, activate MIRA's environment, and run from probe/:
    python activity_background_probe.py

Click a header, or use Tab / Enter / Space. Compare idle, hover and focus.
All four header frames are three terminal rows high. No manual border drawing.
"""
from rich.table import Table
from rich.text import Text
import textual
from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.events import Click
from textual.widgets import Static, Button


class Summary(Static, can_focus=True):
    BINDINGS = [("enter,space", "toggle", "Toggle activity")]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.expanded = False
        self.refresh_summary()

    def refresh_summary(self):
        # Same Rich grid technique as the current transcript probe.
        line = Table.grid(expand=True, padding=0)
        line.add_column(width=2, no_wrap=True)
        line.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        line.add_column(width=6, justify="right", no_wrap=True)
        label = Text("✓", style="#7FBE72")
        label.append(" Activity", style="#5BB8B1")
        label.append("   1 thinking · 1 message · 5 tools", style="#98A5AC")
        line.add_row("▾ " if self.expanded else "▸ ", label,
                     Text("00:18", style="#82909A"))
        self.update(line, layout=False)

    def on_click(self, event: Click):
        event.stop()
        self.focus(scroll_visible=False)
        self.action_toggle()

    def action_toggle(self):
        self.expanded = not self.expanded
        self.refresh_summary()


class BackgroundProbe(App):
    CSS = """
    Screen { background: #0c0f10; color: #e8edef; }
    #samples { height: 1fr; padding: 0 1; }
    .heading { height: 1; color: #82909a; margin: 1 0 0 0; }
    Summary { width: 1fr; height: 1; padding: 0 1; margin: 0;
              border: none; background: #142326; text-style: none;
              pointer: pointer; }
    Summary:hover, Summary:focus { background: #17313a; text-style: none; }

    /* A: reproduce the current approved legacy probe's header styling. */
    Summary.baseline, Summary.baseline:hover, Summary.baseline:focus {
        height: 3; border: solid #5bb8b1;
    }

    /* B: normal border on a transparent parent, fill ONLY the child. */
    .frame { height: 3; width: 1fr; margin: 0; padding: 0;
             background: transparent; border: solid #5bb8b1; }
    .frame > Summary { height: 1; }

    /* C: native keyline in transparent margin cells. */
    .keyframe { height: 3; width: 1fr; margin: 0; padding: 0;
                background: transparent; border: none;
                keyline: thin #5bb8b1; }
    .keyframe > Summary { height: 1; margin: 1; }

    /* D: no fill at all, stronger border gives visible keyboard focus. */
    Summary.border-only {
        height: 3; border: solid #5bb8b1; background: transparent;
    }
    Summary.border-only:hover, Summary.border-only:focus {
        border: solid #a5f5ef; background: transparent; text-style: none;
    }

    .answer { height: 3; border: solid #5bb8b1; padding: 0 1;
              margin: 0; color: #e8edef; background: transparent; }
    #clear { height: 1; min-height: 1; width: auto; min-width: 0;
             margin: 1 0 0 0; padding: 0 1; border: none; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="samples"):
            yield Static(f"Textual {textual.__version__} | Click / Tab / Enter / Space", classes="heading")
            yield Static("A — Current: border and fill on the same widget", classes="heading")
            yield Summary(classes="baseline", id="a")
            yield self.answer()
            yield Static("B — Native border, background only inside", classes="heading")
            with Vertical(classes="frame"):
                yield Summary(id="b")
            yield self.answer()
            yield Static("C — Native keyline, background only inside", classes="heading")
            with Vertical(classes="keyframe"):
                yield Summary(id="c")
            yield self.answer()
            yield Static("D — Border only, no background fill", classes="heading")
            yield Summary(classes="border-only", id="d")
            yield self.answer()
            yield Button("Clear Activity focus", id="clear", compact=True)

    @staticmethod
    def answer():
        result = Static("All tests pass. The execution paths have been identified.", classes="answer")
        result.border_title = "mira"
        return result


if __name__ == "__main__":
    BackgroundProbe().run()
