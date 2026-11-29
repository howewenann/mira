"""MIRA native legacy-first transcript probe (not production integration).

Place in repo/probe/; run from repository root with MIRA's normal environment:
  python -B probe/mira_legacy_transcript_probe.py
  python -B probe/mira_legacy_transcript_probe.py --check --out <temporary-directory>
Reference: legacy widgets and current ChatLog/Inspector (Textual 8.2.8).
Phase 2C compatibility uses frozen probe-only UI dependencies in _legacy_ui/.
No model, Core session, network or external tools are invoked. Only fixture events.
Live: Next advances initial working, reasoning, 50 reads, running tool,
mid-loop working, resumed reasoning/final response, then approval and resume.
1+5 shows one thinking and five tool calls as a single group (click Activity).
Inspect opens the actual Inspector subclass using the same probe ChatLog; Next
streams fixture events through waiting, resumed, completed and replay states.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import json
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'ui/textual/styles/mira.tcss').exists():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
if not (ROOT / 'ui/textual/styles/mira.tcss').is_file():
    raise SystemExit('Run from the MIRA checkout or put this file in its probe/ directory.')

from rich.console import Console
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.events import Click, Key, Resize
from textual.widgets import Button, Label, Static
from textual.worker import WorkerCancelled
from ui.shared.rubric import format_elapsed
from ui.shared.terminal.spinners import SPINNER_FRAMES
from _legacy_ui.assistant_turn import CATEGORY_COLORS as ORIGINAL_COLORS, TurnSummary, activity_line
from _legacy_ui.inspector import Inspector
from mira.api import InspectionEvent, InspectionUpdate, LiveInspection

CATEGORY_COLORS = {**ORIGINAL_COLORS, "Thinking": "#82909A"}
from _legacy_ui.chat_log import ChatLog, AssistantBubble, PlanBubble, GoalBubble
from _legacy_ui.tool_bubble import ToolBubble, SubagentHistoryAnchor, compact_tool_args
from ui.textual.widgets.rubric_bubble import RubricVerifierBubble, RubricGraderBubble, RubricInspectionSelected
from ui.textual.widgets.workflow_bubble import WorkflowTreeBubble, WorkflowNodeSelected, WorkflowFinalStateSelected, WorkflowAgentSelected
from ui.textual.widgets.status_bar import StatusBar, TelemetryBar
from ui.textual.widgets.prompt_box import PromptBox
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.textual.widgets.subagent_panel import SubagentsPanel, SubagentSelected

# Transcript-specific CSS; original widget appearance retained except external spacing.
CSS = '''
.probe-toolbar { height: auto; width: 1fr; layout: horizontal; }
.probe-toolbar Button { width: auto; min-width: 0; height: 3; }
#probe-help { height: 1; color: #82909a; }
#chat-log, #inspector { height: 1fr; }
#inspector-log { height: 1fr; width: 1fr; }
.probe-turn { height: auto; width: 1fr; margin: 0; padding: 0; border: none; background: transparent; }
TurnSummary.probe-summary { height: 3; width: 1fr; border: solid #5bb8b1; padding: 0 1; margin: 0; background: #142326; text-style: none; }
TurnSummary.probe-summary:hover, TurnSummary.probe-summary:focus { border: solid #5bb8b1; background: #17313a; text-style: none; }
/* Shared by both ProbeChatLog instances; no external blank rows. */
ProbeChatLog > .message, .probe-turn-body > .message { margin: 0; }
.probe-turn-body { height: auto; width: 1fr; margin: 0; padding: 0; }
.probe-keylines { height: auto; width: 1fr; keyline: thin #51696c; margin: 0; padding: 0; overflow: hidden hidden; }
.probe-keylines > .probe-activity { height: auto; width: 1fr; margin: 1; padding: 0; border: none; }
.probe-row-header { height: 1; width: 1fr; padding: 0 1; }
.probe-row-header:hover, .probe-row-header:focus { background: #17313a; text-style: none; }
.probe-activity.expanded > .probe-row-header { background: #17313a; }
.probe-status-glyph { width: 2; height: 1; }
.probe-row-header .activity-duration { width: 8; }
.probe-detail { height: auto; width: 1fr; padding: 0 1; margin: 0; }
.probe-detail > .message { height: auto; border: none; padding: 0; margin: 0; }
.probe-detail .tool-args-editor { margin: 0; }
.probe-detail .tool-output { background: #0c1012; padding: 0 1; }
.probe-detail .rubric-phase-status, .probe-detail .workflow-overall-status { display: none; }
Button.probe-more, Button.probe-more:hover, Button.probe-more:focus, Button.probe-more.-active {
    height: 1; min-height: 1; width: auto; min-width: 0;
    border: none; padding: 0; margin: 0;
    color: #5bb8b1; background: transparent; background-tint: transparent;
    tint: transparent; text-style: none; text-align: left; content-align: left middle;
}
Button.probe-more:hover, Button.probe-more:focus { text-style: underline; }
.probe-hidden-count { height: auto; color: #82909a; }
.probe-reason-preview { height: auto; color: #B8C2C9; }

'''


def as_text(value: Any) -> Text:
    return value.copy() if isinstance(value, Text) else Text(str(value or ''))


def wrapped_lines(value: Text, width: int) -> list[Text]:
    """Count actual wrapped terminal rows, not newline-delimited strings."""
    width = max(1, width)
    return list(value.wrap(Console(width=width), width, overflow='fold', no_wrap=False))


class InlineTool(ToolBubble):
    """Reuse the actual argument editor, output Static, status data and anchor.

    The inherited Collapsible is deliberately not composed; there is no second
    arguments toggle. The full retained output stays in ToolBubble._output_text.
    """
    def __init__(self, name: str, args: Any, *, draft=False):
        super().__init__(name, args, draft=draft, collapse_output=False)
        self.full_output = False
        self.hidden_count = Static(classes='probe-hidden-count')
        self.more = Button('Show full output', compact=True, classes='probe-more')
        self.probe_state = 'preparing' if draft else 'running'

    def compose(self) -> ComposeResult:
        yield self.args_editor
        yield self.output
        yield self.hidden_count
        yield self.more
        yield self.subagents_anchor

    def on_mount(self):
        self._project_output()

    def on_resize(self, event: Resize):
        self.call_after_refresh(self._project_output)

    def update_details(self, output: Text, status: Text):
        # Keep the original complete data and original lifecycle vocabulary.
        super().update_details(output, status)
        self._project_output()

    def _project_output(self):
        full = self._output_text
        width = max(1, self.output.content_size.width or (self.size.width - 2 if self.size.width > 2 else 72))
        lines = wrapped_lines(full, width)
        # Preserve the old 240-character limit as well as a 10-row preview.
        prefix = Text('\n').join(lines[:10])
        preview = prefix[:240]
        truncated = len(lines) > 10 or len(prefix.plain) > 240
        visible = bool(full.plain)
        self.output.update(full if self.full_output else preview)
        self.output.display = visible
        self.hidden_count.display = visible and truncated and not self.full_output
        if self.hidden_count.display:
            hidden = max(0, len(lines) - len(wrapped_lines(preview, width)))
            self.hidden_count.update(f'… {hidden} more wrapped lines' if hidden else '… output truncated')
        self.more.display = visible and truncated
        self.more.label = 'Show less' if self.full_output else 'Show full output'

    @on(Button.Pressed, '.probe-more')
    def toggle_output(self, event: Button.Pressed):
        if event.button is not self.more:
            return
        event.stop()
        row = self.ancestors_row()
        row.pause_for_expansion()
        self.full_output = not self.full_output
        self._project_output()
        if not self.full_output:
            row.reveal_header()

    def ancestors_row(self):
        return next(w for w in self.ancestors if isinstance(w, InlineRow))


class RowHeader(Horizontal, can_focus=True):
    BINDINGS = [('enter,space', 'toggle', 'Toggle activity')]

    def action_toggle(self):
        self.parent.toggle()

    def on_click(self, event: Click):
        event.stop()
        self.focus(scroll_visible=False)
        self.action_toggle()

    def on_key(self, event: Key):
        if event.key in {'up', 'down'}:
            group = self.parent.parent
            if isinstance(group, ActivityGroup):
                headers = [r.header for r in group.children if isinstance(r, InlineRow)]
                i = headers.index(self) + (1 if event.key == 'down' else -1)
                if 0 <= i < len(headers):
                    event.stop()
                    headers[i].focus(scroll_visible=False)
                    headers[i].scroll_visible(animate=False, immediate=True)


@dataclass(eq=False)
class Entry:
    widget: Any
    category: str
    attention: bool = False
    completed: bool = False
    started_at: float = 0.0
    duration_ms: int | None = None
    row: Any = None


class InlineRow(Vertical):
    """Native keyline child: one header, optionally its own original widget.

    It never moves when a call completes. Child widgets are mounted once.
    """
    def __init__(self, entry: Entry, *, opened=False):
        super().__init__(classes='probe-activity')
        self.entry = entry
        self.opened = opened
        self.full_reason = False
        self.expansion = Label('▸', classes='activity-glyph')
        self.status = Label('·', classes='probe-status-glyph')
        self.name_label = Label(markup=False, classes='activity-label')
        self.preview = Label(markup=False, classes='activity-preview')
        self.duration = Label(markup=False, classes='activity-duration')
        self.header = RowHeader(self.expansion, self.status, self.name_label, self.preview, self.duration, classes='probe-row-header')
        self.detail = Vertical(classes='probe-detail')
        self.reason_preview = Static(classes='probe-reason-preview')
        self.reason_hidden = Static(classes='probe-hidden-count')
        self.reason_more = Button('Show full thinking', compact=True, classes='probe-more')
        self.frame = 0

    def compose(self):
        yield self.header
        with self.detail:
            # Actual ChatLog reasoning Static retains complete content, including
            # while the preview is shown. No parallel transcript store.
            yield self.entry.widget
            if self.entry.category == 'Thinking':
                yield self.reason_preview
                yield self.reason_hidden
                yield self.reason_more

    def on_mount(self):
        self.apply_open()
        self.refresh_row()

    def on_resize(self, event: Resize):
        if self.entry.category == 'Thinking' and self.opened:
            self.call_after_refresh(self.refresh_reason)

    def pause_for_expansion(self):
        # The same text-link design is used in both states. Return focus to the
        # stable header before moving the toggle to the bottom of full content.
        # Otherwise the focused Button can acquire a different appearance and
        # the focus scroll may reveal the very end of a long expansion.
        chat = next(w for w in self.ancestors if isinstance(w, ChatLog))
        chat._pause_tail()
        self.header.focus(scroll_visible=False)
        return chat

    def reveal_header(self):
        chat = self.pause_for_expansion()
        # After layout shrinks, anchor against the actual native row position.
        chat.call_after_refresh(lambda: chat.scroll_to_widget(self.header, top=True, animate=False, immediate=True))

    def toggle(self):
        chat = next(w for w in self.ancestors if isinstance(w, ChatLog))
        chat._pause_tail()
        self.opened = not self.opened
        if not self.opened:
            self.full_reason = False
            if isinstance(self.entry.widget, InlineTool):
                self.entry.widget.full_output = False
                self.entry.widget._project_output()
        self.apply_open()
        if not self.opened:
            self.reveal_header()

    def apply_open(self):
        self.set_class(self.opened, 'expanded')
        self.expansion.update('▾' if self.opened else '▸')
        self.detail.display = self.opened
        if self.entry.category == 'Thinking':
            self.refresh_reason()

    def refresh_reason(self):
        if self.entry.category != 'Thinking':
            return
        widget = self.entry.widget
        full = as_text(widget.content)
        width = max(1, self.detail.content_size.width or (self.size.width - 2 if self.size.width > 2 else 72))
        lines = wrapped_lines(full, width)
        truncated = len(lines) > 10
        preview = lines[:10] if self.entry.completed else lines[-10:]
        widget.display = self.full_reason or not truncated
        self.reason_preview.display = truncated and not self.full_reason
        self.reason_hidden.display = truncated and not self.full_reason
        self.reason_more.display = truncated
        if truncated:
            self.reason_preview.update(Text('\n').join(preview))
            self.reason_hidden.update(f'… {len(lines) - 10} more wrapped lines')
        self.reason_more.label = 'Show less' if self.full_reason else 'Show full thinking'

    @on(Button.Pressed, '.probe-more')
    def toggle_thinking(self, event: Button.Pressed):
        if event.button is not self.reason_more:
            return
        event.stop()
        self.pause_for_expansion()
        self.full_reason = not self.full_reason
        self.refresh_reason()
        if not self.full_reason:
            self.reveal_header()

    def refresh_row(self):
        e, w = self.entry, self.entry.widget
        category = e.category
        color = CATEGORY_COLORS.get(category, '#7D9BD1')
        state = 'done' if e.completed else 'running'
        name = category.rstrip('s').lower()
        preview = ''
        duration = e.duration_ms
        if isinstance(w, InlineTool):
            name = w.tool_name
            preview = compact_tool_args(w.arguments, limit=None)
            state = w.probe_state
            duration = getattr(w, 'duration_ms', None)
            if duration is None:
                duration = e.duration_ms
        elif isinstance(w, (RubricVerifierBubble, RubricGraderBubble)):
            name = w.phase_name.lower()
            preview = f'pass {w.pass_number}/{w.max_iterations}'
            state = {'Complete':'done', 'Failed':'failed', 'Interrupted':'interrupted'}.get(w._terminal_label, 'running')
            duration = w._duration_ms
            w.status.display = False
            if isinstance(w, RubricVerifierBubble):
                w.model.display = False
        elif isinstance(w, (PlanBubble, GoalBubble)):
            value = w.plan if isinstance(w, PlanBubble) else w.value
            name = 'plan' if isinstance(w, PlanBubble) else 'goal'
            preview = str(value.get('title') or '')
            state = 'waiting' if value.get('status') == 'proposed' or (getattr(w, 'status', '') in {'proposed', 'pending'}) else 'done'  # review remains actionable
        elif isinstance(w, WorkflowTreeBubble):
            name, preview = 'workflow', w.workflow_name
            state = {'RUNNING':'running','WAITING':'waiting','ERROR':'failed','CANCELLED':'cancelled','INTERRUPTED':'interrupted'}.get(w.status,'done')
            duration = w.duration_ms
            w.overall_status.display = False
        elif category == 'Thinking':
            name = 'thinking'
            preview = ''
        else:
            name = str(w.border_title or category.lower())
            if w.has_class('correction'):
                color = '#7D9BD1'
            preview = ' '.join(as_text(w.content).plain.split())[:160] if isinstance(w, Static) else ''
            if w.has_class('correction'):
                state = 'waiting'
        if state in {'running','preparing','waiting'} and duration is None:
            duration = round((time.monotonic()-e.started_at)*1000)
        status, status_color = {
            'done':('✓','#7FBE72'), 'failed':('×','#D96B66'),
            'interrupted':('×','#D96B66'), 'cancelled':('–','#D6B35A'),
            'waiting':('!','#D6B35A'),
        }.get(state, (SPINNER_FRAMES[self.frame % len(SPINNER_FRAMES)], '#5BB8B1'))
        self.frame += 1
        self.name_label.styles.color = color
        self.name_label.update(name)
        self.preview.update(preview)
        self.status.styles.color = status_color
        self.status.update(status)
        self.duration.update(format_elapsed(duration) if duration is not None else '')
        if category == 'Thinking' and self.opened:
            self.refresh_reason()


class ActivityGroup(Vertical):
    """Use Textual's actual keyline geometry; variable heights are under test."""
    def __init__(self):
        super().__init__(classes='probe-keylines')


class InlineTurn(Vertical):
    """Drop-in probe projection for ChatLog's existing turn interface."""
    def __init__(self, turn_id, pause_chat):
        super().__init__(classes='probe-turn')
        self.turn_id = turn_id
        self._pause_chat = pause_chat
        self.summary = TurnSummary()
        self.summary.add_class("probe-summary")
        self.body = Vertical(classes='probe-turn-body')
        self.rows: dict[Any, Entry] = {}
        self.pending = deque()
        self._flushing = False
        self.group = None
        self.final = None
        self.expanded = True
        self.state = 'running'
        self.started = time.monotonic()
        self.elapsed = None
        self.frame = 0

    def compose(self):
        yield self.summary
        yield self.body

    def on_mount(self):
        # Textual 8.2.8 sets _is_mounted *after* dispatching Mount. Calling
        # _schedule directly here drops every entry queued before the mount.
        # Dispatch after the Mount handler returns, including finished fixtures.
        self.call_later(self._schedule)
        self.tick()

    def _schedule(self):
        if self.is_mounted and self.is_attached and self.pending and not self._flushing:
            self._flushing = True
            self.call_later(self._flush_entries)

    async def _flush_entries(self):
        try:
            while self.pending and self.is_attached:
                e = self.pending.popleft()
                if e.widget not in self.rows:
                    continue
                if e.category == 'Messages':
                    self.group = None
                    await self.body.mount(e.widget)
                else:
                    if self.group is None:
                        self.group = ActivityGroup()
                        await self.body.mount(self.group)
                    await self.group.mount(e.row)
                self._apply_visibility()
        finally:
            self._flushing = False
            if self.pending and self.is_attached:
                self._schedule()

    def add(self, widget, category, *, attention=False, historical=False):
        if widget in self.rows:
            return
        e = Entry(widget, category, attention, started_at=time.monotonic())
        self.rows[widget] = e
        if category != 'Messages':
            e.row = InlineRow(e, opened=category in {'Plans','Goals'} and attention)
        if category == 'Messages':
            self.final = widget
        elif category not in {'Rubric'}:
            self.final = None
        self.pending.append(e)
        self._schedule()
        self.tick()

    def complete(self, widget):
        e = self.rows.get(widget)
        if e is None:
            return
        if not e.completed:
            e.completed = True
            e.duration_ms = getattr(widget,'duration_ms',None)
            if e.duration_ms is None:
                e.duration_ms = round((time.monotonic()-e.started_at)*1000)
        if e.row and e.row.is_mounted:
            e.row.refresh_row()
        self.tick()

    def resume(self, widget):
        e = self.rows.get(widget)
        if e is not None:
            e.completed = False
            e.duration_ms = None
            if e.row and e.row.is_mounted:
                e.row.refresh_row()
        self.tick()

    def pin_completed(self, widget):
        # Important outcomes stay in their chronological row, with glyph visible.
        self.complete(widget)

    def forget(self, widget):
        e = self.rows.pop(widget, None)
        if e:
            target = e.row or widget
            if target.is_mounted:
                target.remove()
            if self.final is widget:
                self.final = None
        self.tick()

    def start(self):
        self.state = 'running'
        self.started = time.monotonic()
        self.elapsed = None
        self.tick()

    def finish(self, state='completed', *, historical=False):
        self.state = state
        self.elapsed = round((time.monotonic()-self.started)*1000)
        for e in self.rows.values():
            if not e.completed:
                e.completed=True
                duration=getattr(e.widget,'duration_ms',None)
                e.duration_ms=duration if duration is not None else round((time.monotonic()-e.started_at)*1000)
        if self.final is not None:
            self.final.add_class('turn-final-response')
        # Only successful terminal completion collapses history. Pending
        # artifact review is explicitly marked waiting by the fixture adapter.
        if state == 'completed':
            self.expanded = False
        self._apply_visibility()
        self.tick()

    def toggle_history(self):
        # Don't hide an unresolved action-required artifact.
        if self.state == 'waiting' and any(e.category in {'Plans','Goals'} and e.attention for e in self.rows.values()):
            return
        self._pause_chat()
        self.expanded = not self.expanded
        self._apply_visibility()
        self.tick()

    def _apply_visibility(self):
        for child in self.body.children:
            child.display = self.expanded or (child is self.final and self.state not in {'running','waiting','cancelling'})

    def tick(self):
        elapsed = self.elapsed if self.elapsed is not None else round((time.monotonic()-self.started)*1000)
        terminal = self.state in {'completed','failed','cancelled'}
        counts = Counter(e.category for e in self.rows.values() if e.widget is not self.final or not terminal)
        symbol, color = {'completed':('✓','#7FBE72'), 'waiting':('!','#D6B35A'),
                         'failed':('×','#D96B66'), 'interrupted':('!','#D6B35A'),
                         'cancelled':('–','#D6B35A')}.get(self.state,(SPINNER_FRAMES[self.frame % len(SPINNER_FRAMES)],'#5BB8B1'))
        self.frame += 1
        label = Text(symbol, style=color)
        label.append(' Activity', style='#5BB8B1')
        if counts:
            label.append('   ')
        for i, (category, count) in enumerate(counts.items()):
            if i: label.append(' · ',style='#82909a')
            name = category.lower()
            if count == 1 and name.endswith('s'): name = name[:-1]
            label.append(f'{count} {name}',style='#98A5AC')
        self.summary.update(activity_line(label,format_elapsed(elapsed),self.expanded),layout=False)
        for e in self.rows.values():
            if e.row and e.row.is_mounted:
                e.row.refresh_row()


class ProbeChatLog(ChatLog):
    """Actual production event projection, with narrowly overridden UI hooks."""
    def _ensure_turn(self, turn_id):
        turn = self._turns.get(turn_id)
        if turn is None:
            turn = InlineTurn(turn_id,self._pause_tail)
            self._turns[turn_id] = turn
        return turn

    def _mount_activity(self, widget, category, *, attention=False):
        # Track the operation's clock/identity immediately, but do not show an
        # empty assistant border during the initial silent model phase.
        # ChatLog hides its transient waiting bubble when a real event arrives.
        # Reuse the original ownership registration and add path.
        super()._mount_activity(widget, category, attention=attention)
        turn = self._widget_turns.get(widget)
        if turn is not None and not turn.is_attached:
            self.hide_waiting()
            self.mount(turn)

    def _add_tool_block(self, name, args, *, draft=False, created_at=''):
        widget = InlineTool(name,args,draft=draft)
        self._mount_activity(widget,'Tools')
        self._scroll_to_end()
        return widget

    def _update_tool_block(self,key,*,scroll=True):
        block = self._tool_blocks[key]
        w = block['widget']
        w.probe_state = (str(block.get('terminal_status') or '') or ('failed' if block.get('is_error') else 'done')) if block.get('terminal') else ('preparing' if block.get('draft') else 'running')
        if block.get('probe_waiting') and not block.get('terminal'):
            w.probe_state='waiting'
        super()._update_tool_block(key,scroll=scroll)

    def _add_block(self,title,renderable,classes,*,created_at='',inspection_id='',transient=False):
        # Retain real application's standalone bubble construction, including
        # green persisted compaction marker and animated waiting bubble.
        standalone = bool(set(classes.split()) & {'status','info','warning','error','summary','muted','command','startup','heading','success'})
        return super()._add_block(title,renderable,classes,created_at=created_at,inspection_id=inspection_id,transient=transient or standalone)

    def system_message(self,text,*,kind='system',created_at=''):
        # Original pre-phase-3 routing: notices are not agent activities.
        # A simulated failed turn is explicitly ended by the fixture, not inferred
        # from every unrelated runtime warning.
        self.finish_stream_phase()
        self._add_block('mira' if kind=='startup' else kind,Text(text),f'message {kind}',created_at=created_at,transient=True)

    def reasoning_delta(self,delta,*,created_at=''):
        super().reasoning_delta(delta,created_at=created_at)
        w = self._reasoning_block
        if w is not None and (turn:=self._widget_turns.get(w)):
            turn.tick()

    def begin_demo_turn(self, turn_id):
        self.finish_main()
        self._active_turn_id = self._operation_turn_id = turn_id
        self._ensure_turn(turn_id).start()

    def end_demo_turn(self,state='completed'):
        self.finish_main()
        self.hide_waiting()
        turn = self._turns[self._active_turn_id]
        turn.finish(state)
        self._active_turn_id = ''
        self._operation_turn_id = ''
        return turn


class ProbeInspector(Inspector):
    """Only adapts fixture inspection lifecycle; same ProbeChatLog as main.

    Production Inspector currently handles reset/append/delta; this adapter also
    supplies the child-run boundary and status to the shared renderer.
    """
    def __init__(self, provider):
        super().__init__(provider, id='inspector')
        self.transcript = ProbeChatLog(grouped=True, id='inspector-log', classes='inspection-transcript')

    def compose(self):
        with Horizontal(id='inspector-header'):
            yield Static('Inspector', id='inspector-title', markup=False)
            yield Button('x', id='inspector-close', compact=True)
        yield self.transcript

    def on_click(self, event: Click):
        # Keep native keyline / summary focus rather than stealing it.
        if isinstance(event.widget, (RowHeader, TurnSummary)) or any(isinstance(a, (RowHeader, TurnSummary)) for a in event.widget.ancestors):
            return
        super().on_click(event)

    def _replay(self):
        log = self.transcript
        log.clear_log()
        inspection = self._snapshot or self._inspection(self.inspection_id)
        if inspection is None:
            return
        for event in inspection.events:
            self._render_event(event)
        self._settle(inspection.status)

    def _render_event(self, event):
        if event.kind == 'user':
            if self.transcript._active_turn_id:
                self.transcript.end_demo_turn()
            super()._render_event(event)
            self.transcript.begin_demo_turn('inspection:' + self.inspection_id + ':' + str(len(self.transcript._turns)))
        else:
            if not self.transcript._active_turn_id:
                self.transcript.begin_demo_turn('inspection:' + self.inspection_id + ':' + str(len(self.transcript._turns)))
            super()._render_event(event)

    def _settle(self, status):
        if not self.transcript._active_turn_id:
            return
        turn = self.transcript._turns[self.transcript._active_turn_id]
        status = str(status).upper()
        if status in {'DONE','COMPLETED','SUCCESS','SUCCEEDED','ERROR','FAILED','CANCELLED'}:
            self.transcript.end_demo_turn({'ERROR':'failed','FAILED':'failed','CANCELLED':'cancelled'}.get(status,'completed'))
        else:
            turn.state = 'waiting' if status in {'WAITING','INTERRUPTED'} else 'running'
            turn.tick()

    def update_inspection(self, inspection_id, update):
        super().update_inspection(inspection_id, update)
        if inspection_id == self.inspection_id and update.operation == 'status':
            snapshot = self._inspection(inspection_id)
            if snapshot is not None:
                self._settle(snapshot.status)


SOURCE = '\n'.join(f'{i+1:3}  {("from pathlib import Path", "def run(state):", "    return execute(state)", "# inspect transcript")[i%4]}' for i in range(350))
REASON = '\n'.join(f'{i+1:3}  Inspect event identity and verify the existing transcript scroll anchor.' for i in range(400))
TESTS = '\n'.join(f'test_transcript.py::test_case_{i+1} PASSED' for i in range(38))+'\n38 passed'
PLAN = dict(id='probe-plan',title='Fix transcript scrolling',objective='Prevent unwanted viewport jumps.',context_and_constraints='Use actual MIRA widgets; retain the API.',key_changes=['Preserve chronological activity rows','Use bounded previews'],test_plan=['Run native scroll and streaming checks'],assumptions=['Native keylines can contain variable-height children'],success_criteria='Every tool call remains visible. The viewport stays stable.',status='proposed',rubric_enabled=True,rubric_iterations=3)
GOAL = dict(id='probe-goal',title='Stable transcript rendering',objective='Maintain a readable live transcript.',success_criteria='Every call remains visible. All regression tests pass.',status='proposed',rubric_enabled=True,rubric_iterations=3)


class ProbeApp(App):
    CSS_PATH = Path(__file__).resolve().parent / '_legacy_ui/mira.tcss'
    CSS = CSS
    BINDINGS = [('ctrl+q','quit','Quit'), ('escape','close_inspection','Close Inspector')]

    def __init__(self, scenario='tools'):
        super().__init__()
        self.scenario = scenario
        self.chat = ProbeChatLog(grouped=True,id='chat-log',subagent_runs_provider=lambda:[{'origin_event_id':42},{'origin_event_id':42}])
        self.inspections = {}
        self.inspector = ProbeInspector(self.inspections.get)
        self.inspection_stage = 0
        self.panel = SubagentsPanel(id='subagents-panel')
        self.statusbar = StatusBar(id='status')
        self.telemetry = TelemetryBar(id='telemetry-bar')
        self.prompt_panel = PromptPanel()
        self.prompt = PromptBox()
        self.serial = 0
        self.busy = False
        self.stage = 0
        self.artifact_kind = None
        self.approval_worker = None
        self.loading = False

    def compose(self):
        with Horizontal(id='status-row'):
            yield self.statusbar
        with Horizontal(classes='probe-toolbar'):
            for label,id_ in [('Tools','tools'),('1+5','contiguous'),('States','states'),('Plan','plan'),('Goal','goal'),('Rubric','rubric'),('Workflow','workflow')]:
                yield Button(label,id=f'probe-{id_}',compact=True)
        with Horizontal(classes='probe-toolbar'):
            for label,id_ in [('Agents','agents'),('System','system'),('Live','live'),('Next','next'),('Inspect','inspect'),('Chat','chat')]:
                yield Button(label,id=f'probe-{id_}',compact=True)
        yield Static('Probe scenarios • click row / Enter • Up/Down navigate rows • Next advances simulation',id='probe-help')
        yield self.chat
        yield self.inspector
        yield self.prompt_panel
        yield self.panel
        yield self.prompt
        yield self.telemetry

    async def on_mount(self):
        self.panel.display = False
        self.inspector.display = False
        self.set_interval(.12,self.tick)
        self.set_interval(.3,self.refresh_status)
        await self.load(self.scenario)

    def refresh_status(self):
        self.statusbar.set_state(mode='ACT',model_name='probe-model',state='running' if self.busy else 'ready',turns=len(self.chat._turns),busy=self.busy)
        self.telemetry.set_state(model_name='probe-model',turns=len(self.chat._turns))

    def tick(self):
        if self.loading:
            return
        self.chat.tick_waiting()
        self.chat.tick_tools()
        self.chat.tick_rubrics()
        self.chat.tick_workflows()
        self.chat.tick_compaction()
        self.chat.tick_mcp_activity()
        for log in (self.chat, self.inspector.transcript):
            if log is not self.chat:
                log.tick_tools()
                log.tick_waiting()
            for turn in log._turns.values():
                if turn.state in {'running','waiting','cancelling','interrupted'}:
                    turn.tick()

    def begin(self,prompt=None,*,planning=False):
        if prompt is not None:
            self.chat.user_message(prompt,planning=planning)
        self.serial+=1
        self.chat.begin_demo_turn(f'probe-{self.serial}')
        self.busy=True

    def finish(self,state='completed'):
        self.busy=False
        return self.chat.end_demo_turn(state)

    def call(self,name,args,result='',duration=12,*,error=False,call_id=None,live=False,origin=0):
        call_id = call_id or f'call-{self.serial}-{len(self.chat._tool_blocks)}'
        self.chat.tool_call(name,args,call_id,origin_event_id=origin)
        if not live:
            fn = self.chat.tool_error if error else self.chat.tool_result
            fn(name,result,call_id,duration_ms=duration)
        return call_id

    def evaluate(self, pass_no, *, passed):
        # The real widgets and their real rendering methods; no custom verdict UI.
        self.chat.rubric_evaluation_started('probe-rubric',pass_no,3,grader_model='probe-evaluator')
        key=('probe-rubric',pass_no)
        v=self.chat._ensure_verifier_bubble(key,inspection_id='fixture-verifier',max_iterations=3)
        v.set_tool_count(5)
        v.finish(succeeded=True,duration_ms=8100)
        v.duration_ms=8100
        self.chat._complete_activity(v)
        g=self.chat._ensure_grader_bubble(key,inspection_id='fixture-grader',max_iterations=3,evaluation={'grader_model':'probe-evaluator'})
        g.finish(succeeded=True,duration_ms=4200)
        g.duration_ms=4200
        result=Text('✓ All regression tests pass.',style='#F1DCF5')
        result.append('\n')
        result.append('✓ Viewport stability verified.' if passed else '✗ Viewport stability still needs verification.',style='green' if passed else 'red')
        g.set_result(result)
        self.chat._complete_activity(g)
        self.chat._rubric_activity.pop(key,None)

    async def load(self, scenario):
        # Await actual DOM removal, not a single event-loop yield. This prevents
        # a previous scenario's pending rows / controls from leaking into the
        # next scenario when the toolbar is clicked rapidly.
        self.close_inspector()
        self.loading=True
        self.chat.follow_tail=False
        self.chat.finish_main()
        self.chat._active_turn_id=''
        try:
            if self.approval_worker is not None:
                self.approval_worker.cancel()
                try:
                    await self.approval_worker.wait()
                except WorkerCancelled:
                    pass
                self.approval_worker=None
            await self.chat.remove_children()
            self.chat.clear_log()
            self.panel.reset()
            self.prompt_panel.display=False
        finally:
            self.loading=False
        self.scenario=scenario
        self.busy=False
        self.stage=0
        self.artifact_kind=None
        self.chat.follow_tail = scenario=='live'
        if scenario=='tools':
            self.begin('Inspect the repository and run the tests.')
            self.chat.reasoning_delta(REASON)
            self.chat.text_delta("I'll inspect the existing transcript first.")
            self.call('read_file',{'file_path':'runtime.py','offset':0,'limit':350},SOURCE)
            self.call('grep',{'pattern':'execute_node'},'runtime.py:42: def execute_node(state):',8)
            self.call('read_file',{'file_path':'missing.py'},'File not found: missing.py',8,error=True)
            self.call('write_file',{'file_path':'runtime.py','content':REASON,'encoding':'utf-8'},'Successfully wrote runtime.py',24)
            self.call('execute',{'command':'pytest tests/'},TESTS,3200)
            self.chat.text_delta('**All tests pass.** The execution paths have been identified.')
            self.finish()
        elif scenario=='contiguous':
            self.begin('Inspect the repository and run the tests.')
            self.chat.reasoning_delta(REASON)
            self.call('ls',{'path':'/'},'runtime.py\ntests/',100)
            self.call('read_file',{'file_path':'runtime.py'},SOURCE,200)
            self.call('grep',{'pattern':'execute'},'runtime.py:42: execute',100)
            self.call('edit_file',{'file_path':'runtime.py','old_string':'old()','new_string':'new()'},'Updated runtime.py',400)
            self.call('execute',{'command':'pytest'},TESTS,3200)
            self.chat.text_delta('All tests passed.')
            self.finish()
        elif scenario=='states':
            self.begin('Inspect all tool lifecycle states.')
            self.call('read_file',{'file_path':'missing.py'},'File not found: missing.py',8,error=True)
            self.call('execute',{'command':'build'},live=True,call_id='cancelled')
            self.chat.tool_call_stopped('execute','cancelled',status='cancelled',duration_ms=1800)
            self.call('execute',{'command':'verify'},live=True,call_id='interrupted')
            self.chat.tool_call_stopped('execute','interrupted',status='interrupted',duration_ms=2400)
            self.chat.tool_call_delta('write_file','{"file_path":"app.py","content":"draft',call_id='draft')
            self.call('execute',{'command':'pytest'},live=True,call_id='running')
            self.call('read_file',{'file_path':'runtime.py'},SOURCE,12)
        elif scenario in {'plan','goal'}:
            self.artifact_kind=scenario
            value=dict(PLAN if scenario=='plan' else GOAL)
            self.begin('/'+scenario+' '+value['title'],planning=scenario=='plan')
            self.chat.reasoning_delta('Inspect the requirements and prepare the structured artifact.')
            self.chat.finish_main()
            if scenario=='plan':
                self.chat.present_plan(value,active=True,status='pending')
            else:
                self.chat.present_goal(value,active=True,status='proposed')
            self.finish('waiting')
        elif scenario=='rubric':
            self.begin('Verify implementation criteria.')
            self.call('execute',{'command':'pytest'},TESTS,3200)
            self.evaluate(1,passed=False)
            self.chat._complete_activity(self.chat._add_block('correction',Text('Collect viewport evidence before declaring completion.'),'message correction'))
            self.chat.text_delta('I will verify the remaining criterion.')
            self.call('execute',{'command':'pytest test_scroll.py'},'4 passed',2100)
            self.evaluate(2,passed=True)
            self.chat.text_delta('All criteria are satisfied.')
            self.finish()
        elif scenario=='workflow':
            self.begin('/workflow repository_review')
            w=self.chat.workflow_started('probe-workflow','repository_review')
            w.start_task('collect','collect_files',1,{'path':'.'})
            w.finish_task('collect',status='DONE',error='',result=['runtime.py'],result_available=True)
            w.start_task('verify','verify',2,{'files':['runtime.py']})
            w.finish_task('verify',status='DONE',error='',result={'passed':12},result_available=True)
            self.chat.workflow_finished('probe-workflow',{'passed':12},available=True)
            self.finish()
            self.chat.workflow_value('workflow output',{'status':'success','tests_passed':12})
        elif scenario=='agents':
            self.begin('Review architecture and security.')
            self.chat.text_delta("I'll delegate the two reviews.")
            self.call('task',{'description':'Review architecture and security'},'Both reviews complete.',8800,origin=42)
            self.panel.start_subagent('reviewer','Review architecture',row_id='a',inspection_id='fixture-a')
            self.panel.start_subagent('security','Review security',row_id='b',inspection_id='fixture-b')
            self.panel.finish_subagent('reviewer','Architecture review complete.',row_id='a',duration_ms=4200)
            self.panel.finish_subagent('security','Security review complete.',row_id='b',duration_ms=8800)
            self.chat.text_delta('Both reviews are complete.')
            self.finish()
        elif scenario=='system':
            self.chat.startup(model_name='probe-model',session_id='fixture',workspace=str(ROOT))
            self.chat.show_mcp_activity(dict(batch_id='probe-mcp',kind='startup',finished=True,successful=False,counts={'configured':3,'usable':2,'failed':1},servers=[{'name':'filesystem','status':'Available'},{'name':'search','status':'Available'},{'name':'tools','status':'Failed','error':'Fixture connection failed'}]))
            self.chat.system_message('runtime reloaded',kind='info')
            self.chat.command_output(Text('/plan   Create a plan\n/goal   Create a goal'))
            self.chat.system_message('no current Plan',kind='muted')
            self.chat.system_message('Review previous side effects before continuing.',kind='warning')
            self.chat.compaction_started()
            self.chat.compaction_finished()
            self.chat._add_block('session compacted',self.chat._compaction_text(dict(summary='Prior execution state retained.',file_path='conversation/archive.txt',cutoff_index=36)),'message summary')
            self.chat.system_message('runtime error: model unavailable',kind='error')
        elif scenario=='live':
            self.begin('Run a live sequence with fast tool calls.')
            self.chat.show_waiting(elapsed=True)
        self.refresh_status()
        self.call_after_refresh(lambda: self.chat.scroll_to(y=0,animate=False,immediate=True))

    def implement(self,kind):
        if self.artifact_kind!=kind or self.stage!=0:
            return
        value=PLAN if kind=='plan' else GOAL
        if kind=='plan':
            self.chat._plan_widgets[value['id']].plan['status']='active'
            self.chat.resolve_plan(value['id'],'active')
        else:
            self.chat.resolve_goal(value['id'],'active')
        proposal = list(self.chat._turns.values())[-1]
        for e in proposal.rows.values():
            if e.category in {'Plans','Goals'} and e.row is not None:
                e.row.opened=False
                if e.row.is_mounted: e.row.apply_open()
        proposal.finish('completed')
        # The existing application emits this notice before implementation.
        self.chat.system_message(f'implementing {"plan" if kind=="plan" else "Goal"} "{value["title"]}"',kind='status')
        self.begin()
        self.chat.show_waiting(elapsed=True)
        self.stage=1
        self.chat.resume_tail_following()

    async def approval_fixture(self):
        turn=self.chat._turns[self.chat._active_turn_id]
        turn.state='waiting'
        block=self.chat._tool_blocks['id:approval-call']
        block['widget'].probe_state='waiting'
        turn.tick()
        decision=await self.prompt_panel.choose('Tool approval','Allow write_file for runtime.py?',[('approve','Approve'),('reject','Reject')])
        if self.chat._active_turn_id != turn.turn_id:
            return
        turn.state='running'
        if decision=='approve':
            self.chat.tool_result('write_file','Fixture approved: no file was written.','approval-call',duration_ms=12)
        else:
            self.chat.tool_call_stopped('write_file','approval-call',status='cancelled',duration_ms=12)
        self.stage=7
        self.chat.show_waiting(elapsed=True)
        self.refresh_status()

    def advance(self):
        if self.inspector.display:
            self.advance_inspector()
            return
        if self.scenario in {'plan','goal'} and self.stage==1:
            self.chat.reasoning_delta(REASON)
            self.call('read_file',{'file_path':'runtime.py'},SOURCE)
            self.call('edit_file',{'file_path':'runtime.py','old_string':'scroll_end()','new_string':'restore_anchor()'},'Successfully updated runtime.py',18)
            self.call('execute',{'command':'pytest tests/'},TESTS,3200)
            self.chat.text_delta('The changes are in place. I will evaluate the criteria.')
            self.evaluate(1,passed=False)
            self.stage=2
        elif self.scenario in {'plan','goal'} and self.stage==2:
            self.chat._complete_activity(self.chat._add_block('correction',Text('Verify the remaining viewport criterion.'),'message correction'))
            self.call('execute',{'command':'pytest test_scroll.py'},'4 passed in 2.1s',2100)
            self.evaluate(2,passed=True)
            self.chat.text_delta('All success criteria have been verified.')
            value=PLAN if self.scenario=='plan' else GOAL
            if self.scenario=='plan':
                self.chat._plan_widgets[value['id']].plan.update(status='completed',last_rubric_status='pass')
                self.chat.resolve_plan(value['id'],'completed')
            else:
                self.chat._goal_widgets[value['id']].value['last_rubric_status']='pass'
                self.chat.resolve_goal(value['id'],'completed')
            self.finish()
            self.stage=3
        elif self.scenario=='live':
            if self.stage==0:
                self.chat.reasoning_delta('\n'.join(REASON.splitlines()[:50]))
                self.stage=1
            elif self.stage==1:
                self.chat.reasoning_delta('\n'+'\n'.join(REASON.splitlines()[50:]))
                for i in range(50):
                    self.call('read_file',{'file_path':f'file_{i}.py'},f'file {i} read',2)
                self.stage=2
            elif self.stage==2:
                self.call('execute',{'command':'pytest'},live=True,call_id='live-execute')
                self.stage=3
            elif self.stage==3:
                self.chat.tool_result('execute',TESTS,'live-execute',duration_ms=3200)
                # Silent model processing after the tool result. Retain the
                # attached turn and its clock; use the original transient
                # ChatLog waiting widget as a sibling, not an activity row.
                self.chat.show_waiting(elapsed=True)
                self.stage=4
            elif self.stage==4:
                # Real reasoning_delta hides waiting and adds to the same turn.
                self.chat.reasoning_delta('Review the test results and verify the final response.')
                self.chat.text_delta('All 50 fast calls remain in their original positions.')
                self.finish()
                self.stage=5
            elif self.stage==5:
                self.begin('Apply a patch requiring approval.')
                self.call('write_file',{'file_path':'runtime.py','content':'# fixture only'},live=True,call_id='approval-call')
                self.chat._tool_blocks['id:approval-call']['probe_waiting']=True
                self.stage=6
                self.approval_worker=self.run_worker(self.approval_fixture(),name='approval-fixture',exclusive=True)
            elif self.stage==7:
                self.chat.reasoning_delta('Verify the approved or rejected operation.')
                self.call('execute',{'command':'pytest -q'},TESTS,3200)
                self.stage=8
            elif self.stage==8:
                self.chat.text_delta('Approval simulation finished; no filesystem changes were made.')
                self.finish()
                self.stage=9
        self.refresh_status()

    @on(Button.Pressed)
    async def control(self,event:Button.Pressed):
        id_=event.button.id or ''
        if id_.startswith('probe-'):
            event.stop()
            name=id_[6:]
            if name=='next': self.advance()
            elif name=='inspect': await self.open_inspector_fixture('fixture-a')
            elif name=='chat': self.close_inspector()
            else: await self.load(name)
        elif id_.startswith('plan-implement-'):
            event.stop(); self.implement('plan')
        elif id_.startswith('goal-implement-'):
            event.stop(); self.implement('goal')
        elif event.button.has_class('plan-action') or event.button.has_class('goal-action'):
            event.stop(); self.notify('Only Implement is simulated by this probe.')

    @on(SubagentHistoryAnchor.Requested)
    def show_agents(self,event):
        event.stop()
        self.panel.display=True
        self.panel.set_expanded(True)

    async def open_inspector_fixture(self, key='fixture-a'):
        # Actual Inspector viewport with real InspectionEvent / LiveInspection
        # objects. Replay and incremental updates use inherited _render_event.
        await self.inspector.transcript.remove_children()
        self.inspector.transcript.clear_log()
        self.inspection_stage=0
        events=[InspectionEvent('user',text='Review the shared transcript implementation.'),
                InspectionEvent('reasoning',text=REASON),
                InspectionEvent('tool_call',name='read_file',args={'file_path':'chat_log.py'},call_id='i-read'),
                InspectionEvent('tool_result',name='read_file',text=SOURCE,call_id='i-read'),
                InspectionEvent('assistant',text='The legacy assistant widget can be reused.'),
                InspectionEvent('tool_call',name='execute',args={'command':'pytest'},call_id='i-test')]
        if key not in self.inspections:
            self.inspections[key]=LiveInspection(id=key,title=key,inspection_type='rubric' if 'verifier' in key or 'grader' in key else 'subagent',events=events,status='RUNNING')
        else:
            self.inspection_stage={'WAITING':1,'DONE':3}.get(self.inspections[key].status, 2 if any(e.kind=='tool_result' and e.call_id=='i-test' for e in self.inspections[key].events) else 0)
        self.chat.display=False
        self.inspector.display=True
        self.prompt.display=False
        self.inspector.open(key)
        self.inspector.transcript.focus()
        self.notify('Inspector fixture: Next streams result, then completes; reopen to replay.')

    def advance_inspector(self):
        key=self.inspector.inspection_id
        snapshot=self.inspections.get(key)
        if snapshot is None: return
        if self.inspection_stage==0:
            event=InspectionEvent('tool_result',name='execute',text=TESTS,call_id='i-test')
            snapshot.events.append(event)
            self.inspector.update_inspection(key,InspectionUpdate('append',event))
            snapshot.status='WAITING'
            self.inspector.update_inspection(key,InspectionUpdate('status'))
        elif self.inspection_stage==1:
            snapshot.status='RUNNING'
            self.inspector.update_inspection(key,InspectionUpdate('status'))
            event=InspectionEvent('reasoning',text='Check the completed test output.')
            snapshot.events.append(event)
            self.inspector.update_inspection(key,InspectionUpdate('append',event))
        elif self.inspection_stage==2:
            event=InspectionEvent('assistant',text='Review complete. All tests passed.')
            snapshot.events.append(event)
            self.inspector.update_inspection(key,InspectionUpdate('append',event))
            snapshot.status='DONE'
            self.inspector.update_inspection(key,InspectionUpdate('status'))
        elif self.inspection_stage==3:
            # Exercise the same public reset/replay path as a restored run.
            self.inspector.update_inspection(key,InspectionUpdate('reset'))
        self.inspection_stage+=1

    @on(Inspector.Closed)
    def inspector_closed(self,event):
        event.stop(); self.close_inspector()

    def action_close_inspection(self):
        if self.inspector.display:
            self.close_inspector()
            self.chat.focus()

    def close_inspector(self):
        self.inspector.stop_inspection()
        self.inspector.display=False
        self.chat.display=True
        self.prompt.display=True

    @on(RubricInspectionSelected)
    @on(WorkflowNodeSelected)
    @on(WorkflowFinalStateSelected)
    @on(WorkflowAgentSelected)
    @on(SubagentSelected)
    async def inspect_agent(self,event):
        event.stop()
        if isinstance(event,WorkflowFinalStateSelected):
            await self.inspector.transcript.remove_children()
            self.chat.display=False; self.inspector.display=True; self.prompt.display=False
            self.inspector.open_workflow_state('repository_review',{'passed':12})
        elif isinstance(event,WorkflowNodeSelected):
            await self.inspector.transcript.remove_children()
            self.chat.display=False; self.inspector.display=True; self.prompt.display=False
            self.inspector.open_workflow_node(event.view)
        else:
            await self.open_inspector_fixture(str(getattr(event,'inspection_id','') or getattr(event,'run_id','') or 'fixture-a'))


async def check(destination: Path):
    """Executable acceptance checks; intentionally fail rather than fake results."""
    destination.mkdir(parents=True,exist_ok=True)
    app=ProbeApp()
    observations={}
    async with app.run_test(size=(110,44)) as pilot:
        await pilot.pause()
        chat=app.chat
        turn=list(chat._turns.values())[-1]
        assert not turn.expanded and turn.final.display
        turn.toggle_history(); await pilot.pause()
        rows=list(turn.query(InlineRow))
        assert len(rows)==6, len(rows)
        assert len(list(turn.query(AssistantBubble)))==2
        assert len(list(turn.query(ActivityGroup)))==2
        assert all(not r.opened for r in rows)
        thinking=rows[0]
        thinking.toggle(); await pilot.pause()
        observations['thinking_preview_height']=thinking.detail.region.height
        assert thinking.detail.region.height>=10
        assert thinking.detail.region.height < 30
        chat.scroll_to_widget(thinking.reason_more,animate=False,immediate=True); await pilot.pause()
        await pilot.click(thinking.reason_more); await pilot.pause()
        assert thinking.full_reason and thinking.entry.widget.region.height>=400
        chat.scroll_to_widget(thinking.reason_more,animate=False,immediate=True); await pilot.pause()
        await pilot.click(thinking.reason_more); await pilot.pause()
        assert not thinking.full_reason and chat.content_region.overlaps(thinking.header.region)
        tool=rows[1]; tool.toggle(); await pilot.pause()
        w=tool.entry.widget
        assert isinstance(w,InlineTool) and w.args_editor.display and w.args_editor.read_only
        assert w.more.display and not w.full_output
        chat.scroll_to_widget(w.more,animate=False,immediate=True); await pilot.pause()
        await pilot.click(w.more); await pilot.pause()
        assert w.full_output and w.output.region.height>=350
        chat.scroll_to_widget(w.more,animate=False,immediate=True); await pilot.pause()
        await pilot.click(w.more); await pilot.pause()
        assert not w.full_output and chat.content_region.overlaps(tool.header.region)
        tool.toggle(); thinking.toggle(); await pilot.pause()
        for width in (60,110,150):
            await pilot.resize_terminal(width,44); await pilot.pause()
            assert all(r.header.region.height==1 for r in rows)
            for group in turn.query(ActivityGroup):
                assert group.region.height==2*len(group.children)+1, (width,group.region.height,len(group.children))
            edges={r.duration.region.right for r in rows}
            assert len(edges)==1, edges
            observations[f'duration_edges_{width}']=list(edges)
            first_group, second_group = list(turn.query(ActivityGroup))
            interim, final = list(turn.query(AssistantBubble))
            gaps = {
                'summary_to_first_group': first_group.region.y - turn.summary.region.bottom,
                'first_group_to_prose': interim.region.y - first_group.region.bottom,
                'prose_to_second_group': second_group.region.y - interim.region.bottom,
                'second_group_to_final': final.region.y - second_group.region.bottom,
            }
            observations[f'turn_spacing_{width}'] = gaps
            assert all(gap == 0 for gap in gaps.values()), (width,gaps)
            user = next(c for c in chat.children if c.has_class('user'))
            assert turn.summary.region.y - user.region.bottom == 0, (width,'user-to-summary')
        (destination/'tools.svg').write_text(app.export_screenshot(),encoding='utf-8')
        # Expanded large JSON retains the original bounded native editor.
        large=rows[4]
        large.toggle(); await pilot.pause()
        assert large.entry.widget.args_editor.region.height<=12
        assert len(large.entry.widget.args_editor.text)>1000
        large.toggle(); await pilot.pause()
        # Check the single-content-line bordered summary remains visible after click/focus.
        turn.summary.focus(scroll_visible=False); await pilot.pause()
        assert turn.summary.region.height==3
        turn.toggle_history(); await pilot.pause()
        assert turn.final.display and all(not g.display for g in turn.query(ActivityGroup))
        assert turn.final.region.y - turn.summary.region.bottom == 0, 'collapsed summary-to-final gap'
        turn.toggle_history(); await pilot.pause()
        for kind,cls in [('plan',PlanBubble),('goal',GoalBubble)]:
            await app.load(kind); await pilot.pause()
            original=list(chat._turns.values())[0]
            artifact=original.query_one(cls)
            button=artifact.query_one(f'#{kind}-implement-probe-{kind}',Button)
            chat.scroll_to_widget(button,animate=False,immediate=True); await pilot.pause()
            await pilot.click(button); await pilot.pause()
            assert len(chat._turns)==2
            assert original.state=='completed' and not original.expanded and artifact.status=='active'
            execution=list(chat._turns.values())[-1]
            assert not execution.is_attached, 'An empty implementation turn appeared during working'
            assert chat._waiting_block is not None and chat._waiting_block.is_attached
            assert any(c.has_class('status') for c in chat.children)
            app.advance(); await pilot.pause()
            assert execution.is_attached and chat._waiting_block is None
            app.advance(); await pilot.pause()
            assert artifact.status=='completed'
            assert list(chat._turns.values())[-1].state=='completed'
            (destination/f'{kind}-implemented.svg').write_text(app.export_screenshot(),encoding='utf-8')
        await pilot.click('#probe-live'); await pilot.pause()
        turn=list(chat._turns.values())[0]
        assert not turn.is_attached and not list(chat.query(InlineTurn))
        assert chat._waiting_block is not None and chat._waiting_block.is_attached
        (destination/'initial-working.svg').write_text(app.export_screenshot(),encoding='utf-8')
        await pilot.click('#probe-next'); await pilot.pause()
        assert turn.is_attached and chat._waiting_block is None
        (destination/'first-activity.svg').write_text(app.export_screenshot(),encoding='utf-8')
        first=turn.query_one(InlineRow)
        first.toggle(); await pilot.pause()
        before=first.header.region.height
        scroll_before=chat.scroll_y
        app.advance(); await pilot.pause()
        assert len(list(turn.query(InlineRow)))==51
        assert first is list(turn.query(InlineRow))[0] and first.header.region.height==before
        assert chat.scroll_y==scroll_before, (scroll_before,chat.scroll_y)
        assert all(not row.opened for row in list(turn.query(InlineRow))[1:])
        app.advance(); await pilot.pause()
        last=list(turn.query(InlineRow))[-1]
        started=turn.started
        prior_rows=list(turn.query(InlineRow))
        app.advance(); await pilot.pause()
        assert last is list(turn.query(InlineRow))[-1] and last.entry.widget.probe_state=='done'
        waiting=chat._waiting_block
        assert waiting is not None and waiting.is_attached
        assert waiting.parent is chat and turn.parent is chat
        assert list(chat.children).index(waiting)==list(chat.children).index(turn)+1
        assert list(chat._turns.values())==[turn] and turn.state=='running'
        assert list(turn.query(InlineRow))==prior_rows
        assert turn.started==started and turn.elapsed is None
        # Confirm the waiting animation updates in place without resetting the turn.
        chat.tick_waiting(); await pilot.pause()
        assert chat._waiting_block is waiting and turn.started==started
        # Show the actual tail in the screenshot, not the earlier expanded thinking.
        chat.resume_tail_following(); await pilot.pause()
        (destination/'mid-loop-working.svg').write_text(app.export_screenshot(),encoding='utf-8')
        app.advance(); await pilot.pause()
        assert chat._waiting_block is None and not waiting.is_attached
        assert list(chat._turns.values())==[turn] and turn.state=='completed' and not turn.expanded
        assert turn.started==started and turn.elapsed is not None
        resumed_rows=list(turn.query(InlineRow))
        assert resumed_rows[:-1]==prior_rows and resumed_rows[-1].entry.category=='Thinking'
        assert turn.final is not None and turn.final.is_attached
        observations['mid_loop_working_same_turn']=True
        observations['mid_loop_working_outside_turn']=True
        observations['mid_loop_working_clock_continuous']=True
        observations['mid_loop_working_removed_on_resume']=True
        (destination/'mid-loop-resumed.svg').write_text(app.export_screenshot(),encoding='utf-8')
        observations['fast_tool_rows']=50
        observations['scroll_preserved_during_append']=True
        (destination/'live-50.svg').write_text(app.export_screenshot(),encoding='utf-8')
        # Use the actual toolbar buttons, not direct load() calls: this catches
        # the earlier completed-fixtures-mount-empty regression.
        expected={'tools':6,'states':6,'plan':2,'goal':2,'rubric':7,'workflow':1,'agents':1}
        for scenario, minimum in expected.items():
            await pilot.click(f'#probe-{scenario}'); await pilot.pause()
            assert app.scenario==scenario
            actual=len(list(chat.query(InlineRow)))
            assert actual>=minimum,(scenario,actual,minimum)
            assert all(not t.pending for t in chat._turns.values()), scenario
            observations[f'{scenario}_toolbar_rows']=actual
        await pilot.click('#probe-system'); await pilot.pause()
        assert app.scenario=='system' and not list(chat.query(InlineTurn))
        assert any(c.border_title=='session compacted' for c in chat.children)
        standalone = [c for c in chat.children if c.display]
        standalone_gaps = [b.region.y - a.region.bottom for a, b in zip(standalone, standalone[1:])]
        observations['standalone_spacing'] = standalone_gaps
        assert all(gap == 0 for gap in standalone_gaps), standalone_gaps
        observations['initial_working_precedes_turn']=True
        # Compare the same renderer in the real Inspector viewport.
        await app.open_inspector_fixture('fixture-a'); await pilot.pause()
        child=app.inspector.transcript
        assert type(child) is type(chat)
        inspected=list(child._turns.values())[-1]
        assert inspected.expanded and all(not r.opened for r in inspected.query(InlineRow))
        app.advance_inspector(); await pilot.pause()
        assert inspected.state=='waiting' and inspected.expanded
        app.advance_inspector(); await pilot.pause()
        assert inspected.state=='running' and inspected.expanded
        app.advance_inspector(); await pilot.pause()
        assert inspected.state=='completed' and not inspected.expanded and inspected.final.display
        (destination/'inspector-completed.svg').write_text(app.export_screenshot(),encoding='utf-8')
        inspected.toggle_history(); await pilot.pause()
        # Both viewports must have identical external spacing; native keyline
        # separators still occupy a terminal row of their own.
        visible = [c for c in inspected.body.children if c.display]
        inspector_components = [inspected.summary, *visible]
        inspector_gaps = [b.region.y - a.region.bottom
                          for a, b in zip(inspector_components, inspector_components[1:])]
        observations['inspector_spacing'] = inspector_gaps
        assert all(gap == 0 for gap in inspector_gaps), inspector_gaps
        inspector_user = next(c for c in child.children if c.has_class('user'))
        assert inspected.summary.region.y - inspector_user.region.bottom == 0
        (destination/'inspector-expanded.svg').write_text(app.export_screenshot(),encoding='utf-8')
        await app.load('contiguous'); await pilot.pause()
        turn=list(chat._turns.values())[-1]
        assert not turn.expanded
        turn.toggle_history(); await pilot.pause()
        groups=list(turn.query(ActivityGroup))
        assert len(groups)==1 and len(groups[0].children)==6
        assert groups[0].region.height==13
        (destination/'contiguous.svg').write_text(app.export_screenshot(),encoding='utf-8')
        observations['inspector_shared_renderer']=True
        observations['native_checks']='passed' 
    (destination/'observations.json').write_text(json.dumps(observations,indent=2),encoding='utf-8')
    print(json.dumps(observations,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',choices=['tools','contiguous','states','plan','goal','rubric','workflow','agents','system','live'],default='tools')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'probe/artifacts/transcript-redesign')
    args=parser.parse_args()
    if args.check: asyncio.run(check(args.out))
    else: ProbeApp(args.scenario).run()
