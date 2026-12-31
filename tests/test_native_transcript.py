"""Native transcript acceptance through the actual public-event Textual adapter."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import os
import unittest
from unittest.mock import patch

from textual.geometry import Region
from textual.widgets import Button, Static

from mira.api import ApprovalRequest, InspectionEvent, InspectionUpdate, LiveInspection, MessageEvent, RuntimeEvent, ToolEvent
from tests.test_textual_app import make_app, wait_until
from ui.textual.widgets.activity import ActivityDetail, ActivityTurn
from ui.textual.widgets.chat_log import AssistantBubble, ChatLog
from ui.textual.widgets.inspector import Inspector
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.textual.widgets.transcript_preview import TranscriptPreview


def begin(app, identity="outer"):
    frontend = app.application.frontend
    frontend.emit(RuntimeEvent(kind="session", state="turn_started", session_id=app.core_session.id, turn_id=identity))
    frontend.emit(MessageEvent(phase="user", text="Inspect these files", session_id=app.core_session.id, turn_id=identity))
    return frontend


def read(frontend, identity="outer", index=0, *, result="complete output", failed=False):
    frontend.emit(ToolEvent(phase="start", name="read_file", arguments={"file_path": f"src/{index}.py"},
                            tool_call_id=f"read-{index}", turn_id=identity))
    frontend.emit(ToolEvent(phase="error" if failed else "result", name="read_file", result=result,
                            duration_ms=1234, tool_call_id=f"read-{index}", turn_id=identity))


async def activity_viewport(app, pilot, inspected):
    if not inspected:
        begin(app)
        return app.query_one(ChatLog)
    inspection = LiveInspection(id="scroll", title="Activity scrolling", status="RUNNING",
                                events=[InspectionEvent("user", text="Inspect activity")])
    inspector = app.query_one(Inspector)
    inspector._inspection = lambda _: inspection
    inspector.open(inspection.id)
    log = inspector.query_one(ChatLog)
    await app._open_inspector_tab(inspector)
    await pilot.pause()
    return log


class NativeTranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_activity_follows_its_content_until_manual_upward_scroll(self):
        for inspected in (False, True):
            with self.subTest(inspector=inspected):
                app = make_app()
                async with app.run_test(size=(100, 28)) as pilot:
                    log = await activity_viewport(app, pilot, inspected)
                    for index in range(12):
                        log.system_message(f"Earlier entry {index}\nMore history")
                    log.reasoning_delta("First streaming line")
                    # Later entries must not become the selected activity's tail.
                    later = Static("Later entry\n" * 60)
                    await log.mount(later)
                    await pilot.pause()
                    detail = log.query_one(ActivityDetail)
                    log.scroll_to_widget(detail._title, top=True, animate=False, immediate=True)
                    log.scroll_to(y=log.scroll_y - log.scrollable_content_region.height + 3,
                                  animate=False, force=True, immediate=True)
                    await pilot.pause()
                    await pilot.click(detail._title)
                    await wait_until(lambda: log.follow_tail and not detail.source.projection_pending)
                    await pilot.pause()
                    self.assertTrue(log.follow_tail)
                    before = log.scroll_y
                    initial_geometry = (detail.region, detail.source.region, log.scrollable_content_region)
                    log.reasoning_delta("\n" + "Streaming line\n" * 40 + "LIVE_LAST")
                    await wait_until(lambda: detail.source.body.region.height == 10
                                     and detail.source.region.bottom <= log.scrollable_content_region.bottom
                                     and log.scroll_y > before)
                    await pilot.pause()
                    self.assertTrue(log.follow_tail)
                    self.assertGreater(log.scroll_y, before, (initial_geometry, detail.region,
                                       detail.source.region, log.scrollable_content_region,
                                       log._activity_scroll_target, detail.describe()))
                    self.assertLess(log.scroll_y, log.max_scroll_y)
                    self.assertLessEqual(detail.source.region.bottom, log.scrollable_content_region.bottom)
                    self.assertIn("LIVE_LAST", detail.source.body.content.plain)

                    log.focus()
                    await wait_until(lambda: app.focused is log)
                    before_up = log.scroll_y
                    await pilot.press("up")
                    await wait_until(lambda: log.scroll_y < before_up)
                    self.assertFalse(log.follow_tail)
                    await pilot.pause()
                    paused = log.scroll_y
                    log.reasoning_delta("\nA later streaming update")
                    later.update("Later entry\n" * 80)
                    await pilot.pause()
                    self.assertFalse(log.follow_tail)
                    self.assertEqual(log.scroll_y, paused)

    async def test_completed_activity_uses_minimum_scroll_while_agent_is_running(self):
        for inspected in (False, True):
            for scenario in ("fits", "preview", "oversized"):
                with self.subTest(inspector=inspected, scenario=scenario):
                    app = make_app()
                    async with app.run_test(size=(100, 28)) as pilot:
                        log = await activity_viewport(app, pilot, inspected)
                        for index in range(12):
                            log.system_message(f"Earlier entry {index}\nMore history")
                        if scenario == "oversized":
                            log.tool_call("read_file", {"items": list(range(40))}, call_id="done")
                            log.tool_result("read_file", "Output\n" * 40, call_id="done")
                        else:
                            log.reasoning_delta("First thought" if scenario == "fits" else "First thought\n" * 40)
                            log.finish_stream_phase()
                        await log.mount(Static("Later entries\n" * 60))
                        app.busy = True
                        await pilot.pause()
                        detail = log.query_one(ActivityDetail)
                        self.assertEqual(detail.describe().state, "completed")
                        self.assertEqual(detail.turn.state, "running")
                        log.scroll_to_widget(detail._title, top=True, animate=False, immediate=True)
                        if scenario != "fits":
                            log.scroll_to(y=log.scroll_y - log.scrollable_content_region.height + 3,
                                          animate=False, force=True, immediate=True)
                        await pilot.pause()
                        before, top = log.scroll_y, detail.region.y
                        preview = (detail.source if isinstance(detail.source, TranscriptPreview)
                                   else detail.source.output)
                        with patch.object(log, "scroll_to", wraps=log.scroll_to) as scrolling:
                            await pilot.click(detail._title)
                            await wait_until(lambda: not preview.projection_pending
                                             and preview.body.region.height == (1 if scenario == "fits" else 10))
                            await wait_until(lambda: log.scroll_y == before + max(
                                0, top + min(detail.region.height, log.scrollable_content_region.height)
                                - log.scrollable_content_region.bottom,
                            ))
                            await pilot.pause()
                        moves = {call.kwargs["y"] for call in scrolling.call_args_list
                                 if call.kwargs.get("y") not in (None, before)}
                        self.assertLessEqual(len(moves), 1, moves)
                        self.assertFalse(detail.collapsed)
                        self.assertFalse(log.follow_tail)
                        window = log.scrollable_content_region
                        expected = max(0, top + min(detail.region.height, window.height) - window.bottom)
                        self.assertEqual(log.scroll_y, before + expected,
                                         (detail.region, detail.source.region, window,
                                          log._activity_scroll_target, top, before))
                        self.assertLess(log.scroll_y, log.max_scroll_y)
                        self.assertGreaterEqual(detail._title.region.y, window.y)
                        if scenario == "fits":
                            self.assertEqual(log.scroll_y, before)
                        elif scenario == "oversized":
                            self.assertGreater(detail.region.height, window.height)
                            self.assertEqual(detail._title.region.y, window.y)
                        else:
                            self.assertGreater(log.scroll_y, before)
                            self.assertLessEqual(detail.source.region.bottom, window.bottom)
                        paused = log.scroll_y
                        log.reasoning_delta("Another live activity\n" * 40)
                        await pilot.pause()
                        self.assertFalse(log.follow_tail)
                        self.assertEqual(log.scroll_y, paused)
                        app.busy = False

    async def test_summary_and_successful_completion_reset_children_without_hidden_scrolls(self):
        for inspected in (False, True):
            with self.subTest(inspector=inspected):
                app = make_app()
                async with app.run_test(size=(110, 44)) as pilot:
                    log = await activity_viewport(app, pilot, inspected)
                    log.reasoning_delta("Complete thought\n" * 40)
                    for index in range(2):
                        log.tool_call("read_file", {}, call_id=str(index))
                        log.tool_result("read_file", "Complete output\n" * 40, call_id=str(index))
                    await log.mount(Static("Later entries\n" * 100))
                    await pilot.pause()
                    turn = log.query_one(ActivityTurn)
                    details = list(turn.query(ActivityDetail))
                    sources = [detail.source for detail in details]
                    for detail in details[:2]:
                        detail.collapsed = False
                        await pilot.pause()
                        preview = detail.source if isinstance(detail.source, TranscriptPreview) else detail.source.output
                        preview.more.press()
                        await pilot.pause()
                        self.assertTrue(preview.expanded)
                    previews = list(turn.query(TranscriptPreview))
                    turn.finish("interrupted")
                    self.assertTrue(turn.expanded)
                    self.assertTrue(all(preview.expanded for preview in previews))
                    log.begin_turn(turn.turn_id)
                    self.assertFalse(details[2].source.is_attached)
                    widgets = tuple(turn.walk_children())
                    for automatic in (False, True):
                        with self.subTest(automatic=automatic):
                            log.scroll_to_widget(turn.summary, top=True, animate=False, immediate=True)
                            await pilot.pause()
                            before = log.scroll_y
                            with ExitStack() as stack:
                                updates = [stack.enter_context(patch.object(
                                    preview.body, "update", wraps=preview.body.update,
                                )) for preview in previews]
                                if automatic:
                                    log.finish_turn()
                                else:
                                    turn.summary.action_toggle()
                                await pilot.pause()
                                self.assertFalse(turn.expanded)
                                self.assertTrue(all(detail.collapsed for detail in details))
                                self.assertTrue(all(not preview.expanded for preview in previews))
                                self.assertEqual(log.scroll_y, before)
                                for update in updates:
                                    update.assert_not_called()
                            self.assertEqual(tuple(turn.walk_children()), widgets)
                            self.assertEqual([detail.source for detail in details], sources)
                            self.assertFalse(details[2].source.is_attached)
                            turn.summary.action_toggle()
                            await pilot.pause()
                            self.assertTrue(all(detail.collapsed for detail in details))
                            for detail in details[:2]:
                                detail.collapsed = False
                                await pilot.pause()
                                preview = detail.source if isinstance(detail.source, TranscriptPreview) else detail.source.output
                                self.assertEqual(str(preview.more.label), f"Show full {preview.label}")
                                self.assertEqual(len(preview.content.plain.splitlines()), 40)
                                preview.more.press()
                                await pilot.pause()
                                self.assertTrue(preview.expanded)

    async def test_summary_reset_does_not_hide_waiting_tool_or_plan_and_goal_controls(self):
        for inspected in (False, True):
            for kind in ("tool", "plan", "goal"):
                with self.subTest(inspector=inspected, waiting=kind):
                    app = make_app()
                    async with app.run_test(size=(110, 44)) as pilot:
                        log = await activity_viewport(app, pilot, inspected)
                        if kind == "tool":
                            log.tool_call("write_file", {}, call_id="waiting")
                            log.activity_waiting(True)
                        else:
                            getattr(log, f"present_{kind}")(
                                {"id": kind, "title": "Review", "objective": "Keep controls"}, active=True,
                            )
                        await pilot.pause()
                        turn = log.query_one(ActivityTurn)
                        turn.finish()
                        turn.summary.action_toggle()
                        await pilot.pause()
                        self.assertTrue(turn.expanded)
                        self.assertEqual(turn.state, "waiting")
                        self.assertTrue(all(not detail.collapsed for detail in turn.query(ActivityDetail)))
                        control = (log.query_one(ActivityDetail).source if kind == "tool" else
                                   log.query_one(f"#{kind}-implement-{kind}", Button))
                        log.scroll_to_widget(control, animate=False, immediate=True)
                        await pilot.pause()
                        self.assertTrue(log.scrollable_content_region.overlaps(control.region))
                        self.assertGreater(control.region.height, 0)

    async def test_another_sessions_runtime_event_does_not_select_a_turn_in_this_viewport(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            read(frontend)
            await pilot.pause()
            chat = app.query_one(ChatLog)
            turn = chat._activity_turn
            frontend.emit(RuntimeEvent(kind="session", state="turn_started", session_id="other", turn_id="foreign"))
            self.assertIs(chat._activity_turn, turn)
            self.assertNotIn("foreign", chat._turns)

    async def test_closed_thinking_defers_projection_and_reopens_with_the_latest_retained_content(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            frontend.emit(MessageEvent(phase="reasoning", text="FIRST\n" + "A thought\n" * 400, turn_id="outer"))
            await pilot.pause()
            chat = app.query_one(ChatLog)
            detail = chat.query_one(ActivityDetail)
            detail.collapsed = False
            await pilot.pause()
            preview = detail.source
            detail.collapsed = True
            await pilot.pause()
            projection = preview._projection
            frontend.emit(MessageEvent(phase="reasoning", text="LATEST\n", turn_id="outer"))
            await pilot.pause()
            self.assertIn("LATEST", preview.content.plain)
            self.assertIs(preview._projection, projection)
            detail.collapsed = False
            await pilot.pause()
            self.assertIn("LATEST", preview.body.content.plain)
            frontend.emit(MessageEvent(phase="end", turn_id="outer"))
            await pilot.pause()
            self.assertIn("FIRST", preview.body.content.plain)
            self.assertNotIn("LATEST", preview.body.content.plain)

    async def test_public_approval_opens_inline_arguments_and_resumes_the_same_tool(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            frontend.emit(ToolEvent(phase="start", name="write_file", arguments={"file_path": "a.txt"},
                                    tool_call_id="write", turn_id="outer"))
            interrupt = {
                "action_requests": [{"name": "write_file", "args": {"file_path": "a.txt"}}],
                "review_configs": [{"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]}],
            }
            task = asyncio.create_task(frontend.request(ApprovalRequest((interrupt,))))
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: panel.active and panel.has_focus)
            await pilot.pause()
            chat = app.query_one(ChatLog)
            turn = chat.query_one(ActivityTurn)
            detail = turn.query_one(ActivityDetail)
            source = detail.source
            self.assertEqual(turn.state, "waiting")
            self.assertFalse(detail.collapsed)
            self.assertTrue(source.is_attached)
            turn.summary.action_toggle()
            self.assertTrue(turn.expanded)
            await pilot.press("escape")
            self.assertFalse(task.done())
            await wait_until(lambda: panel.has_focus)
            await pilot.press("a")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), [{"type": "allow_once"}])
            self.assertEqual(turn.state, "running")
            frontend.emit(ToolEvent(phase="result", name="write_file", result="Created", tool_call_id="write", turn_id="outer"))
            self.assertIs(chat._tool_blocks["id:write"]["widget"], source)
            self.assertEqual(source.activity_state, "completed")
            app.finish_turn()
            self.assertFalse(turn.expanded)

    async def test_rendered_palette_and_hover_focus_do_not_obscure_summary_or_glyphs(self):
        with patch.dict(os.environ):
            os.environ.pop("NO_COLOR", None)
            app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            read(frontend)
            frontend.emit(MessageEvent(phase="content", text="Done", turn_id="outer"))
            app.finish_turn()
            await pilot.pause()
            turn = app.query_one(ChatLog).query_one(ActivityTurn)
            for hovered in (False, True):
                turn.summary.focus(scroll_visible=False)
                if hovered:
                    await pilot.hover(turn.summary)
                await pilot.pause()
                strips = turn.summary.render_lines(Region(0, 0, turn.summary.region.width, 3))
                self.assertIn("Activity", "".join(strip.text for strip in strips))
                backgrounds = {segment.style.bgcolor.get_truecolor().hex
                               for strip in strips for segment in strip
                               if segment.style and segment.style.bgcolor}
                self.assertIn("#17313a", backgrounds)
            turn.summary.action_toggle()
            await pilot.pause()
            detail = turn.query_one(ActivityDetail)
            await pilot.hover(detail._title)
            detail._title.focus(scroll_visible=False)
            await pilot.pause()
            strip = detail._title.render_line(0)
            self.assertIn("▸", strip.text)
            self.assertIn("read_file", strip.text)
            colors = {segment.style.color.get_truecolor().hex for segment in strip
                      if segment.style and segment.style.color}
            self.assertIn("#8fa3b8", colors)
            await pilot.press("space")
            await pilot.pause()
            self.assertIn("▾", detail._title.render_line(0).text)
            self.assertEqual(detail._title.region.height, 1)

    async def test_parallel_append_and_full_preview_toggles_preserve_the_viewport(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            read(frontend, result="A complete output line\n" * 350)
            for index in range(1, 12):
                frontend.emit(ToolEvent(phase="start", name="read_file", arguments={"file_path": str(index)},
                                        tool_call_id=f"read-{index}", turn_id="outer"))
            await pilot.pause()
            chat = app.query_one(ChatLog)
            detail = chat.query_one(ActivityDetail)
            chat.scroll_to_widget(detail._title, top=True, animate=False, immediate=True)
            await pilot.pause()
            await pilot.click(detail._title)
            await pilot.pause()
            self.assertFalse(detail.collapsed)
            scroll = chat.scroll_y
            row = detail
            for index in range(1, 12):
                frontend.emit(ToolEvent(phase="result", name="read_file", result=f"File {index}",
                                        tool_call_id=f"read-{index}", turn_id="outer"))
            await pilot.pause()
            self.assertEqual(chat.scroll_y, scroll)
            self.assertIs(chat.query_one(ActivityDetail), row)
            preview = detail.source.output
            chat.scroll_to_widget(preview.more, animate=False, immediate=True)
            await pilot.pause()
            clicked = await pilot.click(preview.more)
            await pilot.pause()
            self.assertTrue(preview.expanded, (clicked, preview.more.region, chat.content_region, detail._title.region))
            self.assertGreaterEqual(preview.body.region.height, 350)
            chat.scroll_to_widget(preview.more, animate=False, immediate=True)
            await pilot.pause()
            await pilot.click(preview.more)
            await pilot.pause()
            self.assertFalse(preview.expanded)
            self.assertTrue(chat.content_region.overlaps(detail._title.region))
            self.assertEqual(len(preview.content.plain.splitlines()), 350)

    async def test_chronological_inline_details_counts_native_navigation_and_rendered_glyphs(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            chat = app.query_one(ChatLog)
            frontend.emit(MessageEvent(phase="reasoning", text="Thinking about a file.\n" * 400, turn_id="outer"))
            read(frontend, result="File contents\n" * 350)
            frontend.emit(MessageEvent(phase="content", text="An intermediate explanation", turn_id="outer"))
            read(frontend, index=1)
            frontend.emit(MessageEvent(phase="content", text="The final answer", turn_id="outer"))
            app.finish_turn()
            await pilot.pause()
            turn = chat.query_one(ActivityTurn)
            self.assertFalse(turn.expanded)
            self.assertTrue(turn.final.display)
            self.assertEqual(len(turn.items), 5)
            turn.summary.focus()
            await pilot.press("enter")
            await pilot.pause()
            groups = list(turn.query(".activity-keylines"))
            self.assertEqual(len(groups), 2)
            details = list(turn.query(ActivityDetail))
            self.assertEqual([detail.category for detail in details], ["Thinking", "Tools", "Tools"])
            self.assertTrue(all(detail.collapsed for detail in details))
            for width in (60, 110, 150):
                await pilot.resize_terminal(width, 44)
                await pilot.pause()
                self.assertEqual([group.region.height for group in groups], [5, 3])
                self.assertEqual(turn.summary.region.height, 3)
                actual = "".join(strip.text for strip in turn.summary.render_lines(Region(0, 0, turn.summary.region.width, 3)))
                self.assertIn("Activity", actual)
                if width >= 110:
                    self.assertIn("2 tools", actual)
                title = details[0]._title
                chat.scroll_to_widget(title, animate=False, immediate=True)
                await pilot.hover(title)
                await pilot.pause()
                self.assertEqual(title.region.height, 1)
                self.assertIn("▸", "".join(strip.text for strip in title.render_lines(Region(0, 0, title.size.width, 1))))
            details[0]._title.focus()
            await pilot.press("space")
            await pilot.pause()
            self.assertFalse(details[0].collapsed)
            self.assertIsInstance(details[0].source, TranscriptPreview)
            self.assertEqual(len(details[0].source.content.plain.splitlines()), 400)
            self.assertLess(details[0].source.region.height, 30)
            await pilot.press("down")
            self.assertIs(app.screen.focused, details[1]._title)
            await pilot.press("enter")
            await pilot.pause()
            tool = details[1].source
            self.assertEqual(len(tool._output_text.plain.splitlines()), 350)
            self.assertTrue(tool.args_editor.read_only)
            self.assertTrue(tool.output.more.display)
            self.assertLess(tool.output.region.height, 30)
            original = tool
            details[1].collapsed = True
            details[1].collapsed = False
            await pilot.pause()
            self.assertIs(details[1].source, original)

    async def test_transient_waiting_and_recovery_keep_public_identity_and_complete_results(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            frontend = begin(app)
            chat = app.query_one(ChatLog)
            chat.show_waiting()
            await pilot.pause()
            self.assertFalse(list(chat.query(ActivityTurn)))
            waiting = chat._waiting_block
            self.assertIs(waiting.parent, chat)
            read(frontend)
            await pilot.pause()
            self.assertIsNone(chat._waiting_block)
            turn = chat.query_one(ActivityTurn)
            frontend.emit(ToolEvent(phase="start", name="read_file", arguments={}, tool_call_id="recover", turn_id="outer"))
            frontend.emit(ToolEvent(phase="stop", name="read_file", tool_call_id="recover", status="interrupted", duration_ms=500, turn_id="outer"))
            source = chat._tool_blocks["id:recover"]["widget"]
            app.finish_turn(cancelled=True, tool_status="interrupted")
            self.assertTrue(turn.expanded)
            frontend.emit(RuntimeEvent(kind="session", state="turn_started", session_id=app.core_session.id, turn_id="outer"))
            frontend.emit(ToolEvent(phase="recovered_start", name="read_file", arguments={}, tool_call_id="recover", turn_id="outer"))
            self.assertIs(chat._tool_blocks["id:recover"]["widget"], source)
            self.assertEqual(len(chat._turns), 1)
            self.assertIsInstance(source.duration_ms, int)
            chat.show_waiting()
            await pilot.pause()
            self.assertIs(chat._waiting_block.parent, chat)
            self.assertEqual(len(turn.items), 2)
            frontend.emit(ToolEvent(phase="result", name="read_file", result="complete tail", tool_call_id="recover", turn_id="outer"))
            frontend.emit(MessageEvent(phase="content", text="Recovered", turn_id="outer"))
            app.finish_turn()
            await pilot.pause()
            self.assertFalse(turn.expanded)
            self.assertIsNone(chat._waiting_block)
            self.assertEqual(source._output_text.plain, "complete tail")

    async def test_inspector_uses_the_same_components_through_wait_resume_completion_and_replay(self):
        inspection = LiveInspection(id="child", title="Read files", events=[
            InspectionEvent("user", text="Inspect a child"),
            InspectionEvent("reasoning", text="Child thinking"),
            InspectionEvent("tool_call", name="read_file", call_id="child-call", args={}),
        ])
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            inspector = app.query_one(Inspector)
            inspector._inspection = lambda _: inspection
            self.assertTrue(inspector.open("child"))
            await pilot.pause()
            log = inspector.query_one(ChatLog)
            self.assertIs(type(log), type(app.query_one(ChatLog)))
            turn = log.query_one(ActivityTurn)
            inspection.status = "WAITING"
            inspector.update_inspection("child", InspectionUpdate("status"))
            await pilot.pause()
            self.assertEqual(turn.state, "waiting")
            self.assertTrue(turn.expanded)
            self.assertFalse(list(turn.query(ActivityDetail))[-1].collapsed)
            inspection.status = "RUNNING"
            inspector.update_inspection("child", InspectionUpdate("status"))
            event = InspectionEvent("tool_result", name="read_file", call_id="child-call", text="Complete child output")
            inspection.events.append(event)
            inspector.update_inspection("child", InspectionUpdate("append", event))
            event = InspectionEvent("assistant", text="Child answer")
            inspection.events.append(event)
            inspector.update_inspection("child", InspectionUpdate("append", event))
            inspection.status = "DONE"
            inspector.update_inspection("child", InspectionUpdate("status"))
            await pilot.pause()
            self.assertFalse(turn.expanded)
            self.assertIsInstance(turn.final, AssistantBubble)
            inspector.update_inspection("child", InspectionUpdate("reset"))
            await pilot.pause()
            self.assertFalse(log.query_one(ActivityTurn).expanded)
            self.assertEqual(log._tool_blocks["id:child-call"]["result"], "Complete child output")

    async def test_restore_groups_only_durable_turns_and_keeps_action_required_controls_accessible(self):
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            chat = app.query_one(ChatLog)
            chat.clear_log()
            plan = dict(id="review", title="Review the patch", objective="Fix the bug", status="proposed")
            record = {"current_plan": plan, "events": [
                {"type": "user", "text": "An old user without provenance"},
                {"type": "assistant", "text": "An old answer"},
                {"type": "user", "text": "Prepare a plan", "turn_id": "formal"},
                {"type": "plan", "plan": plan, "status": "proposed", "turn_id": "formal"},
            ]}
            chat.restore_session(record)
            await pilot.pause()
            self.assertEqual(len(list(chat.query(ActivityTurn))), 1)
            turn = chat.query_one(ActivityTurn)
            self.assertEqual(turn.state, "waiting")
            self.assertTrue(turn.expanded)
            self.assertGreater(chat.query_one("#plan-implement-review", Button).region.height, 0)
            turn.summary.action_toggle()
            self.assertTrue(turn.expanded)
            self.assertIsNone(turn.started_at)
            chat.clear_log()
            await pilot.pause()
            self.assertFalse(chat._turns)
            self.assertFalse(chat._activity_details)


if __name__ == "__main__":
    unittest.main()
