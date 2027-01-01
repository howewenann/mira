"""Patch 4 acceptance through production Textual and independently checkpointed agents."""

import asyncio
import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.config import get_config
from langgraph.types import interrupt
from textual.widgets import Button, ContentSwitcher, Input
from textual.worker import WorkerState

from config.settings import set_tool_always_allow
from agent.middleware.file_references import local_file_references
from agent.mcp.models import MCPResource
from core.execution.recovery import interrupted_tool_warning
from core.interface import FrontendEmitter
from core.interface.events import RuntimeEvent
from core.interface.requests import MCPElicitationRequest
from session.context import append_event
from session.goals import goal_artifact, replace_current_goal
from session.plans import plan_artifact, replace_current_plan
from tests.support.scripted import answer, inputs, results, start_scripted, state
from tests.test_agent_teams import recruit
from tests.test_team_communication import ManualTimer, bounded, send
from tests.test_textual_app import final_plan_interrupt, renderable_plain, start_artifact_review, wait_until
from ui.shared.interrupts import ASK_USER_OPEN_OPTION
from ui.textual.adapter import TextualFrontend
from ui.textual.app import MiraApp
from ui.textual.widgets import ChatLog, PromptBox, PromptPanel, SubagentsPanel
from ui.textual.widgets.autocomplete_input import AutocompleteInput, completion_fragment
from ui.textual.widgets.inspector import Inspector
from ui.textual.widgets.team import TEAM_PALETTE, TeamActivity, TeamNotice, TeamRoster, TeamRosterItem
from ui.textual.widgets.workspace import Workspace


class TeamChatroomTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def launch(self, script):
        application = await self.start(script)
        main = await application.open_session()
        app = MiraApp(workspace=application.workspace, prebuilt={"application": application, "core_session": main})
        application.frontend = TextualFrontend(app)
        return app, main

    async def submit(self, app, pilot, text):
        app.query_one(Workspace).activate("chat")
        prompt = app.query_one("#prompt", PromptBox)
        await self.until(lambda: app.ready and prompt.display and not prompt.disabled and not app.team_ui.toggling)
        await pilot.pause()
        app.action_focus_prompt()
        prompt.value = text + " " if text.startswith("/") else text
        await self.until(lambda: prompt.has_focus)
        if completion_fragment(prompt.value, len(prompt.value)) is not None:
            # Submit verbatim even when the final token opens @ autocomplete.
            await pilot.pause()
            await pilot.press("escape")
        await pilot.press("enter")

    async def until(self, predicate):
        await wait_until(predicate, timeout=15)

    async def test_lead_planning_and_local_commands_stay_in_chat(self):
        seen = []

        async def script(messages):
            seen.extend(inputs(messages))
            if "survey" not in results(messages):
                return AIMessage(content=[{"type": "reasoning", "reasoning": "Private survey"}],
                                 tool_calls=[{"name": "ls", "id": "survey", "args": {"path": "/"}}])
            return answer("Research reply")

        app, main = await self.launch(script)
        async with app.run_test(size=(124, 40)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            board = list(main.team_snapshot()["board"])
            for command in ("/help", "/tools", "/unknown-local", "/goal-show", "/plan-show"):
                await self.submit(app, pilot, command)
            log = app.query_one("#chat-log", ChatLog)
            await self.until(lambda: len(log.query(".command")) == 2)
            self.assertFalse(app.team_ui.lead.transcript.query(".command"))
            await self.submit(app, pilot, "/plan")
            await self.until(lambda: main.mode.get("planning"))
            self.assertEqual(app._mode_label(), "PLAN (Lead only)")
            await self.submit(app, pilot, "Research this")
            await self.until(lambda: seen and not app.busy)
            await pilot.pause()
            visible = " ".join(renderable_plain(child) for child in log.children)
            self.assertIn("unknown command: /unknown-local", visible)
            self.assertIn("Goals are available only in Chat mode.", visible)
            self.assertIn("Automatic Rubric evaluation is disabled", visible)
            self.assertIn("no current Plan", visible)
            self.assertIn("Teammates remain in Act", visible)
            self.assertIn("Research reply", visible)
            for restored in (False, True):
                if restored:
                    await main.close()
                    main = await app.application.open_session(main.id)
                    app._activate_core_session(main)
                    await pilot.pause()
                private = app.team_ui.lead.transcript
                self.assertFalse(log._tool_blocks or self.reasoning(log))
                self.assertIn("Private survey", self.reasoning(private))
                self.assertTrue(any(block["name"] == "ls" for block in private._tool_blocks.values()))
                self.assertFalse(private.query(".assistant"))
                self.assertTrue(any("Research reply" in renderable_plain(w) for w in log.query(".assistant")))
            await self.submit(app, pilot, "/act")
            await self.until(lambda: not main.mode.get("planning"))
            self.assertEqual(list(main.team_snapshot()["board"]), board)

    async def test_team_plan_implementation_is_one_private_lead_assignment(self):
        seen = []

        async def script(messages):
            seen.extend(inputs(messages))
            return answer("Verified.")

        app, main = await self.launch(script)
        async with app.run_test(size=(124, 40)) as pilot:
            await self.until(lambda: app.ready)
            plan = replace_current_plan(main.record, plan_artifact(
                plan_id="plan-1", title="Validate", objective="Review the input",
                context_and_constraints="Scope", key_changes=["Validate input"],
                test_plan=["Check results"], assumptions=["None"], success_criteria="Reject booleans.",
            ))
            await main.persist_graph_state()
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main.mode["rubric_enabled"] = True
            await self.submit(app, pilot, "/plan-show")
            chat = app.query_one("#chat-log", ChatLog)
            await self.until(lambda: plan["id"] in chat._plan_widgets)
            self.assertIn("Automatic Rubric evaluation is disabled", chat._plan_widgets[plan["id"]]._render_plan().plain)
            await app._handle_plan_action("implement", plan["id"])
            await self.until(lambda: seen and not app.busy)
            self.assertIn("Reject booleans.", seen[-1])
            self.assertIn("Verify the integrated result", seen[-1])
            self.assertNotIn("show_goal", self.model.tool_names[main.id])
            self.assertFalse(any(e["type"] == "rubric" for e in main.record["events"]))
            self.assertEqual(main.record["current_plan"], plan)
            for restored in (False, True):
                if restored:
                    await main.close()
                    main = await app.application.open_session(main.id)
                    app._activate_core_session(main)
                await pilot.pause()
                assignments = [e for e in main.record["events"] if e.get("metadata", {}).get("team_plan_implementation")]
                self.assertEqual(len(assignments), 1)
                self.assertNotIn("Execute the exact retained Plan", main.record["title"])
                self.assertTrue(any("Lead received the Plan" in renderable_plain(w) for w in chat.children))
                self.assertNotIn("Verify the integrated result", repr(main.team_snapshot()["board"]))
                private = app.team_ui.lead.transcript
                self.assertEqual(sum("Verify the integrated result" in renderable_plain(w) for w in private.query(".user")), 1)
                self.assertFalse(any("Verify the integrated result" in renderable_plain(w) for w in chat.query(".user")))

    async def test_goal_is_hidden_until_disband(self):
        async def script(messages):
            raise AssertionError("Goal controls must not start a model turn")

        app, main = await self.launch(script)
        async with app.run_test(size=(124, 40)) as pilot:
            await self.until(lambda: app.ready)
            goal = replace_current_goal(main.record, goal_artifact(
                goal_id="goal-1", title="Retained", objective="Keep me", success_criteria="Unchanged",
            ))
            await main.persist_graph_state()
            await self.submit(app, pilot, "/goal-show")
            chat = app.query_one("#chat-log", ChatLog)
            await self.until(lambda: bool(chat._goal_widgets))
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled and not app.team_ui.toggling)
            self.assertFalse(chat._goal_widgets)
            self.assertFalse(app.query_one("#artifact-status-button", Button).display)
            for operation in (main.create_goal("Replace"), main.clear_artifact("goal"), main.implement_artifact("goal")):
                with self.assertRaisesRegex(RuntimeError, "only in Chat"):
                    await operation
            await self.submit(app, pilot, "/goal-clear")
            await self.submit(app, pilot, "/team")
            await self.until(lambda: not main.team_enabled and not app.team_ui.toggling)
            self.assertEqual(main.record["current_goal"], goal)
            await self.submit(app, pilot, "/goal-show")
            await self.until(lambda: goal["id"] in chat._goal_widgets)

    async def test_team_plan_review_pauses_lead_activity_in_chat(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def script(messages):
            started.set()
            await release.wait()
            return answer("Done")

        app, main = await self.launch(script)
        async with app.run_test(size=(124, 40)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            await self.submit(app, pilot, "/plan inspect")
            await self.until(started.is_set)
            activity = app.query_one(TeamActivity)
            await self.until(lambda: "Lead" in activity.running)
            try:
                review = start_artifact_review(app, "plan", final_plan_interrupt())
                await self.until(lambda: app._pending_artifact_review is not None)
                plan_id = app._pending_artifact_review.artifact["id"]
                self.assertIn(plan_id, app.query_one("#chat-log", ChatLog)._plan_widgets)
                self.assertFalse(app.team_ui.lead.transcript._plan_widgets)
                self.assertNotIn("Lead", activity.running)
                revise = asyncio.create_task(app._handle_plan_action("revise", plan_id))
                panel = app.query_one("#prompt-panel", PromptPanel)
                editor = panel.query_one("#prompt-panel-input", Input)
                await self.until(lambda: editor.is_on_screen and editor.has_focus)
                self.assertFalse(app.team_ui.lead.panel.active)
                self.assertTrue(app.query_one("#prompt", PromptBox).disabled)
                editor.value = "Include a read-only check."
                await pilot.press("enter")
                await bounded(revise)
                decision = await bounded(review)
                self.assertEqual(decision["feedback"], "Include a read-only check.")
                self.assertIn("Lead", activity.running)
            finally:
                release.set()
            await self.until(lambda: not app.busy)

    async def test_inspector_commands_do_not_become_team_messages(self):
        async def script(messages):
            if not inputs(messages)[0].startswith("Your name is") and "hire" not in results(messages):
                return answer("", recruit("Alice", "hire"))
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 44)) as pilot:
            await self.submit(app, pilot, "/team Hire")
            await self.until(lambda: main.team_enabled and main.team_snapshot()["members"]
                             and not app.busy and main.team_snapshot()["members"][0]["status"] == "idle")
            board = list(main.team_snapshot()["board"])
            for target in ("Lead", main.team_snapshot()["members"][0]["id"]):
                inspector = await self.open_member(app, pilot, target)
                with patch.object(app, "notify") as notify:
                    await self.submit_inspector(inspector, pilot, "/plan investigate")
                    self.assertIn("Use Chat", notify.call_args.args[0])
                self.assertEqual(inspector.query_one("#inspector-steer", PromptBox).value, "/plan investigate")
                self.assertEqual(list(main.team_snapshot()["board"]), board)

    async def test_enable_from_sidebar_and_submit_to_existing_team(self):
        async def script(messages):
            return answer("done")

        app, owner = await self.launch(script)
        async with app.run_test(size=(124, 40)) as pilot:
            await self.until(lambda: app.ready)
            await pilot.click("#rail-team")
            await pilot.pause()
            button = app.query_one(".team-enable")
            self.assertFalse(button.has_focus)
            self.assertEqual(button.region.height, 1)
            self.assertLess(button.region.width, app.query_one(TeamRoster).region.width)
            await pilot.click(".team-enable")
            await self.until(lambda: owner.team_enabled and not app.team_ui.toggling)
            await self.submit(app, pilot, "/team Hello there")
            await self.until(lambda: not app.busy and owner.team_enabled)
            messages = owner.team_snapshot()["board"]
            self.assertEqual(sum(m["content"] == "Hello there" for m in messages), 1)
            prompt = app.query_one("#prompt", PromptBox)
            prompt.focus()
            await pilot.press("up")
            self.assertEqual(prompt.value, "/team Hello there")

    async def test_team_completions_follow_live_sessions_and_address_collisions(self):
        async def script(messages):
            if inputs(messages)[-1].endswith("Hire") and "dev" not in results(messages):
                return answer("", recruit("Developer", "dev"))
            return answer("NO_UPDATE")

        app, owner = await self.launch(script)
        (app.workspace / "Developer").write_text("Local file", encoding="utf-8")
        async with app.run_test(size=(124, 40)) as pilot:
            await self.submit(app, pilot, "/team Hire")
            await self.until(lambda: owner.team_enabled)
            await self.until(lambda: not app.busy and owner.team_recipient_names() == ("Lead", "Developer"))
            completion = app.query_one(AutocompleteInput)
            prompt = app.query_one("#prompt", PromptBox)
            app.action_focus_prompt()
            for query in ("dev", "Dev", "DEV"):
                prompt.value = f"@{query}"
                await self.until(lambda: {item.kind for item in completion.items} >= {"team", "file"})
                self.assertEqual([item.display for item in completion.items[:2]], ["Developer", "Developer"])
            await pilot.press("enter")
            self.assertEqual(prompt.value, "@Developer")
            prompt.value += " Please review"
            await pilot.press("enter")
            await self.until(lambda: len(owner.team_snapshot()["board"]) == 2)
            self.assertEqual(owner.team_snapshot()["board"][-1]["recipient"], "Developer")

            prompt.value = "@DEV"
            await self.until(lambda: len(completion.items) >= 2)
            await pilot.press("down", "enter")
            self.assertEqual(prompt.value, '@"Developer"')
            self.assertEqual(local_file_references(prompt.value), ["/Developer"])
            self.assertEqual(owner.route_team_prompt(prompt.value + " read this"), (False, None))
            self.assertEqual(owner.route_team_prompt("@./Developer read this"), (False, None))
            self.assertEqual(owner.route_team_prompt("@unmatched_file review this"), (False, None))

            prompt.value = ""
            await pilot.pause()
            prompt.value = "@DEV"
            await self.until(lambda: any(item.kind == "team" for item in completion.items))
            await pilot.click("#new-chat")
            await self.until(lambda: app.core_session is not owner)
            self.assertFalse(any(item.kind == "team" for item in completion.items))
            app._activate_core_session(owner)
            prompt.value = "@LEAD @DEV"
            await self.until(lambda: {item.kind for item in completion.items} >= {"team", "file"})
            self.assertFalse(owner.team_disband_needs_confirmation())
            await self.submit(app, pilot, "/team")
            await self.until(lambda: not owner.team_enabled)
            self.assertFalse(app.query_one(PromptPanel).active)
            app.action_focus_prompt()
            prompt.value = "@DEV"
            await self.until(lambda: any(item.kind == "file" for item in completion.items))
            self.assertFalse(any(item.kind == "team" for item in completion.items))

    @staticmethod
    def bubbles(app):
        return [widget for widget in app.query_one(ChatLog).query(".message")
                if hasattr(widget, "team_message_id")]

    @staticmethod
    def labels(app):
        roster = app.query_one(TeamRoster)
        return {
            row.member_id: renderable_plain(row.label) if row.member_id == "disabled" else "\n".join((
                " ".join(filter(None, (renderable_plain(row.label), renderable_plain(row.unread)))),
                renderable_plain(row.execution), renderable_plain(row.health),
            ))
            for row in roster.query(TeamRosterItem) if row.display
        }

    async def open_member(self, app, pilot, member_id):
        roster = app.query_one(TeamRoster)
        if app.history_collapsed or app.sidebar_kind != "team":
            await pilot.click("#rail-team")
        row = roster._rows[member_id]
        await pilot.pause()
        await pilot.click(row.label)
        inspector = app.query_one(Inspector)
        await self.until(lambda: inspector.display and inspector.focus_target.has_focus and (
            inspector.team_view.lead if member_id == "Lead" else
            inspector.teammate and inspector.teammate.member_id == member_id))
        return inspector

    async def choose_private(self, inspector, pilot, index):
        panel = inspector.team_view.panel
        selector = f"#prompt-choice-{index}"
        await self.until(lambda: panel is not None and panel.active and bool(panel.query(selector)))
        button = panel.query_one(selector, Button)
        await self.press_button(pilot, button)

    async def press_button(self, pilot, button):
        await self.until(lambda: button.is_mounted and button.display)
        button.scroll_visible(immediate=True, animate=False)
        await pilot.pause()
        button.focus()
        await self.until(lambda: button.has_focus)
        await pilot.press("enter")

    async def stop_teammate(self, inspector, pilot, *, answer="y"):
        inspector.focus_target.focus()
        await pilot.press("alt+q")
        await self.until(lambda: inspector.team_view._stop_confirmation is not None
                         and bool(inspector.team_view._stop_confirmation.query("#prompt-choice-0")))
        await pilot.press(answer)
        await self.until(lambda: inspector.team_view._stop_confirmation is None)

    async def submit_inspector(self, inspector, pilot, text):
        prompt = inspector.query_one("#inspector-steer", PromptBox)
        prompt.focus()
        prompt.value = text
        await pilot.press("enter")

    @staticmethod
    def reasoning(log):
        return [renderable_plain(detail.source) for detail in log._activity_details.values()
                if detail.category == "Thinking"]

    async def test_team_chat_and_inspectors_route_idle_and_running_input_once(self):
        started, release = asyncio.Event(), asyncio.Event()
        seen = []
        step = ""

        async def script(messages):
            tools = results(messages)
            if not step:
                if not inputs(messages)[0].startswith("Your name is") and "hire" not in tools:
                    return answer("", recruit("Alice", "hire"))
                return answer("NO_UPDATE")
            if step not in tools:
                started.set()
                await release.wait()
                return answer("", {"name": "ls", "id": step, "args": {"path": "/"}})
            seen.append(inputs(messages))
            return answer(f"Done {step}")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Hire")
            await self.until(lambda: not app.busy and main.team_snapshot()["members"][0]["status"] == "idle")
            alice = main.team_snapshot()["members"][0]["id"]
            activity = app.query_one(TeamActivity)
            for index, (target, prefix) in enumerate((
                ("Lead", "@Lead "), ("Lead", ""), (alice, "@Alice "), (alice, None), ("Lead", None),
            )):
                step = f"step-{index}"
                started.clear()
                release.clear()
                inspector = await self.open_member(app, pilot, target)
                prompt = inspector.query_one("#inspector-steer", PromptBox)
                self.assertTrue(prompt.is_on_screen and not prompt.disabled)
                log = inspector.transcript
                before = len(main.team_snapshot()["board"])
                for phase in ("idle", "running"):
                    text = f"{phase} {step}"
                    if prefix is None:
                        await self.submit_inspector(inspector, pilot, text)
                    else:
                        await self.submit(app, pilot, prefix + text)
                    await bounded(started.wait())
                    if target == "Lead":
                        await self.until(lambda: "Lead is working" in renderable_plain(activity))
                entries = main.team_snapshot()["board"][before:]
                self.assertEqual(len(entries), 2)
                self.assertEqual([list(item["deliveries"]) for item in entries], [[target], [target]])
                self.assertEqual([log._team_bubbles[item["id"]].border_title for item in entries], ["You", "You"])
                prompt.value = "draft across completion"
                release.set()
                await self.until(lambda: len(seen) == index + 1 and not app.busy and not activity.display)
                self.assertEqual(prompt.value, "draft across completion")
                prompt.value = ""
                for phase in ("idle", "running"):
                    self.assertEqual(sum(text.endswith(f"{phase} {step}") for text in seen[-1]), 1)
                reply = list(log.query(".assistant"))[-1]
                self.assertEqual(reply.border_title, "Lead" if target == "Lead" else "Alice")
                ordered = list(log.query(".message"))
                self.assertLess(ordered.index(log._team_bubbles[entries[-1]["id"]]), ordered.index(reply))
                report, = [item for item in main.team_snapshot()["board"] if item["content"] == f"Done {step}"]
                self.assertEqual(report["recipient"], "You" if target == "Lead" else "Lead")
                self.assertEqual(sum(w.team_message_id == report["id"] for w in self.bubbles(app)), 1)
            lead = app.team_ui.lead.transcript
            self.assertEqual(sum(block.border_title == "Alice · Assignment result"
                                 for block in lead._team_bubbles.values()), 2)

    async def test_team_attachments_and_work_mail_survive_replay(self):
        from tests.test_team_work import create, tool as work_tool

        seen = []

        async def script(messages):
            seen.extend(msg for msg in messages if isinstance(msg, HumanMessage)
                        and msg.additional_kwargs.get("mira_mcp_attachments"))
            if inputs(messages)[0].startswith("Your name is"):
                return answer("WAITING")
            for call in (create("Review"), recruit("Ada", "hire"),
                         work_tool("team_work_assign", "assign", task_id="1", owner="Ada")):
                if call["id"] not in results(messages):
                    return answer("", call)
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(140, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            resource = MCPResource("ref", "docs", "repo://guide")
            app.application.mcp_manager.resource_registry["ref"] = resource
            await self.submit(app, pilot, '@"guide file.txt" @ref review')
            await self.until(lambda: not app.busy and main.team_snapshot()["members"][0]["status"] == "idle")
            self.assertEqual(seen[0].additional_kwargs["mira_mcp_attachments"], [resource.attachment()])
            self.assertIn("/guide file.txt", local_file_references(seen[0].text))
            member = main.team_snapshot()["members"][0]["id"]
            inspector = await self.open_member(app, pilot, member)
            notice, = inspector.transcript._team_bubbles.values()
            self.assertEqual(notice.border_title, "Lead · Shared work")
            self.assertIn("Review", renderable_plain(notice))
            self.assertEqual(len(self.bubbles(app)), 1)
            self.assertFalse(app.query_one(TeamActivity).display)
            await self.submit_inspector(inspector, pilot, "Use @ref too")
            await self.until(lambda: any(msg.text.endswith("Use @ref too") for msg in seen))
            await self.until(lambda: main.team_snapshot()["members"][0]["status"] == "idle")
            self.assertEqual(len(self.bubbles(app)), 2)
            await main.close()
            reopened = await app.application.open_session(main.id)
            app._activate_core_session(reopened)
            await pilot.pause()
            inspector = await self.open_member(app, pilot, member)
            self.assertEqual([w.border_title for w in inspector.transcript._team_bubbles.values()],
                             ["Lead · Shared work", "You"])
            self.assertEqual(len(self.bubbles(app)), 2)

    async def test_lead_stream_and_activity_survive_switching_and_closing(self):
        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Developer"):
                return answer("WAITING")
            if "hire" not in results(messages):
                return answer("", recruit("Developer", "hire"))
            return answer("Lead answer")

        app, main = await self.launch(script)
        async with app.run_test(size=(146, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and main.team_snapshot()["members"][0]["status"] == "idle")
            member, = main.team_snapshot()["members"]
            board = app.query_one("#chat-log", ChatLog)
            emitter = FrontendEmitter(app.application.frontend, session_id=main.id, turn_id="live")
            emitter.session_state("turn_started")
            emitter.reasoning_delta("Private rea")
            inspector = await self.open_member(app, pilot, "Lead")
            log = inspector.transcript
            turn = log._activity_turn
            self.assertIn("Lead answer", [renderable_plain(w) for w in log.query(".assistant")])
            await self.open_member(app, pilot, member["id"])
            self.assertIsNot(inspector.transcript, log)
            emitter.reasoning_delta("soning")
            emitter.tool_call_delta("read_file", '{"file_path":"/pri', call_id="read")
            await self.open_member(app, pilot, "Lead")
            self.assertIs(inspector.transcript, log)
            self.assertEqual(self.reasoning(log), ["Private reasoning"])
            draft = log._tool_blocks["id:live:read"]
            self.assertTrue(draft["draft"])
            detail = log._activity_details[draft["widget"]]
            detail.collapsed = False
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: not inspector.display)
            emitter.tool_call("read_file", {"file_path": "/private"}, call_id="read")
            emitter.tool_result("read_file", "private output", call_id="read", duration_ms=42)
            emitter.text_delta("Partial")
            await self.open_member(app, pilot, "Lead")
            self.assertIs(log._activity_turn, turn)
            self.assertFalse(detail.collapsed)
            self.assertIs(log._tool_blocks["id:live:read"], draft)
            self.assertEqual((draft["result"], draft["duration_ms"]), ("private output", 42))
            self.assertEqual(log._assistant_text, "Partial")
            await self.open_member(app, pilot, member["id"])
            emitter.text_delta(" response")
            emitter.model_stream_finished()
            app.finish_turn()
            await self.open_member(app, pilot, "Lead")
            self.assertEqual(turn.state, "completed")
            self.assertIsNotNone(turn.duration_ms)
            self.assertEqual(sum(renderable_plain(w) == "Partial response" for w in log.query(".assistant")), 1)
            # A new provider turn can reuse an ID without replacing the first result.
            next_turn = FrontendEmitter(app.application.frontend, session_id=main.id, turn_id="next")
            next_turn.session_state("turn_started")
            next_turn.tool_call("read_file", {"file_path": "/other"}, call_id="read")
            next_turn.tool_result("read_file", "other output", call_id="read")
            app.finish_turn()
            self.assertEqual(log._tool_blocks["id:next:read"]["result"], "other output")
            self.assertEqual(draft["result"], "private output")
            self.assertFalse(board._tool_blocks or board._turns or board.query(".activity-summary"))
            self.assertEqual([m["content"] for m in main.team_snapshot()["board"]], ["Recruit", "Lead answer"])

    async def test_lead_subagents_and_rubric_stay_in_the_inspector(self):
        async def script(messages):
            return answer("Done")

        app, main = await self.launch(script)
        async with app.run_test(size=(140, 43)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled and not app.team_ui.toggling)
            board = app.query_one("#chat-log", ChatLog)
            app.start_subagent_live()
            app.subagent_started("general-purpose", "Private delegation")
            inspector = await self.open_member(app, pilot, "Lead")
            self.assertTrue(inspector.query_one(SubagentsPanel).has_running_subagents())
            self.assertFalse(app.query_one(SubagentsPanel).has_running_subagents())
            app.subagent_finished("general-purpose", "Private result")
            app.stop_subagent_live()
            app.rubric_evaluation_finished({
                "grading_run_id": "private", "iteration": 0, "result": "passed", "criteria": [],
            }, 1)
            await pilot.pause()
            self.assertEqual(len(inspector.transcript.query(".rubric-inspect")), 2)
            self.assertFalse(board.query(".rubric-inspect") or board.query(".delegation"))

    async def test_teammate_question_owns_input_without_publishing_the_answer(self):
        answers = []

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is"):
                if "q" not in results(messages):
                    return answer("", {"name": "ask_user", "id": "q",
                                       "args": {"question": "Where?", "options": ["Here", ASK_USER_OPEN_OPTION]}})
                answers.append(results(messages)["q"].content)
            elif "hire" not in results(messages):
                return answer("", recruit("Ada", "hire"))
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(140, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: len(main.team_pending_requests()) == 1)
            inspector = await self.open_member(app, pilot, main.team_snapshot()["members"][0]["id"])
            panel = inspector.team_view.panel
            await self.until(lambda: panel.active and panel.has_focus)
            self.assertTrue(inspector._prompt.disabled)
            self.assertFalse(app.query_one("#prompt", PromptBox).disabled)
            await pilot.press("x", "y", "enter")
            self.assertTrue(panel.active)
            self.assertEqual(inspector._prompt.value, "")
            await self.choose_private(inspector, pilot, 1)
            editor = panel.query_one("#prompt-panel-input", Input)
            await self.until(lambda: editor.has_focus)
            self.assertTrue(inspector._prompt.disabled)
            await pilot.press("o", "k", "enter")
            await self.until(lambda: answers and not inspector._prompt.disabled)
            self.assertIn("ok", str(answers[0]))
            self.assertEqual([m["content"] for m in main.team_snapshot()["board"]], ["Recruit"])

    async def test_lead_approval_notice_steering_replay_and_disband_history(self):
        async def script(messages):
            tools = results(messages)
            if "write" not in tools:
                return AIMessage(content=[{"type": "reasoning", "reasoning": "PRIVATE LEAD REASONING"}],
                                 tool_calls=[{"name": "write_file", "id": "write",
                                              "args": {"file_path": "/lead.txt", "content": "PRIVATE BODY"}}])
            return answer("PRIVATE LEAD FINAL")

        app, main = await self.launch(script)
        async with app.run_test(size=(146, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.submit(app, pilot, "Write and publish")
            board = app.query_one("#chat-log", ChatLog)
            panel = app.team_ui.lead.panel
            await self.until(lambda: panel.active and bool(panel.query("#prompt-choice-0")))
            notice, = board.query(TeamNotice)
            self.assertEqual(renderable_plain(notice), "Lead is waiting for approval.")
            self.assertEqual(notice.border_title, "info")
            await pilot.hover(notice)
            self.assertTrue(notice.styles.text_style.underline)
            request, = main.team_pending_requests()
            self.assertFalse(app.query_one("#prompt-panel", PromptPanel).active)
            await pilot.click(notice)
            inspector = app.query_one(Inspector)
            await self.until(lambda: inspector.display and inspector.team_view.lead)
            log = inspector.transcript
            self.assertEqual(self.reasoning(log), ["PRIVATE LEAD REASONING"])
            self.assertTrue(log.activity_is_waiting)
            await self.until(lambda: panel.is_on_screen)
            await pilot.pause()
            self.assertLessEqual(panel.region.bottom, inspector._prompt.region.y)
            self.assertTrue(inspector._prompt.disabled)
            self.assertTrue(panel.has_focus)
            await pilot.press("enter")
            self.assertTrue(panel.active)
            self.assertTrue(main.steer("PRIVATE STEER", private=True))
            await self.until(lambda: bool(log._steering_blocks))
            receipt, = log._steering_blocks.values()
            await self.until(lambda: bool(receipt.query(Button)))
            await self.press_button(pilot, receipt.query_one(Button))
            await self.until(lambda: "cancelled" in receipt.border_title)
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: not inspector.display)
            self.assertEqual(main.team_pending_requests(), (request,))
            await self.open_member(app, pilot, "Lead")
            await self.press_button(pilot, panel.query_one("#prompt-choice-0"))
            await self.until(lambda: not app.busy)
            self.assertEqual((app.application.workspace / "lead.txt").read_text(), "PRIVATE BODY")
            self.assertEqual(renderable_plain(notice), "Lead's request was answered.")
            self.assertFalse(main.team_pending_requests())
            self.assertTrue(any(block["name"] == "write_file" and block["terminal"]
                                for block in log._tool_blocks.values()))
            self.assertEqual([m["content"] for m in main.team_snapshot()["board"]], ["Write and publish"])
            await main.close()
            reopened = await app.application.open_session(main.id)
            app._activate_core_session(reopened)
            await pilot.pause()
            await self.open_member(app, pilot, "Lead")
            self.assertEqual(self.reasoning(log), ["PRIVATE LEAD REASONING"])
            self.assertEqual(len(log._steering_blocks), 1)
            self.assertEqual(len(log._tool_blocks), 1)
            self.assertEqual([renderable_plain(w) for w in log.query(".assistant")], ["PRIVATE LEAD FINAL"])
            self.assertEqual([renderable_plain(w) for w in board.query(TeamNotice)],
                             ["Lead's request was answered.", "Lead replied privately. Open the Inspector."])
            await self.submit(app, pilot, "/team")
            await self.until(lambda: not reopened.team_enabled)
            await pilot.pause()
            history = next(w for w in board.query(TeamNotice) if "Open Lead history" in renderable_plain(w))
            await pilot.click(history)
            await self.until(lambda: inspector.display and inspector.team_view.lead)
            self.assertIs(inspector.focus_target, log)
            self.assertFalse(board._turns or board._tool_blocks or board._steering_blocks)
            self.assertEqual([w.team_message_id for w in self.bubbles(app)], [item["id"] for item in reopened.team_snapshot()["board"]])
            self.assertFalse(any("PRIVATE" in renderable_plain(w) for w in board.query(".message")))

    async def test_cold_lead_interaction_restores_only_in_owning_inspector(self):
        questions = []
        answers = []

        async def script(messages):
            if "question" not in results(messages):
                questions.append(inputs(messages)[0].splitlines()[-1])
                return answer("", {"name": "ask_user", "id": "question",
                                   "args": {"question": "PRIVATE QUESTION", "options": ["Red", "Blue"]}})
            answers.append(results(messages)["question"].content)
            return answer("Public result")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 42)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.submit(app, pilot, "Ask once")
            panel = app.team_ui.lead.panel
            await self.until(lambda: panel.active)
            request, = main.team_pending_requests()
            turn = main.mode["turn_id"]
            notice = app.query_one("#chat-log", ChatLog).query_one(TeamNotice)
            notice.focus()
            await pilot.press("enter")
            await self.until(lambda: app.query_one(Inspector).team_view.lead and panel.is_on_screen)
            await pilot.press("alt+q")
            await self.until(lambda: not app.busy and main.pending_recovery == "interaction")
            await main.close()
            await app._load_session(main.id)
            reopened = app.core_session
            self.assertIsNot(reopened, main)
            self.assertFalse(panel.active)
            self.assertTrue(app.team_ui.recovery_notice)
            inspector = await self.open_member(app, pilot, "Lead")
            await self.submit_inspector(inspector, pilot, "/continue")
            await self.until(lambda: panel.active and bool(panel.query("#prompt-choice-1")))
            self.assertEqual(reopened.mode["turn_id"], turn)
            self.assertNotIn(request, reopened.team_pending_requests())
            self.assertEqual(renderable_plain(panel.query_one("#prompt-panel-message")), "PRIVATE QUESTION")
            await self.press_button(pilot, panel.query_one("#prompt-choice-1"))
            await self.until(lambda: not app.busy and reopened.pending_recovery == "none")
            self.assertEqual(questions, ["Ask once"])
            self.assertEqual(len(answers), 1)
            self.assertIn("Blue", answers[0])
            board = app.query_one("#chat-log", ChatLog)
            self.assertFalse(any("PRIVATE" in renderable_plain(w) for w in board.query(".message")))
            # Removing the transient recovery notice completes on the next UI refresh.
            await self.until(lambda: app.team_ui.recovery_notice is None and len(board.query(TeamNotice)) == 2)
            self.assertEqual([renderable_plain(w) for w in board.query(TeamNotice)],
                             ["Lead's request was closed.", "Lead's request was answered."])
            self.assertEqual(reopened.team_snapshot()["board"][-1]["content"], "Public result")

    async def test_lead_inspector_stop_continue_and_abandon(self):
        started = asyncio.Event()
        hold = True

        async def script(messages):
            if hold:
                started.set()
                await asyncio.Future()
            return answer("Resumed answer")

        app, main = await self.launch(script)
        async with app.run_test(size=(140, 43)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled and not app.team_ui.toggling)
            inspector = await self.open_member(app, pilot, "Lead")
            for command in ("/continue", "/recover"):
                started.clear()
                hold = True
                await self.submit(app, pilot, "Work")
                await bounded(started.wait())
                # An already selected Inspector also learns when steering opens.
                self.assertIsInstance(inspector.focus_target, PromptBox)
                inspector = await self.open_member(app, pilot, "Lead")
                turn_id = main.mode["turn_id"]
                await self.stop_teammate(inspector, pilot)
                await self.until(lambda: not app.busy and main.pending_recovery == "incomplete")
                self.assertTrue(app.team_ui.recovery_notice)
                hold = False
                await self.submit_inspector(inspector, pilot, command)
                await self.until(lambda: not app.busy and main.pending_recovery == "none")
                self.assertIsNone(app.team_ui.recovery_notice)
                self.assertEqual(main.mode["turn_id"], turn_id)
            self.assertEqual([renderable_plain(w) for w in inspector.transcript.query(".assistant")],
                             ["Resumed answer"])
            self.assertEqual([m["content"] for m in main.team_snapshot()["board"]], ["Work", "Resumed answer", "Work"])

    async def test_private_inspector_routes_concurrent_approval_and_questions(self):
        developer_started = asyncio.Event()
        release_tool = asyncio.Event()
        developer_report = asyncio.Event()
        release_developer = asyncio.Event()
        seen = {}

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                if "same" not in tools:
                    developer_started.set()
                    await release_tool.wait()
                    return AIMessage(
                        content=[{"type": "reasoning", "reasoning": "PRIVATE DEVELOPER REASONING"}],
                        tool_calls=[{"name": "write_file", "id": "same",
                                     "args": {"file_path": "/team-test.txt", "content": "PRIVATE FILE BODY"}}],
                    )
                seen["Developer"] = messages
                if "report-d" not in tools:
                    developer_report.set()
                    await release_developer.wait()
                    return answer("", send("Lead", "Developer finished.", "report-d"))
                return answer("PRIVATE DEVELOPER RESPONSE")
            if prompts[0].startswith("Your name is Reviewer"):
                if "same" not in tools:
                    return answer("", {"name": "ask_user", "id": "same",
                                       "args": {"question": "PRIVATE REVIEW QUESTION", "options": ["One", "Two"]}})
                seen["Reviewer"] = messages
                if "report-r" not in tools:
                    return answer("", send("Lead", "Reviewer finished.", "report-r"))
                return answer("PRIVATE REVIEW RESPONSE")
            if "hire-d" not in tools:
                return answer("", recruit("Developer", "hire-d"), recruit("Reviewer", "hire-r"))
            if prompts[-1].endswith("Ask Lead too") and "main-question" not in tools:
                return answer("", {"name": "ask_user", "id": "main-question",
                                   "args": {"question": "Lead question", "options": ["Yes", "No"]}})
            if "main-question" in tools:
                seen["Lead"] = messages
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(150, 47)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await bounded(developer_started.wait())
            await self.until(lambda: not app.busy and len(main.team_pending_requests()) == 1)
            developer = main._team.local.registry.resolve("Developer")
            reviewer = main._team.local.registry.resolve("Reviewer")
            inspector = await self.open_member(app, pilot, developer.id)
            log = inspector.query_one(ChatLog)
            self.assertIn("Developer", inspector.title)
            self.assertEqual(app.core_session.id, main.id)
            self.assertEqual(len(log.query(".user")), 1)
            release_tool.set()
            await self.until(lambda: len(main.team_pending_requests()) == 2 and inspector.team_view.panel is not None)
            self.assertFalse(app.query_one(TeamActivity).display)
            self.assertTrue(main.team_disband_needs_confirmation())
            approvals = inspector.teammate.pending
            developer_turn, developer_run = developer.turn_id, developer.run_id
            self.assertIn("PRIVATE DEVELOPER REASONING", self.reasoning(log),
                          main.teammate_inspection(developer.id).transcript)
            self.assertTrue(any(block["args"]["content"] == "PRIVATE FILE BODY" for block in log._tool_blocks.values()))
            main_chat = app.query_one("#chat-log", ChatLog)
            notices = {bubble.member_id: bubble for bubble in main_chat.query(TeamNotice)}
            for notice in notices.values():
                self.assertEqual(notice.border_title, "info")
                self.assertEqual(notice.styles.border_top[1].hex, "#6CB6FF")
            await pilot.pause()
            self.assertLessEqual(inspector.team_view.panel.region.bottom, inspector._prompt.region.y)
            self.assertTrue(inspector._prompt.disabled)
            self.assertEqual(renderable_plain(notices[developer.id]), "Developer is waiting for approval.")
            self.assertEqual(renderable_plain(notices[reviewer.id]), "Reviewer is waiting for your input.")
            self.assertFalse(any("PRIVATE" in str(event) for event in main.record["events"]))
            await self.submit(app, pilot, "@Developer @Reviewer Keep the original assignment")
            await self.until(lambda: len(self.bubbles(app)) == 2)
            held = main.team_snapshot()["board"][1]["deliveries"]
            self.assertEqual({key: receipt["state"] for key, receipt in held.items()},
                             {developer.id: "pending", reviewer.id: "pending"})

            # Native private steering remains cancellable for API callers.
            for text in ("PRIVATE STEERING FIRST", "PRIVATE STEERING TO CANCEL", "PRIVATE STEERING SECOND"):
                self.assertTrue(main.steer_teammate(developer.id, developer.run_id, text))
            await self.until(lambda: len(log._steering_blocks) == 3)
            first, cancelled, second = tuple(log._steering_blocks)
            await self.until(lambda: bool(log._steering_blocks[cancelled].query(Button)))
            button = log._steering_blocks[cancelled].query_one(Button)
            await self.press_button(pilot, button)
            await self.until(lambda: "cancelled" in log._steering_blocks[cancelled].border_title)
            self.assertEqual(developer.run_id, developer_run)
            self.assertNotIn("PRIVATE STEERING", repr(main.record["events"]))

            # Lead can open and answer its own native request while both peer requests wait.
            await self.submit(app, pilot, "Ask Lead too")
            main_panel = app.team_ui.lead.panel
            await self.until(lambda: main_panel.active and bool(main_panel.query("#prompt-choice-0")))
            self.assertEqual(len(main.team_pending_requests()), 3)
            self.assertFalse(app.query_one("#prompt-panel", PromptPanel).active)
            await self.open_member(app, pilot, "Lead")
            await self.until(lambda: main_panel.is_on_screen and bool(main_panel.query("#prompt-choice-0")))
            self.assertTrue(inspector._prompt.disabled)
            await self.press_button(pilot, main_panel.query_one("#prompt-choice-0"))
            await self.until(lambda: not app.busy and "Lead" in seen)
            self.assertIn("Yes", str(results(seen["Lead"])["main-question"].content))

            # Closing hides the presentation only. Click the public status to open the other request.
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: inspector.teammate is None and not inspector.display)
            self.assertEqual(len(main.team_pending_requests()), 2)
            await pilot.pause()
            notices[reviewer.id].scroll_visible(immediate=True, animate=False)
            await pilot.pause()
            await pilot.click(notices[reviewer.id])
            await self.until(lambda: inspector.teammate and inspector.teammate.member_id == reviewer.id
                             and inspector.team_view.panel is not None and inspector.team_view.panel.active)
            reviewer_panel = inspector.team_view.panel
            self.assertEqual(renderable_plain(reviewer_panel.query_one("#prompt-panel-message")),
                             "PRIVATE REVIEW QUESTION")
            await self.choose_private(inspector, pilot, 1)
            await self.until(lambda: reviewer.status == "idle")
            self.assertIn("Two", str(results(seen["Reviewer"])["same"].content))
            self.assertTrue(any(text.endswith("Keep the original assignment") for text in inputs(seen["Reviewer"])))
            receipts = main.team_snapshot()["board"][1]["deliveries"]
            self.assertEqual(receipts[reviewer.id]["state"], "presented")
            self.assertEqual(receipts[developer.id]["state"], "pending")
            self.assertTrue(any(block["name"] == "ask_user" and "Two" in block["result"]
                                for block in log._tool_blocks.values()))
            self.assertEqual(main.team_pending_requests(), (approvals.id,))
            self.assertNotIn("Developer", seen)
            self.assertEqual(notices[reviewer.id].border_title, "info")
            self.assertEqual(renderable_plain(notices[reviewer.id]), "Reviewer's request was answered.")
            self.assertFalse(any("DEVELOPER" in renderable_plain(w) for w in log.query(".message")))

            await self.open_member(app, pilot, developer.id)
            self.assertEqual(self.reasoning(log), ["PRIVATE DEVELOPER REASONING"])
            self.assertEqual(len(log._steering_blocks), 3)
            self.assertEqual(inspector.teammate.pending.id, approvals.id)
            await self.choose_private(inspector, pilot, 0)
            await bounded(developer_report.wait())
            self.assertEqual((developer.run_id, developer.turn_id), (developer_run, developer_turn))
            self.assertFalse(main.respond_to_teammate(approvals, [{"type": "reject_once"}]))
            self.assertIsNone(main.teammate_steering_cancel_action(developer.id, first))
            self.assertIsNone(main.teammate_steering_cancel_action(developer.id, second))
            developer_inputs = inputs(seen["Developer"])
            self.assertTrue(any(text.endswith("PRIVATE STEERING FIRST") for text in developer_inputs))
            self.assertTrue(any(text.endswith("PRIVATE STEERING SECOND") for text in developer_inputs))
            self.assertFalse(any("PRIVATE STEERING TO CANCEL" in text for text in developer_inputs))
            self.assertTrue(any(text.endswith("Keep the original assignment") for text in developer_inputs))
            self.assertFalse(any("PRIVATE STEERING" in text for name in ("Lead", "Reviewer") for text in inputs(seen[name])))
            self.assertIn("PRIVATE FILE BODY", (app.application.workspace / "team-test.txt").read_text())
            self.assertTrue(any(block["name"] == "write_file" and block["terminal"]
                                for block in log._tool_blocks.values()))
            release_developer.set()
            await self.until(lambda: developer.status == "idle")
            await self.until(lambda: any("PRIVATE DEVELOPER RESPONSE" in renderable_plain(w)
                                         for w in log.query(".assistant")))
            color = TEAM_PALETTE[developer.recruitment_index]
            self.assertEqual(log.query(".assistant").last().styles.border_top[1].hex, color)
            await self.open_member(app, pilot, reviewer.id)
            self.assertEqual(log.query(".assistant").last().styles.border_top[1].hex,
                             TEAM_PALETTE[reviewer.recruitment_index])
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: inspector.teammate is None)
            self.assertIsNone(log.inspector_color)
            await self.open_member(app, pilot, developer.id)
            replies = [w for w in log.query(".assistant") if "PRIVATE DEVELOPER RESPONSE" in renderable_plain(w)]
            self.assertEqual(len(replies), 1)
            self.assertEqual(replies[0].styles.border_top[1].hex, color)
            board = main.team_snapshot()["board"]
            self.assertEqual({message["content"] for message in board},
                             {"Recruit", "Ask Lead too", "Developer finished.", "Reviewer finished.",
                              "@Developer @Reviewer Keep the original assignment"})
            self.assertEqual(board[1]["deliveries"][developer.id]["state"], "presented")

    async def test_teammate_stop_and_explicit_interactive_recovery(self):
        assignments = []
        answers = []

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            if prompts[0].startswith("Your name is "):
                name = prompts[0].splitlines()[0].removeprefix("Your name is ").removesuffix(".")
                if "q" not in tools:
                    assignments.append(name)
                    return answer("", {"name": "ask_user", "id": "q",
                                       "args": {"question": f"PRIVATE QUESTION FOR {name}", "options": ["One", "Two"]}})
                answers.append((name, tools["q"].content))
                return answer(f"PRIVATE RESULT FOR {name}")
            if "a" not in tools:
                return answer("", recruit("Developer", "a"), recruit("Reviewer", "b"))
            if prompts[-1].endswith("Block Lead"):
                await asyncio.Future()
            return answer("Lead continued.")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 42)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and len(main.team_pending_requests()) == 2)
            developer = main._team.local.registry.resolve("Developer")
            reviewer = main._team.local.registry.resolve("Reviewer")
            developer_session = main._team.local.session(developer)
            reviewer_session = main._team.local.session(reviewer)
            old_dev = developer_session.frontend.pending
            old_review = reviewer_session.frontend.pending
            inspector = await self.open_member(app, pilot, developer.id)
            await self.submit(app, pilot, "Block Lead")
            await self.until(lambda: main.runtime_state == "running" and app.busy)
            await self.open_member(app, pilot, developer.id)
            await self.stop_teammate(inspector, pilot, answer="n")
            self.assertEqual(developer_session.frontend.pending.id, old_dev.id)
            await self.stop_teammate(inspector, pilot)
            await self.until(lambda: developer.status == "stopped" and inspector.teammate.recovery == "interaction")
            self.assertEqual(main.runtime_state, "running")
            self.assertTrue(app.busy)
            self.assertIsNone(developer_session.frontend._answer)
            self.assertEqual(reviewer_session.frontend.pending.id, old_review.id)
            self.assertFalse(main.respond_to_teammate(old_dev, "One"))
            self.assertEqual(sorted(assignments), ["Developer", "Reviewer"])
            self.assertEqual(answers, [])

            inspector.post_message(Inspector.Closed())
            await self.until(lambda: inspector.teammate is None)
            await self.open_member(app, pilot, developer.id)
            self.assertIsNone(inspector.teammate.pending)
            self.assertEqual(developer.status, "stopped")
            self.assertFalse(list(inspector.query("#teammate-inspector-header Button")))
            self.assertEqual(inspector.focus_target.placeholder, "Enter /continue or /recover")
            self.assertIn("/continue — Restore the request.", renderable_plain(inspector.team_view._recovery_warning))
            await pilot.press("alt+q")
            self.assertIsNone(inspector.team_view._stop_confirmation)
            self.assertEqual(main.runtime_state, "running")
            await self.submit_inspector(inspector, pilot, "/continue")
            await self.until(lambda: inspector.teammate.pending is not None)
            self.assertEqual(inspector.teammate.pending.session_id, developer_session.id)
            self.assertEqual(inspector.teammate.pending.turn_id, old_dev.turn_id)
            self.assertNotEqual(inspector.teammate.pending.id, old_dev.id)
            self.assertFalse(main.respond_to_teammate(old_dev, "One"))
            await self.choose_private(inspector, pilot, 1)
            await self.until(lambda: developer.status == "idle")
            self.assertEqual(sorted(assignments), ["Developer", "Reviewer"])
            self.assertEqual(len(answers), 1)
            self.assertEqual(answers[0][0], "Developer")
            self.assertIn("Two", answers[0][1])
            self.assertEqual(main.team_pending_requests(), (old_review.id,))
            self.assertEqual(len(main.team_snapshot()["members"]), 2)
            app.query_one(Workspace).activate("chat")
            await pilot.press("alt+q")
            await self.until(lambda: inspector.team_view._stop_confirmation is not None
                             and bool(inspector.team_view._stop_confirmation.query("#prompt-choice-0")))
            self.assertTrue(inspector.team_view.lead)
            await pilot.press("y")
            await self.until(lambda: not app.busy)
            self.assertEqual(reviewer_session.frontend.pending.id, old_review.id)
        self.assertIsNone(reviewer_session.frontend._answer)
        self.assertEqual(reviewer_session.runtime_state, "closed")
        self.assertFalse(main.respond_to_teammate(old_review, "One"))

    async def test_background_main_interaction_waits_for_owning_conversation(self):
        wake_started, ask_main, resumed, finish_main = (asyncio.Event() for _ in range(4))

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                return answer("", {"name": "ask_user", "id": "peer",
                                   "args": {"question": "PRIVATE QUESTION", "options": ["A", "B"]}})
            if "a" not in tools and prompts[-1].endswith("Recruit"):
                return answer("", recruit("Developer", "a"))
            if any("Wake the owning Lead" in text for text in prompts):
                if "background" not in tools:
                    wake_started.set()
                    await ask_main.wait()
                    return answer("", {"name": "ask_user", "id": "background",
                                       "args": {"question": "Owning Lead question", "options": ["A", "B"]}})
                resumed.set()
                await finish_main.wait()
                return answer("Owning Lead finished")
            return answer("Other chat")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 42)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            clock = ManualTimer()
            main._team.delivery._call_later = clock.call_later
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and len(main.team_pending_requests()) == 1)
            developer = main._team.local.registry.resolve("Developer")
            peer = main._team.local.session(developer)
            pending = peer.frontend.pending
            await pilot.click("#new-chat")
            await self.until(lambda: app.core_session is not main)
            other = app.core_session
            main._team.delivery.send(developer, developer.turn_id, "Lead", "Wake the owning Lead")
            clock.fire(5)
            await bounded(wake_started.wait())
            emitter = FrontendEmitter(app.application.frontend, session_id=main.id, turn_id=main.team_background_turn)
            emitter.tool_call_delta("ask_user", '{"question":"Owning Lead', call_id="background")
            await app._load_session(main.id)
            self.assertIs(app.core_session, main)
            self.assertTrue(app.busy)
            self.assertEqual(app._team_background_turn, main.team_background_turn)
            self.assertIn("Lead is working", renderable_plain(app.query_one(TeamActivity)))
            incoming = list(app.team_ui.lead.transcript._team_bubbles.values())[-1]
            self.assertEqual(incoming.border_title, "Developer")
            self.assertEqual(incoming.styles.border_top[1].hex, TEAM_PALETTE[developer.recruitment_index])
            self.assertEqual(renderable_plain(incoming), "Wake the owning Lead")
            draft_id = f"id:{main.team_background_turn}:background"
            draft = app.team_ui.lead.transcript._tool_blocks[draft_id]
            self.assertTrue(draft["draft"])
            self.assertTrue(app.query_one("#prompt", PromptBox).running)
            inspector = await self.open_member(app, pilot, developer.id)
            self.assertEqual(inspector.teammate.pending.id, pending.id)

            # Background inference and its later request cannot take over the other chat.
            await app._load_session(other.id)
            ask_main.set()
            await self.until(lambda: any(event.get("call_id") == "background" for event in main.record["events"]))
            self.assertFalse(app.busy)
            self.assertFalse(app.query_one("#prompt", PromptBox).disabled)
            self.assertFalse(app.query_one("#prompt-panel", PromptPanel).active)
            self.assertFalse(app.query_one("#chat-log", ChatLog).query(TeamNotice))
            self.assertFalse(app.core_session.respond_to_teammate(pending, "A"))
            self.assertEqual(peer.frontend.pending.id, pending.id)
            await self.submit(app, pilot, "Other user message")
            await self.until(lambda: not app.busy)
            self.assertNotIn("Owning Lead", repr(app.core_session.record["events"]))

            await app._load_session(main.id)
            main_panel = app.team_ui.lead.panel
            await self.until(lambda: main_panel.active and bool(main_panel.query("#prompt-choice-0")))
            await self.open_member(app, pilot, "Lead")
            self.assertEqual(renderable_plain(main_panel.query_one("#prompt-panel-message")), "Owning Lead question")
            self.assertFalse(app.team_ui.lead.transcript._tool_blocks[draft_id]["draft"])
            # Opening the Inspector changes the panel width and remounts its choices.
            await pilot.pause()
            await self.until(lambda: not main_panel._reflow_running and bool(main_panel.query("#prompt-choice-0")))
            await self.press_button(pilot, main_panel.query_one("#prompt-choice-0"))
            await bounded(resumed.wait())
            await app._load_session(other.id)
            finish_main.set()
            await self.until(lambda: main.runtime_state == "ready")
            self.assertFalse(app.busy)
            self.assertFalse(app.query_one("#prompt", PromptBox).disabled)
            self.assertNotIn("Owning Lead", repr(app.core_session.record["events"]))
            await app._load_session(main.id)
            self.assertFalse(app.busy)
            self.assertFalse(app.query_one("#prompt", PromptBox).running)
            self.assertEqual(peer.frontend.pending.id, pending.id)
            await self.submit(app, pilot, "/team")
            main_panel = app.query_one("#prompt-panel", PromptPanel)
            await self.until(lambda: main_panel.active and bool(main_panel.query("#prompt-choice-0")))
            await self.press_button(pilot, main_panel.query_one("#prompt-choice-0"))
            await self.until(lambda: not main.team_enabled and not app.team_ui.toggling)
            self.assertIsNone(peer.frontend._answer)
            self.assertEqual(peer.runtime_state, "closed")

    async def test_private_artifact_display_uses_the_owning_session(self):
        release_display = asyncio.Event()
        seeded_titles = {"Developer": "Private validation Plan", "Reviewer": "Private review Plan"}

        async def script(messages):
            prompt = inputs(messages)[0]
            if prompt.startswith("Your name is "):
                await release_display.wait()
                return answer("", {"name": "show_plan", "id": "show", "args": {}})
            if "hire-dev" not in results(messages):
                return answer("", recruit("Developer", "hire-dev"), recruit("Reviewer", "hire-reviewer"))
            return answer("Lead is ready.")

        app, main = await self.launch(script)
        async with app.run_test(size=(110, 34)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and len(main._team.local.recruited_members()) == 2)
            members = {member.name: member for member in main._team.local.recruited_members()}
            developer, reviewer = (main._team.local.session(members[name]) for name in ("Developer", "Reviewer"))
            for child, name in ((developer, "Developer"), (reviewer, "Reviewer")):
                replace_current_plan(child.record, plan_artifact(
                    plan_id="plan-1", title=seeded_titles[name], context_and_constraints="Scope",
                    key_changes=["Validate"], test_plan=["Try a boolean"], assumptions=["None"],
                    objective="Validate input", success_criteria="Reject boolean values.",
                ))
                child.store.save(child.record)
                names = self.model.tool_names[child.id]
                self.assertIn("show_plan", names)
                self.assertTrue(names.isdisjoint({"show_goal", "prepare_plan", "prepare_goal", "finalize_plan", "finalize_goal"}))

            inspector = await self.open_member(app, pilot, members["Developer"].id)
            release_display.set()
            for name, child in (("Developer", developer), ("Reviewer", reviewer)):
                if name == "Reviewer":
                    await self.open_member(app, pilot, members[name].id)
                await bounded(main._team.local._threads[members[name].thread_id].job)
                log = inspector.query_one(ChatLog)
                bubble, = log._plan_widgets.values()
                self.assertEqual(bubble.plan["title"], seeded_titles[name])
                self.assertFalse(bubble.active)
                self.assertFalse(bubble.query(Button))
                self.assertTrue(any(event.get("call_id") == "show" and event.get("output") == "Current Plan rendered."
                                    for event in child.record["events"]))
                self.assertIsNone(inspector.team_view.panel)

            self.assertEqual(main.team_pending_requests(), ())
            self.assertFalse(any(title in repr(main.record["events"]) for title in seeded_titles.values()))
            self.assertIsNone(main.record["current_plan"])
            self.assertIsNone(main.record["current_goal"])

    async def test_cold_teammate_checkpoint_restores_native_mcp_form(self):
        answers = []
        assignments = []

        @tool
        def request_form() -> str:
            """Request a native MCP form response."""
            value = interrupt({
                "type": "mcp_elicitation",
                "requests": [{
                    "key": "form", "mode": "form", "message": "PRIVATE MCP FORM",
                    "requested_schema": {
                        "type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"],
                    },
                }],
            })
            answers.append(value)
            return "Private tool result"

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                if "mcp" not in tools:
                    assignments.append(prompts[0])
                    return answer("", {"name": "request_form", "id": "mcp", "args": {}})
                return answer("PRIVATE CHECKPOINT RESULT")
            if "a" not in tools:
                return answer("", recruit("Developer", "a"))
            return answer("Lead finished.")

        app, main = await self.launch(script)
        async with app.run_test(size=(144, 45)) as pilot:
            runtime = app.application
            runtime.action_resources.tools.append(request_form)
            runtime.action_resources.metadata["tools"].append({"name": "request_form", "source": "project"})
            runtime.config["settings"] = set_tool_always_allow(runtime.config["settings"], "request_form", True)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and len(main.team_pending_requests()) == 1)
            member = main._team.local.registry.resolve("Developer")
            child = main._team.local.session(member)
            pending = child.frontend.pending
            self.assertIsInstance(pending.request, MCPElicitationRequest)
            self.assertEqual(len(assignments), 1)
            inspector = await self.open_member(app, pilot, member.id)
            await self.until(lambda: inspector.team_view.panel
                             and bool(inspector.team_view.panel.query("#prompt-mcp-accept")))
            old_worker = inspector.team_view.worker
            await main.close()
            self.assertIsNone(child.frontend._answer)
            await self.until(lambda: old_worker.is_finished)
            self.assertEqual(old_worker.state, WorkerState.CANCELLED)
            await app._load_session(main.id)
            reopened = app.core_session
            reopened._team.delivery._call_later = ManualTimer().call_later
            self.assertEqual(reopened.team_pending_requests(), ())
            await pilot.pause()
            historical = [renderable_plain(w) for w in app.query_one("#chat-log", ChatLog).query(TeamNotice)]
            self.assertEqual(historical.count("Developer's request was closed."), 1)
            self.assertNotIn("Developer requested your input.", historical)
            self.assertFalse(any("is waiting" in line for line in historical))
            inspector = await self.open_member(app, pilot, member.id)
            self.assertEqual(inspector.teammate.session_id, child.id)
            self.assertIsNone(inspector.teammate.pending)
            self.assertEqual(answers, [])
            await self.submit_inspector(inspector, pilot, "/continue")
            await self.until(lambda: inspector.teammate.pending is not None)
            self.assertIsInstance(inspector.teammate.pending.request, MCPElicitationRequest)
            await self.until(lambda: inspector.team_view.panel and bool(inspector.team_view.panel.query("#prompt-mcp-accept")))
            self.assertEqual(inspector.teammate.pending.turn_id, pending.turn_id)
            self.assertFalse(reopened.respond_to_teammate(pending, {}))
            panel = inspector.team_view.panel
            self.assertIn("PRIVATE MCP FORM", renderable_plain(panel.query_one("#prompt-panel-message")))
            self.assertTrue(inspector._prompt.disabled)
            await self.until(lambda: panel.query_one("#mcp-elicitation-form").query_one(Input).has_focus)
            panel.query_one("#mcp-elicitation-form").query_one(Input).value = "private value"
            await self.press_button(pilot, panel.query_one("#prompt-mcp-accept"))
            await self.until(lambda: inspector.teammate.status == "idle")
            self.assertEqual(answers, [
                {"responses": {"form": {"action": "accept", "content": {"label": "private value"}}}},
            ])
            self.assertEqual(len(assignments), 1)
            self.assertFalse(any("PRIVATE" in str(event) for event in reopened.record["events"]))

    async def test_inspector_continues_incomplete_checkpoint_without_replaying_tool(self):
        model_after_write = asyncio.Event()
        write_requests = []
        held = True

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                if "write" not in tools:
                    write_requests.append(prompts[0])
                    return answer("", {"name": "write_file", "id": "write",
                                       "args": {"file_path": "/effect.txt", "content": "private write"}})
                model_after_write.set()
                if held:
                    await asyncio.Future()
                return answer("PRIVATE CONTINUED RESPONSE")
            if "a" not in tools:
                return answer("", recruit("Developer", "a"))
            return answer("Lead finished.")

        app, main = await self.launch(script)
        async with app.run_test(size=(146, 43)) as pilot:
            runtime = app.application
            runtime.config["settings"] = set_tool_always_allow(runtime.config["settings"], "write_file", True)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await bounded(model_after_write.wait())
            await self.until(lambda: not app.busy)
            member = main._team.local.registry.resolve("Developer")
            turn_id = member.turn_id
            inspector = await self.open_member(app, pilot, member.id)
            log = inspector.query_one(ChatLog)
            self.assertTrue(any(block["name"] == "write_file" and block["terminal"]
                                for block in log._tool_blocks.values()))
            steer = inspector.query_one("#inspector-steer", PromptBox)
            await self.submit_inspector(inspector, pilot, "/continue")
            await self.submit_inspector(inspector, pilot, "/recover")
            self.assertEqual(len(log._steering_blocks), 0)
            steer.focus()
            steer.value = "Follow up during inference"
            await pilot.press("enter")
            await self.until(lambda: len(log._team_bubbles) == 1)
            self.assertEqual(inspector.teammate.turn_id, turn_id)
            await self.stop_teammate(inspector, pilot)
            await self.until(lambda: inspector.teammate.recovery == "incomplete")
            warning = inspector.team_view._recovery_warning
            self.assertTrue(warning.has_class("warning"))
            self.assertIn("Interrupted execution", renderable_plain(warning))
            self.assertNotIn("Interrupted tool execution", renderable_plain(warning))
            self.assertFalse(list(inspector.query("#teammate-inspector-header Button")))
            inspector.refresh_teammate()
            self.assertIs(inspector.team_view._recovery_warning, warning)
            await self.submit_inspector(inspector, pilot, "This must never be steered")
            self.assertNotIn("This must never be steered", repr(main._team.local.session(member).record["events"]))
            self.assertEqual(main.runtime_state, "ready")
            self.assertEqual(inspector.teammate.status, "stopped")
            self.assertNotIn("PRIVATE STEERING", repr(main.record["events"]))
            effect = runtime.workspace / "effect.txt"
            self.assertEqual(effect.read_text(), "private write")
            effect.write_text("changed by the user")
            held = False
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: inspector.teammate is None)
            await self.open_member(app, pilot, member.id)
            self.assertEqual(inspector.teammate.status, "stopped")
            warnings = [widget for widget in log.query(".message.warning")
                        if renderable_plain(widget).startswith("Interrupted execution")]
            self.assertEqual(warnings, [inspector.team_view._recovery_warning])
            await self.submit_inspector(inspector, pilot, "/continue")
            await self.until(lambda: inspector.teammate.status == "idle")
            self.assertEqual(effect.read_text(), "changed by the user")
            self.assertEqual(len(write_requests), 1)
            self.assertEqual(inspector.teammate.turn_id, turn_id)

    async def test_docked_inspector_warns_about_an_interrupted_tool(self):
        started = asyncio.Event()

        @tool
        async def slow_team_tool() -> str:
            """Wait until the fixture is cancelled."""
            started.set()
            await asyncio.Future()
            return "Finished"

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Developer"):
                return answer("", {"name": slow_team_tool.name, "id": "slow", "args": {}})
            return answer("Lead finished") if "hire" in results(messages) else answer("", recruit("Developer", "hire"))

        app, owner = await self.launch(script)
        application = app.prebuilt["application"]
        application.action_resources.tools.append(slow_team_tool)
        application.action_resources.metadata["tools"].append({"name": slow_team_tool.name, "source": "project"})
        application.config["settings"] = set_tool_always_allow(application.config["settings"], slow_team_tool.name, True)
        async with app.run_test(size=(151, 43)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: owner.team_enabled)
            owner._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await bounded(started.wait())
            await self.until(lambda: not app.busy)
            member = owner._team.local.registry.resolve("Developer")
            inspector = await self.open_member(app, pilot, member.id)
            await app.query_one(Workspace).move("inspector", "right")
            await pilot.pause()
            await self.stop_teammate(inspector, pilot)
            await self.until(lambda: inspector.teammate.recovery == "incomplete")
            self.assertTrue(inspector.teammate.interrupted_tool)
            self.assertEqual(renderable_plain(inspector.team_view._recovery_warning), interrupted_tool_warning())
            self.assertEqual(owner.runtime_state, "ready")
            await self.submit_inspector(inspector, pilot, "/recover")
            await self.until(lambda: inspector.teammate.recovery == "none" and inspector.team_view._recovery_command is None)

    async def test_inspector_recovers_only_the_selected_teammate_and_keeps_queued_mail(self):
        model_inputs = []
        started, finish = asyncio.Event(), asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            model_inputs.append(prompts)
            if prompts[0].startswith("Your name is "):
                if "Next assignment" in prompts[-1]:
                    started.set()
                    await finish.wait()
                    return answer("PRIVATE FRESH ASSIGNMENT")
                return answer("", {"name": "ask_user", "id": "q",
                                   "args": {"question": "PRIVATE QUESTION", "options": ["One", "Two"]}})
            if "a" not in results(messages):
                return answer("", recruit("Developer", "a"), recruit("Reviewer", "b"))
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(148, 44)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Recruit")
            await self.until(lambda: not app.busy and len(main.team_pending_requests()) == 2)
            developer, reviewer = (main._team.local.registry.resolve(name) for name in ("Developer", "Reviewer"))
            child = main._team.local.session(developer)
            other = main._team.local.session(reviewer)
            child_request, other_request = child.frontend.pending, other.frontend.pending
            cfg = {"configurable": {"thread_id": main.id}}
            main_checkpoint = (await main.agent.aget_state(cfg)).config
            self.assertFalse(await main.abandon_teammate(developer.id, run_id=developer.run_id))
            await self.submit(app, pilot, "@Developer Queued before recovery")
            await self.until(lambda: len(main.team_snapshot()["board"]) == 2)
            board = main.team_snapshot()["board"]
            inspector = await self.open_member(app, pilot, developer.id)
            await self.stop_teammate(inspector, pilot)
            await self.until(lambda: inspector.teammate.recovery == "interaction")
            self.assertIsNone(child.frontend.pending)
            self.assertIsNone(inspector.team_view.panel)
            self.assertFalse(main.respond_to_teammate(child_request, "One"))
            steering = append_event(child.record, {
                "type": "steering", "text": "PRIVATE UNCONFIRMED STEERING", "status": "unconfirmed",
                "message_id": "unconfirmed-steer", "metadata": {"thread_id": child.id},
            })
            child.store.save(child.record)
            run_id = developer.run_id
            before_count = len(model_inputs)
            with patch.object(main._team.local, "_save", side_effect=OSError("fixture team save failed")):
                with self.assertRaisesRegex(OSError, "fixture team save failed"):
                    await main.abandon_teammate(developer.id, run_id=run_id)
            self.assertEqual(developer.status, "stopped")
            self.assertEqual(child.pending_recovery, "abandon")
            inspector.refresh_teammate()
            await self.until(lambda: inspector.teammate.recovery == "abandon")
            self.assertEqual(inspector.focus_target.placeholder, "Enter /recover")
            self.assertNotIn("/continue", renderable_plain(inspector.team_view._recovery_warning))
            with patch.object(main, "recover_teammate", wraps=main.recover_teammate) as recover:
                await self.submit_inspector(inspector, pilot, "/continue")
                await pilot.pause()
                recover.assert_not_called()
            await self.submit_inspector(inspector, pilot, "/recover")
            await self.until(lambda: developer.status == "idle" and inspector.teammate.recovery == "none")
            self.assertEqual(len(model_inputs), before_count)
            self.assertEqual(main.team_snapshot()["board"], board)
            self.assertEqual(developer.run_id, run_id)
            self.assertEqual(main._team.local._threads[developer.thread_id].runs[run_id], "interrupted")
            self.assertEqual(other.frontend.pending.id, other_request.id)
            self.assertIsNone(inspector.team_view._recovery_warning)
            self.assertEqual((await main.agent.aget_state(cfg)).config, main_checkpoint)
            self.assertFalse(main.store.path(child.id).exists())
            saved = child.store.read(child.store.path(child.id))
            confirmation = "✓ Recovered · Ready for a new message"
            self.assertEqual(sum(e["type"] == "info" and e["text"] == confirmation for e in saved["events"]), 1)
            self.assertEqual(sum(renderable_plain(w) == confirmation for w in inspector.transcript.query(".info")), 1)
            for _ in range(2):
                await self.submit_inspector(inspector, pilot, "/recover")
                await pilot.pause()
            self.assertEqual(len(inspector.transcript.query(".recovery-hint")), 1)
            await self.open_member(app, pilot, reviewer.id)
            await self.open_member(app, pilot, developer.id)
            self.assertEqual(sum(renderable_plain(w) == confirmation for w in inspector.transcript.query(".info")), 1)
            settled = next(event for event in saved["events"] if event["id"] == steering["id"])
            self.assertEqual((settled["status"], settled["text"]), ("undelivered", steering["text"]))
            notices = [event for event in main.record["events"]
                       if event.get("metadata", {}).get("request_id") == child_request.id]
            self.assertEqual([notice["text"] for notice in notices], ["Developer's request was closed."])
            self.assertNotIn("PRIVATE QUESTION", repr(main.record["events"]))
            child_checkpoint = await child.agent.aget_state({"configurable": {"thread_id": child.id}})
            self.assertFalse(child_checkpoint.next or child_checkpoint.interrupts)
            self.assertEqual(results(child_checkpoint.values["messages"])["q"].status, "error")

            await self.submit(app, pilot, "@Developer Next assignment")
            await bounded(started.wait())
            activity = app.query_one(TeamActivity)
            try:
                self.assertIn("Developer", activity.running)
            finally:
                finish.set()
            await self.until(lambda: developer.run_id != run_id and developer.status == "idle")
            self.assertTrue(any("Queued before recovery" in prompt for prompt in model_inputs[-1]))
            self.assertIs(main._team.local.session(developer), child)
            self.assertEqual(other.frontend.pending.id, other_request.id)

    async def test_main_recover_command_abandons_provider_error_and_restores_input(self):
        calls = []

        async def script(messages):
            calls.append(inputs(messages)[-1])
            if calls[-1] == "Provider failure":
                raise RuntimeError("fixture provider error")
            return answer("FRESH_MAIN_RESULT")

        app, main = await self.launch(script)
        async with app.run_test(size=(135, 42)) as pilot:
            await self.submit(app, pilot, "Provider failure")
            await self.until(lambda: not app.busy and main.pending_recovery == "incomplete")
            log = app.query_one(ChatLog)
            await self.submit(app, pilot, "Rejected instruction")
            await self.until(lambda: not app.busy and any(
                child.border_title == "error" and interrupted_tool_warning() in renderable_plain(child)
                for child in log.children
            ))
            self.assertEqual(calls, ["Provider failure"])
            output = "\n".join(renderable_plain(child) for child in log.children)
            warning = [child for child in log.children if child.border_title == "warning"]
            self.assertEqual(sum(interrupted_tool_warning() in renderable_plain(child) for child in warning), 1)
            await self.submit(app, pilot, "/recover")
            await self.until(lambda: not app.busy and main.pending_recovery == "none")
            output = "\n".join(renderable_plain(child) for child in log.children)
            self.assertIn("Unfinished execution abandoned", output)
            self.assertEqual(calls, ["Provider failure"])
            self.assertFalse(app.query_one("#prompt", PromptBox).disabled)
            await self.submit(app, pilot, "New instructions")
            await self.until(lambda: not app.busy and calls[-1] == "New instructions")
            self.assertTrue(any(event.get("text") == "FRESH_MAIN_RESULT" for event in main.record["events"]))

    async def test_drawer_and_disband_confirmation_preserve_main(self):
        working, hold, main_working, release_main = (asyncio.Event() for _ in range(4))
        calls = []

        async def script(messages):
            prompts = inputs(messages)
            calls.append(prompts[-1])
            if prompts[0].startswith("Your name is Developer"):
                working.set()
                await hold.wait()
                return answer("PRIVATE DEVELOPER FINAL")
            if prompts[-1].endswith("Recruit while I continue") and "hire" not in results(messages):
                return answer("", recruit("Developer", "hire"))
            if prompts[-1].endswith("Hold Lead"):
                main_working.set()
                await release_main.wait()
            return answer("Lead is available")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "My existing conversation")
            await self.until(lambda: not app.busy and len(calls) == 1)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled and app.sidebar_kind == "team")
            self.assertEqual(calls, ["My existing conversation"])
            self.assertEqual(set(self.labels(app)), {"Lead"})
            chat = app.query_one(ChatLog)
            self.assertTrue(any(renderable_plain(w) == "My existing conversation" for w in chat.query(".user")))
            self.assertLess(app.query_one(TeamRoster).region.x, chat.region.x)
            await pilot.click("#rail-team")
            self.assertTrue(app.history_collapsed)
            self.assertTrue(main.team_enabled)
            await pilot.click("#rail-files")
            self.assertEqual(app.query_one("#sidebar-content", ContentSwitcher).current, "files-panel")
            await pilot.click("#rail-chat")
            self.assertEqual(app.query_one("#sidebar-content", ContentSwitcher).current, "history-panel")
            await pilot.click("#rail-team")

            await self.submit(app, pilot, "Recruit while I continue")
            await asyncio.wait_for(working.wait(), 15)
            await self.until(lambda: not app.busy)
            member, = main.team_snapshot()["members"]
            teammate_session = main._team.local.session(main._team.local.registry.by_id(member["id"]))
            await self.until(lambda: self.labels(app).get(member["id"]) == "Developer\nRunning\nReady")
            activity = app.query_one(TeamActivity)
            self.assertTrue(activity.display)
            self.assertIn("Developer is running", renderable_plain(activity))
            self.assertLess(activity.region.y, app.query_one("#prompt").region.y)
            inspector = await self.open_member(app, pilot, member["id"])
            emitter = FrontendEmitter(teammate_session.frontend, session_id=teammate_session.id,
                                      turn_id=teammate_session.mode["turn_id"])
            emitter.compaction_started()
            self.assertIn("Developer is compacting context", renderable_plain(activity))
            block = inspector.transcript._compaction_block
            first = renderable_plain(block)
            self.assertIn("compacting context...", first)
            await wait_until(lambda: renderable_plain(block) != first)
            emitter.compaction_finished()
            self.assertEqual(renderable_plain(block), "context compacted")
            inspector.post_message(Inspector.Closed())
            await self.until(lambda: inspector.teammate is None)
            self.assertIn("Developer is running", renderable_plain(activity))
            app.compaction_started()
            self.assertIn("Lead is compacting context", renderable_plain(activity))
            app.compaction_finished(success=False, resume_waiting=False)
            self.assertIn("Developer is running", renderable_plain(activity))
            first_frame = activity._frame
            await self.until(lambda: activity._frame != first_frame)

            await self.submit(app, pilot, "/team")
            panel = app.query_one(PromptPanel)
            await self.until(lambda: panel.active)
            await pilot.press("c")
            await self.until(lambda: not panel.active)
            self.assertEqual(main.team_snapshot()["members"][0]["id"], member["id"])
            self.assertEqual(main.team_snapshot()["members"][0]["status"], "running")

            await self.submit(app, pilot, "Hold Lead")
            await asyncio.wait_for(main_working.wait(), 15)
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "/team")
                await self.until(lambda: notify.called)
                self.assertIn("Lead must be idle", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)
                self.assertEqual(main.runtime_state, "running")
            release_main.set()
            await self.until(lambda: not app.busy)

            recovery = {"incomplete": True, "agent": main.agent}
            with patch.object(main, "recovery", recovery), patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "/team")
                await self.until(lambda: notify.called)
                self.assertIn("pending checkpoint", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)

            await self.submit(app, pilot, "/team")
            await self.until(lambda: panel.active)
            # The backend must recheck even when the dialog was opened from idle.
            with patch.object(main, "recovery", recovery), patch.object(app, "notify", wraps=app.notify) as notify:
                await pilot.press("d")
                await self.until(lambda: notify.called)
                self.assertIn("pending checkpoint", notify.call_args.args[0])
                self.assertTrue(main.team_enabled)

            await self.submit(app, pilot, "/team")
            await self.until(lambda: panel.active)
            await pilot.press("d")
            await self.until(lambda: not main.team_enabled and app.history_collapsed)
            self.assertFalse(hold.is_set())
            self.assertFalse(activity.display)
            self.assertEqual(teammate_session.runtime_state, "closed")
            self.assertEqual(main.team_snapshot()["members"], ())

    async def test_public_board_multi_delivery_and_reopen(self):
        model_calls = []
        announced = asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            thread = get_config()["configurable"]["thread_id"]
            model_calls.append((thread, [msg for msg in messages if isinstance(msg, HumanMessage)]))
            seen = results(messages)
            if prompts[0].startswith("Your name is Developer"):
                if "peer" not in seen:
                    await announced.wait()
                    return answer("", send("Reviewer", "@Lead is incidental; @reviewer, see the code.", "peer"))
                return answer("WAITING")
            if prompts[0].startswith("Your name is Reviewer"):
                return answer("WAITING")
            if prompts[-1].endswith("Recruit and announce") and "hire-a" not in seen:
                return answer("", recruit("Reviewer", "hire-b"), recruit("Developer", "hire-a"))
            if prompts[-1].endswith("Recruit and announce"):
                return answer("@everyonex An announcement @Developer")
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        application = app.prebuilt["application"]
        async with app.run_test(size=(132, 38)) as pilot:
            await self.submit(app, pilot, "Ordinary NO_UPDATE")
            await self.until(lambda: not app.busy and len(model_calls) == 1)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            clock = ManualTimer()
            main._team.delivery._call_later = clock.call_later
            await self.submit(app, pilot, "Recruit and announce")
            await self.until(lambda: not app.busy and len(main.team_snapshot()["members"]) == 2)
            announced.set()
            await self.until(lambda: all(member["status"] == "idle" for member in main.team_snapshot()["members"]))
            board = main.team_snapshot()["board"]
            member_by_name = {m["name"]: m for m in main.team_snapshot()["members"]}
            reviewer = member_by_name["Reviewer"]
            developer = member_by_name["Developer"]
            self.assertEqual(len(board), 3)
            self.assertEqual(board[1]["state"], "board-only")
            self.assertEqual(board[2]["recipient"], "Reviewer")
            self.assertEqual(board[2]["content"], "@Lead is incidental; @reviewer, see the code.")
            self.assertEqual([renderable_plain(b.query_one(".team-board-title")) for b in self.bubbles(app)[1:]],
                             ["Lead", "Developer"])
            initial, announcement, report = self.bubbles(app)
            self.assertEqual(renderable_plain(initial), "Recruit and announce")
            self.assertIsNone(announcement.tooltip)
            self.assertEqual(board[2]["state"], "presented")
            self.assertIsNone(report.tooltip)
            developer_color = TEAM_PALETTE[developer["recruitment_index"]]
            for bubble, color in ((announcement, "#5BB8B1"), (report, developer_color)):
                self.assertEqual({(style, edge.hex) for style, edge in bubble.styles.border}, {("solid", color)})
                self.assertEqual(bubble.query_one(".team-board-title").content.style, f"bold {color}")
                self.assertEqual(bubble.query_one(".team-board-timestamp").content.style, color)
            self.assertEqual([(report.text[span.start:span.end], span.style) for span in report.renderable.spans],
                             [("@Lead", "#6CB6FF"), ("@reviewer", "#6CB6FF")])
            report.toggle_display()
            await self.until(lambda: bool(report.query_one("MarkdownParagraph").content.spans))
            paragraph = report.query_one("MarkdownParagraph")
            self.assertEqual([(paragraph.content.plain[span.start:span.end], str(span.style))
                              for span in paragraph.content.spans],
                             [("@Lead", "#6CB6FF"), ("@reviewer", "#6CB6FF")])
            report.toggle_display()
            prefix = "Progress — " if board[1].get("progress") else ""
            self.assertEqual([renderable_plain(b) for b in self.bubbles(app)[1:]],
                             [prefix + "@everyonex An announcement @Developer", board[2]["content"]])
            self.assertFalse(any("An announcement" in message.content
                                 for thread, messages in model_calls if thread != main.id for message in messages))
            checkpoint = await state(main)
            self.assertTrue(any(message.content == board[1]["content"] for message in checkpoint["messages"]))

            before = len(board)
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "@Reviewer @Missing reject all")
                await self.until(lambda: notify.called)
                self.assertIn("Unknown team recipient", notify.call_args.args[0])
            with patch.object(app, "notify", wraps=app.notify) as notify:
                await self.submit(app, pilot, "@Reviewer @Developer")
                await self.until(lambda: notify.called)
                self.assertIn("Add a message", notify.call_args.args[0])
            self.assertEqual(len(main.team_snapshot()["board"]), before)

            main_calls = sum(thread == main.id for thread, _ in model_calls)
            single = "  @dEvElOpEr @developer update me at dev@example.com about @Reviewer"
            await self.submit(app, pilot, single)
            await self.until(lambda: len(main.team_snapshot()["board"]) == before + 1)
            await self.until(lambda: main.team_snapshot()["board"][-1]["deliveries"][developer["id"]]["state"] == "presented")
            self.assertEqual(sum(thread == main.id for thread, _ in model_calls), main_calls)
            self.assertEqual(main.team_snapshot()["board"][-1]["content"], single)
            self.assertEqual(set(main.team_snapshot()["board"][-1]["deliveries"]), {developer["id"]})

            await self.submit(app, pilot, "@Developer @Reviewer compare notes")
            await self.until(lambda: len(self.bubbles(app)) == 5)
            await self.submit(app, pilot, "@lEaD @Reviewer check all requirements")
            await self.until(lambda: len(self.bubbles(app)) == 6 and not app.busy)
            await self.submit(app, pilot, "@everyone final instruction")
            await self.until(lambda: len(self.bubbles(app)) == 7 and not app.busy)
            await self.until(lambda: all(state["state"] == "presented" for entry in main.team_snapshot()["board"][3:]
                                         for state in entry["deliveries"].values()))
            self.assertFalse(any(timer.when() == 5 and not timer.cancelled() for timer in clock.calls))
            expected = [{developer["id"]}, {developer["id"], reviewer["id"]},
                        {"Lead", reviewer["id"]}, {"Lead", developer["id"], reviewer["id"]}]
            board = main.team_snapshot()["board"]
            self.assertEqual([set(entry["deliveries"]) for entry in board[3:]], expected)
            human_mail = [msg for _, messages in model_calls for msg in messages
                          if msg.additional_kwargs.get("mira_team_sender") == "human"]
            self.assertTrue(any(msg.content.endswith("update me at dev@example.com about @Reviewer") for msg in human_mail))
            self.assertFalse(any("@everyone final instruction" in msg.content for msg in human_mail))

            chat_text = [renderable_plain(w) for w in app.query_one(ChatLog).query(".assistant")]
            self.assertEqual(chat_text.count("NO_UPDATE"), 1)
            self.assertNotIn("WAITING", chat_text)
            self.assertFalse(any("PRIVATE" in text for text in chat_text))

            last = board[-1]
            app.application.frontend.emit(RuntimeEvent(kind="team_view", state="published", session_id=main.id,
                                                        detail={"sequence": last["sequence"], "message_id": last["id"]}))
            self.assertEqual(len(self.bubbles(app)), 7)
            await self.until(lambda: all(member["status"] == "idle" for member in main.team_snapshot()["members"]))
            self.assertFalse(app.query_one(TeamActivity).display)
            calls_before_switch = len(model_calls)
            await pilot.click("#new-chat")
            await self.until(lambda: app.core_session is not main)
            self.assertEqual(set(self.labels(app)), {"disabled"})
            await self.until(lambda: not self.bubbles(app))
            delivery = main._team.delivery
            announcement, = delivery.mail.return_final(None, "background", "Background announcement")
            delivery.deliver(announcement)
            await pilot.pause()
            self.assertEqual(self.bubbles(app), [])
            self.assertNotIn(developer["session_id"], [row["id"] for row in application.list_sessions()])

            # Reopen a mixed board with old entries that have no transcript reference.
            team_path = main._team.delivery.path
            await main.close()
            saved = json.loads(team_path.read_text(encoding="utf-8"))
            legacy_ids = set()
            for entry in saved["mail"]["board"][1:3]:
                entry.pop("human_body")
                entry.pop("deliveries")
                legacy_ids.add(entry["id"])
            team_path.write_text(json.dumps(saved), encoding="utf-8")
            main.record["events"] = [event for event in main.record["events"] if event.get("message_id") not in legacy_ids]
            main.store.save(main.record)
            reopened = await application.open_session(main.id)
            app._activate_core_session(reopened)
            await pilot.pause()
            self.assertEqual(set(self.labels(app)), {"Lead", developer["id"], reviewer["id"]})
            self.assertEqual([b.team_message_id for b in self.bubbles(app)],
                             [entry["id"] for entry in reopened.team_snapshot()["board"]])
            self.assertEqual(self.bubbles(app)[2].query_one(".team-board-timestamp").content.style, developer_color)
            inspector = await self.open_member(app, pilot, reviewer["id"])
            incoming = inspector.transcript._team_bubbles
            self.assertEqual(incoming[board[2]["id"]].border_title, "Developer")
            self.assertEqual(list(incoming), [item["id"] for item in (board[2], *board[4:])])
            self.assertEqual(inspector.transcript.query_one(".user").border_title, "Lead · Assignment")
            prompts = [renderable_plain(widget) for widget in app.query_one(ChatLog).query(".user")]
            self.assertEqual(prompts.count("Ordinary NO_UPDATE"), 1)
            self.assertEqual(prompts.count(single), 1)
            self.assertEqual(len(model_calls), calls_before_switch)
            self.assertFalse(reopened.team_disband_needs_confirmation())
            await self.submit(app, pilot, "/team")
            await self.until(lambda: not reopened.team_enabled)
            self.assertFalse(app.query_one(PromptPanel).active)
            self.assertEqual(len(self.bubbles(app)), 8)
            await self.submit(app, pilot, "Continue alone")
            await self.until(lambda: not app.busy and len(model_calls) == calls_before_switch + 1)
            self.assertEqual(model_calls[-1][0], reopened.id)
            self.assertEqual(sum(renderable_plain(widget) == "NO_UPDATE"
                                 for widget in app.query_one(ChatLog).query(".assistant")), 2)
            await self.submit(app, pilot, "/team")
            await self.until(lambda: reopened.team_enabled)
            self.assertEqual(set(self.labels(app)), {"Lead"})
            self.assertEqual(len(self.bubbles(app)), 8)
            self.assertTrue(all(entry["historical"] for entry in reopened.team_snapshot()["board"]))
            saved = json.loads(reopened._team.delivery.path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["mail"]["board"]), 8)
            human_refs = [event for event in reopened.record["events"]
                          if event["type"] == "team_message" and event["message_id"] in {entry["id"] for entry in board[3:]}]
            self.assertEqual(len(human_refs), 4)
            self.assertTrue(all("text" not in event for event in human_refs))

    async def test_addressed_steering_uses_existing_invocations_and_independent_receipts(self):
        started = {name: asyncio.Event() for name in ("Lead", "Developer", "Reviewer")}
        release = {name: asyncio.Event() for name in started}

        async def script(messages):
            prompts = inputs(messages)
            name = (prompts[0].splitlines()[0][len("Your name is "):-1]
                    if prompts[0].startswith("Your name is ") else "Lead")
            tool_results = results(messages)
            if name == "Lead" and prompts[-1].endswith("Concurrent work") and "hire-d" not in tool_results:
                return answer("", recruit("Developer", "hire-d"), recruit("Reviewer", "hire-r"))
            if "read" not in tool_results:
                started[name].set()
                await release[name].wait()
                return answer("", {"name": "ls", "id": "read", "args": {"path": "/"}})
            return answer(f"Final from {name}")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            await self.submit(app, pilot, "Concurrent work")
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), 20)
            members = {item["name"]: item for item in main.team_snapshot()["members"]}
            developer = members["Developer"]["id"]
            turn_id = main.mode["turn_id"]
            activity = app.query_one(TeamActivity)
            await self.until(lambda: set(activity.running) == {"Lead", "Developer", "Reviewer"})
            self.assertIn("are working", renderable_plain(activity))
            await self.submit(app, pilot, "@Lead @Developer Use the same working context")
            await self.until(lambda: len(main.team_snapshot()["board"]) == 2)
            self.assertEqual(len(self.bubbles(app)), 2)
            mail = main._team.delivery.mail.board[1]
            self.assertEqual({key: delivery.state for key, delivery in mail.deliveries.items()},
                             {"Lead": "accepted", developer: "accepted"})
            self.assertEqual(mail.deliveries["Lead"].invocation, turn_id)
            release["Developer"].set()
            await self.until(lambda: mail.deliveries[developer].state == "presented")
            self.assertEqual(mail.deliveries["Lead"].state, "accepted")
            self.assertIsNone(self.bubbles(app)[1].tooltip)
            release["Lead"].set()
            release["Reviewer"].set()
            await self.until(lambda: not app.busy and not activity.display)
            self.assertEqual(mail.deliveries["Lead"].state, "presented")
            self.assertEqual(main.mode["turn_id"], turn_id)
            checkpoint = (await state(main))["messages"]
            self.assertTrue(any(message.content.endswith("Concurrent work") for message in checkpoint))
            self.assertTrue(any(message.content.endswith("Use the same working context") for message in checkpoint
                                if isinstance(message, HumanMessage)))

    async def test_waiting_and_failed_members_leave_activity_without_public_details(self):
        async def script(messages):
            prompt = inputs(messages)[0]
            if prompt.startswith("Your name is Developer"):
                return answer("", {"name": "ask_user", "id": "ask",
                                   "args": {"question": "PRIVATE QUESTION", "options": ["One", "Two"]}})
            if prompt.startswith("Your name is Reviewer"):
                raise RuntimeError("PRIVATE PROVIDER ERROR")
            if "hire-a" not in results(messages):
                return answer("", recruit("Developer", "hire-a"), recruit("Reviewer", "hire-b"))
            return answer("NO_UPDATE")

        app, main = await self.launch(script)
        async with app.run_test(size=(132, 37)) as pilot:
            await self.submit(app, pilot, "/team")
            await self.until(lambda: main.team_enabled)
            main._team.delivery._call_later = ManualTimer().call_later
            await self.submit(app, pilot, "Start work with two teammates")
            await self.until(lambda: not app.busy and "Developer\nWaiting for input\nReady" in self.labels(app).values()
                             and "Reviewer\nError\nRecovery pending" in self.labels(app).values())
            self.assertFalse(app.query_one(TeamActivity).display)
            self.assertFalse(app.query_one(PromptPanel).active)
            transcript = [renderable_plain(widget) for widget in app.query_one(ChatLog).query(".message")]
            self.assertFalse(any("PRIVATE" in text for text in transcript))
            await self.submit(app, pilot, "@Developer Follow up after the question")
            await self.until(lambda: "Developer 1 unread\nWaiting for input\nReady" in self.labels(app).values())
            entry = main.team_snapshot()["board"][-1]
            delivery, = entry["deliveries"].values()
            self.assertEqual(delivery["state"], "pending")
