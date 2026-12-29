"""Steering through the production graph, persistence, and mounted transcript."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from textual.color import Color
from textual.widgets import Button, Static

from agent.execution.steering import STEERING_NOTICE
from agent.factory import build_agent
from agent.resources.builder import build_resources
from config.settings import normalize_settings
from session.checkpoint import make_checkpointer
from session.store import SessionStore
from tests.test_steering import GatedModel
from tests.test_textual_app import make_app, managed_model_config, renderable_plain, wait_until
from ui.textual.widgets import ChatLog, Inspector, PromptBox, PromptPanel
from ui.textual.widgets.activity import ActivityDetail, ActivityTurn
from ui.textual.widgets.workspace import Workspace


EVAL_BATCH = """const names = await Promise.all([
    task({description: 'Work on A', subagentType: 'general-purpose'}),
    task({description: 'Work on B', subagentType: 'general-purpose'})
]);
console.log(names.join('\\n'));
"""


def steering_test_app(workspace, model, lookup=None):
    """Use the normal agent factory with one gated external tool and a real session store."""
    settings = normalize_settings({
        "models": {"main": "test"},
        "system": {"dynamic_subagents": {"enabled": True, "response_schema": False}},
        "hitl": {"tools": {
            name: {"always_allow": True} for name in ("eval", "task", "lookup")
        }},
    })
    config = {**managed_model_config(), "settings": settings, "session_dir": str(workspace / "sessions")}
    resources = build_resources(workspace, settings=settings, config=config)
    if lookup is not None:
        resources.tools.append(lookup)
        resources.metadata["tools"].append({"name": "lookup", "source": "project"})
    with patch("agent.factory.get_llm", return_value=model):
        graph = build_agent(config, workspace, make_checkpointer(), resources=resources)
    store = SessionStore(Path(config["session_dir"]))
    return make_app(
        workspace=workspace, session=store.new(workspace=workspace, session_id="steering-test"),
        agent=graph, plan_agent=graph, config=config, store=store,
    )


def transcript_segments(log):
    """Read the mounted Activity source membership without expanding its panes."""
    return [
        (
            [item.category for item in segment.items if isinstance(item, ActivityDetail)],
            [item.text for item in segment.items if item.has_class("assistant")],
        )
        for segment in log.query(ActivityTurn)
    ]


class LiveSteeringIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_main_steering_during_workspace_tool(self):
        await self.exercise_tool_steering("lookup")

    async def test_main_and_one_child_steering_during_parallel_eval(self):
        await self.exercise_tool_steering("eval")

    async def test_main_steering_then_approve_tool(self):
        await self.exercise_approval_steering("approve")

    async def test_main_steering_then_reject_tool(self):
        await self.exercise_approval_steering("reject")

    async def test_main_steering_then_cancel_pending_approval(self):
        await self.exercise_approval_steering("cancel")

    async def test_inspector_withdrawal_during_a_tool_stays_in_its_execution(self):
        running, release, child_dispatched, finish = (asyncio.Event() for _ in range(4))
        active, requests = set(), {}

        @tool
        async def lookup(label: str) -> str:
            """Wait for both child lookups to start, then return the assigned label."""
            active.add(label)
            if len(active) == 2:
                running.set()
            await release.wait()
            return label

        class Model(GatedModel):
            async def _agenerate(self, messages, *args, **kwargs):
                task = next(message.content for message in messages if isinstance(message, HumanMessage))
                requests.setdefault(task, []).append(list(messages))
                if len(requests[task]) == 1:
                    name, args = ("eval", {"code": EVAL_BATCH}) if task == "Begin" else ("lookup", {"label": task})
                    answer = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": task}])
                else:
                    if task == "Work on B":
                        child_dispatched.set()
                        await finish.wait()
                    answer = AIMessage(content=f"{task} complete.")
                return ChatResult(generations=[ChatGeneration(message=answer)])

        with tempfile.TemporaryDirectory() as directory:
            app = steering_test_app(Path(directory), Model(responses=[]), lookup)
            async with app.run_test(size=(115, 40)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                prompt.value = "Begin"
                await pilot.press("enter")
                try:
                    await asyncio.wait_for(running.wait(), timeout=8)
                    session = app.core_session
                    await wait_until(lambda: sum(
                        session.can_steer(row["inspection_id"]) for row in session.inspections()
                    ) == 2, timeout=8)
                    targets = {row["task"]: row["inspection_id"] for row in session.inspections()}
                    a, b = targets["Work on A"], targets["Work on B"]
                    inspector = app.query_one(Inspector)
                    log = inspector.query_one(ChatLog)
                    self.assertTrue(inspector.open(a))
                    await app.query_one(Workspace).open_inspector()
                    withdrawn = session.steer("Withdraw A", inspection_id=a)
                    kept = session.steer("Keep B", inspection_id=b)
                    parent = session.steer("Keep parent")
                    self.assertFalse(session.cancel_steering(withdrawn, inspection_id=b))
                    self.assertFalse(session.cancel_steering(withdrawn))
                    self.assertFalse(session.cancel_steering(parent, inspection_id=a))

                    await pilot.pause()
                    a_bubble = log.query_one(".steering", Static)
                    a_button = a_bubble.query_one(".steering-cancel", Button)
                    self.assertTrue(a_button.display)
                    self.assertTrue(await pilot.click(a_button))
                    self.assertIs(log.query_one(".steering"), a_bubble)
                    self.assertEqual(str(a_bubble.border_title), "steer \u00b7 cancelled")
                    self.assertEqual(renderable_plain(a_bubble), "Withdraw A")
                    self.assertFalse(a_button.display)
                    self.assertTrue(app.busy)

                    self.assertTrue(inspector.open(b))
                    await pilot.pause()
                    b_bubble = log.query_one(".steering", Static)
                    chat = app.query_one("#chat-log", ChatLog)
                    parent_bubble = chat.query_one(".steering", Static)
                    bubbles = {b: b_bubble, "": parent_bubble}
                    seen_handoffs = {}
                    handoff = app.steering_handoff

                    def observe(event):
                        bubble = bubbles[event.detail["inspection_id"]]
                        button = bubble.query_one(".steering-cancel", Button)
                        before = str(bubble.border_title), button.display
                        handoff(event)
                        seen_handoffs[event.detail["message_ids"]] = (before, button.display)

                    with patch.object(app, "steering_handoff", side_effect=observe):
                        release.set()
                        await asyncio.wait_for(child_dispatched.wait(), timeout=8)
                        self.assertFalse(session.cancel_steering(kept, inspection_id=b))
                        self.assertTrue(inspector.open(b))
                        await pilot.pause()
                        self.assertFalse(log.query(".steering-cancel"))
                        finish.set()
                        await wait_until(lambda: not app.busy, timeout=12)
                    self.assertEqual(seen_handoffs, {
                        (kept,): (("steer \u00b7 pending", True), False),
                        (parent,): (("steer \u00b7 pending", True), False),
                    })
                finally:
                    release.set()
                    finish.set()

                self.assertFalse(any(m.id == withdrawn for m in requests["Work on A"][1]))
                self.assertTrue(any(m.id == kept for m in requests["Work on B"][1]))
                notice, = [m for m in requests["Begin"][1] if STEERING_NOTICE in m.additional_kwargs]
                self.assertIn("Keep B", notice.content)
                self.assertNotIn("Withdraw A", notice.content)

                await app._load_session(session.id)
                self.assertTrue(inspector.open(a))
                await pilot.pause()
                restored = log.query_one(".steering", Static)
                self.assertEqual(str(restored.border_title), "steer \u00b7 cancelled")
                self.assertFalse(log.query(".steering-cancel"))

    async def exercise_approval_steering(self, decision):
        """Drive native approval through the same Chat and panel controls as a user."""
        first_request, release = asyncio.Event(), asyncio.Event()
        requests = []

        async def capture(messages):
            requests.append(list(messages))
            if len(requests) == 1:
                first_request.set()
                await release.wait()

        model = GatedModel(on_request=capture, responses=[
            AIMessage(content="", tool_calls=[{
                "name": "write_file", "args": {"file_path": "/approved.txt", "content": "ok"},
                "id": "write-approval",
            }]),
            AIMessage(content="Approval handled."),
        ])
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / "approved.txt"
            app = steering_test_app(workspace, model)
            async with app.run_test(size=(115, 40)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                panel = app.query_one(PromptPanel)
                chat = app.query_one(ChatLog)
                start = "Write the file after approval."
                prompt.value = start
                await pilot.press("enter")
                try:
                    await asyncio.wait_for(first_request.wait(), timeout=8)
                    prompt.value = "Steer afte"
                finally:
                    release.set()

                await wait_until(lambda: panel.active and panel.has_focus)
                self.assertTrue(app.core_session.can_steer())
                self.assertTrue(prompt.disabled)
                self.assertEqual(prompt.value, "Steer afte")
                self.assertFalse(target.exists())

                if decision == "approve":
                    await pilot.press("e")
                    await wait_until(lambda: getattr(app.focused, "id", "") == "prompt-panel-editor")
                    self.assertTrue(prompt.disabled)
                    self.assertEqual(prompt.value, "Steer afte")
                    await pilot.press("escape")
                    await wait_until(lambda: panel.active and panel.has_focus)
                    self.assertTrue(prompt.disabled)

                await pilot.click("#prompt")
                self.assertFalse(prompt.has_focus)
                await pilot.press("x", "enter")
                self.assertEqual(prompt.value, "Steer afte")
                self.assertFalse(chat.query(".steering"))
                # The UI lock does not change programmatic steering or receipt handling.
                self.assertTrue(app.core_session.steer("Steer after"))
                await pilot.pause()
                receipt = chat.query_one(".steering", Static)
                self.assertIn("Steer after", renderable_plain(receipt))
                self.assertIn("pending", str(receipt.border_title))
                self.assertEqual(prompt.value, "Steer afte")
                self.assertTrue(prompt.disabled)
                self.assertTrue(panel.active)
                self.assertEqual(len(requests), 1)
                self.assertFalse(target.exists())

                if decision == "cancel":
                    await pilot.press("alt+q")
                else:
                    label = "Allow once" if decision == "approve" else "Reject"
                    button = next(b for b in panel.query(Button) if str(b.label).startswith(label))
                    button.focus()
                    await pilot.press("enter")

                await wait_until(lambda: not app.busy, timeout=8)
                await pilot.pause()
                self.assertFalse(panel.active)
                self.assertFalse(panel.display)
                self.assertFalse(app.core_session.can_steer())
                self.assertTrue(prompt.has_focus)
                self.assertFalse(prompt.running)
                self.assertEqual(prompt.value, "Steer afte")
                self.assertIs(chat.query_one(".steering", Static), receipt)
                status = "cancelled" if decision == "cancel" else "incorporated"
                self.assertIn(status, str(receipt.border_title))
                event, = [e for e in app.core_session.record["events"] if e["type"] == "steering"]
                self.assertEqual((event["text"], event["status"]), ("Steer after", status))

                if decision == "cancel":
                    self.assertEqual(len(requests), 1)
                    checkpoint = await app.core_session.agent.aget_state({
                        "configurable": {"thread_id": app.core_session.id},
                    })
                    approval, = [interrupt.value for task in checkpoint.tasks for interrupt in task.interrupts]
                    action, = approval["action_requests"]
                    self.assertEqual(action["name"], "write_file")
                    self.assertFalse(target.exists())
                else:
                    self.assertEqual(len(requests), 2)
                    tool_result, = [m for m in requests[-1] if isinstance(m, ToolMessage)]
                    instruction, = [m for m in requests[-1] if m.id == event["message_id"]]
                    self.assertEqual(tool_result.tool_call_id, "write-approval")
                    self.assertLess(requests[-1].index(tool_result), requests[-1].index(instruction))
                    if decision == "approve":
                        self.assertEqual(target.read_text(encoding="utf-8"), "ok")
                    else:
                        self.assertIn("rejected", str(tool_result.content).lower())
                        self.assertFalse(target.exists())

    async def test_steering_without_subsequent_output_does_not_mount_an_empty_activity(self):
        first_request, release = asyncio.Event(), asyncio.Event()
        requests = []

        async def hold_first_request(messages):
            requests.append(messages)
            if len(requests) == 1:
                first_request.set()
                await release.wait()

        model = GatedModel(on_request=hold_first_request, responses=[
            AIMessage(content="Original reply."), AIMessage(content=""),
        ])
        with tempfile.TemporaryDirectory() as directory:
            app = steering_test_app(Path(directory), model)
            async with app.run_test(size=(115, 40)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                prompt.value = "Begin"
                await pilot.press("enter")
                try:
                    await asyncio.wait_for(first_request.wait(), timeout=8)
                    prompt.value = "No further text is needed."
                    await pilot.press("enter")
                finally:
                    release.set()
                await wait_until(lambda: not app.busy, timeout=8)
                await pilot.pause()
                chat = app.query_one("#chat-log", ChatLog)
                self.assertEqual(len(requests), 2)
                self.assertEqual(transcript_segments(chat), [([], ["Original reply."])])
                receipt = chat.query_one(".steering")
                self.assertIs(chat.children[-1], receipt)
                self.assertIn("incorporated", str(receipt.border_title))
                self.assertEqual(sum(event["type"] == "steering_boundary"
                                     for event in app.core_session.record["events"]), 1)

    async def exercise_tool_steering(self, root_tool):
        eval_batch = root_tool == "eval"
        running, release = asyncio.Event(), asyncio.Event()
        active = set()
        requests = {}

        @tool
        async def lookup(label: str) -> str:
            """Retrieve the assigned label after the external lookup finishes."""
            active.add(label)
            if len(active) == (2 if eval_batch else 1):
                running.set()
            await release.wait()
            return f"Lookup result for {label}"

        class Model(GatedModel):
            async def _agenerate(self, messages, *args, **kwargs):
                task = next(message.content for message in messages if isinstance(message, HumanMessage))
                requests.setdefault(task, []).append(list(messages))
                tool_results = [message for message in messages if isinstance(message, ToolMessage)]
                if tool_results:
                    reply = {
                        "Begin": "Five city names.",
                        "Work on A": "Revised person name.",
                        "Work on B": "Original kingdom name.",
                    }[task]
                    message = AIMessage(content=[
                        {"type": "reasoning", "reasoning": f"Continue {task}."},
                        {"type": "text", "text": reply},
                    ])
                else:
                    root = task == "Begin"
                    name = root_tool if root else "lookup"
                    arguments = {"code": EVAL_BATCH} if name == "eval" else {"label": task}
                    message = AIMessage(
                        content=[{"type": "reasoning", "reasoning": f"Start {task}."}],
                        tool_calls=[{"name": name, "args": arguments, "id": f"call-{task}"}],
                    )
                return ChatResult(generations=[ChatGeneration(message=message)])

        with tempfile.TemporaryDirectory() as directory:
            app = steering_test_app(Path(directory), Model(responses=[]), lookup)
            async with app.run_test(size=(115, 40)) as pilot:
                main = app.query_one("#prompt", PromptBox)
                main.value = "Begin"
                await pilot.press("enter")
                session = app.core_session
                chat = app.query_one("#chat-log", ChatLog)
                try:
                    try:
                        await asyncio.wait_for(running.wait(), timeout=6)
                    except TimeoutError:
                        self.fail(f"Tool did not start: {active=} {list(requests)=} {session.record['events']=} "
          f"{[renderable_plain(widget) for widget in chat.children]=}")
                    self.assertEqual(len(requests["Begin"]), 1)
                    main.value = "Use five city names instead."
                    await pilot.press("enter")
                    await pilot.pause()
                    receipt = chat.query_one(".steering", Static)
                    self.assertIn("pending", str(receipt.border_title))
                    previous = chat.query_one(ActivityTurn)
                    self.assertLess(list(chat.children).index(previous), list(chat.children).index(receipt))

                    if eval_batch:
                        await wait_until(lambda: sum(
                            session.can_steer(row["inspection_id"]) for row in session.inspections()
                        ) == 2, timeout=8)
                        target = next(row for row in session.inspections() if row["task"] == "Work on A")
                        inspector = app.query_one(Inspector)
                        self.assertTrue(inspector.open(target["inspection_id"]))
                        await app.query_one(Workspace).open_inspector()
                        child_log = inspector.query_one(ChatLog)
                        child_prompt = inspector.query_one("#inspector-steer", PromptBox)
                        child_prompt.focus()
                        child_prompt.value = "  Only A should use person names.  "
                        await pilot.press("enter")
                        await pilot.pause()
                        child_receipt = child_log.query_one(".steering", Static)
                        self.assertIn("pending", str(child_receipt.border_title))
                        self.assertEqual(len(requests["Work on A"]), 1)
                        self.assertEqual(len(requests["Work on B"]), 1)
                finally:
                    release.set()

                await wait_until(lambda: not app.busy, timeout=12)
                await pilot.pause()
                self.assertIs(chat.query_one(".steering"), receipt)
                self.assertIn("incorporated", str(receipt.border_title))
                segments = list(chat.query(ActivityTurn))
                self.assertEqual(len(segments), 2, "Steering should split the mounted Activity")
                before, after = segments
                self.assertIs(before, previous)
                self.assertEqual(before.turn_id, after.turn_id)
                root_events = session.record["events"]
                notices = [widget for widget in chat.children if widget.border_title == "info · subagent steering"]
                self.assertEqual(len(notices), int(eval_batch))
                self.assertEqual(list(chat.children)[-3-int(eval_batch):], [before, receipt, *notices, after])
                if eval_batch:
                    self.assertIs(child_log.query_one(".steering"), child_receipt)
                    self.assertIn("incorporated", str(child_receipt.border_title))
                    self.assertFalse(child_prompt.display)
                    self.assertEqual(transcript_segments(child_log), [
                        (["Thinking", "Tools"], []),
                        (["Thinking"], ["Revised person name."]),
                    ])
                    self.assertEqual(len(requests["Work on A"]), 2)
                    self.assertEqual(len(requests["Work on B"]), 2)
                    target_message = "  Only A should use person names.  "
                    self.assertIn(target_message, [message.content for message in requests["Work on A"][1]])
                    self.assertNotIn(target_message, [message.content for message in requests["Work on B"][1]])
                    parent_request = requests["Begin"][1]
                    notice, = [message for message in parent_request if STEERING_NOTICE in message.additional_kwargs]
                    self.assertIn("has already been incorporated and applies only to that subagent execution.", notice.content)
                    self.assertIn("Do not redelegate solely because of this notification.", notice.content)
                    self.assertIn(f"Steering instruction:\n{target_message}\n\n", notice.content)
                    result, = [message for message in parent_request if isinstance(message, ToolMessage)]
                    self.assertLess(parent_request.index(result), parent_request.index(notice))
                    self.assertIn("Revised person name.", result.content)
                    self.assertIn("Original kingdom name.", result.content)
                    self.assertEqual(renderable_plain(notices[0]), notice.content)
                    self.assertTrue(notices[0].has_class("info"))
                    self.assertEqual(notices[0].styles.border_top, ("solid", Color.parse("#6cb6ff")))

                expected = [(["Thinking", "Tools"], []), (["Thinking"], ["Five city names."])]
                self.assertEqual(transcript_segments(chat), expected)
                self.assertEqual(len(requests["Begin"]), 2)
                self.assertIn("Use five city names instead.", [message.content for message in requests["Begin"][1]])

                boundary, = [event for event in root_events if event["type"] == "steering_boundary"]
                self.assertEqual(boundary["turn_id"], before.turn_id)
                reasoning = [event for event in root_events if event["type"] == "reasoning"]
                self.assertLess(root_events.index(reasoning[0]), root_events.index(boundary))
                self.assertLess(root_events.index(boundary), root_events.index(reasoning[1]))
                tool_result, = [event for event in root_events if event["type"] == "tool_result"]
                self.assertLess(root_events.index(tool_result), root_events.index(boundary))
                if eval_batch:
                    child_events = session.inspection(target["inspection_id"]).events
                    child_boundary, = [event for event in child_events if event.kind == "steering_boundary"]
                    child_reasoning = [event for event in child_events if event.kind == "reasoning"]
                    self.assertLess(child_events.index(child_reasoning[0]), child_events.index(child_boundary))
                    self.assertLess(child_events.index(child_boundary), child_events.index(child_reasoning[1]))
                self.assertEqual(len(boundary["message_ids"]), 1 + int(eval_batch))

                await app._load_session(session.id)
                await pilot.pause()
                self.assertIsNot(app.core_session, session)
                self.assertEqual(transcript_segments(chat), expected)
                self.assertEqual(len(chat.query(".steering")), 1)
                restored_notices = [widget for widget in chat.children
                                    if widget.border_title == "info · subagent steering"]
                self.assertEqual(len(restored_notices), int(eval_batch))
                if eval_batch:
                    restored_before, restored_after = chat.query(ActivityTurn)
                    self.assertLess(list(chat.children).index(restored_before), list(chat.children).index(restored_notices[0]))
                    self.assertLess(list(chat.children).index(restored_notices[0]), list(chat.children).index(restored_after))
                    self.assertEqual(renderable_plain(restored_notices[0]), notice.content)
                    self.assertEqual(restored_notices[0].styles.border_top, ("solid", Color.parse("#6cb6ff")))
                    self.assertTrue(inspector.open(target["inspection_id"]))
                    await pilot.pause()
                    self.assertEqual(transcript_segments(child_log), [
                        (["Thinking", "Tools"], []),
                        (["Thinking"], ["Revised person name."]),
                    ])
                    self.assertEqual(len(child_log.query(".steering")), 1)
