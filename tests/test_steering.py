"""Steering through native DeepAgents graphs and MIRA's session API."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from deepagents import create_deep_agent
from langchain.agents.middleware.types import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.execution.context import MiraContext
from agent.execution.steering import STEERING_NOTICE, SteeringRouter
from agent.middleware.steering import SteeringMiddleware
from config.metadata import ModelMetadata
from config.settings import normalize_settings
from core.execution.steering import SteeringTurn
from core.interface import FrontendEmitter
from mira import MiraApplication
from mira.api import ApprovalRequest, MessageEvent
from session.checkpoint import make_checkpointer
from session.recorder import SessionRecorder
from tests.test_checkpoint import BindableFakeMessagesListChatModel


class GatedModel(BindableFakeMessagesListChatModel):
    """Pause at model dispatch so async submissions have deterministic timing."""

    on_request: Any = None

    async def _agenerate(self, messages, *args, **kwargs):
        if self.on_request is not None:
            await self.on_request(messages)
        return await super()._agenerate(messages, *args, **kwargs)


class RecordingFrontend:
    def __init__(self) -> None:
        self.events = []
        self.approval = asyncio.Event()
        self.allow = asyncio.Event()

    def emit(self, event) -> None:
        self.events.append(event)

    async def request(self, request):
        if not isinstance(request, ApprovalRequest):
            raise AssertionError(f"Unexpected frontend request {request}")
        self.approval.set()
        await self.allow.wait()
        return [{"type": "approve"}]

    def status_log(self):
        return [
            (event.message_id, event.steering_status)
            for event in self.events if isinstance(event, MessageEvent) and event.phase == "steering"
        ]


async def wait_for(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), timeout=8)


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


class InboxTests(unittest.TestCase):
    def test_withdraw_one_pending_instruction_preserves_fifo(self):
        events = []
        inbox = SteeringRouter().open("", lambda message, status: events.append((message.id, status)))
        first, withdrawn, last = [inbox.submit(text) for text in ("first", "withdraw this", "last")]

        self.assertTrue(inbox.cancel(withdrawn))
        self.assertFalse(inbox.cancel(withdrawn))
        self.assertEqual([message.id for message in inbox.pending([])], [first, last])
        self.assertEqual(events, [
            (first, "pending"), (withdrawn, "pending"), (last, "pending"), (withdrawn, "cancelled"),
        ])
        self.assertTrue(inbox.active)

    def test_handoff_blocks_withdrawal_and_keeps_native_retry_eligible(self):
        statuses, handoffs = [], []
        router = SteeringRouter(on_handoff=lambda namespace, ids: handoffs.append((namespace, ids)))
        inbox = router.open("", lambda _, status: statuses.append(status))
        message_id = inbox.submit("Retry if needed")
        middleware = SteeringMiddleware()

        with patch.object(middleware, "_inbox", return_value=inbox):
            first = middleware.before_model({"messages": []}, None)
            self.assertFalse(inbox.cancel(message_id))
            self.assertEqual(middleware.before_model({"messages": []}, None), first)
            self.assertIsNone(middleware.before_model(first, None))

        self.assertEqual([message.id for message in first["messages"]], [message_id])
        self.assertEqual(handoffs, [("", (message_id,))])
        self.assertEqual(statuses, ["pending"])
        inbox.close()
        self.assertEqual(statuses, ["pending", "undelivered"])

    def test_internal_notice_cannot_be_withdrawn(self):
        router = SteeringRouter(on_child_status=lambda *_: None)
        parent = router.open("", lambda *_: None)
        child = router.child("tools:child")
        child.submit("Use the child result")
        router.complete_child(child.namespace, "worker", child.pending([]))

        notice, = parent.pending([])
        self.assertFalse(parent.cancel(notice.id))
        self.assertEqual(parent.pending([]), [notice])

    def test_close_rejects_reentrant_submission_from_acknowledgement(self):
        rejected = []

        def record(_, status):
            if status == "incorporated":
                rejected.append(inbox.submit("Too late"))

        inbox = SteeringRouter().open("", record)
        inbox.submit("Confirmed at completion")
        inbox.close(messages=inbox.pending([]))
        self.assertEqual(rejected, [None])

    def test_fifo_staging_requires_state_confirmation_and_is_execution_local(self):
        events = []
        first = SteeringRouter().open("", lambda message, status: events.append((message.id, status)))
        other = SteeringRouter().open("", lambda *_: None)
        ids = [first.submit("one"), first.submit("two")]
        messages = first.pending([])
        self.assertEqual([message.id for message in messages], ids)
        self.assertEqual([message.id for message in first.pending(messages[:1])], ids[1:])
        self.assertEqual(first.pending(messages), [])
        self.assertEqual(other.pending([]), [])
        self.assertEqual(events, [(identity, "pending") for identity in ids])
        first.acknowledge(messages)
        first.acknowledge(messages)
        first.close()
        self.assertEqual(events[2:], [(identity, "incorporated") for identity in ids])
        self.assertIsNone(first.submit("late"))

    def test_only_direct_instructions_reach_the_immediate_parent(self):
        router = SteeringRouter(on_child_status=lambda *_: None)
        root = router.open("", lambda *_: None)
        parent = router.child("tools:parent|1")
        child_scope = "tools:parent|1|tools:child"
        child = router.child(child_scope)
        first = child.submit("  first\nline  ")
        child.submit("second")
        confirmed = child.pending([])
        child.submit("unincorporated")
        router.complete_child(child_scope, "worker", confirmed)
        router.complete_child(child_scope, "worker", confirmed)
        self.assertEqual(root.pending([]), [])
        notice, = parent.pending([])
        self.assertEqual(notice.additional_kwargs[STEERING_NOTICE]["namespace"], child_scope)
        identity = sha256(child_scope.encode()).hexdigest()[:16]
        self.assertEqual(
            notice.content,
            f'The user steered subagent "worker" ({identity}) during execution.\n\n'
            "Steering instructions:\n  first\nline  \n\nsecond\n\n"
            "This instruction has already been incorporated and applies only to that subagent execution. "
            "Use its returned result and continue your task. Do not redelegate solely because of this notification.",
        )
        self.assertNotIn(first, notice.content)
        parent.submit("parent instruction")
        router.complete_child("tools:parent|1", "parent", parent.pending([]))
        top_notice, = root.pending([])
        self.assertIn("\n\nSteering instruction:\nparent instruction\n\n", top_notice.content)
        self.assertNotIn("first\nline", top_notice.content)

    def test_unverified_cancellation_is_distinct_from_confirmed_cancellation(self):
        statuses = []
        router = SteeringRouter()
        first = router.open("", lambda _, status: statuses.append(status))
        other = router.open("child", lambda _, status: statuses.append(status))
        first.submit("unknown")
        other.submit("confirmed unsent")
        first.close(confirmed=False, cancelled=True)
        other.close(cancelled=True)
        self.assertEqual(statuses, ["pending", "pending", "unconfirmed", "cancelled"])


class SessionSteeringTests(unittest.IsolatedAsyncioTestCase):
    async def start_mira(self, model, settings=None):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(directory)
        config = {
            "session_dir": str(root / ".mira" / "_sessions"),
            "settings": normalize_settings(settings or {}),
            "settings_valid": True,
            "llm_direct": False,
        }
        for path, value in (
            ("agent.llm.active_model_issues", []),
            ("agent.llm.get_llm", model),
            ("agent.factory.get_llm", model),
            ("agent.factory.get_rubric_model_name", "test"),
            ("agent.llm.get_model_name", "test"),
        ):
            self.enterContext(patch(path, return_value=value))
        self.enterContext(patch(
            "config.metadata.infer_model_metadata",
            AsyncMock(return_value=ModelMetadata(context_tokens=32768)),
        ))
        frontend = RecordingFrontend()
        application = await MiraApplication.start(workspace=root, config=config, frontend=frontend)
        self.addAsyncCleanup(application.shutdown)
        session = await application.open_session()
        return application, session, frontend

    async def test_model_and_hitl_resume_preserve_tool_history_and_separate_responses(self):
        provisional = asyncio.Event()
        release = asyncio.Event()
        requests = []

        async def on_request(messages):
            requests.append(messages)
            if len(requests) == 2:
                provisional.set()
                await release.wait()

        model = GatedModel(on_request=on_request, responses=[
            AIMessage(content="", tool_calls=[
                {"name": "write_file", "args": {"file_path": "/steer.txt", "content": "done"}, "id": "write"}
            ]),
            AIMessage(content="Initial answer."),
            AIMessage(content="Revised answer."),
        ])
        app, session, frontend = await self.start_mira(model)
        task = asyncio.create_task(session.prompt("Write a file after my approval."))
        try:
            await wait_for(frontend.approval)
            first = session.steer("Remember the file contents.")
            second = session.steer("Also mention the path.")
            self.assertEqual(frontend.status_log(), [(first, "pending"), (second, "pending")])
            self.assertFalse((app.workspace / "steer.txt").exists())
            frontend.allow.set()
            await wait_for(provisional)
            third = session.steer("Use the revised answer.")
            release.set()
            result = await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        self.assertEqual(result.final_text, "Revised answer.")
        self.assertEqual((app.workspace / "steer.txt").read_text(encoding="utf-8"), "done")
        self.assertEqual(len(requests), 3)
        self.assertEqual([m.id for m in requests[1] if m.id in (first, second, third)], [first, second])
        self.assertEqual([m.id for m in requests[2] if m.id in (first, second, third)], [first, second, third])
        self.assertTrue(any(isinstance(m, ToolMessage) and m.tool_call_id == "write" for m in requests[2]))
        messages = (await session.agent.aget_state(thread_config(session.id))).values["messages"]
        self.assertEqual([m.id for m in messages if m.id in (first, second, third)], [first, second, third])
        self.assertEqual(
            [item["text"] for item in session.snapshot().transcript if item["type"] == "assistant"],
            ["Initial answer.", "Revised answer."],
        )
        self.assertEqual(
            [status for _, status in frontend.status_log()].count("incorporated"), 3,
        )
        self.assertEqual(
            [(event["message_id"], event["status"]) for event in session.snapshot().transcript
             if event["type"] == "steering"],
            [(first, "incorporated"), (second, "incorporated"), (third, "incorporated")],
        )
        self.assertIsNone(session.steer("idle"))

        # A cold load may see the saved receipt before its status was persisted.
        event = next(item for item in session.record["events"] if item.get("message_id") == third)
        event["status"] = "pending"
        app.store.save(session.record)
        session = await app.open_session(session.id)
        recovered = next(item for item in session.snapshot().transcript if item.get("message_id") == third)
        self.assertEqual(recovered["status"], "incorporated")

    async def test_cancelled_hitl_resumes_graph_without_replaying_pending_steering(self):
        requests = []

        async def on_request(messages):
            requests.append(messages)

        model = GatedModel(on_request=on_request, responses=[
            AIMessage(content="", tool_calls=[
                {"name": "write_file", "args": {"file_path": "/recovered.txt", "content": "ok"}, "id": "write"}
            ]),
            AIMessage(content="Recovered."),
        ])
        app, session, frontend = await self.start_mira(model)
        task = asyncio.create_task(session.prompt("Write after approval."))
        try:
            await wait_for(frontend.approval)
            pending = session.steer("Cancel before the graph accepts this.")
            await session.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertIn((pending, "cancelled"), frontend.status_log())
        self.assertFalse((app.workspace / "recovered.txt").exists())

        # Simulate a crash after receipt was saved but before the UI status update.
        event = next(item for item in session.record["events"] if item.get("message_id") == pending)
        self.assertEqual(event["status"], "cancelled")
        event["status"] = "pending"
        app.store.save(session.record)
        session = await app.open_session(session.id)
        self.assertEqual(session.snapshot().pending, "interaction")
        saved = next(item for item in session.snapshot().transcript if item.get("message_id") == pending)
        self.assertEqual(saved["status"], "undelivered")
        frontend.approval.clear()
        task = asyncio.create_task(session.resume_pending())
        try:
            await wait_for(frontend.approval)
            resumed = session.steer("Now continue.")
            frontend.allow.set()
            self.assertEqual((await asyncio.wait_for(task, timeout=8)).final_text, "Recovered.")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(any(m.id == resumed for m in requests[-1]))
        self.assertTrue(all(m.id != pending for m in requests[-1]))
        self.assertEqual((app.workspace / "recovered.txt").read_text(encoding="utf-8"), "ok")

    async def test_pending_steering_preserves_repeated_tool_call_termination(self):
        terminal_request = asyncio.Event()
        release = asyncio.Event()
        requests = []

        async def on_request(messages):
            requests.append(messages)
            if len(requests) == 3:
                terminal_request.set()
                await release.wait()

        model = GatedModel(on_request=on_request, responses=[
            AIMessage(content="", tool_calls=[
                {"name": "read_file", "args": {"file_path": "/sample.txt"}, "id": call_id}
            ]) for call_id in ("read-first", "read-repeat", "read-terminal")
        ] + [AIMessage(content="Unexpected fourth request.")])
        settings = {"system": {"repeated_tool_call_guard": {
            "enabled": True, "max_repeats": 1, "max_blocked_attempts": 1,
        }}}
        app, session, frontend = await self.start_mira(model, settings)
        (app.workspace / "sample.txt").write_text("sample", encoding="utf-8")
        task = asyncio.create_task(session.prompt("Read the file."))
        try:
            await wait_for(terminal_request)
            pending = session.steer("Continue with another request.")
            release.set()
            result = await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(len(requests), 3)
        self.assertIn("Recovery attempts exhausted", result.final_text)
        self.assertIn((pending, "undelivered"), frontend.status_log())

    async def test_eval_native_child_uses_its_inspector_scope_and_preserves_eval_output(self):
        from langchain_core.tools import tool

        from agent.middleware.code_interpreter import InspectableCodeInterpreterMiddleware

        running, release = asyncio.Event(), asyncio.Event()

        @tool
        async def lookup() -> str:
            """Wait for steering before returning an ordinary lookup result."""
            running.set()
            await release.wait()
            return "lookup complete"

        parent = GatedModel(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "eval",
                "args": {"code": "await task({description: 'Inspect via Eval', subagentType: 'worker'})"},
                "id": "eval",
            }]),
            AIMessage(content="Parent complete."),
        ])
        child = GatedModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "lookup"}]),
            AIMessage(content="worker complete"),
        ])
        app, session, frontend = await self.start_mira(parent)
        self.enterContext(patch.object(app, "_refresh_model", AsyncMock()))
        graph = create_deep_agent(
            model=parent, context_schema=MiraContext, checkpointer=session.checkpointer,
            middleware=[SteeringMiddleware(), InspectableCodeInterpreterMiddleware(mode="call")],
            subagents=[{
                "name": "worker", "description": "Eval worker", "model": child,
                "tools": [lookup], "middleware": [SteeringMiddleware()],
            }],
        )
        graph.mira_context_factory = lambda: MiraContext({}, {})
        session.agent = graph
        task = asyncio.create_task(session.prompt("Delegate in Eval."))
        try:
            await wait_for(running)
            async with asyncio.timeout(5):
                while not (targets := [row for row in session.inspections() if session.can_steer(row["inspection_id"])]):
                    await asyncio.sleep(0.01)
            target, = targets
            receipt = session.steer("Use the result.", inspection_id=target["inspection_id"])
            self.assertIsNotNone(receipt)
            release.set()
            result = await asyncio.wait_for(task, timeout=8)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(result.final_text, "Parent complete.")
        self.assertEqual(result.tool_results, ["<result>worker complete</result>"])
        inspection = session.inspection(target["inspection_id"])
        self.assertEqual([event.steering_status for event in inspection.events if event.message_id == receipt],
                         ["incorporated"])
        self.assertFalse(inspection.steerable)
        notice, = [notice for event in frontend.events if isinstance(event, MessageEvent)
                   and event.phase == "steering_boundary" for notice in event.metadata["notices"]]
        self.assertIn("\n\nSteering instruction:\nUse the result.\n\n", notice)


class NativeSteeringTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_child_notice_survives_cold_resume_and_is_injected_once(self):
        frontend = RecordingFrontend()
        record = {"events": []}
        recorder = SessionRecorder(record, SimpleNamespace(save=lambda _: None), "action")
        emitter = FrontendEmitter(frontend, session_id="session", turn_id="turn")
        first = SteeringTurn()
        original = first.start(recorder, emitter, "session")
        child = original.child("tools:child")
        child.submit("Keep this exact.")
        original.complete_child("tools:child", "worker", child.pending([]))
        notice, = original.inbox().pending([])
        await first.finish(object(), "session", cancelled=True)

        resumed = SteeringTurn()
        recovered = resumed.start(recorder, emitter, "session", recovering=True)
        self.assertEqual([item.id for item in recovered.inbox().pending([])], [notice.id])
        recovered.inbox().acknowledge([notice])
        recovered.present("", [notice.id])
        recovered.present("", [notice.id])
        self.assertEqual(len([event for event in frontend.events if event.phase == "steering_boundary"]), 1)
        await resumed.finish(object(), "session")

        reopened = SteeringTurn().start(recorder, emitter, "session", recovering=True)
        replay = reopened.child("tools:child")
        replay.submit("Keep this exact.")
        reopened.complete_child("tools:child", "worker", replay.pending([]))
        self.assertEqual(reopened.inbox().pending([]), [])
        self.assertEqual([event["type"] for event in record["events"]], ["steering_notice", "steering_boundary"])

    async def test_failed_child_does_not_forward_confirmed_steering(self):
        running, release = asyncio.Event(), asyncio.Event()
        router = SteeringRouter(on_child_status=lambda *_: None)
        root = router.open("", lambda *_: None)

        async def check_worker(messages):
            if any(message.content == "Given before failure" for message in messages):
                raise RuntimeError("child failed after incorporation")
            running.set()
            await release.wait()

        model = GatedModel(responses=[AIMessage(content="", tool_calls=[
            {"name": "task", "args": {"description": "Child", "subagent_type": "worker"}, "id": "work"},
        ])])
        graph = create_deep_agent(
            model=model, context_schema=MiraContext, checkpointer=make_checkpointer(),
            middleware=[SteeringMiddleware()],
            subagents=[{
                "name": "worker", "description": "Independent worker",
                "model": GatedModel(on_request=check_worker, responses=[AIMessage(content="provisional")]),
                "middleware": [SteeringMiddleware()],
            }],
        )
        task = asyncio.create_task(graph.ainvoke(
            {"messages": [HumanMessage("delegate")]}, thread_config("failure"),
            context=MiraContext({}, {}, steering=router),
        ))
        try:
            await wait_for(running)
            child_scope, = [scope for scope in router.scopes() if scope]
            router.inbox(child_scope).submit("Given before failure")
            release.set()
            with self.assertRaisesRegex(RuntimeError, "child failed after incorporation"):
                await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(root.pending([]), [])

    async def test_late_steering_cannot_override_an_existing_terminal_route(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        class StopWithReview(AgentMiddleware):
            @hook_config(can_jump_to=["end"])
            async def aafter_model(self, state, runtime):
                entered.set()
                await release.wait()
                return {"jump_to": "end"}

        model = GatedModel(responses=[AIMessage(content="Done.")])
        frontend = RecordingFrontend()
        record = {"events": []}
        recorder = SessionRecorder(record, SimpleNamespace(save=lambda _: None), "action")
        steering = SteeringTurn()
        router = steering.start(recorder, FrontendEmitter(frontend, session_id="late"), "late")
        graph = create_deep_agent(
            model=model, middleware=[SteeringMiddleware(), StopWithReview()],
            checkpointer=make_checkpointer(), context_schema=MiraContext,
            subagents=[],
        )
        context = MiraContext({}, {}, steering=router)
        config = thread_config("late")
        task = asyncio.create_task(graph.ainvoke({"messages": [HumanMessage("start")]}, config, context=context))
        try:
            await wait_for(entered)
            identity = steering.submit("Arrived too late.")
            release.set()
            result = await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        await steering.finish(graph, "late")
        self.assertEqual(frontend.status_log(), [(identity, "pending"), (identity, "undelivered")])
        self.assertIsNone(steering.submit("Execution closed."))
        self.assertTrue(all(message.id != identity for message in result["messages"]))

    async def test_native_concurrent_children_with_one_name_have_separate_inboxes(self):
        router = SteeringRouter()
        parent = router.open("", lambda *_: None)
        child_ids = {}
        child_histories = {}
        shared_context = MiraContext({}, {}, steering=router)

        class AddressChild(AgentMiddleware):
            async def abefore_agent(self, state, runtime):
                self_namespace = runtime.execution_info.checkpoint_ns.rpartition("|")[0]
                box = runtime.context.steering.open(self_namespace, lambda *_: None)
                task = state["messages"][-1].content
                child_ids[task] = box.submit(f"private to {task}")
                if parent.pending([]) == []:
                    parent.submit("private to main")

            async def aafter_agent(self, state, runtime):
                self_namespace = runtime.execution_info.checkpoint_ns.rpartition("|")[0]
                child_histories[self_namespace] = state["messages"]

        graph = create_deep_agent(
            model=GatedModel(responses=[
                AIMessage(content="", tool_calls=[
                    {"name": "task", "args": {"subagent_type": "worker", "description": label}, "id": label}
                    for label in ("child A", "child B")
                ]),
                AIMessage(content="Parent done."),
            ]),
            subagents=[{
                "name": "worker", "description": "Worker", "model": GatedModel(responses=[AIMessage(content="Child done.")]),
                "middleware": [SteeringMiddleware(), AddressChild()],
            }],
            middleware=[SteeringMiddleware()], checkpointer=make_checkpointer(),
            context_schema=MiraContext,
        )
        result = await asyncio.wait_for(graph.ainvoke(
            {"messages": [HumanMessage("delegate twice")]}, thread_config("siblings"), context=shared_context,
        ), timeout=8)
        self.assertEqual(set(child_ids), {"child A", "child B"})
        self.assertEqual(len(child_histories), 2)
        for messages in child_histories.values():
            task_label = messages[0].content
            identities = [message.id for message in messages if message.id in child_ids.values()]
            self.assertEqual(identities, [child_ids[task_label]])
            self.assertFalse(any(message.content == "private to main" for message in messages))
        self.assertEqual(sum(message.content == "private to main" for message in result["messages"]), 1)
        self.assertFalse(any(message.id in child_ids.values() for message in result["messages"]))
        self.assertEqual(sum(isinstance(message, ToolMessage) for message in result["messages"]), 2)
