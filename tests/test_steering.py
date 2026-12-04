"""Steering through native DeepAgents graphs and MIRA's session API."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from deepagents import create_deep_agent
from langchain.agents.middleware.types import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.execution.context import MiraContext
from agent.execution.steering import SteeringRouter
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
        self.assertIn((pending, "undelivered"), frontend.status_log())
        self.assertFalse((app.workspace / "recovered.txt").exists())

        # Simulate a crash after receipt was saved but before the UI status update.
        event = next(item for item in session.record["events"] if item.get("message_id") == pending)
        self.assertEqual(event["status"], "undelivered")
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


class NativeSteeringTests(unittest.IsolatedAsyncioTestCase):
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
