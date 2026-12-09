"""Native DeepAgents recruitment through real, independently checkpointed MIRA sessions."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from deepagents.middleware import async_subagents
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.config import get_config
from langgraph.runtime import get_runtime

from agent.execution import executable_tool_registry
from agent.execution.context import active_tool_runtime
from config.metadata import ModelMetadata
from config.settings import normalize_settings, tool_enabled
from mira import MiraApplication
from tests.test_checkpoint import BindableFakeMessagesListChatModel

NATIVE_TOOLS = {"start_async_task", "check_async_task", "list_async_tasks", "cancel_async_task", "update_async_task"}
DELEGATION_TOOLS = {"task", "eval", "recruit_teammate", *NATIVE_TOOLS}
OUTER_EXECUTION = ContextVar("teams_test_outer_execution", default=None)


def recruit(name: str, call_id: str, instructions: str = "Read the assignment") -> dict:
    return {"name": "recruit_teammate", "id": call_id, "args": {"name": name, "instructions": instructions}}


def answer(text: str = "", *calls: dict) -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))


async def state(session):
    return (await session.agent.aget_state({"configurable": {"thread_id": session.id}})).values


class ScriptedModel(BindableFakeMessagesListChatModel):
    script: Any
    tool_names: dict[str, set[str]] = {}

    def bind_tools(self, tools, **kwargs):
        return self.bind(script_tools={tool.name for tool in tools if hasattr(tool, "name")})

    async def _agenerate(self, messages, *args, **kwargs):
        if names := kwargs.get("script_tools"):
            thread_id = get_config()["configurable"]["thread_id"]
            self.tool_names[thread_id] = names
        reply = await self.script(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])


class Frontend:
    def __init__(self) -> None:
        self.events = []

    def emit(self, event) -> None:
        self.events.append(event)

    async def request(self, request):
        raise AssertionError(f"Unexpected Main frontend request: {request!r}")


class CaptureCallbacks(BaseCallbackHandler):
    def __init__(self) -> None:
        self.model_inputs = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.model_inputs.extend(messages)


class TeamTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, script):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        workspace = Path(directory)
        frontend = Frontend()
        settings = normalize_settings({
            "models": {"main": "scripted"},
            "system": {"dynamic_subagents": {"enabled": True}},
            "hitl": {"tools": {name: {"always_allow": True} for name in ("task", "eval")}},
        })
        config = {"session_dir": str(workspace / "sessions"), "settings": settings, "settings_valid": True}
        model = ScriptedModel(responses=[], script=script)
        self.model = model
        self.enterContext(patch("agent.llm.active_model_issues", return_value=[]))
        self.enterContext(patch("agent.llm.get_llm", return_value=model))
        self.enterContext(patch("agent.factory.get_llm", return_value=model))
        self.enterContext(patch("agent.llm.get_model_name", return_value="scripted"))
        self.enterContext(patch("config.metadata.infer_model_metadata", new=AsyncMock(return_value=ModelMetadata(32768, "test"))))
        self.enterContext(patch("config.runtime.load_effective_config", return_value=config))
        application = await MiraApplication.start(workspace=workspace, config=config, frontend=frontend)
        self.addAsyncCleanup(application.shutdown)
        return application

    async def test_real_sessions_start_immediately_and_keep_context_and_output_private(self):
        working = {name: asyncio.Event() for name in ("Ada", "Lin")}
        release = asyncio.Event()
        observed = {}

        async def script(messages):
            prompts = [message.content for message in messages if isinstance(message, HumanMessage)]
            prompt = prompts[0]
            if prompt.startswith("Your name is "):
                name = prompt.splitlines()[0].removeprefix("Your name is ").removesuffix(".")
                observed[name] = (prompt, get_config()["configurable"]["thread_id"], get_runtime().context,
                                  OUTER_EXECUTION.get(), active_tool_runtime())
                working[name].set()
                await release.wait()
                return answer(f"Private output from {name}")
            if prompts == ["Recruit"] and isinstance(messages[-1], HumanMessage):
                return answer("", recruit("Ada", "recruit-a", "Read the docs"), recruit("Lin", "recruit-b", "Inspect the tests"))
            if prompts == ["Recruit"]:
                await asyncio.gather(*(event.wait() for event in working.values()))
            return answer("Main continued")

        app = await self.start(script)
        main = await app._open_team_session()
        transport = main._team
        frontend = app.frontend
        callback = CaptureCallbacks()
        token = OUTER_EXECUTION.set("main only")
        callback_token = var_child_runnable_config.set({"callbacks": [callback]})
        try:
            result = await asyncio.wait_for(main.prompt("Recruit"), 15)
        finally:
            var_child_runnable_config.reset(callback_token)
            OUTER_EXECUTION.reset(token)
        self.assertEqual(result.final_text, "Main continued")
        self.assertFalse(release.is_set())
        members = {member.name: member for member in transport.registry.members}
        self.assertEqual(set(members), {"Ada", "Lin"})
        self.assertEqual(len({member.turn_id for member in members.values()}), 2)
        self.assertNotIn(main.mode["turn_id"], {member.turn_id for member in members.values()})
        self.assertEqual(len({member.id for member in members.values()}), 2)
        self.assertEqual(len({member.session_id for member in members.values()}), 2)
        self.assertIsNot(observed["Ada"][2], observed["Lin"][2])
        main_state = await state(main)
        messages = [msg for msg in main_state["messages"] if isinstance(msg, ToolMessage)]
        self.assertEqual({(msg.name, msg.tool_call_id) for msg in messages},
                         {("recruit_teammate", "recruit-a"), ("recruit_teammate", "recruit-b")})
        self.assertEqual(set(main_state["async_tasks"]), {member.thread_id for member in members.values()})
        self.assertTrue({"recruit_teammate", "send_message", "task", "eval"} <= self.model.tool_names[main.id])
        self.assertFalse(NATIVE_TOOLS & self.model.tool_names[main.id])
        for name, member in members.items():
            task = main_state["async_tasks"][member.thread_id]
            self.assertEqual((task["task_id"], task["run_id"], task["agent_name"]),
                             (member.thread_id, member.run_id, "team-member"))
            prompt, thread_id, context, inherited, tool_runtime = observed[name]
            self.assertIn(member.instructions, prompt)
            self.assertEqual(thread_id, member.session_id)
            self.assertEqual(context.workspace, app.workspace)
            self.assertFalse(set(context.tools) & DELEGATION_TOOLS)
            self.assertFalse(self.model.tool_names[thread_id] & DELEGATION_TOOLS)
            self.assertIn("send_message", self.model.tool_names[thread_id])
            self.assertNotIn("send_message", context.tools)
            self.assertIsNone(inherited)
            self.assertIsNone(tool_runtime)
            self.assertEqual(member.status, "running")
        self.assertTrue(callback.model_inputs)
        self.assertNotIn("Assignment from Main", repr(callback.model_inputs))
        release.set()
        await asyncio.wait_for(asyncio.gather(*(t.job for t in transport._threads.values())), 15)
        await main.prompt("Continue")
        main_state = await state(main)
        self.assertEqual({task["status"] for task in main_state["async_tasks"].values()}, {"success"})
        self.assertNotIn("Private output", repr(main_state))
        self.assertNotIn("Private output", repr(frontend.events))
        self.assertEqual([item["id"] for item in app.list_sessions()], [main.id])
        for name, member in members.items():
            child = app._sessions[member.session_id]
            self.assertIn(f"Private output from {name}", repr(await state(child)))
            self.assertIn(f"Private output from {name}", child.store.path(child.id).read_text())
            thread = await transport.client.threads.get(member.thread_id)
            self.assertIn(f"{name} is idle.", repr(thread))
            self.assertNotIn("Private output", repr(thread))

    async def test_parallel_calls_cannot_bypass_validation_or_capacity(self):
        calls = [recruit("Ada", "ada"), recruit("aDA", "duplicate"), recruit("Everybody", "everyone-ok"),
                 recruit("Lin", "lin"), recruit("Tess", "tess"), recruit("Eli", "eli"), recruit("Sam", "full"),
                 recruit("Main", "main"), recruit("everyone", "reserved"), recruit("team-member", "template"),
                 recruit("Empty", "empty", "  "), {"name": "recruit_teammate", "id": "missing", "args": {}}]

        async def script(messages):
            if isinstance(messages[-1], HumanMessage) and messages[-1].content == "Recruit in parallel":
                return answer("", *calls)
            return answer("Done")

        app = await self.start(script)
        main = await app._open_team_session()
        await main.prompt("Recruit in parallel")
        graph_state = await state(main)
        results = {msg.tool_call_id: msg for msg in graph_state["messages"] if isinstance(msg, ToolMessage)}
        self.assertEqual(set(results), {call["id"] for call in calls})
        self.assertTrue(all(msg.name == "recruit_teammate" for msg in results.values()))
        for call_id in ("main", "reserved", "template", "empty", "missing"):
            self.assertEqual(results[call_id].status, "error")
        self.assertEqual(sum(results[id].status == "success" for id in ("ada", "duplicate")), 1)
        self.assertEqual(len(graph_state["async_tasks"]), 5)
        self.assertEqual(len(main._team.registry.members), 5)
        self.assertEqual(len(main._team._threads), 5)

    async def test_public_session_management_preserves_private_teammate_ownership(self):
        provisioning = asyncio.Event()
        finish_provisioning = asyncio.Event()
        working = asyncio.Event()

        async def script(messages):
            last = messages[-1]
            if isinstance(last, HumanMessage) and last.content == "Recruit":
                return answer("", recruit("Ada", "recruit-a", "Private assignment"))
            if isinstance(last, HumanMessage) and last.content.startswith("Your name is "):
                working.set()
                await asyncio.Future()
            return answer("Done")

        app = await self.start(script)
        main = await app._open_team_session()
        original_open = app._open_session

        async def pause_provisioning(session_id=None, resume=False, **kwargs):
            if kwargs.get("teammate_store") is not None:
                provisioning.set()
                await finish_provisioning.wait()
            return await original_open(session_id, resume, **kwargs)

        with patch.object(app, "_open_session", side_effect=pause_provisioning):
            recruitment = asyncio.create_task(main.prompt("Recruit"))
            try:
                await asyncio.wait_for(provisioning.wait(), 15)
                reserved, = main._team.registry.members
                self.assertNotIn(reserved.session_id, app._sessions)
                with self.assertRaises(FileNotFoundError):
                    await app.open_session(reserved.session_id)
                self.assertFalse(app.store.path(reserved.session_id).exists())
            finally:
                finish_provisioning.set()
                await asyncio.wait_for(recruitment, 15)
        await asyncio.wait_for(working.wait(), 15)
        member, = main._team.registry.members
        child = app._sessions[member.session_id]
        ordinary_path = app.store.path(child.id)
        private_path = child.store.path(child.id)
        self.assertIn("Private assignment", private_path.read_text(encoding="utf-8"))

        with self.subTest(operation="rename and pin"):
            with self.assertRaises(FileNotFoundError):
                app.update_session(child.id, title="Exposed", pinned=True)
            self.assertFalse(ordinary_path.exists())
            self.assertEqual(child.record["custom_title"], "")
            self.assertFalse(child.record["pinned"])

        with self.subTest(operation="open"):
            with self.assertRaises(FileNotFoundError):
                await app.open_session(child.id)
            self.assertFalse(ordinary_path.exists())
            self.assertIs(app._sessions[child.id], child)
            self.assertEqual(child.runtime_state, "running")

        with self.subTest(operation="delete"):
            self.assertFalse(await app.delete_session(child.id))
            self.assertIs(app._sessions[child.id], child)
            self.assertEqual(child.runtime_state, "running")
            self.assertEqual(main._team.registry.members, (member,))

        self.assertFalse(app.session_exists(child.id))
        self.assertEqual([item["id"] for item in app.list_sessions()], [main.id])
        await main.close()
        self.assertEqual(child.runtime_state, "closed")
        self.assertNotIn(child.id, app._sessions)
        self.assertEqual(member.status, "closed")
        self.assertTrue(private_path.is_file())

        # Reopening Main replaces its live session object. Its teammate IDs
        # still belong to the original registry for this application lifetime.
        await app.open_session(main.id)
        with self.assertRaises(FileNotFoundError):
            await app.open_session(child.id.upper())
        self.assertFalse(ordinary_path.exists())
        self.assertEqual((await app.open_session(resume=True)).id, main.id)

        # Simulate a history copy written by the old update_session path.
        app.store.save(deepcopy(child.record))
        copied_record = ordinary_path.read_bytes()
        self.assertEqual(app.store.latest(), ordinary_path)
        self.assertFalse(app.session_exists(child.id))
        self.assertEqual([item["id"] for item in app.list_sessions()], [main.id])
        with self.assertRaises(FileNotFoundError):
            await app.open_session(resume=True)
        self.assertEqual(ordinary_path.read_bytes(), copied_record)

    async def test_ordinary_sessions_can_be_reopened_renamed_pinned_and_deleted(self):
        async def script(messages):
            return answer("Ordinary response")

        app = await self.start(script)
        session = await app.open_session()
        self.assertEqual((await session.prompt("Ordinary request")).final_text, "Ordinary response")
        app.update_session(session.id, title="  Ordinary  conversation  ", pinned=True)
        reopened = await app.open_session(session.id)
        self.assertEqual(session.runtime_state, "closed")
        self.assertIsNot(reopened, session)
        self.assertTrue(app.session_exists(session.id))
        history, = app.list_sessions()
        self.assertEqual(history["custom_title"], "Ordinary conversation")
        self.assertTrue(history["pinned"])
        self.assertEqual(history["latest_user_prompt"], "Ordinary request")
        self.assertTrue(await app.delete_session(session.id))
        self.assertEqual(reopened.runtime_state, "closed")
        self.assertFalse(app.session_exists(session.id))
        self.assertEqual(app.list_sessions(), [])

    async def test_invalid_native_launch_rolls_back_session_and_allows_retry(self):
        async def script(messages):
            if isinstance(messages[-1], HumanMessage) and messages[-1].content in ("Broken", "Retry"):
                return answer("", recruit("Ada", messages[-1].content))
            return answer("Done")

        app = await self.start(script)
        main = await app._open_team_session()
        transport = main._team
        real_create = transport._create_run
        allocated = []

        async def invalid_result(thread, body):
            status, record = await real_create(thread, body)
            allocated.append(thread.session)
            return status, {**record, "run_id": "invalid-run-id"}

        with patch.object(transport, "_create_run", side_effect=invalid_result):
            await main.prompt("Broken")
        graph_state = await state(main)
        failure = next(msg for msg in graph_state["messages"] if isinstance(msg, ToolMessage))
        self.assertEqual((failure.name, failure.tool_call_id, failure.status), ("recruit_teammate", "Broken", "error"))
        self.assertFalse(graph_state.get("async_tasks"))
        self.assertFalse(transport.registry.members)
        self.assertFalse(transport._threads)
        child, = allocated
        self.assertEqual(child.runtime_state, "closed")
        self.assertNotIn(child.id, app._sessions)
        self.assertFalse(child.store.path(child.id).exists())
        await main.prompt("Retry")
        self.assertEqual(len((await state(main))["async_tasks"]), 1)

    async def test_cancelling_recruitment_collects_inflight_session_setup(self):
        opened, finish_setup, rolling_back = (asyncio.Event() for _ in range(3))

        async def script(messages):
            if isinstance(messages[-1], HumanMessage) and messages[-1].content == "Recruit":
                return answer("", recruit("Ada", "cancelled"))
            return answer("Done")

        app = await self.start(script)
        main = await app._open_team_session()
        transport = main._team
        real_open, real_abort = transport._open_teammate, transport.abort
        allocated = []

        async def pause_setup(member):
            session = await real_open(member)
            allocated.append(session)
            opened.set()
            await finish_setup.wait()
            return session

        async def notify_rollback(member):
            rolling_back.set()
            await real_abort(member)

        with (patch.object(transport, "_open_teammate", side_effect=pause_setup),
              patch.object(transport, "abort", side_effect=notify_rollback)):
            prompt = asyncio.create_task(main.prompt("Recruit"))
            try:
                await asyncio.wait_for(opened.wait(), 15)
                await main.cancel()
                await asyncio.wait_for(rolling_back.wait(), 15)
            finally:
                finish_setup.set()
                outcome, = await asyncio.wait_for(asyncio.gather(prompt, return_exceptions=True), 15)
        self.assertIsInstance(outcome, asyncio.CancelledError)
        child, = allocated
        self.assertEqual(child.runtime_state, "closed")
        self.assertFalse(child.store.path(child.id).exists())
        self.assertFalse(transport.registry.members)
        self.assertFalse(transport._threads)
        self.assertFalse((await state(main)).get("async_tasks"))

    async def test_concurrent_teams_reload_and_close_independently(self):
        working = {name: asyncio.Event() for name in ("one", "two")}
        release = asyncio.Event()

        async def script(messages):
            if isinstance(messages[-1], HumanMessage) and isinstance(messages[-1].content, str) and messages[-1].content in working:
                name = messages[-1].content
                return answer("", recruit("Ada", name, name))
            if isinstance(messages[-1], HumanMessage) and str(messages[-1].content).startswith("Your name is "):
                name = messages[-1].content.split()[-1]
                working[name].set()
                await release.wait()
                return answer("Quiet")
            return answer("Done")

        upstream = (async_subagents.get_client, async_subagents._forwarded_context, async_subagents._ClientCache.get_async)
        app = await self.start(script)
        first = await app._open_team_session()
        second = await app._open_team_session()
        await app.reload()
        self.assertNotIn("recruit_teammate", executable_tool_registry(app.agent))
        self.assertNotIn("send_message", executable_tool_registry(app.agent))
        self.assertIn("recruit_teammate", executable_tool_registry(first.agent))
        ordinary = await app.open_session()
        await asyncio.wait_for(asyncio.gather(first.prompt("one"), second.prompt("two"),
                                               *(event.wait() for event in working.values())), 15)
        a, = first._team.registry.members
        b, = second._team.registry.members
        first_child, second_child = app._sessions[a.session_id], app._sessions[b.session_id]
        self.assertNotEqual(a.thread_id, b.thread_id)
        with self.assertRaisesRegex(Exception, "Unknown team thread"):
            await second._team.client.threads.get(a.thread_id)
        await first.close()
        self.assertEqual(first_child.runtime_state, "closed")
        self.assertTrue(first._team._http.is_closed)
        self.assertFalse(first._team._threads)
        self.assertEqual(second_child.runtime_state, "running")
        self.assertEqual((await second._team.client.runs.get(b.thread_id, b.run_id))["status"], "running")
        release.set()
        job = second._team._threads[b.thread_id].job
        await asyncio.wait_for(job, 15)
        before_reload = second.agent, second_child.agent, ordinary.agent
        await app.reload()
        for old, session in zip(before_reload, (second, second_child, ordinary), strict=True):
            self.assertIsNot(old, session.agent)
        for graph in (second.agent, ordinary.agent, app.agent):
            self.assertTrue({"task", "eval"} <= set(executable_tool_registry(graph)))
            self.assertFalse(NATIVE_TOOLS & set(executable_tool_registry(graph)))
        self.assertIn("recruit_teammate", executable_tool_registry(second.agent))
        self.assertIn("send_message", executable_tool_registry(second.agent))
        for graph in (second.plan_agent, ordinary.agent, ordinary.plan_agent, app.agent):
            self.assertNotIn("recruit_teammate", executable_tool_registry(graph))
            self.assertNotIn("send_message", executable_tool_registry(graph))
        for graph in (second_child.agent, second_child.plan_agent):
            self.assertFalse(DELEGATION_TOOLS & set(executable_tool_registry(graph)))
            self.assertTrue({"ls", "read_file", "ask_user"} <= set(executable_tool_registry(graph)))
        self.assertIn("send_message", executable_tool_registry(second_child.agent))
        self.assertTrue(tool_enabled(app.config, "task"))
        self.assertTrue(tool_enabled(app.config, "eval"))
        self.assertEqual((await ordinary.prompt("Ordinary")).final_text, "Done")
        await second.prompt("Observe")
        self.assertEqual((await state(second))["async_tasks"][b.thread_id]["status"], "success")
        self.assertEqual(upstream, (async_subagents.get_client, async_subagents._forwarded_context, async_subagents._ClientCache.get_async))

    async def test_forged_tool_calls_cannot_bypass_scopes(self):
        def forbidden(names):
            args = {
                "task": {"subagent_type": "general-purpose", "description": "Do work"},
                "eval": {"code": "console.log('eval executed')"},
                "start_async_task": {"subagent_type": "team-member", "description": "Bypass"},
                "recruit_teammate": {"name": "Bypass", "instructions": "Do work"},
                "send_message": {"recipient": "Main", "message": "Bypass"},
            }
            return [{"name": name, "id": f"denied-{name}", "args": args[name]} for name in names]

        async def fork_script(messages):
            if not any(isinstance(msg, ToolMessage) and msg.tool_call_id == "denied-recruit_teammate" for msg in messages):
                return answer("", *forbidden(("recruit_teammate", "send_message")))
            errors = {msg.tool_call_id: msg.status for msg in messages if isinstance(msg, ToolMessage)}
            self.assertEqual(errors.get("denied-recruit_teammate"), "error")
            self.assertEqual(errors.get("denied-send_message"), "error")
            self.assertNotIn("send_message", getattr(get_runtime().context, "tools", {}))
            return answer("Synchronous fork completed")

        async def script(messages):
            last = messages[-1]
            if isinstance(last, HumanMessage) and last.content == "Run Main tools":
                return answer("", *forbidden(("start_async_task",)), recruit("Ada", "legitimate"),
                              {"name": "task", "id": "sync-fork", "args": {
                                  "subagent_type": "fork", "description": "Check your tool permissions"}},
                              {"name": "eval", "id": "eval", "args": {"code": (
                                  "console.log('Main eval succeeded'); "
                                  "console.log('Team mail type:', typeof tools === 'undefined' ? 'undefined' : typeof tools.sendMessage);"
                              )}})
            if isinstance(last, HumanMessage) and str(last.content).startswith("Your name is "):
                return answer("", *forbidden(("task", "eval", "start_async_task", "recruit_teammate")))
            if isinstance(last, HumanMessage) and last.content == "Ordinary forged call":
                return answer("", *forbidden(("send_message",)))
            return answer("Done")

        app = await self.start(script)
        fork = ScriptedModel(responses=[], script=fork_script)
        app.action_resources = replace(app.action_resources, subagents=[{
            "name": "fork", "description": "Check tool permissions", "mode": "fork", "model": fork,
        }])
        main = await app._open_team_session()
        await main.prompt("Run Main tools")
        member, = main._team.registry.members
        self.assertEqual(member.name, "Ada")
        await asyncio.wait_for(main._team._threads[member.thread_id].job, 15)
        self.assertEqual(member.status, "idle")
        results = {msg.tool_call_id: msg for msg in (await state(main))["messages"] if isinstance(msg, ToolMessage)}
        self.assertEqual(results["denied-start_async_task"].status, "error")
        self.assertIn("Synchronous fork completed", results["sync-fork"].content)
        self.assertIn("Main eval succeeded", results["eval"].content)
        self.assertIn("Team mail type: undefined", results["eval"].content)
        worker = app._sessions[member.session_id]
        worker_state = await state(worker)
        errors = [msg for msg in worker_state["messages"] if isinstance(msg, ToolMessage)]
        self.assertEqual({msg.name for msg in errors}, {"task", "eval", "start_async_task", "recruit_teammate"})
        self.assertTrue(all(msg.status == "error" for msg in errors))
        self.assertFalse(worker_state.get("async_tasks"))
        self.assertEqual(len(fork.tool_names), 1)
        self.assertNotIn("recruit_teammate", next(iter(fork.tool_names.values())))
        self.assertNotIn("send_message", next(iter(fork.tool_names.values())))
        self.assertNotIn("send_message", main.agent.mira_context_factory().tools)
        self.assertNotIn("send_message", app.workflows.context.tools)
        self.assertEqual(main._team_delivery.mail.board, ())
        ordinary = await app.open_session()
        await ordinary.prompt("Ordinary forged call")
        denied = next(msg for msg in (await state(ordinary))["messages"] if isinstance(msg, ToolMessage))
        self.assertEqual((denied.tool_call_id, denied.status), ("denied-send_message", "error"))
