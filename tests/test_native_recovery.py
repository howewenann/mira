"""Native checkpoint recovery through actual MIRA sessions and SQLite."""

from __future__ import annotations

import asyncio
import unittest
from collections import Counter
from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

from langchain_core.tools import tool

from config.settings import normalize_settings, set_tool_always_allow
from core.interface.requests import ApprovalRequest
from session.goals import goal_artifact, replace_current_goal
from core.execution.recovery import ABANDONED_RESULT
from mira import MiraApplication
from session.plans import plan_artifact, replace_current_plan
from tests.support.scripted import Frontend, answer, inputs, results, start_scripted


async def bounded(operation):
    return await asyncio.wait_for(operation, timeout=25)


def config(session):
    return {"configurable": {"thread_id": session.id}}


def checkpoint_id(snapshot):
    return snapshot.config["configurable"]["checkpoint_id"]


class NativeRecoveryTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def restart(self, app):
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        return fresh

    async def ordinary_case(self, scenario, *, provider_error=False, without_discovery=False):
        blocked = asyncio.Event()
        settled = asyncio.Event()
        effects = Counter()
        inference = []

        @tool
        async def slow_recovery_fixture() -> str:
            """Wait until the fixture is cancelled."""
            effects["slow"] += 1
            blocked.set()
            try:
                await asyncio.Future()
            finally:
                settled.set()
            return "unreachable"

        @tool
        async def fast_recovery_fixture() -> str:
            """Record a completed effect."""
            effects["fast"] += 1
            return "completed effect"

        async def model(messages):
            inference.append(list(messages))
            if inputs(messages)[-1] in {"Previous work", "New task", "After restart"}:
                return answer("Work accepted")
            if scenario == "hitl":
                return answer("", {"name": "ask_user", "id": "ask",
                                   "args": {"question": "Choose", "options": ["One", "Two"]}})
            fast = {"name": fast_recovery_fixture.name, "id": "fast", "args": {}}
            slow = {"name": slow_recovery_fixture.name, "id": "slow", "args": {}}
            if scenario == "tool":
                return answer("", slow)
            if scenario == "parallel":
                return answer("", fast, slow)
            if scenario == "completed" and "fast" not in results(messages):
                return answer("", fast)
            if provider_error:
                raise RuntimeError("scripted provider failure")
            blocked.set()
            try:
                await asyncio.Future()
            finally:
                settled.set()

        def install(app):
            for fixture in (fast_recovery_fixture, slow_recovery_fixture):
                app.action_resources.tools.append(fixture)
                app.action_resources.metadata["tools"].append({"name": fixture.name, "source": "project"})
                app.config["settings"] = set_tool_always_allow(app.config["settings"], fixture.name, True)

        app = await self.start(model)
        install(app)
        session = await app.open_session()
        await bounded(session.prompt("Previous work"))
        graph = session.agent
        cfg = config(session)
        if provider_error:
            with self.assertRaisesRegex(RuntimeError, "scripted provider failure"):
                await bounded(session.prompt("Interrupt me"))
            self.assertEqual(session.pending_recovery, "incomplete")
            with self.assertRaisesRegex(RuntimeError, "/continue"):
                await session.prompt("New task")
        elif scenario == "hitl":
            with self.assertRaisesRegex(AssertionError, "Unexpected frontend request"):
                await bounded(session.prompt("Interrupt me"))
            self.assertEqual(session.pending_recovery, "interaction")
        else:
            turn = asyncio.create_task(session.prompt("Interrupt me"))
            try:
                await bounded(blocked.wait())
                with self.assertRaisesRegex(RuntimeError, "active operation"):
                    await session.abandon_pending()
                if scenario == "parallel":
                    async def wait_for_sibling():
                        while "fast" not in results((await graph.aget_state(cfg)).values["messages"]):
                            await asyncio.sleep(0.01)
                    await bounded(wait_for_sibling())
                discovery = patch.object(session, "restore_graph_state", new=AsyncMock()) if without_discovery else nullcontext()
                with discovery:
                    await session.cancel()
                    with self.assertRaisesRegex(RuntimeError, "active operation"):
                        await session.abandon_pending()
                    with self.assertRaises(asyncio.CancelledError):
                        await bounded(turn)
                    self.assertTrue(settled.is_set(), "The native node must settle before the session is available")
            finally:
                if not turn.done():
                    turn.cancel()
                    await asyncio.gather(turn, return_exceptions=True)
        if without_discovery:
            self.assertIsNone(session.recovery)
            messages = (await graph.aget_state(cfg)).values["messages"]
            self.assertFalse(results(messages))
            self.assertEqual(messages[-1].tool_calls[0]["id"], "slow")

        before = await graph.aget_state(cfg)
        previous_messages = {message.id: message for message in before.values["messages"]}
        previous_events = list(session.record["events"])
        call_count, tool_counts = len(inference), effects.copy()
        self.assertTrue(await bounded(session.abandon_pending()))
        after = await graph.aget_state(cfg)
        self.assertNotEqual(checkpoint_id(before), checkpoint_id(after))
        self.assertFalse(after.next)
        self.assertFalse(after.interrupts)
        self.assertIsNone(session.recovery)
        self.assertEqual(session.record["events"], previous_events)
        self.assertEqual(len(inference), call_count)
        self.assertEqual(effects, tool_counts)
        messages = after.values["messages"]
        self.assertEqual({message.id: message for message in messages if message.id in previous_messages}, previous_messages)
        tool_results = results(messages)
        if scenario in {"parallel", "completed"}:
            self.assertEqual(tool_results["fast"].content, "completed effect")
            self.assertEqual(effects["fast"], 1)
        if scenario in {"hitl", "parallel", "tool"}:
            repair = tool_results["ask" if scenario == "hitl" else "slow"]
            self.assertEqual((repair.status, repair.content), ("error", ABANDONED_RESULT))
            self.assertEqual(repair.content, "Operation abandoned by the user. No tool result was recorded. "
                                            "The operation may have already made changes.")
        self.assertFalse(await session.abandon_pending())
        self.assertEqual(checkpoint_id(await graph.aget_state(cfg)), checkpoint_id(after))
        if scenario != "hitl":
            self.assertEqual((await bounded(session.prompt("New task"))).final_text, "Work accepted")
        latest = await graph.aget_state(cfg)

        fresh = await self.restart(app)
        install(fresh)
        reopened = await fresh.open_session(session.id)
        self.assertEqual(checkpoint_id(await reopened.agent.aget_state(cfg)), checkpoint_id(latest))
        self.assertIsNone(reopened.recovery)
        self.assertEqual((await bounded(reopened.prompt("After restart"))).final_text, "Work accepted")
        self.assertIn("Previous work", inputs(inference[-1]))
        self.assertEqual(effects, tool_counts)

    async def test_cancelled_inference(self):
        await self.ordinary_case("inference")

    async def test_cancelled_tool(self):
        await self.ordinary_case("tool")

    async def test_cancelled_unmatched_tool_without_discovered_recovery(self):
        await self.ordinary_case("tool", without_discovery=True)

    async def test_completed_parallel_sibling(self):
        await self.ordinary_case("parallel")

    async def test_abandon_pending_human_request(self):
        await self.ordinary_case("hitl")

    async def test_provider_error_during_inference(self):
        await self.ordinary_case("inference", provider_error=True)

    async def test_provider_error_after_a_completed_tool(self):
        await self.ordinary_case("completed", provider_error=True)

    async def test_plan_approval_recovery_keeps_rubric(self):
        await self.check_implementation_recovery("plan")

    async def test_goal_approval_recovery_keeps_rubric(self):
        await self.check_implementation_recovery("goal")

    async def check_implementation_recovery(self, kind):
        from agent.rubric.middleware import MiraRubricMiddleware
        from tests.test_rubric_middleware import graded_result

        async def script(messages):
            if "write" not in results(messages):
                return answer("", {"name": "write_file", "id": "write",
                                   "args": {"file_path": "/check.txt", "content": "ok"}})
            return answer("Finished")

        evaluations = []

        async def grade(middleware, state, iteration, **kwargs):
            evaluations.append(state["rubric"])
            return graded_result(criteria=[{"name": "Exists", "passed": True}])["structured_response"]

        def with_rubric(cfg):
            return normalize_settings({**cfg, "system": {**cfg["system"], "rubric": {"enabled": True}}})

        self.enterContext(patch("agent.factory.get_rubric_model_name", return_value="scripted"))
        self.enterContext(patch.object(MiraRubricMiddleware, "_agrade", grade))
        self.enterContext(patch("tests.support.scripted.normalize_settings", with_rubric))
        app = await self.start(script)
        session = await app.open_session()
        fields = dict(title="Test", objective="Create check.txt", success_criteria="Exists")
        if kind == "plan":
            document = replace_current_plan(session.record, plan_artifact(
                plan_id="plan-1", context_and_constraints="test", key_changes=["create"],
                test_plan=["read"], assumptions=["none"], **fields,
            ))
        else:
            document = replace_current_goal(session.record, goal_artifact(goal_id="goal-1", **fields))
        started = asyncio.Event()

        async def hold(request):
            self.assertIsInstance(request, ApprovalRequest)
            started.set()
            await asyncio.Future()

        app.frontend.request = hold
        task = asyncio.create_task(session.implement_artifact(kind))
        await bounded(started.wait())
        await session.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await session.close()
        session = await app.open_session(session.id)
        with self.assertRaisesRegex(RuntimeError, "Resolve pending work"):
            await session.enable_team()
        self.assertFalse((app.workspace / "check.txt").exists())
        app.frontend.request = AsyncMock(return_value=[{"type": "allow_once"}])
        result = await session.resume_pending()
        self.assertEqual(result.rubric_status, "satisfied")
        self.assertEqual(evaluations, ["Exists"])
        self.assertEqual((app.workspace / "check.txt").read_text(), "ok")
        self.assertEqual(session.record[f"current_{kind}"], document)
        await session.prompt("Thanks")
        self.assertEqual(evaluations, ["Exists"])

    async def test_abandon_goal_preparation_preserves_the_retained_plan_and_act_thread(self):
        async def model(messages):
            if inputs(messages)[-1] in {"New instructions", "Act baseline"}:
                return answer("Act accepted")
            raise RuntimeError("planning provider failure")

        app = await self.start(model)
        session = await app.open_session()
        await session.prompt("Act baseline")
        plan = plan_artifact(
            plan_id="old-plan", title="Retained Plan", objective="Preserve earlier work",
            context_and_constraints="Keep the Plan", key_changes=["One change"], test_plan=["Verify it"],
            assumptions=["Preserve the existing Plan"], success_criteria="Done",
        )
        replace_current_plan(session.record, plan)
        await session.persist_graph_state()
        act = await session.agent.aget_state(config(session))
        await session.begin_goal("An unfinished Goal")
        goal_thread_id = session.mode["goal_staging"]["thread_id"]
        goal_config = {"configurable": {"thread_id": goal_thread_id}}
        with self.assertRaisesRegex(RuntimeError, "planning provider failure"):
            await session.prompt("An unfinished Goal")
        self.assertEqual(session.recovery["thread_id"], goal_thread_id)
        self.assertTrue((await session.plan_agent.aget_state(goal_config)).next)

        self.assertTrue(await session.abandon_pending())
        self.assertEqual(checkpoint_id(await session.agent.aget_state(config(session))), checkpoint_id(act))
        self.assertFalse((await session.plan_agent.aget_state(goal_config)).next)
        self.assertIsNone(session.mode["goal_staging"])
        self.assertEqual(session.record["current_plan"], plan)
        self.assertIsNone(session.record["current_goal"])
        self.assertEqual((await session.prompt("New instructions")).final_text, "Act accepted")

    async def test_recovery_failure_remains_blocked_across_restart(self):
        async def model(messages):
            return answer("", {"name": "ask_user", "id": "ask",
                               "args": {"question": "Choose", "options": ["One", "Two"]}})

        app = await self.start(model)
        session = await app.open_session()
        with self.assertRaises(AssertionError):
            await bounded(session.prompt("Request input"))
        native_update = session.agent.aupdate_state
        entered = asyncio.Event()
        release = asyncio.Event()

        async def fail_tool_writer(config, values, *, as_node):
            if as_node == "tools":
                entered.set()
                await release.wait()
                raise OSError("fixture writer unavailable")
            return await native_update(config, values, as_node=as_node)

        with patch.object(session.agent, "aupdate_state", side_effect=fail_tool_writer):
            recovery = asyncio.create_task(session.abandon_pending())
            try:
                await bounded(entered.wait())
                with self.assertRaisesRegex(RuntimeError, "active operation"):
                    await session.abandon_pending()
                with self.assertRaises(RuntimeError):
                    await session.continue_incomplete()
                with self.assertRaises(RuntimeError):
                    await session.prompt("New task")
            finally:
                release.set()
                with self.assertRaisesRegex(OSError, "fixture writer unavailable"):
                    await bounded(recovery)

        snapshot = await session.agent.aget_state(config(session))
        self.assertFalse(snapshot.next)
        self.assertEqual(session.pending_recovery, "abandon")
        fresh = await self.restart(app)
        reopened = await fresh.open_session(session.id)
        self.assertEqual(reopened.pending_recovery, "abandon")
        self.assertEqual(checkpoint_id(await reopened.agent.aget_state(config(reopened))), checkpoint_id(snapshot))
        with self.assertRaisesRegex(RuntimeError, "/recover"):
            await reopened.prompt("New task")
        self.assertTrue(await bounded(reopened.abandon_pending()))
        self.assertIsNone(reopened.recovery)

    async def test_healthy_session_is_a_no_op(self):
        async def model(messages):
            return answer("Done")

        app = await self.start(model)
        session = await app.open_session()
        await session.prompt("Previous work")
        before = await session.agent.aget_state(config(session))
        self.assertFalse(await session.abandon_pending())
        self.assertEqual(checkpoint_id(await session.agent.aget_state(config(session))), checkpoint_id(before))
