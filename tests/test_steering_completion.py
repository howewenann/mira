"""Deterministic completion boundaries in MIRA's production agent graphs."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from deepagents.middleware.rubric import GraderResponse
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command, interrupt

from agent.execution.context import MiraContext
from agent.execution.steering import STEERING_NOTICE, SteeringRouter
from agent.factory import build_agent, build_plan_agent
from agent.middleware.correction import CorrectionMiddleware
from agent.middleware.steering import SteeringMiddleware
from agent.planning.response_status import PlanningResponseStatusRule
from agent.resources.builder import build_resources
from agent.rubric.middleware import MiraRubricMiddleware
from config.settings import normalize_settings
from session.checkpoint import make_checkpointer
from tests.test_checkpoint import Finding
from tests.test_steering import GatedModel, thread_config


def tool_call(name, args=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": name}])


def recorded_model(*responses, on_request=None):
    requests = []

    async def record(messages):
        requests.append(list(messages))
        if on_request is not None:
            await on_request(messages)

    return GatedModel(responses=list(responses), on_request=record), requests


class SteeringCompletionTests(unittest.IsolatedAsyncioTestCase):
    def build(self, model, *, settings=None, child=None, tools=(), planning=False):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = {"settings": normalize_settings({
            "hitl": {"tools": {"task": {"always_allow": True}}}, **(settings or {}),
        })}
        resources = build_resources(workspace, settings=config["settings"], config=config)
        resources.tools.extend(tools)
        if child is not None:
            resources.subagents.append({"name": "worker", "description": "Test worker", **child})
        factory = build_plan_agent if planning else build_agent
        with patch("agent.factory.get_llm", return_value=model), patch(
            "agent.factory.get_rubric_model_name", return_value="test",
        ):
            return factory(config, workspace, make_checkpointer(), resources=resources)

    async def invoke(self, graph, router, **state):
        config = thread_config(self.id())
        context = replace(graph.mira_context_factory(), steering=router)
        result = await asyncio.wait_for(graph.ainvoke(
            {"messages": [HumanMessage("Begin", id="user")], **state}, config, context=context,
        ), timeout=8)
        snapshot = await graph.aget_state(config)
        self.assertEqual(snapshot.next, ())
        self.assertEqual(snapshot.values["messages"], result["messages"])
        return result

    async def test_main_and_native_child_accept_both_late_boundaries(self):
        for child in (False, True):
            for boundary in ("after_model", "after_agent", None):
                with self.subTest(child=child, boundary=boundary):
                    await self.exercise_boundary(child, boundary)

    async def exercise_boundary(self, child, boundary):
        statuses, notices, accepted, final_messages = [], [], [], []
        tool_runs = 0

        @tool
        async def lookup() -> str:
            """Return the original tool result."""
            nonlocal tool_runs
            tool_runs += 1
            return "lookup result"

        def record_status(message, status):
            if STEERING_NOTICE in message.additional_kwargs:
                notices.append((message, status, len(requests)))
            else:
                statuses.append((message.id, status))

        router = SteeringRouter(on_child_status=lambda _, message, status: record_status(message, status))
        router.open("", record_status)
        replies = [tool_call("lookup"), AIMessage("Provisional.", id="provisional")]
        if boundary is not None:
            replies.append(AIMessage("Steered."))
        worker, requests = recorded_model(*replies)
        after_model = SteeringMiddleware.aafter_model
        after_agent = SteeringMiddleware.aafter_agent

        def submit(inbox):
            accepted.extend(inbox.submit(text) for text in ("First late instruction", "Second late instruction"))
            self.assertNotIn(None, accepted)

        async def observe_model(middleware, state, runtime):
            result = await after_model(middleware, state, runtime)
            inbox = middleware._inbox(runtime)
            if (boundary == "after_model" and bool(inbox.namespace) == child
                    and state["messages"][-1].id == "provisional"):
                self.assertIsNone((result or {}).get("jump_to"))
                submit(inbox)
            return result

        async def observe_agent(middleware, state, runtime):
            inbox = middleware._inbox(runtime)
            target = bool(inbox.namespace) == child
            if target and boundary == "after_agent" and not accepted:
                submit(inbox)
            result = await after_agent(middleware, state, runtime)
            if target and (result or {}).get("jump_to") == "model":
                self.assertTrue(inbox.active)
                self.assertEqual(notices, [])
            elif target:
                self.assertFalse(inbox.active)
                self.assertIsNone(inbox.submit("Past the final acceptance boundary"))
                final_messages.extend(state["messages"])
            return result

        with (
            patch.object(SteeringMiddleware, "aafter_model", observe_model),
            patch.object(SteeringMiddleware, "aafter_agent", observe_agent),
        ):
            if child:
                parent, parent_requests = recorded_model(
                    tool_call("task", {"subagent_type": "worker", "description": "Child task"}),
                    AIMessage("Parent done."),
                )
                graph = self.build(parent, child={"model": worker, "tools": [lookup]})
            else:
                graph = self.build(worker, tools=[lookup])
            result = await self.invoke(graph, router)

        self.assertEqual(tool_runs, 1)
        extra_call = int(boundary is not None)
        self.assertEqual(len(requests), 2 + extra_call)
        self.assertEqual(len(accepted), 2 * extra_call)
        self.assertEqual(statuses, [(i, "pending") for i in accepted] + [(i, "incorporated") for i in accepted])
        for history in (requests[-1], final_messages):
            self.assertEqual([m.id for m in history if m.id in accepted], accepted)
            tool_result, = [m for m in history if isinstance(m, ToolMessage)]
            self.assertEqual(tool_result.content, "lookup result")
            self.assertEqual(tool_result.tool_call_id, "lookup")
            self.assertEqual(sum(isinstance(m, HumanMessage) and m.content == ("Child task" if child else "Begin")
                                 for m in history), 1)
        if accepted:
            self.assertFalse(any(m.id in accepted for request in requests[:-1] for m in request))
            self.assertTrue(any(m.id == "provisional" for m in requests[-1]))
        if child and accepted:
            notice, = [m for m in parent_requests[-1] if STEERING_NOTICE in m.additional_kwargs]
            self.assertIn("First late instruction\n\nSecond late instruction", notice.content)
            self.assertEqual(notices, [(notice, "pending", 3), (notice, "incorporated", 3)])
            self.assertFalse(any(m.id in accepted for m in result["messages"]))
            parent_result, = [m for m in parent_requests[-1] if isinstance(m, ToolMessage)]
            self.assertIn("Steered.", parent_result.content)
        else:
            self.assertEqual(notices, [])
        if not child:
            self.assertEqual(result["messages"], final_messages)

    async def test_plan_and_goal_prodding_keep_the_inbox_open(self):
        for workflow in ("plan", "goal"):
            with self.subTest(workflow=workflow):
                router = SteeringRouter()
                inbox = router.open("", lambda *_: None)
                accepted = []

                async def steer_during_retry(messages):
                    if any(m.id == "provisional" for m in messages) and not accepted:
                        self.assertTrue(inbox.active)
                        accepted.append(inbox.submit("Additional research context"))
                        self.assertIsNotNone(accepted[0])

                model, requests = recorded_model(
                    AIMessage("Need research.\nRESPONSE_STATUS: NEEDS_RESEARCH", id="provisional"),
                    AIMessage("Response.\nRESPONSE_STATUS: COMPLETE"),
                    AIMessage("Revised response.\nRESPONSE_STATUS: COMPLETE"),
                    on_request=steer_during_retry,
                )
                graph = self.build(model, planning=True)
                await self.invoke(graph, router, planning_stage=f"{workflow}_research")
                self.assertEqual(len(requests), 3)
                self.assertIn("Perform that research now", requests[1][0].text)
                self.assertEqual([m.id for m in requests[2] if m.id in accepted], accepted)
                self.assertFalse(inbox.active)

    async def test_owned_raw_compiled_and_forked_workers_run_correction_before_steering(self):
        for construction in ("raw", "compiled", "fork"):
            with self.subTest(construction=construction):
                router = SteeringRouter(on_child_status=lambda *_: None)
                router.open("", lambda *_: None)
                accepted = []

                async def steer_during_retry(messages):
                    if any(m.id == "provisional" for m in messages) and not accepted:
                        scope, = [scope for scope in router.scopes() if scope]
                        inbox = router.inbox(scope)
                        self.assertTrue(inbox.active)
                        accepted.append(inbox.submit("Worker revision context"))
                        self.assertIsNotNone(accepted[0])

                worker, requests = recorded_model(
                    AIMessage("Need research.\nRESPONSE_STATUS: NEEDS_RESEARCH", id="provisional"),
                    AIMessage("Response.\nRESPONSE_STATUS: COMPLETE"),
                    AIMessage("Revised response.\nRESPONSE_STATUS: COMPLETE"),
                    on_request=steer_during_retry,
                )
                parent, parent_requests = recorded_model(
                    tool_call("task", {"subagent_type": "worker", "description": "Child task"}),
                    AIMessage("Parent done."),
                )
                correction = CorrectionMiddleware(rules=(PlanningResponseStatusRule(workflow="plan"),))
                child = {"model": worker, "middleware": [correction, SteeringMiddleware()]}
                if construction == "fork":
                    child["mode"] = "fork"
                graph = self.build(parent, child=child, settings={"system": {"dynamic_subagents": {
                    "enabled": True, "response_schema": construction == "raw",
                }}})
                await self.invoke(graph, router)
                self.assertEqual(len(requests), 3)
                self.assertIn("Perform that research now", requests[1][0].text)
                self.assertEqual([m.id for m in requests[-1] if m.id in accepted], accepted)
                notice, = [m for m in parent_requests[-1] if STEERING_NOTICE in m.additional_kwargs]
                self.assertIn("Worker revision context", notice.content)
                self.assertTrue(all(not router.inbox(scope).active for scope in router.scopes()))

    async def test_rubric_continuation_delivers_pending_steering(self):
        statuses, accepted = [], []
        router = SteeringRouter()
        inbox = router.open("", lambda message, status: statuses.append((message.id, status)))
        model, requests = recorded_model(AIMessage("First answer."), AIMessage("Revised answer."))
        graph = self.build(model, settings={"system": {"rubric": {"enabled": True}}})

        async def grade(middleware, state, iteration, **kwargs):
            self.assertTrue(inbox.active)
            if iteration == 0:
                accepted.append(inbox.submit("Clarify the answer"))
                self.assertIsNotNone(accepted[0])
                return GraderResponse(result="needs_revision", explanation="Clarify.", criteria=[
                    {"name": "Clear answer", "passed": False, "gap": "More detail needed."},
                ])
            self.assertEqual([m.id for m in state["messages"] if m.id in accepted], accepted)
            return GraderResponse(result="satisfied", explanation="Clear.", criteria=[
                {"name": "Clear answer", "passed": True},
            ])

        with patch.object(MiraRubricMiddleware, "_agrade", grade):
            await self.invoke(graph, router, rubric="Clear answer")
        snapshot = await graph.aget_state(thread_config(self.id()))
        self.assertEqual(snapshot.values["_rubric_status"], "satisfied")
        self.assertEqual(len(requests), 2)
        identity, = accepted
        self.assertEqual([m.id for m in requests[1] if m.id == identity], accepted)
        self.assertEqual(statuses, [(identity, "pending"), (identity, "incorporated")])
        self.assertFalse(inbox.active)

    async def test_checkpointed_natural_stop_accepts_steering_after_cold_rubric_resume(self):
        model, requests = recorded_model(AIMessage("First answer."), AIMessage("Steered answer."))
        graph = self.build(model, settings={"system": {"rubric": {"enabled": True}}})
        config = thread_config(self.id())
        router = SteeringRouter()
        first_inbox = router.open("", lambda *_: None)
        statuses = []
        accepted = []

        async def grade(middleware, state, iteration, *, context):
            if len(requests) == 1:
                self.assertEqual(interrupt("Review the grade"), "approved")
                accepted.append(context.steering.inbox().submit("Accepted after checkpoint recovery"))
            return GraderResponse(result="satisfied", explanation="Clear.", criteria=[
                {"name": "Clear answer", "passed": True},
            ])

        with patch.object(MiraRubricMiddleware, "_agrade", grade):
            paused = await asyncio.wait_for(graph.ainvoke(
                {"messages": [HumanMessage("Begin")], "rubric": "Clear answer"}, config,
                context=replace(graph.mira_context_factory(), steering=router),
            ), timeout=8)
            review, = paused["__interrupt__"]
            self.assertEqual(review.value, "Review the grade")
            self.assertTrue(first_inbox.active)
            first_inbox.close()

            resumed = SteeringRouter()
            inbox = resumed.open("", lambda message, status: statuses.append((message.id, status)))
            completed = await asyncio.wait_for(graph.ainvoke(
                Command(resume="approved"), config,
                context=replace(graph.mira_context_factory(), steering=resumed),
            ), timeout=8)

        self.assertEqual(len(requests), 2)
        identity, = accepted
        self.assertIsNotNone(identity)
        self.assertEqual([m.id for m in requests[1] if m.id == identity], accepted)
        self.assertEqual(completed["messages"][-1].content, "Steered answer.")
        self.assertEqual(statuses, [(identity, "pending"), (identity, "incorporated")])
        self.assertFalse(inbox.active)
        snapshot = await graph.aget_state(config)
        self.assertEqual(snapshot.next, ())
        self.assertEqual(snapshot.values["_rubric_status"], "satisfied")

    async def test_structured_response_closes_without_a_second_model_call(self):
        statuses, accepted = [], []
        router = SteeringRouter()
        inbox = router.open("", lambda message, status: statuses.append((message.id, status)))

        async def submit_during_model(_):
            accepted.append(inbox.submit("Arrives during structured output"))

        model, requests = recorded_model(
            tool_call("Finding", {"summary": "Complete"}), on_request=submit_during_model,
        )
        graph = create_agent(
            model, context_schema=MiraContext, middleware=[SteeringMiddleware()],
            response_format=ToolStrategy(Finding), checkpointer=make_checkpointer(),
        )
        result = await asyncio.wait_for(graph.ainvoke(
            {"messages": [HumanMessage("Find a result")]}, thread_config(self.id()),
            context=MiraContext({}, {}, steering=router),
        ), timeout=8)
        self.assertEqual(result["structured_response"], Finding(summary="Complete"))
        self.assertEqual(len(requests), 1)
        identity, = accepted
        self.assertIsNotNone(identity)
        self.assertEqual(statuses, [(identity, "pending"), (identity, "undelivered")])
        self.assertIsNone(inbox.submit("After structured completion"))
