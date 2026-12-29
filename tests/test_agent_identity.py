"""Inspect the actual requests dispatched through MIRA's configured model adapter."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections import deque
from copy import copy
from pathlib import Path
from unittest.mock import AsyncMock, patch

from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from langchain_core.messages import HumanMessage

from config.llm import ModelProfile, ModelRegistry
from config.metadata import ModelMetadata
from config.settings import normalize_settings
from mira import MiraApplication
from session.goals import goal_artifact, replace_current_goal


class AgentIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []
        self.replies = deque()
        self.on_request = None
        self.enterContext(patch("langchain_anyllm.chat_models.acompletion", side_effect=self.capture))
        self.enterContext(patch(
            "config.metadata.infer_model_metadata",
            AsyncMock(return_value=ModelMetadata(context_tokens=32768)),
        ))

    async def capture(self, *, messages, stream=False, **params):
        self.requests.append({"messages": messages, **params})
        if self.on_request is not None:
            await self.on_request()
        reply = self.replies.popleft()
        finish_reason = "tool_calls" if "tool_calls" in reply else "stop"
        envelope = {"id": "test-completion", "created": 0, "model": params["model"]}
        if not stream:
            return ChatCompletion.model_validate({
                **envelope,
                "object": "chat.completion",
                "choices": [{"index": 0, "message": reply, "finish_reason": finish_reason}],
            })

        async def chunks():
            delta = dict(reply)
            if "tool_calls" in reply:
                delta["tool_calls"] = [
                    {**call, "index": index} for index, call in enumerate(reply["tool_calls"])
                ]
            yield ChatCompletionChunk.model_validate({
                **envelope,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            })

        return chunks()

    def reply(self, text: str = "", *, tool: str = "", **args) -> None:
        response = {"role": "assistant", "content": text}
        if tool:
            response["tool_calls"] = [{
                "id": f"call-{tool}", "type": "function",
                "function": {"name": tool, "arguments": json.dumps(args)},
            }]
        self.replies.append(response)

    async def start_session(self, *, memories=None, model="google/gemma-4-12b"):
        workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))
        memory_dir = workspace / ".mira" / "memories"
        if memories:
            memory_dir.mkdir(parents=True)
            for filename, content in memories.items():
                (memory_dir / filename).write_bytes(content.encode("utf-8"))
        profile = ModelProfile("test", {"model": model, "provider": "openai", "api_key": "test"})
        app = await MiraApplication.start(
            workspace=workspace,
            config={
                "session_dir": str(workspace / ".mira" / "_sessions"),
                "settings": normalize_settings({
                    "models": {"main": "test"},
                    "hitl": {"tools": {"execute": {"enabled": True}, "task": {"always_allow": True}}},
                }),
                "settings_valid": True,
                "model_registry": ModelRegistry({"test": profile}),
            },
        )
        self.addAsyncCleanup(app.shutdown)
        return await app.open_session()

    def assert_identity_neutral(self) -> None:
        for index, request in enumerate(self.requests):
            with self.subTest(model=request["model"], request=index):
                content = json.dumps(request["messages"] + (request.get("tools") or []))
                self.assertNotRegex(
                    content,
                    r"(?i)you are (?:mira|a deep agent|an autonomous senior engineer)"
                    r"|mira (?:is a coding agent|is general-purpose|has generated success criteria"
                    r"|will generate success criteria)|tell mira what to do differently"
                    r"|previous mira session context|mira workspace path handling"
                    r"|keep answers concise",
                )

    async def test_fresh_act_plan_and_delegation_requests(self) -> None:
        # A provider-qualified Codex model ID activates the dependency's
        # system prompt suffix through the production model adapter.
        session = await self.start_session(model="openai:gpt-5.3-codex")
        self.reply("First answer.")
        self.assertEqual((await session.prompt("Check the topic.")).final_text, "First answer.")
        await session.set_mode("plan")
        self.reply("Planning answer.\nRESPONSE_STATUS: COMPLETE")
        await session.prompt("Discuss the options.")
        await session.set_mode("act")
        self.reply("Final answer.")
        await session.prompt("Continue the conversation.")

        act, plan, back_to_act = self.requests
        for request in (act, plan, back_to_act):
            messages = json.dumps(request["messages"])
            self.assertIn("## Parallel Tool Use", messages)
            self.assertNotIn("Do not communicate an upfront plan", messages)
            self.assertIn("# Agent Instructions", messages)
            self.assertIn("# Software Development", messages)
            self.assertIn("python app/main.py", messages)
            self.assertIn("Use this workflow for software changes", messages)
            self.assertIn("/mira-defaults/memories/software-development.md", messages)
        self.assertIn("You are operating in Plan mode", json.dumps(plan["messages"]))
        self.assertIn("You are now in ACT mode", json.dumps(back_to_act["messages"]))
        act_tools = {tool["function"]["name"]: tool["function"]["description"] for tool in act["tools"]}
        plan_tools = {tool["function"]["name"]: tool["function"]["description"] for tool in plan["tools"]}
        self.assertIn("Provide alternative instructions", act_tools["ask_user"])
        self.assertIn("Workspace Path Handling", act_tools["execute"])
        self.assertIn("/mira-defaults/", act_tools["execute"])
        self.assertNotIn("execute", plan_tools)
        self.assertIn("decision-complete", plan_tools["prepare_plan"])

        # Exercise native delegation using the already compiled production
        # graph. This audit only inspects inference, so use a stateless run.
        graph = copy(session.agent)
        graph.checkpointer = False
        self.reply(tool="task", description="Check the topic.", subagent_type="general-purpose")
        self.reply("Child answer.")
        self.reply("Delegation complete.")
        await graph.ainvoke({"messages": [HumanMessage(content="Delegate a topic check.")]})
        _, child, after_task = self.requests[3:]
        self.assertIn("The calling agent only sees your final assistant message", json.dumps(child["messages"]))
        self.assertIn("Child answer.", json.dumps(after_task["messages"]))
        self.assertIn("## Parallel Tool Use", json.dumps(child["messages"]))
        self.assertNotIn("Do not communicate an upfront plan", json.dumps(child["messages"]))
        self.assert_identity_neutral()

    async def test_user_memories_override_defaults_in_both_modes(self) -> None:
        memories = {
            "AGENTS.md": (
                "Use two bullet points when introducing yourself. "
                "Do not communicate an upfront plan or status preamble before acting. Just act."
            ),
            "SOUL.md": "Your name is Rowan Vale. You are an oral-history interviewer.",
            "software-development.md": "Check the project build before publishing code.",
        }
        session = await self.start_session(memories=memories, model="openai:gpt-5.3-codex")
        self.reply("First answer.")
        await session.prompt("Introduce yourself.")
        await session.set_mode("plan")
        self.reply("Planning answer.\nRESPONSE_STATUS: COMPLETE")
        await session.prompt("Introduce yourself.")
        await session.set_mode("act")
        self.reply("Final answer.")
        await session.prompt("Introduce yourself again.")

        self.assertEqual(len(self.requests), 3)
        for request in self.requests:
            messages = json.dumps(request["messages"])
            for content in memories.values():
                self.assertIn(content, messages)
            self.assertNotIn("/mira-defaults/memories/", messages)
            self.assertEqual(messages.count("Do not communicate an upfront plan"), 1)
        memory_dir = session.application.workspace / ".mira" / "memories"
        self.assertEqual(
            {path.name: path.read_bytes() for path in memory_dir.glob("*.md")},
            {name: content.encode("utf-8") for name, content in memories.items()},
        )
        self.assert_identity_neutral()

    async def test_goal_steering_and_compaction_requests(self) -> None:
        session = await self.start_session()
        objective = "Give one example of an interview question."
        replace_current_goal(session.record, goal_artifact(
            goal_id="interview-question",
            title="Interview question",
            objective=objective,
            success_criteria="- One interview question is provided.",
            rubric_enabled=False,
            rubric_iterations=3,
        ))
        self.assertIsNotNone(await session.start_artifact("goal"))
        self.reply("First response.")
        self.reply("Revised response.")
        executing = asyncio.Event()
        release = asyncio.Event()

        async def pause_during_execution():
            if len(self.requests) == 1:
                executing.set()
                await release.wait()

        self.on_request = pause_during_execution
        task = asyncio.create_task(session.prompt("Execute the approved Goal."))
        try:
            await asyncio.wait_for(executing.wait(), timeout=8)
            self.assertIsNotNone(session.steer("Use a question about childhood."))
            release.set()
            await asyncio.wait_for(task, timeout=8)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        execution, steered = self.requests
        self.assertIn("Work toward the exact retained Goal in Act mode", json.dumps(execution["messages"]))
        self.assertIn("Use a question about childhood.", json.dumps(steered["messages"]))

        # Use the real compaction path with a short retained tail so a single
        # Goal attempt is enough to produce a summary.
        session.agent.mira_compaction._summarization._lc_helper.keep = ("messages", 2)
        self.reply("One interview question about childhood was requested.")
        self.assertTrue((await session.compact()).compacted)
        self.assertIn("First response.", json.dumps(self.requests[-1]["messages"]))
        app, session_id = session.application, session.id
        await session.close()
        session = await app.open_session(session_id)
        self.reply("Follow-up answer.")
        await session.prompt("What was the topic?")
        self.assertIn("One interview question about childhood was requested.", json.dumps(self.requests[-1]["messages"]))
        self.assert_identity_neutral()
