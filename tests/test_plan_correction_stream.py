"""Exercise consecutive response-status retries through the production Plan session."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import Field

from agent.middleware.mode_transition import MODE_NOTICES, MODE_TRANSITION_SOURCE
from config.metadata import ModelMetadata
from config.settings import normalize_settings
from mira import MiraApplication
from mira.api import ArtifactReviewRequest, InformationEvent, MessageEvent, ToolEvent
from core.execution.turns import plan_thread_id
from tests.test_checkpoint import BindableFakeMessagesListChatModel


class RecordingPlanModel(BindableFakeMessagesListChatModel):
    requests: list[list[BaseMessage]] = Field(default_factory=list)
    replies: list[AIMessage] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if len(self.requests) == len(self.responses):
            raise AssertionError("Unexpected Plan model invocation")
        self.requests.append(list(messages))
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        self.replies.append(result.generations[0].message)
        return result


class PlanFrontend:
    def __init__(self):
        self.events = []
        self.reviews = []

    def emit(self, event):
        self.events.append(event)

    async def request(self, request):
        if not isinstance(request, ArtifactReviewRequest) or request.artifact_type != "plan":
            raise AssertionError(f"Unexpected frontend request {request}")
        self.reviews.append(request)
        return {"action": "close"}


class PlanCorrectionStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_retries_then_prepare_and_finalize(self):
        for content, visible in (
            ("", []),
            ([{"type": "reasoning", "reasoning": "Think through the Plan."}],
             [("reasoning", "Think through the Plan.")]),
            ("The Plan is ready.", [("content", "The Plan is ready.")]),
        ):
            with self.subTest(content=content):
                await self.exercise_retries(content, visible)

    async def exercise_retries(self, content, visible):
        prompt = "Prepare a Plan to improve test coverage."
        criteria = "- Cover both response retries."
        scripted = [
            AIMessage("Ready to prepare.\nRESPONSE_STATUS: READY_TO_PREPARE_PLAN", id="proposal"),
            AIMessage(content=content, id="first-retry"),
            AIMessage("", id="prepared", tool_calls=[{
                "name": "prepare_plan", "args": {"objective": prompt}, "id": "prepare-call",
            }]),
            AIMessage("", id="finalized", tool_calls=[{
                "name": "finalize_plan", "args": {
                    "title": "Improve test coverage",
                    "key_changes": ["Cover the correction path."],
                    "test_plan": ["Run the focused Plan tests."],
                    "assumptions": [],
                }, "id": "finalize-call",
            }]),
        ]
        model = RecordingPlanModel(responses=scripted)
        frontend = PlanFrontend()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("agent.llm.active_model_issues", return_value=[]),
            patch("agent.llm.get_llm", return_value=model),
            patch("agent.factory.get_llm", return_value=model),
            patch("agent.llm.get_model_name", return_value="test"),
            patch("config.metadata.infer_model_metadata", AsyncMock(
                return_value=ModelMetadata(context_tokens=32768),
            )),
            patch("agent.planning.criteria.SuccessCriteriaService.generate", AsyncMock(
                return_value=criteria,
            )) as generate_criteria,
        ):
            root = Path(directory)
            app = await MiraApplication.start(workspace=root, config={
                "session_dir": str(root / ".mira" / "_sessions"),
                "settings": normalize_settings({}),
                "settings_valid": True,
                "llm_direct": False,
            }, frontend=frontend)
            try:
                session = await app.open_session()
                await session.set_mode("plan")
                result = await asyncio.wait_for(session.prompt(prompt), timeout=12)
                record = app.store.load(session.id, resume=False, workspace=root)
                checkpoint = await session.plan_agent.aget_state({
                    "configurable": {"thread_id": plan_thread_id(session.record)},
                })
            finally:
                await app.shutdown()

        self.assertEqual(len(model.requests), 4)
        self.assertEqual(model.replies, scripted)
        self.assertEqual(checkpoint.next, ())
        self.assertEqual([m for m in checkpoint.values["messages"] if isinstance(m, AIMessage)], scripted)
        self.assertEqual(checkpoint.values["_correction_retries"], {})
        self.assertEqual(checkpoint.values["_correction_pending"], {})

        histories = [[m for m in request if not isinstance(m, SystemMessage)] for request in model.requests]
        notice, user = histories[0]
        self.assertIsInstance(notice, HumanMessage)
        self.assertEqual(notice.name, MODE_TRANSITION_SOURCE)
        self.assertEqual(notice.content, MODE_NOTICES["plan"])
        self.assertIsInstance(user, HumanMessage)
        self.assertEqual(user.content, prompt)
        self.assertEqual(histories[1], [notice, user, scripted[0]])
        self.assertEqual(histories[2], [notice, user, *scripted[:2]])
        self.assertEqual(histories[3][:-1], [notice, user, *scripted[:3]])
        prepared_result = histories[3][-1]
        self.assertIsInstance(prepared_result, ToolMessage)
        self.assertEqual(prepared_result.tool_call_id, "prepare-call")
        self.assertIn(criteria, prepared_result.content)
        generate_criteria.assert_awaited_once()
        self.assertEqual(result.tool_calls, ["prepare_plan", "finalize_plan"])
        self.assertEqual(result.formal_review["action"], "close")
        review, = frontend.reviews
        self.assertEqual(review.artifact["success_criteria"], criteria)
        self.assertEqual(record["current_plan"]["title"], "Improve test coverage")

        events = record["events"]
        corrections = [event for event in events if event["type"] == "correction"]
        self.assertEqual([(e["attempt"], e["max_retries"], e["exhausted"], e["failed_check"])
                          for e in corrections], [
            (1, 2, False, "RESPONSE_STATUS: READY_TO_PREPARE_PLAN was declared, but prepare_plan was not called."),
            (2, 2, False, "The response did not end with exactly one valid terminal RESPONSE_STATUS line for Plan research."),
        ])
        first, second = corrections
        self.assertEqual([e["protocol"] for e in corrections], ["plan_response_status"] * 2)
        for index, request in enumerate(model.requests):
            system = "\n".join(m.text for m in request if isinstance(m, SystemMessage))
            for retry_index, correction in enumerate(corrections, start=1):
                self.assertEqual(system.count(correction["retry_prompt"]), int(index == retry_index))

        between = events[events.index(first) + 1:events.index(second)]
        self.assertEqual([(e["type"], e["text"]) for e in between], [
            ("assistant" if phase == "content" else phase, text) for phase, text in visible
        ])
        live = frontend.events
        live_corrections = [e for e in live if isinstance(e, InformationEvent) and e.kind == "correction"]
        self.assertEqual([e.correction["attempt"] for e in live_corrections], [1, 2])
        first_live, second_live = live_corrections
        live_between = live[live.index(first_live) + 1:live.index(second_live)]
        self.assertEqual([(e.phase, e.text) for e in live_between
                          if isinstance(e, MessageEvent) and e.phase in {"content", "reasoning"}], visible)
        self.assertFalse(any(isinstance(e, ToolEvent) for e in live_between))
        finished, = [e for e in live_between if isinstance(e, MessageEvent) and e.phase == "end"]
        self.assertTrue(finished.message_id.startswith("first-retry"))
