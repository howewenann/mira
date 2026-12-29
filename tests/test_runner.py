"""Tests for runtime event handling."""

from __future__ import annotations

import asyncio
import unittest
from contextlib import redirect_stdout
from io import StringIO
from typing import Any

from langchain.agents.middleware.summarization import DEFAULT_SUMMARY_PROMPT
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command, Interrupt

from agent.middleware.code_interpreter import EVAL_SUBAGENT_ROW_METADATA
from agent.middleware.compaction import (
    prepare_summarization_engine,
    sanitize_messages_for_archive,
)
from agent.middleware.context_report import ContextReportMiddleware
from agent.middleware import CORRECTION_EVENT, CORRECTION_SOURCE
from agent.planning.response_status import PLANNING_RESPONSE_STATUS_FAILURE
from core.context.observation import context_usage_scope
from core.execution import runner
from core.execution.inspection.live import LiveInspectionStore
from core.execution.inspection.subagents import SubagentInspectionCoordinator
from core.execution.streams.messages import CompactionObserver, consume_messages
from core.execution.streams.message_metadata import MessageInvocationMetadata, MessageInvocationMetadataTransformer
from core.execution.streams.output import final_text
from core.execution.streams.subagents import consume_subagent, consume_subagents
from core.execution.streams.tools import (
    CONTROL_TOOLS,
    consume_live_tool_errors,
    consume_tool_calls,
    render_projected_tool_errors,
    watch_tool_result,
)
from core.context.usage import usage_from_message, usage_from_output
from scripts.stream_smoke import raw_event_summary, sse_chunk_summary
from agent.resources.defaults.tools.ask_user import normalize_options
from ui.shared.interrupts import ASK_USER_OPEN_OPTION, ask_user_options, ask_user_question
from ui.terminal.renderer import Renderer
from ui.shared.terminal.colors import strip_ansi


class AsyncItems:
    """Async iterable test double for DeepAgents event streams."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    async def __aiter__(self) -> Any:
        for item in self.items:
            yield item


class DelayedAsyncItems(AsyncItems):
    """Async iterable that yields after a short delay."""

    def __init__(self, items: list[Any], delay: float = 0.01) -> None:
        super().__init__(items)
        self.delay = delay

    async def __aiter__(self) -> Any:
        await asyncio.sleep(self.delay)
        async for item in super().__aiter__():
            yield item


class GatedAsyncItems(AsyncItems):
    """Async iterable that pauses after an initial group of events."""

    def __init__(self, before: list[Any], after: list[Any]) -> None:
        super().__init__(before + after)
        self.before = before
        self.after = after
        self.reached_gate = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self) -> Any:
        for item in self.before:
            yield item
        self.reached_gate.set()
        await self.release.wait()
        for item in self.after:
            yield item


class StepwiseAsyncItems(AsyncItems):
    """Async iterable whose consumer must release each non-final item."""

    def __init__(self, items: list[Any]) -> None:
        super().__init__(items)
        self.reached: asyncio.Queue[int] = asyncio.Queue()
        self.releases = [asyncio.Event() for _ in items]

    async def __aiter__(self) -> Any:
        for index, item in enumerate(self.items):
            yield item
            if index == len(self.items) - 1:
                continue
            self.reached.put_nowait(index)
            await self.releases[index].wait()


COMPACTION_SUMMARY = """## SESSION INTENT
User requested a story.

## SUMMARY
The conversation was summarized.

## ARTIFACTS
None.

## NEXT STEPS
Await further instructions.
"""

SUMMARY_THEN_ANSWER = f"{COMPACTION_SUMMARY}\nThe rain tapped against the window."


class Message:
    """Fake streamed message containing optional tool calls."""

    def __init__(
        self,
        tool_calls: list[Any] | None = None,
        reasoning: Any | None = None,
        text: Any | None = None,
        additional_kwargs: dict[str, Any] | None = None,
        message_id: str = "",
        usage_metadata: dict[str, int] | None = None,
    ) -> None:
        self.tool_calls = tool_calls or []
        self.reasoning = reasoning
        self.text = text
        self.additional_kwargs = additional_kwargs or {}
        self.message_id = message_id
        self.usage_metadata = usage_metadata or {}


class CompactionMessage(Message):
    """Fake finalized summary message carrying DeepAgents source metadata."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["additional_kwargs"] = {"lc_source": "summarization"}
        super().__init__(*args, **kwargs)


class RawMessageStream:
    """Fake ChatModelStream exposing ordered raw protocol events."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        tool_calls: Any | None = None,
        *,
        message_id: str = "",
        additional_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.events = events
        self.text = AsyncItems([])
        self.reasoning = AsyncItems([])
        self.tool_calls = tool_calls or []
        self.message_id = message_id
        self.additional_kwargs = additional_kwargs or {}

    async def __aiter__(self) -> Any:
        for event in self.events:
            yield event


class CompactionRawMessageStream(RawMessageStream):
    """Fake raw summary stream carrying DeepAgents source metadata."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["additional_kwargs"] = {"lc_source": "summarization"}
        super().__init__(*args, **kwargs)


class OutputMessage:
    """Fake final message object that exposes a text attribute."""

    def __init__(self, text: str, usage_metadata: dict[str, int] | None = None) -> None:
        self.text = text
        self.usage_metadata = usage_metadata or {}


class ToolCall:
    """Fake tool call event with name, args, and output."""

    def __init__(self, name: str, args: dict[str, Any], output: Any, call_id: str = "") -> None:
        self.name = name
        self.args = args
        self.output = output
        self.id = call_id


class IncompleteToolCall(ToolCall):
    """Fake interrupted tool call whose output must not be awaited yet."""

    completed = False


class DocumentedToolCall:
    """Fake DeepAgents tool-call stream item using documented field names."""

    def __init__(
        self,
        tool_name: str,
        input: dict[str, Any],
        *,
        output_deltas: Any | None = None,
        output: Any | None = None,
        error: Any | None = None,
        call_id: str = "",
    ) -> None:
        self.tool_name = tool_name
        self.input = input
        self.output_deltas = output_deltas
        self.output = output
        self.error = error
        self.completed = True
        self.id = call_id


class SingleSubscriptionDeltas:
    """Async deltas stream that fails if subscribed more than once."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self.subscribers = 0

    async def __aiter__(self) -> Any:
        self.subscribers += 1
        if self.subscribers > 1:
            raise RuntimeError("StreamChannel already has a subscriber; use .atee(n) for fan-out.")
        for item in self.items:
            yield item


class DoubleSubscribeToolCall:
    """Tool call shaped like DeepAgents ToolCallStream."""

    def __init__(self) -> None:
        self.tool_name = "eval"
        self.input = {"code": "1 + 1"}
        self.output_deltas = SingleSubscriptionDeltas(["<stdout>ok</stdout>", "<result>2</result>"])
        self.output = None
        self.error = None
        self.completed = True
        self.id = "call-single"

    def __aiter__(self) -> Any:
        return self.output_deltas.__aiter__()


class BlockingOutput:
    """Awaitable test double that blocks until released."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.awaited = False

    def __await__(self) -> Any:
        return self._wait().__await__()

    async def _wait(self) -> str:
        self.awaited = True
        await self.release.wait()
        return "blocked task output"


class LiveToolCall:
    """Incomplete tool handle that becomes terminal when explicitly released."""

    def __init__(
        self,
        name: str,
        args: dict[str, Any],
        output: str,
        call_id: str,
        *,
        error: str = "",
    ) -> None:
        self.tool_name = name
        self.input = args
        self.id = call_id
        self.completed = False
        self.output: str | None = None
        self.error: str | None = None
        self.final_output = output
        self.final_error = error
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = False
        self.output_deltas = self._completion_stream()

    async def _completion_stream(self) -> Any:
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.completed = True
        if self.final_error:
            self.error = self.final_error
        else:
            self.output = self.final_output
        if False:
            yield ""


class FailingToolCall(LiveToolCall):
    """Tool handle whose completion subscription fails unexpectedly."""

    async def _completion_stream(self) -> Any:
        self.started.set()
        raise RuntimeError("broken completion channel")
        if False:
            yield ""


class OpenToolCalls:
    """Tool-call stream that remains open until cancelled or released."""

    def __init__(self, call: Any) -> None:
        self.call = call
        self.release = asyncio.Event()

    async def __aiter__(self) -> Any:
        yield self.call
        await self.release.wait()


class BlockingItems:
    """Empty async stream that holds an overall turn open."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()

    async def __aiter__(self) -> Any:
        self.started.set()
        await self.release.wait()
        if False:
            yield None


class AsyncToolCallList:
    """Tool call list that streams chunks before exposing finalized calls."""

    def __init__(self, calls: list[Any], chunks: list[Any] | None = None) -> None:
        self.calls = calls
        self.chunks = chunks or [{}]

    async def __aiter__(self) -> Any:
        for chunk in self.chunks:
            yield chunk

    def get(self) -> list[Any]:
        return self.calls


class AwaitableToolCallList(AsyncToolCallList):
    """Tool-call projection whose final empty value requires synchronization."""

    def get(self) -> Any:
        async def finalized() -> list[Any]:
            return self.calls

        return finalized()


class BlockingReasoning:
    """Reasoning stream that stays open until released."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    async def __aiter__(self) -> Any:
        yield "Thinking about delegation."
        await self.release.wait()


class Subagent:
    """Fake subagent with a final message shaped like DeepAgents output."""

    def __init__(
        self,
        name: str,
        tool_calls: list[ToolCall],
        task_input: str = "look around",
        path: list[str] | None = None,
    ) -> None:
        self.name = name
        self.task_input = task_input
        self.path = path or []
        self.tool_calls = AsyncItems(tool_calls)
        self.output = {
            "messages": [
                type("Message", (), {"text": tool_calls[-1].output if tool_calls else ""})()
            ]
        }


class ContentListSubagent:
    """Fake subagent whose final message stores text in LangChain content blocks."""

    name = "general-purpose [one]"
    task_input = "find dead code"

    def __init__(self, text: str) -> None:
        self.output = {"messages": [type("Message", (), {"content": [{"type": "text", "text": text}]})()]}


class HangingSubagent:
    """Subagent whose output runs until cancelled."""

    def __init__(self) -> None:
        self.name = "general-purpose [one]"
        self.task_input = "keep working"
        self.cancelled = False

    @property
    def output(self) -> Any:
        return self._wait()

    async def _wait(self) -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return ""


class RaisingSubagents:
    """Subagent stream that fails after starting one child."""

    def __init__(self, subagent: HangingSubagent) -> None:
        self.subagent = subagent

    async def __aiter__(self) -> Any:
        yield self.subagent
        await asyncio.sleep(0)
        raise RuntimeError("subagent stream failed")


class RecordingRenderer:
    """Renderer double that records high-level events."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def reasoning_delta(self, value: str) -> None:
        self.events.append(("reasoning", value))

    def discard_reasoning(self) -> None:
        self.events.append(("discard_reasoning",))

    def text_delta(self, value: str) -> None:
        self.events.append(("text", value))

    def model_activity(self) -> None:
        self.events.append(("model_activity",))

    def tool_call_delta(self, name: str, args: Any, call_id: str = "") -> None:
        self.events.append(("tool_call_delta", name, args, call_id))

    def delegation_delta(self, calls: list[dict[str, Any]]) -> None:
        self.events.append(("delegation_delta", calls))

    def tool_call(self, name: str, args: Any, call_id: str = "") -> None:
        self.events.append(("tool_call", name, args, call_id))

    def tool_call_updated(self, name: str, args: Any, call_id: str = "") -> None:
        self.events.append(("tool_call_updated", name, args, call_id))

    def tool_call_approval_resolved(self, name: str, call_id: str = "") -> None:
        self.events.append(("tool_call_approval_resolved", name, call_id))

    def recovered_tool_call(self, name: str, args: Any, call_id: str = "") -> None:
        self.events.append(("tool_call", name, args, call_id))

    def tool_result(self, name: str, result: str, call_id: str = "") -> None:
        self.events.append(("tool_result", name, result, call_id))

    def completed_tool_result(self, name: str, result: str, call_id: str = "") -> None:
        self.events.append(("tool_result", name, result, call_id))

    def completed_tool_error(self, name: str, error: str, call_id: str = "") -> None:
        self.events.append(("tool_error", name, error, call_id))

    def recovered_tool_error(self, name: str, error: str, call_id: str = "") -> None:
        self.events.append(("tool_error", name, error, call_id))

    def delegation_started(self, calls: list[dict[str, Any]]) -> None:
        self.events.append(("delegation_started", calls))

    def compaction_started(self) -> None:
        self.events.append(("compaction_started",))

    def compaction_finished(self) -> None:
        self.events.append(("compaction_finished",))

    def subagent_label(self, subagent: Any) -> str:
        return subagent.name

    def subagent_started(self, name: str, task_input: str = "", *, origin: str = "") -> None:
        event = ("subagent_started", name, task_input)
        if origin:
            event = (*event, origin)
        self.events.append(event)

    def subagent_request_updated(self, name: str, task_input: str) -> None:
        self.events.append(("subagent_request_updated", name, task_input))

    def subagent_finished(self, name: str, result: str = "") -> None:
        self.events.append(("subagent_finished", name, result))

    def subagents_cancelled(self) -> None:
        self.events.append(("subagents_cancelled",))

    def system_message(self, text: str, *, kind: str = "system") -> None:
        self.events.append(("system_message", kind, text))

    def correction(self, event: dict[str, Any], *, created_at: str = "") -> None:
        self.events.append(("correction", event, created_at))


class RunTurnRenderer(RecordingRenderer):
    """Renderer double with approval support for full run-turn tests."""

    def __init__(self, decisions: list[dict[str, Any]] | None = None, ask_user_answer: str = "Use B") -> None:
        super().__init__()
        self.decisions = decisions or [{"type": "approve"}]
        self.approvals: list[list[Any]] = []
        self.ask_user_answer = ask_user_answer
        self.ask_user_prompts: list[Any] = []
        self.plan_prompts: list[Any] = []

    def finish_main(self) -> None:
        self.events.append(("finish_main",))

    async def ask_approvals(self, interrupts: list[Any]) -> list[dict[str, Any]]:
        self.approvals.append(interrupts)
        self.events.append(("ask_approvals", interrupts))
        return self.decisions

    async def ask_user(self, interrupt: Any) -> str:
        self.ask_user_prompts.append(interrupt)
        self.events.append(("ask_user", interrupt))
        return self.ask_user_answer

    async def finalize_plan(self, interrupt: Any) -> dict[str, str]:
        self.plan_prompts.append(interrupt)
        self.events.append(("finalize_plan", interrupt))
        return {"action": "close"}

    async def finalize_goal(self, interrupt: Any) -> dict[str, str]:
        self.events.append(("finalize_goal", interrupt))
        return {"action": "close"}

    async def show_plan(self, interrupt: Any) -> str:
        self.events.append(("show_plan", interrupt))
        return "Current Plan rendered."

    async def show_goal(self, interrupt: Any) -> str:
        self.events.append(("show_goal", interrupt))
        return "Current Goal rendered."

    def rubric_evaluation_started(self, run_id: str, pass_number: int, max_iterations: int) -> None:
        self.events.append(("rubric_started", run_id, pass_number, max_iterations))

    def rubric_evaluation_finished(self, evaluation: dict[str, Any], max_iterations: int) -> None:
        self.events.append(("rubric_finished", evaluation, max_iterations))

    def rubric_evaluation_status(
        self,
        run_id: str,
        pass_number: int,
        status: str,
        max_iterations: int,
    ) -> None:
        self.events.append(("rubric_status", run_id, pass_number, status, max_iterations))


class FakeStream:
    """Fake DeepAgents stream with the channels the runner consumes."""

    def __init__(
        self,
        output: Any = None,
        interrupts: list[Any] | None = None,
        tool_calls: list[Any] | None = None,
        custom_events: list[Any] | None = None,
        raw_events: Any | None = None,
    ) -> None:
        self.messages = AsyncItems([])
        self.tool_calls = AsyncItems(tool_calls or [])
        self.subagents = AsyncItems([])
        self.custom = AsyncItems(custom_events or [])
        self.output_value = output or {}
        self.interrupt_values = interrupts or []
        self.raw_events = raw_events or AsyncItems([])

    def __aiter__(self) -> Any:
        return self.raw_events.__aiter__()

    async def output(self) -> Any:
        return self.output_value

    def interrupts(self) -> list[Any]:
        return self.interrupt_values


class FakeAgent:
    """Fake agent that returns prebuilt streams for each invocation."""

    def __init__(self, streams: list[FakeStream]) -> None:
        self.streams = list(streams)
        self.payloads: list[Any] = []
        self.invocation_kwargs: list[dict[str, Any]] = []

    async def astream_events(self, payload: Any, config: dict[str, Any], version: str, **kwargs: Any) -> FakeStream:
        self.payloads.append(payload)
        self.invocation_kwargs.append(kwargs)
        return self.streams.pop(0)


def values_event(messages: list[Any], *, namespace: tuple[str, ...] = ()) -> dict[str, Any]:
    """Build one root v3 values event for live lifecycle tests."""
    return {
        "method": "values",
        "params": {"namespace": namespace, "data": {"messages": messages}},
    }


class FakeRubricAgent(FakeAgent):
    """Fake agent exposing the completed checkpoint values used by rubrics."""

    def __init__(self, streams: list[FakeStream], state: dict[str, Any]) -> None:
        super().__init__(streams)
        self.state = state

    async def aget_state(self, config: dict[str, Any]) -> Any:
        return type("Snapshot", (), {"values": self.state})()


class BrokenCheckpointAgent(FakeAgent):
    """Fake agent whose pre-turn checkpoint cannot be inspected."""

    async def aget_state(self, config: dict[str, Any]) -> Any:
        raise RuntimeError("checkpoint unavailable")


class FakeBackend:
    """Minimal backend used to prove runner tests do not execute fallbacks."""

    def __init__(self) -> None:
        self.writes: list[tuple[str, str]] = []
        self.commands: list[tuple[str, int | None]] = []

    def write(self, file_path: str, content: str) -> object:
        self.writes.append((file_path, content))
        return type("WriteResult", (), {"error": None})()

    def execute(self, command: str, *, timeout: int | None = None) -> object:
        self.commands.append((command, timeout))
        return type("ExecuteResult", (), {"output": "env list", "exit_code": 0, "truncated": False})()


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_hidden_compaction_callback_only_tracks_own_summaries(self):
        from unittest.mock import Mock

        renderer = Mock()
        observer = CompactionObserver(renderer, "main")
        metadata = {"thread_id": "main", "lc_source": "summarization"}
        for tags, meta in (([], metadata), (["nostream"], {"thread_id": "main"}),
                           (["nostream"], dict(metadata, thread_id="other"))):
            await observer.on_chat_model_start({}, [], run_id="other", metadata=meta, tags=tags)
        renderer.compaction_started.assert_not_called()
        for run_id in ("a", "b"):
            await observer.on_chat_model_start({}, [], run_id=run_id, metadata=metadata, tags=["nostream"])
        renderer.compaction_started.assert_called_once()
        await observer.on_llm_end(None, run_id="other")
        await observer.on_llm_end(None, run_id="a")
        renderer.compaction_finished.assert_not_called()
        await observer.on_llm_error(asyncio.CancelledError(), run_id="b")
        await observer.on_llm_end(None, run_id="b")
        renderer.compaction_finished.assert_called_once_with(success=False)

    """Tests for runner event handling."""

    async def test_approval_guard_preserves_batch_order_and_rechecks_edited_target(self):
        blocked = {"name": "write_file", "args": {"file_path": "/busy", "content": "x"}}
        allowed = {"name": "write_file", "args": {"file_path": "/other", "content": "y"}}
        interrupt = {"action_requests": [blocked, allowed]}
        agent = FakeAgent([FakeStream(output={"messages": []}, interrupts=[interrupt]),
                           FakeStream(output={"messages": []})])
        renderer = RunTurnRenderer(decisions=[{"type": "edit", "edited_action": blocked}])

        def guard(action):
            return "File busy" if action["args"]["file_path"] == "/busy" else None

        await runner.run_turn(agent, "write files", renderer, "thread-1", approval_guard=guard)
        self.assertEqual(renderer.approvals, [[{"action_requests": [allowed]}]])
        rejection = {"type": "reject", "message": "File busy"}
        self.assertEqual(agent.payloads[1].resume, {"decisions": [rejection, rejection]})

    async def test_run_turn_asks_approval_for_stream_interrupts(self) -> None:
        interrupt = {
            "action_requests": [
                {
                    "name": "write_file",
                    "args": {"file_path": "/test.txt", "content": "hello world"},
                }
            ]
        }
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        result = await runner.run_turn(agent, "write file", renderer, "thread-1")

        self.assertEqual(renderer.approvals, [[interrupt]])
        self.assertEqual(len(agent.payloads), 2)
        self.assertEqual(agent.payloads[0], {"messages": [{"role": "user", "content": "write file"}]})
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertEqual(result.final_text, "")

    async def test_run_turn_reuses_execution_context_across_hitl_resume(self) -> None:
        interrupt = {
            "action_requests": [
                {"name": "write_file", "args": {"file_path": "/test.txt"}}
            ]
        }
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        context = object()

        await runner.run_turn(
            agent,
            "write file",
            RunTurnRenderer(decisions=[{"type": "approve"}]),
            "thread-1",
            planning_context=context,
        )

        self.assertEqual(len(agent.invocation_kwargs), 2)
        self.assertIs(agent.invocation_kwargs[0]["context"], context)
        self.assertIs(agent.invocation_kwargs[1]["context"], context)

    async def test_skill_pin_is_only_in_initial_payload_and_reload_refreshes_checkpoint(self) -> None:
        interrupt = {"action_requests": [{"name": "write_file", "args": {"file_path": "/test.txt"}}]}
        agent = FakeAgent([
            FakeStream(output={"messages": []}, interrupts=[interrupt]),
            FakeStream(output={"messages": []}),
            FakeStream(output={"messages": []}),
        ])
        agent.mira_skills_refreshed_threads = set()
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        await runner.run_turn(
            agent, "Review this", renderer, "thread-1", pinned_skills=["code-review"]
        )
        await runner.run_turn(agent, "Next request", renderer, "thread-1")

        self.assertEqual(agent.payloads[0]["pinned_skills"], ["code-review"])
        self.assertIsNone(agent.payloads[0]["skills_metadata"])
        self.assertIsInstance(agent.payloads[1], Command)
        self.assertNotIn("pinned_skills", agent.payloads[2])
        self.assertNotIn("skills_metadata", agent.payloads[2])

        rebuilt = FakeAgent([FakeStream(output={"messages": []})])
        rebuilt.mira_skills_refreshed_threads = set()
        await runner.run_turn(rebuilt, "After reload", renderer, "thread-1")
        self.assertIsNone(rebuilt.payloads[0]["skills_metadata"])

    async def test_resumed_checkpoint_defers_skill_refresh_until_next_new_turn(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": []}), FakeStream(output={"messages": []})])
        agent.mira_skills_refreshed_threads = set()
        renderer = RunTurnRenderer()

        await runner.run_turn(agent, "", renderer, "retained", resume_incomplete=True)
        self.assertNotIn("retained", agent.mira_skills_refreshed_threads)
        await runner.run_turn(agent, "Next", renderer, "retained")

        self.assertIsNone(agent.payloads[0])
        self.assertIsNone(agent.payloads[1]["skills_metadata"])
        self.assertIn("retained", agent.mira_skills_refreshed_threads)

    async def test_always_allow_translates_and_skips_same_tool_for_rest_of_turn(self) -> None:
        first = {
            "action_requests": [{"name": "write_file", "args": {"file_path": "one.txt"}}]
        }
        second = {
            "action_requests": [
                {"name": "write_file", "args": {"file_path": "two.txt"}},
                {"name": "execute", "args": {"command": "pytest"}},
            ],
            "review_configs": [
                {"action_name": "write_file", "allowed_decisions": ["approve", "reject"]},
                {"action_name": "execute", "allowed_decisions": ["approve", "reject"]},
            ],
        }
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[first]),
                FakeStream(output={"messages": []}, interrupts=[second]),
                FakeStream(output={"messages": []}),
            ]
        )

        class QueueRenderer(RunTurnRenderer):
            def __init__(self) -> None:
                super().__init__()
                self.responses = [
                    [{"type": "allow_always"}],
                    [{"type": "reject_once"}],
                ]

            async def ask_approvals(self, interrupts: list[Any]) -> list[dict[str, Any]]:
                self.approvals.append(interrupts)
                return self.responses.pop(0)

        renderer = QueueRenderer()
        persisted: list[str] = []
        allowed: set[str] = set()
        await runner.run_turn(
            agent,
            "write twice then execute",
            renderer,
            "thread-1",
            always_allowed_tools=allowed,
            persist_always_allow=lambda _agent, action: persisted.append(action["name"]),
        )

        self.assertEqual(persisted, ["write_file"])
        self.assertEqual(allowed, {"write_file"})
        self.assertEqual(renderer.approvals[1][0]["action_requests"], [second["action_requests"][1]])
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertEqual(
            agent.payloads[2].resume,
            {"decisions": [{"type": "approve"}, {"type": "reject"}]},
        )

    async def test_mira_decisions_translate_to_native_langgraph_vocabulary(self) -> None:
        action = {"name": "write_file", "args": {}}
        expected = {
            "allow_once": "approve",
            "allow_always": "approve",
            "reject_once": "reject",
        }
        for mira_decision, native_decision in expected.items():
            with self.subTest(decision=mira_decision):
                renderer = RunTurnRenderer(decisions=[{"type": mira_decision}])
                persisted: list[str] = []
                decisions = await runner.resolve_approval_decisions(
                    renderer,
                    [{"action_requests": [action]}],
                    object(),
                    set(),
                    lambda _agent, value: persisted.append(value["name"]),
                )
                self.assertEqual(decisions, [{"type": native_decision}])
                self.assertNotEqual(decisions[0]["type"], "allow_always")
                self.assertEqual(persisted, ["write_file"] if mira_decision == "allow_always" else [])

    async def test_always_allow_persistence_failure_does_not_resume_or_bypass(self) -> None:
        allowed: set[str] = set()

        def fail(_agent: Any, _action: dict[str, Any]) -> None:
            raise RuntimeError("settings save failed")

        with self.assertRaisesRegex(RuntimeError, "settings save failed"):
            await runner.resolve_approval_decisions(
                RunTurnRenderer(decisions=[{"type": "allow_always"}]),
                [{"action_requests": [{"name": "write_file", "args": {}}]}],
                object(),
                allowed,
                fail,
            )

        self.assertEqual(allowed, set())

    async def test_run_turn_partitions_multiple_interrupt_decisions_by_native_id(self) -> None:
        first = Interrupt(
            value={
                "action_requests": [
                    {"name": "execute", "args": {"command": "whoami"}},
                ]
            },
            id="11111111111111111111111111111111",
        )
        second = Interrupt(
            value={
                "action_requests": [
                    {"name": "execute", "args": {"command": "date"}},
                ]
            },
            id="22222222222222222222222222222222",
        )
        third = Interrupt(
            value={
                "action_requests": [
                    {"name": "execute", "args": {"command": "hostname"}},
                ]
            },
            id="33333333333333333333333333333333",
        )
        decisions = [
            {"type": "approve"},
            {
                "type": "edit",
                "edited_action": {
                    "name": "execute",
                    "args": {"command": "Get-Location"},
                },
            },
            {"type": "reject"},
        ]
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[first, second, third]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(decisions=decisions)

        await runner.run_turn(agent, "run diagnostics", renderer, "thread-1")

        self.assertEqual(
            agent.payloads[1].resume,
            {
                first.id: {"decisions": decisions[:1]},
                second.id: {"decisions": decisions[1:2]},
                third.id: {"decisions": decisions[2:]},
            },
        )

    def test_multiple_interrupt_resume_rejects_mismatched_decision_count(self) -> None:
        interrupts = [
            Interrupt(
                value={"action_requests": [{"name": "execute", "args": {}}]},
                id="11111111111111111111111111111111",
            ),
            Interrupt(
                value={"action_requests": [{"name": "execute", "args": {}}]},
                id="22222222222222222222222222222222",
            ),
        ]

        with self.assertRaisesRegex(RuntimeError, "decisions do not match"):
            runner.approval_resume_value(interrupts, [{"type": "approve"}])

    async def test_run_turn_resumes_tool_projected_mcp_elicitation_without_failure(self) -> None:
        class MCPRenderer(RunTurnRenderer):
            async def answer_mcp_elicitation(self, interrupt: Any) -> dict[str, Any]:
                self.events.append(("mcp_elicitation", interrupt))
                return {
                    "responses": {
                        "confirmation": {"action": "accept", "content": {"ok": True}}
                    }
                }

        interrupt = Interrupt(
            value={
                "type": "mcp_elicitation",
                "tool_name": "dynamic_tool",
                "requests": [{"key": "confirmation", "mode": "form"}],
            }
        )
        interrupted_call = DocumentedToolCall(
            "dynamic_tool",
            {"target": "example"},
            error=str((interrupt,)),
            call_id="call-mcp",
        )
        completed_call = DocumentedToolCall(
            "dynamic_tool",
            {"target": "example"},
            output="confirmed",
            call_id="call-mcp",
        )
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[interrupted_call],
                    interrupts=[interrupt],
                ),
                FakeStream(output={"messages": []}, tool_calls=[completed_call]),
            ]
        )
        renderer = MCPRenderer()

        result = await runner.run_turn(
            agent,
            "confirm MCP action",
            renderer,
            "thread-1",
        )

        self.assertEqual(
            agent.payloads[1].resume,
            {
                "responses": {
                    "confirmation": {"action": "accept", "content": {"ok": True}}
                }
            },
        )
        self.assertFalse(any(event[0] == "tool_error" for event in renderer.events))
        self.assertIn(
            ("tool_result", "dynamic_tool", "confirmed", "call-mcp"),
            renderer.events,
        )
        self.assertEqual(result.tool_results, ["confirmed"])

    async def test_run_turn_treats_any_native_projected_interrupt_as_paused(self) -> None:
        interrupt = Interrupt(
            value={
                "action_requests": [{"name": "custom_tool", "args": {"value": "x"}}],
                "review_configs": [
                    {
                        "action_name": "custom_tool",
                        "allowed_decisions": ["approve", "reject"],
                    }
                ],
            }
        )
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[
                        DocumentedToolCall(
                            "custom_tool",
                            {"value": "x"},
                            error=str((interrupt,)),
                            call_id="call-custom",
                        )
                    ],
                    interrupts=[interrupt],
                ),
                FakeStream(
                    output={"messages": []},
                    tool_calls=[
                        DocumentedToolCall(
                            "custom_tool",
                            {"value": "x"},
                            output="approved",
                            call_id="call-custom",
                        )
                    ],
                ),
            ]
        )
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        result = await runner.run_turn(agent, "run custom tool", renderer, "thread-1")

        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertFalse(any(event[0] == "tool_error" for event in renderer.events))
        self.assertEqual(result.tool_results, ["approved"])

    async def test_run_turn_updates_displayed_call_after_approval_edit(self) -> None:
        original = {"file_path": "/test.txt", "content": "hello"}
        edited = {"file_path": "/test.txt", "content": "goodbye"}
        interrupt = {
            "action_requests": [{"name": "write_file", "args": original}],
            "review_configs": [
                {"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]}
            ],
        }
        call = IncompleteToolCall("write_file", original, "", "call-write")
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, tool_calls=[call], interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(
            decisions=[
                {
                    "type": "edit",
                    "edited_action": {"name": "write_file", "args": edited},
                }
            ]
        )

        result = await runner.run_turn(agent, "write file", renderer, "thread-1")

        self.assertEqual(result.tool_calls, ["write_file"])
        self.assertIn(("tool_call", "write_file", original, "call-write"), renderer.events)
        self.assertIn(("tool_call_updated", "write_file", edited, "call-write"), renderer.events)
        self.assertEqual(agent.payloads[1].resume, {"decisions": renderer.decisions})

    async def test_run_turn_updates_idless_approval_call_by_order(self) -> None:
        interrupt = {
            "action_requests": [
                {"name": "write_file", "args": {"file_path": "/one", "content": "one"}},
                {"name": "write_file", "args": {"file_path": "/two", "content": "two"}},
            ]
        }
        decisions = [
            {"type": "approve"},
            {
                "type": "edit",
                "edited_action": {
                    "name": "write_file",
                    "args": {"file_path": "/two", "content": "changed"},
                },
            },
        ]
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(decisions=decisions)

        await runner.run_turn(agent, "write files", renderer, "thread-1")

        self.assertIn(("tool_call_approval_resolved", "write_file", ""), renderer.events)
        self.assertEqual(
            [event for event in renderer.events if event[0] == "tool_call_updated"],
            [
                (
                    "tool_call_updated",
                    "write_file",
                    {"file_path": "/two", "content": "changed"},
                    "",
                )
            ],
        )

    async def test_run_turn_skips_amendment_for_unchanged_edit(self) -> None:
        args = {"file_path": "/same", "content": "same"}
        interrupt = {"action_requests": [{"name": "write_file", "args": args}]}
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(
            decisions=[
                {
                    "type": "edit",
                    "edited_action": {"name": "write_file", "args": dict(args)},
                }
            ]
        )

        await runner.run_turn(agent, "keep it", renderer, "thread-1")

        self.assertFalse(any(event[0] == "tool_call_updated" for event in renderer.events))
        self.assertIn(("tool_call_approval_resolved", "write_file", ""), renderer.events)

    async def test_run_turn_resumes_ask_user_interrupt_with_answer(self) -> None:
        interrupt = {
            "type": "ask_user",
            "question": "Which path should MIRA take?",
            "options": ["Use A", "Use B", ASK_USER_OPEN_OPTION],
        }
        call = {
            "name": "ask_user",
            "id": "call-ask",
            "args": {
                "question": interrupt["question"],
                "options": interrupt["options"],
            },
            "completed": False,
        }
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[call],
                    interrupts=[interrupt],
                ),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(ask_user_answer="Use B")

        result = await runner.run_turn(agent, "choose", renderer, "thread-1")

        self.assertEqual(renderer.ask_user_prompts, [interrupt])
        self.assertEqual(renderer.approvals, [])
        self.assertEqual(agent.payloads[1].resume, "Use B")
        self.assertEqual(result.tool_calls, ["ask_user"])
        self.assertEqual(result.tool_results, ["Use B"])
        self.assertEqual(
            [
                event
                for event in renderer.events
                if event[0] in {"tool_call", "ask_user", "tool_result"}
            ],
            [
                ("tool_call", "ask_user", call["args"], "call-ask"),
                ("ask_user", interrupt),
                ("tool_result", "ask_user", "Use B", "call-ask"),
            ],
        )

    async def test_run_turn_presents_plan_interrupt_as_terminal_turn(self) -> None:
        interrupt = {
            "type": "finalize_plan",
            "title": "Plan",
            "key_changes": ["Change code."],
            "test_plan": ["Run focused checks."],
            "assumptions": ["Execute is available."],
        }
        call = {
            "name": "finalize_plan",
            "id": "call-plan",
            "args": {key: value for key, value in interrupt.items() if key != "type"},
            "completed": False,
        }
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[call],
                    interrupts=[interrupt],
                ),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "plan", renderer, "thread-1")

        self.assertEqual(renderer.plan_prompts, [interrupt])
        self.assertEqual(renderer.ask_user_prompts, [])
        self.assertEqual(renderer.approvals, [])
        self.assertEqual(len(agent.payloads), 2)
        self.assertEqual(agent.payloads[1].resume, {"action": "close"})
        self.assertEqual(result.final_text, "")
        self.assertEqual(result.formal_review, {"action": "close"})
        self.assertEqual(result.tool_results, ["{'action': 'close'}"])
        self.assertEqual(
            [
                event
                for event in renderer.events
                if event[0] in {"tool_call", "finalize_plan", "tool_result"}
            ],
            [
                ("tool_call", "finalize_plan", call["args"], "call-plan"),
                ("finalize_plan", interrupt),
                (
                    "tool_result",
                    "finalize_plan",
                    "{'action': 'close'}",
                    "call-plan",
                ),
            ],
        )

    async def test_control_tool_stream_renders_call_but_not_raw_command_result(self) -> None:
        call = {
            "name": "finalize_plan",
            "id": "call-plan",
            "args": {"title": "Plan"},
            "completed": True,
            "output": "interrupt",
        }
        agent = FakeAgent([FakeStream(output={"messages": []}, tool_calls=[call])])
        renderer = RunTurnRenderer()

        await runner.run_turn(agent, "plan", renderer, "thread-1")

        self.assertIn(("tool_call", "finalize_plan", {"title": "Plan"}, "call-plan"), renderer.events)
        self.assertNotIn(("tool_result", "finalize_plan", "interrupt", "call-plan"), renderer.events)

    async def test_control_tool_output_toolmessage_is_rendered_as_error(self) -> None:
        error = ToolMessage(
            content="invalid finalizer arguments",
            name="finalize_plan",
            tool_call_id="call-plan",
            status="error",
        )
        call = DocumentedToolCall(
            "finalize_plan",
            {"title": "Plan"},
            output=error,
            call_id="call-plan",
        )
        renderer = RecordingRenderer()

        await consume_tool_calls(AsyncItems([call]), renderer)

        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "finalize_plan", {"title": "Plan"}, "call-plan"),
                ("tool_error", "finalize_plan", "invalid finalizer arguments", "call-plan"),
            ],
        )

    async def test_live_values_errors_are_incremental_ordered_and_fallback_deduplicated(self) -> None:
        historical_call = AIMessage(
            content="",
            tool_calls=[{"name": "finalize_plan", "args": {}, "id": "old-call"}],
        )
        historical_error = ToolMessage(
            content="old error",
            name="finalize_plan",
            tool_call_id="old-call",
            status="error",
        )
        first_call = AIMessage(
            content="",
            tool_calls=[{"name": "finalize_plan", "args": {}, "id": "call-one"}],
        )
        first_error = ToolMessage(
            content="title is required",
            name="finalize_plan",
            tool_call_id="call-one",
            status="error",
        )
        second_call = AIMessage(
            content="",
            tool_calls=[{"name": "ask_user", "args": {"question": "Continue?"}, "id": "call-two"}],
        )
        second_error = ToolMessage(
            content="ask_user is unavailable during plan_finalize",
            name="ask_user",
            tool_call_id="call-two",
            status="error",
        )
        third_call = AIMessage(
            content="",
            tool_calls=[{"name": "finalize_plan", "args": {"title": 3}, "id": "call-three"}],
        )
        third_error = ToolMessage(
            content="title must be a string",
            name="finalize_plan",
            tool_call_id="call-three",
            status="error",
        )
        baseline = [historical_call, historical_error]
        first = [*baseline, first_call, first_error]
        second = [*first, second_call, second_error]
        complete = [*second, third_call, third_error]
        raw_events = StepwiseAsyncItems(
            [
                values_event(baseline),
                values_event(first),
                values_event(second),
                values_event(complete),
                values_event(complete),
            ]
        )
        stream = FakeStream(
            output={"messages": complete},
            raw_events=raw_events,
        )
        renderer = RunTurnRenderer()
        turn = asyncio.create_task(
            runner.run_turn(FakeAgent([stream]), "finish the plan", renderer, "thread-1")
        )

        self.assertEqual(await asyncio.wait_for(raw_events.reached.get(), timeout=1), 0)
        raw_events.releases[0].set()
        self.assertEqual(await asyncio.wait_for(raw_events.reached.get(), timeout=1), 1)
        self.assertIn(
            ("tool_error", "finalize_plan", "title is required", "call-one"),
            renderer.events,
        )
        self.assertNotIn(
            ("tool_error", "finalize_plan", "old error", "old-call"),
            renderer.events,
        )
        self.assertFalse(turn.done())

        raw_events.releases[1].set()
        self.assertEqual(await asyncio.wait_for(raw_events.reached.get(), timeout=1), 2)
        self.assertIn(
            (
                "tool_error",
                "ask_user",
                "ask_user is unavailable during plan_finalize",
                "call-two",
            ),
            renderer.events,
        )
        self.assertFalse(turn.done())

        raw_events.releases[2].set()
        self.assertEqual(await asyncio.wait_for(raw_events.reached.get(), timeout=1), 3)
        self.assertIn(
            ("tool_error", "finalize_plan", "title must be a string", "call-three"),
            renderer.events,
        )
        self.assertFalse(turn.done())

        raw_events.releases[3].set()
        result = await turn

        lifecycle = [event for event in renderer.events if event[0] in {"tool_call", "tool_error"}]
        self.assertEqual(
            lifecycle,
            [
                ("tool_call", "finalize_plan", {}, "call-one"),
                ("tool_error", "finalize_plan", "title is required", "call-one"),
                ("tool_call", "ask_user", {"question": "Continue?"}, "call-two"),
                (
                    "tool_error",
                    "ask_user",
                    "ask_user is unavailable during plan_finalize",
                    "call-two",
                ),
                ("tool_call", "finalize_plan", {"title": 3}, "call-three"),
                ("tool_error", "finalize_plan", "title must be a string", "call-three"),
            ],
        )
        self.assertEqual(result.tool_calls, ["finalize_plan", "ask_user", "finalize_plan"])
        self.assertEqual(
            result.tool_results,
            [
                "title is required",
                "ask_user is unavailable during plan_finalize",
                "title must be a string",
            ],
        )

    async def test_live_values_ignores_nested_namespaces_and_counts_idless_occurrences(self) -> None:
        error = {
            "type": "tool",
            "content": "same failure",
            "name": "finalize_goal",
            "tool_call_id": "",
            "status": "error",
        }
        messages = [error]
        renderer = RecordingRenderer()
        result = runner.TurnResult()

        await consume_live_tool_errors(
            AsyncItems(
                [
                    values_event([]),
                    values_event(messages, namespace=("child",)),
                    values_event(messages),
                    values_event([error, error]),
                ]
            ),
            renderer,
            result,
        )

        self.assertEqual(
            renderer.events,
            [
                ("tool_error", "finalize_goal", "same failure", ""),
                ("tool_error", "finalize_goal", "same failure", ""),
            ],
        )

    async def test_message_fallback_renders_every_v1_control_call(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        calls = [
            {
                "name": name,
                "id": f"call-{name}",
                "args": {"value": name},
            }
            for name in CONTROL_TOOLS
        ]

        await consume_messages(
            AsyncItems([Message(calls)]),
            renderer,
            result,
            render_normal_tools=False,
        )

        self.assertEqual(
            {
                (event[1], event[3])
                for event in renderer.events
                if event[0] == "tool_call"
            },
            {(name, f"call-{name}") for name in CONTROL_TOOLS},
        )
        self.assertEqual(set(result.tool_calls), CONTROL_TOOLS)

    async def test_run_turn_exits_when_stream_has_no_interrupts(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": []})])
        renderer = RunTurnRenderer()

        await runner.run_turn(agent, "no write", renderer, "thread-1")

        self.assertEqual(renderer.approvals, [])
        self.assertEqual(len(agent.payloads), 1)

    async def test_run_turn_preserves_high_context_completion_without_retry(self) -> None:
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            OutputMessage(
                                "Since it",
                                usage_metadata={"input_tokens": 9900, "output_tokens": 12, "total_tokens": 9912},
                            )
                        ]
                    }
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            agent,
            "answer",
            renderer,
            "thread-1",
        )

        self.assertEqual(len(agent.payloads), 1)
        self.assertEqual(result.final_text, "Since it")
        self.assertEqual(result.context_tokens, 0)

    async def test_run_turn_fills_blank_subagent_request_from_task_description(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall(
                    "task",
                    {"description": "find the README"},
                    call_id="task-1",
                )
            ]
        )
        stream.subagents = AsyncItems(
            [
                Subagent(
                    "general-purpose [one]",
                    [ToolCall("read_file", {"path": "README.md"}, "done")],
                    task_input="",
                )
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        self.assertIn(("subagent_started", "general-purpose [one]", "find the README"), renderer.events)

    async def test_run_turn_hides_tool_namespace_subagent_without_task(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.subagents = AsyncItems(
            [
                Subagent(
                    "general-purpose [one]",
                    [ToolCall("noop", {}, "one")],
                    task_input="",
                    path=["tools:eval-call"],
                )
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate via eval", renderer, "thread-1")

        self.assertNotIn(("subagent_started", "general-purpose [one]", ""), renderer.events)
        self.assertNotIn(("subagent_finished", "general-purpose [one]", "one"), renderer.events)

    async def test_run_turn_renders_eval_custom_subagents(self) -> None:
        stream = FakeStream(
            output={"messages": []},
            custom_events=[
                {
                    "type": "subagent",
                    "phase": "start",
                    "id": "ptc_task_one",
                    "eval_id": "eval-1",
                    "subagent_type": "general-purpose",
                    "label": "satire",
                    "description": "tell a satire joke",
                },
                {
                    "type": "subagent",
                    "phase": "start",
                    "id": "ptc_task_two",
                    "eval_id": "eval-1",
                    "subagent_type": "general-purpose",
                    "label": "knock-knock",
                    "description": "tell a knock-knock joke",
                },
                {"type": "subagent", "phase": "complete", "id": "ptc_task_two"},
                {"type": "subagent", "phase": "complete", "id": "ptc_task_one"},
            ],
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate via eval", renderer, "thread-1")

        self.assertIn(("subagent_started", "general-purpose [satire]", "tell a satire joke", "eval_subagent"), renderer.events)
        self.assertIn(
            ("subagent_started", "general-purpose [knock-knock]", "tell a knock-knock joke", "eval_subagent"),
            renderer.events,
        )
        self.assertIn(("subagent_finished", "general-purpose [satire]", ""), renderer.events)
        self.assertIn(("subagent_finished", "general-purpose [knock-knock]", ""), renderer.events)

    async def test_run_turn_forwards_eval_subagent_group_metadata(self) -> None:
        class EvalAwareRenderer(RunTurnRenderer):
            def __init__(self) -> None:
                super().__init__()
                self.live_inspections = LiveInspectionStore()

            def subagent_label(self, subagent: Any) -> str:
                return f"{subagent.name} [amber-fox]"

            def eval_subagent_started(
                self,
                name: str,
                task_input: str = "",
                *,
                eval_id: str = "",
                row_id: str = "",
                model: str = "",
                inspection_id: str = "",
            ) -> None:
                self.events.append(
                    (
                        "eval_subagent_started",
                        name,
                        task_input,
                        eval_id,
                        row_id,
                        model,
                        inspection_id,
                    )
                )

            def eval_subagent_finished(
                self,
                name: str,
                result: str = "",
                *,
                eval_id: str = "",
                row_id: str = "",
                duration_ms: int | None = None,
            ) -> None:
                self.events.append(("eval_subagent_finished", name, result, eval_id, row_id, duration_ms))

        stream = FakeStream(
            output={"messages": []},
            custom_events=[
                {
                    "type": "subagent",
                    "phase": "start",
                    "id": "ptc_task_one",
                    "eval_id": "eval-round-a",
                    "subagent_type": "general-purpose",
                    "label": "haiku 1",
                    "description": "generate haiku 1",
                    "model": "claude-haiku",
                },
                {
                    "type": "subagent",
                    "phase": "complete",
                    "id": "ptc_task_one",
                    "eval_id": "eval-round-a",
                    "duration_ms": 1500,
                },
            ],
        )
        renderer = EvalAwareRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate via eval", renderer, "thread-1", inspections=renderer.live_inspections)

        self.assertIn(
            (
                "eval_subagent_started",
                "general-purpose [amber-fox]",
                "generate haiku 1",
                "eval-round-a",
                "ptc_task_one",
                "claude-haiku",
                "subagent:ptc_task_one",
            ),
            renderer.events,
        )
        self.assertIn(
            (
                "eval_subagent_finished",
                "general-purpose [amber-fox]",
                "",
                "eval-round-a",
                "ptc_task_one",
                1500,
            ),
            renderer.events,
        )
        inspection = renderer.live_inspections.get("subagent:ptc_task_one")
        assert inspection is not None
        self.assertEqual(inspection.title, "general-purpose [amber-fox]")

    async def test_eval_hitl_replay_reuses_row_and_hides_child_tool(self) -> None:
        row_id = "ptc_task_stable"
        interrupt = {
            "action_requests": [
                {"name": "execute", "args": {"command": "date"}}
            ]
        }
        execute = ToolCall(
            "execute",
            {"command": "date"},
            "interrupted",
            "call-execute",
        )
        execute.metadata = {EVAL_SUBAGENT_ROW_METADATA: row_id}
        started = {
            "type": "subagent",
            "phase": "start",
            "id": row_id,
            "eval_id": "eval-call",
            "subagent_type": "general-purpose",
            "description": "check the date",
        }
        first = FakeStream(
            output={"messages": []},
            interrupts=[interrupt],
            tool_calls=[execute],
            custom_events=[started],
        )
        resumed = FakeStream(
            output={"messages": [OutputMessage("done")]},
            custom_events=[
                started,
                {
                    "type": "subagent",
                    "phase": "complete",
                    "id": row_id,
                    "eval_id": "eval-call",
                },
            ],
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            FakeAgent([first, resumed]),
            "delegate via eval",
            renderer,
            "thread-1",
        )

        starts = [event for event in renderer.events if event[0] == "subagent_started"]
        finishes = [event for event in renderer.events if event[0] == "subagent_finished"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(finishes), 1)
        self.assertFalse(
            any(
                event[0] == "tool_call" and event[1] == "execute"
                for event in renderer.events
            )
        )
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(len(renderer.approvals), 1)

    async def test_standalone_hitl_reuses_inspector_and_hides_child_tool_in_tui(self) -> None:
        class NativeChild:
            graph_name = "general-purpose"

            def __init__(
                self,
                name: str,
                *,
                status: str,
                messages: list[Any],
                tool_calls: list[Any],
                output: dict[str, Any],
            ) -> None:
                self.name = name
                self.task_input = "perform diagnostics"
                self.cause = {
                    "type": "toolCall",
                    "tool_call_id": "task-one",
                }
                self.trigger_call_id = "pregel-task-one"
                self.path = ["tools:pregel-task-one"]
                self.status = status
                self.messages = AsyncItems(messages)
                self.tool_calls = AsyncItems(tool_calls)
                self.output = output

        interrupt = Interrupt(
            value={
                "action_requests": [
                    {"name": "execute", "args": {"command": "whoami"}},
                ]
            },
            id="11111111111111111111111111111111",
        )
        root_task = IncompleteToolCall(
            "task",
            {
                "description": "perform diagnostics",
                "subagent_type": "general-purpose",
            },
            None,
            "task-one",
        )
        child_execute = IncompleteToolCall(
            "execute",
            {"command": "whoami"},
            None,
            "execute-one",
        )
        first_child = NativeChild(
            "general-purpose [first-name]",
            status="interrupted",
            messages=[Message(reasoning=AsyncItems(["checking the environment"]), text=AsyncItems([]))],
            tool_calls=[child_execute],
            output={"messages": [{"type": "human", "content": "perform diagnostics"}]},
        )
        child_values = values_event(
            [
                {"type": "human", "content": "perform diagnostics"},
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": {"command": "whoami"},
                            "id": "execute-one",
                        }
                    ],
                ),
            ],
            namespace=("tools:pregel-task-one",),
        )
        child_values["params"]["interrupts"] = [interrupt]
        first = FakeStream(
            output={"messages": []},
            interrupts=[interrupt],
            tool_calls=[root_task],
            raw_events=AsyncItems([child_values]),
        )
        first.subagents = AsyncItems([first_child])

        resumed_child = NativeChild(
            "general-purpose [different-name]",
            status="completed",
            messages=[Message(reasoning=AsyncItems([]), text=AsyncItems(["actual child answer"]))],
            tool_calls=[],
            output={
                "messages": [
                    {"type": "human", "content": "perform diagnostics"},
                    {"type": "ai", "content": "actual child answer"},
                ]
            },
        )
        resumed = FakeStream(
            output={"messages": [OutputMessage("parent done")]},
            raw_events=AsyncItems(
                [
                    values_event(
                        [
                            {"type": "human", "content": "perform diagnostics"},
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "execute",
                                        "args": {"command": "whoami"},
                                        "id": "execute-one",
                                    }
                                ],
                            ),
                            ToolMessage(
                                content="diagnostic output",
                                name="execute",
                                tool_call_id="execute-one",
                            ),
                            {"type": "ai", "content": "actual child answer"},
                        ],
                        namespace=("tools:pregel-task-one",),
                    )
                ]
            ),
        )
        resumed.subagents = AsyncItems([resumed_child])

        class InspectorRenderer(RunTurnRenderer):
            def __init__(self) -> None:
                super().__init__()
                self.live_inspections = LiveInspectionStore()

        renderer = InspectorRenderer()
        result = await runner.run_turn(
            FakeAgent([first, resumed]),
            "delegate",
            renderer,
            "thread-1",
            inspections=renderer.live_inspections,
        )

        starts = [event for event in renderer.events if event[0] == "subagent_started"]
        finishes = [event for event in renderer.events if event[0] == "subagent_finished"]
        self.assertEqual(starts, [("subagent_started", "general-purpose [first-name]", "perform diagnostics")])
        self.assertEqual(finishes, [("subagent_finished", "general-purpose [first-name]", "actual child answer")])
        self.assertFalse(
            any(
                event[0] in {"tool_call", "tool_result", "tool_error"}
                and event[1] == "execute"
                for event in renderer.events
            )
        )
        self.assertEqual(result.tool_calls, ["task", "execute"])
        self.assertEqual(result.tool_results, ["diagnostic output"])
        inspection = renderer.live_inspections.get("subagent:task-one")
        assert inspection is not None
        self.assertEqual(inspection.status, "DONE")
        self.assertEqual(inspection.title, "general-purpose [first-name]")
        self.assertEqual(inspection.events[0].text, "perform diagnostics")
        self.assertEqual(inspection.events[-1].kind, "assistant")
        self.assertEqual(inspection.events[-1].text, "actual child answer")
        self.assertNotEqual(inspection.events[-1].text, inspection.events[0].text)
        self.assertEqual(
            [event.kind for event in inspection.events].count("tool_call"),
            1,
        )
        self.assertEqual(
            [event.kind for event in inspection.events].count("tool_result"),
            1,
        )

    async def test_standalone_child_tool_remains_visible_without_inspector(self) -> None:
        coordinator = SubagentInspectionCoordinator(None)
        coordinator.register_standalone_task("task-one")
        result = runner.TurnResult()
        renderer = RecordingRenderer()
        call = ToolCall(
            "execute",
            {"command": "whoami"},
            "diagnostic output",
            "execute-one",
        )
        call.path = ["tools:task-one"]

        await consume_tool_calls(
            AsyncItems([call]),
            renderer,
            result,
            inspection=coordinator,
        )

        self.assertIn(
            ("tool_call", "execute", {"command": "whoami"}, "execute-one"),
            renderer.events,
        )
        self.assertIn(
            ("tool_result", "execute", "diagnostic output", "execute-one"),
            renderer.events,
        )

    async def test_eval_child_messages_are_inspector_only(self) -> None:
        message = Message(
            reasoning=AsyncItems(["child reasoning"]),
            text=AsyncItems(["child answer"]),
        )
        message.metadata = {
            EVAL_SUBAGENT_ROW_METADATA: "ptc_task_stable"
        }
        renderer = RecordingRenderer()

        await consume_messages(AsyncItems([message]), renderer)

        self.assertEqual(renderer.events, [])

    async def test_eval_child_edits_and_rejections_remain_inspector_only(self) -> None:
        original = {"command": "date"}
        edited = {"command": "date /t"}

        for decision in (
            {
                "type": "edit",
                "edited_action": {"name": "execute", "args": edited},
            },
            {"type": "reject"},
        ):
            with self.subTest(decision=decision["type"]):
                row_id = f"ptc_task_{decision['type']}"
                started = {
                    "type": "subagent",
                    "phase": "start",
                    "id": row_id,
                    "eval_id": "eval-call",
                    "subagent_type": "general-purpose",
                    "description": "check the date",
                }
                child_call = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": original,
                            "id": "child-execute",
                        }
                    ],
                )
                interrupt = {
                    "action_requests": [
                        {"name": "execute", "args": original}
                    ]
                }
                child_values = values_event(
                    [
                        {"type": "human", "content": "check the date"},
                        child_call,
                    ],
                    namespace=(f"tools:{row_id}",),
                )
                child_values["params"]["interrupts"] = [interrupt]
                first = FakeStream(
                    output={"messages": []},
                    interrupts=[interrupt],
                    tool_calls=[
                        IncompleteToolCall(
                            "task",
                            {
                                "description": "check the date",
                                "subagent_type": "general-purpose",
                            },
                            None,
                            row_id,
                        )
                    ],
                    custom_events=[started],
                    raw_events=AsyncItems([child_values]),
                )
                resumed = FakeStream(
                    output={"messages": [OutputMessage("done")]},
                    custom_events=[
                        started,
                        {
                            "type": "subagent",
                            "phase": "complete",
                            "id": row_id,
                            "eval_id": "eval-call",
                        },
                    ],
                )

                class InspectorRenderer(RunTurnRenderer):
                    def __init__(self) -> None:
                        super().__init__(decisions=[decision])
                        self.live_inspections = LiveInspectionStore()

                renderer = InspectorRenderer()
                agent = FakeAgent([first, resumed])

                result = await runner.run_turn(
                    agent,
                    "delegate via eval",
                    renderer,
                    f"thread-{decision['type']}",
                    inspections=renderer.live_inspections,
                )

                self.assertEqual(result.tool_calls, [])
                self.assertFalse(
                    any(
                        event[0] in {"tool_call", "tool_call_updated"}
                        and event[1] == "execute"
                        for event in renderer.events
                    )
                )
                self.assertEqual(
                    agent.payloads[1].resume,
                    {"decisions": [decision]},
                )
                inspection = renderer.live_inspections.get(
                    f"subagent:{row_id}"
                )
                assert inspection is not None
                tool_event = next(
                    event
                    for event in inspection.events
                    if event.kind == "tool_call"
                )
                self.assertEqual(
                    tool_event.args,
                    edited if decision["type"] == "edit" else original,
                )

    async def test_run_turn_routes_rubric_and_eval_events_and_reconciles_cap(self) -> None:
        stream = FakeStream(
            output={"messages": []},
            custom_events=[
                {
                    "type": "subagent",
                    "phase": "start",
                    "id": "ptc_task_one",
                    "eval_id": "eval-1",
                    "subagent_type": "general-purpose",
                    "label": "research",
                    "description": "check the result",
                },
                {"type": "rubric_evaluation_start", "grading_run_id": "grade-1", "iteration": 0},
                {
                    "type": "rubric_evaluation_end",
                    "grading_run_id": "grade-1",
                    "iteration": 0,
                    "result": "max_iterations_reached",
                    "explanation": "One requirement remains.",
                    "configured_model": "openai:gpt-test",
                    "structured_output_strategy": "tool",
                    "http_status": 429,
                    "criteria": [
                        {"name": "Works", "passed": True, "gap": ""},
                        {"name": "Tested", "passed": False, "gap": "No focused test."},
                    ],
                },
                {"type": "subagent", "phase": "complete", "id": "ptc_task_one"},
            ],
        )
        agent = FakeRubricAgent([stream], {"_rubric_status": "max_iterations_reached"})
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            agent,
            "implement it",
            renderer,
            "thread-1",
            rubric="- Works\n- Tested",
            rubric_max_iterations=1,
            rubric_model_name="lmstudio:bonsai",
            include_rubric_state=True,
        )

        self.assertEqual(agent.payloads[0]["rubric"], "- Works\n- Tested")
        self.assertEqual(result.rubric_status, "max_iterations_reached")
        self.assertEqual(result.rubric_evaluations[0]["result"], "max_iterations_reached")
        self.assertEqual(result.rubric_evaluations[0]["grader_model"], "lmstudio:bonsai")
        self.assertIn("duration_ms", result.rubric_evaluations[0])
        self.assertEqual(
            result.rubric_evaluations[0]["diagnostics"],
            {
                "configured_model": "openai:gpt-test",
                "structured_output_strategy": "tool",
                "http_status": 429,
            },
        )
        self.assertIn(("rubric_started", "grade-1", 1, 1), renderer.events)
        self.assertFalse(any(event[0] == "rubric_status" for event in renderer.events))
        self.assertIn(
            ("subagent_started", "general-purpose [research]", "check the result", "eval_subagent"),
            renderer.events,
        )
        self.assertFalse(any(call.get("name") == "rubric_grader" for call in result.tool_calls))

    async def test_run_turn_can_explicitly_clear_checkpointed_rubric(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": []})])

        result = await runner.run_turn(
            agent,
            "ordinary request",
            RunTurnRenderer(),
            "thread-1",
            rubric=None,
            include_rubric_state=True,
        )

        self.assertIn("rubric", agent.payloads[0])
        self.assertIsNone(agent.payloads[0]["rubric"])
        self.assertNotIn("planning_stage", agent.payloads[0])
        self.assertEqual(result.rubric_evaluations, [])

    async def test_run_turn_show_plan_uses_control_lifecycle_and_returns(self) -> None:
        interrupt = {"type": "show_plan"}
        call = {
            "name": "show_plan",
            "id": "call-plan-show",
            "args": {},
            "completed": False,
        }
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[call],
                    interrupts=[interrupt],
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            agent,
            "Show the previous Plan.",
            renderer,
            "thread-1",
        )

        self.assertEqual(result.final_text, "")
        self.assertIn(("show_plan", interrupt), renderer.events)
        self.assertIn(
            (
                "tool_result",
                "show_plan",
                "Current Plan rendered.",
                "call-plan-show",
            ),
            renderer.events,
        )

    async def test_run_turn_show_goal_uses_control_lifecycle_and_returns(self) -> None:
        interrupt = {"type": "show_goal"}
        call = {"name": "show_goal", "id": "call-goal-show", "args": {}, "completed": False}
        agent = FakeAgent([
            FakeStream(output={"messages": []}, tool_calls=[call], interrupts=[interrupt]),
            FakeStream(output={"messages": []}),
        ])
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "Show the current Goal.", renderer, "thread-1")

        self.assertEqual(result.final_text, "")
        self.assertIn(("show_goal", interrupt), renderer.events)
        self.assertIn(("tool_result", "show_goal", "Current Goal rendered.", "call-goal-show"), renderer.events)

    async def test_run_turn_finalize_goal_uses_dedicated_surface(self) -> None:
        interrupt = {"type": "finalize_goal", "title": "Search"}
        call = {"name": "finalize_goal", "id": "call-present-goal", "args": {"title": "Search"}, "completed": False}
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, tool_calls=[call], interrupts=[interrupt]),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "finalize", renderer, "thread-1")

        self.assertEqual(result.final_text, "")
        self.assertEqual(result.formal_review, {"action": "close"})
        self.assertIn(("finalize_goal", interrupt), renderer.events)
        self.assertIn(("tool_result", "finalize_goal", "{'action': 'close'}", "call-present-goal"), renderer.events)

    async def test_control_surface_error_updates_original_call(self) -> None:
        interrupt = {
            "type": "ask_user",
            "question": "Which path?",
            "options": ["Use A", ASK_USER_OPEN_OPTION],
        }
        call = {
            "name": "ask_user",
            "id": "call-ask",
            "args": {
                "question": interrupt["question"],
                "options": interrupt["options"],
            },
            "completed": False,
        }
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": []},
                    tool_calls=[call],
                    interrupts=[interrupt],
                )
            ]
        )

        class FailingRenderer(RunTurnRenderer):
            async def ask_user(self, interrupt: Any) -> str:
                self.events.append(("ask_user", interrupt))
                raise RuntimeError("prompt failed")

        renderer = FailingRenderer()
        with self.assertRaisesRegex(RuntimeError, "prompt failed"):
            await runner.run_turn(agent, "choose", renderer, "thread-1")

        self.assertIn(("tool_error", "ask_user", "prompt failed", "call-ask"), renderer.events)

    async def test_control_interrupt_recovers_call_id_from_final_graph_state(self) -> None:
        interrupt = {
            "type": "ask_user",
            "question": "Which path?",
            "options": ["Use A", ASK_USER_OPEN_OPTION],
        }
        pending = AIMessage(
            content=[],
            tool_calls=[
                {
                    "name": "ask_user",
                    "args": {
                        "question": interrupt["question"],
                        "options": interrupt["options"],
                    },
                    "id": "call-final-state",
                }
            ],
        )
        agent = FakeAgent(
            [
                FakeStream(
                    output={"messages": [pending], "__interrupt__": [interrupt]},
                    interrupts=[],
                ),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(ask_user_answer="Use A")

        result = await runner.run_turn(agent, "choose", renderer, "thread-1")

        self.assertIn(
            (
                "tool_call",
                "ask_user",
                {
                    "question": interrupt["question"],
                    "options": interrupt["options"],
                },
                "call-final-state",
            ),
            renderer.events,
        )
        self.assertIn(
            ("tool_result", "ask_user", "Use A", "call-final-state"),
            renderer.events,
        )
        self.assertEqual(result.tool_calls, ["ask_user"])
        self.assertEqual(result.tool_results, ["Use A"])

    async def test_run_turn_keeps_tool_namespace_subagent_with_task_request_ordinary(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall(
                    "task",
                    {"description": "tell a pun"},
                    call_id="task-1",
                )
            ]
        )
        stream.subagents = AsyncItems(
            [
                Subagent(
                    "general-purpose [one]",
                    [ToolCall("noop", {}, "one")],
                    task_input="",
                    path=["tools:task-call"],
                )
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        self.assertIn(("subagent_started", "general-purpose [one]", "tell a pun"), renderer.events)
        self.assertNotIn(
            ("subagent_started", "general-purpose [one]", "tell a pun", "dynamic_tool_subagent"),
            renderer.events,
        )

    async def test_run_turn_maps_multiple_task_requests_to_subagents_in_order(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall("task", {"description": "write sacred story"}, call_id="task-1"),
                DocumentedToolCall("task", {"description": "write funny story"}, call_id="task-2"),
            ]
        )
        stream.subagents = AsyncItems(
            [
                Subagent("general-purpose [one]", [ToolCall("noop", {}, "one")], task_input=""),
                Subagent("general-purpose [two]", [ToolCall("noop", {}, "two")], task_input=""),
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        starts = [event for event in renderer.events if event[0] == "subagent_started"]
        self.assertEqual(
            starts,
            [
                ("subagent_started", "general-purpose [one]", "write sacred story"),
                ("subagent_started", "general-purpose [two]", "write funny story"),
            ],
        )

    async def test_run_turn_preserves_explicit_subagent_request_and_consumes_queue(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall("task", {"description": "queued one"}, call_id="task-1"),
                DocumentedToolCall("task", {"description": "queued two"}, call_id="task-2"),
            ]
        )
        stream.subagents = AsyncItems(
            [
                Subagent("general-purpose [one]", [ToolCall("noop", {}, "one")], task_input="provided request"),
                Subagent("general-purpose [two]", [ToolCall("noop", {}, "two")], task_input=""),
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        starts = [event for event in renderer.events if event[0] == "subagent_started"]
        self.assertEqual(
            starts,
            [
                ("subagent_started", "general-purpose [one]", "provided request"),
                ("subagent_started", "general-purpose [two]", "queued two"),
            ],
        )

    async def test_run_turn_uses_tool_calls_as_only_final_task_source(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.messages = AsyncItems(
            [
                Message(
                    [
                        {"id": "task-1", "name": "task", "args": {"description": "scary"}},
                        {"id": "task-2", "name": "task", "args": {"description": "funny"}},
                    ]
                )
            ]
        )
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall("task", {"description": "scary"}, call_id="task-1"),
                DocumentedToolCall("task", {"description": "funny"}, call_id="task-2"),
            ]
        )
        stream.subagents = AsyncItems(
            [
                Subagent("general-purpose [one]", [ToolCall("noop", {}, "one")], task_input=""),
                Subagent("general-purpose [two]", [ToolCall("noop", {}, "two")], task_input=""),
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        delegations = [event for event in renderer.events if event[0] == "delegation_started"]
        self.assertEqual(len(delegations), 2)
        self.assertEqual([event[1][0]["id"] for event in delegations], ["task-1", "task-2"])

    async def test_run_turn_patches_blank_subagent_request_when_task_arrives_late(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.subagents = AsyncItems(
            [
                Subagent("general-purpose [one]", [ToolCall("noop", {}, "one")], task_input=""),
            ]
        )
        stream.tool_calls = DelayedAsyncItems(
            [
                DocumentedToolCall("task", {"description": "late request"}, call_id="task-1"),
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        self.assertIn(("subagent_started", "general-purpose [one]", ""), renderer.events)
        self.assertIn(("subagent_request_updated", "general-purpose [one]", "late request"), renderer.events)

    async def test_run_turn_promotes_dynamic_child_when_task_projection_arrives_late(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.subagents = AsyncItems(
            [
                Subagent(
                    "general-purpose [one]",
                    [ToolCall("noop", {}, "one")],
                    task_input="",
                    path=["tools:task-call"],
                )
            ]
        )
        stream.tool_calls = DelayedAsyncItems(
            [
                DocumentedToolCall(
                    "task",
                    {"description": "late dynamic request"},
                    call_id="task-1",
                )
            ]
        )
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        self.assertIn(
            ("subagent_started", "general-purpose [one]", "late dynamic request"),
            renderer.events,
        )
        self.assertIn(
            ("subagent_finished", "general-purpose [one]", "one"),
            renderer.events,
        )

    async def test_run_turn_preserves_task_request_across_approval_resume(self) -> None:
        description = "Tell a story exactly 20 words long."
        interrupt = {
            "action_requests": [
                {
                    "name": "task",
                    "args": {
                        "description": description,
                        "subagent_type": "general-purpose",
                    },
                }
            ]
        }
        interrupted = FakeStream(
            output={
                "messages": [
                    {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "task-1",
                                "name": "task",
                                "args": {
                                    "description": description,
                                    "subagent_type": "general-purpose",
                                },
                            }
                        ],
                    }
                ]
            },
            interrupts=[interrupt],
        )
        resumed = FakeStream(output={"messages": [OutputMessage("one")]})
        resumed.tool_calls = AsyncItems(
            [
                DocumentedToolCall(
                    "task",
                    {"description": description},
                    output_deltas=AsyncItems([]),
                    output=Command(
                        update={
                            "messages": [
                                ToolMessage(content="one", tool_call_id="task-1")
                            ]
                        }
                    ),
                    call_id="task-1",
                )
            ]
        )
        resumed.subagents = AsyncItems(
            [
                Subagent(
                    "general-purpose [one]",
                    [ToolCall("noop", {}, "one")],
                    task_input="",
                    path=["tools:task-1"],
                )
            ]
        )
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        await runner.run_turn(
            FakeAgent([interrupted, resumed]),
            "delegate",
            renderer,
            "thread-1",
        )

        self.assertIn(
            ("subagent_started", "general-purpose [one]", description),
            renderer.events,
        )
        self.assertIn(
            ("subagent_finished", "general-purpose [one]", "one"),
            renderer.events,
        )
        self.assertIn(("tool_result", "task", "one", "task-1"), renderer.events)

    async def test_run_turn_supports_output_interrupt_fallback(self) -> None:
        interrupt = {
            "action_requests": [
                {
                    "name": "edit_file",
                    "args": {"file_path": "/test.txt", "old_string": "a", "new_string": "b"},
                }
            ]
        }
        agent = FakeAgent(
            [
                FakeStream(output={"__interrupt__": [interrupt]}),
                FakeStream(output={"messages": []}),
            ]
        )
        renderer = RunTurnRenderer(decisions=[{"type": "reject"}])

        await runner.run_turn(agent, "edit file", renderer, "thread-1")

        self.assertEqual(renderer.approvals, [[interrupt]])
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "reject"}]})

    async def test_run_turn_returns_final_text_from_output_messages(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": [OutputMessage("final plan")]})])
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "plan", renderer, "thread-1")

        self.assertEqual(result.final_text, "final plan")

    async def test_repeated_tool_guard_diagnostic_reaches_real_mira_stream_and_terminal(self) -> None:
        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from agent.middleware.repeated_tool_call_guard import RepeatedToolCallMiddleware
        from tests.test_repeated_tool_call_guard import ScriptedModel, call, responses

        executed = []

        @tool
        def read_file(file_path: str) -> str:
            """Read a file."""
            executed.append(file_path)
            return "palindrome implementation"

        graph = create_agent(ScriptedModel(responses=responses([call(i) for i in range(9)])),
                             tools=[read_file], middleware=[RepeatedToolCallMiddleware()])
        renderer = RunTurnRenderer()
        result = await runner.run_turn(graph, "Inspect palindrome.py", renderer, "guard")
        self.assertEqual(len(executed), 3)
        self.assertIn("current agent turn has been stopped", result.final_text)
        self.assertIn("current agent turn has been stopped", "".join(event[1] for event in renderer.events if event[0] == "text"))
        with redirect_stdout(StringIO()) as captured:
            terminal = Renderer()
            terminal.text_delta(result.final_text)
            terminal.finish_main()
        self.assertIn("Recovery attempts exhausted (2)", strip_ansi(captured.getvalue()))

    def test_final_text_skips_trailing_compaction_summary(self) -> None:
        """Metadata-marked compaction summaries should not become the visible final reply."""
        self.assertEqual(
            final_text(
                {
                    "messages": [
                        OutputMessage("real reply"),
                        Message(text=COMPACTION_SUMMARY, additional_kwargs={"lc_source": "summarization"}),
                    ]
                }
            ),
            "real reply",
        )

    def test_final_text_returns_empty_for_only_compaction_summary(self) -> None:
        """A metadata-marked compaction-only output should not create an assistant reply."""
        self.assertEqual(
            final_text({"messages": [Message(text=COMPACTION_SUMMARY, additional_kwargs={"lc_source": "summarization"})]}),
            "",
        )

    def test_final_text_keeps_unmarked_summary_shaped_reply(self) -> None:
        """Summary-shaped replies remain visible without structural metadata."""
        self.assertEqual(final_text({"messages": [OutputMessage(SUMMARY_THEN_ANSWER)]}), SUMMARY_THEN_ANSWER)

    def test_final_text_keeps_unmarked_summary_only_reply(self) -> None:
        """Compaction wording alone must not hide an assistant reply."""
        self.assertEqual(final_text({"messages": [OutputMessage(COMPACTION_SUMMARY)]}), COMPACTION_SUMMARY)

    def test_final_text_skips_langchain_summarization_message(self) -> None:
        """DeepAgents summary metadata should hide a summary regardless of text shape."""
        summary = Message(text="internal summary", additional_kwargs={"lc_source": "summarization"})

        self.assertEqual(final_text({"messages": [OutputMessage("real reply"), summary]}), "real reply")

    def test_final_text_keeps_normal_markdown_headings(self) -> None:
        """Ordinary assistant markdown should render unless it matches compaction shape."""
        text = "## SUMMARY\nThis is a normal project summary, not a compacted session."

        self.assertEqual(final_text({"messages": [OutputMessage(text)]}), text)

    def test_final_text_ignores_ai_message_tool_call_repr(self) -> None:
        """Structured tool-call messages should not be persisted as assistant prose."""
        message = AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "Need to write a file."},
                {"type": "text", "text": "\n\n"},
                {
                    "type": "tool_call",
                    "id": "call-write",
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                },
            ],
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                    "id": "call-write",
                }
            ],
        )

        self.assertEqual(final_text({"messages": [message]}), "")

    def test_final_text_ignores_tool_messages(self) -> None:
        """Tool output should not be mistaken for assistant prose."""
        message = ToolMessage(content="raw tool output", name="execute", tool_call_id="call-execute")

        self.assertEqual(final_text({"messages": [message]}), "")

    async def test_run_turn_records_final_message_usage(self) -> None:
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            OutputMessage(
                                "done",
                                {"input_tokens": 5512, "output_tokens": 91, "total_tokens": 5603},
                            )
                        ]
                    }
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "use tokens", renderer, "thread-1")

        self.assertEqual(result.usage["input_tokens"], 5512)
        self.assertEqual(result.usage["output_tokens"], 91)
        self.assertEqual(result.usage["context_tokens"], 0)

    def test_commit_loop_usage_returns_per_loop_delta(self) -> None:
        result = runner.TurnResult()

        first = result.commit_loop_usage(
            {"messages": [OutputMessage("first", {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110})]}
        )
        second = result.commit_loop_usage(
            {"messages": [OutputMessage("second", {"input_tokens": 200, "output_tokens": 20, "total_tokens": 220})]}
        )

        self.assertEqual(first["input_tokens"], 100)
        self.assertEqual(first["output_tokens"], 10)
        self.assertEqual(second["input_tokens"], 200)
        self.assertEqual(second["output_tokens"], 20)
        self.assertEqual(result.usage["input_tokens"], 300)
        self.assertEqual(result.usage["output_tokens"], 30)

    def test_commit_loop_usage_uses_provider_total_when_reported(self) -> None:
        result = runner.TurnResult()

        usage = result.commit_loop_usage(
            {"messages": [OutputMessage("done", {"input_tokens": 1400, "output_tokens": 67, "total_tokens": 1467})]},
        )

        self.assertEqual(usage["input_tokens"], 1400)
        self.assertEqual(usage["output_tokens"], 67)
        self.assertEqual(usage["context_tokens"], 0)
        self.assertEqual(usage["context_source"], "unknown")
        self.assertEqual(result.usage["input_tokens"], 1400)
        self.assertEqual(result.usage["output_tokens"], 67)
        self.assertEqual(result.usage["context_tokens"], 0)
        self.assertEqual(result.usage["context_source"], "unknown")

    def test_commit_loop_usage_uses_provider_pair_above_visible_estimate(self) -> None:
        result = runner.TurnResult()

        result.add_usage(
            {
                "input_tokens": 9467,
                "output_tokens": 123,
                "context_tokens": 454,
                "context_source": "langchain_approx.count_tokens",
                "source": "usage_metadata",
            }
        )

        self.assertEqual(result.usage["input_tokens"], 9467)
        self.assertEqual(result.usage["output_tokens"], 123)
        self.assertEqual(result.usage["context_tokens"], 0)
        self.assertEqual(result.usage["context_source"], "unknown")

    def test_effective_request_uses_deepagents_count(self) -> None:
        calls = []

        class Summarization:
            def __init__(self) -> None:
                self.calls = 0

            def _count_tokens(self, *args: Any, **kwargs: Any) -> int:
                self.calls += 1
                return 1234

        summarization = Summarization()

        observer = ContextReportMiddleware(summarization)
        request = type("Request", (), {"messages": ["message"], "system_message": None, "tools": []})()
        with context_usage_scope(calls.append):
            observer.wrap_model_call(request, lambda value: value)

        self.assertEqual(summarization.calls, 1)
        self.assertEqual(calls[-1]["context_tokens"], 1234)
        self.assertEqual(calls[-1]["context_source"], "deepagents.summarization._count_tokens")

    def test_final_output_uses_latest_usage_message_only(self) -> None:
        """DeepAgents final state may contain older messages with stale usage."""
        usage = usage_from_output(
            {
                "messages": [
                    OutputMessage("first", {"input_tokens": 8000, "output_tokens": 100}),
                    {"role": "user", "content": "next request"},
                    OutputMessage("latest", {"input_tokens": 9200, "output_tokens": 200}),
                ]
            }
        )

        self.assertEqual(usage["input_tokens"], 9200)
        self.assertEqual(usage["output_tokens"], 200)
        self.assertEqual(usage["context_tokens"], 0)

    async def test_run_turn_does_not_sum_historical_final_message_usage(self) -> None:
        """Cumulative usage should add one current call per turn, not all state messages."""
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            OutputMessage("first", {"input_tokens": 8000, "output_tokens": 100}),
                        ]
                    }
                ),
                FakeStream(
                    output={
                        "messages": [
                            OutputMessage("first", {"input_tokens": 8000, "output_tokens": 100}),
                            {"role": "user", "content": "second request"},
                            OutputMessage("second", {"input_tokens": 9000, "output_tokens": 200}),
                        ]
                    }
                ),
                FakeStream(
                    output={
                        "messages": [
                            OutputMessage("first", {"input_tokens": 8000, "output_tokens": 100}),
                            OutputMessage("second", {"input_tokens": 9000, "output_tokens": 200}),
                            {"role": "user", "content": "third request"},
                            OutputMessage("third", {"input_tokens": 10000, "output_tokens": 300}),
                        ]
                    }
                ),
            ]
        )
        result = runner.TurnResult()

        for _ in range(3):
            stream = await agent.astream_events({"messages": []}, config={}, version="v3")
            result.commit_loop_usage(await stream.output())

        self.assertEqual(result.usage["input_tokens"], 27000)
        self.assertEqual(result.usage["output_tokens"], 600)
        self.assertEqual(result.usage["context_tokens"], 0)

    async def test_run_turn_does_not_invent_context_when_usage_is_missing(self) -> None:
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            {"role": "user", "content": "hello world"},
                            {"role": "assistant", "content": "OK"},
                        ]
                    }
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            agent,
            "use tokens",
            renderer,
            "thread-1",
        )

        self.assertEqual(result.usage["input_tokens"], 0)
        self.assertEqual(result.usage["output_tokens"], 0)
        self.assertEqual(result.usage["context_tokens"], 0)
        self.assertEqual(result.usage["source"], "unknown")

    async def test_run_turn_does_not_lower_provider_context_with_visible_text_estimate(self) -> None:
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            {"role": "user", "content": "hello world"},
                            OutputMessage(
                                "OK",
                                {"input_tokens": 5512, "output_tokens": 91, "total_tokens": 5603},
                            ),
                        ]
                    }
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            agent,
            "use tokens",
            renderer,
            "thread-1",
        )

        self.assertEqual(result.usage["input_tokens"], 5512)
        self.assertEqual(result.usage["output_tokens"], 91)
        self.assertEqual(result.usage["total_tokens"], 5603)
        self.assertEqual(result.usage["context_tokens"], 0)

    async def test_run_turn_records_tool_calls_and_results(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": []}, interrupts=[])])
        agent.streams[0].messages = AsyncItems([Message([{"id": "call-1", "name": "write_file", "args": {}}])])
        agent.streams[0].tool_calls = AsyncItems([ToolCall("write_file", {}, "permission denied for write on /x", "call-1")])
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "write", renderer, "thread-1")

        self.assertEqual(result.tool_calls, ["write_file"])
        self.assertIn("permission denied for write on /x", result.tool_results)

    async def test_run_turn_rejects_output_level_ai_message_tool_calls_without_execution(self) -> None:
        """Final AIMessage tool calls should not be recorded as executed tools."""
        message = AIMessage(
            content=[
                {"type": "text", "text": "\n\n"},
                {
                    "type": "tool_call",
                    "id": "call-write",
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                },
            ],
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                    "id": "call-write",
                }
            ],
        )
        agent = FakeAgent([FakeStream(output={"messages": [message]}, interrupts=[])])
        renderer = RunTurnRenderer()

        with self.assertRaisesRegex(RuntimeError, "unexecuted tool call"):
            await runner.run_turn(agent, "write", renderer, "thread-1")

        self.assertNotIn(
            ("tool_call", "write_file", {"file_path": "/story.txt", "content": "hello"}, "call-write"),
            renderer.events,
        )

    async def test_run_turn_native_resume_records_approved_filesystem_result(self) -> None:
        """Approved write calls should resume natively into tool output and LLM reply."""
        interrupt = {
            "action_requests": [
                {
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                }
            ],
            "review_configs": [
                {
                    "action_name": "write_file",
                    "allowed_decisions": ["approve", "edit", "reject"],
                }
            ],
        }
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(
                    output={
                        "messages": [
                            ToolMessage(
                                content="Successfully wrote to /story.txt",
                                name="write_file",
                                tool_call_id="call-write",
                            ),
                            OutputMessage("Wrote the story."),
                        ]
                    },
                    interrupts=[],
                ),
            ]
        )
        backend = FakeBackend()
        agent.mira_backend = backend
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        result = await runner.run_turn(agent, "write", renderer, "thread-1")

        self.assertEqual(backend.writes, [])
        self.assertEqual(result.final_text, "Wrote the story.")
        self.assertIn("Successfully wrote to /story.txt", result.tool_results)
        self.assertIn(("tool_result", "write_file", "Successfully wrote to /story.txt", "call-write"), renderer.events)
        self.assertEqual(len(agent.payloads), 2)
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertEqual(agent.payloads[1].goto, ())

    async def test_run_turn_native_resume_records_approved_execute_result(self) -> None:
        """Approved execute calls should resume natively into tool output and LLM reply."""
        interrupt = {
            "action_requests": [
                {
                    "name": "execute",
                    "args": {"command": "conda info --envs"},
                }
            ],
            "review_configs": [
                {
                    "action_name": "execute",
                    "allowed_decisions": ["approve", "edit", "reject"],
                }
            ],
        }
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(
                    output={
                        "messages": [
                            ToolMessage(content="env list", name="execute", tool_call_id="call-execute"),
                            OutputMessage("The envs are ai_agents and base. Here is a joke."),
                        ]
                    },
                    interrupts=[],
                ),
            ]
        )
        backend = FakeBackend()
        agent.mira_backend = backend
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        result = await runner.run_turn(agent, "execute", renderer, "thread-1")

        self.assertEqual(backend.commands, [])
        self.assertEqual(result.final_text, "The envs are ai_agents and base. Here is a joke.")
        self.assertNotEqual(result.final_text, "env list")
        self.assertIn("env list", result.tool_results)
        self.assertIn(("tool_result", "execute", "env list", "call-execute"), renderer.events)
        self.assertEqual(len(agent.payloads), 2)
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertEqual(agent.payloads[1].goto, ())

    async def test_run_turn_raises_when_native_resume_returns_unexecuted_approved_tool(self) -> None:
        """Approved tools should not be manually executed if native resume leaves them pending."""
        interrupt = {"action_requests": [{"name": "execute", "args": {"command": "conda info --envs"}}]}
        message = AIMessage(
            content=[
                {
                    "type": "tool_call",
                    "id": "call-execute",
                    "name": "execute",
                    "args": {"command": "conda info --envs"},
                },
            ],
            tool_calls=[
                {
                    "name": "execute",
                    "args": {"command": "conda info --envs"},
                    "id": "call-execute",
                }
            ],
        )
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": [message]}, interrupts=[]),
            ]
        )
        backend = FakeBackend()
        agent.mira_backend = backend
        renderer = RunTurnRenderer(decisions=[{"type": "approve"}])

        with self.assertRaisesRegex(RuntimeError, "native HITL resume returned unexecuted tool call") as caught:
            await runner.run_turn(agent, "execute", renderer, "thread-1")

        error_text = str(caught.exception)
        self.assertIn("diagnostic:", error_text)
        self.assertIn("interrupted=False", error_text)
        self.assertIn("stream_tool_calls_observed=False", error_text)
        self.assertIn("AIMessage", error_text)
        self.assertIn("execute", error_text)
        self.assertEqual(len(agent.payloads), 2)
        self.assertEqual(agent.payloads[1].resume, {"decisions": [{"type": "approve"}]})
        self.assertEqual(agent.payloads[1].goto, ())
        self.assertEqual(backend.commands, [])

    async def test_run_turn_does_not_execute_rejected_execute(self) -> None:
        """Rejected execute calls should remain unexecuted."""
        interrupt = {
            "action_requests": [
                {
                    "name": "execute",
                    "args": {"command": "conda env list"},
                }
            ]
        }
        message = AIMessage(
            content=[
                {
                    "type": "tool_call",
                    "id": "call-execute",
                    "name": "execute",
                    "args": {"command": "conda env list"},
                },
            ],
            tool_calls=[
                {
                    "name": "execute",
                    "args": {"command": "conda env list"},
                    "id": "call-execute",
                }
            ],
        )
        agent = FakeAgent(
            [
                FakeStream(output={"messages": []}, interrupts=[interrupt]),
                FakeStream(output={"messages": [message]}, interrupts=[]),
            ]
        )
        backend = FakeBackend()
        agent.mira_backend = backend
        renderer = RunTurnRenderer(decisions=[{"type": "reject"}])

        with self.assertRaisesRegex(RuntimeError, "unexecuted tool call"):
            await runner.run_turn(agent, "execute", renderer, "thread-1")

        self.assertEqual(backend.commands, [])

    async def test_run_turn_uses_tool_stream_as_canonical_normal_tool_display(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": []}, interrupts=[])])
        agent.streams[0].messages = AsyncItems([Message([{"name": "read_file", "args": {"path": "README.md"}}])])
        agent.streams[0].tool_calls = AsyncItems([ToolCall("read_file", {"path": "README.md"}, "contents")])
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "read", renderer, "thread-1")

        tool_blocks = [event for event in renderer.events if event[0] == "tool_call" and event[1] == "read_file"]
        self.assertEqual(len(tool_blocks), 1)
        self.assertEqual(result.tool_calls, ["read_file"])

    async def test_run_turn_records_execute_result_from_final_output_tool_message(self) -> None:
        """Always-allow execute should persist the result even if the tool stream omits output."""
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            ToolMessage(content="env list", name="execute", tool_call_id="call-execute"),
                            OutputMessage("The envs are ai_agents and base."),
                        ]
                    },
                    interrupts=[],
                )
            ]
        )
        agent.streams[0].tool_calls = AsyncItems(
            [IncompleteToolCall("execute", {"command": "conda env list"}, "", "call-execute")]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "execute", renderer, "thread-1")

        self.assertEqual(result.tool_calls, ["execute"])
        self.assertEqual(result.tool_results, ["env list"])
        self.assertEqual(result.final_text, "The envs are ai_agents and base.")
        self.assertIn(("tool_result", "execute", "env list", "call-execute"), renderer.events)

    async def test_run_turn_recovers_call_and_result_from_final_graph_state(self) -> None:
        call = {
            "name": "read_file",
            "args": {"file_path": "README.md"},
            "id": "call-read",
        }
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            AIMessage(content=[], tool_calls=[call]),
                            ToolMessage(
                                content="contents",
                                name="read_file",
                                tool_call_id="call-read",
                            ),
                            OutputMessage("Done."),
                        ]
                    },
                    interrupts=[],
                )
            ]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "read", renderer, "thread-1")

        lifecycle = [
            event
            for event in renderer.events
            if event[0] in {"tool_call", "tool_result"}
        ]
        self.assertEqual(
            lifecycle,
            [
                (
                    "tool_call",
                    "read_file",
                    {"file_path": "README.md"},
                    "call-read",
                ),
                ("tool_result", "read_file", "contents", "call-read"),
            ],
        )
        self.assertEqual(result.tool_calls, ["read_file"])
        self.assertEqual(result.tool_results, ["contents"])

    async def test_run_turn_recovers_only_lifecycle_added_after_checkpoint_baseline(self) -> None:
        old_call = {
            "name": "ls",
            "args": {"path": "."},
            "id": "call-old",
        }
        new_call = {
            "name": "read_file",
            "args": {"file_path": "README.md"},
            "id": "call-new",
        }
        historical = [
            AIMessage(content=[], tool_calls=[old_call]),
            ToolMessage(content="old listing", name="ls", tool_call_id="call-old"),
        ]
        output = {
            "messages": [
                *historical,
                AIMessage(content=[], tool_calls=[new_call]),
                ToolMessage(content="new contents", name="read_file", tool_call_id="call-new"),
                OutputMessage("Done."),
            ]
        }
        agent = FakeRubricAgent([FakeStream(output=output)], {"messages": historical})
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "continue", renderer, "thread-1")

        lifecycle = [event for event in renderer.events if event[0] in {"tool_call", "tool_result"}]
        self.assertEqual(
            lifecycle,
            [
                ("tool_call", "read_file", {"file_path": "README.md"}, "call-new"),
                ("tool_result", "read_file", "new contents", "call-new"),
            ],
        )
        self.assertEqual(result.tool_calls, ["read_file"])
        self.assertEqual(result.tool_results, ["new contents"])

    async def test_run_turn_subtracts_repeated_idless_history_by_occurrence(self) -> None:
        call = {"type": "ai", "tool_calls": [{"name": "read_file", "args": {"file_path": "same.md"}}]}
        tool_result = {
            "type": "tool",
            "name": "read_file",
            "content": "same contents",
            "tool_call_id": "",
        }
        historical = [call, tool_result, call, tool_result]
        output = {"messages": [*historical, call, tool_result, OutputMessage("Done.")]}
        agent = FakeRubricAgent([FakeStream(output=output)], {"messages": historical})
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "again", renderer, "thread-1")

        self.assertEqual(result.tool_calls, ["read_file"])
        self.assertEqual(result.tool_results, ["same contents"])

    async def test_run_turn_skips_fallback_when_checkpoint_baseline_fails(self) -> None:
        call = {"name": "read_file", "args": {"file_path": "README.md"}, "id": "call-read"}
        output = {
            "messages": [
                AIMessage(content=[], tool_calls=[call]),
                ToolMessage(content="contents", name="read_file", tool_call_id="call-read"),
                OutputMessage("Done."),
            ]
        }
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            BrokenCheckpointAgent([FakeStream(output=output)]),
            "read",
            renderer,
            "thread-1",
        )

        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.tool_results, [])
        self.assertFalse(any(event[0] in {"tool_call", "tool_result"} for event in renderer.events))

    async def test_wrong_stage_control_error_is_recovered_on_original_tool_bubble(self) -> None:
        call = {
            "name": "finalize_plan",
            "args": {"title": "Existing Plan"},
            "id": "call-wrong-stage",
        }
        output = {
            "messages": [
                AIMessage(content=[], tool_calls=[call]),
                ToolMessage(
                    content="finalize_plan is unavailable during plan_research; call show_plan.",
                    name="finalize_plan",
                    tool_call_id="call-wrong-stage",
                    status="error",
                ),
                OutputMessage("Recovered."),
            ]
        }
        renderer = RunTurnRenderer()

        result = await runner.run_turn(FakeAgent([FakeStream(output=output)]), "show it", renderer, "thread-1")

        self.assertEqual(result.tool_calls, ["finalize_plan"])
        self.assertEqual(
            result.tool_results,
            ["finalize_plan is unavailable during plan_research; call show_plan."],
        )
        self.assertIn(
            (
                "tool_error",
                "finalize_plan",
                "finalize_plan is unavailable during plan_research; call show_plan.",
                "call-wrong-stage",
            ),
            renderer.events,
        )

    async def test_run_turn_recovers_failed_final_output_tool_message(self) -> None:
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            ToolMessage(
                                content="file not found",
                                name="read_file",
                                tool_call_id="call-read",
                                status="error",
                            ),
                            OutputMessage("I will try another path."),
                        ]
                    },
                    interrupts=[],
                )
            ]
        )
        agent.streams[0].tool_calls = AsyncItems(
            [IncompleteToolCall("read_file", {"path": "missing.txt"}, "", "call-read")]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "read", renderer, "thread-1")

        self.assertEqual(result.tool_results, ["file not found"])
        self.assertIn(("tool_error", "read_file", "file not found", "call-read"), renderer.events)

    async def test_run_turn_deduplicates_tool_stream_and_final_output_results(self) -> None:
        """Final output ToolMessages should not duplicate already streamed tool results."""
        agent = FakeAgent(
            [
                FakeStream(
                    output={
                        "messages": [
                            AIMessage(
                                content=[],
                                tool_calls=[
                                    {
                                        "name": "execute",
                                        "args": {"command": "conda env list"},
                                        "id": "call-execute",
                                    }
                                ],
                            ),
                            ToolMessage(content="env list", name="execute", tool_call_id="call-execute"),
                            OutputMessage("Done."),
                        ]
                    },
                    interrupts=[],
                )
            ]
        )
        agent.streams[0].tool_calls = AsyncItems(
            [ToolCall("execute", {"command": "conda env list"}, "env list", "call-execute")]
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "execute", renderer, "thread-1")

        self.assertEqual(result.tool_results, ["env list"])
        call_events = [event for event in renderer.events if event[:2] == ("tool_call", "execute")]
        self.assertEqual(
            call_events,
            [
                (
                    "tool_call",
                    "execute",
                    {"command": "conda env list"},
                    "call-execute",
                )
            ],
        )
        result_events = [event for event in renderer.events if event[:2] == ("tool_result", "execute")]
        self.assertEqual(result_events, [("tool_result", "execute", "env list", "call-execute")])

    def test_equal_outputs_from_distinct_call_ids_remain_separate(self) -> None:
        result = runner.TurnResult()

        self.assertTrue(result.record_tool_result("same output", "call-one", "read_file"))
        self.assertTrue(result.record_tool_result("same output", "call-two", "read_file"))
        self.assertFalse(result.record_tool_result("same output", "call-two", "read_file"))
        self.assertEqual(result.tool_results, ["same output", "same output"])

    async def test_tool_call_stream_accepts_documented_fields(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        calls = AsyncItems(
            [
                DocumentedToolCall(
                    "eval",
                    {"code": "1 + 1"},
                    output_deltas=AsyncItems(["<stdout>ok</stdout>", "<result>2</result>"]),
                    call_id="call-doc",
                )
            ]
        )

        await consume_tool_calls(calls, renderer, result)

        self.assertEqual(result.tool_calls, ["eval"])
        self.assertEqual(result.tool_results, ["<stdout>ok</stdout><result>2</result>"])
        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "eval", {"code": "1 + 1"}, "call-doc"),
                ("tool_result", "eval", "<stdout>ok</stdout><result>2</result>", "call-doc"),
            ],
        )

    async def test_paused_tool_without_payload_does_not_consume_resumed_result(self) -> None:
        for as_dict in (False, True):
            with self.subTest(as_dict=as_dict):
                renderer = RecordingRenderer()
                result = runner.TurnResult()
                call = DocumentedToolCall("eval", {}, output_deltas=AsyncItems([]), call_id="paused")
                await watch_tool_result(vars(call) if as_dict else call, "eval", "paused", renderer, result)
                self.assertEqual(result.tool_results, [])
                self.assertEqual(renderer.events, [])
                resumed = DocumentedToolCall("eval", {}, output="completed", call_id="paused")
                await watch_tool_result(resumed, "eval", "paused", renderer, result)
                self.assertEqual(result.tool_results, ["completed"])

    async def test_explicit_empty_tool_output_is_still_a_completed_result(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        call = DocumentedToolCall("eval", {}, output="", call_id="empty")
        await watch_tool_result(call, "eval", "empty", renderer, result)
        self.assertEqual(result.tool_results, [""])
        self.assertEqual(renderer.events, [("tool_result", "eval", "", "empty")])

    async def test_tool_call_stream_does_not_double_subscribe_output_deltas(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        call = DoubleSubscribeToolCall()

        await consume_tool_calls(AsyncItems([call]), renderer, result)

        self.assertEqual(call.output_deltas.subscribers, 1)
        self.assertEqual(result.tool_results, ["<stdout>ok</stdout><result>2</result>"])
        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "eval", {"code": "1 + 1"}, "call-single"),
                ("tool_result", "eval", "<stdout>ok</stdout><result>2</result>", "call-single"),
            ],
        )

    async def test_tool_call_stream_defers_ambiguous_projection_errors(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        projected_errors = []

        await consume_tool_calls(
            AsyncItems(
                [
                    DocumentedToolCall(
                        "dynamic_tool",
                        {},
                        error="projected failure",
                        call_id="call-projected",
                    )
                ]
            ),
            renderer,
            result,
            projected_errors,
        )

        self.assertEqual(
            renderer.events,
            [("tool_call", "dynamic_tool", {}, "call-projected")],
        )
        self.assertEqual(result.tool_results, [])

        render_projected_tool_errors(projected_errors, renderer, result)

        self.assertEqual(
            renderer.events[-1],
            ("tool_error", "dynamic_tool", "projected failure", "call-projected"),
        )
        self.assertEqual(result.tool_results, ["projected failure"])

    async def test_tool_call_stream_still_renders_real_projection_errors(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()

        await consume_tool_calls(
            AsyncItems(
                [
                    DocumentedToolCall(
                        "dynamic_tool",
                        {},
                        error=RuntimeError("tool crashed"),
                        call_id="call-error",
                    )
                ]
            ),
            renderer,
            result,
        )

        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "dynamic_tool", {}, "call-error"),
                ("tool_error", "dynamic_tool", "tool crashed", "call-error"),
            ],
        )
        self.assertEqual(result.tool_results, ["tool crashed"])

    async def test_run_turn_maps_parallel_task_requests_by_native_cause(self) -> None:
        stream = FakeStream(output={"messages": []})
        stream.tool_calls = AsyncItems(
            [
                DocumentedToolCall("task", {"description": "first request"}, call_id="task-1"),
                DocumentedToolCall("task", {"description": "second request"}, call_id="task-2"),
            ]
        )
        first = Subagent(
            "general-purpose [one]",
            [ToolCall("noop", {}, "one")],
            task_input="",
            path=["tools:pregel-1"],
        )
        first.cause = {"type": "toolCall", "tool_call_id": "task-1"}
        first.trigger_call_id = "pregel-1"
        second = Subagent(
            "general-purpose [two]",
            [ToolCall("noop", {}, "two")],
            task_input="",
            path=["tools:pregel-2"],
        )
        second.cause = {"type": "toolCall", "tool_call_id": "task-2"}
        second.trigger_call_id = "pregel-2"
        stream.subagents = AsyncItems([second, first])
        renderer = RunTurnRenderer()

        await runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")

        starts = [event for event in renderer.events if event[0] == "subagent_started"]
        self.assertEqual(
            starts,
            [
                ("subagent_started", "general-purpose [two]", "second request"),
                ("subagent_started", "general-purpose [one]", "first request"),
            ],
        )

    async def test_prepare_commands_complete_with_sanitized_results(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        calls = AsyncItems(
            [
                ToolCall(
                    "prepare_goal",
                    {"objective": "Ship it."},
                    Command(update={"planning_stage": "goal_finalize"}),
                    "call-goal",
                ),
                ToolCall(
                    "prepare_plan",
                    {"objective": "Ship it."},
                    Command(update={"planning_stage": "plan_finalize"}),
                    "call-plan",
                ),
            ]
        )

        await consume_tool_calls(calls, renderer, result)

        self.assertEqual(
            [event for event in renderer.events if event[0] == "tool_result"],
            [
                (
                    "tool_result",
                    "prepare_goal",
                    "Success Criteria ready; finalizing Goal.",
                    "call-goal",
                ),
                (
                    "tool_result",
                    "prepare_plan",
                    "Success Criteria ready; finalizing Plan.",
                    "call-plan",
                ),
            ],
        )
        self.assertEqual(
            result.tool_results,
            [
                "Success Criteria ready; finalizing Goal.",
                "Success Criteria ready; finalizing Plan.",
            ],
        )

    async def test_incomplete_tool_call_stream_item_does_not_await_output(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        blocked = BlockingOutput()

        await consume_tool_calls(AsyncItems([IncompleteToolCall("write_file", {"file_path": "/x"}, blocked, "call-1")]), renderer, result)

        self.assertFalse(blocked.awaited)
        self.assertEqual(result.tool_calls, ["write_file"])
        self.assertEqual(result.tool_results, [])
        self.assertEqual(renderer.events, [("tool_call", "write_file", {"file_path": "/x"}, "call-1")])

    async def test_incomplete_tool_completion_does_not_block_later_call(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        first = LiveToolCall("read_file", {"path": "one"}, "one", "call-one")
        second = ToolCall("read_file", {"path": "two"}, "two", "call-two")

        consuming = asyncio.create_task(consume_tool_calls(AsyncItems([first, second]), renderer, result))
        await asyncio.wait_for(first.started.wait(), timeout=1)

        self.assertIn(("tool_call", "read_file", {"path": "two"}, "call-two"), renderer.events)
        first.release.set()
        await consuming

        self.assertEqual(result.tool_results, ["two", "one"])

    async def test_live_tool_results_render_in_reverse_completion_order(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        first = LiveToolCall("read_file", {"path": "one"}, "one", "call-one")
        second = LiveToolCall("read_file", {"path": "two"}, "two", "call-two")

        consuming = asyncio.create_task(consume_tool_calls(AsyncItems([first, second]), renderer, result))
        await asyncio.wait_for(asyncio.gather(first.started.wait(), second.started.wait()), timeout=1)
        second.release.set()
        await asyncio.sleep(0)
        first.release.set()
        await consuming

        result_events = [event for event in renderer.events if event[0] == "tool_result"]
        self.assertEqual(
            result_events,
            [
                ("tool_result", "read_file", "two", "call-two"),
                ("tool_result", "read_file", "one", "call-one"),
            ],
        )

    async def test_live_tool_error_renders_when_call_finishes(self) -> None:
        renderer = RecordingRenderer()
        call = LiveToolCall("execute", {"command": "bad"}, "", "call-error", error="boom")

        consuming = asyncio.create_task(consume_tool_calls(AsyncItems([call]), renderer))
        await asyncio.wait_for(call.started.wait(), timeout=1)
        call.release.set()
        await consuming

        self.assertIn(("tool_error", "execute", "boom", "call-error"), renderer.events)

    async def test_live_tool_error_drains_before_surrounding_stream_failure(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        call = LiveToolCall("execute", {"command": "bad"}, "", "call-error", error="boom")

        async def failing_calls() -> Any:
            yield call
            await call.started.wait()
            call.release.set()
            raise RuntimeError("graph failed")

        with self.assertRaisesRegex(RuntimeError, "graph failed"):
            await consume_tool_calls(failing_calls(), renderer, result)

        self.assertIn(("tool_error", "execute", "boom", "call-error"), renderer.events)
        self.assertEqual(result.tool_results, ["boom"])
        self.assertTrue(call.completed)
        self.assertFalse(call.cancelled)

    async def test_empty_live_tool_error_uses_visible_fallback(self) -> None:
        renderer = RecordingRenderer()
        call = DocumentedToolCall("execute", {"command": "bad"}, error="", call_id="call-error")

        await consume_tool_calls(AsyncItems([call]), renderer)

        self.assertIn(("tool_error", "execute", "tool failed", "call-error"), renderer.events)

    async def test_failed_retries_remain_separate_from_successful_retry(self) -> None:
        renderer = RecordingRenderer()
        calls = [
            DocumentedToolCall("read_file", {"path": "missing.txt"}, error="first", call_id="call-1"),
            DocumentedToolCall("read_file", {"path": "missing.txt"}, error="second", call_id="call-2"),
            DocumentedToolCall("read_file", {"path": "missing.txt"}, output="contents", call_id="call-3"),
        ]

        await consume_tool_calls(AsyncItems(calls), renderer)

        self.assertEqual(
            [event for event in renderer.events if event[0] in {"tool_error", "tool_result"}],
            [
                ("tool_error", "read_file", "first", "call-1"),
                ("tool_error", "read_file", "second", "call-2"),
                ("tool_result", "read_file", "contents", "call-3"),
            ],
        )

    async def test_watcher_failure_is_collected_without_stopping_other_results(self) -> None:
        renderer = RecordingRenderer()
        broken = FailingToolCall("read_file", {"path": "bad"}, "", "call-bad")
        good = ToolCall("read_file", {"path": "good"}, "contents", "call-good")

        await consume_tool_calls(AsyncItems([broken, good]), renderer)

        self.assertIn(("tool_result", "read_file", "contents", "call-good"), renderer.events)

    async def test_broken_watcher_is_cancelled_after_bounded_shutdown(self) -> None:
        renderer = RecordingRenderer()
        call = LiveToolCall("read_file", {"path": "never"}, "never", "call-never")
        started = asyncio.get_running_loop().time()

        await consume_tool_calls(AsyncItems([call]), renderer)

        elapsed = asyncio.get_running_loop().time() - started
        self.assertTrue(call.cancelled)
        self.assertLess(elapsed, 0.5)

    async def test_cancelling_tool_stream_cleans_up_completion_watcher(self) -> None:
        renderer = RecordingRenderer()
        call = LiveToolCall("read_file", {"path": "never"}, "never", "call-never")
        stream = OpenToolCalls(call)
        consuming = asyncio.create_task(consume_tool_calls(stream, renderer))
        await asyncio.wait_for(call.started.wait(), timeout=1)

        consuming.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await consuming

        self.assertTrue(call.cancelled)

    async def test_live_result_arrives_before_overall_turn_finishes(self) -> None:
        call = LiveToolCall("read_file", {"path": "README.md"}, "contents", "call-read")
        stream = FakeStream(output={"messages": [OutputMessage("Done.")]}, tool_calls=[call])
        stream.messages = BlockingItems()
        agent = FakeAgent([stream])
        renderer = RunTurnRenderer()
        turn = asyncio.create_task(runner.run_turn(agent, "read", renderer, "thread-1"))
        await asyncio.wait_for(call.started.wait(), timeout=1)

        call.release.set()
        for _ in range(20):
            if ("tool_result", "read_file", "contents", "call-read") in renderer.events:
                break
            await asyncio.sleep(0)

        self.assertIn(("tool_result", "read_file", "contents", "call-read"), renderer.events)
        self.assertFalse(turn.done())
        stream.messages.release.set()
        result = await turn
        self.assertEqual(result.final_text, "Done.")

    async def test_live_task_result_arrives_before_following_message_stream(self) -> None:
        task_output = Command(
            update={
                "messages": [
                    ToolMessage(content="child output", tool_call_id="task-1")
                ]
            }
        )
        call = LiveToolCall("task", {"description": "inspect timing"}, task_output, "task-1")
        stream = FakeStream(
            output={
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "task",
                                "args": {"description": "inspect timing"},
                                "id": "task-1",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    ToolMessage(content="child output", tool_call_id="task-1"),
                    AIMessage(content="Done."),
                ]
            },
            tool_calls=[call],
        )
        stream.messages = BlockingItems()
        renderer = RunTurnRenderer()
        turn = asyncio.create_task(
            runner.run_turn(FakeAgent([stream]), "delegate", renderer, "thread-1")
        )
        await asyncio.wait_for(
            asyncio.gather(call.started.wait(), stream.messages.started.wait()),
            timeout=1,
        )

        call.release.set()
        for _ in range(20):
            if ("tool_result", "task", "child output", "task-1") in renderer.events:
                break
            await asyncio.sleep(0)

        self.assertIn(("tool_result", "task", "child output", "task-1"), renderer.events)
        self.assertFalse(turn.done())
        stream.messages.release.set()
        result = await turn
        self.assertEqual(result.final_text, "Done.")
        self.assertEqual(
            renderer.events.count(("tool_result", "task", "child output", "task-1")),
            1,
        )

    async def test_parallel_tasks_watch_native_success_and_error_completions(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        error = ToolMessage(
            content="task failed",
            tool_call_id="task-2",
            status="error",
        )
        calls = AsyncItems(
            [
                DocumentedToolCall(
                    "task",
                    {"description": "first"},
                    output_deltas=AsyncItems([]),
                    output=Command(
                        update={
                            "messages": [
                                ToolMessage(content="first output", tool_call_id="task-1")
                            ]
                        }
                    ),
                    call_id="task-1",
                ),
                DocumentedToolCall(
                    "task",
                    {"description": "second"},
                    output_deltas=AsyncItems([]),
                    output=Command(update={"messages": [error]}),
                    call_id="task-2",
                ),
                DocumentedToolCall(
                    "task",
                    {"description": "idless"},
                    output_deltas=AsyncItems([]),
                    output=Command(
                        update={
                            "messages": [
                                ToolMessage(content="idless output", tool_call_id="")
                            ]
                        }
                    ),
                ),
            ]
        )

        await consume_tool_calls(calls, renderer, result)

        self.assertEqual(result.tool_calls, ["task", "task", "task"])
        self.assertCountEqual(
            result.tool_results,
            ["first output", "task failed", "idless output"],
        )
        self.assertCountEqual(
            [event for event in renderer.events if event[0] in {"tool_result", "tool_error"}],
            [
                ("tool_result", "task", "first output", "task-1"),
                ("tool_error", "task", "task failed", "task-2"),
                ("tool_result", "task", "idless output", ""),
            ],
        )

    async def test_cancelling_task_tool_stream_cleans_up_completion_watcher(self) -> None:
        renderer = RecordingRenderer()
        call = LiveToolCall("task", {"description": "never"}, "never", "task-never")
        stream = OpenToolCalls(call)
        consuming = asyncio.create_task(consume_tool_calls(stream, renderer))
        await asyncio.wait_for(call.started.wait(), timeout=1)

        consuming.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await consuming

        self.assertTrue(call.cancelled)

    async def test_task_tool_calls_emit_immediately_without_waiting_for_output(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        blocked = BlockingOutput()
        calls = AsyncItems(
            [
                DocumentedToolCall("task", {"description": "one"}, output=blocked, call_id="task-1"),
                DocumentedToolCall("task", {"description": "two"}, call_id="task-2"),
            ]
        )

        await consume_tool_calls(calls, renderer, result)

        self.assertFalse(blocked.awaited)
        self.assertEqual(result.tool_calls, ["task", "task"])
        self.assertEqual(result.tool_results, [])
        self.assertEqual(
            [event[1][0]["id"] for event in renderer.events if event[0] == "delegation_started"],
            ["task-1", "task-2"],
        )

    async def test_tool_call_stream_prefers_documented_error_field(self) -> None:
        renderer = RecordingRenderer()
        calls = AsyncItems(
            [
                {
                    "id": "call-error",
                    "tool_name": "eval",
                    "input": {"code": "bad()"},
                    "completed": True,
                    "output_deltas": ["partial output"],
                    "error": "boom",
                }
            ]
        )

        await consume_tool_calls(calls, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "eval", {"code": "bad()"}, "call-error"),
                ("tool_error", "eval", "boom", "call-error"),
            ],
        )

    async def test_run_turn_strips_blank_leading_reply_gap(self) -> None:
        agent = FakeAgent([FakeStream(output={"messages": [OutputMessage("\n\nHello")]} )])
        renderer = RunTurnRenderer()

        result = await runner.run_turn(agent, "hello", renderer, "thread-1")

        self.assertEqual(result.final_text, "Hello")

    async def test_task_tool_calls_are_hidden(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    [
                        {"name": "task", "args": {"description": "delegate"}},
                        {"name": "read_file", "args": {"path": "README.md"}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                (
                    "delegation_started",
                    [{"name": "task", "args": {"description": "delegate"}}],
                ),
                ("tool_call", "read_file", {"path": "README.md"}, ""),
            ],
        )

    async def test_planning_response_status_is_streamed_byte_visible(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    text=AsyncItems(
                        ["调查完成。\n", "RESPONSE_STATUS", ": COMPLETE", "\n\n"]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        visible = "".join(event[1] for event in renderer.events if event[0] == "text")
        self.assertEqual(visible, "调查完成。\nRESPONSE_STATUS: COMPLETE\n\n")

    async def test_response_status_text_is_not_specially_filtered(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    text=AsyncItems(
                        ["RESPONSE_STATUS: COMPLETE \n", "This line remains visible."]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            "".join(event[1] for event in renderer.events if event[0] == "text"),
            "RESPONSE_STATUS: COMPLETE \nThis line remains visible.",
        )

    async def test_internal_planning_feedback_stream_is_hidden(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(["hidden reasoning"]),
                    text=AsyncItems(["hidden feedback"]),
                    additional_kwargs={"lc_source": CORRECTION_SOURCE},
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [])

    async def test_correction_custom_events_preserve_prose_and_render_details(self) -> None:
        stream = FakeStream(
            output={"messages": [OutputMessage(PLANNING_RESPONSE_STATUS_FAILURE)]},
            custom_events=[
                {
                    "type": CORRECTION_EVENT,
                    "protocol": "plan_response_status",
                    "workflow": "Plan",
                    "failed_check": "RESPONSE_STATUS: NEEDS_RESEARCH had no tool call.",
                    "retry_prompt": "Perform the research now.",
                    "attempt": 1,
                    "max_retries": 2,
                },
            ],
        )
        renderer = RunTurnRenderer()

        result = await runner.run_turn(
            FakeAgent([stream]),
            "investigate",
            renderer,
            "thread-1",
            planning_stage="plan_research",
        )

        corrections = [event for event in renderer.events if event[0] == "correction"]
        self.assertEqual(len(corrections), 1)
        self.assertEqual(corrections[0][1]["workflow"], "Plan")
        self.assertEqual(corrections[0][1]["retry_prompt"], "Perform the research now.")
        self.assertEqual(result.final_text, PLANNING_RESPONSE_STATUS_FAILURE)

    async def test_message_finalized_task_calls_are_hidden_in_runner_mode(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([Message([{"name": "task", "args": {"description": "delegate"}}])])

        await consume_messages(messages, renderer, render_normal_tools=False)

        self.assertEqual(renderer.events, [])

    async def test_invocation_metadata_hides_arbitrary_summary_stream_and_keeps_usage(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        registry = MessageInvocationMetadata()
        registry.record("summary-1", {"lc_source": "summarization"})
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(["This wording has no compaction markers."]),
                    text=AsyncItems(["Nor does this output."]),
                    message_id="summary-1",
                    usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
                )
            ]
        )

        await consume_messages(messages, renderer, result, invocation_metadata=registry)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])
        self.assertEqual(result._stream_usage["total_tokens"], 40)

    async def test_invocation_metadata_hides_criteria_stream_and_keeps_usage(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()
        registry = MessageInvocationMetadata()
        registry.record("criteria-1", {"lc_source": "success_criteria"})
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(["Drafting internal criteria."]),
                    text=AsyncItems(["- Exact generated criterion."]),
                    message_id="criteria-1",
                    usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
                )
            ]
        )

        await consume_messages(messages, renderer, result, invocation_metadata=registry)

        self.assertEqual(renderer.events, [])
        self.assertEqual(result._stream_usage["total_tokens"], 25)

    async def test_compaction_words_in_normal_reasoning_and_text_remain_visible(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(["I should summarize and compact this explanation."]),
                    text=AsyncItems(["Here is the compact conversation summary."]),
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("reasoning", "I should summarize and compact this explanation."),
                ("text", "Here is the compact conversation summary."),
            ],
        )

    async def test_metadata_transformer_records_summary_source_before_message_consumption(self) -> None:
        registry = MessageInvocationMetadata()
        transformer = MessageInvocationMetadataTransformer((), registry)
        transformer.process(
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": (
                        {"event": "message-start", "id": "summary-raw"},
                        {"lc_source": "summarization", "langgraph_node": "tools"},
                    ),
                },
            }
        )
        message = RawMessageStream(
            [{"delta": {"type": "reasoning-delta", "reasoning": "arbitrary internal work"}}],
            message_id="summary-raw",
        )
        renderer = RecordingRenderer()

        await consume_messages(AsyncItems([message]), renderer, invocation_metadata=registry)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_marked_compaction_reasoning_is_hidden(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n1. **Analyze the Request:**\n",
                            "* **Role:** Context Extraction Assistant\n",
                            "* **Primary Objective:** Extract the highest quality/most relevant context ",
                            "from the conversation history to replace it due to token limits.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_compaction_reasoning_regardless_of_shape(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n",
                            "1. **Analyze the Request:**\n",
                            "   * **Role:** Context Extraction Assistant.\n",
                            "   * **Objective:** Extract the highest quality/most relevant context ",
                            "from the conversation history to replace it due to nearing token limits.\n",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_long_compaction_reasoning_preamble(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n" + ("Review the existing conversation. " * 60),
                            "\n* **Role:** Context Extraction Assistant\n",
                            "* **Primary Objective:** Extract context from the conversation history ",
                            "to replace it due to token limits.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_langchain_summary_prompt_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "I need to follow the internal instructions.\n\n",
                            DEFAULT_SUMMARY_PROMPT.split("{messages}", 1)[0],
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_summarization_metadata_hides_reasoning_and_text(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(["I am extracting context from the transcript."]),
                    text=AsyncItems(["SESSION INTENT\n", "This should not be recorded."]),
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [("compaction_started",), ("compaction_finished",)],
        )

    async def test_normal_turn_after_summarization_metadata_still_renders(self) -> None:
        renderer = RecordingRenderer()

        await consume_messages(
            AsyncItems([CompactionMessage(reasoning=AsyncItems(["internal summary"]), text=AsyncItems(["hidden"]))]),
            renderer,
        )
        await consume_messages(
            AsyncItems([Message(reasoning=AsyncItems(["thinking"]), text=AsyncItems(["visible answer"]))]),
            renderer,
        )

        self.assertEqual(
            renderer.events,
            [
                ("compaction_started",),
                ("compaction_finished",),
                ("reasoning", "thinking"),
                ("text", "visible answer"),
            ],
        )

    async def test_summarization_metadata_hides_raw_message_stream(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionRawMessageStream(
                    [
                        {"type": "reasoning-delta", "reasoning": "internal"},
                        {"type": "text-delta", "text": "hidden"},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [("compaction_started",), ("compaction_finished",)],
        )

    async def test_compaction_after_tool_result_is_hidden_before_next_answer(self) -> None:
        renderer = RecordingRenderer()
        result = runner.TurnResult()

        await consume_tool_calls(AsyncItems([ToolCall("read_file", {"path": "x"}, "contents", "call-1")]), renderer, result)
        await consume_messages(AsyncItems([CompactionMessage(text=AsyncItems(["internal summary"]))]), renderer)
        await consume_messages(AsyncItems([Message(text=AsyncItems(["now answering"]))]), renderer)

        self.assertEqual(
            renderer.events,
            [
                ("tool_call", "read_file", {"path": "x"}, "call-1"),
                ("tool_result", "read_file", "contents", "call-1"),
                ("compaction_started",),
                ("compaction_finished",),
                ("text", "now answering"),
            ],
        )

    async def test_summarization_engine_preparation_does_not_wrap_summary_calls(self) -> None:
        class Engine:
            def __init__(self) -> None:
                self.calls = 0

            async def _acreate_summary(self) -> str:
                self.calls += 1
                return "summary"

        engine = Engine()
        original = engine._acreate_summary
        prepare_summarization_engine(engine)

        self.assertEqual(await engine._acreate_summary(), "summary")
        self.assertEqual(engine.calls, 1)
        self.assertEqual(engine._acreate_summary, original)

    def test_compaction_archive_sanitizer_strips_reasoning_internals(self) -> None:
        message = AIMessage(
            content=[
                {"type": "reasoning", "reasoning": "internal chain of thought"},
                {"type": "text", "text": "Visible reply."},
                {
                    "type": "tool_call",
                    "id": "call-write",
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                },
            ],
            additional_kwargs={
                "reasoning_content": "internal chain of thought",
                "tool_calls": ["ChoiceDeltaToolCall(...)"],
            },
            tool_calls=[
                {
                    "name": "write_file",
                    "args": {"file_path": "/story.txt", "content": "hello"},
                    "id": "call-write",
                }
            ],
        )

        sanitized = sanitize_messages_for_archive([message])
        rendered = repr(sanitized[0])

        self.assertIn("Visible reply.", rendered)
        self.assertIn("Tool call: write_file", rendered)
        self.assertNotIn("reasoning_content", rendered)
        self.assertNotIn("internal chain", rendered)
        self.assertNotIn("ChoiceDeltaToolCall", rendered)

    async def test_metadata_hides_summary_extraction_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "The user wants me to extract context from a conversation history that has already been summarized. ",
                            "The conversation history has been saved to a file and a condensed summary is provided. ",
                            "My task is to extract the most relevant context to replace this conversation history. ",
                            "I should structure this according to the required format (SESSION INTENT, SUMMARY, ARTIFACTS, NEXT STEPS).",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_partial_summary_extraction_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "The user is asking me to extract context from a conversation history that has already ",
                            "been summarized. This appears to be a meta-task where I need to create a",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_session_compaction_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "The user wants me to extract context from the conversation history. Looking at the messages provided:\n\n",
                            "1. Human asked to write a 10-word short story to a file\n",
                            "2. The AI responded with reasoning and made a tool call to write_file.\n\n",
                            "## SESSION INTENT\nWrite a 10-word short story to a file.\n\n",
                            "## SUMMARY\nThe task has been completed.\n\n",
                            "## ARTIFACTS\nFile created: `/mira-short-story.txt`.\n\n",
                            "## NEXT STEPS\nNone.\n\n",
                            "Let me structure this properly following the instructions.\n",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_screenshot_style_compaction_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            'The user wants me to extract context from the conversation history provided. This is a "context compaction test" ',
                            "where I need to summarize the most important information so that the conversation history can be replaced with this summary, freeing up token space.\n\n",
                            "Looking at the conversation:\n1. Human asked for an 800-word plain text field report in chat.\n",
                            "For context extraction purposes:\n- SESSION INTENT: Write a report.\n- SUMMARY: The task is done.\n",
                            "- ARTIFACTS: None.\n- NEXT STEPS: None - the task is complete.\n\n",
                            "Let me structure this properly according to the instructions:",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_entire_reasoning_stream_from_first_delta(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "I am reviewing a normal request. " * 50,
                            "Context Extraction Assistant: your sole objective is to extract the highest quality/most relevant context.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_most_important_context_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "The user wants me to extract the most important context from this conversation history. ",
                            "Let me analyze what's happened:\n\n",
                            "1. User requested to write a 10-word short story to a file\n",
                            "2. A tool call was made to write_file\n\n",
                            "Key information to extract:\n",
                            "- Session intent: User wants a short story written to a file\n",
                            "- Summary: Story content was created\n",
                            "- Artifacts: File /mira-short-story.txt\n",
                            "- Next Steps: Verify the file was written successfully\n\n",
                            "Let me structure this properly according to the instructions.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_long_summary_reasoning_with_headings(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "The user wants me to extract context from the conversation history. ",
                            "This is a simple task where I need to summarize what happened and what remains to be done. ",
                            "Looking at the conversation:\n",
                            "1. User asked for a 10-word short story written to a file\n",
                            "2. A tool call was made to write_file but it did not complete\n",
                            "This preamble is intentionally long. " * 45,
                            "\n\n## SESSION INTENT\nCreate a 10-word short story.\n\n",
                            "## SUMMARY\nThe write did not complete.\n\n",
                            "## ARTIFACTS\nNone.\n\n## NEXT STEPS\nRead the file only after it exists.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_streamed_structured_summary_text(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([CompactionMessage(text=COMPACTION_SUMMARY)])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_streamed_summary_heading_variants(self) -> None:
        renderer = RecordingRenderer()
        summary = """### Session Intent
User requested a story.

### Summary:
The conversation was summarized.

### Artifacts
None.

### Next Steps
Await further instructions.
"""
        messages = AsyncItems([CompactionMessage(text=summary)])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_summary_text_and_reasoning_together(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n",
                            "* **Role:** Context Extraction Assistant\n",
                            "* **Primary Objective:** Extract the highest quality/most relevant context ",
                            "from the conversation history to replace it.",
                        ]
                    ),
                    text=COMPACTION_SUMMARY,
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_entire_summary_stream_including_text_tail(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n",
                            "* **Role:** Context Extraction Assistant\n",
                            "* **Primary Objective:** Extract the highest quality/most relevant context ",
                            "from the conversation history to replace it.",
                        ]
                    ),
                    text=AsyncItems(
                        [
                            COMPACTION_SUMMARY[:40],
                            COMPACTION_SUMMARY[40:],
                            "\nThe rain tapped against the window.",
                            " More story followed.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_raw_message_stream_preserves_provider_order(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                RawMessageStream(
                    [
                        {"delta": {"type": "reasoning-delta", "reasoning": "User sent a greeting. "}},
                        {"delta": {"type": "text-delta", "text": "Hello"}},
                        {"delta": {"type": "reasoning-delta", "reasoning": "Respond briefly."}},
                        {"delta": {"type": "text-delta", "text": " there"}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("reasoning", "User sent a greeting. "),
                ("text", "Hello"),
                ("reasoning", "Respond briefly."),
                ("text", " there"),
            ],
        )

    async def test_raw_tool_call_chunks_render_draft_without_final_tool_call(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                RawMessageStream(
                    [
                        {"delta": {"type": "tool_call_chunk", "name": "ls", "args": "{\"path\""}},
                        {"content_block": {"type": "function_call", "name": "ls", "arguments": "{\"path\":\"/\"}"}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer, render_normal_tools=False)

        self.assertEqual(
            renderer.events,
            [
                ("tool_call_delta", "ls", '{"path"', "index:0"),
                ("tool_call_delta", "ls", {"path": "/"}, "index:0"),
            ],
        )

    async def test_langchain_block_delta_tool_call_chunk_renders_draft(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                RawMessageStream(
                    [
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "block-delta",
                                "fields": {
                                    "type": "tool_call_chunk",
                                    "id": "call-task",
                                    "name": "task",
                                    "args": "",
                                    "index": 0,
                                },
                            },
                        },
                        {
                            "event": "content-block-delta",
                            "index": 0,
                            "delta": {
                                "type": "block-delta",
                                "fields": {
                                    "type": "tool_call_chunk",
                                    "args": '{"description":"write scary","subagent_type":"general-purpose"}',
                                    "index": 0,
                                },
                            },
                        },
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer, render_normal_tools=False)

        self.assertEqual(
            renderer.events,
            [
                (
                    "delegation_delta",
                    [
                        {
                            "type": "tool_call",
                            "id": "call-task",
                            "name": "task",
                            "args": {},
                        }
                    ],
                ),
                (
                    "delegation_delta",
                    [
                        {
                            "type": "tool_call",
                            "id": "call-task",
                            "name": "task",
                            "args": {"description": "write scary", "subagent_type": "general-purpose"},
                        }
                    ],
                ),
            ],
        )

    def test_raw_stream_smoke_summary_detects_tool_call_chunk(self) -> None:
        summary = raw_event_summary(
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": [
                        {
                            "event": "content-block-delta",
                            "delta": {
                                "type": "tool_call_chunk",
                                "id": "call-task",
                                "name": "task",
                                "args": '{"description":"write scary',
                            },
                        }
                    ],
                },
            }
        )

        self.assertEqual(summary["method"], "messages")
        self.assertEqual(summary["payload_kind"], "list:content-block-delta")
        self.assertEqual(summary["protocol_event"], "content-block-delta")
        self.assertEqual(summary["delta_type"], "tool_call_chunk")
        self.assertEqual(
            summary["tool_like"],
            {
                "type": "tool_call_chunk",
                "id": "call-task",
                "name": "task",
                "args_sample": '{"description":"write scary',
            },
        )

    def test_raw_stream_smoke_summary_detects_provider_function_call_block(self) -> None:
        summary = raw_event_summary(
            {
                "method": "messages",
                "params": {
                    "namespace": ["agent:abc"],
                    "data": [
                        {
                            "event": "content-block-delta",
                            "content_block": {
                                "type": "function_call",
                                "id": "call-read",
                                "name": "read_file",
                                "arguments": '{"path":"README.md"}',
                            },
                        }
                    ],
                },
            }
        )

        self.assertEqual(summary["namespace"], "agent")
        self.assertEqual(summary["content_block_type"], "function_call")
        self.assertEqual(summary["tool_like"]["type"], "function_call")
        self.assertEqual(summary["tool_like"]["name"], "read_file")

    def test_raw_stream_smoke_summary_scans_tuple_payloads(self) -> None:
        summary = raw_event_summary(
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": (
                        {
                            "content_block": {
                                "type": "function_call",
                                "id": "call-task",
                                "name": "task",
                                "arguments": '{"description":"draft"}',
                            }
                        },
                        {"metadata": "ignored"},
                    ),
                },
            }
        )

        self.assertEqual(summary["payload_kind"], "tuple:dict")
        self.assertEqual(summary["tool_like"]["name"], "task")
        self.assertEqual(summary["tool_like"]["args_sample"], '{"description":"draft"}')

    def test_raw_stream_smoke_summary_samples_opaque_block_delta(self) -> None:
        summary = raw_event_summary(
            {
                "method": "messages",
                "params": {
                    "namespace": [],
                    "data": (
                        {
                            "event": "content-block-delta",
                            "delta": {
                                "type": "block-delta",
                                "index": 1,
                                "args": '{"description":"partial task',
                            },
                        },
                    ),
                },
            }
        )

        self.assertEqual(summary["delta_type"], "block-delta")
        self.assertEqual(
            summary["protocol_sample"],
            {"delta": {"type": "block-delta", "index": "1", "args": '{"description":"partial task'}},
        )

    def test_sse_chunk_summary_detects_openai_tool_call_arguments(self) -> None:
        summary = sse_chunk_summary(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call-task",
                                    "type": "function",
                                    "function": {
                                        "name": "task",
                                        "arguments": '{"description":"write story"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        )

        self.assertEqual(summary["payload_kind"], "chat.completion.chunk")
        self.assertEqual(summary["delta_keys"], ["tool_calls"])
        self.assertEqual(
            summary["tool_like"],
            {
                "type": "function",
                "id": "call-task",
                "name": "task",
                "args_sample": '{"description":"write story"}',
            },
        )

    def test_sse_chunk_summary_ignores_plain_content_as_tool_call(self) -> None:
        summary = sse_chunk_summary({"choices": [{"delta": {"content": "hello"}}]})

        self.assertEqual(summary["sample"], "hello")
        self.assertNotIn("tool_like", summary)

    async def test_async_tool_call_field_renders_draft_before_final_call(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    tool_calls=AsyncToolCallList(
                        [{"name": "read_file", "args": {"path": "README.md"}}],
                        chunks=[
                            {
                                "type": "tool_call_chunk",
                                "id": "call-read",
                                "name": "read_file",
                                "args": "",
                                "index": 0,
                            },
                            {
                                "type": "tool_call_chunk",
                                "id": "call-read",
                                "args": '{"path":"README.md"}',
                                "index": 0,
                            },
                        ],
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("tool_call_delta", "read_file", {}, "call-read"),
                ("tool_call_delta", "read_file", {"path": "README.md"}, "call-read"),
                ("tool_call", "read_file", {"path": "README.md"}, ""),
            ],
        )

    async def test_awaitable_empty_tool_projection_creates_no_activity(self) -> None:
        """Final synchronization alone is not evidence of tool preparation."""
        renderer = RecordingRenderer()
        messages = AsyncItems([Message(tool_calls=AwaitableToolCallList([], chunks=[]))])

        await consume_messages(messages, renderer)

        self.assertNotIn(("model_activity",), renderer.events)
        self.assertFalse(any(event[0] == "tool_call_delta" for event in renderer.events))

    async def test_task_tool_call_chunks_render_delegation_draft_before_final_call(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    tool_calls=AsyncToolCallList(
                        [
                            {
                                "id": "call-task",
                                "name": "task",
                                "args": {
                                    "description": "summarize README",
                                    "subagent_type": "general-purpose",
                                },
                            }
                        ],
                        chunks=[
                            {
                                "type": "tool_call_chunk",
                                "id": "call-task",
                                "name": "task",
                                "args": '{"description":"summarize',
                                "index": 0,
                            },
                            {
                                "type": "tool_call_chunk",
                                "id": "call-task",
                                "args": ' README","subagent_type":"general-purpose"}',
                                "index": 0,
                            },
                        ],
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                (
                    "delegation_delta",
                    [
                        {
                            "type": "tool_call",
                            "id": "call-task",
                            "name": "task",
                            "args": {"description": "summarize"},
                        }
                    ],
                ),
                (
                    "delegation_delta",
                    [
                        {
                            "type": "tool_call",
                            "id": "call-task",
                            "name": "task",
                            "args": {
                                "description": "summarize README",
                                "subagent_type": "general-purpose",
                            },
                        }
                    ],
                ),
                (
                    "delegation_started",
                    [
                        {
                            "id": "call-task",
                            "name": "task",
                            "args": {
                                "description": "summarize README",
                                "subagent_type": "general-purpose",
                            },
                        }
                    ],
                ),
            ],
        )

    async def test_tool_call_chunks_stream_while_reasoning_stream_is_open(self) -> None:
        renderer = RecordingRenderer()
        reasoning = BlockingReasoning()
        messages = AsyncItems(
            [
                Message(
                    reasoning=reasoning,
                    tool_calls=AsyncToolCallList(
                        [{"id": "call-read", "name": "read_file", "args": {"path": "README.md"}}],
                        chunks=[
                            {
                                "type": "tool_call_chunk",
                                "id": "call-read",
                                "name": "read_file",
                                "args": '{"path":"README.md"}',
                                "index": 0,
                            }
                        ],
                    ),
                )
            ]
        )

        task = asyncio.create_task(consume_messages(messages, renderer))
        for _ in range(20):
            if any(event[0] == "tool_call_delta" for event in renderer.events):
                break
            await asyncio.sleep(0.01)

        self.assertIn(("tool_call_delta", "read_file", {"path": "README.md"}, "call-read"), renderer.events)
        reasoning.release.set()
        await task

    async def test_metadata_hides_raw_compaction_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionRawMessageStream(
                    [
                        {"delta": {"type": "reasoning-delta", "reasoning": "Thinking Process:\n\n"}},
                        {
                            "delta": {
                                "type": "reasoning-delta",
                                "reasoning": "1. **Analyze the Request:**\n* **Role:** Context Extraction Assistant\n",
                            }
                        },
                        {
                            "delta": {
                                "type": "reasoning-delta",
                                "reasoning": "* **Primary Objective:** Extract the highest quality/most relevant context "
                                "from the conversation history to replace it.",
                            }
                        },
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_raw_structured_summary_text(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionRawMessageStream(
                    [
                        {"delta": {"type": "text-delta", "text": COMPACTION_SUMMARY[:120]}},
                        {"delta": {"type": "text-delta", "text": COMPACTION_SUMMARY[120:]}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_metadata_hides_raw_summary_text_and_reasoning(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionRawMessageStream(
                    [
                        {"delta": {"type": "reasoning-delta", "reasoning": "Thinking Process:\n\n"}},
                        {
                            "delta": {
                                "type": "reasoning-delta",
                                "reasoning": "* **Role:** Context Extraction Assistant\n"
                                "* **Primary Objective:** Extract the highest quality/most relevant context "
                                "from the conversation history to replace it.",
                            }
                        },
                        {"delta": {"type": "text-delta", "text": COMPACTION_SUMMARY[:120]}},
                        {"delta": {"type": "text-delta", "text": COMPACTION_SUMMARY[120:]}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_streamed_normal_text_renders_first_delta_without_probe_delay(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([Message(text=AsyncItems(["The rain ", "tapped against the window."]))])

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("text", "The rain "),
                ("text", "tapped against the window."),
            ],
        )

    async def test_streamed_normal_markdown_heading_renders_first_delta(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([Message(text=AsyncItems(["## SUMMARY\n", "This is a normal answer."]))])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("text", "## SUMMARY\n"), ("text", "This is a normal answer.")])

    async def test_streamed_markdown_keeps_blank_line_after_first_delta(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([Message(text=AsyncItems(["## Summary", "\n\nBody text."]))])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("text", "## Summary"), ("text", "\n\nBody text.")])

    async def test_metadata_hides_long_streamed_summary_and_tail(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                CompactionMessage(
                    text=AsyncItems(
                        [
                            COMPACTION_SUMMARY[:120],
                            COMPACTION_SUMMARY[120:],
                            "\nVisible answer.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_streamed_summarization_metadata_text_is_hidden(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems([Message(text="internal summary", additional_kwargs={"lc_source": "summarization"})])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("compaction_started",), ("compaction_finished",)])

    async def test_streamed_normal_markdown_heading_text_still_renders(self) -> None:
        renderer = RecordingRenderer()
        text = "## SUMMARY\nThis is a normal answer."
        messages = AsyncItems([Message(text=text)])

        await consume_messages(messages, renderer)

        self.assertEqual(renderer.events, [("text", text)])

    async def test_normal_thinking_process_reasoning_still_renders(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(
                        [
                            "Thinking Process:\n\n",
                            "The user asked for a greeting, so I can answer briefly.",
                        ]
                    )
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("reasoning", "Thinking Process:\n\n"),
                ("reasoning", "The user asked for a greeting, so I can answer briefly."),
            ],
        )

    async def test_terminal_renderer_preserves_hitl_style_reasoning_newline_chunks(self) -> None:
        renderer = Renderer()
        messages = AsyncItems(
            [
                Message(
                    reasoning=AsyncItems(
                        [
                            "The user wants:",
                            "\n",
                            "1. Check envs",
                            "\n",
                            "2. Tell joke",
                        ]
                    )
                )
            ]
        )
        output = StringIO()

        with redirect_stdout(output):
            await consume_messages(messages, renderer)
            renderer.finish_main()

        rendered = output.getvalue()
        self.assertIn("\033[", rendered)
        self.assertEqual(strip_ansi(rendered), "\nthinking:\nThe user wants:\n1. Check envs\n2. Tell joke\n")

    def test_terminal_renderer_keeps_dynamic_subagent_origin_quiet(self) -> None:
        renderer = Renderer()
        output = StringIO()

        with redirect_stdout(output):
            renderer.subagent_started("general-purpose [one]", "", origin="dynamic_tool_subagent")

        text = strip_ansi(output.getvalue())
        self.assertIn("subagent - general-purpose [one]:", text)
        self.assertNotIn("from eval/tool", text)
        self.assertNotIn("eval/tool-created subagent", text)
        self.assertNotIn("\ntask:\n", text)

    async def test_two_task_calls_produce_one_delegation_event(self) -> None:
        renderer = RecordingRenderer()
        messages = AsyncItems(
            [
                Message(
                    [
                        {"name": "task", "args": {"description": "one"}},
                        {"name": "task", "args": {"description": "two"}},
                    ]
                )
            ]
        )

        await consume_messages(messages, renderer)

        self.assertEqual(len(renderer.events), 1)
        self.assertEqual(renderer.events[0][0], "delegation_started")
        self.assertEqual(len(renderer.events[0][1]), 2)

    async def test_subagent_without_inspector_keeps_child_tools_visible(self) -> None:
        renderer = RecordingRenderer()
        subagent = Subagent(
            "general-purpose [one]",
            [
                ToolCall("grep", {"pattern": "TODO"}, "first output"),
                ToolCall("read_file", {"path": "ui/renderer.py"}, "final output"),
            ],
        )

        await consume_subagent(subagent, renderer)

        self.assertEqual(
            renderer.events,
            [
                ("subagent_started", "general-purpose [one]", "look around"),
                ("tool_call", "grep", {"pattern": "TODO"}, ""),
                ("tool_call", "read_file", {"path": "ui/renderer.py"}, ""),
                ("tool_result", "grep", "first output", ""),
                ("tool_result", "read_file", "final output", ""),
                ("subagent_finished", "general-purpose [one]", "final output"),
            ],
        )

    async def test_subagent_result_reads_langchain_content_blocks(self) -> None:
        renderer = RecordingRenderer()

        await consume_subagent(ContentListSubagent("subagent report"), renderer)

        self.assertIn(("subagent_finished", "general-purpose [one]", "subagent report"), renderer.events)

    async def test_two_subagents_print_two_headers(self) -> None:
        renderer = RecordingRenderer()

        await consume_subagents(
            AsyncItems(
                [
                    Subagent("general-purpose [one]", [ToolCall("grep", {}, "one")]),
                    Subagent("general-purpose [two]", [ToolCall("grep", {}, "two")]),
                ]
            ),
            renderer,
        )

        headers = [event for event in renderer.events if event[0] == "subagent_started"]
        self.assertEqual(len(headers), 2)

    async def test_renderer_owned_subagent_animation_skips_runtime_ticker(self) -> None:
        """A Textual-style renderer should not receive a duplicate runtime animation loop."""

        class ManagedAnimationRenderer(RecordingRenderer):
            manages_subagent_animation = True

            def tick_subagents(self) -> None:
                self.events.append(("tick_subagents",))

        renderer = ManagedAnimationRenderer()

        await consume_subagents(
            AsyncItems([Subagent("general-purpose [one]", [ToolCall("grep", {}, "one")])]),
            renderer,
        )

        self.assertNotIn(("tick_subagents",), renderer.events)

    async def test_internal_rubric_graphs_never_open_root_subagent_ui(self) -> None:
        class LiveRenderer(RecordingRenderer):
            def start_subagent_live(self) -> None:
                self.events.append(("live_start",))

            def stop_subagent_live(self) -> None:
                self.events.append(("live_stop",))

        class InternalRubricSubgraph:
            graph_name = "rubric_verifier"
            path = ("rubric_verifier:run-1",)
            custom = AsyncItems([{"type": "rubric_tool_start"}])

            async def output(self) -> dict[str, Any]:
                return {"messages": []}

        renderer = LiveRenderer()
        visible = Subagent("general-purpose [one]", [ToolCall("grep", {}, "done")])

        await consume_subagents(
            AsyncItems([InternalRubricSubgraph(), visible]),
            renderer,
        )

        self.assertFalse(any("rubric_verifier" in str(event) for event in renderer.events))
        self.assertEqual(
            [event[0] for event in renderer.events if event[0] in {"live_start", "live_stop"}],
            ["live_start", "live_stop"],
        )
        self.assertEqual(
            [event[0] for event in renderer.events if event[0] == "subagent_started"],
            ["subagent_started"],
        )

    async def test_internal_only_rubric_graphs_leave_root_subagent_ui_idle(self) -> None:
        class LiveRenderer(RecordingRenderer):
            def start_subagent_live(self) -> None:
                self.events.append(("live_start",))

            def stop_subagent_live(self) -> None:
                self.events.append(("live_stop",))

        class InternalRubricSubgraph:
            graph_name = "rubric_grader"
            path = ("rubric_grader:run-1",)
            custom = AsyncItems([])

            async def output(self) -> dict[str, Any]:
                return {"messages": []}

        renderer = LiveRenderer()
        await consume_subagents(AsyncItems([InternalRubricSubgraph()]), renderer)

        self.assertEqual(renderer.events, [])

    async def test_subagent_stream_error_cancels_running_children(self) -> None:
        renderer = RecordingRenderer()
        subagent = HangingSubagent()

        with self.assertRaisesRegex(RuntimeError, "subagent stream failed"):
            await consume_subagents(RaisingSubagents(subagent), renderer)

        self.assertTrue(subagent.cancelled)
        self.assertIn(("subagents_cancelled",), renderer.events)
        self.assertFalse(any(event[0] == "subagent_finished" for event in renderer.events))

    def test_ask_user_options_keeps_open_ended_option_last(self) -> None:
        options = ask_user_options(
            {
                "options": [
                    "Use A",
                    ASK_USER_OPEN_OPTION,
                    "Use B",
                    "Use A",
                    "",
                ]
            }
        )

        self.assertEqual(options, ["Use A", "Use B", ASK_USER_OPEN_OPTION])

    def test_ask_user_options_replaces_the_open_label_from_a_saved_interrupt(self) -> None:
        old_open_option = "Tell MIRA what to do differently"
        options = ask_user_options({"options": ["Use A", old_open_option], "open_option": old_open_option})

        self.assertEqual(options, ["Use A", ASK_USER_OPEN_OPTION])

    def test_ask_user_options_keeps_large_choice_sets(self) -> None:
        options = ask_user_options({"options": [f"Option {index}" for index in range(1, 11)]})

        self.assertEqual(options, [f"Option {index}" for index in range(1, 11)] + [ASK_USER_OPEN_OPTION])

    def test_ask_user_question_preserves_intentional_line_breaks(self) -> None:
        question = ask_user_question({"question": "Choose a path:\n\n  Then confirm timing.  "})

        self.assertEqual(question, "Choose a path:\n\nThen confirm timing.")

    def test_normalize_options_keeps_large_choice_sets(self) -> None:
        options = normalize_options(
            [
                "Use A",
                ASK_USER_OPEN_OPTION,
                "Use B",
                "Use A",
                "",
                "Use C",
                "Use D",
            ]
        )

        self.assertEqual(options, ["Use A", "Use B", "Use C", "Use D", ASK_USER_OPEN_OPTION])

    def test_usage_parser_accepts_lmstudio_native_stats_object(self) -> None:
        stats = type(
            "Stats",
            (),
            {
                "prompt_tokens_count": 8200,
                "predicted_tokens_count": 1424,
                "total_tokens_count": 9624,
            },
        )()
        message = type("Message", (), {"response_metadata": {"stats": stats}})()

        usage = usage_from_message(message)

        self.assertEqual(usage["input_tokens"], 8200)
        self.assertEqual(usage["output_tokens"], 1424)
        self.assertEqual(usage["total_tokens"], 9624)
        self.assertEqual(usage["context_tokens"], 9624)
        self.assertEqual(usage["source"], "response_metadata.stats")

    def test_usage_parser_accepts_lmstudio_native_stats_dict(self) -> None:
        usage = usage_from_message(
            {
                "stats": {
                    "promptTokensCount": 8200,
                    "predictedTokensCount": 1424,
                    "totalTokensCount": 9624,
                }
            }
        )

        self.assertEqual(usage["input_tokens"], 8200)
        self.assertEqual(usage["output_tokens"], 1424)
        self.assertEqual(usage["total_tokens"], 9624)
        self.assertEqual(usage["context_tokens"], 9624)

    def test_usage_parser_accepts_lmstudio_n_tokens_context_count(self) -> None:
        usage = usage_from_message(
            {
                "stats": {
                    "promptTokensCount": 1400,
                    "predictedTokensCount": 67,
                    "n_tokens": 10013,
                }
            }
        )

        self.assertEqual(usage["input_tokens"], 1400)
        self.assertEqual(usage["output_tokens"], 67)
        self.assertEqual(usage["total_tokens"], 10013)
        self.assertEqual(usage["context_tokens"], 10013)


if __name__ == "__main__":
    unittest.main()
