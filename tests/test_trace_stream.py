"""Tests for readable trace stream formatting."""

from __future__ import annotations

import logging
import unittest

from ui.shared.trace import TraceStream


class ListHandler(logging.Handler):
    """Capture formatted log messages for trace stream tests."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class TraceStreamTests(unittest.TestCase):
    """Tests for coalesced sidecar transcript formatting."""

    def make_stream(self, *, output_chars: int = 240) -> tuple[TraceStream, ListHandler]:
        logger = logging.getLogger(f"trace-stream-test-{id(self)}")
        logger.handlers = []
        logger.propagate = False
        logger.setLevel(logging.INFO)
        handler = ListHandler()
        logger.addHandler(handler)
        return TraceStream(logger, output_chars=output_chars), handler

    def test_assistant_deltas_flush_once_as_one_block(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("he")
        trace.assistant_delta("llo")
        trace.flush_all()
        trace.flush_all()

        self.assertEqual(handler.messages, ["\nassistant:\nhello"])
        self.assertNotIn("\033[", handler.messages[0])

    def test_reasoning_deltas_flush_once_as_one_block(self) -> None:
        trace, handler = self.make_stream()

        trace.reasoning_delta("think")
        trace.reasoning_delta("ing")
        trace.flush_all()
        trace.flush_all()

        self.assertEqual(handler.messages, ["\nthinking:\nthinking"])

    def test_assistant_delta_flushes_reasoning_first(self) -> None:
        trace, handler = self.make_stream()

        trace.reasoning_delta("considering")
        trace.assistant_delta("answer")
        trace.flush_all()

        self.assertEqual(handler.messages, ["\nthinking:\nconsidering\n\nassistant:\nanswer"])

    def test_reasoning_delta_flushes_assistant_first(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("answer")
        trace.reasoning_delta("afterthought")
        trace.flush_all()

        self.assertEqual(handler.messages, ["\nassistant:\nanswer\n\nthinking:\nafterthought"])

    def test_discard_reasoning_drops_pending_reasoning(self) -> None:
        trace, handler = self.make_stream()

        trace.reasoning_delta("hidden compaction")
        trace.discard_reasoning()
        trace.flush_all()

        self.assertEqual(handler.messages, [])

    def test_tool_call_flushes_assistant_before_tool(self) -> None:
        trace, handler = self.make_stream()

        trace.reasoning_delta("before answer")
        trace.assistant_delta("before tool")
        trace.tool_call("read_file", {"path": "README.md"})

        rendered = "\n".join(handler.messages)
        self.assertIn("thinking:\nbefore answer", rendered)
        self.assertIn("assistant:\nbefore tool", rendered)
        self.assertIn("read_file:\nargs:", rendered)

    def test_values_are_truncated(self) -> None:
        trace, handler = self.make_stream(output_chars=8)

        trace.tool_result("read_file", "x" * 20)

        self.assertEqual(handler.messages, ["read_file output: xxxxxxxx ... truncated ..."])

    def test_recovered_tool_result_matches_terminal_callback_order(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("final answer")
        trace.recovered_tool_result("write_todos", "updated")

        self.assertEqual(handler.messages, ["\nassistant:\nfinal answer\nwrite_todos output: updated"])

    def test_completed_tool_error_uses_error_label_at_safe_boundary(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("trying")
        trace.completed_tool_error("read_file", "file not found")
        trace.assistant_delta(" again")
        trace.flush_all()

        self.assertEqual("".join(handler.messages), "\nassistant:\ntrying again\nread_file error: file not found")

    def test_normal_tool_result_flushes_pending_assistant_first(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("before output")
        trace.tool_result("write_todos", "updated")

        self.assertEqual(handler.messages, ["\nassistant:\nbefore output\nwrite_todos output: updated"])

    def test_user_system_subagent_and_delegation_blocks(self) -> None:
        trace, handler = self.make_stream()

        trace.user_message("hello")
        trace.system_message("bad", kind="error")
        trace.subagent_started("worker", "do work")
        trace.subagent_finished("worker", "done")
        trace.delegation_started([{"args": {"description": "check files"}}])

        joined = "\n".join(handler.messages)
        self.assertIn("user:\nhello", joined)
        self.assertIn("error:\nbad", joined)
        self.assertIn("subagent - worker:\nrequest: do work", joined)
        self.assertIn("subagent - worker:\ndone\noutput: done", joined)
        self.assertIn("task:\ndelegating to 1 subagent(s)", joined)
        self.assertIn("request: check files", joined)

    def test_rubric_events_are_concise_non_tool_blocks(self) -> None:
        trace, handler = self.make_stream()

        trace.rubric_evaluation_started("grade-1", 1, 2, grader_model="lmstudio:bonsai")
        trace.rubric_evaluation_finished(
            {
                "grading_run_id": "grade-1",
                "iteration": 0,
                "result": "needs_revision",
                "explanation": "A test is missing.",
                "criteria": [{"name": "Tested", "passed": False, "gap": "No test."}],
            },
            2,
        )
        trace.rubric_evaluation_status("grade-1", 1, "max_iterations_reached", 1)

        joined = "\n".join(handler.messages)
        self.assertIn("rubric review:\nRubric review · pass 1 of 2", joined)
        self.assertIn("Grader: lmstudio:bonsai", joined)
        self.assertIn("Needs revision: A test is missing.", joined)
        self.assertIn("maximum rubric iterations reached", joined)
        self.assertNotIn("tool", joined)

    def test_correction_is_a_technical_non_tool_block(self) -> None:
        trace, handler = self.make_stream()

        trace.assistant_delta("I'll inspect later.\nRESPONSE_STATUS: NEEDS_RESEARCH")
        trace.correction(
            {
                "check_name": "Response",
                "workflow": "Plan",
                "failed_check": "RESPONSE_STATUS: NEEDS_RESEARCH had no tool call.",
                "retry_prompt": "Perform the research now.",
                "attempt": 1,
                "max_retries": 2,
            }
        )

        joined = "\n".join(handler.messages)
        self.assertIn(
            "assistant:\nI'll inspect later.\nRESPONSE_STATUS: NEEDS_RESEARCH",
            joined,
        )
        self.assertIn(
            "Response check:\nWorkflow: Plan\nCheck failed: RESPONSE_STATUS: NEEDS_RESEARCH had no tool call.",
            joined,
        )
        self.assertIn("Retry prompt: Perform the research now.", joined)
        self.assertIn("Retry 1 of 2", joined)

    def test_disabled_stream_is_no_op(self) -> None:
        trace = TraceStream.disabled()

        trace.user_message("hello")
        trace.assistant_delta("hello")
        trace.flush_all()

        self.assertFalse(trace.enabled)


if __name__ == "__main__":
    unittest.main()
