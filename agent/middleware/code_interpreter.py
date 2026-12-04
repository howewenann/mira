"""QuickJS wiring that exposes Eval child streams to the Inspector."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from langchain_quickjs import CodeInterpreterMiddleware
from langgraph.errors import GraphInterrupt


EVAL_SUBAGENT_ROW_METADATA = "mira_eval_subagent_row_id"


class _InspectableTaskTool:
    """Correlate native task callbacks with QuickJS's replay-stable dispatch ID."""

    def __init__(self, tool: Any) -> None:
        self._tool = tool

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tool, name)

    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        row_id = kwargs.get("tool_call_id")
        if row_id:
            config = dict(kwargs.get("config") or {})
            metadata = dict(config.get("metadata") or {})
            metadata[EVAL_SUBAGENT_ROW_METADATA] = row_id
            kwargs["config"] = {**config, "metadata": metadata}
        return await self._tool.arun(*args, **kwargs)


def runtime_with_inspectable_task(runtime: Any) -> Any:
    """Tag the delegated task while preserving native callbacks and IDs."""
    tools = runtime.tools
    if not any(tool.name == "task" for tool in tools):
        return runtime
    return replace(runtime, tools=type(tools)(
        _InspectableTaskTool(tool) if tool.name == "task" else tool for tool in tools
    ))


class InspectableCodeInterpreterMiddleware(CodeInterpreterMiddleware):
    """Correlate Eval inspection and restore guest state before a HITL replay."""

    def _eval(self, slot: Any, state: Any, code: str, **kwargs: Any) -> Any:
        runtime = kwargs["outer_runtime"]
        kwargs["outer_runtime"] = runtime_with_inspectable_task(runtime)
        snapshot = None
        if self._mode == "thread":
            snapshot = slot.create_snapshot() or self._snapshot_for_eval(state)
        try:
            return super()._eval(slot, state, code, **kwargs)
        except GraphInterrupt:
            if self._mode == "thread":
                slot.close_context()
                if snapshot is not None:
                    slot.restore_snapshot(snapshot)
            raise

    async def _aeval(self, slot: Any, state: Any, code: str, **kwargs: Any) -> Any:
        runtime = kwargs["outer_runtime"]
        kwargs["outer_runtime"] = runtime_with_inspectable_task(runtime)
        snapshot = None
        if self._mode == "thread":
            snapshot = await slot.acreate_snapshot() or self._snapshot_for_eval(state)
        try:
            return await super()._aeval(slot, state, code, **kwargs)
        except GraphInterrupt:
            if self._mode == "thread":
                # The interrupted Eval did not commit, and its body will replay.
                await slot.aclose_context()
                if snapshot is not None:
                    await slot.arestore_snapshot(snapshot)
            raise
