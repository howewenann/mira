"""Incorporate steering as native conversation state at model boundaries."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from agent.execution.steering import SteeringInbox


class SteeringMiddleware(AgentMiddleware):
    """Continue a normal text response when live instructions are waiting."""

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        if inbox is not None and (messages := inbox.pending(state["messages"])):
            return {"messages": messages}
        return None

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        if inbox is None or not inbox.waiting or state.get("jump_to"):
            return None
        messages = state["messages"]
        last = messages[-1] if messages else None
        if (
            isinstance(last, AIMessage)
            and not last.tool_calls
            and state.get("structured_response") is None
            and inbox.pending(messages)
        ):
            return {"jump_to": "model"}
        return None

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return self.after_model(state, runtime)

    @staticmethod
    def _inbox(runtime: Runtime) -> SteeringInbox | None:
        router = getattr(runtime.context, "steering", None)
        if router is None or runtime.execution_info is None:
            return None
        # ExecutionInfo identifies each node task. Drop its last component to
        # address the surrounding graph, retaining every parent task identity.
        namespace = runtime.execution_info.checkpoint_ns.rpartition("|")[0]
        return router.inbox(namespace)
