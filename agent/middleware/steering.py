"""Incorporate steering as native conversation state at model boundaries."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime

from agent.execution.steering import SteeringInbox


class SteeringMiddleware(AgentMiddleware):
    """Continue a normal text response when live instructions are waiting."""

    def before_agent(self, state: AgentState, runtime: Runtime) -> None:
        self._inbox(runtime)

    async def abefore_agent(self, state: AgentState, runtime: Runtime) -> None:
        self.before_agent(state, runtime)

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        if inbox is not None and inbox.namespace:
            inbox.recover(state["messages"])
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

    def after_agent(self, state: AgentState, runtime: Runtime) -> None:
        router = getattr(runtime.context, "steering", None)
        info = runtime.execution_info
        if router is not None and router.on_child_status is not None and info is not None:
            namespace = info.checkpoint_ns.rpartition("|")[0]
            if namespace:
                name = str(get_config().get("metadata", {}).get("lc_agent_name") or "subagent")
                router.complete_child(namespace, name, state["messages"])

    async def aafter_agent(self, state: AgentState, runtime: Runtime) -> None:
        self.after_agent(state, runtime)

    @staticmethod
    def _inbox(runtime: Runtime) -> SteeringInbox | None:
        router = getattr(runtime.context, "steering", None)
        if router is None or runtime.execution_info is None:
            return None
        # ExecutionInfo identifies each node task. Drop its last component to
        # address the surrounding graph, retaining every parent task identity.
        namespace = runtime.execution_info.checkpoint_ns.rpartition("|")[0]
        inbox = router.inbox(namespace)
        if (inbox is None and namespace and router.on_child_status is not None
                and get_config().get("configurable", {}).get("ls_agent_type") == "subagent"):
            inbox = router.child(namespace)
        return inbox
