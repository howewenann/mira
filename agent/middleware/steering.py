"""Incorporate steering as native conversation state at model boundaries."""

from __future__ import annotations

from typing import Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr, hook_config
from langchain_core.messages import AIMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime

from agent.execution.steering import SteeringInbox


class SteeringState(AgentState):
    """Remember the model response eligible for late steering across exit hooks."""

    _steering_completion_candidate: NotRequired[Annotated[str | None, PrivateStateAttr]]


class SteeringMiddleware(AgentMiddleware[SteeringState, Any, Any]):
    """Deliver live instructions before a natural stop commits to completion."""

    state_schema = SteeringState

    def before_agent(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        if self._inbox(runtime) is not None:
            return {"_steering_completion_candidate": None}
        return None

    async def abefore_agent(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        return self.before_agent(state, runtime)

    @staticmethod
    def _without_disbanded_mail(request):
        router = getattr(request.runtime.context, "steering", None)
        if router is not None and router.suppressed_team_inputs:
            return request.override(messages=[
                message for message in request.messages if message.id not in router.suppressed_team_inputs
            ])
        return request

    def wrap_model_call(self, request, handler):
        return handler(self._without_disbanded_mail(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._without_disbanded_mail(request))

    def before_model(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        if inbox is not None and inbox.namespace:
            inbox.recover(state["messages"])
        if inbox is not None and (messages := inbox.pending(state["messages"])):
            inbox.mark_handed_off(messages)
            return {"messages": messages}
        return None

    async def abefore_model(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        if inbox is None:
            return None
        messages = state["messages"]
        last = messages[-1] if messages else None
        candidate = None
        if (
            not state.get("jump_to")
            and isinstance(last, AIMessage)
            and not last.tool_calls
            and state.get("structured_response") is None
        ):
            if inbox.pending(messages):
                return {"jump_to": "model", "_steering_completion_candidate": None}
            candidate = last.id
        # Native jumps are ephemeral. Match the natural model reply by ID so
        # a subsequent terminal diagnostic cannot trigger another iteration.
        return {"_steering_completion_candidate": candidate}

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        return self.after_model(state, runtime)

    @hook_config(can_jump_to=["model"])
    def after_agent(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        inbox = self._inbox(runtime)
        route = state.get("jump_to")
        # An explicit end has already reached the exit chain. Consume its
        # directive here so this hook's conditional edge falls through to completion.
        end = {"jump_to": None} if route == "end" else None
        if inbox is None or not inbox.active or route == "model":
            return end

        messages = state["messages"]
        last = messages[-1] if messages else None
        if (
            route is None
            and isinstance(last, AIMessage)
            and last.id is not None
            and last.id == state.get("_steering_completion_candidate")
            and not last.tool_calls
            and state.get("structured_response") is None
            and inbox.pending(messages)
        ):
            return {"jump_to": "model"}

        # Submissions and this hook run on the turn's event loop. Keep the
        # pending check and the stop to acceptance in the same synchronous step.
        router = runtime.context.steering
        if inbox.namespace and router.on_child_status is not None:
            name = str(get_config().get("metadata", {}).get("lc_agent_name") or "subagent")
            router.complete_child(inbox.namespace, name, messages)
        else:
            inbox.close(messages=messages)
        return end

    @hook_config(can_jump_to=["model"])
    async def aafter_agent(self, state: SteeringState, runtime: Runtime) -> dict[str, Any] | None:
        return self.after_agent(state, runtime)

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
