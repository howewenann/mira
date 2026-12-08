"""Translate MIRA recruitment into a native DeepAgents async launch."""

from __future__ import annotations

from dataclasses import replace

from deepagents.middleware.async_subagents import AsyncSubAgent, AsyncSubAgentMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from agent.teams.deepagents_compat import bind_native_start
from agent.teams.registry import TEAM_MEMBER
from agent.teams.transport import InProcessAsyncTaskTransport


@tool
async def recruit_teammate(name: str, instructions: str) -> str:
    """Recruit a teammate by unique name and give them an assignment to start immediately."""
    raise RuntimeError("Recruitment requires the Main agent's team middleware.")


class TeamMiddleware(AsyncSubAgentMiddleware):
    """Keep native task tracking while exposing only the recruitment entry point."""

    def __init__(self, transport: InProcessAsyncTaskTransport) -> None:
        spec: AsyncSubAgent = {
            "name": TEAM_MEMBER, "description": "Independent MIRA teammate", "graph_id": TEAM_MEMBER,
        }
        super().__init__(async_subagents=[spec])
        self.transport = transport
        self._start_tool = bind_native_start(self, spec, transport.client)
        self.tools = [recruit_teammate]

    def wrap_tool_call(self, request, handler):
        if request.tool_call["name"] == recruit_teammate.name:
            return self._error(request.tool_call["id"], "Recruitment requires async execution.")
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] != recruit_teammate.name:
            return await handler(request)
        call_id = call["id"]
        args = call["args"]
        if args.keys() != {"name", "instructions"}:
            return self._error(call_id, "Supply a name and initial instructions.")
        try:
            member = self.transport.registry.reserve(args["name"], args["instructions"])
        except ValueError as exc:
            return self._error(call_id, str(exc))

        started = False
        try:
            translated = {**call, "name": self._start_tool.name, "args": {
                "subagent_type": TEAM_MEMBER, "description": member.id,
            }}
            # DeepAgents serializes local run context as protocol data. Only
            # this native launch gets a context-free runtime; the independent
            # teammate builds its own MiraContext through ordinary MIRA wiring.
            with self.transport.recruiting(member):
                result = await handler(request.override(
                    tool=self._start_tool, tool_call=translated,
                    runtime=replace(request.runtime, context=None),
                ))
            if not isinstance(result, Command) or not isinstance(result.update, dict):
                return self._error(call_id, "Could not start the teammate.")
            update = result.update
            tracked = update.get("async_tasks", {}).get(member.thread_id)
            if not tracked or tracked.get("run_id") != member.run_id:
                return self._error(call_id, "The native task was not registered.")
            messages = update.get("messages", [])
            if not any(isinstance(msg, ToolMessage) and msg.tool_call_id == call_id for msg in messages):
                return self._error(call_id, "The native task returned an invalid tool result.")
            confirmation = [
                msg.model_copy(update={
                    "name": recruit_teammate.name,
                    "content": f"Recruited {member.name} and scheduled their assignment.",
                })
                if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id else msg
                for msg in messages
            ]
            self.transport.start(member)
            started = True
            return replace(result, update={**update, "messages": confirmation})
        except Exception:
            return self._error(call_id, "Could not start the teammate.")
        finally:
            if not started:
                await self.transport.abort(member)

    @staticmethod
    def _error(call_id: str, message: str) -> ToolMessage:
        return ToolMessage(message, name=recruit_teammate.name, tool_call_id=call_id, status="error")


class WithoutTeamMiddleware(AgentMiddleware):
    """Replace the parent-only middleware when DeepAgents inherits a fork stack."""

    name = TeamMiddleware.__name__


class WithoutTaskMiddleware(AgentMiddleware):
    """Replace DeepAgents' task registration in a teammate's own agent."""

    name = SubAgentMiddleware.__name__
