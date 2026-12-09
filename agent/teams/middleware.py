"""Translate MIRA recruitment into a native DeepAgents async launch."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from deepagents.middleware._utils import append_to_system_message
from deepagents.middleware.async_subagents import AsyncSubAgent, AsyncSubAgentMiddleware
from deepagents.middleware.subagents import SubAgentMiddleware
from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from agent.teams.deepagents_compat import bind_native_start
from agent.teams.registry import TEAM_MEMBER
from agent.teams.transport import InProcessAsyncTaskTransport

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from core.application.team_delivery import TeamDelivery


LEADER_RULES = (
    "You are Main, leading a collaborative team. Recruitment immediately starts the assignment. "
    "Give each teammate useful work and specify what to report and to whom. Use send_message for follow-up. "
    "Avoid repeating existing assignments. If waiting for results, end the turn with exactly WAITING. "
    "Directed reports can wake you. Team events are not human requests. Use the reports to answer the user. "
    "After answering, reply exactly NO_UPDATE to routine events unless there is a substantive update."
)
COLLAB = (
    "You are an independent teammate. Use send_message to share deliverables and request necessary help. "
    "Your ordinary final response is private. If awaiting another agent, end your turn. "
    "Incoming directed messages wake you. Do not poll."
)


@tool
async def send_message(recipient: str, message: str) -> str:
    """Send a message to a named teammate or Main, or publish an announcement to everyone.

    Named recipients receive the message and are woken or steered as needed.
    everyone publishes to the public board only: no agents receive it in their
    context or are notified. Use a named recipient to assign work or request a
    reply. Non-blocking.
    """
    raise RuntimeError("Team communication requires the owning session's middleware.")


class TeamCommunicationMiddleware(UnsupportedContentMiddleware):
    """Observe mail after DeepAgents' final input transformation."""

    # Replace the existing late slot. DeepAgents inserts new middleware before
    # its skills, prompt caching and unsupported-content middleware.
    name = UnsupportedContentMiddleware.__name__
    tools = [send_message]

    def __init__(self, delivery: TeamDelivery, member: Teammate | None) -> None:
        self.delivery = delivery
        self.member = member

    async def awrap_model_call(self, request, handler):
        request = self._filter_request(request)
        if self.delivery.execution(self.member, request.runtime) is not None:
            messages = self.delivery.model_input(self.member, request.messages)
            rules = COLLAB if self.member else LEADER_RULES
            guidance = (
                f"{rules}\nTeam message envelopes contain agent mail.\n"
                f"Current team roster: {self.delivery.roster()}.\n"
                f"Recent public message routing: {self.delivery.mail.routing_summary()}."
            )
            request = request.override(
                system_message=append_to_system_message(request.system_message, guidance),
                messages=messages,
            )
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] != send_message.name:
            return await handler(request)
        try:
            session = self.delivery.execution(self.member, request.runtime)
            if session is None or request.tool is not send_message:
                raise ValueError("Team communication requires an active team invocation.")
            args = call["args"]
            if args.keys() != {"recipient", "message"}:
                raise ValueError("Supply a recipient and message.")
            content = self.delivery.send(self.member, session.mode["turn_id"], args["recipient"], args["message"])
        except ValueError as exc:
            return ToolMessage(str(exc), name=send_message.name, tool_call_id=call["id"], status="error")
        return ToolMessage(content, name=send_message.name, tool_call_id=call["id"])


class WithoutTeamCommunication(AgentMiddleware):
    """Remove the parent-only communication slot from a synchronous fork."""

    name = TeamCommunicationMiddleware.name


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

    async def _aobserve_task(self, task):
        with self.transport.observing_initial():
            return await super()._aobserve_task(task)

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
