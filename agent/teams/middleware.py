"""Translate MIRA recruitment into a native DeepAgents async launch."""

from __future__ import annotations

import json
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
from agent.teams.registry import LEAD, TEAM_MEMBER
from agent.teams.transport import InProcessAsyncTaskTransport
from agent.teams.work_tools import LEAD_TOOLS, MEMBER_TOOLS, READ, TOOLS
from agent.tools.specs import tool_name

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from agent.teams.delivery import TeamDelivery


LEADER_RULES = (
    "You are Lead. Recruit each specialist once with a distinct scope and the user's constraints. "
    "Recruitment starts work. For shared backlogs, create one task per deliverable and give each "
    "specialist only their portion. "
    "Only running teammates are working. Your final answer appears in Chat. "
    "For routine events without news reply NO_UPDATE. "
    "When asked to discuss findings, call send_message before summarizing. Ask another specialist "
    "to verify a specific claim from the first report. Use their reply in your conclusion."
)
COLLAB = (
    "You are an independent teammate. Stay within your assignment. Use send_message for discussion. "
    "Verify a peer's claim against the source and report your verdict with evidence. "
    "When waiting for input reply WAITING."
)
REVIEW_RULES = (
    "Review requests call for recommendations. Edit only when asked. "
    "Derive expected behavior from the documentation first. Compare the implementation "
    "against that expectation and cite both sources."
)
SHARED_WORK = (
    "Use TaskClaim to start work. For unassigned work inspect TaskList or TaskGet first. "
    "Report each finished task using TaskComplete with your findings. Lead receives them automatically."
)


@tool
async def send_message(recipient: str, message: str) -> str:
    """Ask a named teammate to check a specific finding, reply to Lead, or announce to everyone.

    A named recipient can reply even if currently idle. For example, ask
    "Does the implementation meet the documented contract? Cite the evidence."
    Sending is non-blocking. Use everyone for public announcements without agent delivery.
    """
    raise RuntimeError("Team communication requires the owning session's middleware.")


class TeamCommunicationMiddleware(UnsupportedContentMiddleware):
    """Observe mail after DeepAgents' final input transformation."""

    # Replace the existing late slot. DeepAgents inserts new middleware before
    # its skills, prompt caching and unsupported-content middleware.
    name = UnsupportedContentMiddleware.__name__

    def __init__(self, delivery: TeamDelivery, member: Teammate | None) -> None:
        self.delivery = delivery
        self.member = member
        self.tools = [send_message, *(MEMBER_TOOLS if member else LEAD_TOOLS)]

    def recovery_error(self, request) -> ToolMessage | None:
        """Guard a native tools node resumed before the first model call."""
        if not self.delivery.awaiting_recovery_mail(self.member):
            return None
        call = request.tool_call
        name = call["name"]
        if name in TOOLS and request.tool is TOOLS[name]:
            actor = self.member.id if self.member else LEAD
            committed = self.delivery.work.state.calls.get(actor, {})
            if name in READ or call["id"] in committed:
                return None
        return ToolMessage("Not executed. Read queued recovery instructions first.",
                           name=name, tool_call_id=call["id"], status="error")

    async def awrap_model_call(self, request, handler):
        request = self._filter_request(request)
        if self.delivery.execution(self.member, request.runtime) is not None:
            messages = self.delivery.model_input(self.member, request.messages)
            rules = COLLAB if self.member else LEADER_RULES
            work = self.delivery.work
            guidance = f"{rules}\n{REVIEW_RULES}\nCurrent team roster: {self.delivery.roster()}."
            if self.member is None:
                guidance += self.delivery.lifecycle_context()
            if work.state.items:
                guidance += f"\nShared work (owner_execution shows activity): {work.summary()}"
                if self.member:
                    guidance += "\n" + SHARED_WORK
                    # Keep TaskStart executable for resuming older tool calls only.
                    request = request.override(tools=[t for t in request.tools if tool_name(t) != "TaskStart"])
            else:
                if self.member:
                    guidance += "\nPerform the assignment and return findings in your final answer to Lead."
                request = request.override(tools=[
                    t for t in request.tools if tool_name(t) not in TOOLS or tool_name(t) == "TaskCreate"
                    or (tool_name(t) == "ShutdownRequest" and self.delivery.recruited_members())
                    or (tool_name(t) == "ShutdownRespond" and work.state.shutdown)
                ])
            if self.delivery.awaiting_recovery_mail(self.member):
                guidance += "\nQueued recovery instructions are pending. End this response without acting."
            request = request.override(
                system_message=append_to_system_message(request.system_message, guidance),
                messages=messages,
            )
        else:
            request = request.override(tools=[t for t in request.tools if tool_name(t) not in TOOLS])
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        name = call["name"]
        if name != send_message.name and name not in TOOLS:
            return await handler(request)
        metadata = {}
        try:
            turn_id = self.delivery.execution(self.member, request.runtime)
            if turn_id is None or request.tool is not TOOLS.get(name, send_message):
                raise ValueError("Team communication requires an active team invocation.")
            args = call["args"]
            if not isinstance(args, dict):
                raise ValueError("Supply an object of named arguments.")
            if name == send_message.name:
                if args.keys() != {"recipient", "message"}:
                    raise ValueError("Supply a recipient and message.")
                content = self.delivery.send(self.member, turn_id, args["recipient"], args["message"])
            else:
                work = self.delivery.work
                if name == "TaskClaim" and self.member:
                    self._require_inspection(request)
                content = work.call(self.member, turn_id, call,
                                    checkpoint_id=request.runtime.execution_info.checkpoint_id)
                if name in READ:
                    result = json.loads(content)["result"]
                    rows = result if isinstance(result, list) else [result]
                    metadata["mira_work_read"] = {row["id"]: [work.state.team_id, row["availability_epoch"]]
                                                  for row in rows if work.state.eligible(row["id"])}
                else:
                    metadata["mira_work"] = work.state.team_id
        except ValueError as exc:
            return ToolMessage(str(exc), name=name, tool_call_id=call["id"], status="error")
        except OSError:
            return ToolMessage("Team state could not be saved.", name=name, tool_call_id=call["id"], status="error")
        return ToolMessage(content, name=name, tool_call_id=call["id"], additional_kwargs=metadata)

    def _require_inspection(self, request) -> None:
        state = self.delivery.work.state
        key = request.tool_call["args"].get("task_id")
        if not isinstance(key, str) or not state.eligible(key):
            return  # Normal transition validation or replay supplies the result.
        expected = [state.team_id, state.items[key].epoch]
        for message in reversed(request.runtime.state.get("messages", ())):
            if isinstance(message, ToolMessage) and message.name in READ and message.status == "success":
                if message.additional_kwargs.get("mira_work_read", {}).get(key) == expected:
                    return
        raise ValueError("Inspect the current unassigned task with TaskGet or TaskList before claiming it.")


class WithoutTeamCommunication(AgentMiddleware):
    """Remove the parent-only communication slot from a synchronous fork."""

    name = TeamCommunicationMiddleware.name


@tool
async def recruit_teammate(name: str, instructions: str) -> str:
    """Start one specialist on a distinct assignment now. Include its scope and constraints. Findings return automatically.

    Use a unique name of 1-30 letters, digits, underscores or hyphens starting with a letter.
    """
    raise RuntimeError("Recruitment requires the Lead agent's team middleware.")


class TeamMiddleware(AsyncSubAgentMiddleware):
    """Keep native task tracking and route local recruits to the owning team."""

    def __init__(
        self, transport: InProcessAsyncTaskTransport | None, project_agents: list[AsyncSubAgent],
        retired_threads: frozenset[str],
    ) -> None:
        spec: AsyncSubAgent = {
            "name": TEAM_MEMBER, "description": "Independent MIRA teammate", "graph_id": TEAM_MEMBER,
        }
        super().__init__(async_subagents=[spec] if transport is not None else project_agents)
        self.transport = transport
        self._retired_threads = retired_threads
        self._project = None
        if transport is not None:
            self._start_tool = bind_native_start(self, spec, transport.client)
            if project_agents:
                self._project = AsyncSubAgentMiddleware(async_subagents=project_agents)
            self.tools = [recruit_teammate, *(self._project.tools if self._project else ())]

    async def _aobserve_task(self, task):
        if self.transport is None:
            return await super()._aobserve_task(task)
        with self.transport.observing_initial():
            return await super()._aobserve_task(task)

    async def _apull(self, tasks):
        # The native checkpoint can lag the committed launch. Recover missing
        # associations and retire stale ones without replaying the launch tool.
        native = self.transport.native_tasks() if self.transport is not None else {}
        restored = {key: task for key, task in native.items() if key not in tasks}
        current = {key: task for key, task in tasks.items() if key in native}
        project_tasks = {key: task for key, task in tasks.items() if key not in native and key not in self._retired_threads}
        if self.transport is None:
            project, observed = await super()._apull(project_tasks), {}
        else:
            project = await self._project._apull(project_tasks) if self._project else {}
            observed = await super()._apull({**restored, **current})
        retired = {key: {**task, "status": "cancelled"} for key, task in tasks.items()
                   if key in self._retired_threads and task["status"] in {"pending", "running", "waiting"}}
        records = {**project.get("async_tasks", {}), **restored, **observed.get("async_tasks", {}), **retired}
        # TeamDelivery supplies lifecycle context. Keep native status updates
        # without the duplicate notification or its extra model iteration.
        return {**project, "async_tasks": records} if records else project

    def _project_tool_request(self, request):
        # Stock project tools also read async_tasks for list/check/update/cancel.
        # Keep local thread IDs out of SDK calls to project deployments.
        is_project_tool = any(tool.name == request.tool_call["name"] for tool in self.tools if tool is not recruit_teammate)
        if is_project_tool and (tasks := request.runtime.state.get("async_tasks")):
            native = self.transport.native_tasks() if self.transport is not None else {}
            project_tasks = {key: task for key, task in tasks.items() if key not in native and key not in self._retired_threads}
            return request.override(runtime=replace(request.runtime, state={**request.runtime.state, "async_tasks": project_tasks}))
        return request

    def wrap_tool_call(self, request, handler):
        if self.transport is not None and request.tool_call["name"] == recruit_teammate.name:
            return self._error(request.tool_call["id"], "Recruitment requires async execution.")
        return handler(self._project_tool_request(request))

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if self.transport is None or call["name"] != recruit_teammate.name:
            return await handler(self._project_tool_request(request))
        call_id = call["id"]
        args = call["args"]
        if args.keys() != {"name", "instructions"}:
            return self._error(call_id, "Supply a name and initial instructions.")
        if not self.transport.accepting:
            return self._error(call_id, "Team is closed.")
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
            self.transport.start(member, tracked)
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
