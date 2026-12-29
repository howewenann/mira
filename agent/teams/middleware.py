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
from langchain.agents.middleware.types import hook_config
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command

from agent.teams.approvals import rejected_write, unresolved_write
from agent.teams.deepagents_compat import bind_native_start
from agent.teams.polling import stalled
from agent.teams.registry import LEAD, TEAM_MEMBER
from agent.teams.transport import InProcessAsyncTaskTransport
from agent.teams.work_tools import LEAD_TOOLS, MEMBER_TOOLS, READ, READ_RECEIPTS, TOOLS
from agent.tools.specs import tool_name

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from agent.teams.delivery import TeamDelivery


LEADER_RULES = (
    "You are Lead. Own the user's objective and integrate the results. "
    "You are responsible for the shared task board. Before declaring the objective complete, "
    "reconcile outstanding tasks with delivered results. Coordinate with their owners to resolve "
    "unfinished work. Report genuine blockers to the user. "
    "Recruit each specialist once with team_recruit, distinct scope and user constraints. "
    "Create each tracked task once. Use returned task IDs in blocked_by for dependencies. "
    "For existing teammates use team_work_assign with the returned task_id. "
    "Only use team_recruit for a new specialist with their own task_id. They start when all dependencies are complete. "
    "Findings return automatically. Do not poll or resend assignments. "
    "Use team_work_assign to transfer settled failed work to another idle teammate. "
    "Use the agent-teams skill for coordination guidance."
)
COLLAB = (
    "You are an independent teammate. Stay within your assignment and length limit. "
    "When asked to collaborate, use team_message directly with the named peer. "
    "In discussion, send one point at a time and let your peer respond. Skip acknowledgements. "
    "Your concise final answer goes to Lead automatically and may answer a sole peer request. "
    "Report a blocker once and end your turn. Never poll or send reminders. New messages can wake you."
)
REVIEW_RULES = (
    "Review requests call for recommendations. Edit only when asked. "
    "Derive expected behavior from the documentation first. Compare the implementation "
    "against that expectation and cite both sources."
)
SHARED_WORK = (
    "Use team_work_claim to start work. For unassigned work inspect team_work_list or team_work_get first. "
    "Report each finished task using team_work_complete with your findings. Lead receives them automatically."
)


@tool
async def team_message(recipient: str, message: str, reply_to: int | None = None) -> str:
    """Send a public message to one named teammate or ask Lead a question.

    A named recipient can reply even if currently idle. For example, ask
    "Does the implementation meet the documented contract? Cite the evidence."
    Sending is non-blocking. Use the exact roster name, one recipient per call.
    To answer a specific Team message #6 from the recipient, set reply_to=6.
    Omit reply_to for new messages.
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
        self.tools = [team_message, *(MEMBER_TOOLS if member else LEAD_TOOLS)]

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        if not self.delivery.execution(self.member, runtime):
            return None
        messages = state["messages"]
        if self.member and rejected_write(messages):
            return {"messages": [AIMessage(content="File change declined. Work stopped. "
                                                   "Do not retry or reassign without user instructions.")],
                    "jump_to": "end"}
        last = next((m for m in reversed(messages) if not isinstance(m, ToolMessage)), None)
        if isinstance(last, AIMessage) and last.tool_calls and all(self._blocked(call) for call in last.tool_calls):
            # End with a non-deliverable response. Without a final message the
            # stream can fall back to the assignment and report it to Lead.
            return {"messages": [AIMessage(content="WAITING")], "jump_to": "end"}
        if stalled(messages):
            if self.member is None:
                self.delivery.pause_review()
            source = "shared work" if messages[-1].name in READ else "filesystem"
            return {"messages": [AIMessage(content=f"Paused after repeated unchanged {source} checks. "
                                                   "Waiting for new information.")], "jump_to": "end"}
        return None

    def _blocked(self, call: dict) -> bool:
        """A queued message or conflicting write cannot advance until its owner resumes."""
        if call["name"] in {"team_message", "team_shutdown_request"}:
            key = "recipient" if call["name"] == "team_message" else "owner"
            name = call["args"].get(key)
            peer = self.delivery.registry.resolve(name) if isinstance(name, str) else None
        else:
            owner = self.delivery.writes.owner(call)
            peer = self.delivery.registry.by_id(owner) if owner else None
        return peer is not None and peer.status == "waiting"

    def tool_error(self, request) -> ToolMessage | None:
        """Guard file ownership and recovery even when resuming straight into tools."""
        owner = self.member.id if self.member else LEAD
        call = request.tool_call
        if reason := self.delivery.writes.check(owner, call):
            return ToolMessage(reason, name=call["name"], tool_call_id=call["id"], status="error")
        if not self.delivery.awaiting_recovery_mail(self.member):
            return None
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
            self.delivery.writes.release(self.member.id if self.member else LEAD)
            messages = self.delivery.model_input(self.member, request.messages)
            rules = COLLAB if self.member else LEADER_RULES
            work = self.delivery.work
            guidance = f"{rules}\n{REVIEW_RULES}\nCurrent team roster: {self.delivery.roster()}."
            if self.member is None:
                if any(tool_name(t) == "task" for t in request.tools):
                    guidance += "\nUse task only for one-off delegation outside the team."
                guidance += self.delivery.lifecycle_context()
            if work.state.items:
                guidance += f"\nShared work (owner_execution shows activity): {work.summary()}"
                if self.member:
                    guidance += "\n" + SHARED_WORK
            if self.delivery.awaiting_recovery_mail(self.member):
                guidance += "\nQueued recovery instructions are pending. End this response without acting."
            request = request.override(
                system_message=append_to_system_message(request.system_message, guidance),
                messages=messages,
                tools=[t for t in request.tools if self._visible(tool_name(t))],
            )
        else:
            request = request.override(tools=[t for t in request.tools if tool_name(t) not in TOOLS])
        return await handler(request)

    def _visible(self, name: str | None) -> bool:
        """Filter model choices only. Keep the executable registry intact for replay."""
        if name == "team_shutdown_request":
            return self.delivery.can_request_shutdown()
        if name == "team_shutdown_respond":
            return self.member is not None and self.delivery.work.pending_shutdown(self.member.id) is not None
        if name == "team_work_start":
            return False
        return name not in TOOLS or name == "team_work_create" or bool(self.delivery.work.state.items)

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        name = call["name"]
        if name != team_message.name and name not in TOOLS:
            return await handler(request)
        metadata = {}
        try:
            turn_id = self.delivery.execution(self.member, request.runtime)
            if turn_id is None or request.tool is not TOOLS.get(name, team_message):
                raise ValueError("Team communication requires an active team invocation.")
            args = call["args"]
            if not isinstance(args, dict):
                raise ValueError("Supply an object of named arguments.")
            if name == team_message.name:
                if args.keys() - {"reply_to"} != {"recipient", "message"}:
                    raise ValueError("Supply a recipient and message.")
                content = self.delivery.send(self.member, turn_id, args["recipient"], args["message"],
                                             reply_to=args.get("reply_to"), tool_call_id=call["id"])
            else:
                work = self.delivery.work
                if name == "team_work_claim" and self.member:
                    self._require_inspection(request)
                if (name == "team_work_complete" and self.member
                        and call["id"] not in work.state.calls.get(self.member.id, {})):
                    reason = unresolved_write(request.runtime.state["messages"],
                                              self.delivery.mail.steering_ids(self.member, turn_id))
                    if reason:
                        raise ValueError(reason)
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
            if isinstance(message, ToolMessage) and message.name in READ_RECEIPTS and message.status == "success":
                if message.additional_kwargs.get("mira_work_read", {}).get(key) == expected:
                    return
        raise ValueError("Inspect the current unassigned task with team_work_get or team_work_list before claiming it.")


class WithoutTeamCommunication(AgentMiddleware):
    """Remove the parent-only communication slot from a synchronous fork."""

    name = TeamCommunicationMiddleware.name


@tool
async def team_recruit(name: str, instructions: str, runtime: ToolRuntime, task_id: str | None = None) -> str:
    """Recruit a new specialist. Use team_work_assign for existing teammates.
    Include scope, constraints and peer names for direct discussion.

    Supply the ID of the specialist's own pending, unassigned task returned by team_work_create.
    Recruitment waits for its blockers to complete. Omit task_id for immediate untracked work.

    Use a unique name of 1-30 letters, digits, underscores or hyphens starting with a letter.
    """
    raise RuntimeError("Recruitment requires the Lead agent's team middleware.")


class TeamMiddleware(AsyncSubAgentMiddleware):
    """Keep native task tracking and route local recruits to the owning team."""

    def __init__(
        self, transport: InProcessAsyncTaskTransport | None, project_agents: list[AsyncSubAgent],
        retired_threads: frozenset[str], delivery: TeamDelivery | None,
    ) -> None:
        spec: AsyncSubAgent = {
            "name": TEAM_MEMBER, "description": "Independent MIRA teammate", "graph_id": TEAM_MEMBER,
        }
        super().__init__(async_subagents=[spec] if transport is not None else project_agents)
        self.transport = transport
        self.delivery = delivery
        self._retired_threads = retired_threads
        self._project = None
        if transport is not None:
            self._start_tool = bind_native_start(self, spec, transport.client)
            # Keep the streamed call and result under one name. ToolNode caches
            # runtime injection by name, so both signatures declare ToolRuntime.
            self._start_tool.name = team_recruit.name
            if project_agents:
                self._project = AsyncSubAgentMiddleware(async_subagents=project_agents)
            self.tools = [team_recruit, *(self._project.tools if self._project else ())]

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
        is_project_tool = any(tool.name == request.tool_call["name"] for tool in self.tools if tool is not team_recruit)
        if is_project_tool and (tasks := request.runtime.state.get("async_tasks")):
            native = self.transport.native_tasks() if self.transport is not None else {}
            project_tasks = {key: task for key, task in tasks.items() if key not in native and key not in self._retired_threads}
            return request.override(runtime=replace(request.runtime, state={**request.runtime.state, "async_tasks": project_tasks}))
        return request

    def wrap_tool_call(self, request, handler):
        if self.transport is not None and request.tool_call["name"] == team_recruit.name:
            return self._error(request.tool_call["id"], "Recruitment requires async execution.")
        return handler(self._project_tool_request(request))

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if self.transport is None or call["name"] != team_recruit.name:
            return await handler(self._project_tool_request(request))
        call_id = call["id"]
        args = call["args"]
        if args.keys() - {"task_id"} != {"name", "instructions"}:
            return self._error(call_id, "Supply name, instructions and optionally the specialist's own task_id.")
        task_id = args.get("task_id")
        if not self.transport.accepting:
            return self._error(call_id, "Team is closed.")
        try:
            if task_id is not None:
                self.delivery.work.recruitable_task(task_id)
            member = self.transport.registry.reserve(args["name"], args["instructions"])
            if task_id is not None:
                member.instructions = f"Claim and complete task #{task_id}. {member.instructions}"
        except ValueError as exc:
            return self._error(call_id, str(exc))

        started = False
        try:
            translated = {**call, "args": {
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
            if task_id is not None:
                try:
                    with self.delivery.work.recruitment_assignment(member, task_id):
                        self.transport.start(member, tracked)
                except ValueError as exc:
                    return self._error(call_id, str(exc))
            else:
                self.transport.start(member, tracked)
            started = True
            assignment = f"task #{task_id}" if task_id else "their assignment"
            status = "waiting for dependencies" if member.deferred_task else "scheduled"
            confirmation = [
                msg.model_copy(update={
                    "name": team_recruit.name,
                    "content": f"Recruited {member.name} for {assignment}, {status}.",
                })
                if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id else msg
                for msg in messages
            ]
            return replace(result, update={**update, "messages": confirmation})
        except Exception:
            return self._error(call_id, "Could not start the teammate.")
        finally:
            if not started:
                await self.transport.abort(member)

    @staticmethod
    def _error(call_id: str, message: str) -> ToolMessage:
        return ToolMessage(message, name=team_recruit.name, tool_call_id=call_id, status="error")


class WithoutTeamMiddleware(AgentMiddleware):
    """Replace the parent's async tool registration on a synchronous fork."""

    name = TeamMiddleware.__name__


class WithoutAsyncSubAgentMiddleware(AgentMiddleware):
    """Keep native project async tools on the parent when Team mode is off."""

    name = AsyncSubAgentMiddleware.__name__


class WithoutTaskMiddleware(AgentMiddleware):
    """Replace DeepAgents' task registration in a teammate's own agent."""

    name = SubAgentMiddleware.__name__
