"""Flat model schemas only. Execution belongs to the owning team middleware."""

from langchain_core.tools import tool

from agent.teams.registry import LEAD

_SCOPE = "Shared work requires a trusted root team invocation."


@tool("team_work_create")
async def create(subject: str, description: str, blocked_by: list[str]) -> str:
    """Create one independently assignable backlog item. Each item has one owner.
    Use existing task IDs for dependencies or [] for none.

    Pass the returned ID to team_work_assign for an existing teammate or team_recruit for a new one.
    Exact duplicates return the current item.
    """
    raise RuntimeError(_SCOPE)


@tool("team_work_get")
async def get(task_id: str) -> str:
    """Inspect one task, its dependencies and current owner execution by ID."""
    raise RuntimeError(_SCOPE)


@tool("team_work_list")
async def list_tasks() -> str:
    """Inspect work and blockers. Use owner_execution for current activity. Do not poll."""
    raise RuntimeError(_SCOPE)


@tool("team_work_assign")
async def assign(task_id: str, owner: str) -> str:
    """Assign pending work or transfer a settled failed task to another idle teammate by name."""
    raise RuntimeError(_SCOPE)


@tool("team_work_set_dependencies")
async def dependencies(task_id: str, blocked_by: list[str]) -> str:
    """Replace dependencies on pending unassigned work. Use [] to remove all dependencies."""
    raise RuntimeError(_SCOPE)


@tool("team_work_start")
async def start(task_id: str) -> str:
    """Start an unblocked task assigned to you."""
    raise RuntimeError(_SCOPE)


@tool("team_work_claim")
async def claim(task_id: str) -> str:
    """Start your assigned work or atomically take unassigned work after team_work_get or team_work_list. Requires unblocked work."""
    raise RuntimeError(_SCOPE)


@tool("team_work_complete")
async def complete(task_id: str, result: str) -> str:
    """Finish one in-progress task and send its findings to Lead. Include the actual findings in result."""
    raise RuntimeError(_SCOPE)


@tool("team_shutdown_request")
async def request_shutdown(owner: str) -> str:
    """Ask one recruited teammate by name to acknowledge or refuse graceful shutdown."""
    raise RuntimeError(_SCOPE)


@tool("team_shutdown_respond")
async def respond(request_id: str, accept: bool) -> str:
    """Answer a presented shutdown request by ID. Unfinished assigned work forces refusal."""
    raise RuntimeError(_SCOPE)


READ = {get.name, list_tasks.name}
# Earlier checkpoint messages can still prove inspection for the same epoch.
READ_RECEIPTS = READ | {"TaskGet", "TaskList"}
LEAD_TOOLS = (get, list_tasks, create, assign, dependencies, request_shutdown)
MEMBER_TOOLS = (get, list_tasks, start, claim, complete, respond)
TOOLS = {spec.name: spec for spec in (*LEAD_TOOLS, *MEMBER_TOOLS)}


def validate(actor: str, name: str, args: dict, *, committed: bool = False) -> None:
    spec = TOOLS.get(name)
    if spec is None or spec not in (LEAD_TOOLS if actor == LEAD else MEMBER_TOOLS):
        raise ValueError("Tool is unavailable for this team role.")
    # Before combined reporting, stored completions contained only the task ID.
    if committed and name == "team_work_complete" and isinstance(args, dict) and args.keys() == {"task_id"}:
        return
    if not isinstance(args, dict) or args.keys() != spec.args.keys():
        raise ValueError(f"{name} expects exactly: {', '.join(spec.args) or 'no arguments'}.")
