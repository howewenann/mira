"""Agent construction for MIRA's action and planning modes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.middleware import FilesystemMiddleware
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.types import AgentMiddleware

from agent.execution import (
    ExecutableRegistryError,
    ExecutionContextMiddleware,
    MiraContext,
    create_mira_context,
    executable_tool_registry,
)
from agent.llm import get_llm, get_rubric_model_name
from agent.middleware import (
    CorrectionMiddleware,
    ModelCompatibilityMiddleware,
    ModelToolVisibilityMiddleware,
    PlanningStageEnforcementMiddleware,
    ProjectToolErrorMiddleware,
    QUICKJS_PTC_TOOLS,
    build_agent_middleware,
)
from agent.middleware.builder import subagents_with_repeated_tool_call_guard
from agent.middleware.steering import SteeringMiddleware
from agent.rubric.middleware import MiraRubricMiddleware as RubricMiddleware
from agent.planning.response_status import PlanningResponseStatusRule
from agent.planning.tool_context import PlanningToolContext
from agent.planning.criteria import SuccessCriteriaService
from agent.planning.policy import (
    FINALIZE_GOAL_TOOL,
    FINALIZE_PLAN_TOOL,
    PLAN_DENIED_FS_OPERATIONS,
    PLAN_DISABLED_TOOLS,
    PREPARE_GOAL_TOOL,
    PREPARE_PLAN_TOOL,
    SHARED_QUESTION_POLICY,
    plan_system_prompt,
)
from agent.resources import build_resources
from agent.subagents.compilation import compile_dynamic_subagents
from agent.subagents.discovery import resolve_subagent_tool_allowlists
from agent.tools.specs import backend_supports_delete, collect_tool_specs, tool_name
from agent.tools.skill_validation import VALIDATE_SKILL_TOOL
from agent.workflows.agents import WorkflowAgentRegistry
from config.metadata import ModelMetadata
from config.settings import (
    EXECUTE_TOOL,
    INBUILT_DANGEROUS_TOOLS,
    PTC_INAPPLICABLE_TOOLS,
    READ_ONLY_BUILTIN_TOOLS,
    dynamic_subagent_response_schema_enabled,
    dynamic_subagents_enabled,
    hitl_settings,
    planning_todos_enabled,
    planning_response_status_max_retries,
    rubric_enabled,
    rubric_max_iterations,
    tool_always_allow,
    tool_enabled,
    tool_policy,
    tool_plan_access,
    tool_ptc,
    tool_rubric_access,
    mcp_tool_policy,
    mcp_server_enabled,
    RUBRIC_MODEL,
    SUMMARIZATION_MODEL,
    model_assignment,
    middleware_span_mode,
)
from tracing.middleware_spans import middleware_span_policy

if TYPE_CHECKING:
    from agent.teams.registry import Teammate
    from core.application.team_delivery import TeamDelivery

SETTINGS_INTERRUPTS = "__mira_settings_interrupts__"
ACTION_EXCLUDED_TOOLS = (
    PREPARE_PLAN_TOOL,
    PREPARE_GOAL_TOOL,
    FINALIZE_PLAN_TOOL,
    FINALIZE_GOAL_TOOL,
)
PLAN_EXCLUDED_TOOLS = PLAN_DISABLED_TOOLS

PLAN_SYSTEM_PROMPT = plan_system_prompt()
ACT_SYSTEM_PROMPT = """Follow the user's request and the instructions available in your context.
Use the available tools when they help achieve the requested outcome.

Inspect relevant context before consequential actions.

{question_policy}

Respect tool permissions and approval requirements.
Be accurate about what you completed, what failed, and what remains unresolved.
""".format(question_policy=SHARED_QUESTION_POLICY)


def build_agent(
    config: dict[str, Any],
    workspace: Path,
    checkpointer: Any,
    metadata: ModelMetadata | None = None,
    mcp_manager: Any | None = None,
    resources: Any | None = None,
    *,
    team_delivery: TeamDelivery | None = None,
    team_member: Teammate | None = None,
    retired_team_threads: frozenset[str] = frozenset(),
) -> Any:
    """Build the normal action agent with read/write filesystem access."""
    agent = _build_agent(
        config=config,
        workspace=workspace,
        checkpointer=checkpointer,
        metadata=metadata,
        permissions=_action_permissions(),
        system_prompt=ACT_SYSTEM_PROMPT,
        interrupt_on=SETTINGS_INTERRUPTS,
        excluded_tools=ACTION_EXCLUDED_TOOLS,
        enable_execute_backend=tool_enabled(config, EXECUTE_TOOL),
        enable_rubric=rubric_enabled(config),
        mcp_manager=mcp_manager,
        planning=False,
        resources=resources,
        teammate=team_member is not None,
        team_delivery=team_delivery,
        team_member=team_member,
        retired_team_threads=retired_team_threads,
    )
    return agent


def build_plan_agent(
    config: dict[str, Any],
    workspace: Path,
    checkpointer: Any,
    metadata: ModelMetadata | None = None,
    mcp_manager: Any | None = None,
    resources: Any | None = None,
    *,
    teammate: bool = False,
) -> Any:
    """Build the planning agent with project write tools hidden and denied."""
    agent = _build_agent(
        config=config,
        workspace=workspace,
        checkpointer=checkpointer,
        metadata=metadata,
        permissions=_plan_permissions(),
        system_prompt=PLAN_SYSTEM_PROMPT,
        interrupt_on=SETTINGS_INTERRUPTS,
        excluded_tools=PLAN_EXCLUDED_TOOLS,
        enable_execute_backend=False,
        extra_middleware=[
            PlanningStageEnforcementMiddleware(),
            CorrectionMiddleware(
                rules=(
                    PlanningResponseStatusRule(workflow="plan"),
                    PlanningResponseStatusRule(workflow="goal"),
                ),
                max_retries=planning_response_status_max_retries(config),
            ),
        ],
        omitted_tools=(),
        mcp_manager=mcp_manager,
        planning=True,
        resources=resources,
        teammate=teammate,
    )
    return agent


def _build_agent(
    config: dict[str, Any],
    workspace: Path,
    checkpointer: Any,
    metadata: ModelMetadata | None,
    permissions: list[FilesystemPermission],
    system_prompt: str | None = None,
    extra_middleware: list[AgentMiddleware] | None = None,
    interrupt_on: dict[str, Any] | str | None = None,
    excluded_tools: tuple[str, ...] = (),
    enable_execute_backend: bool = False,
    enable_rubric: bool = False,
    omitted_tools: tuple[str, ...] = (PREPARE_GOAL_TOOL, PREPARE_PLAN_TOOL),
    mcp_manager: Any | None = None,
    planning: bool = False,
    resources: Any | None = None,
    teammate: bool = False,
    team_delivery: TeamDelivery | None = None,
    team_member: Teammate | None = None,
    retired_team_threads: frozenset[str] = frozenset(),
) -> Any:
    """Create a DeepAgents agent from shared MIRA wiring.

    MIRA delegates filesystem tools, subagent orchestration, and middleware to
    DeepAgents. Keeping that wiring here separates agent construction from REPL
    control flow.
    """
    model = get_llm(config, metadata=metadata)
    resources = resources or build_resources(
        Path(workspace),
        settings=(config or {}).get("settings"),
        enable_execute=enable_execute_backend,
        config=config,
        mcp_manager=mcp_manager,
    )
    backend = resources.backend
    local_metadata = resources.metadata["tools"]
    active_local_names = {tool_name(tool) for tool in resources.tools}
    project_tool_names = frozenset(
        str(item["name"])
        for item in local_metadata
        if item.get("source") == "project" and item.get("name") in active_local_names
    )
    permissions = [] if enable_execute_backend else permissions
    excluded_tools = effective_excluded_tools(
        config,
        excluded_tools,
        enable_execute_backend,
        planning=planning,
    )
    if not backend_supports_delete(backend):
        excluded_tools = (*excluded_tools, "delete")
    rubric_model = model
    if enable_rubric and model_assignment(config, RUBRIC_MODEL):
        rubric_model = get_llm(config, role=RUBRIC_MODEL)
    summary_model = (
        get_llm(config, role=SUMMARIZATION_MODEL)
        if model_assignment(config, SUMMARIZATION_MODEL)
        else None
    )
    mcp_tools: list[Any] = []
    mcp_metadata: list[dict[str, str]] = []
    if mcp_manager is not None:
        mcp_tools, mcp_metadata = mcp_manager.tools_for_mode(
            (config or {}).get("settings"),
            planning=planning,
        )
    resolved_interrupt_on = (
        _write_interrupts(config, [*local_metadata, *mcp_metadata], planning=planning)
        if interrupt_on == SETTINGS_INTERRUPTS
        else interrupt_on
    )
    if isinstance(resolved_interrupt_on, dict):
        resolved_interrupt_on = {
            name: rule for name, rule in resolved_interrupt_on.items() if name not in excluded_tools
        }
    tools = [
        tool
        for tool in resources.tools
        if tool_name(tool) not in omitted_tools
        and (not planning or _local_tool_available_in_plan(config, local_metadata, tool_name(tool)))
    ]
    tools.extend(mcp_tools)
    if teammate:
        tools = [tool for tool in tools if tool_name(tool) not in excluded_tools]
    builtin_tool_names = {
        name
        for tool in FilesystemMiddleware(backend=backend).tools
        if (name := tool_name(tool)) is not None
    }
    subagents, subagent_tool_issues = resolve_subagent_tool_allowlists(
        [] if teammate else resources.subagents,
        tools,
        builtin_tool_names,
        resources.subagent_discovery,
        excluded_tools,
    )
    rubric_middleware: list[AgentMiddleware] = []
    if enable_rubric:
        rubric_tools, rubric_interrupts = effective_rubric_tools(
            config,
            backend,
            tools,
            [*local_metadata, *mcp_metadata],
            excluded_tools,
        )
        rubric_middleware.append(
            RubricMiddleware(
                model=rubric_model,
                verifier_tools=rubric_tools,
                verifier_middleware=(
                    [HumanInTheLoopMiddleware(interrupt_on=rubric_interrupts)] if rubric_interrupts else []
                ),
                max_iterations=rubric_max_iterations(config),
            )
        )
    communication = None
    if team_delivery is not None and not planning:
        from agent.teams.middleware import TeamCommunicationMiddleware

        communication = TeamCommunicationMiddleware(team_delivery, team_member)
    extra_middleware = [
        *(extra_middleware or []),
        *rubric_middleware,
        *([ProjectToolErrorMiddleware(project_tool_names)] if project_tool_names else []),
        ModelToolVisibilityMiddleware(excluded_tools, team=communication),
    ]
    subagents = subagents_with_project_tool_errors(subagents, project_tool_names)
    subagents = subagents_with_model_compatibility(subagents, Path(workspace))
    subagents = subagents_with_execution_context(subagents)
    subagents = subagents_with_repeated_tool_call_guard(subagents, config.get("settings"))
    workflow_subagents = tuple(subagents)
    if teammate:
        from agent.teams.middleware import WithoutTaskMiddleware

        extra_middleware.append(WithoutTaskMiddleware())
    if communication is not None:
        extra_middleware.append(communication)
    if not planning and not teammate and (team_delivery is not None or retired_team_threads):
        project_agents = [spec for spec in subagents if isinstance(spec, dict) and "graph_id" in spec]
        if team_delivery is not None or project_agents:
            from agent.teams.middleware import TeamMiddleware, WithoutTeamCommunication, WithoutTeamMiddleware

            transport = team_delivery.transport if team_delivery is not None else None
            extra_middleware.append(TeamMiddleware(transport, project_agents, retired_team_threads))
            # Stock async middleware is parent-only. Override this caller-supplied
            # replacement by name when DeepAgents copies custom middleware to a fork.
            fork_overrides: list[AgentMiddleware] = [WithoutTeamMiddleware()]
            if team_delivery is not None:
                fork_overrides.append(WithoutTeamCommunication())
            subagents = [
                {**spec, "middleware": [*spec.get("middleware", []), *fork_overrides]}
                if isinstance(spec, dict) and spec.get("mode") == "fork" and "runnable" not in spec else spec
                for spec in subagents if not isinstance(spec, dict) or "graph_id" not in spec
            ]
    settings = (config or {}).get("settings")
    with middleware_span_policy(middleware_span_mode(settings)):
        if dynamic_subagents_enabled(settings) and not dynamic_subagent_response_schema_enabled(settings):
            subagents = compile_dynamic_subagents(
                subagents,
                model=model,
                tools=tools,
                backend=backend,
                permissions=permissions,
                interrupt_on=resolved_interrupt_on,
                enable_todos=planning_todos_enabled(settings),
            )

        middleware_stack = build_agent_middleware(
            model=model,
            summary_model=summary_model,
            backend=backend,
            workspace=Path(workspace),
            settings=settings,
            ptc_tools=effective_ptc_tool_names(
                config,
                tools,
                [*local_metadata, *mcp_metadata],
                excluded_tools,
            ),
            extra_middleware=[ExecutionContextMiddleware(), *extra_middleware],
            enable_eval=not teammate,
        )

        agent = create_deep_agent(
            model=model,
            backend=backend,
            middleware=middleware_stack.items,
            tools=tools,
            skills=resources.skills,
            memory=resources.memory,
            subagents=subagents,
            permissions=permissions,
            system_prompt=system_prompt,
            interrupt_on=resolved_interrupt_on,
            checkpointer=checkpointer,
            context_schema=PlanningToolContext if planning else MiraContext,
        )
    try:
        executable_tools = executable_tool_registry(agent, excluded=excluded_tools)
    except ExecutableRegistryError:
        # Construction tests use deliberately tiny stand-ins. A real compiled
        # LangGraph surface must retain the supported ToolNode shape.
        if type(agent).__module__.startswith("langgraph"):
            raise
    else:
        subagent_names = tuple(
            name
            for spec in subagents
            if (name := _subagent_name(spec))
        ) if "task" in executable_tools else ()
        # Team operations require the root ToolNode's original call ID and
        # trusted turn. Do not forward it through generic programmatic tools.
        context_tools = executable_tools
        if communication is not None:
            root_only = {tool.name for tool in communication.tools}
            context_tools = {name: tool for name, tool in executable_tools.items() if name not in root_only}
        _attach_execution_context(agent, context_tools, subagent_names, Path(workspace))
        _attach_workflow_agents(
            agent,
            WorkflowAgentRegistry(
                specs=workflow_subagents,
                model=model,
                tools=tuple(tools),
                builtin_tool_names=frozenset(builtin_tool_names),
                discovery=resources.subagent_discovery,
                excluded_tool_names=frozenset(excluded_tools),
                backend=backend,
                skills=tuple(resources.skills),
                permissions=tuple(permissions),
                interrupt_on=(
                    resolved_interrupt_on
                    if isinstance(resolved_interrupt_on, dict)
                    else None
                ),
                enable_todos=planning_todos_enabled(settings),
            ),
        )
    _attach_tool_specs(
        agent,
        collect_tool_specs(
            backend,
            middleware_stack.items,
            tools,
            [*local_metadata, *mcp_metadata],
            excluded_tools,
        ),
    )
    combined_metadata = {**resources.metadata, "tools": [*local_metadata, *mcp_metadata]}
    _attach_resources(agent, combined_metadata)
    _attach_context_report_config(
        agent,
        system_prompt=system_prompt or "",
        memory_sources=resources.memory,
        skill_sources=resources.skills,
    )
    _attach_tool_failures(agent, resources.tool_failures)
    _attach_resource_issues(
        agent,
        [*resources.issues, *subagent_tool_issues],
        resources.subagent_discovery,
    )
    _attach_backend(agent, backend, resources.project_backend)
    # A rebuilt agent may resume a checkpoint whose DeepAgents skill metadata
    # predates /reload. Refresh each thread on its first turn with this graph.
    if hasattr(agent, "astream_events"):
        agent.mira_skills_refreshed_threads = set()
        agent.mira_mcp_manager = mcp_manager
        agent.mira_skills_generation = getattr(mcp_manager, "skills_generation", None)
    _attach_summarization(agent, middleware_stack.summarization, middleware_stack.compaction)
    if enable_rubric:
        _attach_rubric_model_name(agent, get_rubric_model_name(config))
    if planning:
        _attach_planning_context(agent, SuccessCriteriaService(config, metadata=metadata))
    return agent


def subagents_with_project_tool_errors(
    subagents: list[Any],
    project_tool_names: frozenset[str],
) -> list[Any]:
    """Add project-tool recovery to raw subagents without mutating user specs."""
    if not project_tool_names:
        return list(subagents)

    prepared: list[Any] = []
    for spec in subagents:
        if not isinstance(spec, dict) or "graph_id" in spec or "runnable" in spec:
            prepared.append(spec)
            continue
        copied = dict(spec)
        middleware = list(spec.get("middleware") or [])
        if not any(isinstance(item, ProjectToolErrorMiddleware) for item in middleware):
            middleware.append(ProjectToolErrorMiddleware(project_tool_names))
        copied["middleware"] = middleware
        prepared.append(copied)
    return prepared


def subagents_with_model_compatibility(
    subagents: list[Any],
    workspace: Path,
) -> list[Any]:
    """Add model-boundary compatibility to MIRA-owned raw subagents."""
    prepared: list[Any] = []
    for spec in subagents:
        if not isinstance(spec, dict) or "graph_id" in spec or "runnable" in spec:
            prepared.append(spec)
            continue
        copied = dict(spec)
        middleware = list(spec.get("middleware") or [])
        if not any(isinstance(item, ModelCompatibilityMiddleware) for item in middleware):
            middleware.append(ModelCompatibilityMiddleware(workspace))
        copied["middleware"] = middleware
        prepared.append(copied)
    return prepared


def subagents_with_execution_context(subagents: list[Any]) -> list[Any]:
    """Give raw subagents runtime binding and their own steering scope."""
    prepared: list[Any] = []
    for spec in subagents:
        if not isinstance(spec, dict) or "graph_id" in spec or "runnable" in spec:
            prepared.append(spec)
            continue
        copied = dict(spec)
        middleware = list(spec.get("middleware") or [])
        if not any(isinstance(item, ExecutionContextMiddleware) for item in middleware):
            middleware.append(ExecutionContextMiddleware())
        # Native after-agent hooks reverse the registration order. Keep any
        # supplied steering instance ahead of hooks that can continue the child.
        steering = next((item for item in middleware if isinstance(item, SteeringMiddleware)), None)
        if steering is not None:
            middleware.remove(steering)
        middleware.insert(0, steering if steering is not None else SteeringMiddleware())
        copied["middleware"] = middleware
        prepared.append(copied)
    return prepared


def _subagent_name(spec: Any) -> str:
    if isinstance(spec, dict):
        return str(spec.get("name") or "")
    return str(getattr(spec, "name", "") or "")


def _action_permissions() -> list[FilesystemPermission]:
    """Allow the action agent to read and write inside the workspace backend."""
    return [
        FilesystemPermission(
            operations=["write"],
            paths=["/mira-defaults/**"],
            mode="deny",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/**"],
            mode="allow",
        ),
    ]


def _plan_permissions() -> list[FilesystemPermission]:
    """Deny writes as a backstop while planning mode is active."""
    return [
        FilesystemPermission(
            operations=list(PLAN_DENIED_FS_OPERATIONS),
            paths=["/**"],
            mode="deny",
        ),
    ]


def _write_interrupts(
    config: dict[str, Any] | None = None,
    tool_metadata: list[dict[str, str]] | None = None,
    *,
    planning: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """Return human approval policy for action-mode tools."""
    tools = hitl_settings(config).get("tools", {})
    interrupts: dict[str, dict[str, list[str]]] = {}
    if not isinstance(tools, dict):
        return interrupts
    for name, spec in tools.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        if name in READ_ONLY_BUILTIN_TOOLS:
            continue
        if not tool_enabled(config, name):
            continue
        if planning and not tool_plan_access(config, name):
            continue
        if spec.get("always_allow") is True:
            continue
        interrupts[name] = {"allowed_decisions": ["approve", "edit", "reject"]}
    for item in tool_metadata or []:
        name = item.get("name")
        if not name or (item.get("source") not in {"project", "mcp"} and not item.get("group")):
            continue
        if name in READ_ONLY_BUILTIN_TOOLS:
            continue
        if item.get("source") == "mcp":
            policy = mcp_tool_policy(config, item.get("server", ""), item.get("original_name", ""))
            if not policy.enabled or (planning and not policy.plan_access) or policy.always_allow:
                continue
        elif (
            not tool_enabled(config, name)
            or (planning and not tool_plan_access(config, name))
            or tool_always_allow(config, name)
        ):
            continue
        interrupts[name] = {"allowed_decisions": ["approve", "edit", "reject"]}
    return interrupts


def _local_tool_available_in_plan(
    config: dict[str, Any] | None,
    metadata: list[dict[str, str]],
    name: str,
) -> bool:
    info = next((item for item in metadata if item.get("name") == name), None)
    if info is None or (info.get("source") != "project" and not info.get("group")):
        return True
    return tool_enabled(config, name) and tool_plan_access(config, name)


def effective_ptc_tool_names(
    config: dict[str, Any] | None,
    tools: list[Any],
    metadata: list[dict[str, str]],
    excluded_tools: tuple[str, ...] = (),
) -> list[str]:
    """Resolve PTC names from tools available to this agent construction.

    QuickJS applies its own final filter against each live model request, so
    later middleware visibility changes remain authoritative.
    """
    excluded = set(excluded_tools)
    names = [
        name
        for name in QUICKJS_PTC_TOOLS
        if name not in excluded and tool_enabled(config, name) and tool_ptc(config, name)
    ]

    for name in INBUILT_DANGEROUS_TOOLS:
        if name in PTC_INAPPLICABLE_TOOLS or name in excluded:
            continue
        if tool_enabled(config, name) and tool_ptc(config, name):
            names.append(name)

    metadata_by_name = {
        item.get("name", ""): item
        for item in metadata
        if item.get("name")
    }
    for tool in tools:
        name = tool_name(tool)
        if name in excluded or name in names:
            continue
        item = metadata_by_name.get(name, {})
        source = item.get("source")
        if (source == "project" or item.get("group")) and tool_enabled(config, name) and tool_ptc(config, name):
            names.append(name)
        elif source == "mcp":
            policy = mcp_tool_policy(
                config,
                item.get("server", ""),
                item.get("original_name", ""),
            )
            if mcp_server_enabled(config, item.get("server", "")) and policy.enabled and policy.ptc:
                names.append(name)
    return names


def effective_rubric_tools(
    config: dict[str, Any] | None,
    backend: Any,
    tools: list[Any],
    metadata: list[dict[str, str]],
    excluded_tools: tuple[str, ...] = (),
) -> tuple[list[Any], dict[str, Any]]:
    """Build the grader's enabled tool surface and normal HITL policy."""
    excluded = set(excluded_tools)
    filesystem_names = [
        name
        for name in READ_ONLY_BUILTIN_TOOLS
        if name != VALIDATE_SKILL_TOOL
        and name not in excluded
        and tool_enabled(config, name)
        and tool_rubric_access(config, name)
    ]
    if (
        EXECUTE_TOOL not in excluded
        and tool_enabled(config, EXECUTE_TOOL)
        and tool_rubric_access(config, EXECUTE_TOOL)
    ):
        filesystem_names.append(EXECUTE_TOOL)
    # DeepAgents requires read_file to remain registered in FilesystemMiddleware;
    # the verifier surface below still honors MIRA's global visibility setting.
    registration_names = list(filesystem_names)
    if "read_file" not in registration_names:
        registration_names.insert(0, "read_file")
    resolved = [
        tool
        for tool in FilesystemMiddleware(backend=backend, tools=registration_names).tools
        if tool_name(tool) in filesystem_names
    ]
    selected = set(filesystem_names) - set(READ_ONLY_BUILTIN_TOOLS)
    metadata_by_name = {item.get("name", ""): item for item in metadata if item.get("name")}

    for tool in tools:
        name = tool_name(tool)
        item = metadata_by_name.get(name, {})
        source = item.get("source")
        if name == VALIDATE_SKILL_TOOL:
            if (
                name not in excluded
                and tool_enabled(config, name)
                and tool_rubric_access(config, name)
            ):
                resolved.append(tool)
            continue
        if name in excluded or (source not in {"project", "mcp"} and not item.get("group")):
            continue
        policy = tool_policy(config, name)
        enabled = policy.enabled
        if source == "mcp":
            server = item.get("server", "")
            policy = mcp_tool_policy(config, server, item.get("original_name", ""))
            enabled = mcp_server_enabled(config, server) and policy.enabled
        if not enabled or not policy.rubric:
            continue
        resolved.append(tool)
        selected.add(name)
    interrupts = _write_interrupts(config, metadata)
    return resolved, {name: rule for name, rule in interrupts.items() if name in selected}


def effective_excluded_tools(
    config: dict[str, Any] | None,
    excluded_tools: tuple[str, ...],
    enable_execute_backend: bool,
    *,
    planning: bool = False,
) -> tuple[str, ...]:
    """Return tool specs that should be hidden from the UI/model metadata."""
    blocked = set(excluded_tools)
    tools = hitl_settings(config).get("tools", {})
    if isinstance(tools, dict):
        blocked.update(
            name
            for name, spec in tools.items()
            if isinstance(name, str) and isinstance(spec, dict) and spec.get("enabled") is False
        )
    if not enable_execute_backend or not tool_enabled(config, EXECUTE_TOOL):
        blocked.add(EXECUTE_TOOL)
    if planning:
        blocked.update(
            name
            for name in READ_ONLY_BUILTIN_TOOLS
            if not tool_plan_access(config, name)
        )
    return tuple(blocked)


def _attach_tool_specs(agent: Any, specs: list[dict[str, str]]) -> None:
    """Attach tool display metadata used by the REPL."""
    try:
        agent.mira_tool_specs = specs
    except AttributeError:
        return


def _attach_resources(agent: Any, resources: dict[str, list[dict[str, str]]]) -> None:
    """Attach resource display metadata used by the REPL."""
    try:
        agent.mira_resources = resources
    except AttributeError:
        return


def _attach_context_report_config(
    agent: Any,
    *,
    system_prompt: str,
    memory_sources: list[str],
    skill_sources: list[str],
) -> None:
    """Attach the exact construction inputs needed for local context audits."""
    try:
        agent.mira_context_report_config = {
            "system_prompt": system_prompt,
            "memory_sources": tuple(memory_sources),
            "skill_sources": tuple(skill_sources),
        }
    except AttributeError:
        return


def _attach_tool_failures(agent: Any, failures: list[Any]) -> None:
    """Attach optional project resource failures for terminal and TUI surfaces."""
    try:
        agent.mira_tool_failures = list(failures)
    except AttributeError:
        return


def _attach_resource_issues(agent: Any, issues: list[Any], discovery: Any) -> None:
    """Expose discovery diagnostics to the TUI without coupling construction."""
    try:
        agent.mira_resource_issues = list(issues)
        agent.mira_subagent_discovery = discovery
    except Exception:
        return


def _attach_backend(agent: Any, backend: Any, project_backend: Any) -> None:
    """Attach the workspace backend for approved filesystem fallback execution."""
    try:
        agent.mira_backend = backend
        agent.mira_project_backend = project_backend
    except AttributeError:
        return


def _attach_summarization(agent: Any, summarization: Any, compaction: Any) -> None:
    """Expose the shared engine and forced path to MIRA consumers."""
    try:
        agent.mira_summarization = summarization
        agent.mira_compaction = compaction
    except AttributeError:
        return


def _attach_rubric_model_name(agent: Any, model_name: str) -> None:
    """Attach the effective grader identity for progress and durable results."""
    try:
        agent.mira_rubric_model_name = model_name
    except AttributeError:
        return


def _attach_execution_context(
    agent: Any,
    tools: Any,
    subagent_names: tuple[str, ...],
    workspace: Path,
) -> None:
    """Attach a factory for fresh capability-bearing graph contexts."""
    try:
        agent.mira_context_factory = lambda: create_mira_context(tools, subagent_names, workspace)
    except AttributeError:
        return


def _attach_workflow_agents(agent: Any, registry: WorkflowAgentRegistry) -> None:
    """Attach effective definitions used by the application workflow facade."""
    try:
        agent.mira_workflow_agents = registry
    except AttributeError:
        return


def _attach_planning_context(agent: Any, service: SuccessCriteriaService) -> None:
    """Attach the per-agent dependencies passed to formal planning tools."""
    try:
        base_factory = agent.mira_context_factory

        def planning_context() -> PlanningToolContext:
            base = base_factory()
            return PlanningToolContext(
                success_criteria=service,
                tools=base.tools,
                agents=base.agents,
                workspace=base.workspace,
            )

        agent.mira_context_factory = planning_context
        agent.mira_planning_context = planning_context()
    except AttributeError:
        return
