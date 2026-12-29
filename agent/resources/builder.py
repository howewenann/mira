"""Top-level assembly for default and project resources."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend

from agent.resources.memories import load_memories
from agent.resources.paths import DEFAULT_ROUTE, DEFAULTS_ROOT
from agent.resources.project_setup import ensure_project_examples
from agent.resources.skills import load_skills
from agent.subagents.discovery import SubagentDiscovery, discover_subagents, effective_subagent_specs
from agent.tools.discovery import load_tools, tool_name
from agent.tools.failures import ToolLoadFailure, tool_failure_issues
from agent.tools.skill_validation import VALIDATE_SKILL_METADATA, VALIDATE_SKILL_TOOL, build_validate_skill_tool
from core.diagnostics.issues import Issue
from config.settings import EXECUTE_TOOL, execute_env_settings, tool_enabled

DEFAULT_EXECUTE_ENV_KEYS = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "SYSTEMDRIVE",
    "PROGRAMDATA",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "TEMP",
    "TMP",
)
EXECUTE_ENV_KEYS = (*DEFAULT_EXECUTE_ENV_KEYS, "MIRA_PYTHON")


@dataclass(frozen=True)
class ResourceBundle:
    """Everything DeepAgents needs, plus metadata for REPL inspection."""

    backend: Any
    project_backend: Any
    skills: list[str]
    memory: list[str]
    subagents: list[Any]
    tools: list[Any]
    metadata: dict[str, list[dict[str, str]]]
    tool_failures: list[ToolLoadFailure]
    subagent_discovery: SubagentDiscovery
    issues: list[Issue]


@dataclass(frozen=True)
class ResourceBackends:
    """Project files are writable; bundled defaults are mounted read-only."""

    project: Any
    combined: Any


def build_resources(
    workspace: Path,
    *,
    create_examples: bool = True,
    settings: dict[str, Any] | None = None,
    enable_execute: bool | None = None,
    config: dict[str, Any] | None = None,
    subagent_discovery: SubagentDiscovery | None = None,
    mcp_manager: Any | None = None,
) -> ResourceBundle:
    """Build the resources passed into create_deep_agent()."""
    workspace = Path(workspace).expanduser().resolve()
    if create_examples:
        ensure_project_examples(workspace)

    backends = build_backends(workspace, settings=settings, enable_execute=enable_execute)

    memories = load_memories(workspace)
    skill_sources, skills, skill_tool_names = load_skills(backends.combined)
    if mcp_manager is not None:
        from agent.mcp.skills import MCP_SKILLS_ROUTE, MCPSkillsBackend
        from core.diagnostics.logging import get_diagnostics_logger

        reserved_names = {item["name"] for item in skills}
        for state in mcp_manager.servers.values():
            for skill in state.skills or ():
                if skill.name in reserved_names:
                    get_diagnostics_logger().warning("MCP skill %s collides with a local skill; skipped", skill.name)
        backends = ResourceBackends(
            backends.project,
            CompositeBackend(
                default=backends.project,
                routes={**backends.combined.routes, MCP_SKILLS_ROUTE: MCPSkillsBackend(mcp_manager, reserved_names)},
                artifacts_root="/.mira",
            ),
        )
        skill_sources, skills, skill_tool_names = load_skills(backends.combined, (MCP_SKILLS_ROUTE + "skills",))
        for item in skills:
            if item["source"] == "mcp":
                item["server"] = next(
                    state.name for state in mcp_manager.servers.values()
                    if any(skill.name == item["name"] for skill in state.skills or ())
                )
    discovery = subagent_discovery or discover_subagents(workspace)
    subagents = effective_subagent_specs(discovery, config) if config is not None else []
    subagent_info = [item.display_item() for item in discovery.items]
    tools, tool_info, tool_failures = load_tools(workspace, backends.project, settings)
    tools = [
        build_validate_skill_tool(backends.combined),
        *(tool for tool in tools if tool_name(tool) != VALIDATE_SKILL_TOOL),
    ]
    tool_info = [item for item in tool_info if item["name"] != VALIDATE_SKILL_TOOL]
    # Never inherit a project's implementation or metadata for this trusted tool.
    tool_info.insert(0, dict(VALIDATE_SKILL_METADATA))
    active_tools = enabled_tools(tools, tool_info, settings)
    for tool in active_tools:
        info = next((item for item in tool_info if item["name"] == tool_name(tool)), None)
        if (
            info is not None
            and info["source"] == "project"
            and tool_name(tool) in skill_tool_names
            and hasattr(tool, "extras")
        ):
            tool.extras = {**(tool.extras or {}), "defer_loading": True}

    return ResourceBundle(
        backend=backends.combined,
        project_backend=backends.project,
        skills=skill_sources,
        memory=[item["path"] for item in memories],
        subagents=subagents,
        tools=active_tools,
        metadata={
            "memories": memories,
            "skills": skills,
            "subagents": subagent_info,
            "tools": tool_info,
        },
        tool_failures=tool_failures,
        subagent_discovery=discovery,
        issues=[*discovery.issues, *tool_failure_issues(tool_failures)],
    )


def configure_subagents(resources: ResourceBundle, config: dict[str, Any]) -> ResourceBundle:
    """Project enabled subagent copies onto an already discovered bundle."""
    return replace(
        resources,
        subagents=effective_subagent_specs(resources.subagent_discovery, config),
    )


def enabled_tools(
    tools: list[Any],
    metadata: list[dict[str, str]],
    settings: dict[str, Any] | None,
) -> list[Any]:
    """Return tools that should be exposed to the agent."""
    metadata_by_name = {item["name"]: item for item in metadata}
    active = []
    for tool in tools:
        name = tool_name(tool)
        info = metadata_by_name.get(name, {})
        if (info.get("source") == "project" or info.get("group")) and not tool_enabled(settings, name):
            continue
        active.append(tool)
    return active


def build_backends(
    workspace: Path,
    *,
    settings: dict[str, Any] | None = None,
    enable_execute: bool | None = None,
) -> ResourceBackends:
    execute_enabled = tool_enabled(settings, EXECUTE_TOOL) if enable_execute is None else bool(enable_execute)
    project_backend = (
        ProjectShellBackend(
            root_dir=workspace,
            virtual_mode=True,
            inherit_env=False,
            env=execute_env(settings=settings, workspace=workspace),
            execute_env_settings=execute_env_settings(settings),
            workspace=workspace,
        )
        if execute_enabled
        else ProjectFilesystemBackend(root_dir=workspace, virtual_mode=True)
    )
    defaults_backend = FilesystemBackend(root_dir=DEFAULTS_ROOT, virtual_mode=True)
    combined_backend = CompositeBackend(
        default=project_backend,
        routes={f"{DEFAULT_ROUTE}/": defaults_backend},
        artifacts_root="/.mira",
    )

    return ResourceBackends(project=project_backend, combined=combined_backend)


def execute_env(
    *,
    settings: dict[str, Any] | None = None,
    workspace: Path | None = None,
) -> dict[str, str]:
    """Return the small host environment exposed to execute commands."""
    env_settings = execute_env_settings(settings)
    names = [*DEFAULT_EXECUTE_ENV_KEYS, *env_settings.get("allow", [])]
    # Conda needs the active prefix and stack depth to replace its entries in PATH.
    if conda_command_prefix(settings) and os.environ.get("CONDA_PREFIX") and os.environ.get("CONDA_SHLVL"):
        names.extend(("CONDA_PREFIX", "CONDA_SHLVL"))
    env = {key: os.environ[key] for key in names if os.environ.get(key)}
    env["MIRA_PYTHON"] = sys.executable
    if env_settings.get("mode") == "venv":
        apply_venv_env(env, env_settings, workspace)
    return env


class ProjectFilesystemBackend(FilesystemBackend):
    """Retry only the native path check for a transient Windows namespace mismatch."""

    def _resolve_path(self, key: str) -> Path:
        try:
            return super()._resolve_path(key)
        except ValueError as exc:
            if (os.name != "nt" or not self.virtual_mode
                    or not str(exc).startswith("Path:\\\\?\\")
                    or not str(exc).endswith(f" outside root directory: {self.cwd}")):
                raise
            # Re-resolve the transient extended path before file I/O. Leave both
            # containment and symlink checks to the native backend.
            return super()._resolve_path(key)


class ProjectShellBackend(LocalShellBackend, ProjectFilesystemBackend):
    """Local shell backend with project execute environment selection."""

    def __init__(
        self,
        *args: Any,
        execute_env_settings: dict[str, Any] | None = None,
        workspace: Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._execute_env_settings = execute_env_settings or {}
        self._workspace = Path(workspace or ".").expanduser().resolve()

    def execute(self, command: str, *, timeout: int | None = None) -> Any:
        """Execute a command through the configured project environment."""
        return super().execute(wrap_execute_command(command, self._execute_env_settings), timeout=timeout)


def wrap_execute_command(command: str, settings: dict[str, Any] | None) -> str:
    """Return a shell command wrapped for the configured execute environment."""
    prefix = conda_command_prefix({"hitl": {"execute_env": settings or {}}})
    if prefix:
        wrapped_prefix = " ".join(shell_arg(part) for part in prefix)
        return f"{wrapped_prefix} {shell_command(command)}"
    return command


def apply_venv_env(env: dict[str, str], settings: dict[str, Any], workspace: Path | None) -> None:
    """Apply venv PATH and VIRTUAL_ENV entries to an execute environment."""
    raw_path = str(settings.get("path") or "").strip()
    if not raw_path:
        return
    workspace = Path(workspace or ".").expanduser().resolve()
    venv_root, bin_dir = resolve_venv_paths(workspace, raw_path)
    if not bin_dir:
        return

    env["VIRTUAL_ENV"] = str(venv_root)
    current_path = env.get("PATH", "")
    separator = os.pathsep
    env["PATH"] = str(bin_dir) if not current_path else f"{bin_dir}{separator}{current_path}"


def resolve_venv_paths(workspace: Path, value: str) -> tuple[Path, Path | None]:
    """Return the venv root and executable directory for a path or python executable."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = workspace / path
    path = path.resolve()

    lowered = path.name.lower()
    if lowered in {"python", "python.exe"} and path.parent.name.lower() in {"scripts", "bin"}:
        return path.parent.parent, path.parent

    scripts = path / ("Scripts" if os.name == "nt" else "bin")
    return path, scripts


def project_python_command(settings: dict[str, Any] | None, workspace: Path) -> list[str]:
    """Return an argument-list prefix for Python in the configured execute environment."""
    selected = execute_env_settings(settings)
    prefix = conda_command_prefix(settings)
    if prefix:
        return [*prefix[:2], "--no-capture-output", *prefix[2:], "python"]
    mode = selected.get("mode")
    if mode == "venv" and selected.get("path"):
        root, bin_dir = resolve_venv_paths(workspace, str(selected["path"]))
        if bin_dir is not None:
            return [str(bin_dir / ("python.exe" if os.name == "nt" else "python"))]
        return [str(root)]
    return [sys.executable]


def conda_command_prefix(settings: dict[str, Any] | None) -> list[str]:
    """Return the shared Conda argument prefix for execute and project tools."""
    selected = execute_env_settings(settings)
    mode = selected.get("mode")
    if mode == "conda_name" and selected.get("name"):
        return ["conda", "run", "-n", str(selected["name"])]
    if mode == "conda_prefix" and selected.get("prefix"):
        return ["conda", "run", "-p", str(selected["prefix"])]
    return []


def project_environment_label(settings: dict[str, Any] | None, workspace: Path) -> str:
    """Return a concise display label for the configured execute environment."""
    selected = execute_env_settings(settings)
    mode = selected.get("mode")
    if mode == "conda_name":
        return str(selected.get("name") or "Conda (name not configured)")
    if mode == "conda_prefix":
        return str(selected.get("prefix") or "Conda (path not configured)")
    if mode == "venv":
        return str(selected.get("path") or "Venv (path not configured)")
    return "System"


def shell_arg(value: str) -> str:
    """Quote one argument for the current platform shell."""
    if os.name == "nt":
        return subprocess.list2cmdline([value])
    import shlex

    return shlex.quote(value)


def shell_command(command: str) -> str:
    """Return a shell invocation that keeps compound commands inside wrappers."""
    if os.name == "nt":
        return f"cmd /d /s /c {shell_arg(command)}"
    return f"sh -lc {shell_arg(command)}"
