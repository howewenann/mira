"""Role-specific agent construction policy for Agent Teams."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent.teams.middleware import (
    TeamCommunicationMiddleware, TeamMiddleware, WithoutTaskMiddleware,
    WithoutAsyncSubAgentMiddleware, WithoutTeamCommunication, WithoutTeamMiddleware,
)
from config.settings import set_tool_enabled

if TYPE_CHECKING:
    from agent.teams.lifecycle import TeamBinding


def team_config(team: TeamBinding, config: dict) -> dict:
    if team.member is None:
        return config
    settings = set_tool_enabled(config.get("settings") or {}, "task", False)
    return {**config, "settings": set_tool_enabled(settings, "eval", False)}


class TeamConstruction:
    """Apply role and fork policy at the factory's existing composition points."""

    def __init__(self, team: TeamBinding | None, *, planning: bool) -> None:
        self.teammate = team is not None and team.member is not None
        self.local = team.local if team and team.lead and not planning else None
        if team and team.delivery and team.local is None:
            raise ValueError("Native teammate graphs require a local task transport.")
        self.retired = team.retired_threads if team and not planning else frozenset()
        self.communication = None
        if team and team.delivery and not planning:
            self.communication = TeamCommunicationMiddleware(team.delivery, team.member)

    def configure(self, subagents: list[Any], middleware: list) -> list[Any]:
        if self.teammate:
            middleware.append(WithoutTaskMiddleware())
        if self.communication is not None:
            middleware.append(self.communication)
        if self.teammate:
            return subagents

        project = [spec for spec in subagents if isinstance(spec, dict) and "graph_id" in spec]
        if not self.local and not project:
            return subagents
        # A synchronous fork inherits the parent's async middleware by name.
        if self.local or self.retired:
            middleware.append(TeamMiddleware(self.local, project, self.retired,
                                             self.communication.delivery if self.communication else None))
            subagents = [spec for spec in subagents if not isinstance(spec, dict) or "graph_id" not in spec]
            overrides = [WithoutTeamMiddleware()]
            if self.local:
                overrides.append(WithoutTeamCommunication())
        else:
            overrides = [WithoutAsyncSubAgentMiddleware()]
        configured = []
        for spec in subagents:
            if (
                isinstance(spec, dict) and spec.get("mode") == "fork"
                and "runnable" not in spec and "graph_id" not in spec
            ):
                spec = {**spec, "middleware": [*spec.get("middleware", []), *overrides]}
            configured.append(spec)
        return configured

    def context_tools(self, tools: dict) -> dict:
        # Team operations require the original call ID and trusted root ToolNode.
        if self.communication is None:
            return tools
        root_only = {tool.name for tool in self.communication.tools}
        return {name: tool for name, tool in tools.items() if name not in root_only}
