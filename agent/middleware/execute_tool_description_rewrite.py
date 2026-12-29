"""MIRA guidance for the DeepAgents execute tool."""

from __future__ import annotations

import copy
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware

from agent.tools.specs import tool_name as resource_tool_name

MIRA_EXECUTE_TOOL_DESCRIPTION = """Executes a shell command on the host from the project workspace.
This shell is not sandboxed.

Workspace Path Handling
Stay in the workspace and use relative paths. Access /mira-defaults/ through file tools only.
File tools use virtual workspace paths. For /scripts/check.py run python scripts/check.py.
Use write_file and edit_file for changes, read_file for reading, and grep or glob for search.
Use the pytest tool when available for Python tests. Use execute for other builds and commands.
Prefer project-local dependencies. Do not install or modify global packages unless explicitly requested by the user.
Prefer one command per call. Windows cmd.exe uses && for dependent commands and does not
support semicolon chaining. Quote paths containing spaces. The optional timeout is in seconds.
Returns stdout, stderr and exit status. Long output may be truncated."""


class ExecuteToolDescriptionRewriteMiddleware(AgentMiddleware[Any, Any, Any]):
    """Replace the visible execute tool description with MIRA guidance."""

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        return handler(self._rewrite_request(request))

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        return await handler(self._rewrite_request(request))

    def _rewrite_request(self, request: Any) -> Any:
        tools = getattr(request, "tools", None)
        if not isinstance(tools, (list, tuple)):
            return request
        rewritten = [execute_tool_with_mira_description(tool) for tool in tools]
        if all(new is old for new, old in zip(rewritten, tools, strict=True)):
            return request
        return request.override(tools=rewritten)


def execute_tool_with_mira_description(tool: Any) -> Any:
    """Return a copy of the execute tool with MIRA's path guidance."""
    if resource_tool_name(tool) != "execute":
        return tool
    if isinstance(tool, dict):
        if tool.get("description") == MIRA_EXECUTE_TOOL_DESCRIPTION:
            return tool
        return {**tool, "description": MIRA_EXECUTE_TOOL_DESCRIPTION}
    model_copy = getattr(tool, "model_copy", None)
    if callable(model_copy):
        if getattr(tool, "description", None) == MIRA_EXECUTE_TOOL_DESCRIPTION:
            return tool
        return model_copy(update={"description": MIRA_EXECUTE_TOOL_DESCRIPTION})
    try:
        copied = copy.copy(tool)
        setattr(copied, "description", MIRA_EXECUTE_TOOL_DESCRIPTION)
        return copied
    except Exception:
        return tool


__all__ = [
    "ExecuteToolDescriptionRewriteMiddleware",
    "MIRA_EXECUTE_TOOL_DESCRIPTION",
    "execute_tool_with_mira_description",
]
