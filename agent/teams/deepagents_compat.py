"""Per-instance client injection for DeepAgents 0.7.44 async subagents."""

from deepagents.middleware.async_subagents import AsyncSubAgent, AsyncSubAgentMiddleware, _build_start_tool
from langchain_core.tools import StructuredTool
from langgraph_sdk.client import LangGraphClient

from agent.teams.registry import TEAM_MEMBER


def bind_native_start(
    middleware: AsyncSubAgentMiddleware, spec: AsyncSubAgent, client: LangGraphClient,
) -> StructuredTool:
    """Bind native polling and launch to the same session-local SDK client.

    DeepAgents has no public client injection parameter. Its middleware owns a
    cache for polling, but its stock tools close over a second cache. Build the
    stock start tool with the middleware's cache so both use the injected client.
    The cache override belongs to this middleware instance.
    """
    cache = middleware._clients

    def get_async(name: str) -> LangGraphClient:
        if name != TEAM_MEMBER:
            raise KeyError(name)
        return client

    cache.get_async = get_async
    description = next(tool.description for tool in middleware.tools if tool.name == "start_async_task")
    return _build_start_tool({TEAM_MEMBER: spec}, cache, description)
