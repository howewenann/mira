"""Shared immutable MCP and prompt registry records."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import BaseMessage

if TYPE_CHECKING:
    from agent.mcp.skills import MCPSkill

MCPStatus = Literal[
    "Available",
    "Partially available",
    "Approval required",
    "Failed",
    "Disabled",
    "Starting",
    "Restarting",
    "Stopping",
]


@dataclass(frozen=True, slots=True)
class MCPResource:
    token: str
    server: str
    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = ""

    def attachment(self) -> dict[str, str]:
        return {
            "kind": "mcp_resource",
            "token": self.token,
            "server": self.server,
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mime_type": self.mime_type,
        }


@dataclass(frozen=True, slots=True)
class PromptArgument:
    name: str
    required: bool = True


PromptResolver = Callable[[dict[str, str]], Awaitable[list[BaseMessage]]]


@dataclass(frozen=True, slots=True)
class PromptSpec:
    command: str
    description: str
    arguments: tuple[PromptArgument, ...]
    source: Literal["local", "mcp"]
    resolver: PromptResolver
    server: str = ""

    @property
    def usage(self) -> str:
        named = any(not item.required for item in self.arguments)
        placeholders = " ".join(
            (f"{item.name}=<{item.name}>" if named else f"<{item.name}>")
            if item.required else f"[{item.name}=<{item.name}>]"
            for item in self.arguments
        )
        return f"{self.command} {placeholders}".rstrip()


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    display_text: str
    messages: list[BaseMessage]


@dataclass(slots=True)
class MCPServerState:
    name: str
    transport: Literal["stdio", "http"]
    config: dict[str, Any]
    fingerprint: str
    runtime_config: dict[str, Any] = field(default_factory=dict)
    status: MCPStatus = "Disabled"
    error: str = ""
    tools: list[Any] = field(default_factory=list)
    tool_metadata: list[dict[str, str]] = field(default_factory=list)
    prompts: list[PromptSpec] | None = None
    resources: list[MCPResource] | None = None
    skills: list[MCPSkill] | None = None
    prompt_error: str = ""
    resource_error: str = ""
    skill_error: str = ""
    session: Any = None
    startup_started_at: float | None = None
    latest_stderr_line: str = ""
    stderr_tail: str = ""

    @property
    def usable(self) -> bool:
        return self.status in {"Available", "Partially available"}

    @property
    def transient(self) -> bool:
        return self.status in {"Starting", "Restarting", "Stopping"}

    @property
    def connection_config(self) -> dict[str, Any]:
        """Return resolved runtime values without changing the safe source config."""
        return self.runtime_config or self.config
