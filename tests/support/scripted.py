"""Scripted provider for native MIRA session tests in disposable workspaces."""

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.config import get_config

from config.metadata import ModelMetadata
from config.settings import normalize_settings
from mira import MiraApplication
from tests.test_checkpoint import BindableFakeMessagesListChatModel


def answer(text: str = "", *calls: dict) -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))


async def state(session):
    return (await session.agent.aget_state({"configurable": {"thread_id": session.id}})).values


class ScriptedModel(BindableFakeMessagesListChatModel):
    script: Any
    tool_names: dict[str, set[str]] = {}

    def bind_tools(self, tools, **kwargs):
        return self.bind(script_tools={tool.name for tool in tools if hasattr(tool, "name")})

    async def _agenerate(self, messages, *args, **kwargs):
        if names := kwargs.get("script_tools"):
            thread_id = get_config()["configurable"]["thread_id"]
            self.tool_names[thread_id] = names
        reply = await self.script(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])


class Frontend:
    def __init__(self) -> None:
        self.events = []

    def emit(self, event) -> None:
        self.events.append(event)

    async def request(self, request):
        raise AssertionError(f"Unexpected frontend request: {request!r}")


def inputs(messages):
    return [message.text for message in messages if isinstance(message, HumanMessage)]


def results(messages):
    return {message.tool_call_id: message for message in messages if isinstance(message, ToolMessage)}


async def start_scripted(self, script):
    directory = self.enterContext(tempfile.TemporaryDirectory())
    workspace = Path(directory)
    frontend = Frontend()
    settings = normalize_settings({
        "models": {"main": "scripted"},
        "system": {"dynamic_subagents": {"enabled": True}},
        "hitl": {"tools": {name: {"always_allow": True} for name in ("task", "eval")}},
    })
    config = {"session_dir": str(workspace / "sessions"), "settings": settings, "settings_valid": True}
    model = ScriptedModel(responses=[], script=script)
    self.model = model
    self.enterContext(patch("agent.llm.active_model_issues", return_value=[]))
    self.enterContext(patch("agent.llm.get_llm", return_value=model))
    self.enterContext(patch("agent.factory.get_llm", return_value=model))
    self.enterContext(patch("agent.llm.get_model_name", return_value="scripted"))
    self.enterContext(patch("config.metadata.infer_model_metadata", new=AsyncMock(return_value=ModelMetadata(32768, "test"))))
    self.enterContext(patch("config.runtime.load_effective_config", return_value=config))
    application = await MiraApplication.start(workspace=workspace, config=config, frontend=frontend)
    self.addAsyncCleanup(application.shutdown)
    return application
