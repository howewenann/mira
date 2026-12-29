"""Known request and response representation compatibility repairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse
from langchain_anyllm import ChatAnyLLM
from langchain_core.messages import AIMessage, ToolMessage, convert_to_openai_image_block


# DeepAgents appends this profile for matching Codex model IDs.
# Keep its operational guidance while removing the role and communication style.
_CODEX_PROFILE_PREFIX = "## Codex-Specific Behavior\n\n- "
_CODEX_PROFILE_ROLE = "You are an autonomous senior engineer. "
_CODEX_PROFILE_STYLE = "\n- Do not communicate an upfront plan or status preamble before acting. Just act.\n"
_CODEX_PROFILE_NEXT_SECTION = "\n## Parallel Tool Use\n"


def _neutralize_codex_profile(text: str) -> str:
    before, heading, profile = text.partition(_CODEX_PROFILE_PREFIX)
    if not heading or "<agent_memory>" in before or not profile.startswith(_CODEX_PROFILE_ROLE):
        return text
    behavior, next_section, remainder = profile.partition(_CODEX_PROFILE_NEXT_SECTION)
    if not next_section:
        return text
    behavior = behavior.removeprefix(_CODEX_PROFILE_ROLE).replace(_CODEX_PROFILE_STYLE, "\n", 1)
    return before + heading + behavior + next_section + remainder


class ModelCompatibilityMiddleware(AgentMiddleware[Any, Any, Any]):
    """Apply narrow provider and dependency compatibility at the model boundary."""

    MODEL_PROVIDER = "anyllm"
    FILE_PATH_TOOLS = {"read_file", "write_file", "edit_file"}

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).expanduser().resolve()

    def wrap_model_call(self, request: ModelRequest[Any], handler: Any) -> ModelResponse[Any]:
        response = handler(self._normalize_request(request))
        self._normalize_response(response)
        return response

    async def awrap_model_call(self, request: ModelRequest[Any], handler: Any) -> ModelResponse[Any]:
        response = await handler(self._normalize_request(request))
        self._normalize_response(response)
        return response

    def _normalize_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        system_message = request.system_message
        if system_message is not None:
            content = system_message.content
            normalized = _neutralize_codex_profile(content) if isinstance(content, str) else [
                {**block, "text": _neutralize_codex_profile(block["text"])}
                if isinstance(block, dict) and isinstance(block.get("text"), str)
                else block
                for block in content
            ]
            if normalized != content:
                request = request.override(system_message=system_message.model_copy(update={"content": normalized}))

        changed = False
        normalized_messages = []
        profile = getattr(request.model, "profile", None) or {}
        for message in request.messages:
            if (isinstance(message, AIMessage) and message.invalid_tool_calls
                    and isinstance(request.model, ChatAnyLLM)):
                # AnyLLM otherwise sends raw streamed fragments as separate calls.
                # Include mixed batches so DeepAgents' error results stay paired.
                calls = [
                    {"id": call["id"], "name": call["name"] or "unknown", "args": {}, "type": "tool_call"}
                    for call in message.invalid_tool_calls if call["id"]
                ]
                content = message.content
                if isinstance(content, list):
                    content = [block for block in content if not (
                        isinstance(block, dict) and block.get("type") == "invalid_tool_call"
                    )] or ""
                extra = dict(message.additional_kwargs)
                extra.pop("tool_calls", None)
                message = message.model_copy(update={
                    "content": content, "additional_kwargs": extra,
                    "tool_calls": [*message.tool_calls, *calls], "invalid_tool_calls": [],
                })
                changed = True
            image_supported = profile.get("image_inputs") is not False and (
                not isinstance(message, ToolMessage) or profile.get("image_tool_message") is not False
            )
            normalized_content, content_changed = self._normalize_image_blocks(message.content, image_supported)
            normalized_messages.append(
                message.model_copy(update={"content": normalized_content})
                if content_changed
                else message
            )
            changed = changed or content_changed
        return request.override(messages=normalized_messages) if changed else request

    def _normalize_image_blocks(self, content: Any, image_supported: bool) -> tuple[Any, bool]:
        if not isinstance(content, list) or not image_supported:
            return content, False
        changed = False
        normalized_blocks = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image":
                normalized_blocks.append(convert_to_openai_image_block(block))
                changed = True
            else:
                normalized_blocks.append(block)
        return normalized_blocks, changed

    def _normalize_response(self, response: ModelResponse[Any]) -> None:
        for message in response.result:
            if not isinstance(message, AIMessage):
                continue
            self._normalize_metadata(message)
            self._normalize_file_tool_calls(message)

    def _normalize_metadata(self, message: AIMessage) -> None:
        message.response_metadata.setdefault("model_provider", self.MODEL_PROVIDER)

    def _normalize_file_tool_calls(self, message: AIMessage) -> None:
        if not message.tool_calls:
            return
        changed = False
        normalized_calls = []
        for call in message.tool_calls:
            normalized, call_changed = self._normalize_tool_call(call)
            normalized_calls.append(normalized)
            changed = changed or call_changed
        normalized_content, content_changed = self._normalize_content_blocks(message.content)
        changed = changed or content_changed
        if not changed:
            return
        message.tool_calls = normalized_calls
        if content_changed:
            message.content = normalized_content

    def _normalize_tool_call(self, call: Any) -> tuple[Any, bool]:
        if not isinstance(call, dict) or call.get("name") not in self.FILE_PATH_TOOLS:
            return call, False
        args = call.get("args")
        if not isinstance(args, dict):
            return call, False
        normalized_args = dict(args)
        changed = False
        if "file_path" not in normalized_args and "path" in normalized_args:
            normalized_args["file_path"] = normalized_args.pop("path")
            changed = True
        file_path = normalized_args.get("file_path")
        if isinstance(file_path, str):
            normalized_path = self._normalize_workspace_path(file_path)
            if normalized_path != file_path:
                normalized_args["file_path"] = normalized_path
                changed = True
        if not changed:
            return call, False
        return {**call, "args": normalized_args}, True

    def _normalize_content_blocks(self, content: Any) -> tuple[Any, bool]:
        if not isinstance(content, list):
            return content, False
        changed = False
        normalized_blocks = []
        for block in content:
            normalized, block_changed = self._normalize_tool_call(block)
            normalized_blocks.append(normalized)
            changed = changed or block_changed
        return normalized_blocks, changed

    def _normalize_workspace_path(self, value: str) -> str:
        if value.startswith("/"):
            return value
        try:
            path = Path(value).expanduser()
        except (OSError, RuntimeError):
            return value
        if not path.is_absolute():
            return value
        try:
            relative = path.resolve().relative_to(self.workspace)
        except (OSError, RuntimeError, ValueError):
            return value
        return f"/{relative.as_posix()}"


__all__ = ["ModelCompatibilityMiddleware"]
