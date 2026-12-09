"""Native interrupt decisions shared by Main and teammate prompt panels."""

from __future__ import annotations

import json
from typing import Any

from ui.shared.interrupts import (
    ASK_USER_OPEN_OPTION,
    action_choices,
    action_preview,
    action_requests,
    action_title,
    ask_user_options,
    ask_user_question,
    ask_user_request,
    mcp_elicitation_preview,
    mcp_elicitation_request,
)


class PromptInteractions:
    """Collect native responses using the presentation surface of the caller."""

    async def _ask_approvals(self, interrupts: list[Any]) -> list[dict[str, Any]]:
        """Resolve one serialized group of tool approvals."""
        self.waiting_finished()
        decisions: list[dict[str, Any]] = []
        for interrupt in interrupts:
            for index, action in enumerate(action_requests(interrupt)):
                while True:
                    answer = await self._prompt_choice(
                        action_title(action),
                        action_preview(action),
                        action_choices(interrupt, action, index),
                        allow_steering=True,
                    )
                    if answer is None:
                        continue
                    if answer == "e":
                        decision = await self.edit_decision(action)
                        if decision is None:
                            continue
                        decisions.append(decision)
                    elif answer == "r":
                        decisions.append({"type": "reject_once"})
                    elif answer == "l":
                        decisions.append({"type": "allow_always"})
                    else:
                        decisions.append({"type": "allow_once"})
                    break
        return decisions

    async def _ask_user(self, interrupt: Any) -> str:
        """Resolve one serialized ask_user interaction."""
        self.waiting_finished()
        request = ask_user_request(interrupt)
        question = ask_user_question(request)
        options = ask_user_options(request)
        choices = [(str(index), f"{index} {option}") for index, option in enumerate(options, start=1)]
        while True:
            answer = await self._prompt_choice("Question", question, choices, vertical=True)
            if answer is None:
                continue
            selected = (
                options[int(answer) - 1]
                if answer.isdigit() and 0 < int(answer) <= len(options)
                else None
            )
            if selected is None:
                continue
            if selected != ASK_USER_OPEN_OPTION:
                return selected
            response = await self._prompt_text("Question", ASK_USER_OPEN_OPTION)
            if response is None:
                continue
            result = response.strip()
            if result:
                return result

    async def _answer_mcp_elicitation(self, interrupt: Any) -> dict[str, Any]:
        """Resolve one serialized MCP elicitation interaction."""
        self.waiting_finished()
        payload = mcp_elicitation_request(interrupt)
        responses: dict[str, dict[str, Any]] = {}
        for request in payload.get("requests", []):
            if not isinstance(request, dict):
                continue
            while True:
                if request.get("mode") == "form":
                    schema = request.get("requested_schema")
                    response = await self._prompt_mcp_form(
                        str(request.get("message") or "MCP input required"),
                        schema if isinstance(schema, dict) else {},
                    )
                    if response is None:
                        continue
                    responses[str(request.get("key") or "")] = response
                    break
                action = await self._prompt_choice(
                    "MCP Input",
                    "\n\n".join(
                        part
                        for part in (
                            str(request.get("message") or "MCP input required"),
                            mcp_elicitation_preview(request),
                        )
                        if part
                    ),
                    [("a", "Accept"), ("d", "Decline"), ("c", "Cancel tool")],
                    vertical=True,
                )
                if action is None:
                    continue
                response: dict[str, Any] = {
                    "action": {"a": "accept", "d": "decline"}.get(action, "cancel")
                }
                responses[str(request.get("key") or "")] = response
                break
        return {"responses": responses}

    async def edit_decision(self, action: Any) -> dict[str, Any] | None:
        """Prompt for edited JSON args and return a LangGraph decision."""
        if not isinstance(action, dict):
            return {"type": "reject_once"}

        edited_text = await self._prompt_json("Edited Args", json.dumps(action.get("args", {}), indent=2))
        if edited_text is None:
            return None

        try:
            edited_args = json.loads(edited_text)
        except json.JSONDecodeError:
            self.system_message("invalid JSON; rejecting action", kind="warning")
            return {"type": "reject_once"}

        if not isinstance(edited_args, dict):
            self.system_message("edited args must be a JSON object; rejecting action", kind="warning")
            return {"type": "reject_once"}

        return {
            "type": "edit",
            "edited_action": {
                "name": action.get("name", "tool"),
                "args": edited_args,
            },
        }
