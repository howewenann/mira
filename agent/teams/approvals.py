"""Team-local reservations for native filesystem approvals."""

import os
import posixpath
from collections.abc import Set

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, get_notification_metadata

from agent.teams.messages import is_team_mail


def rejected_write(messages) -> bool:
    """Read only the latest native tool batch, never infer rejection from prose."""
    for message in reversed(messages):
        # Steering can append mail after HITL resumes, before this hook runs.
        if isinstance(message, HumanMessage) and is_team_mail(message.id or ""):
            continue
        if not isinstance(message, ToolMessage):
            break
        if message.name in {"write_file", "edit_file"}:
            notice = get_notification_metadata(message)
            if (notice and notice["source"] == "hitl_interrupt_decision"
                    and notice.get("data", {}).get("decision") == "reject"):
                return True
    return False


def target(action: dict) -> str | None:
    if action.get("name") not in {"write_file", "edit_file"}:
        return None
    path = (action.get("args") or {}).get("file_path")
    if not isinstance(path, str) or not path.strip():
        return None
    path = posixpath.normpath("/" + path.replace("\\", "/").lstrip("/"))
    return os.path.normcase(path)


def unresolved_write(messages, steering_ids: Set[str] = frozenset()) -> str | None:
    """Explain the first blocking write found in the current turn."""
    results = {}
    settled = set()
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            if message.id in steering_ids:
                continue
            break
        if isinstance(message, ToolMessage):
            results[message.tool_call_id] = message.status
        elif isinstance(message, AIMessage):
            batch = set()
            for call in message.tool_calls:
                path = target(call)
                if not path:
                    continue
                if path not in settled and results.get(call["id"]) != "success":
                    operation = f"{call['name']} on {call['args']['file_path']!r}"
                    if call["id"] not in results:
                        return f"{operation} is pending. Wait for its result before completing the task."
                    return (
                        f"{operation} failed. Check the tool result and current file. "
                        "Retry completion this turn only after a successful, authorized correction and verification. "
                        "If no edit is needed or allowed, the task stays open. Report the evidence to Lead "
                        "and end your turn. Do not repeat a declined edit or rewrite unchanged content."
                    )
                batch.add(path)
            settled.update(batch)
    return None


class PendingWrites:
    """Owned by one delivery loop. Never retain file contents or approval decisions."""

    def __init__(self):
        self.owners: dict[str, str] = {}

    def owner(self, action: dict) -> str | None:
        path = target(action)
        return self.owners.get(path) if path else None

    def check(self, owner: str, action: dict, *, reserve: bool = False) -> str | None:
        path = target(action)
        if not path:
            return None
        if self.owners.get(path, owner) != owner:
            return "Another team member has a pending operation on this file. Leave it to them."
        if reserve:
            self.owners[path] = owner
        return None

    def release(self, owner: str) -> None:
        self.owners = {path: actor for path, actor in self.owners.items() if actor != owner}

    def restore(self, owner: str, recovery: dict | None) -> None:
        for interrupt in (recovery or {}).get("interrupts", ()):
            value = getattr(interrupt, "value", interrupt)
            if isinstance(value, dict):
                for action in value.get("action_requests", ()):
                    self.check(owner, action, reserve=True)
