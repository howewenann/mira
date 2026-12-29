"""Durable session transcript helpers."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from session.dashboard import normalize_dashboard
from session.goals import goal_artifact_text, normalize_current_goal
from session.plans import normalize_current_plan, plan_artifact_text
from session.subagent_runs import normalize_runs
from session.workflows import normalize_workflow_event
from core.execution.streams.corrections import correction_context_text, normalize_correction_event

UNTITLED_SESSION = "Untitled session"
TITLE_MAX_CHARS = 48
TITLE_MESSAGE_LIMIT = 3
RESUME_MESSAGE_LIMIT = 20
RESUME_GOAL_LIMIT = 3
RESUME_WORKFLOW_LIMIT = 10
TERMINAL_WORKFLOW_STATUSES = {"DONE", "ERROR", "CANCELLED", "INTERRUPTED"}

SUMMARY_RE = re.compile(r"<summary>\s*(.*?)\s*</summary>", re.DOTALL | re.IGNORECASE)
SESSION_FIELDS = {
    "id",
    "title",
    "workspace",
    "created_at",
    "updated_at",
    "turns",
    "dashboard",
    "current_plan",
    "current_goal",
    "events",
}


def normalize_session(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("session does not match the current schema")
    if not SESSION_FIELDS.issubset(record):
        raise ValueError("session does not match the current schema")
    raw_plan = record["current_plan"]
    raw_goal = record["current_goal"]
    plan = normalize_current_plan(raw_plan)
    goal = normalize_current_goal(raw_goal)
    if raw_plan is not None and plan is None:
        raise ValueError("current_plan does not match the current schema")
    if raw_goal is not None and goal is None:
        raise ValueError("current_goal does not match the current schema")
    if plan is not None and goal is not None:
        raise ValueError("session cannot contain both current_plan and current_goal")
    return {
        "id": str(record.get("id", "")),
        "title": safe_title(record.get("title")),
        "custom_title": custom_session_title(record.get("custom_title")),
        "pinned": record.get("pinned") is True,
        "workspace": str(record.get("workspace", "")),
        "created_at": str(record.get("created_at", now_iso())),
        "updated_at": str(record.get("updated_at", record.get("created_at", now_iso()))),
        "turns": int(record.get("turns") or 0),
        "dashboard": normalize_dashboard(record.get("dashboard")),
        "current_plan": plan,
        "current_goal": goal,
        "events": normalize_events(record.get("events")),
        "runs": normalize_runs(record.get("runs")),
    }


def normalize_events(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []

    events = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            continue

        event_type = str(item.get("type") or "")
        event = {
            "id": int(item.get("id") or index),
            "type": event_type,
            "created_at": str(item.get("created_at") or now_iso()),
        }
        mode = str(item.get("mode") or "")
        if mode:
            event["mode"] = mode
        # Missing historical provenance stays missing; never infer turn boundaries.
        for key in ("turn_id", "message_id"):
            if item.get(key):
                event[key] = str(item[key])
        if isinstance(item.get("namespace"), (list, tuple)) and item["namespace"]:
            event["namespace"] = [str(part) for part in item["namespace"]]
        if isinstance(item.get("metadata"), dict) and item["metadata"]:
            event["metadata"] = item["metadata"]
        origin = item.get("origin_event_id")
        if isinstance(origin, int) and not isinstance(origin, bool) and origin > 0:
            event["origin_event_id"] = origin

        if event_type in {"user", "steering", "steering_notice", "assistant", "reasoning", "info", "system_error", "interrupted"}:
            text = str(item.get("text") or "")
            if not text.strip():
                continue
            event["text"] = text if event_type in {"steering", "steering_notice"} else text.strip()
            if event_type == "assistant" and item.get("team_coordination") is True:
                event["team_coordination"] = True
            if event_type == "user":
                attachments = normalize_mcp_attachments(item.get("attachments"))
                if attachments:
                    event["attachments"] = attachments
            elif event_type in {"steering", "steering_notice"}:
                status = item.get("status")
                event["status"] = (
                    status if status in ("pending", "incorporated", "undelivered", "cancelled", "unconfirmed")
                    else "unconfirmed"
                )
        elif event_type == "team_message" and event.get("message_id"):
            pass
        elif event_type == "steering_boundary":
            event["message_ids"] = [str(key) for key in item.get("message_ids") or ()]
        elif event_type == "plan":
            plan = normalize_current_plan(item.get("plan"))
            if plan is None:
                continue
            event["plan"] = plan
            status = compact_line(item.get("status") or "proposed")
            event["status"] = status or "proposed"
        elif event_type == "goal":
            goal = normalize_current_goal(item.get("goal"))
            if goal is None:
                continue
            event["goal"] = goal
            status = compact_line(item.get("status") or "proposed")
            event["status"] = status or "proposed"
        elif event_type == "rubric":
            evaluation = item.get("evaluation")
            if not isinstance(evaluation, dict):
                continue
            event["evaluation"] = evaluation
            event["max_iterations"] = bounded_positive_int(item.get("max_iterations"), default=1, maximum=20)
        elif event_type == "correction":
            event.update(normalize_correction_event(item))
        elif event_type == "tool_call":
            event["name"] = compact_line(item.get("name") or "tool")
            event["args"] = item.get("args", {})
            status = compact_line(item.get("status"))
            if status in {"cancelled", "interrupted"}:
                event["status"] = status
                duration_ms = item.get("duration_ms")
                if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
                    event["duration_ms"] = max(0, round(duration_ms))
            call_id = compact_line(item.get("call_id"))
            if call_id:
                event["call_id"] = call_id
        elif event_type == "tool_result":
            output = str(item.get("output") or "").strip()
            duration_ms = item.get("duration_ms")
            has_duration = isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool)
            if not output and not has_duration:
                continue
            event["name"] = compact_line(item.get("name") or "tool")
            event["output"] = output
            if has_duration:
                event["duration_ms"] = max(0, round(duration_ms))
            if compact_line(item.get("status")) == "error":
                event["status"] = "error"
            call_id = compact_line(item.get("call_id"))
            if call_id:
                event["call_id"] = call_id
        elif event_type == "delegation":
            calls = item.get("calls")
            if not isinstance(calls, list) or not calls:
                continue
            event["calls"] = calls
        elif event_type == "subagent":
            event["name"] = compact_line(item.get("name") or "subagent")
            event["status"] = compact_line(item.get("status") or "RUNNING")
            event["task_input"] = str(item.get("task_input") or "")
            event["output"] = str(item.get("output") or "")
            origin = compact_line(item.get("origin"))
            if origin:
                event["origin"] = origin
        elif event_type == "compaction":
            summary = compact_text(item.get("summary"))
            file_path = compact_line(item.get("file_path"))
            cutoff_index = int(item.get("cutoff_index") or 0)
            if not summary and not file_path and cutoff_index <= 0:
                continue
            event["cutoff_index"] = cutoff_index
            event["file_path"] = file_path
            event["summary"] = summary
        elif event_type == "workflow":
            workflow = normalize_workflow_event(item)
            if workflow is None:
                continue
            event.update(workflow)
        else:
            continue

        events.append(event)
    return events


def normalize_messages(value: Any) -> list[dict[str, Any]]:
    messages = []
    for item in normalize_events(value):
        if item["type"] in {"user", "assistant"}:
            message = {
                "id": item["id"],
                "role": item["type"],
                "mode": str(item.get("mode") or "action"),
                "created_at": item["created_at"],
                "content": item["text"],
            }
            if item.get("attachments"):
                message["attachments"] = item["attachments"]
            messages.append(message)
            continue
        if item["type"] == "correction":
            messages.append({
                "id": item["id"],
                "role": "correction",
                "mode": str(item.get("mode") or "planning"),
                "created_at": item["created_at"],
                "content": correction_context_text(item),
            })
            continue
        if item["type"] == "subagent" and item.get("status") in {"DONE", "CANCELLED"}:
            output = str(item.get("output") or "").strip()
            if not output:
                continue
            messages.append({
                "id": item["id"],
                "role": "subagent",
                "mode": str(item.get("mode") or "action"),
                "created_at": item["created_at"],
                "content": subagent_message_text(item, output),
            })
    return messages


def normalize_mcp_attachments(value: Any) -> list[dict[str, str]]:
    """Keep only exact structured MCP attachment identity fields."""
    if not isinstance(value, list):
        return []
    attachments: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict) or item.get("kind") != "mcp_resource":
            continue
        server = str(item.get("server") or "")
        uri = str(item.get("uri") or "")
        if not server or not uri or (server, uri) in seen:
            continue
        seen.add((server, uri))
        attachments.append(
            {
                "kind": "mcp_resource",
                "token": str(item.get("token") or ""),
                "server": server,
                "uri": uri,
                "name": str(item.get("name") or ""),
                "description": str(item.get("description") or ""),
                "mime_type": str(item.get("mime_type") or ""),
            }
        )
    return attachments


def session_mcp_attachments(record: dict[str, Any]) -> list[dict[str, str]]:
    """Project persisted attachment metadata into the next agent message."""
    values: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for event in normalize_events(record.get("events")):
        for item in event.get("attachments", []):
            key = (item["server"], item["uri"])
            if key not in seen:
                seen.add(key)
                values.append(item)
    return values


def subagent_message_text(event: dict[str, Any], output: str) -> str:
    """Return resume-context text for a terminal subagent."""
    name = compact_line(event.get("name") or "subagent")
    task_input = compact_text(event.get("task_input"))
    status = compact_line(event.get("status") or "DONE")
    verb = "was cancelled" if status == "CANCELLED" else "completed"
    parts = [f"{name} {verb}."]
    if task_input:
        parts.append(f"Request:\n{task_input}")
    parts.append(f"Output:\n{output}")
    return "\n".join(parts)


def normalize_compactions(value: Any) -> list[dict[str, Any]]:
    compactions = []
    for item in normalize_events(value):
        if item["type"] != "compaction":
            continue
        compactions.append(
            {
                "cutoff_index": item["cutoff_index"],
                "file_path": item["file_path"],
                "summary": item["summary"],
                "created_at": item["created_at"],
            }
        )
    return compactions


def normalize_goals(value: Any) -> list[dict[str, Any]]:
    """Return exact dedicated Goal events."""
    goals = []
    for item in normalize_events(value):
        if item["type"] != "goal":
            continue
        goal = normalize_current_goal(item.get("goal"))
        if goal is not None:
            goals.append({**goal, "event_status": compact_line(item.get("status")), "created_at": item["created_at"]})
    return goals


def bounded_positive_int(value: Any, *, default: int, maximum: int) -> int:
    """Return persisted bounded integer data without trusting session JSON."""
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if 1 <= parsed <= maximum else default


def append_event(record: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    events = record.setdefault("events", [])
    next_id = max((int(item.get("id", 0)) for item in events if isinstance(item, dict)), default=0) + 1
    stored = {"id": next_id, "created_at": now_iso(), **event}
    events.append(stored)
    return stored


def update_event_text(record: dict[str, Any], event_id: int, text: str) -> None:
    for event in record.get("events", []):
        if isinstance(event, dict) and int(event.get("id") or 0) == event_id:
            event["text"] = text
            return


def user_prompts(record: dict[str, Any]) -> list[str]:
    """History previews only. Team references must never become graph messages."""
    prompts = []
    for event in record.get("events", ()):
        if event.get("type") == "user":
            prompt = event.get("text")
        else:
            prompt = (event.get("metadata") or {}).get("human_preview")
        if prompt:
            prompts.append(prompt)
    return prompts


def update_title(record: dict[str, Any]) -> None:
    record["title"] = safe_title(" ".join(reversed(user_prompts(record)[-TITLE_MESSAGE_LIMIT:])))


async def sync_deepagents_compaction(record: dict[str, Any], agent: Any, thread_id: str) -> bool:
    state = await agent_state(agent, thread_id)
    event = state.get("_summarization_event")
    if not isinstance(event, dict):
        return False

    compaction = compaction_from_event(event)
    if compaction is None or is_known_compaction(record, compaction):
        return False

    append_event(record, {"type": "compaction", **compaction})
    return True


async def agent_state(agent: Any, thread_id: str) -> dict[str, Any]:
    getter = getattr(agent, "aget_state", None)
    if not callable(getter):
        return {}

    snapshot = await getter({"configurable": {"thread_id": thread_id}})
    values = getattr(snapshot, "values", None)
    return values if isinstance(values, dict) else {}


def compaction_from_event(event: dict[str, Any]) -> dict[str, Any] | None:
    cutoff_index = int(event.get("cutoff_index") or 0)
    file_path = compact_line(event.get("file_path"))
    summary = summary_text(event.get("summary_message"))
    if not summary and not file_path and cutoff_index <= 0:
        return None
    return {
        "cutoff_index": cutoff_index,
        "file_path": file_path,
        "summary": summary,
        "created_at": now_iso(),
    }


def summary_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):
        content = " ".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    text = str(content or "")
    match = SUMMARY_RE.search(text)
    return compact_text(match.group(1) if match else text)


def is_known_compaction(record: dict[str, Any], compaction: dict[str, Any]) -> bool:
    for existing in normalize_compactions(record.get("events")):
        if (
            existing["cutoff_index"] == compaction["cutoff_index"]
            and existing["file_path"] == compaction["file_path"]
        ):
            return True
    return False


def workflow_history_context(record: dict[str, Any], *, session_root: Path | None = None) -> str:
    """Point the model to recent Workflow records in the authoritative session JSON."""
    workflows = [
        event
        for event in normalize_events(record.get("events"))
        if event["type"] == "workflow"
    ][-RESUME_WORKFLOW_LIMIT:]
    workflows = [
        event for event in workflows if event["status"] in TERMINAL_WORKFLOW_STATUSES
    ]
    if not workflows:
        return ""

    lines = ["Workflow history available in this session:"]
    for event in workflows:
        lines.append(
            f"- {compact_line(event['workflow_name'])} [{event['status']}]\n"
            f"  workflow_id: {compact_line(event['workflow_id'])}"
        )

    workspace = str(record.get("workspace") or "")
    session_id = str(record.get("id") or "")
    if workspace and session_id:
        project = Path(workspace).resolve()
        root = (
            Path(session_root).resolve()
            if session_root is not None
            else project / ".mira" / "_sessions"
        )
        try:
            relative = (root / session_id / "session.json").resolve().relative_to(project)
        except ValueError:
            pass  # An external session directory is not readable through the project backend.
        else:
            lines.extend(
                [
                    f"Session history: /{relative.as_posix()}",
                    "Workflow lookup:",
                    '- Workflow record: events[] item with type="workflow" and matching workflow_id',
                    "- Nested agent detail: runs[] item with matching inspection_id from the Workflow agent row",
                    "- Use grep/read_file only when Workflow details are needed",
                ]
            )
    return "\n".join(lines)


def build_resume_context(
    record: dict[str, Any],
    *,
    exclude_current_goal: bool = False,
    session_root: Path | None = None,
) -> str:
    compactions = normalize_compactions(record.get("events"))
    retained_plan = normalize_current_plan(record.get("current_plan"))
    retained_goal = normalize_current_goal(record.get("current_goal"))
    historical_goals = normalize_goals(record.get("events"))[-RESUME_GOAL_LIMIT:]
    if retained_goal is not None:
        historical_goals = [value for value in historical_goals if value["id"] != retained_goal["id"]]
    messages = normalize_messages(record.get("events"))[-RESUME_MESSAGE_LIMIT:]
    workflow_context = workflow_history_context(record, session_root=session_root)
    if not (
        compactions
        or retained_plan
        or retained_goal
        or historical_goals
        or messages
        or workflow_context
    ):
        return ""

    parts = ["Previous session context:"]
    if compactions:
        latest = compactions[-1]
        if latest["summary"]:
            parts.append("Latest DeepAgents compaction summary:")
            parts.append(latest["summary"])
        if latest["file_path"]:
            parts.append(f"Evicted conversation archive: {latest['file_path']}")
    if retained_plan:
        parts.append("Authoritative current Plan:")
        parts.append(
            f"Status: {retained_plan['status']}\n{plan_artifact_text(retained_plan)}"
        )
    if retained_goal and not exclude_current_goal:
        parts.append("Authoritative current Goal:")
        parts.append(f"Status: {retained_goal['status']}\n{goal_artifact_text(retained_goal)}")
    if historical_goals:
        parts.append("Historical Goals (not authoritative):")
        for value in historical_goals:
            parts.append(f"{value['id']} ({value.get('event_status') or value['status']})\n{goal_artifact_text(value)}")
    if messages:
        parts.append("Recent visible transcript:")
        for message in messages:
            parts.append(f"{message['role']} ({message['mode']}): {message['content']}")
    if workflow_context:
        parts.append(workflow_context)
    parts.append("Continue from this context without assuming unstated details.")
    return "\n".join(parts)


def with_resume_context(
    session: dict[str, Any],
    text: str,
    *,
    exclude_current_goal: bool = False,
    session_root: Path | None = None,
) -> str:
    if not session.pop("resume_context_pending", False):
        return text

    context = build_resume_context(
        session, exclude_current_goal=exclude_current_goal, session_root=session_root
    )
    if not context:
        return text
    return f"{context}\n\nCurrent user request:\n{text}"


def mark_resume_context_pending(record: dict[str, Any], *, resumed: bool) -> None:
    record["resume_context_pending"] = resumed and (
        bool(normalize_compactions(record.get("events")))
        or bool(normalize_current_plan(record.get("current_plan")))
        or bool(normalize_current_goal(record.get("current_goal")))
        or bool(normalize_goals(record.get("events")))
        or bool(normalize_messages(record.get("events")))
        or any(
            event["type"] == "workflow" and event["status"] in TERMINAL_WORKFLOW_STATUSES
            for event in normalize_events(record.get("events"))
        )
    )


def safe_title(value: Any) -> str:
    title = compact_line(value).strip("\"'` ")
    if not title:
        return UNTITLED_SESSION
    return title[:TITLE_MAX_CHARS].rstrip() or UNTITLED_SESSION


def custom_session_title(value: Any) -> str:
    """Normalize an optional user-owned history title without inventing one."""
    title = compact_line(value).strip("\"'` ")
    return title[:TITLE_MAX_CHARS].rstrip()


def compact_line(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def compact_text(value: Any) -> str:
    lines = [compact_line(line) for line in str(value or "").splitlines()]
    return "\n".join(line for line in lines if line)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
