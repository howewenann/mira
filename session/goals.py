"""One authoritative durable Goal document."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, TypedDict

from session.values import update_artifact_event_status, valid_artifact


class Goal(TypedDict):
    """The user-visible Goal fields."""

    title: str
    objective: str
    success_criteria: str


class GoalArtifact(Goal):
    """The exact retained Goal plus document metadata."""

    id: str
    created_at: str
    updated_at: str


def normalize_current_goal(value: Any) -> dict[str, Any] | None:
    """Return an exact current GoalArtifact without legacy coercion."""
    if valid_artifact(
        value,
        fields=GoalArtifact.__required_keys__,
        list_fields=(),
    ):
        return dict(value)
    return None


def goal_artifact(
    *,
    goal_id: str,
    title: str,
    objective: str,
    success_criteria: str,
) -> dict[str, Any]:
    """Create a complete proposed GoalArtifact."""
    now = now_iso()
    value = normalize_current_goal(
        {
            "id": goal_id,
            "title": title,
            "objective": objective,
            "success_criteria": success_criteria,
            "created_at": now,
            "updated_at": now,
        }
    )
    if value is None:
        raise ValueError("Goal title, Objective, and Success Criteria must be complete")
    return value


def current_goal(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return the session's single authoritative Goal."""
    return normalize_current_goal(record.get("current_goal"))


def replace_current_goal(record: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    """Replace the authoritative Goal and supersede any current formal artifact."""
    normalized = normalize_current_goal(value)
    if normalized is None:
        raise ValueError("replacement Goal is incomplete")
    previous_goal = current_goal(record)
    if previous_goal is not None:
        update_artifact_event_status(record, "goal", previous_goal["id"], "superseded")
    previous_plan = record.get("current_plan")
    if isinstance(previous_plan, dict):
        update_artifact_event_status(record, "plan", str(previous_plan.get("id") or ""), "superseded")
    record["current_plan"] = None
    record["current_goal"] = normalized
    return normalized


def clear_current_goal(record: dict[str, Any]) -> dict[str, Any] | None:
    """Remove only current_goal while retaining immutable transcript events."""
    value = current_goal(record)
    if value is not None:
        update_artifact_event_status(record, "goal", value["id"], "cleared")
    record["current_goal"] = None
    return value


def goal_artifact_text(value: dict[str, Any]) -> str:
    """Render the exact Goal as binding model context."""
    return "\n".join(
        [
            f"Title: {value.get('title') or 'Goal'}",
            "",
            "Objective:",
            str(value.get("objective") or ""),
            "",
            "Success Criteria:",
            str(value.get("success_criteria") or ""),
        ]
    )


def compact_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
