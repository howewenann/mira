"""One authoritative durable Plan document."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, TypedDict

from session.values import update_artifact_event_status, valid_artifact


class Plan(TypedDict):
    """The user-visible Plan fields."""

    title: str
    objective: str
    context_and_constraints: str
    key_changes: list[str]
    test_plan: list[str]
    assumptions: list[str]


class SuccessCriteria(TypedDict):
    """Success Criteria kept separate from the Plan fields."""

    markdown: str


class PlanArtifact(Plan):
    """The exact retained Plan plus Success Criteria and document metadata."""

    id: str
    success_criteria: str
    created_at: str
    updated_at: str


def normalize_current_plan(value: Any) -> dict[str, Any] | None:
    """Return an exact current PlanArtifact without legacy coercion."""
    if valid_artifact(
        value,
        fields=PlanArtifact.__required_keys__,
        list_fields=("key_changes", "test_plan", "assumptions"),
    ):
        return dict(value)
    return None


def plan_artifact(
    *,
    plan_id: str,
    title: str,
    objective: str,
    context_and_constraints: str,
    key_changes: list[str],
    test_plan: list[str],
    assumptions: list[str],
    success_criteria: str,
) -> dict[str, Any]:
    """Create a complete proposed PlanArtifact."""
    now = now_iso()
    value = normalize_current_plan(
        {
            "id": plan_id,
            "title": title,
            "objective": objective,
            "context_and_constraints": context_and_constraints,
            "key_changes": key_changes,
            "test_plan": test_plan,
            "assumptions": assumptions,
            "success_criteria": success_criteria,
            "created_at": now,
            "updated_at": now,
        }
    )
    if value is None:
        raise ValueError("Plan fields and Success Criteria must be complete")
    return value


def current_plan(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return the session's single authoritative Plan."""
    return normalize_current_plan(record.get("current_plan"))


def replace_current_plan(record: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    """Replace the authoritative Plan and supersede any current formal artifact."""
    normalized = normalize_current_plan(value)
    if normalized is None:
        raise ValueError("replacement Plan is incomplete")
    previous_plan = current_plan(record)
    if previous_plan is not None:
        update_artifact_event_status(record, "plan", previous_plan["id"], "superseded")
    previous_goal = record.get("current_goal")
    if isinstance(previous_goal, dict):
        update_artifact_event_status(record, "goal", str(previous_goal.get("id") or ""), "superseded")
    record["current_goal"] = None
    record["current_plan"] = normalized
    return normalized


def clear_current_plan(record: dict[str, Any]) -> dict[str, Any] | None:
    """Remove only current_plan while retaining immutable transcript events."""
    value = current_plan(record)
    if value is not None:
        update_artifact_event_status(record, "plan", value["id"], "cleared")
    record["current_plan"] = None
    return value


def plan_artifact_text(value: dict[str, Any]) -> str:
    """Render the exact Plan and Success Criteria as binding model context."""
    lines = [
        f"Title: {value.get('title') or 'Plan'}",
        "",
        "Objective:",
        str(value.get("objective") or ""),
        "",
        "Context and Constraints:",
        str(value.get("context_and_constraints") or ""),
    ]
    for heading, key in (
        ("Key Changes", "key_changes"),
        ("Test Plan", "test_plan"),
        ("Assumptions", "assumptions"),
    ):
        lines.extend(["", f"{heading}:"])
        lines.extend(f"- {item}" for item in value.get(key, []))
    lines.extend(["", "Success Criteria:", str(value.get("success_criteria") or "")])
    return "\n".join(lines)


def compact_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
