"""Small normalization helpers shared by durable session artifacts."""

from __future__ import annotations

from typing import Any


def valid_artifact(
    value: Any,
    *,
    fields: frozenset[str],
    list_fields: tuple[str, ...],
) -> bool:
    """Validate the shared exact shape of a current Plan or Goal artifact."""
    if not isinstance(value, dict) or set(value) != fields:
        return False
    text_fields = fields - set(list_fields)
    if any(not isinstance(value[field], str) for field in text_fields):
        return False
    if any(not value[field].strip() for field in text_fields):
        return False
    if any(
        not isinstance(value[field], list)
        or not value[field]
        or any(not isinstance(item, str) or not item.strip() for item in value[field])
        for field in list_fields
    ):
        return False
    return True


def update_artifact_event_status(
    record: dict[str, Any],
    kind: str,
    artifact_id: str,
    status: str,
) -> None:
    for event in record.get("events", ()):
        if not isinstance(event, dict):
            continue
        value = event.get(kind)
        if event.get("type") == kind and isinstance(value, dict) and str(value.get("id") or "") == artifact_id:
            event["status"] = status
            return
