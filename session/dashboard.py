"""Durable session dashboard statistics and accounting helpers."""

from __future__ import annotations

from copy import deepcopy
from time import monotonic
from typing import Any

from core.context.usage import item_context_source, positive_int, select_context_usage

DEFAULT_DASHBOARD = {
    "model": "",
    "context": {
        "used_tokens": 0,
        "limit_tokens": 0,
        "percent": 0.0,
        "source": "unknown",
    },
    "tokens": {
        "in": 0,
        "out": 0,
    },
    "duration_seconds": 0,
}


def normalize_dashboard(value: Any) -> dict[str, Any]:
    """Return a dashboard object with the stable persisted shape."""
    dashboard = deepcopy(DEFAULT_DASHBOARD)
    if not isinstance(value, dict):
        return dashboard

    dashboard["model"] = str(value.get("model") or "")

    context = value.get("context")
    if isinstance(context, dict):
        used = positive_int(context.get("used_tokens"))
        limit = positive_int(context.get("limit_tokens"))
        dashboard["context"] = {
            "used_tokens": used,
            "limit_tokens": limit,
            "percent": context_percent(used, limit),
            "source": str(context.get("source") or "unknown"),
        }

    tokens = value.get("tokens")
    if isinstance(tokens, dict):
        dashboard["tokens"] = {
            "in": positive_int(tokens.get("in")),
            "out": positive_int(tokens.get("out")),
        }

    dashboard["duration_seconds"] = positive_int(value.get("duration_seconds"))
    return dashboard


def apply_turn_usage(
    record: dict[str, Any],
    result: Any,
    *,
    model_name: str = "",
    context_limit_tokens: int | None = None,
    context_limit_source: str = "unknown",
) -> dict[str, Any]:
    """Add one turn's usage metadata to a session dashboard."""
    dashboard = ensure_dashboard(
        record,
        model_name=model_name,
        context_limit_tokens=context_limit_tokens,
        context_limit_source=context_limit_source,
    )
    usage = result_usage(result)

    input_tokens = positive_int(usage.get("input_tokens"))
    output_tokens = positive_int(usage.get("output_tokens"))
    context_usage = select_context_usage(usage)
    context_tokens = positive_int(context_usage.get("context_tokens"))

    dashboard["tokens"]["in"] += input_tokens
    dashboard["tokens"]["out"] += output_tokens

    context = dashboard["context"]
    if context_tokens:
        context["used_tokens"] = context_tokens
        context["source"] = item_context_source(context_usage)

    if context_limit_tokens:
        context["limit_tokens"] = positive_int(context_limit_tokens)

    context["percent"] = context_percent(context["used_tokens"], context["limit_tokens"])
    return record["dashboard"]


def apply_context_usage(
    record: dict[str, Any],
    context_tokens: int,
    *,
    model_name: str = "",
    context_limit_tokens: int | None = None,
    context_limit_source: str = "unknown",
    source: str = "unknown",
) -> dict[str, Any]:
    """Update current context usage without changing cumulative In/Out totals."""
    dashboard = ensure_dashboard(
        record,
        model_name=model_name,
        context_limit_tokens=context_limit_tokens,
        context_limit_source=context_limit_source,
    )
    used_tokens = positive_int(context_tokens)
    if used_tokens:
        current_tokens = positive_int(dashboard["context"].get("used_tokens"))
        if should_apply_context_usage(current_tokens, used_tokens, source):
            dashboard["context"]["used_tokens"] = used_tokens
            if source and source != "unknown":
                dashboard["context"]["source"] = source
    dashboard["context"]["percent"] = context_percent(
        dashboard["context"]["used_tokens"],
        dashboard["context"]["limit_tokens"],
    )
    return record["dashboard"]


def ensure_dashboard(
    record: dict[str, Any],
    *,
    model_name: str = "",
    context_limit_tokens: int | None = None,
    context_limit_source: str = "unknown",
) -> dict[str, Any]:
    """Ensure an in-memory session has dashboard data for display."""
    dashboard = normalize_dashboard(record.get("dashboard"))
    if model_name:
        dashboard["model"] = model_name

    if context_limit_tokens:
        dashboard["context"]["limit_tokens"] = positive_int(context_limit_tokens)
        dashboard["context"]["percent"] = context_percent(
            dashboard["context"]["used_tokens"],
            dashboard["context"]["limit_tokens"],
        )

    record["dashboard"] = dashboard
    return record["dashboard"]


class ExecutionClock:
    """Count overlapping turns once and preserve fractional seconds across turns."""

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record
        self.elapsed = float((record.get("dashboard") or {}).get("duration_seconds", 0))
        self.active = 0
        self.started = 0.0

    def start(self) -> None:
        if not self.active:
            self.started = monotonic()
        self.active += 1

    def update(self) -> None:
        if self.active:
            now = monotonic()
            self.elapsed += now - self.started
            self.started = now
            self.record["dashboard"]["duration_seconds"] = int(self.elapsed)

    def stop(self) -> None:
        self.update()
        self.active -= 1


def result_usage(result: Any) -> dict[str, Any]:
    """Extract normalized usage from a TurnResult-like object."""
    usage = getattr(result, "usage", None)
    if isinstance(usage, dict):
        return usage

    return {
        "input_tokens": positive_int(getattr(result, "input_tokens", 0)),
        "output_tokens": positive_int(getattr(result, "output_tokens", 0)),
        "context_tokens": positive_int(getattr(result, "context_tokens", 0)),
        "context_source": str(getattr(result, "context_source", "unknown") or "unknown"),
        "source": str(getattr(result, "usage_source", "unknown") or "unknown"),
    }


def context_percent(used_tokens: int, limit_tokens: int) -> float:
    """Return context usage percent rounded to one decimal place."""
    if limit_tokens <= 0:
        return 0.0
    return round(min(999.9, (used_tokens / limit_tokens) * 100), 1)


def should_apply_context_usage(current_tokens: int, new_tokens: int, source: str) -> bool:
    """Return whether a context-only update should replace the displayed value."""
    if new_tokens <= 0:
        return False
    if not is_estimated_context_source(source):
        return True
    return new_tokens >= positive_int(current_tokens)


def is_estimated_context_source(source: str) -> bool:
    """Return whether a context source is a local estimate rather than provider usage."""
    return str(source or "").startswith("langchain_approx")
