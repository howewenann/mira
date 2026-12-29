"""Abandon a native checkpoint without executing its graph."""

from __future__ import annotations

from copy import deepcopy
from uuid import NAMESPACE_URL, uuid5

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END


ABANDONED_RESULT = (
    "Operation abandoned by the user. No tool result was recorded. "
    "The operation may have already made changes."
)


def interrupted_tool_warning(*, resume: str = "/continue", abandon: str = "/recover") -> str:
    return (
        "Interrupted tool execution\n\n"
        "The previous tool operation may have already made changes.\n\n"
        f"- {resume} — Resume execution. Interrupted operations may be repeated.\n"
        f"- {abandon} — Abandon unfinished execution without replaying tools.\n\n"
        "Check any affected files or external systems before proceeding."
    )


class RecoveryError(RuntimeError):
    """The native checkpoint could not be safely abandoned."""


def pending_interrupts(state):
    return getattr(state, "interrupts", ()) or [interrupt for task in state.tasks for interrupt in task.interrupts]


def unmatched_calls(state):
    """Find the final batch's missing results and reject invalid historical pairs."""
    outstanding = {}
    for message in state.values.get("messages", ()):
        if isinstance(message, ToolMessage):
            if message.tool_call_id not in outstanding:
                raise RecoveryError("Checkpoint contains a duplicate or out-of-order tool result.")
            del outstanding[message.tool_call_id]
        else:
            if outstanding:
                raise RecoveryError("An earlier tool call has no result before a later message.")
            if isinstance(message, AIMessage):
                for call in (*message.tool_calls, *message.invalid_tool_calls):
                    call_id = call.get("id")
                    if not call_id or call_id in outstanding:
                        raise RecoveryError("Checkpoint contains an invalid tool-call identity.")
                    outstanding[call_id] = (message.id, call["name"] or "unknown")
    return outstanding


def needs_tool_repair(state) -> bool:
    try:
        return bool(unmatched_calls(state))
    except RecoveryError:
        return True


def protected_history(state) -> dict:
    messages = state.values.get("messages", ())
    return {
        "message_ids": [message.id for message in messages if message.id],
        "results": deepcopy([message for message in messages if isinstance(message, ToolMessage)]),
    }


def _verify_history(state, history: dict) -> None:
    messages = state.values.get("messages", ())
    protected_ids = set(history["message_ids"])
    if [message.id for message in messages if message.id in protected_ids] != history["message_ids"]:
        raise RecoveryError("Recovery changed previous message identities or order.")
    results = {message.id: message for message in messages if isinstance(message, ToolMessage)}
    if any(results.get(result.id) != result for result in history["results"]):
        raise RecoveryError("Recovery changed a previous tool result.")


def _checkpoint_id(state):
    return (state.config or {}).get("configurable", {}).get("checkpoint_id")


async def _latest_write(graph, config, state, values, *, node):
    updated = await graph.aupdate_state(state.config or config, values, as_node=node)
    exact = await graph.aget_state(updated)
    latest = await graph.aget_state(config)
    written_id = updated.get("configurable", {}).get("checkpoint_id")
    if not written_id or written_id != _checkpoint_id(exact) or written_id != _checkpoint_id(latest):
        raise RecoveryError("The recovery checkpoint did not become the latest checkpoint.")
    return latest


async def _drain(graph, config, state):
    for _ in range(5):
        if not state.next and not pending_interrupts(state):
            return state
        state = await _latest_write(graph, config, state, None, node=END)
    if state.next or pending_interrupts(state):
        raise RecoveryError("Native END could not clear scheduled work within five attempts.")
    return state


async def abandon_checkpoint(graph, config, before, history, preserve) -> None:
    """Apply native END, write missing tool results, then verify the final state."""
    _verify_history(before, history)
    # Validate the pairing before issuing any writes. Only a trailing batch can be repaired.
    unmatched_calls(before)
    state = await _drain(graph, config, before)
    _verify_history(state, history)
    history = protected_history(state)
    await preserve(history)
    missing = unmatched_calls(state)
    if missing:
        if "tools" not in graph.nodes:
            raise RecoveryError("The checkpoint graph has no native tools state writer.")
        thread_id = config["configurable"]["thread_id"]
        repairs = [
            ToolMessage(
                name=name, tool_call_id=call_id, status="error", content=ABANDONED_RESULT,
                id=f"mira-abandoned-{uuid5(NAMESPACE_URL, repr((thread_id, message_id, call_id)))}",
            )
            for call_id, (message_id, name) in missing.items()
        ]
        if any(repair.id in history["message_ids"] for repair in repairs):
            raise RecoveryError("A recovery result would overwrite an existing message.")
        state = await _latest_write(graph, config, state, {"messages": repairs}, node="tools")
        if unmatched_calls(state):
            raise RecoveryError("The native tools writer did not persist every recovery result.")
        history = {**history, "results": [*history["results"], *repairs]}
        _verify_history(state, history)
        state = await _drain(graph, config, state)

    latest = await graph.aget_state(config)
    if (_checkpoint_id(state) != _checkpoint_id(latest) or latest.next
            or pending_interrupts(latest) or unmatched_calls(latest)):
        raise RecoveryError("The latest checkpoint is not quiescent with valid tool results.")
    _verify_history(latest, history)
