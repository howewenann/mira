"""Recognise repeated observations in one team turn."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.teams.work_tools import READ

_OBSERVATIONS = {"ls", "glob"} | READ


def stalled(messages) -> bool:
    """Pause only when the last two rounds repeat previously seen checks."""
    observations = {}
    results = {}
    latest = set()
    needs_prior = set()
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage):
            results[message.tool_call_id] = message
        if not isinstance(message, AIMessage):
            continue
        batch = {}
        for call in message.tool_calls:
            result = results.get(call["id"])
            if call["name"] not in _OBSERVATIONS or result is None:
                return False
            key = call["name"], json.dumps(call["args"], sort_keys=True)
            observation = (result.status, result.content)
            if key in batch and batch[key] != observation:
                return False
            batch[key] = observation
        if not batch:
            break
        if not rounds:
            latest.update(batch)
        if rounds < 2:
            needs_prior.update(batch)
        else:
            needs_prior.difference_update(batch)
        rounds += 1
        for key, output in batch.items():
            previous, count = observations.get(key, (output, 0))
            if output != previous:
                return False
            observations[key] = output, count + 1
        # A new path or pattern in either recent round is still exploration.
        if not needs_prior and any(observations[key][1] >= 3 for key in latest):
            return True
    return False
