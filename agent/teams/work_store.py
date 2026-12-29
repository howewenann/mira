"""Versioned shared work in the existing, atomically replaced team file."""

from __future__ import annotations

import hashlib
import json

from langchain_core.messages import ToolMessage

from agent.teams.registry import LEAD
from agent.teams.work import WorkState, text
from agent.teams.work_tools import READ, validate
from core.execution.recovery import RecoveryError

# Only committed mutations have durable work records. Never register these
# historical names as tools or rewrite the original checkpoint messages.
_LEGACY_MUTATIONS = {
    "TaskCreate": "team_work_create",
    "TaskAssign": "team_work_assign",
    "TaskSetDependencies": "team_work_set_dependencies",
    "TaskStart": "team_work_start",
    "TaskClaim": "team_work_claim",
    "TaskComplete": "team_work_complete",
    "ShutdownRequest": "team_shutdown_request",
    "ShutdownRespond": "team_shutdown_respond",
}


def _digest(snapshot: dict) -> str:
    payload = {key: value for key, value in snapshot.items() if key != "checksum"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def with_work(snapshot: dict, work: WorkState, lead_id: str) -> dict:
    # Keep legacy teams readable. The first mutation upgrades the entire
    # image, including mail receipts and native member/thread associations.
    snapshot["team_id"] = work.team_id
    if work.calls:
        snapshot.update(version=2, lead_id=lead_id, work=work.model_dump())
        snapshot["checksum"] = _digest(snapshot)
    return snapshot


def read_work(snapshot: dict, lead_id: str) -> WorkState:
    if snapshot["version"] == 1 and "work" not in snapshot and "checksum" not in snapshot:
        return WorkState(team_id=text(snapshot["team_id"])) if "team_id" in snapshot else WorkState()
    try:
        if (snapshot["version"] != 2 or snapshot["lead_id"] != lead_id
                or snapshot["checksum"] != _digest(snapshot)):
            raise ValueError("Wrong Lead, version or checksum.")
        state = WorkState.model_validate(snapshot["work"])
        if state.team_id != text(snapshot["team_id"]) or not state.calls:
            raise ValueError("Missing mutation history or mismatched team.")
        peers = {entry["member"]["id"] for entry in snapshot["members"]}
        if len(peers) != len(snapshot["members"]) or LEAD in peers:
            raise ValueError("Invalid member identities.")
        for entry in snapshot["members"]:
            member = entry["member"]
            if entry["task"]["task_id"] != member["thread_id"] or not member["session_id"]:
                raise ValueError("Invalid native task association.")
            if (task_id := member.get("deferred_task")) is not None:
                row = state.items[task_id]
                if (row.owner != member["id"] or row.status != "pending" or not row.blocked_by
                        or member["status"] != "idle" or member["run_id"] != entry["initial_run_id"]
                        or entry["runs"][member["run_id"]] != "pending"):
                    raise ValueError("Invalid deferred recruitment.")
        _validate(state, peers)
        board = snapshot["mail"]["board"]
        if any(mail["sequence"] != index for index, mail in enumerate(board, 1)):
            raise ValueError("Invalid board sequence.")
        return state
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise RecoveryError(f"Cannot recover shared work from team.json: {exc}") from exc


def _validate(state: WorkState, peers: set[str]) -> None:
    if state.next_id != len(state.items) + 1 or set(state.items) != {str(i) for i in range(1, state.next_id)}:
        raise ValueError("Invalid task counter.")
    state.validate_graph()
    for key, row in state.items.items():
        text(row.subject)
        text(row.description)
        if (row.epoch < int(state.eligible(key)) or len(set(row.blocked_by)) != len(row.blocked_by)
                or (row.owner is not None and row.owner not in peers)
                or (row.status != "pending" and (not row.owner or state.blockers(row)))):
            raise ValueError(f"Invalid task {key}.")
    actors = peers | {LEAD}
    if not state.shutdown.keys() <= peers or not state.calls.keys() <= actors:
        raise ValueError("Unknown team participant.")
    for actor, calls in state.calls.items():
        for key, mutation in calls.items():
            text(key)
            text(mutation.checkpoint_id)
            mutation.name = _LEGACY_MUTATIONS.get(mutation.name, mutation.name)
            validate(actor, mutation.name, mutation.args, committed=True)
            if mutation.name in READ or "result" not in json.loads(mutation.content):
                raise ValueError("Invalid mutation record.")
    seen = set()
    for notice in state.pending:
        if (notice.sender not in actors or notice.recipient not in actors or notice.sender == notice.recipient
                or notice.id in seen or not state.current(notice)):
            raise ValueError("Invalid pending notification.")
        seen.add(notice.id)


async def check_checkpoint(session, actor: str, state: WorkState) -> None:
    """Detect retained SQLite results newer than or inconsistent with team.json.

    The reverse gap is expected if the process stopped after publication but
    before ToolNode saved its result. The persisted call then answers replay.
    """
    calls = state.calls.get(actor, {})
    if calls:
        # The latest mutation's source checkpoint must exist even if its
        # ToolMessage was never saved or has since left the context window.
        source = next(reversed(calls.values())).checkpoint_id
        config = {"configurable": {"thread_id": session.id, "checkpoint_ns": "", "checkpoint_id": source}}
        if await session.checkpointer.aget_tuple(config) is None:
            raise RecoveryError(f"Missing shared work checkpoint {source} in {session.id}. "
                                "Restore matching team.json and SQLite checkpoints.")
    if session.agent is None:
        return
    graph = await session.agent.aget_state({"configurable": {"thread_id": session.id}})
    for message in graph.values.get("messages", ()):
        if not isinstance(message, ToolMessage) or message.additional_kwargs.get("mira_work") != state.team_id:
            continue
        record = calls.get(message.tool_call_id)
        name = _LEGACY_MUTATIONS.get(message.name, message.name)
        if not record or record.name != name or record.content != message.content:
            raise RecoveryError(f"Shared work conflicts with checkpoint result {message.tool_call_id}. "
                                "Restore a matching team.json and session checkpoints.")
