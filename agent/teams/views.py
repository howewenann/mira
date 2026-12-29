"""Detached public projections and owner-scoped access to private teammates."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agent.teams.delivery import TeamDelivery
from agent.teams.mail import visible_in_chat
from agent.teams.registry import LEAD, Teammate
from core.interface.requests import ApprovalRequest, SessionRequest
from core.interface.teams import TeammateInspection, TeammateRequest
from session.store import SessionStore

if TYPE_CHECKING:
    from core.application.session import MiraSession


def team_snapshot(owner: MiraSession, *, include_board: bool = True) -> dict[str, Any]:
    """Read the active roster and public board, including archived entries."""

    if owner._team.member is not None:
        return {"enabled": False, "members": (), "board": ()}
    delivery = owner._team.delivery
    if delivery is None or owner.runtime_state == "closed":
        if not include_board or not hasattr(owner.store, "session_directory"):
            return {"enabled": False, "members": (), "board": ()}
        saved = TeamDelivery.read(owner.store.session_directory(owner.id) / "team.json")
        mail = saved.get("mail", {})
        indices = {member["id"]: member["recruitment_index"] for member in saved.get("archived_members", ())}
        indices.update((item["member"]["id"], item["member"]["recruitment_index"])
                       for item in saved.get("members", ()))
        return {"enabled": bool(saved.get("enabled")), "members": (), "board": _team_board(mail, indices)}
    members = []
    for member in delivery.recruited_members() if delivery.enabled else ():
        members.append({"id": member.id, "name": member.name, "session_id": member.session_id,
                        "status": member.status, "pending": delivery.transport.recovery_status(member) or "none",
                        "unread": delivery.mail.unread_count(member.id), "recruitment_index": member.recruitment_index})
    committed = {member["id"] for member in members}
    recruiting = tuple(
        {"id": member.id, "name": member.name, "status": "recruiting", "pending": "none", "unread": 0,
         "recruitment_index": member.recruitment_index}
        for member in delivery.registry.members if delivery.enabled and member.id not in committed
    )
    lead = {"id": LEAD, "name": LEAD, "status": delivery.lead_status(),
            "pending": owner.pending_recovery, "unread": delivery.mail.unread_count(LEAD)}
    return {"enabled": delivery.enabled, "lead": lead, "members": tuple(members),
            "recruiting": recruiting,
            "board": _team_board(delivery.mail.snapshot(), delivery.recruitment_indices()) if include_board else (),
            "pending_requests": team_pending_requests(owner) if include_board else ()}


@contextmanager
def lead_request_notice(owner: MiraSession, request: SessionRequest):
    """Publish only the status of a Lead interaction. Its frontend still owns the answer."""
    delivery = owner._team.lead
    if (not owner.team_enabled or request.session_id != owner.id or delivery.lead_request_id
            or request.turn_id != owner.mode.get("turn_id")):
        raise RuntimeError("The Lead interaction has no active owner.")
    request_id = delivery.lead_request_id = uuid4().hex
    content = "approval" if isinstance(request, ApprovalRequest) else "your input"
    notice = None
    answered = False
    try:
        notice = delivery.public_notice(LEAD, f"{LEAD} requested {content}.", request_id=request_id,
                                        waiting=f"{LEAD} is waiting for {content}.")
        yield
        answered = True
    finally:
        delivery.lead_request_id = None
        if notice is not None:
            delivery.settle_request(notice["id"], request_id, None, answered)


def team_pending_requests(owner: MiraSession) -> tuple[str, ...]:
    local = owner._team.local
    if not owner.team_enabled:
        return ()
    lead = owner._team.lead.lead_request_id
    requests = (lead,) if lead else ()
    if local is None:
        return requests
    return requests + tuple(
        pending.id for member in local.recruited_members()
        if (child := local.session(member)) is not None and (pending := child.frontend.pending) is not None
    )


def team_inspector_mail(owner: MiraSession, member_id: str, sequence: int | None) -> tuple[dict, ...]:
    """Project only mail addressed to this Inspector, including internal deliveries."""
    delivery = owner._team.lead
    if delivery is not None:
        indices = delivery.recruitment_indices()
        entries = delivery.mail.entries(sequence)
    elif member_id == LEAD and sequence is None and owner._team.member is None:
        saved = TeamDelivery.read(owner.store.session_directory(owner.id) / "team.json")
        indices = {m["id"]: m["recruitment_index"] for m in saved.get("archived_members", ())}
        entries = saved.get("mail", {}).get("board", ())
    else:
        return ()
    # Native tool events may be recorded after their reply arrived. The previous
    # outgoing call gives the Inspector a lower bound without exposing other inboxes.
    after_call = None
    if sequence is not None:
        after_call = next(((m.origin, m.tool_call_id) for m in reversed(delivery.mail.board[:sequence - 1])
                           if m.sender_key == member_id and m.tool_call_id), None)
    incoming = []
    for item in entries:
        if item["sender_key"] == member_id and item.get("tool_call_id"):
            after_call = (item["origin"], item["tool_call_id"])
        if member_id in item.get("deliveries", {}) or member_id == item["recipient_key"]:
            entry = {"id": item["id"], "sender": item["sender"],
                     "sender_key": item["sender_key"], "sender_index": indices.get(item["sender_key"]),
                     "kind": item.get("kind", "message"),
                     "content": item.get("human_body") or item["content"], "created_at": item["created_at"]}
            if after_call:
                entry["after_call"] = after_call
            incoming.append(entry)
    return tuple(incoming)


def team_public_message(owner: MiraSession, sequence: int) -> dict | None:
    delivery = owner._team.delivery
    if owner.team_enabled and (entry := delivery.mail.public_entry(sequence)) is not None:
        return _team_board_entry(entry, entry["historical"], delivery.recruitment_indices())
    return None


def _team_board(mail: dict, recruitment_indices: dict[str, int]) -> tuple[dict, ...]:
    board = mail.get("board", ())
    return tuple(_team_board_entry(entry, entry["sequence"] <= mail.get("first_active", 0),
                                   recruitment_indices)
                 for i, entry in enumerate(board)
                 if visible_in_chat(entry, board[i + 1] if i + 1 < len(board) else None))


def _team_board_entry(entry: dict, historical: bool, recruitment_indices: dict[str, int]) -> dict:
    fields = ("id", "sequence", "sender", "recipient", "content", "created_at", "state", "delivery_failed")
    projected = {**{key: entry[key] for key in fields}, "historical": historical}
    projected["sender_key"] = entry["sender_key"]
    if entry.get("reply_to"):
        projected["reply_to"] = entry["reply_to"]
    if entry.get("progress"):
        projected["progress"] = True
    projected["sender_index"] = recruitment_indices.get(entry["sender_key"])
    if deliveries := entry.get("deliveries"):
        projected["deliveries"] = {
            key: {field: receipt[field] for field in ("recipient", "state", "delivery_failed")}
            for key, receipt in deliveries.items()
        }
        states = {receipt["state"] for receipt in deliveries.values()}
        projected["state"] = states.pop() if len(states) == 1 else "mixed"
        projected["delivery_failed"] = any(receipt["delivery_failed"] for receipt in deliveries.values())
    return projected


def teammate_history(owner: MiraSession, session_id: str) -> tuple[dict, ...]:
    """Read a private transcript through its owning Lead session."""

    if owner._team.member is not None:
        raise FileNotFoundError("Teammate session is unavailable.")
    directory = owner.store.session_directory(owner.id)
    saved = TeamDelivery.read(directory / "team.json")
    members = [*saved.get("archived_members", ()), *(item["member"] for item in saved.get("members", ()))]
    if not any(member["session_id"] == session_id for member in members):
        raise FileNotFoundError("Teammate session is unavailable.")
    store = SessionStore(directory / "teammates")
    return tuple(store.read(store.path(session_id))["events"])


def _teammate(owner: MiraSession, member_id: str) -> tuple[Teammate | None, MiraSession | None]:
    local = owner._team.local
    if owner.team_enabled and local is not None:
        member = local.registry.by_id(member_id)
        if member in local.recruited_members() and (child := local.session(member)) is not None:
            return member, child
    return None, None


def teammate_inspection(
    owner: MiraSession, member_id: str, *, include_transcript: bool = True,
) -> TeammateInspection | None:
    """Read a detached private view through its owning Lead session."""

    member, child = _teammate(owner, member_id)
    if child is None:
        return None
    frontend = child.frontend
    local = owner._team.local
    stoppable = local.stoppable(member)
    recovery = "none"
    if not stoppable and local.recovery_ready(member):
        recovery = child.pending_recovery
    transcript = {key: child.record.get(key) for key in ("current_plan", "current_goal")}
    if include_transcript:
        transcript["events"] = child.record["events"]
    return TeammateInspection(
        owner.id, member.id, child.id, member.name, member.status, member.run_id, member.turn_id,
        stoppable, child.can_steer(), recovery, deepcopy(frontend.pending),
        deepcopy(transcript),
        frontend.stream_event_id, tuple(deepcopy(tuple(frontend.drafts.values()))) if include_transcript else (),
        interrupted_tool=bool((child.recovery or {}).get("interrupted_tool")),
        recruitment_index=member.recruitment_index,
    )


def steer_teammate(owner: MiraSession, member_id: str, run_id: str | None, text: str) -> str | None:
    member, child = _teammate(owner, member_id)
    if child is None or member.run_id != run_id:
        return None
    receipt = child.steer(text, private=True)
    if receipt:
        owner._team.delivery.public_notice(member_id, f"{member.name} received a human steering instruction.")
    return receipt


def teammate_steering_cancel_action(owner: MiraSession, member_id: str, message_id: str) -> Callable[[], bool] | None:
    _, child = _teammate(owner, member_id)
    if child is not None and child.can_cancel_steering(message_id):
        return partial(child.cancel_steering, message_id)
    return None


def respond_to_teammate(owner: MiraSession, pending: TeammateRequest, response: Any) -> bool:
    member, child = _teammate(owner, pending.member_id)
    return bool(child is not None and pending.main_id == owner.id and pending.session_id == child.id
                and member.run_id == pending.run_id and child.frontend.respond(pending, response))


async def stop_teammate(owner: MiraSession, member_id: str, *, run_id: str | None = None) -> bool:
    """Cancel only the selected teammate's current invocation."""
    local = owner._team.local
    member = local.registry.by_id(member_id) if owner._team.lead and local else None
    if member is None or (run_id is not None and member.run_id != run_id):
        return False
    return await local.stop(member)


async def recover_teammate(owner: MiraSession, member_id: str, *, run_id: str | None = None) -> bool:
    """Explicitly invoke MIRA's checkpoint recovery in the private session."""
    local = owner._team.local
    member = local.registry.by_id(member_id) if owner._team.lead and local else None
    if member is None or (run_id is not None and member.run_id != run_id):
        return False
    return await local.recover(member)


async def abandon_teammate(owner: MiraSession, member_id: str, *, run_id: str | None = None) -> bool:
    """Abandon unfinished work for the selected private session only."""
    member, child = _teammate(owner, member_id)
    if child is None or (run_id is not None and member.run_id != run_id):
        return False
    abandoned = await owner._team.local.abandon(member)
    if abandoned:
        owner._team.delivery.writes.release(member.id)
    return abandoned
