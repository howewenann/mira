"""One event-loop owner for shared mutations, their results and directed notices."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

from agent.teams.mail import READ_BEFORE_REPLY, TeamMessage
from agent.teams.registry import LEAD, Teammate
from agent.teams.work import Mutation, Notice, Shutdown, WorkState, resolve, text
from agent.teams.work_tools import READ, validate

if TYPE_CHECKING:
    from agent.teams.delivery import TeamDelivery


class WorkRegistry:
    def __init__(self, delivery: TeamDelivery) -> None:
        self.delivery = delivery
        self.state = WorkState()

    def names(self) -> dict[str, str]:
        return {LEAD: LEAD, **{m.id: m.name for m in self.delivery.recruited_members()}}

    def summary(self) -> str:
        names = self.names()
        rows = [self._view(key, names, brief=True) for key in self.state.items]
        shutdown = {names[k]: {"request_id": r.request_id, "accepted": r.accepted}
                    for k, r in self.state.shutdown.items()}
        return json.dumps({"tasks": rows, "shutdown": shutdown}, ensure_ascii=False)

    def _view(self, key: str, names: dict, *, brief: bool = False) -> dict:
        row = self.state.view(key, names, brief=brief)
        owner = self.state.items[key].owner
        if owner and (member := self.delivery.registry.by_id(owner)):
            row["owner_execution"] = member.status
        return row

    @contextmanager
    def _transaction(self):
        # No awaits. Readers, claims and mail admission share TeamDelivery's event loop.
        before = self.state
        self.state = before.model_copy(deep=True)
        try:
            with self.delivery.mail.publication_batch(save_work=True) as published:
                yield self.state, published
        except BaseException:
            self.state = before
            raise
        # A dispatch failure cannot undo a durable mutation. Its notification
        # stays in the native inbox, with the same ID, for normal redelivery.
        for mail in published:
            self.delivery.deliver(mail)

    def call(self, member: Teammate | None, origin: str, call: dict, *, checkpoint_id: str) -> str:
        if not self.delivery.accepting:
            raise ValueError("Team is unavailable.")
        actor = member.id if member else LEAD
        name, args, call_id = call["name"], call["args"], call["id"]
        names = self.names()
        if member and not any(member is m for m in self.delivery.recruited_members()):
            raise ValueError("Only a current teammate can access shared work.")
        text(call_id)
        before = self.state
        previous = before.calls.get(actor, {}).get(call_id)
        validate(actor, name, args, committed=previous is not None)
        if previous:
            if previous.name != name or json.dumps(previous.args, sort_keys=True) != json.dumps(args, sort_keys=True):
                raise ValueError("Committed tool-call ID reused with a different operation.")
            return previous.content
        if name in READ:
            result = (self._view(args["task_id"], names) if name == "TaskGet"
                      else [self._view(key, names) for key in before.items])
            return json.dumps({"result": result}, ensure_ascii=False)

        with self._transaction() as (draft, published):
            if name in {"ShutdownRequest", "ShutdownRespond"}:
                result, notices = self._shutdown(actor, names, origin, args)
            else:
                key = draft.change(actor, names, name, args)
                if name == "TaskComplete":
                    findings = text(args["result"])
                    if before.items[key].status != "completed":
                        report = f"Completed #{key} {draft.items[key].subject}\n{findings}"
                        self.delivery.mail.stage(published, member, origin, LEAD, report, kind="result")
                notices = draft.edges(before, actor, origin)
                result = draft.view(key, names)
            # A ready notice supersedes an unsent assignment with stale blockers.
            ready = {n.task_id for n in notices if n.kind == "dependency_ready"}
            draft.pending = [n for n in draft.pending if draft.current(n) and n.task_id not in ready]
            reports = []
            for notice in notices:
                status = self._publish(member, notice, published, names)
                if status == "deferred":
                    draft.pending.append(notice)
                reports.append({"notice_id": notice.id, "kind": notice.kind, "task_id": notice.task_id,
                                "recipient": names[notice.recipient], "status": status})
            payload = {"result": result, "notifications": reports}
            if name == "TaskCreate" and draft.next_id == before.next_id:
                payload["duplicate"] = True
            content = json.dumps(payload, ensure_ascii=False)
            draft.calls.setdefault(actor, {})[call_id] = Mutation(
                name=name, args=args, content=content, checkpoint_id=text(checkpoint_id),
            )
        return content

    def _shutdown(self, actor: str, names: dict[str, str], origin: str, args: dict) -> tuple[dict, list[Notice]]:
        if actor == LEAD:
            peer = resolve(names, args["owner"])
            previous = self.state.shutdown.get(peer)
            if previous and previous.accepted is None:
                raise ValueError(f"Outstanding shutdown request: {previous.request_id}")
            request = Shutdown(request_id=uuid4().hex)
            self.state.shutdown[peer] = request
            recipient, kind = peer, "shutdown_request"
        else:
            request = self.state.shutdown.get(actor)
            if (not request or request.request_id != args["request_id"] or request.accepted is not None
                    or not self._presented(request.request_mail, LEAD, actor)):
                raise ValueError("No matching presented, unanswered shutdown request.")
            if type(args["accept"]) is not bool:
                raise ValueError("accept must be a boolean.")
            request.accepted = args["accept"] and not self.state.unfinished(actor)
            recipient = LEAD
            kind = "shutdown_acknowledged" if request.accepted else "shutdown_refused"
        notice = Notice(id=uuid4().hex, sender=actor, origin=origin, recipient=recipient,
                        kind=kind, request_id=request.request_id)
        return {"request_id": request.request_id, "status": kind}, [notice]

    def _presented(self, mail_id: str | None, sender: str, recipient: str) -> bool:
        return any(m.id == mail_id and m.sender_key == sender and m.recipient_key == recipient
                   and m.state == "presented" for m in self.delivery.mail.board)

    def acknowledged(self, peer: str) -> bool:
        request = self.state.shutdown.get(peer)
        return bool(request and request.accepted and not self.state.unfinished(peer)
                    and self._presented(request.request_mail, LEAD, peer)
                    and self._presented(request.response_mail, peer, LEAD))

    def _publish(self, member: Teammate | None, notice: Notice, published: list[TeamMessage],
                 names: dict[str, str]) -> str:
        if notice.sender == notice.recipient:
            return "self_known"
        if notice.request_id:
            body = f"request_id={notice.request_id}"
        else:
            row = self.state.view(notice.task_id, names)
            body = f"#{row['id']} {row['subject']} — {row['description']}"
            if row["unresolvedBlockers"]:
                body += f" (blocked by {', '.join(row['unresolvedBlockers'])})"
        content = f"{notice.kind}: {body}"
        try:
            mail = self.delivery.mail.stage(published, member, notice.origin, names[notice.recipient], content,
                                            kind="work")
        except ValueError as exc:
            if str(exc) != READ_BEFORE_REPLY:
                raise
            return "deferred"
        if notice.kind == "shutdown_request":
            self.state.shutdown[notice.recipient].request_mail = mail.id
        elif notice.request_id:
            self.state.shutdown[notice.sender].response_mail = mail.id
        return "published"

    def flush(self, member: Teammate | None) -> None:
        """Only the original sender retries after native input presentation."""
        actor = member.id if member else LEAD
        if not any(n.sender == actor for n in self.state.pending):
            return
        names = self.names()
        with self._transaction() as (draft, published):
            retained = []
            for notice in draft.pending:
                if notice.kind == "work_available" or not draft.current(notice):
                    continue
                if notice.sender != actor or self._publish(member, notice, published, names) == "deferred":
                    retained.append(notice)
            draft.pending = retained
