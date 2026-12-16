"""Shared work transitions. Native async runs and their lifetimes stay separate."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agent.teams.registry import LEAD


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Item(Record):
    subject: str
    description: str
    blocked_by: list[str]
    owner: str | None = None
    status: Literal["pending", "in_progress", "completed"] = "pending"
    epoch: int = 0


class Notice(Record):
    id: str
    sender: str
    origin: str
    recipient: str
    kind: Literal["assigned", "dependency_ready", "work_available",
                  "shutdown_request", "shutdown_acknowledged", "shutdown_refused"]
    task_id: str | None = None
    epoch: int = 0
    request_id: str | None = None


class Shutdown(Record):
    request_id: str
    request_mail: str | None = None
    response_mail: str | None = None
    accepted: bool | None = None


class Mutation(Record):
    name: str
    args: dict
    content: str
    checkpoint_id: str


def text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string.")
    return value.strip()


def resolve(names: dict[str, str], owner: str) -> str:
    name = text(owner).casefold()
    for key, candidate in names.items():
        if key != LEAD and candidate.casefold() == name:
            return key
    raise ValueError("Owner must be a recruited teammate name.")


class WorkState(Record):
    team_id: str = Field(default_factory=lambda: uuid4().hex)
    next_id: int = 1
    items: dict[str, Item] = Field(default_factory=dict)
    pending: list[Notice] = Field(default_factory=list)
    calls: dict[str, dict[str, Mutation]] = Field(default_factory=dict)
    shutdown: dict[str, Shutdown] = Field(default_factory=dict)

    def blockers(self, row: Item) -> list[str]:
        return [key for key in row.blocked_by if self.items[key].status != "completed"]

    def eligible(self, key: str) -> bool:
        row = self.items.get(key)
        return bool(row and row.owner is None and row.status == "pending" and not self.blockers(row))

    def view(self, key: str, names: dict[str, str], *, brief: bool = False) -> dict:
        if not isinstance(key, str) or key not in self.items:
            raise ValueError("Use one existing task ID string.")
        row = self.items[key]
        result = {"id": key, "subject": row.subject, "status": row.status,
                  "owner": names[row.owner] if row.owner else None,
                  "unresolvedBlockers": self.blockers(row)}
        if not brief:
            result.update(description=row.description, blockedBy=row.blocked_by.copy(),
                          blocks=[k for k, other in self.items.items() if key in other.blocked_by],
                          availability_epoch=row.epoch)
        return result

    def validate_graph(self) -> None:
        graph = TopologicalSorter()
        for key, row in self.items.items():
            if not set(row.blocked_by) <= self.items.keys():
                raise ValueError("Unknown dependency.")
            graph.add(key, *row.blocked_by)
        try:
            graph.prepare()
        except CycleError as exc:
            raise ValueError("Dependency cycle is not allowed.") from exc

    def _dependencies(self, values: list[str]) -> list[str]:
        if not isinstance(values, list) or any(not isinstance(v, str) or v not in self.items for v in values):
            raise ValueError("blocked_by must be a list of existing task ID strings. Use [] for none.")
        return list(dict.fromkeys(values))

    def change(self, actor: str, names: dict[str, str], name: str, args: dict) -> str:
        """Apply one authorized mutation to a private draft."""
        if name == "TaskCreate":
            subject, description = text(args["subject"]), text(args["description"])
            deps = self._dependencies(args["blocked_by"])
            for key, row in self.items.items():
                if (row.subject, row.description, set(row.blocked_by)) == (subject, description, set(deps)):
                    return key
            key = str(self.next_id)
            self.items[key] = Item(subject=subject, description=description, blocked_by=deps)
            self.next_id += 1
            return key

        key = args["task_id"]
        if not isinstance(key, str) or key not in self.items:
            raise ValueError("Use one existing task ID string.")
        row = self.items[key]
        if name == "TaskAssign":
            if row.status != "pending":
                raise ValueError("Only pending work can be assigned.")
            row.owner = resolve(names, args["owner"])
        elif name == "TaskSetDependencies":
            if row.status != "pending" or row.owner is not None:
                raise ValueError("Only pending, unassigned work can change dependencies.")
            row.blocked_by = self._dependencies(args["blocked_by"])
            self.validate_graph()
        elif name == "TaskClaim":
            if not self.eligible(key):
                raise ValueError("Claim requires pending, unassigned, unblocked work.")
            row.owner, row.status = actor, "in_progress"
        elif row.owner != actor:
            raise ValueError("Only the assigned teammate may start or complete work.")
        elif self.blockers(row):
            raise ValueError("Task is blocked by unfinished dependencies.")
        elif name == "TaskStart" and row.status != "completed":
            row.status = "in_progress"
        elif name == "TaskComplete" and row.status != "pending":
            row.status = "completed"
        else:
            raise ValueError("Required transition: pending -> in_progress -> completed.")
        return key

    def edges(self, before: WorkState, names: dict[str, str], actor: str, origin: str) -> list[Notice]:
        notices = []
        for key, row in self.items.items():
            prior = before.items.get(key)
            if self.eligible(key) and not before.eligible(key):
                row.epoch += 1
                for peer in names:
                    if peer != LEAD:
                        notices.append(Notice(id=uuid4().hex, sender=actor, origin=origin, recipient=peer,
                                              kind="work_available", task_id=key, epoch=row.epoch))
            elif row.owner and prior and row.owner != prior.owner:
                # New work invalidates past consent. An outstanding request
                # still needs a refusal if the recipient now owns work.
                request = self.shutdown.get(row.owner)
                if request and request.accepted:
                    del self.shutdown[row.owner]
                if row.status == "pending":
                    notices.append(Notice(id=uuid4().hex, sender=actor, origin=origin, recipient=row.owner,
                                          kind="assigned", task_id=key))
            elif (row.owner and prior and row.status == "pending"
                  and before.blockers(prior) and not self.blockers(row)):
                notices.append(Notice(id=uuid4().hex, sender=actor, origin=origin, recipient=row.owner,
                                      kind="dependency_ready", task_id=key))
        return notices

    def current(self, notice: Notice) -> bool:
        if notice.request_id:
            peer = notice.sender if notice.recipient == LEAD else notice.recipient
            request = self.shutdown.get(peer)
            return bool(request and request.request_id == notice.request_id)
        row = self.items[notice.task_id]
        if notice.kind == "work_available":
            return self.eligible(notice.task_id) and row.epoch == notice.epoch
        return row.owner == notice.recipient and row.status == "pending" and (
            notice.kind == "assigned" or not self.blockers(row)
        )

    def unfinished(self, actor: str) -> bool:
        return any(row.owner == actor and row.status != "completed" for row in self.items.values())
