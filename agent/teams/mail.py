"""Ordered team mail and visibility of directed messages and reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage

from agent.execution.steering import STEERING_NAMESPACE
from agent.teams.messages import TEAM_MAIL_ID_PREFIX
from agent.teams.registry import LEAD, Teammate, TeamRegistry

MailKind = Literal["message", "work", "result"]
EVERYONE = "everyone"
HUMAN = "You"
READ_BEFORE_REPLY = "Message not sent: new incoming mail from this recipient is pending."


def visible_in_chat(entry: dict, following: dict | None) -> bool:
    if entry.get("kind", "message") != "result":
        return entry.get("kind", "message") == "message"
    # return_final stages the Lead copy immediately before the same prose
    # addressed to a peer. Keep the peer's reply link and show it only once.
    return not (following and following.get("answers_peer") and not following.get("tool_call_id")
                and following["origin"] == entry["origin"] and following["sender_key"] == entry["sender_key"]
                and following["content"] == entry["content"])


@dataclass(slots=True, kw_only=True)
class DeliveryState:
    state: Literal["pending", "accepted", "presented", "board-only", "discarded"] = "pending"
    input_id: str | None = None
    receipt: str | None = None
    invocation: str | None = None
    delivery_failed: bool = False


@dataclass(slots=True)
class TeamMessage(DeliveryState):
    id: str
    sequence: int
    sender: str
    recipient: str
    content: str
    created_at: datetime
    origin: str
    sender_key: str
    recipient_key: str
    human_body: str | None = None
    deliveries: dict[str, HumanDelivery] = field(default_factory=dict)
    kind: MailKind = "message"
    reply_to: str | None = None
    answers_peer: bool = False
    tool_call_id: str | None = None
    progress: bool = False
    attachments: list[dict[str, str]] = field(default_factory=list)

    @property
    def delivery(self) -> DeliveryState:
        return self

    def input(self) -> HumanMessage:
        if self.kind != "message":
            label = "Assignment result" if self.kind == "result" else "Shared work"
            return HumanMessage(id=f"{TEAM_MAIL_ID_PREFIX}{uuid4().hex}",
                                content=f"{label} from {self.sender}:\n{self.content}",
                                additional_kwargs={STEERING_NAMESPACE: ""})
        guidance = ""
        if self.answers_peer or (self.reply_to and LEAD not in (self.sender_key, self.recipient_key)):
            guidance = ("This answers your earlier message. Report the outcome in your final answer to Lead. "
                        "Do not message back unless the assignment requires further work.\n")
        return HumanMessage(
            id=f"{TEAM_MAIL_ID_PREFIX}{uuid4().hex}",
            content=f"Team message #{self.sequence} from {self.sender} (sent {self.created_at.isoformat()}):\n{guidance}{self.content}",
            additional_kwargs={STEERING_NAMESPACE: ""},
        )

    def confirmation(self) -> str:
        status = "queued" if self.state == "pending" else self.state
        return f"Message #{self.sequence} ({self.id}) for {self.recipient}: {status}."


@dataclass(slots=True)
class HumanDelivery(DeliveryState):
    recipient: str


@dataclass(slots=True)
class HumanInboxEntry:
    """One recipient's reference to a shared human board entry."""

    message: TeamMessage
    delivery: HumanDelivery

    @property
    def id(self) -> str:
        return self.message.id

    @property
    def sequence(self) -> int:
        return self.message.sequence

    @property
    def sender_key(self) -> str:
        return self.message.sender_key

    def input(self) -> HumanMessage:
        metadata = {STEERING_NAMESPACE: "", "mira_team_sender": "human"}
        if self.message.attachments:
            metadata["mira_mcp_attachments"] = self.message.attachments
        return HumanMessage(
            id=f"{TEAM_MAIL_ID_PREFIX}{uuid4().hex}",
            content=f"Team message #{self.message.sequence} from the human user:\n{self.message.human_body}",
            additional_kwargs=metadata,
        )


InboxEntry = TeamMessage | HumanInboxEntry


class TeamMail:
    """Serialize publication and freshness checks on the owning event loop."""

    def __init__(self, registry: TeamRegistry, save: Callable[[], None],
                 receipts_changed: Callable[[set[int]], None]) -> None:
        self.registry = registry
        self._save = save
        self._receipts_changed = receipts_changed
        self._first_active = 0
        self._board: list[TeamMessage] = []
        self._inboxes: dict[str, dict[str, InboxEntry]] = {}
        self._duplicates: dict[tuple[str, str, str, str, str, str | None], TeamMessage] = {}
        self._superseded_inputs: set[str] = set()
        self._waits: dict[str, int] = {}

    def waiting(self, member: Teammate, active: bool) -> None:
        """Scope repeated status reports to the lifetime of a human request."""
        if active:
            self._waits[member.id] = len(self._board)
        else:
            self._waits.pop(member.id, None)

    @property
    def board(self) -> tuple[TeamMessage, ...]:
        return tuple(self._board)

    def entries(self, sequence: int | None = None) -> Iterator[dict]:
        """Read ordered mail, optionally limited to one publication."""
        entries = self._board if sequence is None else self._board[sequence - 1:sequence]
        for mail in entries:
            yield {**asdict(mail), "created_at": mail.created_at.isoformat()}

    def public_entry(self, sequence: int) -> dict | None:
        if not 0 < sequence <= len(self._board):
            return None
        entry = next(self.entries(sequence))
        following = next(self.entries(sequence + 1), None) if entry["kind"] == "result" else None
        if not visible_in_chat(entry, following):
            return None
        return {**entry, "historical": sequence <= self._first_active}

    def snapshot(self, *, disband: bool = False) -> dict:
        board = list(self.entries())
        superseded = self._superseded_inputs.copy()
        if disband:
            for entry in board[self._first_active:]:
                for receipt in entry["deliveries"].values() if entry["deliveries"] else (entry,):
                    if receipt["state"] in {"accepted", "pending"}:
                        receipt["state"] = "discarded"
                        if receipt["input_id"] is not None:
                            superseded.add(receipt["input_id"])
        return {
            "board": board,
            "first_active": len(board) if disband else self._first_active,
            "superseded_inputs": sorted(superseded),
        }

    def restore(self, state: dict) -> None:
        self._first_active = state.get("first_active", 0)
        self._superseded_inputs.update(state.get("superseded_inputs", ()))
        for item in state.get("board", ()):
            mail = TeamMessage(**{
                **item, "created_at": datetime.fromisoformat(item["created_at"]),
                "deliveries": {key: HumanDelivery(**value) for key, value in item.get("deliveries", {}).items()},
            })
            self._board.append(mail)
            if mail.sequence <= self._first_active:
                continue
            if mail.deliveries:
                for key, delivery in mail.deliveries.items():
                    self._restore_inbox(key, HumanInboxEntry(mail, delivery))
            else:
                self._duplicates[mail.sender_key, mail.recipient_key, mail.origin, mail.kind, mail.content, mail.reply_to] = mail
                self._restore_inbox(mail.recipient_key, mail)

    def _restore_inbox(self, key: str, mail: InboxEntry) -> None:
        delivery = mail.delivery
        if delivery.state in {"pending", "accepted"}:
            delivery.state = "pending"
            self._inboxes.setdefault(key, {})[mail.id] = mail

    def disband(self) -> None:
        for inbox in self._inboxes.values():
            for mail in inbox.values():
                delivery = mail.delivery
                delivery.state = "discarded"
                if delivery.input_id is not None:
                    self._superseded_inputs.add(delivery.input_id)
        self._inboxes.clear()
        self._duplicates.clear()
        self._first_active = len(self._board)

    @property
    def suppressed_inputs(self) -> frozenset[str]:
        return frozenset(self._superseded_inputs)

    @contextmanager
    def publication_batch(self, *, save_work: bool = False):
        """Stage directed entries and save them with the caller's state before dispatch."""
        published = []
        try:
            yield published
            if published or save_work:
                self._save()
        except BaseException:
            for mail in reversed(published):
                self._board.pop()
                del self._duplicates[mail.sender_key, mail.recipient_key, mail.origin, mail.kind, mail.content, mail.reply_to]
                self._inboxes.get(mail.recipient_key, {}).pop(mail.id, None)
            raise

    def steering_ids(self, member: Teammate, turn_id: str) -> set[str]:
        """Peer steering only. Wake inputs and explicit human instructions are boundaries."""
        return {mail.receipt for mail in self._board[self._first_active:]
                if mail.recipient_key == member.id and mail.invocation == turn_id and mail.receipt}

    def has_reply(self, member: Teammate | None, turn_id: str) -> bool:
        """A directed report or public answer already sent in this turn wins."""
        sender, targets = (member.id, (LEAD,)) if member else (LEAD, (HUMAN, EVERYONE))
        return any(m.origin == turn_id and m.sender_key == sender and m.recipient_key in targets
                   and m.kind != "work" for m in self._board[self._first_active:])

    def _peer_request(self, member: Teammate, turn_id: str) -> TeamMessage | None:
        """Only a single peer's presented messages can safely receive a prose reply."""
        request = None
        for mail in self._board[self._first_active:]:
            receipt = mail.deliveries.get(member.id)
            if receipt and receipt.invocation == turn_id:
                return None
            if mail.recipient_key != member.id or mail.invocation != turn_id or mail.state != "presented":
                continue
            if (mail.kind != "message" or mail.sender_key == LEAD or mail.answers_peer or mail.reply_to
                    or (request and request.sender_key != mail.sender_key)):
                return None
            request = mail
        if request is None:
            return None
        if any(m.origin == turn_id and m.recipient_key == request.sender_key and m.sender_key == member.id
               for m in self._board[self._first_active:]):
            return None
        if any(m.sender_key == request.sender_key for m in self._inboxes.get(member.id, {}).values()):
            return None  # A newer message from this peer still needs to be read.
        return request

    def return_final(self, member: Teammate | None, turn_id: str, text: str, *,
                     allow_peer: bool = False, progress: bool = False) -> list[TeamMessage]:
        """Persist the report and any fallback together before either can wake a recipient."""
        with self.publication_batch() as published:
            if member is None:
                self.stage(published, None, turn_id, HUMAN, text, publication=True).progress = progress
            else:
                self.stage(published, member, turn_id, LEAD, text, kind="result")
                if allow_peer and (request := self._peer_request(member, turn_id)):
                    self.stage(published, member, turn_id, request.sender, text)
        return published

    def commit(
        self, sender: Teammate | None, origin: str, recipient: str, content: str,
        *, reply_to: int | None = None, tool_call_id: str | None = None,
    ) -> tuple[TeamMessage, bool]:
        with self.publication_batch() as published:
            mail = self.stage(published, sender, origin, recipient, content, reply_to=reply_to)
            if published:
                mail.tool_call_id = tool_call_id
        return mail, bool(published)

    def stage(
        self, published: list[TeamMessage], sender: Teammate | None, origin: str, recipient: str, content: str,
        *, kind: MailKind = "message", publication: bool = False,
        reply_to: int | None = None,
    ) -> TeamMessage:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message must not be empty.")
        if not isinstance(recipient, str):
            raise ValueError("Specify a named team recipient.")
        name = recipient.strip().casefold()
        sender_key = sender.id if sender else LEAD
        sender_name = sender.name if sender else LEAD
        if name == sender_name.casefold():
            raise ValueError("Choose another recipient.")
        if publication:
            target_key = target_name = HUMAN
        elif name == LEAD.casefold():
            target_key = target_name = LEAD
        elif member := self.registry.resolve(name):
            target_key, target_name = member.id, member.name
        else:
            names = [LEAD] if sender else []
            names.extend(peer.name for peer in self.registry.members if peer.id != sender_key)
            if not names:
                raise ValueError("No recipients available. Recruit a teammate first.")
            raise ValueError(f"Unknown recipient. Send one message per recipient: {', '.join(names)}.")

        # No await or callbacks between the unread check and publication.
        # A returned result is bound to the previous assignment, not a reply to queued mail.
        if kind != "result" and not publication and any(
            mail.sender_key == target_key for mail in self._inboxes.get(sender_key, {}).values()
        ):
            raise ValueError(READ_BEFORE_REPLY)
        parent = None
        answers_peer = False
        if reply_to is not None:
            if type(reply_to) is not int or not self._first_active < reply_to <= len(self._board):
                raise ValueError("Use the number of a team message you received from this recipient.")
            source = self._board[reply_to - 1]
            if (source.sender_key != target_key or source.recipient_key != sender_key
                    or source.kind != "message" or source.state != "presented" or source.deliveries):
                raise ValueError(f"Message #{reply_to} was not presented to you from {target_name}.")
            parent = source.id
        if sender and target_key != LEAD and kind == "message":
            # A response may answer several messages. Never guess the last one.
            candidates = [m.id for m in self._board[self._first_active:]
                          if m.sender_key == target_key and m.recipient_key == sender_key
                          and m.kind == "message" and m.state == "presented" and m.invocation == origin]
            answers_peer = bool(parent or candidates)
            if not parent and len(candidates) == 1:
                parent = candidates[0]
        identity = sender_key, target_key, origin, kind, content, parent
        if previous := self._duplicates.get(identity):
            return previous
        if self._waits and sender and target_key == LEAD and kind != "work" and not parent:
            # A fresh question from Lead or a changed report permits another update.
            for previous in reversed(self._board[max(self._waits.values()):]):
                if previous.sender_key == LEAD and previous.recipient_key == sender_key:
                    break
                if previous.sender_key == sender_key and previous.recipient_key == LEAD:
                    if previous.kind == kind and previous.content == content and not previous.reply_to:
                        return previous
                    break
        mail = TeamMessage(
            uuid4().hex, len(self._board) + 1,
            sender_name, target_name, content, datetime.now(timezone.utc),
            origin, sender_key, target_key, kind=kind, reply_to=parent, answers_peer=answers_peer,
        )
        if publication:
            mail.state = "board-only"
        else:
            self._inboxes.setdefault(target_key, {})[mail.id] = mail
        self._board.append(mail)
        self._duplicates[identity] = mail
        published.append(mail)
        return mail

    def commit_human(self, text: str, body: str, targets: dict[str, str], *, everyone: bool,
                     attachments: list[dict[str, str]] | None = None) -> TeamMessage:
        mail = TeamMessage(
            uuid4().hex, len(self._board) + 1, HUMAN,
            EVERYONE if everyone else ", ".join(targets.values()), text, datetime.now(timezone.utc),
            "human", "human", "", human_body=body, attachments=attachments or [],
            deliveries={key: HumanDelivery(name) for key, name in targets.items()},
        )
        self._board.append(mail)
        for key, delivery in mail.deliveries.items():
            self._inboxes.setdefault(key, {})[mail.id] = HumanInboxEntry(mail, delivery)
        try:
            self._save()
        except OSError:
            self._board.pop()
            for key in targets:
                self._inboxes[key].pop(mail.id)
            raise
        return mail

    def pending(self, recipient_key: str) -> list[InboxEntry]:
        return [mail for mail in self._inboxes.get(recipient_key, {}).values()
                if mail.delivery.state == "pending"]

    def unread_count(self, recipient_key: str) -> int:
        return len(self._inboxes.get(recipient_key, ()))

    def automatic_batch(self, recipient_key: str) -> list[InboxEntry]:
        batch = self.pending(recipient_key)
        return batch if not any(mail.delivery.delivery_failed for mail in batch) else []

    def accept(self, mail: InboxEntry, input_id: str, *, invocation: str | None = None) -> None:
        delivery = mail.delivery
        if delivery.input_id is not None:
            self._superseded_inputs.add(delivery.input_id)
        delivery.state, delivery.input_id = "accepted", input_id
        delivery.receipt = input_id if invocation is not None else None
        delivery.invocation = invocation
        self._save()
        self._receipts_changed({mail.sequence})

    def bind_invocation(self, recipient_key: str, invocation: str) -> None:
        changed = False
        for mail in self._inboxes.get(recipient_key, {}).values():
            delivery = mail.delivery
            if delivery.state == "accepted" and delivery.invocation is None:
                delivery.invocation = invocation
                changed = True
        if changed:
            self._save()

    def model_input(self, recipient_key: str, messages: Sequence[BaseMessage]) -> list[BaseMessage]:
        """Count actual presentation in FIFO order, even when context is trimmed."""
        ids = {message.id for message in messages if isinstance(message, HumanMessage)}
        inbox = self._inboxes.get(recipient_key, {})
        blocked = False
        presented = []
        deferred_ids = set()
        for mail in tuple(inbox.values()):
            delivery = mail.delivery
            if not blocked and delivery.state == "accepted" and delivery.input_id in ids:
                presented.append((mail, delivery.delivery_failed))
                delivery.state = "presented"
                delivery.delivery_failed = False
            else:
                blocked = True
                if delivery.input_id is not None:
                    deferred_ids.add(delivery.input_id)
        if presented:
            try:
                self._save()
            except OSError:
                for mail, delivery_failed in presented:
                    mail.delivery.state = "accepted"
                    mail.delivery.delivery_failed = delivery_failed
                raise
            for mail, _ in presented:
                del inbox[mail.id]
            self._receipts_changed({mail.sequence for mail, _ in presented})
        return [
            message for message in messages
            if message.id not in deferred_ids and message.id not in self._superseded_inputs
        ]

    def settle(self, recipient_key: str, *, failed: bool = False) -> bool:
        # A receipt can be incorporated into graph state without surviving to
        # model input. Only presentation removes the reference from the inbox.
        changed = set()
        newly_failed = False
        for mail in self._inboxes.get(recipient_key, {}).values():
            delivery = mail.delivery
            if delivery.state != "accepted":
                continue
            changed.add(mail.sequence)
            delivery.state = "pending"
            if failed and not delivery.delivery_failed:
                delivery.delivery_failed = newly_failed = True
        if changed:
            self._save()
            self._receipts_changed(changed)
        return newly_failed
