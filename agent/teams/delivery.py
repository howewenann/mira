"""Deliver a team's mail through its existing MIRA sessions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable
from contextlib import suppress
from contextvars import Context
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage

from agent.teams.approvals import PendingWrites
from agent.teams.mail import EVERYONE, InboxEntry, TeamMail, TeamMessage
from agent.teams.messages import TEAM_COORDINATION_RESPONSES
from agent.teams.registry import ACTIVE, LEAD, TeamRegistry, Teammate
from agent.teams.work_registry import WorkRegistry
from agent.teams.work_store import check_checkpoint, read_work, with_work
from core.execution.recovery import RecoveryError
from core.interface.events import RuntimeEvent
from session.context import append_event, compact_line, update_title
from session.store import write_json_atomically

if TYPE_CHECKING:
    from langgraph.prebuilt import ToolRuntime
    from langgraph.runtime import Runtime

    from agent.teams.sessions import LocalTurn
    from agent.teams.work import WorkState
    from core.application.session import MiraSession


class TeamTransport(Protocol):
    """Operations needed by delivery. Local SDK and inspection APIs stay separate."""

    registry: TeamRegistry

    @property
    def accepting(self) -> bool: ...

    def recruited_members(self) -> tuple[Teammate, ...]: ...
    def wake(self, member: Teammate, messages: tuple[HumanMessage, ...]) -> bool: ...
    def activate(self, member: Teammate) -> None: ...
    def failed_run(self, member: Teammate) -> bool: ...
    def recovery_status(self, member: Teammate) -> str | None: ...
    def recovery_ready(self, member: Teammate) -> bool: ...
    def snapshot(self) -> list[dict]: ...
    def archive(self) -> list[dict]: ...
    async def restore(self, saved: list[dict], work: WorkState) -> None: ...
    def begin_close(self) -> None: ...
    async def close(self, *, persist: bool) -> None: ...


class TeamDelivery:
    """One event-loop owner for routing, the Lead timer, and delivery receipts."""

    def __init__(self, path: Path, transport: TeamTransport) -> None:
        self.path = path
        self.transport = transport
        self.registry = transport.registry
        self.mail = TeamMail(self.registry, self.save, self._receipts_changed)
        self.work = WorkRegistry(self)
        self.writes = PendingWrites()
        self._recovery_mail: dict[str, list[InboxEntry]] = {}
        self._missed_input: set[str] = set()
        self.enabled = True
        self.restoring = False
        self.main: MiraSession | None = None
        self._active: dict[str, LocalTurn] = {}
        self._explicit_turns: set[str] = set()
        self._main_timer: asyncio.TimerHandle | None = None
        self._main_job: asyncio.Task | None = None
        self._call_later = asyncio.get_running_loop().call_later
        self._private_turns: dict[str, str] = {}
        self._notices: list[dict] = []
        self._main_execution: dict = {}
        self._settled_board: list[dict] = []
        self._review_available = False
        self._pending_synthesis: TeamMessage | None = None
        self.lead_request_id: str | None = None
        self._archived_members: list[dict] = []
        self._armed = True
        self._main_stopped = False
        self._stopped_turn_id = None
        self._closed = False
        self._closing_task: asyncio.Task | None = None
        self._change_pending = False
        self._changed_receipts: set[int] = set()

    @staticmethod
    def read(path: Path) -> dict:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError as exc:
            raise RecoveryError(f"Cannot recover invalid team.json: {exc}") from exc
        if not isinstance(saved, dict) or saved.get("version") not in (1, 2):
            raise ValueError("Unsupported team state version.")
        if saved["version"] == 2 or "work" in saved or "checksum" in saved:
            read_work(saved, path.parent.name)
        else:
            _restore_team_identities(saved)
        return saved

    @property
    def accepting(self) -> bool:
        return self.enabled and self.transport.accepting and not self.restoring

    def recruited_members(self) -> tuple[Teammate, ...]:
        return self.transport.recruited_members()

    def teammate_names(self) -> tuple[str, ...]:
        return (LEAD, *(member.name for member in self.transport.recruited_members()))

    def lead_status(self) -> str:
        if self.main.runtime_state != "ready":
            return self.main.runtime_state
        if self.main.pending_recovery == "interaction":
            return "waiting"
        last_status = self._main_execution.get("status")
        if last_status in {"error", "interrupted", "stopped"}:
            return last_status
        return "waiting_for_teammates" if self._working() else "idle"

    def _working(self) -> bool:
        return any(member.status in ACTIVE for member in self.registry.members)

    def can_request_shutdown(self) -> bool:
        """Keep graceful disband available on human-led turns, out of automatic synthesis."""
        if LEAD not in self._explicit_turns or self._working():
            return False
        for member in self.recruited_members():
            request = self.work.state.shutdown.get(member.id)
            if member.status == "waiting" or member.deferred_task:
                continue
            if request is None or request.accepted is False:
                return True
        return False

    def recruitment_indices(self) -> dict[str, int]:
        return {
            **{member["id"]: member["recruitment_index"] for member in self._archived_members},
            **{member.id: member.recruitment_index for member in self.registry.members},
        }

    async def restore(self, saved: dict) -> None:
        self.mail.restore(saved.get("mail", {}))
        self._archived_members = saved.get("archived_members", [])
        if not saved.get("enabled"):
            return
        self._armed = False
        self.work.state = read_work(saved, self.main.id)
        self._private_turns = saved.get("private_turns", {})
        if "private_turns" not in saved:
            # Older teams kept all finals private, including interrupted turns.
            self._private_turns = {item["member"]["id"]: item["member"].get("turn_id") or ""
                                   for item in saved["members"]}
            self._private_turns[LEAD] = saved["main_execution"].get("turn_id") or ""
        self._notices = saved["notices"]
        self._main_execution = saved["main_execution"]
        if self._main_execution.get("status") == "running":
            self._main_execution["status"] = "interrupted"
        await self.transport.restore(saved["members"], self.work.state)
        self._settled_board = self.work.board()
        await check_checkpoint(self.main, LEAD, self.work.state)
        self.writes.restore(LEAD, self.main.recovery)
        if self.main.recovery is not None and not self.main.recovery["incomplete"]:
            self._main_execution["status"] = "waiting"
        self.restoring = False
        for member in self.transport.recruited_members():
            if member.status in {"interrupted", "waiting"}:
                self._public_lifecycle(member, member.status)
        self.save()

    def save(self) -> None:
        if not self.restoring:
            write_json_atomically(self.path, self._snapshot())
            if not self._closed and not self._change_pending:
                self._change_pending = True
                asyncio.get_running_loop().call_soon(self._notify_change, context=Context())

    def _notify_change(self) -> None:
        self._change_pending = False
        sequences = tuple(sorted(self._changed_receipts))
        self._changed_receipts.clear()
        if not self._closed:
            self.emit("changed", {"receipts": sequences})

    def _receipts_changed(self, sequences: set[int]) -> None:
        self._changed_receipts.update(sequences)

    def emit(self, state: str, detail: dict | None = None) -> None:
        if self.main is not None:
            self.main.frontend.emit(RuntimeEvent(kind="team_view", state=state, session_id=self.main.id,
                                                 detail=detail))

    def _published(self, mail: TeamMessage) -> None:
        event = {"type": "team_message", "message_id": mail.id, "created_at": mail.created_at.isoformat()}
        if mail.origin == "human":
            event["metadata"] = {"human_preview": compact_line(mail.human_body or mail.content)[:160]}
        self.record_public(event)
        self.emit("published", {"message_id": mail.id, "sequence": mail.sequence})

    def record_public(self, event: dict) -> dict:
        stored = append_event(self.main.record, event)
        if event.get("metadata", {}).get("human_preview"):
            update_title(self.main.record)
        # The board is already durable. Replay can merge an entry even if its
        # optional transcript reference could not be saved.
        with suppress(OSError):
            self.main.store.save(self.main.record)
        return stored

    def public_notice(self, member_id: str, text: str, **metadata) -> dict:
        stored = self.record_public({"type": "info", "text": text,
                                     "metadata": {"team_member_id": member_id, **metadata}})
        if not self._closed:
            self.emit("notice", stored.copy())
        return stored

    def settle_request(self, event_id: int, request_id: str, member: Teammate | None, answered: bool) -> None:
        member_id = member.id if member else LEAD
        name = member.name if member else LEAD
        # Saving normalizes the transcript and replaces the appended event.
        for event in self.main.record["events"]:
            if event["id"] != event_id:
                continue
            metadata = event.get("metadata", {})
            if (metadata.get("request_id") != request_id or metadata.get("team_member_id") != member_id
                    or "waiting" not in metadata):
                return
            status = "answered" if answered else "closed"
            event["text"] = f"{name}'s request was {status}."
            event["metadata"] = {key: value for key, value in metadata.items() if key != "waiting"}
            with suppress(OSError):
                self.main.store.save(self.main.record)
            self.emit("notice", event.copy())
            return

    def _public_lifecycle(self, member: Teammate, status: str) -> None:
        messages = {
            "error": f"{member.name}'s execution failed.",
            "stopped": f"{member.name} was stopped.",
            "interrupted": f"{member.name}'s execution was interrupted.",
            "waiting": f"{member.name} has a checkpoint awaiting input.",
        }
        if status not in messages:
            return
        key = f"{member.id}:{member.run_id}:{status}"
        if not any(event.get("metadata", {}).get("team_lifecycle") == key for event in self.main.record["events"]):
            pending = self.transport.recovery_status(member)
            recovery = " Open the Inspector to recover." if pending and pending != "none" else ""
            self.public_notice(member.id, messages[status] + recovery, team_lifecycle=key)

    def mode_changed(self, enabled: bool) -> None:
        text = ("Team mode enabled." if enabled else
                "Team disbanded. Undelivered messages discarded. Public history retained.")
        event = self.record_public({"type": "info", "text": text, "metadata": {"team_mode": enabled}})
        self.emit("enabled" if enabled else "disbanded", event.copy())

    def _snapshot(self, *, disband: bool = False) -> dict:
        snapshot = {
            "version": 1, "enabled": self.enabled, "waiting": self.enabled and self._working(),
            "private_turns": self._private_turns,
            "main_execution": self._main_execution, "notices": self._notices,
            "members": self.transport.snapshot() if self.enabled else [],
            "archived_members": self._archived_members, "mail": self.mail.snapshot(),
        }
        if self.enabled and not disband:
            return with_work(snapshot, self.work.state, self.path.parent.name)
        return snapshot

    def send(self, member: Teammate | None, origin: str, recipient: str, message: str, *,
             reply_to: int | None = None, tool_call_id: str | None = None) -> str:
        if self._closed:
            raise ValueError("Team is closed.")
        mail, created = self.mail.commit(member, origin, recipient, message,
                                         reply_to=reply_to, tool_call_id=tool_call_id)
        detail = self.deliver(mail) if created else ""
        peer = self.registry.by_id(mail.recipient_key)
        if peer and mail.state == "pending" and peer.status in {"stopped", "interrupted", "error", "waiting"}:
            detail += f" {peer.name} is {peer.status}. Message queued until the teammate resumes."
        prefix = "" if created else "Identical message already recorded. "
        return prefix + mail.confirmation() + detail

    def deliver(self, mail: TeamMessage) -> str:
        if mail.kind == "message" or (mail.kind == "result" and self.mail.public_entry(mail.sequence)):
            self._published(mail)
        else:
            self.emit("internal_mail", {"message_id": mail.id, "sequence": mail.sequence})
        detail = ""
        if mail.state != "board-only":
            if mail.recipient_key == LEAD and mail.kind == "message":
                self._main_stopped = False
            try:
                self._dispatch(mail.recipient_key)
            except OSError:
                self.emit("delivery_pending")
                detail = " Delivery setup could not be saved."
        return detail

    def send_human(self, text: str, body: str, names: list[str]) -> Awaitable[None] | None:
        if self._closed or not self.enabled:
            raise RuntimeError("The team is unavailable.")
        if not body.strip():
            raise ValueError("Add a message after the team addresses.")
        targets = {}
        roster = {member.name.casefold(): member for member in self.transport.recruited_members()}
        for name in names:
            if name == LEAD.casefold():
                targets[LEAD] = LEAD
            elif name == EVERYONE:
                targets[LEAD] = LEAD
                targets.update((member.id, member.name) for member in roster.values())
            elif member := roster.get(name):
                targets[member.id] = member.name
            else:
                raise ValueError(f"Unknown team recipient @{name}.")

        session = self.main
        direct_main = LEAD in targets and session.runtime_state == "ready"
        if LEAD in targets:
            if session.pending_recovery != "none":
                raise RuntimeError("Recover Lead's pending checkpoint before addressing Lead.")
            if (session._transitioning or session.application._runtime_transition or session.agent is None
                    or session.runtime_state not in {"ready", "running"}
                    or any(session.mode.get(flag) for flag in ("planning", "goal_staging"))):
                raise RuntimeError("Lead is unavailable for team messages right now.")

        manager = session.application.mcp_manager
        attachments = manager.attachments_from_text(body) if manager else []
        mail = self.mail.commit_human(text, body, targets, everyone=EVERYONE in names, attachments=attachments)
        self._published(mail)
        self._armed = True
        for key in targets:
            if key == LEAD:
                self._main_stopped = False
                if direct_main:
                    self._cancel_main_timer()
                    continue
            try:
                self._dispatch(key, explicit=True)
            except OSError:
                self.emit("delivery_pending")
        return self._prompt_main(body) if direct_main else None

    async def _prompt_main(self, body: str) -> None:
        # Take the normal prompt path on the same session and checkpoint.
        session = self.main
        if (self._closed or session.runtime_state != "ready" or session.pending_recovery != "none"
                or session._transitioning or session.application._runtime_transition):
            self._dispatch(LEAD, explicit=True)
            return
        batch = self.mail.pending(LEAD)
        if not batch:
            return
        messages = tuple(mail.input() for mail in batch)
        try:
            self._accept_batch(batch, messages)
        except OSError:
            with suppress(OSError):
                self.mail.settle(LEAD, failed=True)
            raise
        await session.prompt(body, record_user=False, prepared_messages=list(messages))

    def execution(self, member: Teammate | None, runtime: Runtime | ToolRuntime) -> str | None:
        """Return the verified turn ID only for a trusted local root invocation."""
        if self._closed or not self.enabled or (member and self.registry.by_id(member.id) is not member):
            return None
        turn = self._active.get(member.id if member else LEAD)
        return turn.id if turn and turn.matches(self, member, runtime) else None

    def steering_ready(self, session: MiraSession, turn: LocalTurn) -> None:
        if self._closed:
            turn.router.suppressed_inputs = self.mail.suppressed_inputs
            return
        if session is self.main and (session.mode.get("planning") or session.mode.get("goal_staging")):
            self._active.pop(LEAD, None)
            return
        key = session._team.member.id if session._team.member else LEAD
        self._active[key] = turn
        if session.recovery and (pending := self.mail.pending(key)):
            self._recovery_mail[key] = pending
        self.mail.bind_invocation(key, session.mode["turn_id"])
        if key == LEAD:
            self._cancel_main_timer()
        # The Inspector may already be open when this turn becomes steerable.
        self.emit("member_changed", {"member_id": key})
        self._dispatch(key)

    def turn_started(self, session: MiraSession, *, automatic: bool) -> None:
        if self._closed:
            return
        key = session._team.member.id if session._team.member else LEAD
        explicit = not automatic and not (session.mode.get("planning") or session.mode.get("goal_staging"))
        if session is self.main:
            self._pending_synthesis = None
            self._main_execution = {"turn_id": session.mode["turn_id"], "status": "running"}
            self.save()
        if explicit:
            self.start_explicit_action(key)

    def start_explicit_action(self, key: str) -> None:
        """Enable delivery for a user assignment, including an inline Plan handoff."""
        if self._closed:
            return
        self._armed = True
        self._explicit_turns.add(key)
        if key == LEAD:
            self._main_stopped = False
            self._review_available = True
            for member in self.registry.members:
                self._dispatch(member.id, explicit=True)

    def main_stopping(self) -> None:
        self._main_stopped = True
        self._stopped_turn_id = self.main.mode["turn_id"]
        self._cancel_main_timer()

    def main_abandoned(self, turn_id: str) -> None:
        self.writes.release(LEAD)
        """Settle a discovered Lead execution without scheduling a team wake."""
        self.main_stopping()
        self._main_execution = {"turn_id": turn_id, "status": "stopped"}
        self.save()

    def mark_private(self, key: str, turn_id: str) -> None:
        self._private_turns[key] = turn_id
        self.save()

    def _return_final(self, session: MiraSession, final: str, *, automatic: bool) -> None:
        member = session._team.member
        key = member.id if member else LEAD
        turn_id = session.mode["turn_id"]
        if self.mail.has_reply(member, turn_id):
            return
        # Older checkpoints may still produce a standalone coordination signal.
        # Keep it out of Chat without giving it any control over execution.
        if not final or final in TEAM_COORDINATION_RESPONSES:
            return
        if self._private_turns.get(key) == turn_id:
            self.public_notice(key, f"{member.name if member else LEAD} replied privately. Open the Inspector.")
            return
        progress = member is None and (self._working() or bool(self.mail.unread_count(LEAD)))
        for mail in self.mail.return_final(member, turn_id, final, allow_peer=automatic, progress=progress):
            if automatic and progress and not self.mail.unread_count(LEAD):
                # A teammate may explicitly report before its native run returns.
                # Only consider executions whose report this Lead turn consumed.
                reported = {(m.sender_key, m.origin) for m in self.mail.board
                            if m.recipient_key == LEAD and m.kind != "work"
                            and m.invocation == turn_id and m.state == "presented"}
                if reported and all((m.id, m.turn_id) in reported for m in self.registry.members
                                    if m.status in ACTIVE):
                    self._pending_synthesis = mail
            self.deliver(mail)

    def turn_finished(self, session: MiraSession, final_text: str | None, error, *, automatic: bool) -> None:
        key = session._team.member.id if session._team.member else LEAD
        self._explicit_turns.discard(key)
        self.writes.release(key)
        self._recovery_mail.pop(key, None)
        self._missed_input.discard(key)
        was_active = self._active.pop(key, None) is not None
        if was_active and self.enabled and not self._closed and error is None and final_text:
            self._return_final(session, final_text.strip(), automatic=automatic)
        if key == LEAD and self.enabled:
            failed = automatic and not isinstance(error, asyncio.CancelledError) and session.recovery is None
            if self.mail.settle(key, failed=failed):
                self._notice(None, "delivery_pending")
            if isinstance(error, asyncio.CancelledError):
                outcome = "stopped" if self._stopped_turn_id == session.mode["turn_id"] else "interrupted"
            elif error is not None and session.recovery is not None and not session.recovery["incomplete"]:
                outcome = "waiting"
            else:
                outcome = "error" if error is not None else "completed"
            self._main_execution = {"turn_id": session.mode["turn_id"], "status": outcome}
            self.save()
            self.main_available()

    def teammate_finished(self, member: Teammate, wake_messages: tuple[HumanMessage, ...]) -> None:
        failed = member.status == "error" or (member.status == "idle" and bool(wake_messages))
        unread = self.mail.settle(member.id, failed=failed)
        if self._closed:
            return
        self._notice(member, member.status)
        if unread:
            self._notice(member, "delivery_pending")
        if member.status == "idle":
            self._dispatch(member.id)
        if self._pending_synthesis and not self._working():
            candidate, self._pending_synthesis = self._pending_synthesis, None
            if (self.mail.board[-1] is candidate and not self.mail.unread_count(LEAD)
                    and all(m.status == "idle" and not self.mail.unread_count(m.id)
                            for m in self.registry.members)):
                candidate.progress = False
                self._receipts_changed({candidate.sequence})
                self.save()
        self.main_available()

    def pause_review(self) -> None:
        """Respect the middleware's decision to pause until new input arrives."""
        self._review_available = False

    def _idle_board(self) -> list[dict]:
        if self._main_execution.get("status") != "completed" or not self.work.state.items:
            return []
        if any(m.status != "idle" or self.mail.unread_count(m.id) for m in self.registry.members):
            return []
        rows = self.work.board()
        return rows if rows != self._settled_board else []

    def model_input(self, member: Teammate | None, messages: list[BaseMessage]) -> list[BaseMessage]:
        key = member.id if member else LEAD
        messages = self.mail.model_input(key, messages)
        if pending := self._recovery_mail.get(key):
            if all(entry.delivery.state == "presented" for entry in pending):
                del self._recovery_mail[key]
            elif key in self._missed_input:
                raise RecoveryError("Recovery mail did not reach model input. Execution stopped before further work.")
            else:
                # Resuming a model node skips before_model once. Native steering
                # will incorporate the queued messages at the next boundary.
                self._missed_input.add(key)
        if key not in self._recovery_mail:
            self.work.flush(member)
        return messages

    def awaiting_recovery_mail(self, member: Teammate | None) -> bool:
        return (member.id if member else LEAD) in self._recovery_mail

    def _notice(self, member: Teammate | None, status: str) -> None:
        if self._closed:
            return
        notice = {"member_id": member.id if member else None, "name": member.name if member else LEAD,
                  "status": status, "turn_id": member.turn_id if member else self.main.mode["turn_id"]}
        self._notices.append(notice)
        self.save()
        self.main.frontend.emit(RuntimeEvent(kind="team", state=status, session_id=self.main.id,
                                             turn_id=notice["turn_id"] or "", detail={**notice, "historical": True}))
        if member is not None:
            self._public_lifecycle(member, status)

    def lifecycle_context(self) -> str:
        if not self._notices:
            return ""
        notices, self._notices = self._notices, []
        try:
            self.save()
        except OSError:
            self._notices = notices
            raise
        return "\nEarlier team lifecycle events: " + ", ".join(
            f"{notice['name']} ({notice['status'].replace('_', ' ')})" for notice in notices
        ) + ". Use the current roster for availability."

    def roster(self) -> str:
        state = self.main.runtime_state if self.main is not None else "ready"
        roster = []
        members = [(LEAD, LEAD, "idle" if state == "ready" else state)]
        members.extend((m.id, m.name, f"deferred task #{m.deferred_task}" if m.deferred_task else m.status)
                       for m in self.registry.members)
        for key, name, status in members:
            unread = self.mail.unread_count(key)
            roster.append(f"{name} ({status}{f', {unread} unread' if unread else ''})")
        return ", ".join(roster)

    def _dispatch(self, key: str, *, explicit: bool = False) -> None:
        if self._closed or not self._armed:
            return
        # An active local turn offers its steering inbox until it settles.
        # Other recipients are admitted by their transport.
        turn = self._active.get(key)
        inbox = turn.inbox() if turn else None
        batch = self.mail.pending(key) if (explicit or key in self._explicit_turns) else self.mail.automatic_batch(key)
        member = self.registry.by_id(key) if key != LEAD else None
        if member is not None and member.deferred_task:
            row = self.work.state.items[member.deferred_task]
            if not self.work.state.blockers(row):
                self.transport.activate(member)
            return
        if member is not None and member.status == "waiting":
            # Keep directed mail queued until the native interaction resumes.
            if explicit and inbox is not None and inbox.active:
                self._explicit_turns.add(key)
            return
        if inbox is not None and inbox.active:
            for mail in batch:
                receipt = inbox.enqueue(mail.input())
                if receipt is None:
                    break
                self.mail.accept(mail, receipt, invocation=turn.id)
            return
        if key == LEAD:
            self.main_available()
        elif member is not None and batch:
            messages = tuple(mail.input() for mail in batch)
            if self.transport.wake(member, messages):
                self._accept_batch(batch, messages)

    def main_available(self) -> None:
        if (not self._main_ready() or self._main_timer is not None or self._main_job is not None):
            return
        if self._lead_batch():
            self._main_timer = self._call_later(5.0, self._launch_main, True, context=Context())
        elif self._lifecycle_wake():
            self._main_timer = self._call_later(0, self._launch_main, False, context=Context())
        elif rows := self._idle_board():
            done = sum(row["status"] == "completed" for row in rows)
            if done < len(rows) and self._review_available:
                self._main_timer = self._call_later(0, self._launch_main, False, context=Context())
            else:
                self._settled_board = rows
                self.public_notice(LEAD, f"Task board · {done} of {len(rows)} complete", team_board=rows)

    def _main_ready(self) -> bool:
        session = self.main
        return bool(
            not self._closed and self._armed and not self._main_stopped
            and session is not None and session.runtime_state == "ready"
            and not session._transitioning and not session.application._runtime_transition
            and session.pending_recovery == "none" and session.agent is not None
            and not session.mode.get("planning") and not session.mode.get("goal_staging")
        )

    def _lead_batch(self) -> list[InboxEntry]:
        # A direct request can unblock work. Include earlier results in FIFO order.
        batch = self.mail.automatic_batch(LEAD)
        if self._working() and all(isinstance(mail, TeamMessage) and mail.kind == "result" for mail in batch):
            return []
        return batch

    def _lifecycle_wake(self) -> bool:
        events = [n for n in self._notices if n["member_id"] is not None]
        if any(n["status"] != "idle" for n in events):
            return True
        # An idle transition alone isn't news after a completed synthesis.
        return bool(events) and not self._working() and any(
            m.progress and m.origin == self._main_execution.get("turn_id") for m in reversed(self.mail.board)
        )

    def _launch_main(self, coalesced: bool) -> None:
        self._main_timer = None
        if self._main_ready() and self._main_job is None:
            self._main_job = asyncio.create_task(self._wake_main(coalesced), context=Context())

    async def _wake_main(self, coalesced: bool) -> None:
        try:
            # A user prompt can claim the session after the timer fires.
            if not self._main_ready():
                return
            batch = self._lead_batch()
            if batch and not coalesced:
                # A report may have arrived after the all-idle timer was armed.
                return
            messages = tuple(mail.input() for mail in batch)
            self._accept_batch(batch, messages)
            if not messages:
                if self._lifecycle_wake():
                    prompt = f"Team lifecycle event. Execution at this wake: {self.roster()}."
                else:
                    # Recheck after the timer and consume the one review before invoking Lead.
                    if not self._review_available or not any(
                        row["status"] != "completed" for row in self._idle_board()
                    ):
                        return
                    self._review_available = False
                    prompt = (
                        "Reconcile the shared task board. Everyone is idle but work remains open. "
                        "Compare delivered results with outstanding tasks. Only the assigned teammate "
                        "can complete its work. For already delivered work ask its owner to claim and "
                        "complete the outstanding ID with evidence. Verify the board before declaring "
                        "completion. Report unresolved blockers and what the "
                        "user needs to do. Do not poll or repeat completed work."
                    )
                messages = (HumanMessage(
                    id=f"team-idle-{uuid4().hex}",
                    content=prompt,
                ),)
            # A lifecycle-only wake gets one attempt even if the provider or
            # startup rejects it before the first model call.
            notices = self._notices.copy()
            try:
                await self.main.prompt("", record_user=False, prepared_messages=list(messages), team_automatic=True)
            finally:
                if not batch and self._notices[:len(notices)] == notices and notices:
                    del self._notices[:len(notices)]
                    self.save()
        except Exception:
            # The ordinary session path records execution failures. Preserve
            # unread mail for the next eligible turn without a retry loop.
            if self.enabled and self.mail.settle(LEAD, failed=True):
                self._notice(None, "delivery_pending")
        finally:
            self._main_job = None
            self.main_available()

    def _accept_batch(self, batch: list[InboxEntry], messages: tuple[HumanMessage, ...]) -> None:
        for mail, message in zip(batch, messages, strict=True):
            self.mail.accept(mail, message.id)

    def _cancel_main_timer(self) -> None:
        if self._main_timer is not None:
            self._main_timer.cancel()
            self._main_timer = None

    def begin_close(self) -> None:
        self._closed = True
        self.transport.begin_close()
        self._cancel_main_timer()

    async def close(self, *, persist: bool) -> None:
        self.begin_close()
        if self._closing_task is None:
            main_job = self._main_job if self._main_job is not asyncio.current_task() else None
            self._closing_task = asyncio.create_task(self._close(persist, main_job), context=Context())
        try:
            await asyncio.shield(self._closing_task)
        except asyncio.CancelledError:
            await asyncio.shield(self._closing_task)
            raise

    async def _close(self, persist: bool, main_job: asyncio.Task | None) -> None:
        if main_job is not None:
            if not main_job.cancelling():
                main_job.cancel()
            await asyncio.gather(main_job, return_exceptions=True)
        await self.transport.close(persist=persist)
        if not self.enabled:
            self.registry.restore([])

    def disband(self) -> None:
        archive = self._archived_members + self.transport.archive()
        write_json_atomically(self.path, {
            **self._snapshot(disband=True), "enabled": False, "waiting": False, "notices": [], "members": [],
            "archived_members": archive, "mail": self.mail.snapshot(disband=True),
        })
        self.enabled = False
        self._archived_members = archive
        self._notices.clear()
        self.mail.disband()
        for turn in self._active.values():
            turn.router.suppressed_inputs = self.mail.suppressed_inputs
        self.begin_close()


def _restore_team_identities(saved: dict) -> None:
    """Normalize older metadata before it can build a registry or inbox."""
    members = [item["member"] for item in saved.get("members", ())]
    archived = saved.get("archived_members", ())
    used_names = {member["name"].casefold() for member in (*archived, *members)}
    names = {"Main": LEAD, LEAD: LEAD}
    for group in (archived, members):
        for index, member in enumerate(group):
            member.setdefault("recruitment_index", index)
            if member["name"].casefold() == LEAD.casefold():
                number = 1
                while (name := f"{member['name']}-{number}").casefold() in used_names:
                    number += 1
                member["name"] = name
                used_names.add(name.casefold())
            names[member["id"]] = member["name"]

    for notice in saved.get("notices", ()):
        key = notice["member_id"] or LEAD
        notice["name"] = names.get(key, notice["name"])
    for entry in saved.get("mail", {}).get("board", ()):
        for role in ("sender", "recipient"):
            field = f"{role}_key"
            if entry[field] == "Main":
                entry[field] = LEAD
            entry[role] = names.get(entry[field], entry[role])
        if deliveries := entry.get("deliveries"):
            entry["deliveries"] = {
                LEAD if key == "Main" else key: {**receipt, "recipient": names.get(key, receipt["recipient"])}
                for key, receipt in deliveries.items()
            }
            if entry["recipient"] != EVERYONE:
                entry["recipient"] = ", ".join(receipt["recipient"] for receipt in entry["deliveries"].values())
