"""Deliver a team's mail through its existing MIRA sessions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from contextlib import suppress
from contextvars import Context
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage

from agent.teams.mail import EVERYONE, MAIN, InboxEntry, TeamMail, TeamMessage
from agent.teams.registry import ACTIVE
from agent.teams.transport import InProcessAsyncTaskTransport
from core.interface.events import RuntimeEvent
from session.context import append_event
from session.store import write_json_atomically

if TYPE_CHECKING:
    from langgraph.prebuilt import ToolRuntime
    from langgraph.runtime import Runtime

    from agent.execution.steering import SteeringRouter
    from agent.teams.registry import Teammate
    from core.application.session import MiraSession


class TeamDelivery:
    """One event-loop owner for routing, the Main timer, and delivery receipts."""

    def __init__(self, path: Path, open_teammate: Callable[[Teammate], Awaitable[MiraSession]]) -> None:
        self.path = path
        self.transport = InProcessAsyncTaskTransport(
            open_teammate, self.teammate_finished, self.save, lambda: self.emit("roster_changed"),
        )
        self.mail = TeamMail(self.transport.registry, self.save, self._receipts_changed)
        self.enabled = True
        self.restoring = False
        self.main: MiraSession | None = None
        self._active: dict[str, SteeringRouter] = {}
        self._explicit_turns: set[str] = set()
        self._main_timer: asyncio.TimerHandle | None = None
        self._main_job: asyncio.Task | None = None
        self._call_later = asyncio.get_running_loop().call_later
        self._waiting = False
        self._notices: list[dict] = []
        self._main_execution: dict = {}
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
        if saved.get("version") != 1:
            raise ValueError("Unsupported team state version.")
        return saved

    async def restore(self, saved: dict) -> None:
        self.mail.restore(saved.get("mail", {}))
        self._archived_members = saved.get("archived_members", [])
        if not saved.get("enabled"):
            return
        self._armed = False
        self._waiting = saved["waiting"]
        self._notices = saved["notices"]
        self._main_execution = saved["main_execution"]
        if self._main_execution.get("status") == "running":
            self._main_execution["status"] = "interrupted"
        await self.transport.restore(saved["members"])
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
        self.record_public({"type": "team_message", "message_id": mail.id,
                            "created_at": mail.created_at.isoformat()})
        self.emit("published", {"message_id": mail.id, "sequence": mail.sequence})

    def record_public(self, event: dict) -> dict:
        stored = append_event(self.main.record, event)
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

    def settle_request(self, event_id: int, request_id: str, member: Teammate, answered: bool) -> None:
        # Saving normalizes the transcript and replaces the appended event.
        for event in self.main.record["events"]:
            if event["id"] != event_id:
                continue
            metadata = event.get("metadata", {})
            if (metadata.get("request_id") != request_id or metadata.get("team_member_id") != member.id
                    or "waiting" not in metadata):
                return
            status = "answered" if answered else "closed"
            event["text"] = f"{member.name}'s request was {status}."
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
            child = self.transport.session(member)
            recovery = " Open the Inspector to recover." if child is not None and child.recovery else ""
            self.public_notice(member.id, messages[status] + recovery, team_lifecycle=key)

    def mode_changed(self, enabled: bool) -> None:
        text = ("Team mode enabled." if enabled else
                "Team disbanded. Undelivered messages discarded. Public history retained.")
        event = self.record_public({"type": "info", "text": text})
        self.emit("enabled" if enabled else "disbanded", {"text": text, "created_at": event["created_at"]})

    def _snapshot(self) -> dict:
        return {
            "version": 1, "enabled": self.enabled, "waiting": self._waiting,
            "main_execution": self._main_execution, "notices": self._notices,
            "members": self.transport.snapshot() if self.enabled else [],
            "archived_members": self._archived_members, "mail": self.mail.snapshot(),
        }

    def send(self, member: Teammate | None, origin: str, recipient: str, message: str) -> str:
        if self._closed:
            raise ValueError("Team is closed.")
        mail, created = self.mail.commit(member, origin, recipient, message)
        if created:
            self._published(mail)
        detail = ""
        if created and mail.state != "board-only":
            if mail.recipient_key == MAIN:
                self._main_stopped = False
            try:
                self._dispatch(mail.recipient_key)
            except OSError:
                detail = " Delivery setup could not be saved."
        prefix = "" if created else "Identical message already recorded. "
        return prefix + mail.confirmation() + detail

    def send_human(self, text: str, body: str, names: list[str]) -> Awaitable[None] | None:
        if self._closed or not self.enabled:
            raise RuntimeError("The team is unavailable.")
        if not body.strip():
            raise ValueError("Add a message after the team addresses.")
        targets = {}
        roster = {member.name.casefold(): member for member in self.transport.recruited_members()}
        for name in names:
            if name == MAIN.casefold():
                targets[MAIN] = MAIN
            elif name == EVERYONE:
                targets[MAIN] = MAIN
                targets.update((member.id, member.name) for member in roster.values())
            elif member := roster.get(name):
                targets[member.id] = member.name
            else:
                raise ValueError(f"Unknown team recipient @{name}.")

        session = self.main
        direct_main = MAIN in targets and session.runtime_state == "ready"
        if MAIN in targets:
            if session.pending_recovery != "none":
                raise RuntimeError("Recover Main's pending checkpoint before addressing Main.")
            if (session._transitioning or session.application._runtime_transition or session.agent is None
                    or session.runtime_state not in {"ready", "running"}
                    or any(session.mode.get(flag) for flag in ("planning", "goal_staging"))):
                raise RuntimeError("Main is unavailable for team messages right now.")

        mail = self.mail.commit_human(text, body, targets, everyone=EVERYONE in names)
        self._published(mail)
        self._armed = True
        for key in targets:
            if key == MAIN:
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
            self._dispatch(MAIN, explicit=True)
            return
        batch = self.mail.pending(MAIN)
        if not batch:
            return
        messages = tuple(mail.input() for mail in batch)
        try:
            self._accept_batch(batch, messages)
        except OSError:
            with suppress(OSError):
                self.mail.settle(MAIN, failed=True)
            raise
        await session.prompt(body, record_user=False, prepared_messages=list(messages))

    def execution(self, member: Teammate | None, runtime: Runtime | ToolRuntime) -> MiraSession | None:
        """Accept only the root graph of the recipient's current session turn."""
        session = self.transport.session(member) if member else self.main
        key = member.id if member else MAIN
        info = runtime.execution_info
        router = getattr(runtime.context, "steering", None)
        if (not self._closed and session is not None and session.runtime_state == "running" and info is not None
                and info.thread_id == session.id and "|" not in info.checkpoint_ns
                and router is not None and router is session._steering.router and router is self._active.get(key)):
            return session
        return None

    def steering_ready(self, session: MiraSession, router: SteeringRouter) -> None:
        if self._closed:
            router.suppressed_team_inputs = self.mail.suppressed_inputs
            return
        if session is self.main and (session.mode.get("planning") or session.mode.get("goal_staging")):
            self._active.pop(MAIN, None)
            return
        key = session._team_member.id if session._team_member else MAIN
        self._active[key] = router
        self.mail.bind_invocation(key, session.mode["turn_id"])
        if key == MAIN:
            self._cancel_main_timer()
        else:
            self.emit("member_changed", {"member_id": key})
        self._dispatch(key)

    def turn_started(self, session: MiraSession, *, automatic: bool) -> None:
        if self._closed:
            return
        key = session._team_member.id if session._team_member else MAIN
        explicit = not automatic and not (session.mode.get("planning") or session.mode.get("goal_staging"))
        if explicit:
            self._armed = True
            self._explicit_turns.add(key)
        if session is self.main:
            self._main_execution = {"turn_id": session.mode["turn_id"], "status": "running"}
            self.save()
            if explicit:
                self._main_stopped = False
                for member in self.transport.registry.members:
                    self._dispatch(member.id, explicit=True)

    def main_stopping(self) -> None:
        self._main_stopped = True
        self._waiting = False
        self._stopped_turn_id = self.main.mode["turn_id"]
        self._cancel_main_timer()

    def main_abandoned(self, turn_id: str) -> None:
        """Settle a discovered Main execution without scheduling a team wake."""
        self.main_stopping()
        self._main_execution = {"turn_id": turn_id, "status": "stopped"}
        self.save()

    def turn_finished(self, session: MiraSession, final_text: str | None, error, *, automatic: bool) -> None:
        key = session._team_member.id if session._team_member else MAIN
        self._explicit_turns.discard(key)
        was_active = self._active.pop(key, None) is not None
        if key == MAIN and self.enabled:
            failed = automatic and not isinstance(error, asyncio.CancelledError) and session.recovery is None
            if self.mail.settle(key, failed=failed):
                self._notice(None, "delivery_pending")
            if was_active and error is None and final_text is not None:
                final = final_text.strip()
                if final == "WAITING" or final.endswith("\nWAITING"):
                    self._waiting = True
                elif final and final != "NO_UPDATE":
                    self._waiting = False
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
        self.main_available()

    def model_input(self, member: Teammate | None, messages: list[BaseMessage]) -> list[BaseMessage]:
        return self.mail.model_input(member.id if member else MAIN, messages)

    def _notice(self, member: Teammate | None, status: str) -> None:
        if self._closed:
            return
        notice = {"member_id": member.id if member else None, "name": member.name if member else MAIN,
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
        members = [(MAIN, MAIN, "idle" if state == "ready" else state)]
        members.extend((member.id, member.name, member.status) for member in self.transport.registry.members)
        for key, name, status in members:
            unread = self.mail.unread_count(key)
            roster.append(f"{name} ({status}{f', {unread} unread' if unread else ''})")
        return ", ".join(roster)

    def _dispatch(self, key: str, *, explicit: bool = False) -> None:
        if self._closed or not self._armed:
            return
        router = self._active.get(key)
        inbox = router.inbox() if router is not None else None
        batch = self.mail.pending(key) if (explicit or key in self._explicit_turns) else self.mail.automatic_batch(key)
        member = self.transport.registry.by_id(key) if key != MAIN else None
        if member is not None and member.status == "waiting":
            # Keep directed mail queued until the native interaction resumes.
            if explicit and inbox is not None and inbox.active:
                self._explicit_turns.add(key)
            return
        if inbox is not None and inbox.active:
            session = self.main if key == MAIN else self.transport.session(member)
            if session is not None and session.runtime_state == "running":
                for mail in batch:
                    receipt = inbox.enqueue(mail.input())
                    if receipt is None:
                        break
                    self.mail.accept(mail, receipt, invocation=session.mode["turn_id"])
                return
        if key == MAIN:
            self.main_available()
        elif member is not None and batch:
            messages = tuple(mail.input() for mail in batch)
            if self.transport.wake(member, messages):
                self._accept_batch(batch, messages)

    def main_available(self) -> None:
        if (not self._main_ready() or self._main_timer is not None or self._main_job is not None):
            return
        if self.mail.automatic_batch(MAIN):
            # A single bounded window starts with the first idle report.
            self._main_timer = self._call_later(5.0, self._launch_main, True, context=Context())
        elif self._lifecycle_wake():
            self._main_timer = self._call_later(0, self._launch_main, False, context=Context())

    def _main_ready(self) -> bool:
        session = self.main
        return bool(
            not self._closed and self._armed and not self._main_stopped
            and session is not None and session.runtime_state == "ready"
            and not session._transitioning and not session.application._runtime_transition
            and session.pending_recovery == "none" and session.agent is not None
            and not session.mode.get("planning") and not session.mode.get("goal_staging")
            and not session.mode.get("executing_plan") and not session.mode.get("executing_goal")
        )

    def _lifecycle_wake(self) -> bool:
        peer_events = [notice for notice in self._notices if notice["member_id"] is not None]
        return any(notice["status"] != "idle" for notice in peer_events) or (
            self._waiting and bool(peer_events)
            and all(member.status not in ACTIVE and not self.transport.stoppable(member)
                    for member in self.transport.registry.members)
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
            batch = self.mail.automatic_batch(MAIN)
            if batch and not coalesced:
                # A report may have arrived after the all-idle timer was armed.
                return
            if not batch and not self._lifecycle_wake():
                return
            messages = tuple(mail.input() for mail in batch)
            self._accept_batch(batch, messages)
            if not messages:
                messages = (HumanMessage(
                    id=f"team-idle-{uuid4().hex}",
                    content="Team lifecycle event. Check the current roster for teammate availability.",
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
            if self.enabled and self.mail.settle(MAIN, failed=True):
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
            self.transport.registry.restore([])

    def disband(self) -> None:
        archive = self._archived_members + [thread["member"] for thread in self.transport.snapshot()]
        for member in archive[len(self._archived_members):]:
            live = self.transport.registry.by_id(member["id"])
            if member["status"] in ACTIVE or self.transport.stoppable(live):
                member["status"] = "interrupted"
        write_json_atomically(self.path, {
            **self._snapshot(), "enabled": False, "waiting": False, "notices": [], "members": [],
            "archived_members": archive, "mail": self.mail.snapshot(disband=True),
        })
        self.enabled = False
        self._archived_members = archive
        self._waiting = False
        self._notices.clear()
        self.mail.disband()
        for router in self._active.values():
            router.suppressed_team_inputs = self.mail.suppressed_inputs
        self.begin_close()
