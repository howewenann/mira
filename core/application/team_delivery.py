"""Deliver a team's mail through its existing MIRA sessions."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import Context
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage

from agent.teams.mail import MAIN, TeamMail, TeamMessage
from agent.teams.transport import InProcessAsyncTaskTransport

if TYPE_CHECKING:
    from langgraph.prebuilt import ToolRuntime
    from langgraph.runtime import Runtime

    from agent.execution.steering import SteeringRouter
    from agent.teams.registry import Teammate
    from core.application.session import MiraSession


class TeamDelivery:
    """One event-loop owner for routing, the Main timer, and delivery receipts."""

    def __init__(self, open_teammate: Callable[[Teammate], Awaitable[MiraSession]]) -> None:
        self.transport = InProcessAsyncTaskTransport(open_teammate, self.teammate_finished)
        self.mail = TeamMail(self.transport.registry)
        self.main: MiraSession | None = None
        self._active: dict[str, SteeringRouter] = {}
        self._main_timer: asyncio.TimerHandle | None = None
        self._main_job: asyncio.Task | None = None
        self._call_later = asyncio.get_running_loop().call_later
        self._waiting = False
        self._idle_generation = 0
        self._noticed_idle_generation = 0
        self._closed = False

    def send(self, member: Teammate | None, origin: str, recipient: str, message: str) -> str:
        mail, created = self.mail.commit(member, origin, recipient, message)
        if created and mail.state != "board-only":
            self._dispatch(mail.recipient_key)
        prefix = "" if created else "Identical message already recorded. "
        return prefix + mail.confirmation()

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
        key = session._team_member.id if session._team_member else MAIN
        self._active[key] = router
        self.mail.bind_invocation(key, session.mode["turn_id"])
        if key == MAIN:
            self._cancel_main_timer()
        self._dispatch(key)

    def turn_finished(self, session: MiraSession, final_text: str | None) -> None:
        key = session._team_member.id if session._team_member else MAIN
        was_active = self._active.pop(key, None) is not None
        if key == MAIN:
            self.mail.settle(key)
            if was_active and final_text is not None:
                final = final_text.strip()
                if final == "WAITING" or final.endswith("\nWAITING"):
                    self._waiting = True
                elif final and final != "NO_UPDATE":
                    self._waiting = False
            self.main_available()

    def teammate_finished(self, member: Teammate, wake_messages: tuple[HumanMessage, ...]) -> None:
        # Native polling observes initial task completion on Main's next turn.
        # Only this registry transition can request an all-idle wake.
        self.mail.settle(member.id)
        if self._closed or member.status != "idle":
            return
        self._idle_generation += 1
        pending = self.mail.pending(member.id)
        wake_ids = {message.id for message in wake_messages}
        if any(mail.input_id not in wake_ids for mail in pending):
            self._dispatch(member.id)
        self.main_available()

    def model_input(self, member: Teammate | None, messages: list[BaseMessage]) -> list[BaseMessage]:
        messages = self.mail.model_input(member.id if member else MAIN, messages)
        if member is None and self._all_idle():
            self._noticed_idle_generation = self._idle_generation
        return messages

    def roster(self) -> str:
        state = self.main.runtime_state if self.main is not None else "ready"
        roster = [f"Main ({'idle' if state == 'ready' else state})"]
        roster.extend(f"{member.name} ({member.status})" for member in self.transport.registry.members)
        return ", ".join(roster)

    def _dispatch(self, key: str) -> None:
        if self._closed:
            return
        router = self._active.get(key)
        inbox = router.inbox() if router is not None else None
        batch = self.mail.pending(key)
        member = self.transport.registry.by_id(key) if key != MAIN else None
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
        elif batch and member is not None and member.status == "idle":
            messages = tuple(mail.input() for mail in batch)
            if self.transport.wake(member, messages):
                self._accept_batch(batch, messages)

    def main_available(self) -> None:
        if (not self._main_ready() or self._main_timer is not None or self._main_job is not None):
            return
        if self.mail.pending(MAIN):
            # A single bounded window starts with the first idle report.
            self._main_timer = self._call_later(5.0, self._launch_main, True, context=Context())
        elif self._all_idle_wake():
            self._main_timer = self._call_later(0, self._launch_main, False, context=Context())

    def _main_ready(self) -> bool:
        session = self.main
        return bool(
            not self._closed and session is not None and session.runtime_state == "ready"
            and not session._transitioning and not session.application._runtime_transition
            and session.recovery is None and session.agent is not None
            and not session.mode.get("planning") and not session.mode.get("goal_staging")
            and not session.mode.get("executing_plan") and not session.mode.get("executing_goal")
        )

    def _all_idle(self) -> bool:
        return all(member.status == "idle" and not self.mail.pending(member.id)
                   for member in self.transport.registry.members)

    def _all_idle_wake(self) -> bool:
        return self._waiting and self._idle_generation > self._noticed_idle_generation and self._all_idle()

    def _launch_main(self, coalesced: bool) -> None:
        self._main_timer = None
        if self._main_ready() and self._main_job is None:
            self._main_job = asyncio.create_task(self._wake_main(coalesced), context=Context())

    async def _wake_main(self, coalesced: bool) -> None:
        advance = False
        try:
            # A user prompt can claim the session after the timer fires.
            if not self._main_ready():
                advance = True
                return
            batch = self.mail.pending(MAIN)
            if batch and not coalesced:
                # A report may have arrived after the all-idle timer was armed.
                advance = True
                return
            if not batch and not self._all_idle_wake():
                return
            messages = tuple(mail.input() for mail in batch)
            self._accept_batch(batch, messages)
            if not messages:
                messages = (HumanMessage(
                    id=f"team-idle-{uuid4().hex}",
                    content="Team lifecycle event. Check the current roster for teammate availability.",
                ),)
            await self.main.prompt("", record_user=False, prepared_messages=list(messages))
            wake_ids = {message.id for message in messages}
            advance = (
                not batch or any(mail.state == "presented" for mail in batch)
                or any(mail.input_id not in wake_ids for mail in self.mail.pending(MAIN))
            )
        except Exception:
            # The ordinary session path records execution failures. Preserve
            # unread mail for the next eligible turn without a retry loop.
            self.mail.settle(MAIN)
        finally:
            self._main_job = None
            if advance:
                self.main_available()

    def _accept_batch(self, batch: list[TeamMessage], messages: tuple[HumanMessage, ...]) -> None:
        for mail, message in zip(batch, messages, strict=True):
            self.mail.accept(mail, message.id)

    def _cancel_main_timer(self) -> None:
        if self._main_timer is not None:
            self._main_timer.cancel()
            self._main_timer = None

    def begin_close(self) -> None:
        self._closed = True
        self._cancel_main_timer()

    async def close(self, *, persist: bool) -> None:
        self.begin_close()
        if self._main_job is not None and self._main_job is not asyncio.current_task():
            self._main_job.cancel()
            await asyncio.gather(self._main_job, return_exceptions=True)
        await self.transport.close(persist=persist)
