"""Loopback Agent Protocol for the native launch and observation of teammates."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import Context, ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
from langchain_core.messages import HumanMessage
from langgraph_sdk.client import LangGraphClient

from agent.teams.registry import ACTIVE, TEAM_MEMBER, TeamRegistry, Teammate
from agent.teams.work_store import check_checkpoint

if TYPE_CHECKING:
    from agent.teams.work import WorkState
    from core.application.session import MiraSession


@dataclass(slots=True)
class _Thread:
    member: Teammate
    created_at: str
    metadata: dict[str, Any]
    session: MiraSession | None = None
    opening: asyncio.Task[None] | None = None
    job: asyncio.Task[None] | None = None
    status: str = "idle"
    initial_run_id: str | None = None
    runs: dict[str, str] = field(default_factory=dict)
    committed: bool = False
    stopping: bool = False
    task: dict = field(default_factory=dict)
    rollback: asyncio.Task[None] | None = None


class InProcessAsyncTaskTransport:
    """Serve one team's SDK client and own its independent session executions."""

    def __init__(
        self, open_teammate: Callable[[Teammate], Awaitable[MiraSession]],
        on_finished: Callable[[Teammate, tuple[HumanMessage, ...]], None],
        save: Callable[[], None],
        roster_changed: Callable[[], None],
        recruited: Callable[[Teammate], None],
    ) -> None:
        self.registry = TeamRegistry()
        self._open_teammate = open_teammate
        self._on_finished = on_finished
        self._save = save
        self._roster_changed = roster_changed
        self._recruited = recruited
        self._threads: dict[str, _Thread] = {}
        self._recruiting: ContextVar[Teammate | None] = ContextVar("mira_recruiting", default=None)
        self._waking: ContextVar[tuple[Teammate, dict] | None] = ContextVar("mira_inbox_wake", default=None)
        self._observing_initial: ContextVar[bool] = ContextVar("mira_observing_initial", default=False)
        self._closed = False
        self._http = httpx.AsyncClient(base_url="http://mira-team", transport=httpx.ASGITransport(app=self))
        self.client = LangGraphClient(self._http)

    @contextmanager
    def recruiting(self, member: Teammate) -> Iterator[None]:
        token = self._recruiting.set(member)
        try:
            self._roster_changed()
            yield
        finally:
            self._recruiting.reset(token)

    @contextmanager
    def observing_initial(self) -> Iterator[None]:
        """Native recruitment tracks its initial assignment through completion."""
        token = self._observing_initial.set(True)
        try:
            yield
        finally:
            self._observing_initial.reset(token)

    def session(self, member: Teammate | None) -> MiraSession | None:
        thread = self._threads.get(member.thread_id) if member is not None else None
        return thread.session if thread is not None else None

    @property
    def accepting(self) -> bool:
        return not self._closed

    def native_tasks(self) -> dict[str, dict]:
        return {key: thread.task for key, thread in self._threads.items() if thread.committed and not self._closed}

    def recruited_members(self) -> tuple[Teammate, ...]:
        return tuple(thread.member for thread in self._threads.values() if thread.committed)

    def snapshot(self) -> list[dict]:
        return [
            {"member": asdict(thread.member), "created_at": thread.created_at, "metadata": thread.metadata,
             "initial_run_id": thread.initial_run_id, "runs": thread.runs.copy(), "task": thread.task}
            for thread in self._threads.values() if thread.committed
        ]

    def failed_run(self, member: Teammate) -> bool:
        # Abandonment returns the member to idle but retains the failed run.
        thread = self._threads.get(member.thread_id)
        return bool(thread and thread.runs.get(member.run_id) == "error")

    def recovery_status(self, member: Teammate) -> str | None:
        session = self.session(member)
        return session.pending_recovery if session is not None else None

    def archive(self) -> list[dict]:
        members = []
        for thread in self.snapshot():
            member = thread["member"]
            if member["status"] in ACTIVE or self.stoppable(self.registry.by_id(member["id"])):
                member["status"] = "interrupted"
            members.append(member)
        return members

    async def restore(self, saved: list[dict], work: WorkState) -> None:
        members = []
        for item in saved:
            member = Teammate(**item["member"])
            thread = _Thread(member, item["created_at"], item["metadata"], initial_run_id=item["initial_run_id"],
                             runs=item["runs"], committed=True, task=item["task"])
            for run_id, status in thread.runs.items():
                if status in {"pending", "running"} and not member.deferred_task:
                    thread.runs[run_id] = "interrupted"
            if member.status in ACTIVE:
                member.status = "interrupted"
            self._threads[member.thread_id] = thread
            members.append(member)
        self.registry.restore(members)
        for thread in self._threads.values():
            await self._open(thread)
            if thread.session.recovery is not None and not thread.session.recovery["incomplete"]:
                if thread.member.status != "stopped":
                    thread.member.status = "waiting"
                    thread.runs[thread.member.run_id] = "waiting"
            thread.status = self._thread_status(thread)
            if thread.member.deferred_task:
                thread.status = "busy"
        for thread in self._threads.values():
            await check_checkpoint(thread.session, thread.member.id, work)

    @staticmethod
    def _thread_status(thread: _Thread) -> str:
        if thread.member.status == "waiting":
            return "interrupted"  # Agent Protocol spelling for a human pause.
        return "error" if thread.member.status == "error" else "idle"

    def can_wake(self, member: Teammate) -> bool:
        session = self.session(member)
        return bool(
            not self._closed and not member.deferred_task and session is not None and session.runtime_state == "ready"
            and session.pending_recovery == "none" and not session._transitioning and not session.application._runtime_transition
            and member.status in {"idle", "stopped", "interrupted", "error"}
        )

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        raw = bytearray()
        while True:
            chunk = await receive()
            raw.extend(chunk.get("body", b""))
            if not chunk.get("more_body"):
                break
        try:
            status, response = await self._request(scope["method"], scope["path"], json.loads(raw or b"{}"))
        except Exception:
            # Provisioning and execution failures can contain private data.
            status, response = 500, {"detail": "Teammate provisioning failed."}
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps(response).encode()})

    async def _request(self, method: str, path: str, body: dict) -> tuple[int, Any]:
        if self._closed:
            return 410, {"detail": "Team is closed."}
        parts = path.strip("/").split("/")
        if method == "POST" and parts == ["threads", "search"]:
            return self._search_thread(body)
        if method == "POST" and parts == ["threads"]:
            member = self._recruiting.get()
            metadata = body.get("metadata", {})
            if member is None or member.thread_id is not None or metadata.get("subagent_name") != TEAM_MEMBER:
                return 403, {"detail": "A recruitment reservation is required."}
            member.thread_id = str(uuid4())
            thread = _Thread(member, datetime.now(timezone.utc).isoformat(), metadata)
            self._threads[member.thread_id] = thread
            return 200, self._thread_record(thread)
        if len(parts) < 2 or parts[0] != "threads" or (thread := self._threads.get(parts[1])) is None:
            return 404, {"detail": "Unknown team thread."}
        route = parts[2:]
        if method == "POST" and route == ["runs"]:
            return await self._create_run(thread, body)
        if method == "GET":
            if not route:
                return 200, self._thread_record(thread)
            if route == ["state"]:
                return 200, {"values": self._thread_record(thread)["values"], "next": [], "tasks": [], "interrupts": []}
            if route == ["runs"]:
                return 200, [self._run_record(thread, run_id) for run_id in reversed(thread.runs)]
            if len(route) == 2 and route[0] == "runs" and route[1] in thread.runs:
                return 200, self._run_record(thread, route[1])
        return 404, {"detail": "Unknown team endpoint."}

    def _search_thread(self, body: dict) -> tuple[int, Any]:
        """DeepAgents' single-task observation only. Never expose session state."""
        ids = body.get("ids")
        if (not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str)
                or body != {"ids": ids, "limit": 1, "offset": 0,
                            "select": ["thread_id", "status", "interrupts"],
                            "extract": {"last_message": "values.messages[-1]"}}):
            return 400, {"detail": "Unsupported team thread search."}
        thread = self._threads.get(ids[0])
        if not thread or not thread.committed:
            return 200, []
        record = self._thread_record(thread)
        messages = record["values"]["messages"]
        return 200, [{"thread_id": record["thread_id"], "status": record["status"],
                      "interrupts": record["interrupts"],
                      "extracted": {"last_message": messages[-1] if messages else None}}]

    async def _create_run(self, thread: _Thread, body: dict) -> tuple[int, dict]:
        member = thread.member
        if wake := self._waking.get():
            if (wake[0] is not member or body.get("assistant_id") != TEAM_MEMBER
                    or body.get("context") is not None or body.get("input") != wake[1]
                    or body.get("multitask_strategy") != "reject"):
                return 403, {"detail": "A matching inbox wake-up is required."}
            if (thread.job is not asyncio.current_task() or thread.session is None or member.status != "starting"):
                return 409, {"detail": "The teammate already has an active run."}
            record = self._accept_run(thread)
            self._save()
            return 200, record
        if (self._recruiting.get() is not member or thread.opening is not None
                or body.get("assistant_id") != TEAM_MEMBER or body.get("context") is not None
                or body.get("input") != {"messages": [{"role": "user", "content": member.id}]}):
            return 403, {"detail": "A matching initial recruitment is required."}
        # Wait for checkpoint/session setup so a setup failure can roll back the
        # recruitment. Shield setup to let rollback collect a connection even
        # when Lead is cancelled during SQLite initialization.
        thread.opening = asyncio.create_task(self._open(thread), context=Context())
        await asyncio.shield(thread.opening)
        if self._closed:
            return 410, {"detail": "Team is closed."}
        record = self._accept_run(thread)
        thread.initial_run_id = member.run_id
        return 200, record

    def _accept_run(self, thread: _Thread) -> dict:
        member = thread.member
        member.run_id = str(uuid4())
        thread.runs[member.run_id] = "pending"
        member.status = "starting"
        member.turn_id = None
        thread.status = "busy"
        return self._run_record(thread, member.run_id)

    async def _open(self, thread: _Thread) -> None:
        thread.session = await self._open_teammate(thread.member)

    def start(self, member: Teammate, task: dict) -> None:
        """Start the accepted run once its native Command has been validated."""
        thread = self._threads[member.thread_id]
        if self._closed or thread.session is None or thread.job is not None:
            raise RuntimeError("The accepted run is unavailable.")
        thread.committed = True
        thread.task = dict(task)
        if member.deferred_task:
            member.status = "idle"
        try:
            self._save()
        except OSError:
            thread.committed = False
            raise
        if not member.deferred_task:
            thread.job = asyncio.create_task(self._execute(thread, ()), context=Context())
        self._recruited(member)

    def activate(self, member: Teammate) -> None:
        """Release the original accepted run once, without creating a second SDK run."""
        thread = self._threads[member.thread_id]
        key = member.deferred_task
        if not key or self._closed or thread.job is not None:
            return
        member.deferred_task = None
        member.status = "starting"
        try:
            self._save()
        except OSError:
            member.deferred_task = key
            member.status = "idle"
            raise
        thread.job = asyncio.create_task(self._execute(thread, ()), context=Context())

    def wake(self, member: Teammate, messages: tuple[HumanMessage, ...]) -> bool:
        """Reserve one wake-up for a trusted batch before making the SDK call."""
        thread = self._threads.get(member.thread_id)
        if not self.can_wake(member) or self._busy(thread) or thread.stopping:
            return False
        previous_status, previous_turn = member.status, member.turn_id
        member.status = "starting"
        member.turn_id = None
        try:
            self._save()
        except OSError:
            member.status, member.turn_id = previous_status, previous_turn
            raise
        thread.job = asyncio.create_task(self._wake(thread, messages), context=Context())
        return True

    async def _wake(self, thread: _Thread, messages: tuple[HumanMessage, ...]) -> None:
        member = thread.member
        inputs = {"messages": [
            {"role": "user", "id": message.id, "content": message.content} for message in messages
        ]}
        previous_run = member.run_id
        token = self._waking.set((member, inputs))
        try:
            await self.client.runs.create(
                thread_id=member.thread_id, assistant_id=TEAM_MEMBER,
                input=inputs, multitask_strategy="reject",
            )
        except (Exception, asyncio.CancelledError) as exc:
            run_id = member.run_id if member.run_id != previous_run else None
            self._finish(thread, run_id, messages, exc)
            if isinstance(exc, asyncio.CancelledError):
                raise
            return
        finally:
            self._waking.reset(token)
        await self._execute(thread, messages)

    async def _execute(self, thread: _Thread, messages: tuple[HumanMessage, ...], *, recover: bool = False) -> None:
        member = thread.member
        session = thread.session
        run_id = member.run_id
        member.status = thread.runs[run_id] = "running"
        error = None
        try:
            self._save()
            if recover:
                if session.recovery["incomplete"]:
                    await session.continue_incomplete()
                else:
                    await session.resume_pending()
            elif messages:
                await session.prompt("", record_user=False, prepared_messages=list(messages), team_automatic=True)
            else:
                await session.prompt(f"Your name is {member.name}.\nAssignment from Lead: {member.instructions}",
                                     team_automatic=True)
        except asyncio.CancelledError as exc:
            error = exc
            raise
        except Exception as exc:
            error = exc
            with suppress(OSError):
                session.application.report_error(
                    exc, source="team.execution", session_id=session.id,
                    context={"teammate": member.name, "run_id": run_id, "thread_id": member.thread_id,
                             "model": session.application.model_name},
                )
        finally:
            # The session has released its turn before the next wake can reserve it.
            self._finish(thread, run_id, messages, error)

    def _finish(self, thread: _Thread, run_id: str | None, messages: tuple[HumanMessage, ...], error) -> None:
        member = thread.member
        recovery = thread.session.recovery if thread.session is not None else None
        if isinstance(error, asyncio.CancelledError):
            member.status = "stopped" if thread.stopping else "interrupted"
        elif recovery is not None and not recovery["incomplete"]:
            member.status = "waiting"
        else:
            member.status = "error" if error is not None else "idle"
        thread.status = self._thread_status(thread)
        if run_id is not None:
            thread.runs[run_id] = {"idle": "success", "stopped": "interrupted"}.get(member.status, member.status)
        try:
            self._save()
        finally:
            self._on_finished(member, messages)

    @staticmethod
    def _busy(thread: _Thread) -> bool:
        return thread.job is not None and thread.job is not asyncio.current_task() and not thread.job.done()

    def stoppable(self, member: Teammate) -> bool:
        thread = self._threads.get(member.thread_id)
        return bool(not self._closed and thread is not None and not thread.stopping
                    and member.status in ACTIVE | {"waiting"}
                    and thread.job is not None and not thread.job.done())

    async def stop(self, member: Teammate) -> bool:
        thread = self._threads.get(member.thread_id)
        if self._closed or thread is None or not self._busy(thread) or thread.stopping:
            return False
        thread.stopping = True
        job = thread.job
        try:
            if thread.session._active_task is job:
                await thread.session.cancel()
            else:
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)
            if member.status in ACTIVE:  # The job was cancelled before entering its coroutine.
                run_id = member.run_id if thread.runs.get(member.run_id) in {"running", "pending"} else None
                self._finish(thread, run_id, (), asyncio.CancelledError())
        finally:
            thread.stopping = False
            self._roster_changed()
        return True

    def recovery_ready(self, member: Teammate) -> bool:
        thread = self._threads.get(member.thread_id)
        session = thread.session if thread is not None else None
        return bool(not self._closed and session is not None and not self._busy(thread) and not thread.stopping
                    and session.runtime_state == "ready" and not session._transitioning
                    and not session.application._runtime_transition)

    async def recover(self, member: Teammate) -> bool:
        thread = self._threads.get(member.thread_id)
        if not self.recovery_ready(member) or thread.session.pending_recovery not in {"incomplete", "interaction"}:
            return False
        prior = member.status, member.run_id, member.turn_id, thread.status
        self._accept_run(thread)
        try:
            self._save()
        except OSError:
            del thread.runs[member.run_id]
            member.status, member.run_id, member.turn_id, thread.status = prior
            raise
        thread.job = asyncio.create_task(self._execute(thread, (), recover=True), context=Context())
        await asyncio.shield(thread.job)
        return True

    async def abandon(self, member: Teammate) -> bool:
        thread = self._threads.get(member.thread_id)
        if not self.recovery_ready(member):
            return False

        def settle() -> None:
            if self._closed:
                return
            # The stopped invocation already settled its mail and request waiter.
            # Make the same teammate available without starting another run or wake.
            prior_status, prior_thread_status = member.status, thread.status
            run_id = member.run_id
            was_waiting = thread.runs.get(run_id) == "waiting"
            if was_waiting:
                thread.runs[run_id] = "interrupted"
            member.status = thread.status = "idle"
            try:
                self._save()
            except OSError:
                member.status, thread.status = prior_status, prior_thread_status
                if was_waiting:
                    thread.runs[run_id] = "waiting"
                raise

        recovered = await thread.session.abandon_pending(settle=settle)
        if recovered:
            self._roster_changed()
        return recovered

    def _thread_record(self, thread: _Thread) -> dict:
        member = thread.member
        if self._observing_initial.get():
            # DeepAgents normally follows later runs when a completed run's
            # thread is busy again. Inbox wakes are independent of recruitment.
            initial = thread.runs.get(thread.initial_run_id)
            status = "idle" if initial == "success" else thread.status
            completion = f"{member.name} completed the initial assignment turn." if initial == "success" else ""
        else:
            status = thread.status
            completion = f"{member.name} is idle." if member.status == "idle" else ""
        messages = [{"role": "assistant", "content": completion}] if status == "idle" and thread.runs and completion else []
        return {"thread_id": member.thread_id, "status": status, "metadata": thread.metadata,
                "created_at": thread.created_at, "updated_at": thread.created_at,
                "interrupts": {}, "values": {"messages": messages}}

    @staticmethod
    def _run_record(thread: _Thread, run_id: str) -> dict:
        status = thread.runs[run_id]
        return {"thread_id": thread.member.thread_id, "run_id": run_id,
                "assistant_id": TEAM_MEMBER, "status": "success" if status == "waiting" else status, "metadata": {},
                "created_at": thread.created_at, "updated_at": thread.created_at}

    async def abort(self, member: Teammate) -> None:
        if self._closed:
            return  # Close owns all reservations once the team stops accepting work.
        thread = self._threads.get(member.thread_id)
        if thread is None:
            self.registry.release(member)
            self._roster_changed()
            return
        thread.rollback = asyncio.create_task(self._rollback(thread), context=Context())
        await asyncio.shield(thread.rollback)

    async def _rollback(self, thread: _Thread) -> None:
        try:
            if thread.opening is not None:
                await asyncio.gather(thread.opening, return_exceptions=True)
            await self._close_thread(thread, persist=False)
        finally:
            self._threads.pop(thread.member.thread_id, None)
            self.registry.release(thread.member)
            self._roster_changed()

    async def close(self, *, persist: bool) -> None:
        if self._http.is_closed:
            return
        self.begin_close()
        threads = tuple(self._threads.values())
        jobs = [thread.job for thread in threads if thread.job is not None]
        for job in jobs:
            if not job.done() and not job.cancelling():
                job.cancel()
        try:
            await asyncio.gather(*jobs, *(t.rollback or t.opening for t in threads if t.rollback or t.opening),
                                 return_exceptions=True)
            for thread in threads:
                if thread.committed and thread.member.status in ACTIVE:
                    run_id = thread.member.run_id
                    if thread.runs.get(run_id) in {"running", "pending"}:
                        thread.runs[run_id] = "interrupted"
                    thread.member.status = "interrupted"
            results = await asyncio.gather(*(self._close_thread(thread, persist) for thread in threads),
                                           return_exceptions=True)
            self._save()
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            for thread in threads:
                thread.member.status = "closed"
            self._threads.clear()
            await self._http.aclose()

    def begin_close(self) -> None:
        self._closed = True

    @staticmethod
    async def _close_thread(thread: _Thread, persist: bool) -> None:
        if thread.session is not None:
            await thread.session.close(persist=persist)
            if not thread.committed:
                thread.session.store.delete(thread.session.id)
