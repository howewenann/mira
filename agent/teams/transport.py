"""Loopback Agent Protocol for the native launch and observation of teammates."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
from langchain_core.messages import HumanMessage
from langgraph_sdk.client import LangGraphClient

from agent.teams.registry import TEAM_MEMBER, TeamRegistry, Teammate

if TYPE_CHECKING:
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


class InProcessAsyncTaskTransport:
    """Serve one team's SDK client and own its independent session executions."""

    def __init__(
        self, open_teammate: Callable[[Teammate], Awaitable[MiraSession]],
        on_finished: Callable[[Teammate, tuple[HumanMessage, ...]], None],
    ) -> None:
        self.registry = TeamRegistry()
        self._open_teammate = open_teammate
        self._on_finished = on_finished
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

    async def _create_run(self, thread: _Thread, body: dict) -> tuple[int, dict]:
        member = thread.member
        if wake := self._waking.get():
            if (wake[0] is not member or body.get("assistant_id") != TEAM_MEMBER
                    or body.get("context") is not None or body.get("input") != wake[1]
                    or body.get("multitask_strategy") != "reject"):
                return 403, {"detail": "A matching inbox wake-up is required."}
            if (thread.job is not asyncio.current_task() or thread.session is None
                    or thread.status != "idle" or member.status != "starting"):
                return 409, {"detail": "The teammate already has an active run."}
            return 200, self._accept_run(thread)
        if (self._recruiting.get() is not member or thread.opening is not None
                or body.get("assistant_id") != TEAM_MEMBER or body.get("context") is not None
                or body.get("input") != {"messages": [{"role": "user", "content": member.id}]}):
            return 403, {"detail": "A matching initial recruitment is required."}
        # Wait for checkpoint/session setup so a setup failure can roll back the
        # recruitment. Shield setup to let rollback collect a connection even
        # when Main is cancelled during SQLite initialization.
        thread.opening = asyncio.create_task(self._open(thread), context=Context())
        await asyncio.shield(thread.opening)
        record = self._accept_run(thread)
        thread.initial_run_id = member.run_id
        return 200, record

    def _accept_run(self, thread: _Thread) -> dict:
        member = thread.member
        member.run_id = str(uuid4())
        thread.runs[member.run_id] = "pending"
        member.status = "starting"
        thread.status = "busy"
        return self._run_record(thread, member.run_id)

    async def _open(self, thread: _Thread) -> None:
        thread.session = await self._open_teammate(thread.member)

    def start(self, member: Teammate) -> None:
        """Start the accepted run once its native Command has been validated."""
        thread = self._threads[member.thread_id]
        if self._closed or thread.session is None or thread.job is not None:
            raise RuntimeError("The accepted run is unavailable.")
        thread.job = asyncio.create_task(self._execute(thread, ()), context=Context())

    def wake(self, member: Teammate, messages: tuple[HumanMessage, ...]) -> bool:
        """Reserve one wake-up for a trusted batch before making the SDK call."""
        thread = self._threads.get(member.thread_id)
        if (self._closed or thread is None or thread.session is None
                or member.status != "idle" or (
                    thread.job is not None and thread.job is not asyncio.current_task() and not thread.job.done()
                )):
            return False
        member.status = "starting"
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
            member.status = thread.status = "error"
            if member.run_id != previous_run:
                thread.runs[member.run_id] = "interrupted" if isinstance(exc, asyncio.CancelledError) else "error"
            self._on_finished(member, messages)
            if isinstance(exc, asyncio.CancelledError):
                raise
            return
        finally:
            self._waking.reset(token)
        await self._execute(thread, messages)

    async def _execute(self, thread: _Thread, messages: tuple[HumanMessage, ...]) -> None:
        member = thread.member
        session = thread.session
        run_id = member.run_id
        member.status = thread.runs[run_id] = "running"
        try:
            if messages:
                await session.prompt("", record_user=False, prepared_messages=list(messages))
            else:
                await session.prompt(f"Your name is {member.name}.\nAssignment from Main: {member.instructions}")
        except asyncio.CancelledError:
            member.status = thread.status = "error"
            thread.runs[run_id] = "interrupted"
            raise
        except Exception:
            member.status = thread.status = thread.runs[run_id] = "error"
        else:
            member.status = thread.status = "idle"
            thread.runs[run_id] = "success"
        finally:
            # The session has released its turn before the next wake can reserve it.
            self._on_finished(member, messages)

    def _thread_record(self, thread: _Thread) -> dict:
        member = thread.member
        if self._observing_initial.get():
            # DeepAgents normally follows later runs when a completed run's
            # thread is busy again. Inbox wakes are independent of recruitment.
            status = "idle" if thread.runs.get(thread.initial_run_id) == "success" else thread.status
            completion = f"{member.name} completed the initial assignment turn."
        else:
            status = thread.status
            completion = f"{member.name} is idle."
        messages = [{"role": "assistant", "content": completion}] if status == "idle" and thread.runs else []
        return {"thread_id": member.thread_id, "status": status, "metadata": thread.metadata,
                "created_at": thread.created_at, "updated_at": thread.created_at,
                "interrupts": {}, "values": {"messages": messages}}

    @staticmethod
    def _run_record(thread: _Thread, run_id: str) -> dict:
        return {"thread_id": thread.member.thread_id, "run_id": run_id,
                "assistant_id": TEAM_MEMBER, "status": thread.runs[run_id], "metadata": {},
                "created_at": thread.created_at, "updated_at": thread.created_at}

    async def abort(self, member: Teammate) -> None:
        thread = self._threads.pop(member.thread_id, None)
        try:
            if thread is not None:
                if thread.opening is not None:
                    await asyncio.gather(thread.opening, return_exceptions=True)
                if thread.session is not None:
                    await thread.session.close(persist=False)
                    thread.session.store.delete(thread.session.id)
        finally:
            self.registry.release(member)

    async def close(self, *, persist: bool) -> None:
        if self._closed:
            return
        self._closed = True
        threads = tuple(self._threads.values())
        self._threads.clear()
        jobs = [thread.job for thread in threads if thread.job is not None]
        for job in jobs:
            if not job.done():
                job.cancel()
        try:
            await asyncio.gather(*jobs, *(t.opening for t in threads if t.opening is not None), return_exceptions=True)
            for thread in threads:
                if thread.session is not None:
                    await thread.session.close(persist=persist)
                    if thread.job is None:
                        thread.session.store.delete(thread.session.id)
                thread.member.status = "closed"
        finally:
            await self._http.aclose()
