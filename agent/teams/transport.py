"""Loopback Agent Protocol for the native launch and observation of teammates."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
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
    run_status: str = "pending"


class InProcessAsyncTaskTransport:
    """Serve one team's SDK client and own its independent session executions."""

    def __init__(self, open_teammate: Callable[[Teammate], Awaitable[MiraSession]]) -> None:
        self.registry = TeamRegistry()
        self._open_teammate = open_teammate
        self._threads: dict[str, _Thread] = {}
        self._recruiting: ContextVar[Teammate | None] = ContextVar("mira_recruiting", default=None)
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
            run_id = thread.member.run_id
            if route == ["runs"]:
                return 200, [self._run_record(thread)] if run_id else []
            if run_id and route == ["runs", run_id]:
                return 200, self._run_record(thread)
        return 404, {"detail": "Unknown team endpoint."}

    async def _create_run(self, thread: _Thread, body: dict) -> tuple[int, dict]:
        member = thread.member
        if (self._recruiting.get() is not member or thread.opening is not None
                or body.get("assistant_id") != TEAM_MEMBER or body.get("context") is not None
                or body.get("input") != {"messages": [{"role": "user", "content": member.id}]}):
            return 403, {"detail": "A matching initial recruitment is required."}
        # Wait for checkpoint/session setup so a setup failure can roll back the
        # recruitment. Shield setup to let rollback collect a connection even
        # when Main is cancelled during SQLite initialization.
        thread.opening = asyncio.create_task(self._open(thread), context=Context())
        await asyncio.shield(thread.opening)
        member.run_id = str(uuid4())
        member.status = "starting"
        thread.status = "busy"
        return 200, self._run_record(thread)

    async def _open(self, thread: _Thread) -> None:
        thread.session = await self._open_teammate(thread.member)

    def start(self, member: Teammate) -> None:
        """Start the accepted run once its native Command has been validated."""
        thread = self._threads[member.thread_id]
        if self._closed or thread.session is None or thread.job is not None:
            raise RuntimeError("The accepted run is unavailable.")
        thread.job = asyncio.create_task(self._execute(thread, thread.session), context=Context())

    async def _execute(self, thread: _Thread, session: MiraSession) -> None:
        member = thread.member
        member.status = thread.run_status = "running"
        try:
            await session.prompt(f"Your name is {member.name}.\nAssignment from Main: {member.instructions}")
        except asyncio.CancelledError:
            member.status = thread.status = "error"
            thread.run_status = "interrupted"
            raise
        except Exception:
            member.status = thread.status = thread.run_status = "error"
        else:
            member.status = thread.status = "idle"
            thread.run_status = "success"

    @staticmethod
    def _thread_record(thread: _Thread) -> dict:
        member = thread.member
        messages = [{"role": "assistant", "content": f"{member.name} is idle."}] if thread.run_status == "success" else []
        return {"thread_id": member.thread_id, "status": thread.status, "metadata": thread.metadata,
                "created_at": thread.created_at, "updated_at": thread.created_at,
                "interrupts": {}, "values": {"messages": messages}}

    @staticmethod
    def _run_record(thread: _Thread) -> dict:
        return {"thread_id": thread.member.thread_id, "run_id": thread.member.run_id,
                "assistant_id": TEAM_MEMBER, "status": thread.run_status, "metadata": {},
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
