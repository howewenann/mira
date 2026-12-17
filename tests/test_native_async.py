"""Ordinary session and project async execution, independent of optional features."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from deepagents.middleware import async_subagents

from tests.support.scripted import answer, results, start_scripted, state


class NativeSessionTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def test_ordinary_sessions_can_be_reopened_renamed_pinned_and_deleted(self):
        async def script(messages):
            return answer("Ordinary response")

        app = await self.start(script)
        session = await app.open_session()
        self.assertEqual((await session.prompt("Ordinary request")).final_text, "Ordinary response")
        app.update_session(session.id, title="  Ordinary  conversation  ", pinned=True)
        reopened = await app.open_session(session.id)
        self.assertEqual(session.runtime_state, "closed")
        self.assertIsNot(reopened, session)
        self.assertTrue(app.session_exists(session.id))
        history, = app.list_sessions()
        self.assertEqual(history["custom_title"], "Ordinary conversation")
        self.assertTrue(history["pinned"])
        self.assertEqual(history["latest_user_prompt"], "Ordinary request")
        self.assertTrue(await app.delete_session(session.id))
        self.assertEqual(reopened.runtime_state, "closed")
        self.assertFalse(app.session_exists(session.id))
        self.assertEqual(app.list_sessions(), [])

    async def test_native_project_task_survives_reopen(self):
        async def script(messages):
            if "launch" not in results(messages):
                return answer("", {"name": "start_async_task", "id": "launch", "args": {
                    "subagent_type": "worker", "description": "Run a project job",
                }})
            return answer("Done")

        app = await self.start(script)
        project = {"name": "worker", "description": "Project worker", "graph_id": "project-graph",
                   "url": "https://project.invalid"}
        app.action_resources = replace(app.action_resources, subagents=[project])
        client = SimpleNamespace(
            threads=SimpleNamespace(create=AsyncMock(return_value={"thread_id": "project-thread"})),
            runs=SimpleNamespace(create=AsyncMock(return_value={"run_id": "project-run"}),
                                 get=AsyncMock(return_value={"run_id": "project-run", "status": "running"})),
        )
        with patch.object(async_subagents, "get_client", return_value=client):
            session = await app.open_session()
            await session.prompt("Launch")
            session = await app.open_session(session.id)
            await session.prompt("Check")
            task = (await state(session))["async_tasks"]["project-thread"]
            self.assertEqual((task["run_id"], task["status"]), ("project-run", "running"))
            client.threads.create.assert_awaited_once()
            client.runs.create.assert_awaited_once()
