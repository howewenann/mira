"""Session timing and streaming durability contracts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.support.scripted import start_scripted, answer
from session.dashboard import ExecutionClock
from session.recorder import SessionRecorder
from session.store import SessionStore


class ActivityTests(unittest.IsolatedAsyncioTestCase):
    def test_overlapping_turns_exclude_idle_time(self):
        record = {"dashboard": {"duration_seconds": 10}}
        clock = ExecutionClock(record)
        with patch("session.dashboard.monotonic", side_effect=[5, 7, 10, 90, 91]):
            clock.start()
            clock.start()
            clock.stop()
            clock.stop()
            clock.start()
            clock.stop()
        self.assertEqual(record["dashboard"]["duration_seconds"], 16)

    def test_stream_burst_coalesces_and_flushes_each_message(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        store = SessionStore(root)
        record = store.new("live", root)
        recorder = SessionRecorder(record, store, "action")
        with patch.object(store, "save", wraps=store.save) as save, patch("session.recorder.time") as time:
            time.monotonic.return_value = 1
            for _ in range(100):
                recorder.reasoning_delta("a")
            time.monotonic.return_value = 1.3
            recorder.text_delta("hello")
            recorder.text_delta(" world")
            recorder.finish_main()
            self.assertEqual(save.call_count, 3)
        events = store.read(store.path("live"))["events"]
        self.assertEqual([e["text"] for e in events], ["a" * 100, "hello world"])

    async def test_reopen_team_history_does_not_bump_recency(self):
        async def reply(messages):
            return answer("done")
        app = await start_scripted(self, reply)
        session = await app._open_team_session()
        _, run = session.route_team_prompt("Build a board", default_lead=True)
        await run
        await session.close()
        summary = app.list_sessions()[0]
        self.assertTrue(summary["team_session"])
        self.assertEqual(summary["latest_user_prompt"], "Build a board")
        self.assertEqual(summary["title"], "Build a board")
        reopened = await app.open_session(session.id)
        await reopened.close()
        self.assertEqual(app.list_sessions()[0]["updated_at"], summary["updated_at"])
