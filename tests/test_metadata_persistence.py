"""Regression coverage for atomic harness metadata replacement."""

from __future__ import annotations

import asyncio
import errno
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import AsyncMock, call, patch

from agent.teams.delivery import TeamDelivery
from agent.teams.sessions import local_delivery
from session.store import SessionStore, write_json_atomically


def access_denied(winerror: int = 5) -> PermissionError:
    error = PermissionError(errno.EACCES, "Access denied")
    error.winerror = winerror
    return error


class AtomicMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "session.json"
        self.old = {"events": ["previous work"]}
        self.new = {"events": ["previous work", "new work"]}
        write_json_atomically(self.path, self.old)

    def assert_contents(self, expected: dict) -> None:
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), expected)
        self.assertEqual(list(self.directory.iterdir()), [self.path])

    def test_immediate_success_has_no_delay(self) -> None:
        replace = Path.replace
        with (
            patch("session.store.platform", "win32"),
            patch("session.store.sleep") as wait,
            patch.object(Path, "replace", autospec=True, side_effect=replace) as attempt,
        ):
            write_json_atomically(self.path, self.new)

        attempt.assert_called_once()
        wait.assert_not_called()
        self.assert_contents(self.new)

    def test_transient_denial_reuses_the_same_flushed_file(self) -> None:
        replace = Path.replace
        sources = []

        def deny_twice(source: Path, target: Path) -> Path:
            sources.append(source)
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), self.new)
            if len(sources) <= 2:
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), self.old)
                raise access_denied()
            return replace(source, target)

        with (
            patch("session.store.platform", "win32"),
            patch("session.store.sleep") as wait,
            patch.object(Path, "replace", autospec=True, side_effect=deny_twice),
            self.assertLogs("mira.persistence", level="DEBUG") as logs,
        ):
            write_json_atomically(self.path, self.new)

        self.assertEqual(sources, [sources[0]] * 3)
        self.assertEqual(wait.call_args_list, [call(0.025), call(0.05)])
        self.assertEqual([entry.levelname for entry in logs.records], ["DEBUG"] * 3)
        self.assertIn("succeeded", logs.output[-1])
        self.assert_contents(self.new)

    def test_persistent_denial_preserves_destination_and_cleans_up(self) -> None:
        failures = [access_denied() for _ in range(7)]
        with (
            patch("session.store.platform", "win32"),
            patch("session.store.sleep") as wait,
            patch.object(Path, "replace", autospec=True, side_effect=failures) as attempt,
            self.assertLogs("mira.persistence", level="DEBUG") as logs,
            self.assertRaises(PermissionError) as raised,
        ):
            write_json_atomically(self.path, self.new)

        self.assertIs(raised.exception, failures[-1])
        self.assertEqual(attempt.call_count, 7)
        self.assertEqual(
            wait.call_args_list, [call(0.025), call(0.05), call(0.1), call(0.2), call(0.4), call(0.4)],
        )
        self.assertEqual([entry.levelname for entry in logs.records], ["DEBUG"] * 6)
        self.assert_contents(self.old)

    def test_unrelated_errors_and_non_windows_do_not_retry(self) -> None:
        cases = (
            ("win32", OSError(errno.ENOSPC, "Disk full")),
            ("win32", PermissionError(errno.EACCES, "Missing Windows code")),
            ("win32", access_denied(32)),
            ("win32", access_denied(33)),
            ("linux", access_denied()),
        )
        for platform, failure in cases:
            with (
                self.subTest(platform=platform, winerror=getattr(failure, "winerror", None)),
                patch("session.store.platform", platform),
                patch("session.store.sleep") as wait,
                patch.object(Path, "replace", autospec=True, side_effect=failure) as attempt,
                self.assertRaises(OSError) as raised,
            ):
                write_json_atomically(self.path, self.new)

            self.assertIs(raised.exception, failure)
            attempt.assert_called_once()
            wait.assert_not_called()
            self.assert_contents(self.old)

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows file sharing semantics")
    def test_real_persistent_reader_preserves_the_previous_file(self) -> None:
        with (
            self.path.open(encoding="utf-8") as reader,
            patch("session.store.sleep") as wait,
        ):
            with self.assertRaises(PermissionError) as raised:
                write_json_atomically(self.path, self.new)
            self.assertEqual(json.load(reader), self.old)

        self.assertEqual(raised.exception.winerror, 5)
        self.assertEqual(wait.call_count, 6)
        self.assert_contents(self.old)

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows file sharing semantics")
    def test_real_concurrent_readers_leave_complete_json(self) -> None:
        release = threading.Event()

        def read_while_open(opened: threading.Event) -> dict:
            # Ordinary Python readers on Windows keep the destination from being replaced.
            with self.path.open(encoding="utf-8") as stream:
                opened.set()
                if not release.wait(timeout=5):
                    raise TimeoutError("Replacement did not reach the retry delay")
                return json.load(stream)

        with ThreadPoolExecutor(max_workers=2) as pool:
            opened = [threading.Event(), threading.Event()]
            readers = [pool.submit(read_while_open, event) for event in opened]

            def let_readers_finish(delay: float) -> None:
                release.set()
                for reader in readers:
                    self.assertEqual(reader.result(timeout=5), self.old)
                sleep(delay)

            try:
                for event in opened:
                    self.assertTrue(event.wait(timeout=5), "Windows reader did not open the file")
                with patch("session.store.sleep", side_effect=let_readers_finish) as wait:
                    write_json_atomically(self.path, self.new)
                wait.assert_called_once_with(0.025)
            finally:
                release.set()

        self.assert_contents(self.new)


class MetadataOwnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_session_save_uses_the_shared_retry(self) -> None:
        store = SessionStore(self.directory)
        record = store.load("test", resume=False, workspace=self.directory)
        record["custom_title"] = "Updated title"
        replace = Path.replace
        denied = False

        def deny_once(source: Path, target: Path) -> Path:
            nonlocal denied
            self.assertEqual(target, store.path("test"))
            if not denied:
                denied = True
                raise access_denied()
            return replace(source, target)

        with (
            patch("session.store.platform", "win32"),
            patch("session.store.sleep") as wait,
            patch.object(Path, "replace", autospec=True, side_effect=deny_once),
        ):
            store.save_metadata(record)

        wait.assert_called_once_with(0.025)
        self.assertEqual(store.read(store.path("test"))["custom_title"], "Updated title")

    async def test_team_save_keeps_the_next_writer_ordered_behind_a_retry(self) -> None:
        path = self.directory / "team.json"
        delivery = local_delivery(path, AsyncMock())
        delivery.save()
        await asyncio.sleep(0)
        replace = Path.replace
        snapshots = []

        async def next_save() -> None:
            delivery._waiting = False
            delivery.save()

        def deny_first_replace(source: Path, target: Path) -> Path:
            self.assertEqual(target, path)
            snapshots.append(TeamDelivery.read(source)["waiting"])
            if len(snapshots) == 1:
                raise access_denied()
            return replace(source, target)

        with (
            patch("session.store.platform", "win32"),
            patch("session.store.sleep") as wait,
            patch.object(Path, "replace", autospec=True, side_effect=deny_first_replace),
        ):
            second_writer = asyncio.create_task(next_save())
            delivery._waiting = True
            delivery.save()
            self.assertTrue(TeamDelivery.read(path)["waiting"])
            await second_writer

        wait.assert_called_once_with(0.025)
        self.assertEqual(snapshots, [True, True, False])
        self.assertFalse(TeamDelivery.read(path)["waiting"])
        self.assertEqual(list(self.directory.iterdir()), [path])
