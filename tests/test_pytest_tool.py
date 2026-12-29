"""Policy and process boundaries for bundled pytest."""

import asyncio
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent.factory import _write_interrupts
from agent.resources.builder import build_resources
from config.settings import DEFAULT_SETTINGS, set_tool_always_allow, set_tool_enabled, tool_policy
from tests.support.scripted import answer, results, start_scripted


class PytestToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.root / "tests").mkdir()
        self.resources = build_resources(self.root, create_examples=False, settings=DEFAULT_SETTINGS)
        self.tool = next(t for t in self.resources.tools if t.name == "pytest")

    def test_group_and_approval_independent_of_execute(self):
        self.assertEqual(self.tool.metadata["group"], "Testing")
        policy = tool_policy(DEFAULT_SETTINGS, "pytest")
        self.assertTrue(policy.enabled)
        self.assertFalse(policy.plan_access or policy.always_allow or policy.rubric or policy.ptc)
        self.assertIn("pytest", _write_interrupts(DEFAULT_SETTINGS, self.resources.metadata["tools"]))
        settings = set_tool_enabled(DEFAULT_SETTINGS, "pytest", False)
        bundle = build_resources(self.root, create_examples=False, settings=settings)
        self.assertNotIn("pytest", [t.name for t in bundle.tools])

    async def test_pytest_approval_and_shell_modes_are_independent(self):
        async def script(messages):
            if "check" not in results(messages):
                return answer("", {"id": "check", "name": name, "args": args})
            return answer("done")

        app = await start_scripted(self, script)
        (app.workspace / "tests").mkdir()
        for name, enabled, auto, decision in (
            ("pytest", False, False, "reject_once"),
            ("execute", True, False, "allow_once"),
            ("execute", True, True, None),
        ):
            args = {"command": "echo MIRA_EXECUTE_OK"} if enabled else {"path": "tests"}
            settings = set_tool_enabled(app.settings(), "execute", enabled)
            settings = set_tool_always_allow(settings, "execute", auto)
            ok, message = await app.apply_settings(settings)
            self.assertTrue(ok, message)
            session = await app.open_session()
            app.frontend.request = AsyncMock(return_value=[{"type": decision}])
            await session.prompt("Run the check")
            visible = self.model.tool_names[session.id]
            self.assertEqual("execute" in visible, enabled)
            self.assertIn("pytest", visible)
            self.assertEqual(app.frontend.request.await_count, int(bool(decision)))
            result = next(e for e in session.record["events"] if e["type"] == "tool_result")
            if enabled:
                self.assertIn("MIRA_EXECUTE_OK", result["output"])
            else:
                self.assertNotIn("pytest passed", result["output"])

    async def test_selected_interpreter_without_shell(self):
        python = self.root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        for env, prefix in (
            ({"mode": "system"}, [sys.executable]),
            ({"mode": "venv", "path": str(python)}, [str(python)]),
            ({"mode": "conda_name", "name": "demo"}, ["conda", "run", "--no-capture-output", "-n", "demo", "python"]),
            ({"mode": "conda_prefix", "prefix": str(self.root)},
             ["conda", "run", "--no-capture-output", "-p", str(self.root), "python"]),
        ):
            with self.subTest(env=env), patch("asyncio.create_subprocess_exec") as spawn:
                settings = {"hitl": {"execute_env": env}}
                tools = build_resources(self.root, create_examples=False, settings=settings).tools
                spawn.return_value.stdout.read.return_value = b""
                spawn.return_value.returncode = 0
                await next(t for t in tools if t.name == "pytest").ainvoke({})
                self.assertEqual(spawn.call_args.args[:-2], (*prefix, "-m", "pytest"))

    async def test_paths_filters_and_exit(self):
        with patch("asyncio.create_subprocess_exec") as spawn:
            for path in ("../", "-x", "//outside", "@options", "/missing"):
                self.assertIn("workspace", await self.tool.ainvoke({"path": path}))
            spawn.assert_not_called()
            process = spawn.return_value
            process.stdout.read.side_effect = [b"passed", b"", b"No module named pytest", b""]
            process.returncode = 0
            result = await self.tool.ainvoke({"path": "/tests", "keyword": "a or b", "stop_on_failure": True})
            self.assertIn("passed", result)
            self.assertEqual(spawn.call_args.args[-6:], ("-m", "pytest", "-k=a or b", "-x", "--", str(self.root / "tests")))
            process.returncode = 1
            self.assertIn("No module named pytest", await self.tool.ainvoke({}))

    async def test_timeout_reports_failure_and_reaps_process(self):
        with patch("asyncio.create_subprocess_exec") as spawn:
            process = spawn.return_value
            process.returncode = None
            process.kill = Mock()
            process.stdout.read = AsyncMock(side_effect=TimeoutError)
            self.assertIn("exceeded", await self.tool.ainvoke({}))
            process.kill.assert_called_once()
            process.wait.assert_awaited()

    async def test_cancel_terminates_process(self):
        with patch("asyncio.create_subprocess_exec") as spawn:
            process = spawn.return_value
            process.returncode = None
            process.kill = Mock()
            process.stdout.read = AsyncMock(side_effect=asyncio.CancelledError)
            with self.assertRaises(asyncio.CancelledError):
                await self.tool.ainvoke({})
            process.kill.assert_called_once()
            process.wait.assert_awaited()
