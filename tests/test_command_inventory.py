"""Cross-check command discoverability against real dispatch and public catalogs."""
from __future__ import annotations

import ast
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from agent.mcp.models import PromptArgument, PromptSpec
from cli.commands import _run_one_shot_core
from ui.textual.app import DESTRUCTIVE_HISTORY_COMMANDS
from ui.textual.commands.dispatcher import help_table
from ui.textual.commands.help import command_help_entries, command_insertion
from ui.textual.runtime_report import prompts_table
from ui.textual.widgets.autocomplete_input import command_items, native_command_items


class CommandInventoryTests(unittest.TestCase):
    def test_native_registry_covers_actual_dispatch_including_app_only_commands(self):
        implemented = set(DESTRUCTIVE_HISTORY_COMMANDS)
        for filename, function in (("ui/textual/app.py", "submit_prompt"),
                                   ("ui/textual/commands/dispatcher.py", "handle_command")):
            tree = ast.parse(Path(filename).read_text(encoding="utf-8"))
            dispatch = next(node for node in ast.walk(tree)
                            if isinstance(node, ast.AsyncFunctionDef) and node.name == function)
            implemented.update(node.value for node in ast.walk(dispatch)
                               if isinstance(node, ast.Constant) and isinstance(node.value, str)
                               and re.fullmatch(r"/[a-z][a-z0-9]*(?:-[a-z0-9]+)*", node.value))
        # These two fixture demos are deliberately internal, not user commands.
        internal = {"/workflow-demo", "/workflow-demo-phase2"}
        entries = list(command_help_entries())
        tokens = [command_insertion(usage) for usage, _ in entries]
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertEqual(set(tokens), implemented - internal)
        self.assertTrue(internal <= implemented)
        self.assertEqual({item.insertion for item in native_command_items("")}, set(tokens))
        self.assertEqual(set(tokens), {command_insertion(str(cell)) for cell in help_table().columns[0]._cells
                                      if str(cell).startswith("/")})
        self.assertTrue(all(description for _, description in entries))

    def test_recovery_aliases_usage_and_retired_commands_are_accurate(self):
        entries = dict(command_help_entries())
        self.assertIn("interrupted operation", entries["/continue"])
        self.assertIn("side effects", entries["/continue"])
        self.assertIn("alias of /exit", entries["/quit"])
        self.assertIn("/plan [prompt]", entries)
        self.assertIn("/goal <prompt>", entries)
        for obsolete in ("/model", "/config", "/plans", "/workflow-demo", "/workflow-demo-phase2"):
            self.assertNotIn(obsolete, entries)
        self.assertEqual(native_command_items("continue")[0].insertion, "/continue")
        self.assertEqual(native_command_items("quit")[0].insertion, "/quit")

    def test_user_reference_covers_every_native_command(self):
        reference = Path("docs/advanced.md").read_text(encoding="utf-8")
        for usage, _description in command_help_entries():
            self.assertIn(f"`{command_insertion(usage)}", reference)

    def test_registered_help_and_completion_share_usage_and_descriptions(self):
        from tests.test_textual_app import make_app

        async def resolve(values):
            return []

        prompt = PromptSpec("/mcp__review__file", "Review a file", (
            PromptArgument("file"), PromptArgument("focus", required=False)), "mcp", resolve)
        app = make_app(resource_metadata={"skills": [{"name": "review", "description": "Review code"}]})
        app.application.mcp_manager = SimpleNamespace(prompt_registry=SimpleNamespace(specs={prompt.command: prompt}))
        app.application.workflow_registry = SimpleNamespace(specs={"research": SimpleNamespace(
            command="/workflow__research", usage="/workflow__research topic=<str> [depth=<int>]",
            name="research", inputs=(),
        )})
        catalog = app.application.commands()
        self.assertEqual({entry.kind for entry in catalog}, {"prompt", "skill", "workflow"})
        self.assertTrue(all(not entry.command.startswith("/continue") for entry in catalog))
        items = command_items("", *(tuple(entry for entry in catalog if entry.kind == kind)
                                    for kind in ("prompt", "skill", "workflow")))
        table = help_table(commands=catalog)
        help_rows = {str(command): str(description) for command, description in
                     zip(table.columns[0]._cells, table.columns[1]._cells)}
        for entry in catalog:
            item = next(item for item in items if item.insertion == entry.command)
            self.assertEqual(item.display, entry.usage)
            self.assertEqual(item.description, entry.description)
            self.assertEqual(help_rows[entry.usage.replace("[", "\\[")], entry.description)
        self.assertEqual(next(entry.usage for entry in catalog if entry.kind == "skill"), "/skill__review [request]")
        self.assertEqual(prompt.usage, "/mcp__review__file file=<file> [focus=<focus>]")
        self.assertEqual(prompts_table(app.application.commands("prompt")).columns[2]._cells[0].plain,
                         "file=<file> [focus=<focus>]")


class OneShotCommandAvailabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_shot_has_no_textual_slash_command_dispatch(self):
        session = SimpleNamespace(resume_pending=AsyncMock(), prompt=AsyncMock())
        # One-shot takes task text, not the interactive Textual command language.
        await _run_one_shot_core({"core_session": session}, "/help")
        session.prompt.assert_awaited_once_with("/help", prepared_messages=None, attachments=[], rubric_override=None)
        session.resume_pending.assert_awaited_once()
