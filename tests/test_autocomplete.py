"""Focused unit tests for autocomplete matching and project glob projection."""

from __future__ import annotations

from core.application.files import discover_project_files

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any

from agent.mcp.models import MCPResource, PromptArgument, PromptSpec
from mira.api import CommandInfo
from ui.textual.commands.help import COMMAND_HELP_SECTIONS, command_help_entries
from ui.textual.widgets.autocomplete_input import (
    CompletionItem,
    _completion_row,
    attachment_items,
    command_items,
    completion_fragment,
    file_items,
    workflow_command_items,
)


class TreeBackend:
    """Backend ls double that exposes requested directories."""

    def __init__(self, entries: dict[str, list[dict[str, Any]]]) -> None:
        self.entries = entries
        self.requests: list[str] = []

    async def als(self, path: str) -> Any:
        self.requests.append(path)
        return SimpleNamespace(entries=self.entries.get(path, []))


class AutocompleteModelTests(unittest.TestCase):
    def test_help_and_autocomplete_share_one_command_registry(self) -> None:
        self.assertEqual(list(command_help_entries()), [item for _, entries in COMMAND_HELP_SECTIONS for item in entries])

    def test_commands_come_from_help_source_and_are_alphabetical(self) -> None:
        help_entries = dict(command_help_entries())
        items = command_items("he")
        self.assertTrue(items)
        self.assertEqual([item.display for item in items], sorted(item.display for item in items))
        for item in items:
            self.assertEqual(item.description, help_entries[item.display])

    def test_command_insertion_is_always_the_exact_command_token(self) -> None:
        self.assertFalse(command_items("goal", team=True))
        self.assertEqual(next(item for item in command_items("goal") if item.display == "/goal <prompt>").insertion, "/goal")
        self.assertEqual(next(item for item in command_items("plan") if item.display == "/plan [prompt]").insertion, "/plan")
        self.assertEqual(command_items("help")[0].insertion, "/help")

    def test_reload_commands_are_ordinary_exact_token_candidates(self) -> None:
        items = command_items("rel")

        self.assertEqual([item.display for item in items], ["/reload", "/reload-runtime"])
        self.assertEqual([item.insertion for item in items], ["/reload", "/reload-runtime"])
        self.assertTrue(all(item.kind == "native_command" for item in items))
        self.assertTrue(all(_completion_row(item).plain.startswith("CMND  ") for item in items))

    def test_upload_clear_commands_are_discoverable_native_commands(self) -> None:
        items = command_items("uploads")

        self.assertEqual(
            [item.display for item in items],
            ["/clear-all-uploads", "/clear-uploads"],
        )
        self.assertEqual(
            [item.insertion for item in items],
            ["/clear-all-uploads", "/clear-uploads"],
        )

    def test_native_and_prompt_commands_keep_explicit_kinds_and_full_usage(self) -> None:
        async def resolve(_values: dict[str, str]) -> list[Any]:
            return []

        prompt = PromptSpec(
            command="/prompt__review",
            description="Review code",
            arguments=(PromptArgument("file"), PromptArgument("focus", required=False)),
            source="local",
            resolver=resolve,
        )
        registry = (CommandInfo(prompt.command, prompt.usage, prompt.description, arguments=prompt.arguments),)

        native = next(item for item in command_items("goal", registry) if item.display.startswith("/goal "))
        reusable = next(item for item in command_items("review", registry))

        self.assertEqual(native.kind, "native_command")
        self.assertEqual(native.insertion, "/goal")
        self.assertEqual(reusable.kind, "prompt_command")
        self.assertEqual(reusable.display, "/prompt__review file=<file> [focus=<focus>]")
        self.assertEqual(reusable.insertion, "/prompt__review")

    def test_skill_commands_use_dynamic_registry_and_custom_tool_green(self) -> None:
        registry = (
            CommandInfo("/skill__review", "/skill__review [request]", "Review code.", kind="skill"),
            CommandInfo("/skill__skill-creator", "/skill__skill-creator [request]", "Create skills.", kind="skill"),
        )
        review = next(item for item in command_items("review", None, registry))
        creator = next(item for item in command_items("creator", None, registry))

        self.assertEqual(review.kind, "skill_command")
        self.assertEqual(review.display, "/skill__review [request]")
        self.assertEqual(review.insertion, "/skill__review")
        self.assertEqual(creator.display, "/skill__skill-creator [request]")
        rendered = _completion_row(review)
        self.assertTrue(rendered.plain.startswith("SKIL  "))
        self.assertIn("#78d5cf", str(rendered.spans[0].style))
        self.assertTrue(any(item.kind == "native_command" for item in command_items("skill", None, registry)))

    def test_workflow_commands_use_dynamic_registry_and_wflw_label(self) -> None:
        spec = SimpleNamespace(
            command="/workflow__research",
            usage="/workflow__research topic=<str> [depth=<int>]",
        )
        registry = (CommandInfo(spec.command, spec.usage, kind="workflow"),)

        item = workflow_command_items("research", registry)[0]

        self.assertEqual(item.kind, "workflow_command")
        self.assertEqual(item.display, spec.usage)
        self.assertEqual(item.insertion, spec.command)
        self.assertTrue(_completion_row(item).plain.startswith("WFLW  "))
        self.assertIn(
            spec.usage,
            [candidate.display for candidate in command_items("research", None, None, registry)],
        )

    def test_command_description_matches_do_not_displace_the_typed_command(self) -> None:
        self.assertEqual([item.display for item in command_items("too")], ["/tools"])

    def test_filtering_is_literal_substring_not_fuzzy(self) -> None:
        self.assertEqual(command_items("hlep"), [])
        self.assertTrue(any(item.display == "/help" for item in command_items("elp")))

    def test_slash_activation_requires_first_space_free_token_and_cursor_inside(self) -> None:
        self.assertIsNotNone(completion_fragment("/help", 3))
        self.assertIsNone(completion_fragment("/help text", 3))
        self.assertIsNone(completion_fragment("Review /he", 10))

    def test_file_filtering_is_case_insensitive_and_alphabetical(self) -> None:
        paths = [f"src/Auth{index:02}.py" for index in range(12)] + ["SRC/auth.py"]
        items = file_items(paths, "aUtH")
        self.assertEqual(len(items), 13)
        self.assertEqual(
            [item.display for item in items],
            sorted((item.display for item in items), key=lambda value: (value.casefold(), value)),
        )

    def test_project_walk_prunes_noisy_directories_before_descending(self) -> None:
        backend = TreeBackend(
            {
                "/": [
                    {"path": "/src/", "is_dir": True},
                    {"path": "/build/", "is_dir": True},
                    {"path": "/.git/", "is_dir": True},
                    {"path": "/README.md", "is_dir": False},
                ],
                "/src": [
                    {"path": "/src/auth.py", "is_dir": False},
                    {"path": "/src/building.py", "is_dir": False},
                ],
                "/build": [{"path": "/build/generated.py", "is_dir": False}],
                "/.git": [{"path": "/.git/config", "is_dir": False}],
            }
        )

        self.assertEqual(
            asyncio.run(discover_project_files(backend)),
            ["README.md", "src/auth.py", "src/building.py"],
        )
        self.assertEqual(backend.requests, ["/", "/src"])

    def test_discovery_skips_generated_caches_but_keeps_workspace_files(self) -> None:
        backend = TreeBackend({
            "/": [{"path": "/.mira/", "is_dir": True}, {"path": "/src/", "is_dir": True}],
            "/.mira": [
                {"path": "/.mira/cache/", "is_dir": True},
                {"path": "/.mira/settings.yml", "is_dir": False},
                {"path": "/.mira/skills/", "is_dir": True},
            ],
            "/.mira/skills": [{"path": "/.mira/skills/example.md", "is_dir": False}],
            "/src": [
                {"path": "/src/.pytest_cache/", "is_dir": True},
                {"path": "/src/cache/", "is_dir": True},
            ],
            "/src/cache": [{"path": "/src/cache/store.py", "is_dir": False}],
        })
        self.assertEqual(asyncio.run(discover_project_files(backend)),
                         [".mira/settings.yml", ".mira/skills/example.md", "src/cache/store.py"])
        self.assertNotIn("/.mira/cache", backend.requests)
        self.assertNotIn("/src/.pytest_cache", backend.requests)

    def test_windows_file_queries_keep_portable_insertions(self) -> None:
        paths = ["src/design notes.md"]
        self.assertEqual(file_items(paths, r"src\design"), file_items(paths, "src/design"))
        for query in [r"src\design", r".\SRC\design", r'"src\design']:
            item, = attachment_items(paths, [], query)
            self.assertEqual(item.insertion, '@"src/design notes.md"')

    def test_paths_with_spaces_use_quoted_insertion(self) -> None:
        item = file_items(["docs/design notes.md"], "notes")[0]
        self.assertEqual(item.insertion, '@"docs/design notes.md"')

    def test_attachment_matches_merge_and_sort_by_exact_display_identifier(self) -> None:
        resource = MCPResource(
            token="mcp__docs__api_reference",
            server="docs",
            uri="docs://api",
            name="API reference",
            description="API documentation",
        )
        tools = [
            {"name": "read_file", "description": "Read a file"},
            {"name": "mcp__github__create_issue", "description": "Create an issue"},
        ]

        items = attachment_items(
            ["src/read_file_notes.py"],
            [resource],
            "",
            tools=tools,
        )

        self.assertEqual(
            [item.display for item in items],
            sorted((item.display for item in items), key=lambda value: (value.casefold(), value)),
        )
        mcp_tool = next(item for item in items if item.kind == "tool" and item.display.startswith("mcp__github"))
        file_item = next(item for item in items if item.kind == "file")
        resource_item = next(item for item in items if item.kind == "mcp_resource")
        self.assertEqual(mcp_tool.insertion, "mcp__github__create_issue")
        self.assertEqual(file_item.insertion, "@src/read_file_notes.py")
        self.assertEqual(resource_item.insertion, "@mcp__docs__api_reference")

    def test_tool_matching_is_literal_substring_without_category_behavior(self) -> None:
        tools = [
            {"name": "read_file", "description": "Read"},
            {"name": "search_tool", "description": "Search"},
        ]

        self.assertEqual(
            [item.display for item in attachment_items([], [], "too", tools=tools)],
            ["search_tool"],
        )
        self.assertEqual(attachment_items([], [], "rfl", tools=tools), [])

    def test_team_completions_preserve_canonical_names_and_explicit_files(self) -> None:
        resource = MCPResource(token="mcp__dev__notes", server="dev", uri="dev://notes",
                               name="Notes", description="")
        sources = dict(teammates=("Lead", "Developer"), tools=[{"name": "development"}],
                       subagents=[{"name": "DevOps"}])
        matches = attachment_items(["Developer"], [resource], "dev", **sources)
        self.assertEqual({item.kind for item in matches}, {"team", "file", "mcp_resource", "tool", "subagent"})
        self.assertEqual(attachment_items(["Developer"], [resource], "DEV", **sources), matches)
        self.assertEqual(attachment_items(["Developer"], [resource], "Dev", **sources), matches)
        self.assertEqual(matches[0].insertion, "@Developer")
        self.assertEqual(next(item.insertion for item in matches if item.kind == "file"), '@"Developer"')
        self.assertEqual([item.insertion for item in attachment_items(["Developer"], [], '"dev', **sources)],
                         ['@"Developer"'])
        self.assertEqual(attachment_items(["README"], [], "", after_addresses=True)[0].insertion, '@"README"')

    def test_completion_rows_use_exact_label_styles_without_coloring_content(self) -> None:
        expected = {
            "team": ("TEAM", "#E58FAA"),
            "tool": ("TOOL", "#78d5cf"),
            "mcp_resource": ("RSRC", "#c7a0e8"),
            "file": ("FILE", "#aeb8be"),
            "native_command": ("CMND", "#d2a957"),
            "prompt_command": ("PRMT", "#8fb9e8"),
            "workflow_command": ("WFLW", "#B7A4E8"),
        }

        for kind, (label, color) in expected.items():
            with self.subTest(kind=kind):
                row = _completion_row(CompletionItem(kind, "identifier", "value", "description"))
                display = "@identifier" if kind == "team" else "identifier"
                self.assertEqual(row.plain, f"{label}  {display}  description")
                self.assertTrue(row.no_wrap)
                self.assertEqual(row.overflow, "ellipsis")
                self.assertEqual(str(row.spans[0].style), f"bold {color}")
                self.assertEqual(str(row.spans[1].style), "#e8edef")
                self.assertEqual(str(row.spans[2].style), "#b8c1c7")

    def test_status_rows_are_unlabelled_muted_and_single_line(self) -> None:
        row = _completion_row(
            CompletionItem("status", "MCP resources unavailable", "", selectable=False)
        )

        self.assertEqual(row.plain, "MCP resources unavailable")
        self.assertEqual(str(row.spans[0].style), "#b8c1c7")
        self.assertTrue(row.no_wrap)
        self.assertEqual(row.overflow, "ellipsis")


if __name__ == "__main__":
    unittest.main()
