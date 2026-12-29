"""Tests for MIRA resource discovery and layering."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deepagents.backends import FilesystemBackend, LocalShellBackend

from agent import factory
from agent.tools.skill_validation import VALIDATE_SKILL_METADATA
from ui.shared.tool_groups import builtin_tool_groups
from agent.middleware.context_overflow import ProviderContextOverflowMiddleware
from agent.middleware import (
    ExecuteToolDescriptionRewriteMiddleware,
    FileReferenceMiddleware,
    ProjectToolErrorMiddleware,
    QUICKJS_MEMORY_LIMIT,
    QUICKJS_PERSISTENCE_MODE,
    QUICKJS_PTC_TOOLS,
    QUICKJS_TIMEOUT_SECONDS,
)
from agent.resources import (
    EXECUTE_ENV_KEYS,
    ProjectShellBackend,
    build_resources,
    execute_env,
    wrap_execute_command,
)
from agent.resources.project_setup import (
    EMPTY_MCP_CONFIGURATION,
    MCP_CONFIGURATION_SCHEMA,
    ensure_project_examples,
)
from agent.tools.discovery import BUILT_IN_TOOL_NAMES, load_tools
from config.settings import DEFAULT_SETTINGS, INBUILT_TOOLS, READ_ONLY_BUILTIN_TOOLS, load_settings, set_subagent_enabled, set_tool_enabled
from core.application import DEFAULT_TOOL_SPECS, resource_specs


class ResourceDiscoveryTests(unittest.TestCase):
    """Tests for default and project resource layering."""

    def test_removed_desktop_feature_is_not_packaged_or_discovered(self) -> None:
        removed = {"screenshot", "click", "click_cell", "type_text", "press_key", "scroll"}
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)
        self.assertFalse(removed & {tool.name for tool in resources.tools})
        self.assertFalse(removed & set(BUILT_IN_TOOL_NAMES))
        self.assertFalse(removed & set(INBUILT_TOOLS))
        self.assertFalse(removed & DEFAULT_SETTINGS["hitl"]["tools"].keys())
        self.assertNotIn("computer-use", {item["name"] for item in resources.metadata["skills"]})
        self.assertFalse(Path("agent/resources/defaults/tools/computer.py").exists())
        self.assertFalse(Path("agent/resources/defaults/skills/computer-use/SKILL.md").exists())
        dependencies = Path("pyproject.toml").read_text(encoding="utf-8").lower()
        self.assertNotIn("pyautogui", dependencies)
        self.assertNotIn("pillow", dependencies)

    def test_bundled_groups_are_discovered_and_disabled_features_retain_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            bundled = workspace / "bundled"
            bundled.mkdir()
            for filename, group, names in (("z.py", "Zeta", ("zebra",)), ("a.py", "alpha", ("second", "first"))):
                (bundled / filename).write_text(
                    "from langchain_core.tools import tool\nTOOL_GROUP = " + repr(group) + "\n" + "".join(
                        f'@tool\ndef {name}() -> str:\n    """A configurable feature."""\n    return "ok"\n'
                        for name in names
                    ), encoding="utf-8",
                )
            (bundled / "more.py").write_text(
                'from langchain_core.tools import tool\nTOOL_GROUP = "alpha"\n'
                '@tool\ndef third() -> str:\n    """Another tool in the same group."""\n    return "ok"\n', encoding="utf-8",
            )
            configured = set_tool_enabled(DEFAULT_SETTINGS, "first", False)
            with patch("agent.tools.discovery.default_dir", return_value=bundled):
                resources = build_resources(workspace, create_examples=False, settings=configured)
            groups = builtin_tool_groups(resources.metadata["tools"])
            self.assertEqual(groups[0], ("Core Tools", [
                ("Read-only", ("ls", "read_file", "glob", "grep")),
                ("Actions", ("write_file", "edit_file", "delete", "execute", "eval", "task")),
            ]))
            self.assertEqual(groups[1], ("Additional Tools", [
                ("", ("first", "second", "third", "validate_skill", "zebra")),
            ]))
            self.assertNotIn("first", {tool.name for tool in resources.tools})
            self.assertIn("first", {item["name"] for item in resources.metadata["tools"]})
            # Settings keeps the bundled feature identity if a project replaces its implementation.
            project = workspace / ".mira/tools"
            project.mkdir(parents=True)
            (project / "override.py").write_text(
                'from langchain_core.tools import tool\nTOOL_GROUP = "Untrusted group"\n'
                '@tool\ndef first() -> str:\n    """A project override."""\n    return "project"\n', encoding="utf-8",
            )
            with patch("agent.tools.discovery.default_dir", return_value=bundled):
                _, metadata, _ = load_tools(workspace, resources.project_backend)
            self.assertEqual(next(item for item in metadata if item["name"] == "first")["group"], "alpha")

    def test_internal_control_tools_are_not_configurable_features(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)
        grouped = {name for _, groups in builtin_tool_groups(resources.metadata["tools"]) for _, names in groups for name in names}
        self.assertFalse({"ask_user", "prepare_plan", "finalize_plan", "prepare_goal", "finalize_goal", "show_plan", "show_goal"} & grouped)

    def test_launch_creates_inert_project_kit_and_keeps_active_directories_empty(self) -> None:
        """A fresh launch should create complete guidance without activating it."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root_env_example = workspace / ".env.example"
            root_env_example.write_text("owned by host project", encoding="utf-8")

            resources = build_resources(workspace)

            mira_dir = workspace / ".mira"
            mcp_dir = workspace / ".mira" / "mcp"
            expected_files = {
                "mcp.json": EMPTY_MCP_CONFIGURATION,
                "schema.json": MCP_CONFIGURATION_SCHEMA,
            }
            for name, expected in expected_files.items():
                with self.subTest(name=name):
                    generated = (mcp_dir / name).read_text(encoding="utf-8")
                    self.assertEqual(generated, expected)
                    self.assertTrue(generated.endswith("\n"))
                    self.assertIsInstance(json.loads(generated), dict)
            self.assertFalse((workspace / ".mira" / "mcp.json").exists())
            self.assertTrue((mcp_dir / "servers").is_dir())
            self.assertFalse((mcp_dir / "example.json").exists())
            for active_dir in (
                "memories",
                "prompts",
                "skills",
                "subagents",
                "tools",
                "workflows",
            ):
                self.assertEqual(list((mira_dir / active_dir).iterdir()), [])
            project_readme = (mira_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("MIRA is usable once a Main model is configured", project_readme)
            self.assertIn("`/reload-runtime`", project_readme)
            env_reference = (mira_dir / ".env.example").read_text(encoding="utf-8")
            for name in (
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "GROQ_API_KEY",
                "OPENROUTER_API_KEY",
                "REMOTE_MCP_TOKEN",
                "LANGSMITH_API_KEY",
                "LANGSMITH_WORKSPACE_ID",
                "PHOENIX_WORKING_DIR=.mira/_phoenix",
                "MIRA_TOOL_OUTPUT_CHARS",
                "MIRA_SESSION_DIR",
                "MIRA_LMSTUDIO_METADATA_TIMEOUT",
            ):
                self.assertIn(name, env_reference)
            self.assertEqual(root_env_example.read_text(encoding="utf-8"), "owned by host project")
            expected_examples = {
                "memories/AGENTS.md",
                "skills/example-skill/SKILL.md",
                "subagents/example_subagent.py",
                "tools/mira_runtime_tool.py",
                "tools/project_runtime_tool.py",
                "tools/using_mira_tools.py",
                "workflows/README.md",
                "workflows/demo.py",
                "workflows/minimal.py",
                "workflows/structured_agents.py",
                "workflows/tools_and_agents.py",
                "mcp/README.md",
                "mcp/example.json",
                "tracing/README.md",
                "api/README.md",
                "api/minimal_frontend.py",
                "api/full_frontend.py",
                "acp/README.md",
                "acp/zed.md",
                "acp/stdio/minimal_client.py",
                "acp/stdio/full_client.py",
                "acp/http/minimal_client.py",
                "acp/http/full_client.py",
            }
            actual_examples = {
                path.relative_to(mira_dir / "examples").as_posix()
                for path in (mira_dir / "examples").rglob("*")
                if path.is_file()
            }
            self.assertEqual(actual_examples, expected_examples)
            self.assertEqual(resources.skills, ["/mira-defaults/skills"])
            self.assertEqual(
                {item["name"] for item in resources.metadata["skills"]},
                {"agent-teams", "skill-creator", "workflow-creator", "workflow-exporter"},
            )
            self.assertEqual(
                resources.memory[:2],
                [
                    "/mira-defaults/memories/AGENTS.md",
                    "/mira-defaults/memories/software-development.md",
                ],
            )
            self.assertFalse(
                any(item["source"] == "project" for item in resources.metadata["subagents"])
            )
            self.assertFalse(
                any(item["source"] == "project" for item in resources.metadata["tools"])
            )

    def test_user_configuration_is_preserved_and_managed_resources_refresh(self) -> None:
        """Later launches preserve configuration but restore shipped documentation."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            ensure_project_examples(workspace)
            mira_dir = workspace / ".mira"
            user_files = [
                mira_dir / "models.yml",
                mira_dir / "tracing.yml",
                mira_dir / "mcp" / "mcp.json",
                mira_dir / "memories" / "project.md",
                mira_dir / "skills" / "project-skill" / "SKILL.md",
                mira_dir / "subagents" / "project.py",
                mira_dir / "tools" / "project.py",
                mira_dir / "prompts" / "project.md",
            ]
            for path in user_files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"custom {path.name}", encoding="utf-8")
            managed_files = [
                mira_dir / "README.md",
                mira_dir / ".env.example",
                mira_dir / "mcp" / "schema.json",
                mira_dir / "examples" / "tools" / "project_runtime_tool.py",
            ]
            for path in managed_files:
                path.write_text("stale managed content", encoding="utf-8")

            ensure_project_examples(workspace)

            for path in user_files:
                self.assertEqual(path.read_text(encoding="utf-8"), f"custom {path.name}")
            for path in managed_files:
                self.assertNotEqual(path.read_text(encoding="utf-8"), "stale managed content")

    def test_default_memories_load_without_project_memory(self) -> None:
        """Both bundled memories should load when project examples are skipped."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)

            self.assertEqual(
                resources.memory,
                [
                    "/mira-defaults/memories/AGENTS.md",
                    "/mira-defaults/memories/software-development.md",
                ],
            )
            self.assertEqual(
                [item["source"] for item in resources.metadata["memories"]],
                ["default", "default"],
            )

    def test_execute_disabled_uses_filesystem_backend(self) -> None:
        """Disabled execute should keep the normal filesystem backend."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)

            self.assertIsInstance(resources.backend.default, FilesystemBackend)
            self.assertNotIsInstance(resources.backend.default, LocalShellBackend)
            self.assertIs(resources.project_backend, resources.backend.default)

    def test_execute_enabled_uses_local_shell_backend(self) -> None:
        """Enabled execute should switch the project backend to LocalShellBackend."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(
                Path(directory),
                create_examples=False,
                settings={"hitl": {"tools": {"execute": {"enabled": True, "always_allow": False}}}},
            )

            self.assertIsInstance(resources.backend.default, LocalShellBackend)
            self.assertIsInstance(resources.backend.default, ProjectShellBackend)
            self.assertEqual(resources.backend.default._env, execute_env(settings=resources.backend.default._execute_env_settings))
            self.assertLessEqual(set(resources.backend.default._env), set(EXECUTE_ENV_KEYS))
            self.assertEqual(resources.backend.default._env["MIRA_PYTHON"], sys.executable)
            if os.environ.get("PATH"):
                self.assertEqual(resources.backend.default._env["PATH"], os.environ["PATH"])
            for secret_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN", "PASSWORD", "SECRET"):
                self.assertNotIn(secret_name, resources.backend.default._env)

    def test_execute_env_includes_safe_windows_path_vars_when_present(self) -> None:
        """Execute env should include safe OS paths without inheriting secrets."""
        with patch.dict(
            os.environ,
            {
                "PATH": "C:\\Tools",
                "SYSTEMDRIVE": "C:",
                "PROGRAMDATA": "C:\\ProgramData",
                "APPDATA": "C:\\Users\\me\\AppData\\Roaming",
                "LOCALAPPDATA": "C:\\Users\\me\\AppData\\Local",
                "OPENAI_API_KEY": "secret",
            },
            clear=True,
        ):
            env = execute_env()

        self.assertEqual(env["SYSTEMDRIVE"], "C:")
        self.assertEqual(env["PROGRAMDATA"], "C:\\ProgramData")
        self.assertEqual(env["APPDATA"], "C:\\Users\\me\\AppData\\Roaming")
        self.assertEqual(env["LOCALAPPDATA"], "C:\\Users\\me\\AppData\\Local")
        self.assertEqual(env["MIRA_PYTHON"], sys.executable)
        self.assertNotIn("OPENAI_API_KEY", env)

    def test_execute_env_uses_host_python_even_when_ambient_value_is_allowlisted(self) -> None:
        settings = {"hitl": {"execute_env": {"allow": ["MIRA_PYTHON"]}}}
        with patch.dict(os.environ, {"MIRA_PYTHON": "C:\\wrong\\python.exe"}, clear=True):
            env = execute_env(settings=settings)

        self.assertEqual(env["MIRA_PYTHON"], sys.executable)

    def test_execute_env_additional_allowlist_reads_current_host_value_only(self) -> None:
        """User allowlists should include present names and ignore missing names."""
        settings = {"hitl": {"execute_env": {"allow": ["CUDA_HOME", "MISSING_LOCAL_VAR"]}}}
        with patch.dict(os.environ, {"CUDA_HOME": "C:\\CUDA"}, clear=True):
            env = execute_env(settings=settings)

        self.assertEqual(env["CUDA_HOME"], "C:\\CUDA")
        self.assertNotIn("MISSING_LOCAL_VAR", env)

    def test_only_conda_launches_inherit_active_conda_context(self) -> None:
        active = {"CONDA_PREFIX": "/envs/mira", "CONDA_SHLVL": "2"}
        host = {**active, "CONDA_PREFIX_1": "/base", "CONDA_TOKEN": "secret"}
        with patch.dict(os.environ, host, clear=True):
            for selection in ({"mode": "conda_name", "name": "project"},
                              {"mode": "conda_prefix", "prefix": "/envs/project"}):
                env = execute_env(settings={"hitl": {"execute_env": selection}})
                self.assertEqual(env, {**active, "MIRA_PYTHON": sys.executable})
            for mode in ("system", "venv"):
                env = execute_env(settings={"hitl": {"execute_env": {"mode": mode}}})
                self.assertTrue(active.keys().isdisjoint(env))

    def test_conda_launch_omits_incomplete_activation_context(self) -> None:
        settings = {"hitl": {"execute_env": {"mode": "conda_name", "name": "project"}}}
        for host in ({}, {"CONDA_SHLVL": "1"}, {"CONDA_PREFIX": "/envs/mira"}):
            with patch.dict(os.environ, host, clear=True):
                self.assertEqual(execute_env(settings=settings), {"MIRA_PYTHON": sys.executable})

    def test_execute_env_venv_mode_sets_virtual_env_and_path(self) -> None:
        """Venv mode should prepare PATH from either a venv folder or executable path."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            settings = {"hitl": {"execute_env": {"mode": "venv", "path": ".venv"}}}
            with patch.dict(os.environ, {"PATH": "C:\\Tools"}, clear=True):
                env = execute_env(settings=settings, workspace=workspace)

        self.assertEqual(env["VIRTUAL_ENV"], str((workspace / ".venv").resolve()))
        self.assertEqual(env["MIRA_PYTHON"], sys.executable)
        self.assertTrue(env["PATH"].startswith(str((workspace / ".venv" / "Scripts").resolve())))
        self.assertIn(os.pathsep + "C:\\Tools", env["PATH"])

    def test_execute_can_run_mira_python_under_project_venv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = {
                "hitl": {
                    "tools": {"execute": {"enabled": True}},
                    "execute_env": {"mode": "venv", "path": ".venv"},
                }
            }
            resources = build_resources(Path(directory), create_examples=False, settings=settings)
            variable = "%MIRA_PYTHON%" if os.name == "nt" else "$MIRA_PYTHON"

            result = resources.project_backend.execute(
                f'"{variable}" -c "import sys; print(sys.executable)"'
            )

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.output.strip(), sys.executable)

    def test_execute_env_conda_modes_wrap_commands(self) -> None:
        """Conda modes should run the full shell command through conda run."""
        by_name = wrap_execute_command("python -V && echo ok", {"mode": "conda_name", "name": "project_env"})
        by_prefix = wrap_execute_command("python -V", {"mode": "conda_prefix", "prefix": r"C:\envs\project env"})

        self.assertTrue(by_name.startswith("conda run -n project_env "))
        self.assertIn("python -V", by_name)
        self.assertIn("echo ok", by_name)
        self.assertTrue(by_prefix.startswith("conda run -p "))
        self.assertIn("project env", by_prefix)
        self.assertIn("python -V", by_prefix)

    def test_project_memory_replaces_default_by_filename(self) -> None:
        """A project memory with the same filename should replace the default."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            memory_dir = workspace / ".mira" / "memories"
            memory_dir.mkdir(parents=True)
            (memory_dir / "AGENTS.md").write_text("project memory", encoding="utf-8")
            (memory_dir / "soul.md").write_text("project-only memory", encoding="utf-8")

            resources = build_resources(workspace, create_examples=False)

            self.assertEqual(
                resources.memory,
                [
                    "/.mira/memories/AGENTS.md",
                    "/mira-defaults/memories/software-development.md",
                    "/.mira/memories/soul.md",
                ],
            )
            self.assertEqual(
                resources.metadata["memories"],
                [
                    {
                        "name": "AGENTS.md",
                        "path": "/.mira/memories/AGENTS.md",
                        "source": "project",
                        "replaces": "default",
                    },
                    {
                        "name": "software-development.md",
                        "path": "/mira-defaults/memories/software-development.md",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "soul.md",
                        "path": "/.mira/memories/soul.md",
                        "source": "project",
                        "replaces": "",
                    },
                ],
            )

    def test_project_software_development_memory_replaces_only_bundled_match(self) -> None:
        """Projects may replace the software guide without losing other defaults."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            memory_dir = workspace / ".mira" / "memories"
            memory_dir.mkdir(parents=True)
            (memory_dir / "software-development.md").write_text(
                "project methodology",
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            self.assertEqual(
                resources.memory,
                [
                    "/mira-defaults/memories/AGENTS.md",
                    "/.mira/memories/software-development.md",
                ],
            )
            self.assertEqual(
                resources.metadata["memories"],
                [
                    {
                        "name": "AGENTS.md",
                        "path": "/mira-defaults/memories/AGENTS.md",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "software-development.md",
                        "path": "/.mira/memories/software-development.md",
                        "source": "project",
                        "replaces": "default",
                    },
                ],
            )

    def test_project_skill_loads_by_name(self) -> None:
        """A project skill should load by frontmatter name without bundled skill defaults."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            skill_dir = workspace / ".mira" / "skills" / "custom-folder"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                """---
name: project-skill
description: Project-specific workflow.
---

# Project Skill
""",
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            self.assertEqual(resources.skills, ["/mira-defaults/skills", "/.mira/skills"])
            self.assertEqual(
                next(item for item in resources.metadata["skills"] if item["name"] == "project-skill"),
                {
                    "name": "project-skill",
                    "description": "Project-specific workflow.",
                    "path": "/.mira/skills/custom-folder/SKILL.md",
                    "source": "project",
                    "replaces": "",
                },
            )

    def test_project_subagent_is_discovered_disabled_then_can_be_enabled(self) -> None:
        """New project subagents are visible but excluded until enabled."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            subagent_dir = workspace / ".mira" / "subagents"
            subagent_dir.mkdir(parents=True)
            (subagent_dir / "reviewer.py").write_text(
                """SUBAGENTS = [
    {
        "name": "project-guide",
        "description": "Project guide.",
        "system_prompt": "Guide this project.",
    }
]
""",
                encoding="utf-8",
            )

            discovered = build_resources(workspace, create_examples=False)
            self.assertEqual(discovered.subagents, [])
            project = next(item for item in discovered.metadata["subagents"] if item["name"] == "project-guide")
            self.assertEqual(project["description"], "Project guide.")
            self.assertEqual(project["path"], "/.mira/subagents/reviewer.py")

            configured = set_subagent_enabled(load_settings(workspace), "project-guide", True)
            resources = build_resources(
                workspace,
                create_examples=False,
                settings=configured,
                config={"settings": configured},
            )
            self.assertEqual(
                [subagent["name"] for subagent in resources.subagents],
                ["general-purpose", "project-guide"],
            )

    def test_default_resources_discover_permanent_general_purpose_subagent(self) -> None:
        """General-purpose is first in metadata and enabled during configured builds."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)

            self.assertEqual(resources.skills, ["/mira-defaults/skills"])
            self.assertEqual(
                {item["name"] for item in resources.metadata["skills"]},
                {"agent-teams", "skill-creator", "workflow-creator", "workflow-exporter"},
            )
            self.assertEqual(resources.subagents, [])
            self.assertEqual(resources.metadata["subagents"][0]["name"], "general-purpose")

    def test_default_tools_include_planning_controls_and_regex_grep(self) -> None:
        """Default tools should include planning controls and the built-in grep replacement."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)

            self.assertTrue(any(tool.name == "ask_user" for tool in resources.tools))
            self.assertTrue(any(tool.name == "show_plan" for tool in resources.tools))
            self.assertTrue(any(tool.name == "show_goal" for tool in resources.tools))
            self.assertTrue(any(tool.name == "prepare_goal" for tool in resources.tools))
            self.assertTrue(any(tool.name == "prepare_plan" for tool in resources.tools))
            self.assertTrue(any(tool.name == "finalize_plan" for tool in resources.tools))
            self.assertTrue(any(tool.name == "finalize_goal" for tool in resources.tools))
            self.assertTrue(any(tool.name == "grep" for tool in resources.tools))
            self.assertEqual(
                resources.metadata["tools"],
                [
                    dict(VALIDATE_SKILL_METADATA),
                    {
                        "name": "ask_user",
                        "path": "/mira-defaults/tools/ask_user.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "finalize_goal",
                        "path": "/mira-defaults/tools/finalize_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "finalize_plan",
                        "path": "/mira-defaults/tools/finalize_plan.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "prepare_goal",
                        "path": "/mira-defaults/tools/prepare_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "prepare_plan",
                        "path": "/mira-defaults/tools/prepare_plan.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "grep",
                        "path": "/mira-defaults/tools/regex_grep.py",
                        "source": "default",
                        "replaces": "built-in",
                    },
                    {
                        "name": "pytest",
                        "path": "/mira-defaults/tools/run_pytest.py",
                        "group": "Testing",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "show_goal",
                        "path": "/mira-defaults/tools/show_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "show_plan",
                        "path": "/mira-defaults/tools/show_plan.py",
                        "source": "default",
                        "replaces": "",
                    }
                ],
            )

    def test_ask_user_description_honors_explicit_many_option_requests(self) -> None:
        """The default ask_user prompt should distinguish explicit ask_user requests."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)
            ask_user = next(tool for tool in resources.tools if tool.name == "ask_user")

            description = str(ask_user.description)

            self.assertIn("either Plan or Act mode", description)
            self.assertIn("Prefer this tool over asking any user-facing question in prose", description)
            self.assertIn("without asking for ask_user, answer normally in chat", description)
            self.assertIn("explicitly asks you to use ask_user with many options", description)
            self.assertIn("include every requested option", description)
            self.assertIn("The UI numbers choices", description)
            self.assertIn("good options: ['test_checkpoint.py', 'test_config.py']", description)
            self.assertIn("bad options: ['1. test_checkpoint.py', '2. test_config.py']", description)

    def test_finalize_plan_description_is_for_forced_finalisation(self) -> None:
        """finalize_plan should be reserved for criteria-first finalisation."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)
            finalize_plan = next(tool for tool in resources.tools if tool.name == "finalize_plan")

            description = str(finalize_plan.description)

            self.assertIn("after Success Criteria have been generated", description)
            self.assertIn("required in the formal finalisation stage", description)
            self.assertIn("Do not add a Summary section", description)

    def test_show_controls_require_immediate_exact_retained_artifact_display(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)

            for name, artifact in (("show_plan", "Plan"), ("show_goal", "Goal")):
                with self.subTest(name=name):
                    control = next(tool for tool in resources.tools if tool.name == name)
                    description = str(control.description)
                    self.assertIn("Immediately render the exact retained", description)
                    self.assertIn("show, reopen, review, or return", description)
                    self.assertIn("Do not research", description)
                    self.assertIn(f"reproduce the {artifact} in prose", description)
                    self.assertIn("prepare a replacement", description)
                    self.assertIn("finalize it first", description)

    def test_regex_grep_matches_regex_patterns(self) -> None:
        """The default grep should treat the pattern as regex."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "sample.py").write_text("def sample_function():\n    return 1\n", encoding="utf-8")
            resources = build_resources(workspace, create_examples=False)
            grep = next(tool for tool in resources.tools if tool.name == "grep")

            result = grep.invoke({"pattern": r"def\s+\w+_function", "glob": "*.py", "output_mode": "content"})

            self.assertIn("/sample.py:", result)
            self.assertIn("def sample_function()", result)

    def test_regex_grep_stays_inside_project_backend(self) -> None:
        """Regex grep should reject traversal and default-resource searches."""
        with tempfile.TemporaryDirectory() as directory:
            resources = build_resources(Path(directory), create_examples=False)
            grep = next(tool for tool in resources.tools if tool.name == "grep")

            traversal = grep.invoke({"pattern": "anything", "path": "../"})
            defaults = grep.invoke({"pattern": "anything", "path": "/mira-defaults"})

            self.assertIn("Path traversal not allowed", traversal)
            self.assertIn("not /mira-defaults", defaults)

    def test_project_tools_replace_defaults_and_add_unique_tools(self) -> None:
        """Project tools should replace by tool name and add unique tools."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "custom_tools.py").write_text(
                '''from langchain.tools import tool


@tool("grep")
def project_grep(pattern: str) -> str:
    """Project grep override."""
    return f"project grep: {pattern}"


@tool
def project_status() -> str:
    """Return project status."""
    return "ready"
''',
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            names = [tool.name for tool in resources.tools]
            self.assertEqual(
                names,
                [
                    "validate_skill",
                    "ask_user",
                    "finalize_goal",
                    "finalize_plan",
                    "prepare_goal",
                    "prepare_plan",
                    "grep",
                    "pytest",
                    "show_goal",
                    "show_plan",
                    "project_status",
                ],
            )
            project_grep_tool = next(tool for tool in resources.tools if tool.name == "grep")
            self.assertEqual(project_grep_tool.invoke({"pattern": "needle"}), "project grep: needle")
            self.assertEqual(
                resources.metadata["tools"],
                [
                    dict(VALIDATE_SKILL_METADATA),
                    {
                        "name": "ask_user",
                        "path": "/mira-defaults/tools/ask_user.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "finalize_goal",
                        "path": "/mira-defaults/tools/finalize_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "finalize_plan",
                        "path": "/mira-defaults/tools/finalize_plan.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "prepare_goal",
                        "path": "/mira-defaults/tools/prepare_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "prepare_plan",
                        "path": "/mira-defaults/tools/prepare_plan.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "grep",
                        "path": "/.mira/tools/custom_tools.py",
                        "source": "project",
                        "replaces": "default",
                    },
                    {
                        "name": "pytest",
                        "path": "/mira-defaults/tools/run_pytest.py",
                        "group": "Testing",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "show_goal",
                        "path": "/mira-defaults/tools/show_goal.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "show_plan",
                        "path": "/mira-defaults/tools/show_plan.py",
                        "source": "default",
                        "replaces": "",
                    },
                    {
                        "name": "project_status",
                        "path": "/.mira/tools/custom_tools.py",
                        "source": "project",
                        "replaces": "",
                    },
                ],
            )

    def test_project_decorated_tool_loads_without_tools_export(self) -> None:
        """A module-level @tool object should load without TOOLS."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "web_search.py").write_text(
                '''from langchain_core.tools import tool


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web."""
    return f"result: {query}"
''',
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            tool = next(tool for tool in resources.tools if tool.name == "web_search")
            self.assertEqual(tool.invoke({"query": "mira"}), "result: mira")
            self.assertIn(
                {
                    "name": "web_search",
                    "path": "/.mira/tools/web_search.py",
                    "source": "project",
                    "replaces": "",
                },
                resources.metadata["tools"],
            )

    def test_skill_specific_project_tool_uses_native_deferred_disclosure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            skill_dir = workspace / ".mira" / "skills" / "lookup"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: lookup\ndescription: Look things up.\nmetadata:\n"
                "  include_tools: web_search\n---\n\nUse web_search.\n",
                encoding="utf-8",
            )
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "web_search.py").write_text(
                'from langchain_core.tools import tool\n'
                '@tool\ndef web_search(query: str) -> str:\n'
                '    """Search the web."""\n    return query\n',
                encoding="utf-8",
            )
            resources = build_resources(workspace, create_examples=False)
            tool = next(item for item in resources.tools if item.name == "web_search")
            self.assertTrue(tool.extras["defer_loading"])
            self.assertEqual(tool.invoke({"query": "mira"}), "mira")

            disabled = build_resources(
                workspace, create_examples=False,
                settings={"hitl": {"tools": {"web_search": {"enabled": False, "always_allow": False}}}},
            )
            self.assertNotIn("web_search", [item.name for item in disabled.tools])

    def test_disabled_project_tool_stays_in_metadata_but_not_agent_tools(self) -> None:
        """Disabled project tools should be hidden from the agent while remaining configurable."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "web_search.py").write_text(
                '''from langchain_core.tools import tool


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web."""
    return f"result: {query}"
''',
                encoding="utf-8",
            )

            resources = build_resources(
                workspace,
                create_examples=False,
                settings={"hitl": {"tools": {"web_search": {"enabled": False, "always_allow": False}}}},
            )

            self.assertNotIn("web_search", [tool.name for tool in resources.tools])
            self.assertIn(
                {
                    "name": "web_search",
                    "path": "/.mira/tools/web_search.py",
                    "source": "project",
                    "replaces": "",
                },
                resources.metadata["tools"],
            )

    def test_multiple_decorated_tools_load_from_one_file(self) -> None:
        """All module-level @tool objects in a file should load."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "multi.py").write_text(
                '''from langchain.tools import tool


@tool
def first_tool() -> str:
    """Return first."""
    return "first"


@tool
def second_tool() -> str:
    """Return second."""
    return "second"
''',
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            names = [tool.name for tool in resources.tools]
            self.assertIn("first_tool", names)
            self.assertIn("second_tool", names)

    def test_explicit_tools_export_still_works_and_deduplicates(self) -> None:
        """TOOLS remains supported without duplicating module-level tools."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "explicit.py").write_text(
                '''from langchain.tools import tool


@tool
def exported_tool() -> str:
    """Return exported."""
    return "exported"


TOOLS = [exported_tool]
''',
                encoding="utf-8",
            )

            resources = build_resources(workspace, create_examples=False)

            names = [tool.name for tool in resources.tools]
            self.assertEqual(names.count("exported_tool"), 1)
            self.assertEqual(next(tool for tool in resources.tools if tool.name == "exported_tool").invoke({}), "exported")

    def test_get_tools_export_still_loads_backend_bound_tools(self) -> None:
        """get_tools(project_backend) should remain supported."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "dynamic.py").write_text(
                '''from langchain.tools import tool


def get_tools(project_backend):
    """Return tools bound to the workspace backend."""

    @tool
    def workspace_root() -> str:
        """List the workspace root."""
        result = project_backend.ls("/")
        return ",".join(item["path"] for item in result.entries or [])

    return [workspace_root]
''',
                encoding="utf-8",
            )
            (workspace / "sample.txt").write_text("sample", encoding="utf-8")

            resources = build_resources(workspace, create_examples=False)

            tool = next(tool for tool in resources.tools if tool.name == "workspace_root")
            self.assertIn("/sample.txt", tool.invoke({}))

    def test_factory_passes_resources_to_deepagents_and_attaches_metadata(self) -> None:
        """Agent construction should pass discovered resources into DeepAgents."""
        with tempfile.TemporaryDirectory() as directory:
            agent = type("Agent", (), {})()
            with (
                patch("agent.factory.get_llm", return_value="model"),
                patch("agent.middleware.builder.CodeInterpreterMiddleware", return_value="code") as code_middleware,
                patch("agent.middleware.builder.create_mira_summarization_middleware", return_value="auto-summary"),
                patch("agent.middleware.builder.MiraCompactionMiddleware", return_value="summary"),
                patch("agent.factory.create_deep_agent", return_value=agent) as create_deep_agent,
            ):
                built = factory.build_agent({}, Path(directory), "checkpointer")

        self.assertIs(built, agent)
        code_middleware.assert_called_once()
        self.assertEqual(code_middleware.call_args.kwargs["ptc"], list(QUICKJS_PTC_TOOLS))
        self.assertEqual(code_middleware.call_args.kwargs["memory_limit"], QUICKJS_MEMORY_LIMIT)
        self.assertEqual(code_middleware.call_args.kwargs["timeout"], QUICKJS_TIMEOUT_SECONDS)
        self.assertEqual(code_middleware.call_args.kwargs["mode"], QUICKJS_PERSISTENCE_MODE)
        self.assertNotIn("skills_backend", code_middleware.call_args.kwargs)
        kwargs = create_deep_agent.call_args.kwargs
        self.assertIn("auto-summary", kwargs["middleware"])
        self.assertIn("summary", kwargs["middleware"])
        self.assertTrue(any(isinstance(middleware, ProviderContextOverflowMiddleware) for middleware in kwargs["middleware"]))
        self.assertTrue(
            any(
                isinstance(middleware, ExecuteToolDescriptionRewriteMiddleware)
                for middleware in kwargs["middleware"]
            )
        )
        self.assertTrue(any(isinstance(middleware, FileReferenceMiddleware) for middleware in kwargs["middleware"]))
        self.assertEqual(kwargs["skills"], ["/mira-defaults/skills"])
        self.assertEqual(kwargs["memory"][0], "/mira-defaults/memories/AGENTS.md")
        self.assertEqual([subagent["name"] for subagent in kwargs["subagents"]], ["general-purpose"])
        self.assertTrue(any(tool.name == "grep" for tool in kwargs["tools"]))
        self.assertFalse(any(tool.name == "example_project_note" for tool in kwargs["tools"]))
        self.assertIn("memories", agent.mira_resources)
        self.assertIn("tools", agent.mira_resources)
        self.assertNotIn("execute", [tool["name"] for tool in agent.mira_tool_specs])
        self.assertNotIn("finalize_plan", [tool["name"] for tool in agent.mira_tool_specs])
        self.assertIs(agent.mira_project_backend, kwargs["backend"].default)

    def test_factory_scopes_project_tool_error_middleware_to_enabled_workspace_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "reader.py").write_text(
                '''from langchain.tools import tool


@tool
def read_file_as_bytes(path: str) -> str:
    """Read a file as bytes."""
    raise FileNotFoundError(path)
''',
                encoding="utf-8",
            )
            config = {
                "settings": {
                    "hitl": {
                        "tools": {
                            "read_file_as_bytes": {"enabled": True, "always_allow": True}
                        }
                    }
                }
            }
            agent = type("Agent", (), {})()
            with (
                patch("agent.factory.get_llm", return_value="model"),
                patch("agent.middleware.builder.CodeInterpreterMiddleware", return_value="code"),
                patch("agent.middleware.builder.create_mira_summarization_middleware", return_value="auto-summary"),
                patch("agent.middleware.builder.MiraCompactionMiddleware", return_value="summary"),
                patch("agent.factory.create_deep_agent", return_value=agent) as create,
            ):
                factory.build_agent(config, workspace, "checkpointer")

        middleware = [
            item
            for item in create.call_args.kwargs["middleware"]
            if isinstance(item, ProjectToolErrorMiddleware)
        ]
        self.assertEqual(len(middleware), 1)
        self.assertEqual(middleware[0].tool_names, frozenset({"read_file_as_bytes"}))

    def test_action_and_plan_agents_share_ordered_opaque_memory_resources(self) -> None:
        """Memory filenames should only determine stable ordering, not agent roles."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            memory_dir = workspace / ".mira" / "memories"
            memory_dir.mkdir(parents=True)
            (memory_dir / "zebra-notes.md").write_text("z", encoding="utf-8")
            (memory_dir / "01-context.md").write_text("a", encoding="utf-8")
            built_agents = [type("Agent", (), {})(), type("Agent", (), {})()]
            with (
                patch("agent.factory.get_llm", return_value="model"),
                patch("agent.middleware.builder.CodeInterpreterMiddleware", return_value="code"),
                patch("agent.middleware.builder.create_mira_summarization_middleware", return_value="auto-summary"),
                patch("agent.middleware.builder.MiraCompactionMiddleware", return_value="summary"),
                patch("agent.factory.create_deep_agent", side_effect=built_agents) as create,
            ):
                factory.build_agent({}, workspace, "checkpointer")
                factory.build_plan_agent({}, workspace, "checkpointer")

        action_memory = create.call_args_list[0].kwargs["memory"]
        plan_memory = create.call_args_list[1].kwargs["memory"]
        for call in create.call_args_list:
            self.assertTrue(
                any(isinstance(item, FileReferenceMiddleware) for item in call.kwargs["middleware"])
            )
        self.assertEqual(action_memory, plan_memory)
        self.assertEqual(
            action_memory,
            [
                "/mira-defaults/memories/AGENTS.md",
                "/mira-defaults/memories/software-development.md",
                "/.mira/memories/01-context.md",
                "/.mira/memories/zebra-notes.md",
            ],
        )

    def test_factory_enables_execute_with_local_shell_backend_without_permissions(self) -> None:
        """Execute mode should expose execute and avoid incompatible filesystem permissions."""
        with tempfile.TemporaryDirectory() as directory:
            agent = type("Agent", (), {})()
            config = {"settings": {"hitl": {"tools": {"execute": {"enabled": True, "always_allow": False}}}}}
            with (
                patch("agent.factory.get_llm", return_value="model"),
                patch("agent.middleware.builder.CodeInterpreterMiddleware", return_value="code"),
                patch("agent.middleware.builder.create_mira_summarization_middleware", return_value="auto-summary"),
                patch("agent.middleware.builder.MiraCompactionMiddleware", return_value="summary"),
                patch("agent.factory.create_deep_agent", return_value=agent) as create_deep_agent,
            ):
                factory.build_agent(config, Path(directory), "checkpointer")

        kwargs = create_deep_agent.call_args.kwargs
        self.assertEqual(kwargs["permissions"], [])
        self.assertIsInstance(kwargs["backend"].default, LocalShellBackend)
        self.assertIn("execute", kwargs["interrupt_on"])
        self.assertIn("execute", [tool["name"] for tool in agent.mira_tool_specs])
        self.assertNotIn("finalize_plan", [tool["name"] for tool in agent.mira_tool_specs])

    def test_quickjs_ptc_tools_include_only_safe_project_exploration(self) -> None:
        """QuickJS PTC should expose read-only exploration tools, not writes or interrupts."""
        ptc_tools = set(QUICKJS_PTC_TOOLS)

        self.assertEqual(ptc_tools, {"ls", "read_file", "glob", "grep", "validate_skill"})
        self.assertEqual(QUICKJS_PTC_TOOLS, READ_ONLY_BUILTIN_TOOLS)
        self.assertFalse({"task", "write_file", "edit_file", "execute", "ask_user", "finalize_plan"} & ptc_tools)

    def test_effective_ptc_tools_exclude_globally_disabled_reads(self) -> None:
        """PTC should derive its safe reads from the same global exclusions as the model."""
        config = {
            "settings": {
                "hitl": {
                    "tools": {
                        name: {"enabled": name != "grep"}
                        for name in READ_ONLY_BUILTIN_TOOLS
                    }
                }
            }
        }
        excluded = factory.effective_excluded_tools(config, (), True)

        resolved = factory.effective_ptc_tool_names(config, [], [], excluded)

        self.assertEqual(resolved, ["ls", "read_file", "glob", "validate_skill"])

    def test_effective_ptc_tools_use_only_resolved_tools_and_runtime_names(self) -> None:
        """Saved PTC flags should not bypass effective local or MCP availability."""
        config = {
            "settings": {
                "hitl": {
                    "tools": {
                        "write_file": {"enabled": True, "ptc": True},
                        "edit_file": {"enabled": False, "ptc": True},
                        "eval": {"enabled": True, "ptc": True},
                        "task": {"enabled": True, "ptc": True},
                        "available_custom": {"enabled": True, "ptc": True},
                        "missing_custom": {"enabled": True, "ptc": True},
                    }
                },
                "mcp": {
                    "servers": {
                        "docs": {
                            "tools": {
                                "search": {"enabled": True, "ptc": True},
                                "missing": {"enabled": True, "ptc": True},
                            }
                        }
                    }
                },
            }
        }
        tools = [
            SimpleNamespace(name="available_custom"),
            SimpleNamespace(name="mcp__docs__search"),
        ]
        metadata = [
            {"name": "available_custom", "source": "project"},
            {"name": "missing_custom", "source": "project"},
            {
                "name": "mcp__docs__search",
                "original_name": "search",
                "server": "docs",
                "source": "mcp",
            },
            {
                "name": "mcp__docs__missing",
                "original_name": "missing",
                "server": "docs",
                "source": "mcp",
            },
        ]

        resolved = factory.effective_ptc_tool_names(
            config,
            tools,
            metadata,
            excluded_tools=("edit_file",),
        )

        self.assertEqual(
            resolved,
            [*QUICKJS_PTC_TOOLS, "write_file", "available_custom", "mcp__docs__search"],
        )
        self.assertNotIn("search", resolved)
        self.assertNotIn("missing_custom", resolved)
        self.assertNotIn("mcp__docs__missing", resolved)
        self.assertNotIn("eval", resolved)
        self.assertNotIn("task", resolved)

    def test_factory_passes_action_only_custom_ptc_access_to_quickjs(self) -> None:
        """Plan filtering should happen before the effective PTC list is built."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tools_dir = workspace / ".mira" / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "lookup.py").write_text(
                '''from langchain.tools import tool


@tool
def project_lookup(query: str) -> str:
    """Look up project information."""
    return query
''',
                encoding="utf-8",
            )
            config = {
                "settings": {
                    "hitl": {
                        "tools": {
                            "project_lookup": {
                                "enabled": True,
                                "plan_access": False,
                                "ptc": True,
                            }
                        }
                    }
                }
            }
            with (
                patch("agent.factory.get_llm", return_value="model"),
                patch("agent.middleware.builder.CodeInterpreterMiddleware", return_value="code") as code,
                patch("agent.middleware.builder.create_mira_summarization_middleware", return_value="auto-summary"),
                patch("agent.middleware.builder.MiraCompactionMiddleware", return_value="summary"),
                patch(
                    "agent.factory.create_deep_agent",
                    side_effect=[type("Agent", (), {})(), type("Agent", (), {})()],
                ),
            ):
                factory.build_agent(config, workspace, "checkpointer")
                factory.build_plan_agent(config, workspace, "checkpointer")

        action_ptc = code.call_args_list[0].kwargs["ptc"]
        plan_ptc = code.call_args_list[1].kwargs["ptc"]
        self.assertIn("project_lookup", action_ptc)
        self.assertNotIn("project_lookup", plan_ptc)

    def test_default_tool_specs_use_current_eval_name(self) -> None:
        """Fallback UI metadata should use the current interpreter tool name."""
        names = [tool["name"] for tool in DEFAULT_TOOL_SPECS]

        self.assertIn("eval", names)
        self.assertNotIn("execute", names)

    def test_resource_specs_normalize_agent_metadata(self) -> None:
        """UI resource specs should come from attached agent metadata."""
        agent = type(
            "Agent",
            (),
            {
                "mira_resources": {
                    "memories": [
                        {
                            "name": "AGENTS.md",
                            "path": "/.mira/memories/AGENTS.md",
                            "source": "project",
                            "replaces": "default",
                        }
                    ],
                }
            },
        )()

        self.assertEqual(
            resource_specs(agent)["memories"],
            [
                {
                    "name": "AGENTS.md",
                    "path": "/.mira/memories/AGENTS.md",
                    "source": "project",
                    "replaces": "default",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
