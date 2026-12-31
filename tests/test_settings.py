"""Tests for workspace settings persistence."""

from __future__ import annotations

from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from config import settings
from core.application import MiraApplication, MiraSession
from core.interface import NullFrontend


class SettingsTests(unittest.TestCase):
    """Tests for .mira/settings.yml loading and normalization."""

    def test_repeated_tool_call_guard_defaults_round_trip_toggle_and_reset(self) -> None:
        expected = {"enabled": False, "max_repeats": 3, "max_blocked_attempts": 2}
        self.assertEqual(settings.repeated_tool_call_guard_settings(None), expected)
        configured = settings.set_repeated_tool_call_guard_enabled({}, True)
        configured = settings.set_repeated_tool_call_limit(configured, "max_repeats", 8)
        configured = settings.set_repeated_tool_call_limit(configured, "max_blocked_attempts", 4)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            self.assertTrue(settings.save_settings(workspace, configured))
            self.assertEqual(settings.load_settings(workspace), configured)
            disabled = settings.set_repeated_tool_call_guard_enabled(configured, False)
            self.assertTrue(settings.save_settings(workspace, disabled))
            restored = settings.set_repeated_tool_call_guard_enabled(settings.load_settings(workspace), True)
            self.assertEqual(restored, configured)
            self.assertEqual(settings.settings_issues(restored), [])
        self.assertEqual(settings.repeated_tool_call_guard_settings({"settings": configured}),
                         {"enabled": True, "max_repeats": 8, "max_blocked_attempts": 4})
        self.assertEqual(settings.repeated_tool_call_guard_settings(settings.reset_tab_settings(configured, "general")), expected)

    def test_repeated_tool_call_guard_normalization_and_invalid_threshold_diagnostics(self) -> None:
        configured = settings.set_repeated_tool_call_limit({}, "max_repeats", 7)
        for key in ("max_repeats", "max_blocked_attempts"):
            for value in (True, False, "3", "invalid", 0, -1, 101, 3.5, None):
                with self.subTest(key=key, value=value):
                    raw = {"system": {settings.REPEATED_TOOL_CALL_GUARD: {key: value}}}
                    self.assertFalse(settings.valid_repeated_tool_call_limit(value))
                    self.assertEqual(settings.set_repeated_tool_call_limit(configured, key, value), configured)
                    self.assertEqual(settings.repeated_tool_call_guard_settings(raw)[key],
                                     settings.DEFAULT_SETTINGS["system"][settings.REPEATED_TOOL_CALL_GUARD][key])
                    issues = settings.settings_issues(raw)
                    self.assertEqual(len(issues), 1)
                    self.assertIn(key, str(issues[0]))
        self.assertTrue(settings.valid_repeated_tool_call_limit(100))
        self.assertEqual(settings.repeated_tool_call_guard_settings({"system": {settings.REPEATED_TOOL_CALL_GUARD: []}}),
                         settings.DEFAULT_SETTINGS["system"][settings.REPEATED_TOOL_CALL_GUARD])

    def test_tab_resets_use_factory_defaults_and_preserve_other_owners(self) -> None:
        configured = deepcopy(settings.DEFAULT_SETTINGS)
        configured["tracing"]["enabled"] = True
        configured["system"]["rubric"]["enabled"] = True
        configured["hitl"]["git_protection"]["enabled"] = True
        configured["hitl"]["execute_env"].update(mode="conda_name", name="custom")
        configured["models"].update(main="custom", context_limit_tokens=1234)
        configured["models"]["subagents"] = {"worker": {"enabled": True, "model": "custom"}}
        for name in ("read_file", "audit", "custom"):
            configured = settings.set_tool_enabled(configured, name, False)
            configured = settings.set_tool_plan_access(configured, name, False if name == "read_file" else True)
            configured = settings.set_tool_ptc(configured, name, False if name == "read_file" else True)
            configured = settings.set_tool_rubric_access(configured, name, False if name == "read_file" else True)
            configured = settings.set_tool_always_allow(configured, name, True)
        configured = settings.set_mcp_server_enabled(configured, "docs", False)
        configured = settings.set_mcp_server_always_allow(configured, "docs", True)
        configured = settings.set_mcp_server_approved_fingerprint(configured, "docs", "a" * 64)
        for key, value in (("enabled", False), ("always_allow", True), ("plan_access", True), ("ptc", True), ("rubric", True)):
            configured = settings.set_mcp_tool_policy_value(configured, "docs", "search", key, value)
        original = deepcopy(configured)
        builtin = (*settings.INBUILT_TOOLS, "audit")
        for tab in ("general", "models", "custom", "mcp", "access"):
            with self.subTest(tab=tab):
                result = settings.reset_tab_settings(configured, tab, builtin_tools=builtin, custom_tools=("custom",))
                self.assertEqual(configured, original)
                if tab != "general":
                    for key in ("system", "tracing"):
                        self.assertEqual(result[key], original[key])
                    self.assertEqual(result["hitl"]["execute_env"], original["hitl"]["execute_env"])
                if tab != "models":
                    self.assertEqual(result["models"], original["models"])
                if tab not in {"mcp", "access"}:
                    self.assertEqual(result["mcp"], original["mcp"])
                if tab == "general":
                    for key in ("system", "tracing"):
                        self.assertEqual(result[key], settings.DEFAULT_SETTINGS[key])
                    self.assertEqual(result["hitl"]["execute_env"], settings.DEFAULT_SETTINGS["hitl"]["execute_env"])
                    self.assertIsNone(result["hitl"]["git_protection"]["enabled"])
                    self.assertEqual(result["hitl"]["tools"]["custom"], original["hitl"]["tools"]["custom"])
                    for name in ("read_file", "audit"):
                        self.assertTrue(settings.tool_enabled(result, name))
                        for key in ("plan_access", "ptc", "rubric"):
                            self.assertEqual(result["hitl"]["tools"][name][key], original["hitl"]["tools"][name][key])
                    self.assertFalse(settings.tool_always_allow(result, "audit"))
                elif tab == "models":
                    self.assertEqual(result["models"], settings.DEFAULT_SETTINGS["models"])
                    self.assertEqual(result["hitl"], original["hitl"])
                elif tab == "custom":
                    self.assertTrue(settings.tool_enabled(result, "custom"))
                    self.assertFalse(settings.tool_always_allow(result, "custom"))
                    for key in ("plan_access", "ptc", "rubric"):
                        self.assertTrue(result["hitl"]["tools"]["custom"][key])
                    for name in builtin:
                        self.assertEqual(result["hitl"]["tools"].get(name), original["hitl"]["tools"].get(name))
                elif tab == "mcp":
                    self.assertTrue(settings.mcp_server_enabled(result, "docs"))
                    self.assertFalse(settings.mcp_server_always_allow(result, "docs"))
                    self.assertEqual(settings.mcp_server_approved_fingerprint(result, "docs"), "")
                    policy = settings.mcp_tool_policy(result, "docs", "search")
                    self.assertTrue(policy.enabled)
                    self.assertFalse(policy.always_allow)
                    self.assertTrue(policy.plan_access and policy.ptc and policy.rubric)
                    self.assertEqual(result["hitl"], original["hitl"])
                else:
                    for name in (*builtin, "custom"):
                        self.assertEqual(settings.tool_enabled(result, name), settings.tool_enabled(original, name))
                        self.assertEqual(settings.tool_always_allow(result, name), settings.tool_always_allow(original, name))
                    for key in ("plan_access", "ptc", "rubric"):
                        self.assertTrue(result["hitl"]["tools"]["read_file"][key])
                        self.assertFalse(result["hitl"]["tools"]["custom"].get(key, False))
                    self.assertEqual(result["mcp"]["servers"]["docs"]["approved_fingerprint"], "a" * 64)
                    self.assertFalse(settings.mcp_server_enabled(result, "docs"))
                    self.assertEqual(settings.mcp_tool_policy(result, "docs", "search"), settings.ToolPolicy(enabled=False, always_allow=True))

    def test_resets_of_fresh_settings_are_no_ops(self) -> None:
        for tab in ("general", "models", "custom", "mcp", "access"):
            with self.subTest(tab=tab):
                self.assertEqual(settings.reset_tab_settings(
                    settings.DEFAULT_SETTINGS, tab,
                    builtin_tools=(*settings.INBUILT_TOOLS, "new_feature"), custom_tools=("new_tool",),
                ), settings.DEFAULT_SETTINGS)

    def test_failed_file_replacement_keeps_saved_settings_intact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            self.assertTrue(settings.save_settings(workspace, settings.DEFAULT_SETTINGS))
            path = settings.settings_path(workspace)
            original = path.read_bytes()
            updated = settings.set_tool_enabled(settings.DEFAULT_SETTINGS, "execute", True)
            with patch("config.settings.Path.replace", side_effect=OSError("disk failure")):
                self.assertFalse(settings.save_settings(workspace, updated))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_missing_settings_yields_defaults(self) -> None:
        """Missing settings should keep Git protection and write approvals enabled."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            loaded = settings.load_settings(Path(directory))

        self.assertIsNone(settings.git_protection_preference(loaded))
        self.assertFalse(settings.tool_always_allow(loaded, "write_file"))
        self.assertFalse(settings.tool_always_allow(loaded, "edit_file"))
        self.assertFalse(settings.tool_always_allow(loaded, "eval"))
        self.assertFalse(settings.tool_always_allow(loaded, "task"))
        self.assertFalse(settings.tool_always_allow(loaded, "execute"))
        self.assertTrue(settings.tool_enabled(loaded, "write_file"))
        self.assertFalse(settings.tool_enabled(loaded, "execute"))
        self.assertFalse(settings.dynamic_subagents_enabled(loaded))
        self.assertTrue(settings.dynamic_subagent_response_schema_enabled(loaded))
        self.assertFalse(settings.planning_todos_enabled(loaded))
        self.assertEqual(settings.planning_response_status_max_retries(loaded), 2)
        self.assertFalse(settings.rubric_enabled(loaded))
        self.assertEqual(settings.rubric_max_iterations(loaded), 3)
        self.assertEqual(settings.middleware_span_mode(loaded), "hidden")
        self.assertFalse(settings.tool_always_allow(loaded, "custom_search"))
        self.assertTrue(settings.tool_enabled(loaded, "custom_search"))
        self.assertTrue(settings.tool_enabled(loaded, "delete"))
        self.assertFalse(settings.tool_always_allow(loaded, "delete"))
        self.assertFalse(settings.tool_ptc(loaded, "write_file"))
        self.assertFalse(settings.tool_ptc(loaded, "custom_search"))
        self.assertFalse(settings.tool_rubric_access(loaded, "execute"))
        self.assertFalse(settings.tool_rubric_access(loaded, "custom_search"))
        for name in settings.READ_ONLY_BUILTIN_TOOLS:
            self.assertEqual(
                loaded["hitl"]["tools"][name],
                {"enabled": True, "plan_access": True, "ptc": True, "rubric": True},
            )
            self.assertTrue(settings.tool_enabled(loaded, name))
            self.assertTrue(settings.tool_always_allow(loaded, name))
            self.assertTrue(settings.tool_plan_access(loaded, name))
            self.assertTrue(settings.tool_ptc(loaded, name))
            self.assertTrue(settings.tool_rubric_access(loaded, name))
        self.assertEqual(
            settings.execute_env_settings(loaded),
            {"mode": "system", "name": "", "prefix": "", "path": "", "allow": []},
        )

    def test_application_persists_local_and_mcp_always_allow_from_tool_metadata(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            application = MiraApplication(
                frontend=NullFrontend(),
                workspace=workspace,
                config={"settings": settings.load_settings(workspace)},
            )
            local_agent = SimpleNamespace(
                mira_tool_specs=[{"name": "custom_write", "source": "project"}]
            )
            mcp_agent = SimpleNamespace(
                mira_tool_specs=[
                    {
                        "name": "generated_name_without_identity",
                        "source": "mcp",
                        "server": "docs",
                        "original_name": "search",
                    }
                ]
            )

            application.persist_tool_always_allow(local_agent, {"name": "custom_write"})
            application.persist_tool_always_allow(
                mcp_agent, {"name": "generated_name_without_identity"}
            )
            loaded = settings.load_settings(workspace)

        self.assertTrue(settings.tool_always_allow(loaded, "custom_write"))
        self.assertTrue(settings.mcp_tool_policy(loaded, "docs", "search").always_allow)
        self.assertEqual(application._policy_refresh_generation, 2)

    def test_application_does_not_mark_policy_pending_when_persistence_fails(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            application = MiraApplication(
                frontend=NullFrontend(),
                workspace=workspace,
                config={"settings": settings.load_settings(workspace)},
            )
            agent = SimpleNamespace(mira_tool_specs=[{"name": "write_file"}])
            with patch("config.settings.save_settings", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "could not persist Always allow"):
                    application.persist_tool_always_allow(agent, {"name": "write_file"})

        self.assertEqual(application._policy_refresh_generation, 0)
    def test_read_only_builtin_access_persists_independently(self) -> None:
        """Safe reads should persist independent Plan, PTC, and Rubric access."""
        configured = settings.normalize_settings(
            {
                "hitl": {
                    "tools": {
                        "read_file": {
                            "enabled": False,
                            "always_allow": False,
                            "plan_access": False,
                            "ptc": False,
                            "rubric": False,
                        }
                    }
                }
            }
        )

        self.assertEqual(
            configured["hitl"]["tools"]["read_file"],
            {"enabled": False, "plan_access": False, "ptc": False, "rubric": False},
        )
        self.assertFalse(settings.tool_plan_access(configured, "read_file"))
        self.assertFalse(settings.tool_ptc(configured, "read_file"))
        self.assertFalse(settings.tool_rubric_access(configured, "read_file"))

        enabled = settings.set_tool_enabled(configured, "read_file", True)
        enabled = settings.set_tool_plan_access(enabled, "read_file", True)
        enabled = settings.set_tool_ptc(enabled, "read_file", False)
        enabled = settings.set_tool_rubric_access(enabled, "read_file", True)
        self.assertTrue(settings.tool_plan_access(enabled, "read_file"))
        self.assertFalse(settings.tool_ptc(enabled, "read_file"))
        self.assertTrue(settings.tool_rubric_access(enabled, "read_file"))
        self.assertTrue(settings.tool_always_allow(enabled, "read_file"))
        self.assertNotIn("always_allow", enabled["hitl"]["tools"]["read_file"])

        fixed_approval = settings.set_tool_always_allow(enabled, "read_file", False)
        self.assertTrue(settings.tool_always_allow(fixed_approval, "read_file"))
        self.assertNotIn("always_allow", fixed_approval["hitl"]["tools"]["read_file"])

        globally_disabled = settings.set_tool_enabled(enabled, "read_file", False)
        self.assertFalse(settings.tool_plan_access(globally_disabled, "read_file"))
        self.assertFalse(settings.tool_ptc(globally_disabled, "read_file"))
        self.assertFalse(settings.tool_rubric_access(globally_disabled, "read_file"))
        self.assertTrue(globally_disabled["hitl"]["tools"]["read_file"]["plan_access"])
        self.assertTrue(globally_disabled["hitl"]["tools"]["read_file"]["rubric"])

        issues = settings.settings_issues(
            {"hitl": {"tools": {"read_file": {"enabled": True, "ptc": True}}}}
        )
        self.assertEqual(issues, [])

    def test_each_read_only_builtin_round_trips_each_access_policy(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = settings.load_settings(workspace)
            for index, name in enumerate(settings.READ_ONLY_BUILTIN_TOOLS):
                configured = settings.set_tool_plan_access(configured, name, index % 2 == 0)
                configured = settings.set_tool_ptc(configured, name, index % 2 == 1)
                configured = settings.set_tool_rubric_access(configured, name, index < 2)
            self.assertTrue(settings.save_settings(workspace, configured))
            loaded = settings.load_settings(workspace)

        for index, name in enumerate(settings.READ_ONLY_BUILTIN_TOOLS):
            self.assertEqual(settings.tool_plan_access(loaded, name), index % 2 == 0)
            self.assertEqual(settings.tool_ptc(loaded, name), index % 2 == 1)
            self.assertEqual(settings.tool_rubric_access(loaded, name), index < 2)
            self.assertTrue(settings.tool_always_allow(loaded, name))

    def test_execute_env_settings_normalize_supported_modes(self) -> None:
        """Execute environment settings should keep names, paths, and allowlists only."""
        loaded = settings.normalize_settings(
            {
                "hitl": {
                    "execute_env": {
                        "mode": "conda_name",
                        "name": "project_env",
                        "prefix": r"C:\Users\me\.conda\envs\ignored",
                        "path": ".venv",
                        "allow": ["CUDA_HOME", "HF_HOME", "CUDA_HOME", "BAD=VALUE", "*", "bad-name"],
                    }
                }
            }
        )

        execute_env = settings.execute_env_settings(loaded)
        self.assertEqual(execute_env["mode"], "conda_name")
        self.assertEqual(execute_env["name"], "project_env")
        self.assertEqual(execute_env["prefix"], r"C:\Users\me\.conda\envs\ignored")
        self.assertEqual(execute_env["path"], ".venv")
        self.assertEqual(execute_env["allow"], ["CUDA_HOME", "HF_HOME"])

        self.assertEqual(
            settings.execute_env_settings({"hitl": {"execute_env": {"mode": "conda_prefix", "prefix": "C:/env"}}})[
                "mode"
            ],
            "conda_prefix",
        )
        self.assertEqual(
            settings.execute_env_settings({"hitl": {"execute_env": {"mode": "venv", "path": ".venv"}}})["mode"],
            "venv",
        )

    def test_middleware_span_mode_validates_normalizes_and_round_trips(self) -> None:
        missing = settings.normalize_settings({"tracing": {"enabled": True, "profile": "phoenix"}})
        self.assertEqual(settings.middleware_span_mode(missing), "hidden")

        full = settings.set_middleware_span_mode(missing, "full")
        self.assertEqual(settings.middleware_span_mode(full), "full")
        with self.assertRaises(ValueError):
            settings.set_middleware_span_mode(full, "custom")

        issues = settings.settings_issues({"tracing": {"middleware_spans": "custom"}})
        self.assertEqual(len(issues), 1)
        self.assertIn("tracing.middleware_spans", issues[0].summary)
        self.assertEqual(
            settings.middleware_span_mode({"tracing": {"middleware_spans": "custom"}}),
            "hidden",
        )

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            self.assertTrue(settings.save_settings(workspace, full))
            loaded = settings.load_settings(workspace)
            text = settings.settings_path(workspace).read_text(encoding="utf-8")
        self.assertEqual(settings.middleware_span_mode(loaded), "full")
        self.assertIn("middleware_spans: full", text)

    def test_execute_env_allow_accepts_comma_separated_names(self) -> None:
        """The UI helper should save env var names without saving values."""
        updated = settings.set_execute_env_allow(
            settings.DEFAULT_SETTINGS,
            "CUDA_HOME, HF_HOME, REQUESTS_CA_BUNDLE, TOKEN=value",
        )

        execute_env = settings.execute_env_settings(updated)
        self.assertEqual(execute_env["allow"], ["CUDA_HOME", "HF_HOME", "REQUESTS_CA_BUNDLE"])

    def test_dynamic_subagents_setting_defaults_off_and_can_toggle(self) -> None:
        """Dynamic eval subagents should be disabled unless explicitly enabled."""
        loaded = settings.normalize_settings({})

        self.assertFalse(settings.dynamic_subagents_enabled(loaded))

        updated = settings.set_dynamic_subagents(loaded, True)
        self.assertTrue(settings.dynamic_subagents_enabled(updated))

        updated = settings.set_dynamic_subagents(updated, False)
        self.assertFalse(settings.dynamic_subagents_enabled(updated))

    def test_dynamic_subagents_require_eval_and_task_without_implicit_restore(self) -> None:
        """Runtime and setters should enforce both QuickJS dependencies."""
        configured = settings.normalize_settings(
            {
                "system": {"dynamic_subagents": {"enabled": True, "response_schema": False}},
                "hitl": {"tools": {"eval": {"enabled": False}, "task": {"enabled": True}}},
            }
        )

        self.assertFalse(settings.dynamic_subagents_enabled(configured))
        self.assertFalse(configured["system"]["dynamic_subagents"]["enabled"])
        self.assertFalse(settings.dynamic_subagent_response_schema_enabled(configured))

        enabled = settings.set_dynamic_subagents(settings.DEFAULT_SETTINGS, True)
        self.assertTrue(settings.dynamic_subagents_enabled(enabled))
        disabled = settings.set_tool_enabled(enabled, "task", False)
        self.assertFalse(settings.dynamic_subagents_enabled(disabled))
        self.assertFalse(disabled["system"]["dynamic_subagents"]["enabled"])

        restored_dependency = settings.set_tool_enabled(disabled, "task", True)
        self.assertFalse(settings.dynamic_subagents_enabled(restored_dependency))
        explicitly_restored = settings.set_dynamic_subagents(restored_dependency, True)
        self.assertTrue(settings.dynamic_subagents_enabled(explicitly_restored))

    def test_ptc_policy_round_trips_and_rejects_eval_and_task(self) -> None:
        """PTC should persist independently while remaining N/A for bridge tools."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = settings.normalize_settings(
                {
                    "hitl": {
                        "tools": {
                            "write_file": {"always_allow": False, "ptc": True},
                            "custom_search": {"always_allow": True, "ptc": True},
                            "eval": {"ptc": True},
                            "task": {"ptc": True},
                        }
                    },
                    "mcp": {
                        "servers": {
                            "docs": {"tools": {"search": {"ptc": True}}},
                        }
                    },
                }
            )

            self.assertTrue(settings.tool_ptc(configured, "write_file"))
            self.assertFalse(settings.tool_always_allow(configured, "write_file"))
            self.assertTrue(settings.tool_ptc(configured, "custom_search"))
            self.assertTrue(settings.tool_always_allow(configured, "custom_search"))
            self.assertFalse(settings.tool_ptc(configured, "eval"))
            self.assertFalse(settings.tool_ptc(configured, "task"))
            self.assertNotIn("ptc", configured["hitl"]["tools"]["eval"])
            self.assertNotIn("ptc", configured["hitl"]["tools"]["task"])
            self.assertTrue(settings.mcp_tool_policy(configured, "docs", "search").ptc)

            rejected = settings.set_tool_ptc(configured, "eval", True)
            self.assertFalse(settings.tool_ptc(rejected, "eval"))
            independent = settings.set_tool_ptc(configured, "write_file", False)
            self.assertFalse(settings.tool_ptc(independent, "write_file"))
            self.assertFalse(settings.tool_always_allow(independent, "write_file"))

            self.assertTrue(settings.save_settings(workspace, configured))
            loaded = settings.load_settings(workspace)

        self.assertTrue(settings.tool_ptc(loaded, "write_file"))
        self.assertTrue(settings.tool_ptc(loaded, "custom_search"))
        self.assertTrue(settings.mcp_tool_policy(loaded, "docs", "search").ptc)

    def test_rubric_access_round_trips_and_only_allows_execute_builtin(self) -> None:
        """Rubric access should default off and reject inapplicable built-ins."""
        configured = settings.normalize_settings(
            {
                "hitl": {
                    "tools": {
                        "execute": {"rubric": True},
                        "write_file": {"rubric": True},
                        "custom_search": {"rubric": True},
                    }
                },
                "mcp": {"servers": {"docs": {"tools": {"search": {"rubric": True}}}}},
            }
        )

        self.assertTrue(settings.tool_rubric_access(configured, "execute"))
        self.assertFalse(settings.tool_rubric_access(configured, "write_file"))
        self.assertNotIn("rubric", configured["hitl"]["tools"]["write_file"])
        self.assertTrue(settings.tool_rubric_access(configured, "custom_search"))
        self.assertTrue(settings.mcp_tool_policy(configured, "docs", "search").rubric)
        self.assertFalse(settings.tool_rubric_access(settings.normalize_settings({}), "custom_search"))

        rejected = settings.set_tool_rubric_access(configured, "edit_file", True)
        self.assertFalse(settings.tool_rubric_access(rejected, "edit_file"))

    def test_planning_todos_default_off_and_can_toggle(self) -> None:
        """Planning todos should be an explicit, reversible opt-in."""
        loaded = settings.normalize_settings({})

        self.assertFalse(settings.planning_todos_enabled(loaded))
        updated = settings.set_planning_todos(loaded, True)
        self.assertTrue(settings.planning_todos_enabled(updated))
        updated = settings.set_planning_todos(updated, False)
        self.assertFalse(settings.planning_todos_enabled(updated))

    def test_recursive_delete_uses_configurable_approval_policy(self) -> None:
        """Delete should keep the conservative default while respecting opt-out."""
        default = settings.normalize_settings({})
        self.assertFalse(settings.tool_always_allow(default, "delete"))

        loaded = settings.normalize_settings(
            {"hitl": {"tools": {"delete": {"enabled": True, "always_allow": True}}}}
        )

        self.assertTrue(settings.tool_enabled(loaded, "delete"))
        self.assertTrue(settings.tool_always_allow(loaded, "delete"))
        updated = settings.set_tool_always_allow(loaded, "delete", False)
        self.assertFalse(settings.tool_always_allow(updated, "delete"))

    def test_dynamic_response_schema_defaults_on_and_can_toggle(self) -> None:
        """Dynamic response schemas should stay enabled for compatibility."""
        loaded = settings.normalize_settings({})

        self.assertTrue(settings.dynamic_subagent_response_schema_enabled(loaded))

        updated = settings.set_dynamic_subagent_response_schema(loaded, False)
        self.assertFalse(settings.dynamic_subagent_response_schema_enabled(updated))
        self.assertFalse(settings.dynamic_subagents_enabled(updated))

        updated = settings.set_dynamic_subagent_response_schema(updated, True)
        self.assertTrue(settings.dynamic_subagent_response_schema_enabled(updated))

    def test_rubric_settings_normalize_and_preserve_invalid_iteration_values(self) -> None:
        """Rubric settings should default safely and reject unsupported caps."""
        loaded = settings.normalize_settings(
            {"system": {"rubric": {"enabled": True, "max_iterations": 5}}}
        )
        self.assertTrue(settings.rubric_enabled(loaded))
        self.assertEqual(settings.rubric_max_iterations(loaded), 5)

        for value in (0, -1, 21, True, "4"):
            updated = settings.set_rubric_max_iterations(loaded, value)
            self.assertEqual(settings.rubric_max_iterations(updated), 5)

        malformed = settings.normalize_settings(
            {"system": {"rubric": {"enabled": "yes", "max_iterations": 0}}}
        )
        self.assertFalse(settings.rubric_enabled(malformed))
        self.assertEqual(settings.rubric_max_iterations(malformed), 3)

    def test_planning_response_status_retries_normalize_and_preserve_invalid_values(self) -> None:
        """The shared Plan/Goal retry cap should follow rubric-style bounds."""
        loaded = settings.normalize_settings(
            {"system": {"planning_response_status": {"max_retries": 5}}}
        )
        self.assertEqual(settings.planning_response_status_max_retries(loaded), 5)

        for value in (1, 20):
            updated = settings.set_planning_response_status_max_retries(loaded, value)
            self.assertEqual(settings.planning_response_status_max_retries(updated), value)

        for value in (0, -1, 21, True, "4"):
            updated = settings.set_planning_response_status_max_retries(loaded, value)
            self.assertEqual(settings.planning_response_status_max_retries(updated), 5)

        malformed = settings.normalize_settings(
            {"system": {"planning_response_status": {"max_retries": 0}}}
        )
        self.assertEqual(settings.planning_response_status_max_retries(malformed), 2)

    def test_retired_planning_next_action_key_becomes_startup_issue(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            retired = deepcopy(settings.DEFAULT_SETTINGS)
            retired["system"]["planning_next_action"] = retired["system"].pop(
                "planning_response_status"
            )
            self.assertTrue(settings.save_settings(workspace, retired))
            path = settings.settings_path(workspace)
            text = path.read_text(encoding="utf-8").replace(
                "planning_response_status:", "planning_next_action:"
            )
            path.write_text(text, encoding="utf-8")

            result = settings.load_settings_result(workspace)
            self.assertFalse(result.valid)
            self.assertIn("planning_next_action", result.issues[0].summary)

    def test_partial_settings_use_defaults_and_invalid_shapes_become_issues(self) -> None:
        """Omitted fields use defaults while malformed or unknown fields remain visible."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            path = settings.settings_path(workspace)
            path.parent.mkdir()
            path.write_text(
                "system:\n"
                "  dynamic_subagents:\n"
                "    enabled: true\n"
                "    response_schema: false\n"
                "hitl:\n"
                "  git_protection:\n"
                "    enabled: false\n"
                "  tools:\n"
                "    write_file:\n"
                "      enabled: false\n"
                "      always_allow: true\n",
                encoding="utf-8",
            )

            partial = settings.load_settings_result(workspace)
            self.assertTrue(partial.valid)
            self.assertEqual(partial.issues, ())
            self.assertEqual(partial.settings["models"]["context_limit_tokens"], 32768)

            path.write_text("hitl: [", encoding="utf-8")
            malformed = settings.load_settings_result(workspace)
            self.assertFalse(malformed.valid)
            self.assertIn("Invalid settings.yml", malformed.issues[0].summary)

            self.assertTrue(settings.save_settings(workspace, settings.DEFAULT_SETTINGS))
            exact = path.read_text(encoding="utf-8")
            path.write_text(f"{exact}unknown: true\n", encoding="utf-8")
            unknown = settings.load_settings_result(workspace)
            self.assertFalse(unknown.valid)
            self.assertIn("Unsupported setting: unknown", unknown.issues[0].summary)

            path.write_text(exact.replace("max_retries: 2", "max_retries: 0"), encoding="utf-8")
            invalid = settings.load_settings_result(workspace)
            self.assertFalse(invalid.valid)
            self.assertIn("planning_response_status.max_retries", invalid.issues[0].summary)

    def test_save_settings_writes_expected_yaml(self) -> None:
        """Saving toggles should persist the normalized schema."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            updated = settings.set_git_protection(settings.load_settings(workspace), False)
            updated = settings.set_planning_todos(updated, True)
            updated = settings.set_planning_response_status_max_retries(updated, 4)
            updated = settings.set_tool_always_allow(updated, "delete", True)
            updated = settings.set_tool_always_allow(updated, "web_search", False)
            updated = settings.set_tool_enabled(updated, "web_search", False)

            self.assertTrue(settings.save_settings(workspace, updated))
            text = settings.settings_path(workspace).read_text(encoding="utf-8")
            loaded = settings.load_settings(workspace)

        self.assertIn("settings.yml", str(settings.settings_path(workspace)))
        self.assertIn("git_protection", text)
        self.assertIn("response_schema: true", text)
        self.assertIn("web_search", text)
        self.assertIn("enabled: false", text)
        self.assertNotIn("llm_direct", text)
        self.assertNotIn("llm_direct", loaded)
        self.assertFalse(settings.git_protection_preference(loaded))
        self.assertTrue(settings.planning_todos_enabled(loaded))
        self.assertEqual(settings.planning_response_status_max_retries(loaded), 4)
        self.assertTrue(settings.tool_always_allow(loaded, "delete"))
        self.assertFalse(settings.tool_always_allow(loaded, "web_search"))
        self.assertFalse(settings.tool_enabled(loaded, "web_search"))

class ApplicationPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_policy_refresh_coalesces_and_only_rebuilds_the_agent_pair(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            config = {"settings": settings.load_settings(workspace)}
            mcp_manager = SimpleNamespace(reload=AsyncMock(), initialize=AsyncMock())
            application = MiraApplication(
                frontend=NullFrontend(),
                workspace=workspace,
                config=config,
                model_name="test-model",
                context_limit_tokens=4096,
                context_limit_source="test",
                checkpointer=object(),
                mcp_manager=mcp_manager,
            )
            source_agent = SimpleNamespace(
                mira_tool_specs=[{"name": "write_file"}, {"name": "edit_file"}]
            )
            session = MiraSession(
                application, {"id": "policy"}, agent=source_agent, plan_agent=object(),
                checkpointer=application.checkpointer, private_store=SimpleNamespace(save_metadata=lambda _: None),
            )
            application.persist_tool_always_allow(source_agent, {"name": "write_file"})
            application.persist_tool_always_allow(source_agent, {"name": "edit_file"})
            resources = SimpleNamespace(
                subagent_discovery=object(),
                tool_failures=[],
                metadata={"tools": []},
                project_backend=object(),
            )
            rebuilt = SimpleNamespace(mira_tool_specs=[])
            rebuilt_plan = SimpleNamespace(mira_tool_specs=[])
            with (
                patch("agent.resources.build_resources", side_effect=[resources, resources]) as build_resources,
                patch("agent.resources.configure_subagents", return_value=resources),
                patch("agent.factory.build_agent", return_value=rebuilt) as build_agent,
                patch("agent.factory.build_plan_agent", return_value=rebuilt_plan) as build_plan_agent,
            ):
                await application.refresh_agents_for_policy()
                await application.refresh_agents_for_policy()

        self.assertIs(session.agent, rebuilt)
        self.assertIs(session.plan_agent, rebuilt_plan)
        self.assertIs(application.agent, rebuilt)
        self.assertIs(application.plan_agent, rebuilt_plan)
        self.assertEqual(build_resources.call_count, 2)
        build_agent.assert_called_once()
        build_plan_agent.assert_called_once()
        mcp_manager.reload.assert_not_awaited()
        mcp_manager.initialize.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
