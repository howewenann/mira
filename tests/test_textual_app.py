"""Tests for the Textual interactive UI."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import unittest
from copy import deepcopy
from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import aiosqlite
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from pyfiglet import Figlet
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text
from textual.app import App, ComposeResult
from textual.color import Color
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import MouseMove, Paste
from textual.selection import SELECT_ALL
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    ContentSwitcher,
    DataTable,
    Input,
    OptionList,
    Select,
    SelectionList,
    Static,
    TextArea,
)

from agent.middleware.compaction import PostTurnCompactionResult
from agent.middleware.context_overflow import context_overflow_error, set_context_overflow_notice
from agent.mcp.prompts import PromptRegistry
from agent.mcp.models import PromptArgument, PromptSpec
from agent.planning.policy import PLANNING_STAGE_PLAN_FINALIZE, PLANNING_STAGE_PLAN_RESEARCH
from agent.tools.specs import mira_environment_label
from config.metadata import ModelMetadata
from config.llm import ModelProfile, ModelRegistry
from config.runtime import LaunchOptions, build_runtime_snapshot
from config.tracing import TRACING_REGISTRY_TEMPLATE, load_tracing_registry, tracing_path
from config.settings import (
    DEFAULT_SETTINGS,
    EXECUTE_ENV_MODES,
    READ_ONLY_BUILTIN_TOOLS,
    dynamic_subagent_response_schema_enabled,
    dynamic_subagents_enabled,
    execute_env_settings,
    git_protection_preference,
    load_settings,
    mcp_tool_policy,
    planning_response_status_max_retries,
    planning_todos_enabled,
    rubric_enabled,
    rubric_max_iterations,
    save_settings,
    set_model_assignment,
    set_git_protection,
    set_dynamic_subagents,
    set_mcp_server_always_allow,
    set_mcp_server_enabled,
    set_mcp_tool_policy_value,
    set_tool_enabled,
    set_tool_plan_access,
    set_tool_ptc,
    set_tool_rubric_access,
    set_rubric_enabled,
    tool_always_allow,
    tool_enabled,
    tool_plan_access,
    tool_ptc,
    tool_rubric_access,
)
from config.version import display_version
from core.application import MiraSession
from core.diagnostics.issues import Issue
from core.diagnostics.logging import get_diagnostics_logger, setup_diagnostics_logging
from core.execution.streams.rubric import RubricEventRenderer
from core.execution.inspection.live import InspectionEvent
from core.execution.inspection.subagents import SubagentInspectionCoordinator
from core.execution.runner import SubagentRequestRenderer
from core.execution.streams.subagents import consume_subagents
from core.execution.streams.tools import CONTROL_TOOLS
from core.interface import FrontendEmitter
from mira.api import MessageEvent
from ui.shared.trace import TraceStream
from session.goals import current_goal, goal_artifact
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from session.plans import current_plan, plan_artifact
from session.recorder import SessionEventEmitter
from session.recorder import SessionRecorder
from session.store import SessionStore
from session.workflows import freeze_workflow_value
from ui.textual.commands import dispatcher as repl
from ui.textual.commands.help import command_help_entries
from ui.shared.interrupts import ASK_USER_OPEN_OPTION, action_choices, action_preview, normalize_plan
from ui.textual.app import DESTRUCTIVE_CONFIRM_CHOICES, MiraApp
from core.application.files import discover_project_files
from core.application.input_history import append_prompt_history, read_prompt_history
from ui.textual.widgets.workspace import Workspace
from ui.textual.adapter import TextualFrontend
from ui.terminal.renderer import Renderer
from ui.textual.runtime_report import runtime_report
from ui.textual.splash import HINTS, VERSION, blocky_wordmark, splash_text
from ui.shared.terminal.colors import (
    TOOL_CANCELLED_COLOR,
    TOOL_COMPLETED_COLOR,
    TOOL_DURATION_COLOR,
    TOOL_FAILED_COLOR,
    TOOL_PREPARING_COLOR,
    TOOL_RUNNING_COLOR,
    strip_ansi,
)
from ui.textual.widgets import (
    AutocompleteInput,
    ChatLog,
    ContextReportScreen,
    ContextStatus,
    Inspector,
    MCPElicitationForm,
    PromptBox,
    PromptPanel,
    SessionHistory,
    SettingsPanel,
    StatusBar,
    SubagentsPanel,
)
from ui.textual.widgets.autocomplete_input import (
    CompletionItem,
    MAX_VISIBLE_COMPLETIONS,
    file_items,
    native_command_items,
)
from ui.textual.widgets.settings_panel import SettingsHeaderRow
from ui.textual.widgets.status_bar import STATUS_STARTING_COLOR
from ui.textual.widgets.subagent_panel import (
    PANEL_BODY_ROWS,
    STATUS_COL,
    TIME_COL,
    SubagentRecord,
    SubagentRunTable,
    append_task_cell,
    group_status_icon,
    truncate_cells,
)
from core.execution.workflow_demo import build_workflow_demo
from ui.textual.widgets.session_history import (
    SessionActionMenuScreen,
    SessionItem,
    session_display_title,
    session_label,
    session_records,
)
from ui.textual.widgets.rubric_bubble import RubricGraderBubble, RubricVerifierBubble
from ui.textual.widgets.tool_bubble import TOOL_ARGS_MAX_ROWS, ToolArgumentTextArea, ToolBubble
from ui.textual.widgets.activity import ActivityDetail, ActivityTurn
from ui.textual.widgets.workflow_bubble import (
    WorkflowAgentSelected,
    WorkflowNodeSelected,
    WorkflowTreeBubble,
    WorkflowValueBubble,
)


PROMPT_BUTTON_FOCUS_BACKGROUND = Color.parse("#d2a957")
PROMPT_BUTTON_FOCUS_COLOR = Color.parse("#0c0f10")


class FakeStore:
    """Store double used by app smoke tests."""

    def __init__(self) -> None:
        self.saves: list[dict[str, Any]] = []
        self.clear_all_calls = 0
        self.clear_compactions_calls = 0
        self.new_sessions = 0

    def save(self, record: dict[str, Any]) -> None:
        """Ignore session saves."""
        self.saves.append(record)
        return None

    def session_paths(self):
        return list(dict.fromkeys(Path(record["id"]) for record in self.saves))

    def read(self, path):
        return deepcopy(next(record for record in reversed(self.saves) if record["id"] == str(path)))

    def path(self, session_id):
        return session_id

    def save_metadata(self, record):
        self.save(record)

    def load(self, session_id: str | None, resume: bool, workspace: Path) -> dict[str, Any]:
        """Return a new session for tests that exercise session creation."""
        self.new_sessions += 1
        record = {
            "id": session_id or f"new-thread-{self.new_sessions}",
            "title": "Untitled session",
            "workspace": str(workspace),
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "turns": 0,
            "dashboard": {},
            "events": [],
        }
        self.save(record)
        return record

    def clear_all(self) -> int:
        """Record all-session clears."""
        self.clear_all_calls += 1
        return 3

    def clear_compactions(self) -> int:
        """Record compaction archive clears."""
        self.clear_compactions_calls += 1
        return 2


class FakeWorker:
    """Worker double for cancel binding tests."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class PromptBoxTestApp(App[None]):
    """Minimal app for testing PromptBox key dispatch without runtime work."""

    def __init__(self) -> None:
        super().__init__()
        self.submissions: list[str] = []
        self.local_files: list[Path] = []

    def compose(self) -> ComposeResult:
        yield PromptBox()

    def on_prompt_box_submitted(self, message: PromptBox.Submitted) -> None:
        self.submissions.append(message.value)

    def on_prompt_box_local_files_pasted(self, message: PromptBox.LocalFilesPasted) -> None:
        self.local_files.extend(message.paths)


class FakeAutocompleteBackend:
    """Async project-backend double with observable enumeration starts."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.calls = 0
        self.walks = 0

    async def als(self, path: str) -> Any:
        self.calls += 1
        if path == "/":
            self.walks += 1
        return SimpleNamespace(entries=self._entries(path))

    def _entries(self, directory: str) -> list[dict[str, Any]]:
        prefix = directory.strip("/")
        prefix = f"{prefix}/" if prefix else ""
        entries: dict[str, dict[str, Any]] = {}
        for file_path in self.paths:
            if not file_path.startswith(prefix):
                continue
            remaining = file_path[len(prefix) :]
            name, separator, _rest = remaining.partition("/")
            virtual_path = f"/{prefix}{name}"
            entries[virtual_path] = {
                "path": f"{virtual_path}/" if separator else virtual_path,
                "is_dir": bool(separator),
            }
        return list(entries.values())


class DelayedAutocompleteBackend(FakeAutocompleteBackend):
    """Backend double whose result can arrive after an interaction ends."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(paths)
        self.release = asyncio.Event()

    async def als(self, path: str) -> Any:
        self.calls += 1
        if path == "/":
            self.walks += 1
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                # Simulate a backend operation that still returns after cancellation.
                await self.release.wait()
        return SimpleNamespace(entries=self._entries(path))


class AutocompleteTestApp(App[None]):
    """Small autocomplete shell that records PromptBox submissions."""

    CSS = """
    AutocompleteInput { width: 100%; height: auto; }
    #autocomplete-options {
        width: 100%;
        height: auto;
        max-height: 12;
        border: solid cyan;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #prompt { width: 100%; height: 5; }
    """

    def __init__(self, backend: Any = None, tool_provider: Any = None, *, compact: bool = False) -> None:
        super().__init__()
        self.backend = backend
        self.tool_provider = tool_provider
        self.compact = compact
        self.submissions: list[str] = []

    def compose(self) -> ComposeResult:
        yield AutocompleteInput(
            file_provider=(lambda: discover_project_files(self.backend)) if self.backend else None,
            tool_provider=self.tool_provider,
            compact=self.compact,
        )

    def on_mount(self) -> None:
        self.query_one(PromptBox).focus()

    def on_prompt_box_submitted(self, message: PromptBox.Submitted) -> None:
        self.submissions.append(message.value)


def renderable_plain(widget: Any) -> str:
    """Return retained semantic content, including closed activity details."""
    if isinstance(widget, ActivityTurn):
        return "\n".join(
            renderable_plain(item)
            for child in widget.body.children
            for item in (child.children if child.has_class("activity-keylines") else (child,))
        )
    if isinstance(widget, ActivityDetail):
        return renderable_plain(widget.source)
    renderable = getattr(widget, "renderable", None) or getattr(widget, "_renderable", None) or getattr(widget, "content", "")
    plain = getattr(renderable, "plain", None)
    if plain is not None:
        return str(plain)
    if isinstance(renderable, str):
        return renderable
    output = StringIO()
    Console(file=output, force_terminal=False, width=120).print(renderable)
    return output.getvalue()


async def reveal_workflow_details(app: App[Any], pilot: Any) -> None:
    """Open the production disclosures before interacting with a retained tree."""
    for detail in app.query(ActivityDetail):
        if detail.category == "Workflows":
            if not detail.turn.expanded:
                detail.turn.summary.action_toggle()
            detail.collapsed = False
    await pilot.pause()


def compositor_plain(app: App[Any]) -> str:
    """Return the text Textual actually painted to the current screen."""
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


def compositor_widget_lines(app: App[Any], widget: Any) -> list[str]:
    """Return the painted screen lines occupied by one widget."""
    region = widget.region
    strips = app.screen._compositor.render_strips()
    return [strip.text[region.x : region.right] for strip in strips[region.y : region.bottom]]


def visual_plain(value: Any) -> str:
    """Return plain text from a native widget cell or option prompt."""
    return str(getattr(value, "plain", value))


def data_table_plain(table: DataTable) -> str:
    """Return native DataTable headers and cells as searchable plain text."""
    lines = ["  ".join(column.label.plain for column in table.ordered_columns)]
    for row_key in table.rows:
        lines.append("  ".join(visual_plain(cell) for cell in table.get_row(row_key)))
    return "\n".join(lines)


def option_list_plain(options: OptionList) -> str:
    """Return native OptionList prompts as searchable plain text."""
    return "\n".join(visual_plain(option.prompt) for option in options.options)


def subagent_title_plain(panel: SubagentsPanel) -> str:
    """Return the native Collapsible title without its disclosure symbol."""
    return visual_plain(panel.query_one("#subagents-collapsible", Collapsible).title)


def subagent_groups_plain(panel: SubagentsPanel) -> str:
    """Render the production group prompts for unmounted state-model tests."""
    return "\n".join(panel._group_prompt(key).plain for key in panel._display_group_keys())


async def wait_until(predicate: Any, *, timeout: float = 2.0) -> None:
    """Wait until a UI side effect is visible to the test."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition was not met before timeout")
        await asyncio.sleep(0.02)


async def start_prompt_resize(app: App[Any], pilot: Any) -> tuple[PromptBox, Any, int, int]:
    """Press MIRA's prompt resize handle and return its screen coordinates."""
    await pilot.pause()
    prompt = app.query_one(PromptBox)
    handle = app.query_one("#prompt-resize-handle")
    x = handle.region.x + handle.region.width // 2
    y = handle.region.y
    await pilot.mouse_down(offset=(x, y))
    await pilot.pause()
    return prompt, handle, x, y


async def move_captured_mouse(pilot: Any, x: int, y: int) -> None:
    """Move the pointer while preserving Textual's active mouse capture."""
    await pilot._post_mouse_events([MouseMove], offset=(x, y), button=1)


def managed_model_config(
    *,
    profile_name: str = "test",
    provider: str = "openai",
    model: str = "test-model",
    api_base: str | None = None,
    direct: bool = False,
) -> dict[str, Any]:
    """Return a minimal registry-backed config for UI tests."""
    settings = deepcopy(DEFAULT_SETTINGS)
    settings["models"]["main"] = profile_name
    settings["models"]["context_limit_tokens"] = 8192
    values: dict[str, Any] = {"provider": provider, "model": model}
    if api_base is not None:
        values["api_base"] = api_base
    return {
        "settings": settings,
        "model_registry": ModelRegistry(
            {profile_name: ModelProfile(profile_name, values)}
        ),
        "llm_direct": direct,
    }


def write_managed_model(
    workspace: Path,
    *,
    profile_name: str = "local",
    provider: str = "lmstudio",
    model: str = "local-model",
    api_base: str = "http://localhost:1234/v1",
    api_key: str | None = None,
) -> None:
    """Persist one registry profile and select it as Main."""
    mira = workspace / ".mira"
    mira.mkdir(parents=True, exist_ok=True)
    lines = [
        "models:",
        f"  {profile_name}:",
        f"    provider: {provider}",
        f"    model: {model}",
        f"    api_base: {api_base}",
    ]
    if api_key is not None:
        lines.append(f"    api_key: {api_key}")
    (mira / "models.yml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    selected = set_model_assignment(load_settings(workspace), "main", profile_name)
    save_settings(workspace, selected)


def make_app(
    workspace: Path | None = None,
    session: dict[str, Any] | None = None,
    launch_options: LaunchOptions | None = None,
    **state_overrides: Any,
) -> MiraApp:
    """Return a bootstrapped app with fake agents and session state."""
    workspace = workspace or Path(".")
    session_record = session or {
        "id": "thread-1",
        "workspace": str(workspace),
        "created_at": "2026-01-01T00:00:00+00:00",
        "turns": 0,
        "dashboard": {
            "model": "test-model",
            "context": {
                "used_tokens": 5512,
                "limit_tokens": 8192,
                "percent": 67.2,
                "source": "usage_metadata",
            },
            "tokens": {"in": 45230, "out": 12991},
            "duration_seconds": 12,
        },
    }
    state = {
        "agent": "agent",
        "plan_agent": "plan-agent",
        "config": managed_model_config(),
        "store": FakeStore(),
        "session": session_record,
        "model_name": "test-model",
        "context_limit_tokens": 8192,
        "context_limit_source": "test",
        "checkpointer": "checkpointer",
    }
    state.update(state_overrides)
    from core.application import MiraApplication
    from core.interface.protocol import NullFrontend

    application = MiraApplication(
        frontend=NullFrontend(), workspace=workspace,
        **{key: value for key, value in state.items() if key != "session"},
        **{key: value for key, value in {
            "mcp_manager": None, "issues": [], "tool_failures": [],
            "resource_metadata": {}, "project_backend": None, "agent_unavailable_message": "Main model is not configured. Run /models.",
        }.items() if key not in state},
    )
    from session.dashboard import ensure_dashboard
    ensure_dashboard(session_record, model_name=application.model_name, context_limit_tokens=application.context_limit_tokens, context_limit_source=application.context_limit_source)
    core_session = MiraSession(application, session_record)
    if state.get("resource_metadata"):
        core_session.mode["resources"] = state["resource_metadata"]
    app = MiraApp(
        workspace=workspace,
        prebuilt={"application": application, "core_session": core_session},
        launch_options=launch_options,
        tool_output_chars=80,
    )
    application.frontend = TextualFrontend(app)
    application.agent_metadata = ModelMetadata(application.context_limit_tokens, application.context_limit_source)
    application.launch_options = launch_options or LaunchOptions()
    application._refresh_model = AsyncMock()
    app.application, app.core_session = application, core_session
    return app


def install_mcp_fixture(app, manager):
    if manager is not None:
        for state in manager.servers.values():
            defaults = {"status": "Available" if getattr(state, "usable", False) else "Disabled",
                        "error": "", "prompts": None, "resources": None, "skills": None,
                        "prompt_error": "", "resource_error": "", "skill_error": "", "stderr_tail": ""}
            for name, value in defaults.items():
                if not hasattr(state, name):
                    setattr(state, name, value)
    app.application.mcp_manager = manager
    app._refresh_runtime_view()


def mock_reconstruct_callback(rebuild):
    async def reconstruct(owner, config, **options):
        owner.config = config
        await rebuild()
        owner._runtime_changed()
    return reconstruct


def mock_runtime_reconstruction(test, application, rebuild):
    """Stub native construction while exercising the real public settings operation."""
    async def reconstruct(owner, config, **options):
        owner.config = config
        await rebuild()
        owner._runtime_changed()
    test.enterContext(patch("core.application.runtime.reconstruct", new=reconstruct))
    return rebuild


def compact_test_agent() -> SimpleNamespace:
    """Give command tests a checkpointed agent with the middleware entry point."""
    snapshot = SimpleNamespace(values={}, next=(), tasks=(), config={"configurable": {"thread_id": "thread-1"}})
    middleware = SimpleNamespace(aplan_forced_compaction_update=AsyncMock(return_value=object()))
    return SimpleNamespace(mira_compaction=middleware, aget_state=AsyncMock(return_value=snapshot))


def final_plan_interrupt(title: str = "Reviewed Plan") -> dict[str, Any]:
    """Return the complete payload emitted by the resumed PLAN finalizer."""
    return {
        "type": "finalize_plan",
        "title": title,
        "objective": "Complete the requested Plan outcome.",
        "context_and_constraints": "Preserve unrelated behavior.",
        "key_changes": ["Make the focused change."],
        "test_plan": ["Run focused checks."],
        "assumptions": ["No additional assumptions."],
        "success_criteria": "- The exact requested outcome is verified.",
    }


def final_goal_interrupt(title: str = "Reviewed Goal") -> dict[str, Any]:
    """Return the complete payload emitted by the resumed Goal finalizer."""
    return {
        "type": "finalize_goal",
        "title": title,
        "objective": "Complete the requested Goal outcome.",
        "success_criteria": "- The exact requested outcome is verified.",
    }


def start_artifact_review(
    app: MiraApp,
    kind: str,
    interrupt: dict[str, Any],
) -> asyncio.Task[dict[str, Any]]:
    """Start the same Core-owned artifact review used by real Textual turns."""
    emitter = FrontendEmitter(
        TextualFrontend(app),
        session_id=str(app.core_session.record.get("id") or ""),
    )
    recorder = SessionRecorder(app.core_session.record, app.application.store, "planning")
    bridge = SessionEventEmitter(emitter, recorder, semantic_state=app.core_session.mode)
    return asyncio.create_task(getattr(bridge, f"finalize_{kind}")(interrupt))


def fill_scrollable_chat(chat: ChatLog) -> None:
    """Add enough transcript history for Pilot scrolling tests."""
    for index in range(12):
        chat.system_message(f"history {index}\nsecond line", kind="info")


def mcp_activity_snapshot(
    batch_id: str,
    *,
    kind: str = "startup",
    finished: bool = False,
    successful: bool = False,
    rows: list[dict[str, Any]] | None = None,
    usable_count: int | None = None,
    configured_count: int | None = None,
) -> dict[str, Any]:
    """Build the presentation-safe manager payload used by activity tests."""
    servers = rows or []
    disabled = sum(row.get("stage") == "disabled" for row in servers)
    usable = sum(row.get("status") in {"Available", "Partially available"} for row in servers)
    return {
        "batch_id": batch_id,
        "kind": kind,
        "started_at": time.monotonic() - 1.2,
        "finished": finished,
        "successful": successful,
        "active_server": next(
            (str(row.get("name") or "") for row in servers if row.get("stage") == "active"),
            "",
        ),
        "servers": tuple(servers),
        "counts": {
            "ready": sum(row.get("status") == "Available" for row in servers),
            "partial": sum(row.get("status") == "Partially available" for row in servers),
            "failed": sum(row.get("status") == "Failed" for row in servers),
            "approval": sum(row.get("status") == "Approval required" for row in servers),
            "disabled": disabled,
            "waiting": sum(row.get("stage") == "waiting" for row in servers),
            "servers": len(servers) - disabled,
            "usable": usable if usable_count is None else usable_count,
            "configured": len(servers) if configured_count is None else configured_count,
            "tools": sum(int(row.get("tool_count") or 0) for row in servers),
            "prompts": sum(int(row.get("prompt_count") or 0) for row in servers),
            "resources": sum(int(row.get("resource_count") or 0) for row in servers),
        },
    }


class TextualAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_task_board_disclosure_live_and_replay(self):
        app = make_app()
        rows = [dict(id=str(i), subject=f"Build [api] {i}", owner="QA" if i != 3 else None,
                     status=status, unresolvedBlockers=["2"] if i == 4 else [])
                for i, status in enumerate(("completed", "in_progress", "pending", "pending"), 1)]
        event = dict(id=1, type="info", text="Task board · 1 of 4 complete", created_at="2026-12-20T00:00:00Z",
                     metadata=dict(team_member_id="Lead", team_board=rows))
        async with app.run_test(size=(110, 36)) as pilot:
            chat = app.query_one("#chat-log", ChatLog)
            await pilot.pause()
            chat.clear_log()
            chat.team_notice(event, "owner")
            chat.team_notice(event, "owner")
            for replay in (False, True):
                if replay:
                    chat.clear_log()
                    chat.restore_session({"id": "owner", "events": [event]})
                await pilot.pause()
                disclosure, = chat.query(".tool-args-collapsible")
                self.assertTrue(disclosure.collapsed)
                self.assertEqual(disclosure.border_title, "info")
                title = disclosure.query_one("CollapsibleTitle")
                for collapsed in (True, False):
                    await pilot.hover("#prompt")
                    await pilot.pause()
                    before = title.region
                    await pilot.hover(title)
                    await pilot.pause()
                    self.assertEqual(title.region, before)
                    self.assertIn(title.collapsed_symbol if collapsed else title.expanded_symbol, title.render().plain)
                    if collapsed:
                        if replay:
                            title.focus()
                            await pilot.press("enter")
                        else:
                            await pilot.click(title)
                        await pilot.pause()
                self.assertFalse(disclosure.collapsed)
                board = disclosure.query_one(".team-task-board")
                self.assertEqual(board.region.y, title.region.bottom + 1)
                for label in ("Build [api] 1", "QA", "Unassigned", "Done", "In progress", "Pending", "Blocked"):
                    self.assertIn(label, renderable_plain(board))
            await pilot.resize_terminal(55, 36)
            await pilot.pause()
            self.assertLessEqual(board.region.right, chat.region.right)

    async def test_team_reply_navigation_and_recruitment_disclosure(self):
        app = make_app()
        async with app.run_test(size=(100, 34)) as pilot:
            chat = app.query_one("#chat-log", ChatLog)
            stamp = "2026-12-20T00:00:00+00:00"
            notice = dict(id=1, text="Lead recruited Cat", created_at=stamp,
                          metadata=dict(team_member_id="cat", team_assignment="Argue for cats."))
            chat.team_notice(notice, "owner")
            chat.team_notice(notice, "owner")
            await pilot.pause()
            disclosure, = chat.query(".tool-args-collapsible")
            self.assertTrue(disclosure.has_class("message", "info"))
            self.assertEqual(disclosure.border_title, "info")
            self.assertTrue(disclosure.border_subtitle)
            self.assertEqual(disclosure.styles.border_top[0], "solid")
            self.assertIsNone(disclosure.tooltip)
            title = disclosure.query_one("CollapsibleTitle")
            for collapsed in (True, False):
                self.assertEqual(disclosure.collapsed, collapsed)
                before = title.region
                await pilot.hover(title)
                await pilot.pause()
                self.assertEqual(title.region, before)
                glyph = title.collapsed_symbol if collapsed else title.expanded_symbol
                self.assertIn(glyph, title.render().plain)
                await pilot.click(title)
                await pilot.pause()
                await pilot.hover("#prompt")
            entry = dict(sender="Cat", sender_key="cat", sender_index=0, recipient="Dog",
                         created_at=stamp, state="presented")
            for i in range(8):
                chat.team_message(dict(entry, id=str(i), content="Cats lead. " * 10))
            chat.team_message(dict(entry, id="reply", sender="Dog", recipient="Cat",
                                   content="Dogs collaborate.", reply_to="0"))
            # ChatLog applies its tail scroll on the refresh after content layout.
            await pilot.pause()
            await pilot.pause()
            link = chat.query_one(".team-reply-preview")
            self.assertEqual(link.region.height, 1)
            self.assertGreater(chat.scroll_y, 0)
            await pilot.click(link)
            await pilot.pause()
            source = chat._team_bubbles["0"]
            self.assertTrue(source.has_class("reply-source"))
            self.assertFalse(chat.follow_tail)
            self.assertTrue(source.region.overlaps(chat.region))
            source.remove_class("reply-source")
            link.focus()
            await pilot.press("enter")
            self.assertTrue(source.has_class("reply-source"))

    async def test_team_inspector_mail_follows_its_delayed_send_tool_on_replay(self):
        from ui.textual.widgets.team import TEAM_PALETTE

        app = make_app()
        async with app.run_test() as pilot:
            log = app.query_one("#inspector-log", ChatLog)
            log.inspector_sender = "Dog"
            log.inspector_color = TEAM_PALETTE[0]
            events = [
                dict(type="reasoning", text="Check", created_at="01"),
                dict(type="tool_call", name="team_message", args={"recipient": "Cat", "message": "Question"},
                     call_id="call", created_at="03"),
                dict(type="tool_result", name="team_message", output="accepted", call_id="call", created_at="04"),
                dict(type="assistant", text="Done", created_at="05"),
            ]
            mail = dict(id="reply", sender="Cat", kind="message", content="Answer",
                        created_at="02", after_call=("dog", "call"))
            missing = dict(mail, id="interrupted", after_call=("dog", "missing"))
            log.restore_session({"events": [dict(e, id=i, turn_id="dog") for i, e in enumerate(events, 1)]},
                                team_board=(missing, mail))
            await pilot.pause()
            self.assertEqual(log.query_one(".assistant").styles.border_top[1].hex, TEAM_PALETTE[0])
            turn = log.query_one(ActivityTurn)
            self.assertFalse(turn.summary.display)
            self.assertTrue(turn.expanded)
            thinking, tool = turn.query(ActivityDetail)
            self.assertIsInstance(tool.source, ToolBubble)
            self.assertTrue(thinking.collapsed and tool.collapsed)
            self.assertTrue(tool.group.display)
            children = list(turn.body.children)
            self.assertLess(children.index(log._team_bubbles["interrupted"]), children.index(tool.group))
            self.assertLess(children.index(tool.group), children.index(log._team_bubbles["reply"]))
            self.assertTrue(log._team_bubbles["reply"].display)

    async def test_team_progress_is_distinct_from_a_final_and_legacy_announcement(self):
        app = make_app()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatLog)
            entry = dict(sender="Lead", sender_key="Lead", sender_index=None, state="board-only",
                         recipient="You", created_at="2026-12-20T00:00:00+00:00")
            chat.team_message(dict(entry, id="a", content="Checking", progress=True))
            chat.team_message(dict(entry, id="b", content="Verified"))
            chat.team_message(dict(entry, id="c", content="Old", recipient="everyone"))
            await pilot.pause()
            self.assertEqual([renderable_plain(b) for b in chat._team_bubbles.values()],
                             ["Progress — Checking", "Verified", "@everyone Old"])
            chat.update_team_delivery(dict(entry, id="a", content="Checking"))
            self.assertEqual(renderable_plain(chat._team_bubbles["a"]), "Checking")

    async def test_team_report_is_an_ordinary_directed_message(self):
        app = make_app()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatLog)
            entry = dict(id="report", sender="Ada", sender_key="ada", sender_index=0,
                         recipient="Lead", content="Completed #1 Review\nAll checks passed.",
                         state="presented", created_at="2026-12-20T00:00:00+00:00")
            chat.team_message(entry)
            await pilot.pause()
            report = chat._team_bubbles["report"]
            self.assertTrue(report.display)
            self.assertEqual(renderable_plain(report), "@Lead " + entry["content"])

    async def test_teammate_compaction_stops_animating_after_interruption(self):
        app = make_app()
        async with app.run_test():
            inspector = app.query_one(Inspector)
            log = inspector.query_one("#inspector-log", ChatLog)
            with patch.object(type(inspector), "teammate", new_callable=PropertyMock,
                              return_value=SimpleNamespace(status="running")):
                log.compaction_started()
                block = log._compaction_block
                first = renderable_plain(block)
                inspector.tick()
                self.assertNotEqual(renderable_plain(block), first)
                log.compaction_finished(success=False)
                inspector.tick()
                self.assertEqual(renderable_plain(block), "context compaction interrupted")

    async def test_team_lead_inspector_routes_public_mail(self):
        app = make_app()
        async with app.run_test():
            owner = app.core_session
            prompt = PromptBox()
            prompt.value = "Inspector instruction"
            submission = SimpleNamespace(value=prompt.value, prompt=prompt)
            with (patch.object(type(owner), "team_enabled", new_callable=PropertyMock, return_value=True),
                  patch.object(owner, "route_team_prompt", return_value=(True, None)) as route):
                app.team_ui.submit_lead(owner, submission)
                route.assert_called_once_with("Inspector instruction", recipient="Lead", default_lead=True)
                self.assertEqual(prompt.value, "")

    async def test_unsettled_team_requires_explicit_force_disband(self) -> None:
        app = make_app()
        async with app.run_test(size=(124, 45)):
            session = app.core_session
            with (
                patch.object(type(session), "team_enabled", new_callable=PropertyMock, return_value=True),
                patch.object(session, "team_disband_needs_confirmation", return_value=True),
                patch.object(app, "foreground_interrupt", new=lambda show: show()),
                patch.object(app, "_prompt_choice", new=AsyncMock(return_value="c")) as choice,
                patch.object(session, "disband_team", new=AsyncMock()) as disband,
            ):
                await app.team_ui.toggle()
                self.assertIn("shutdown acknowledgements", choice.call_args.args[1])
                disband.assert_not_awaited()
                choice.return_value = "d"
                await app.team_ui.toggle()
                disband.assert_awaited_once_with(confirmed=True)

    async def test_empty_team_panel_keeps_hover_feedback_on_enable_button_only(self) -> None:
        from ui.textual.widgets.team import TeamRoster

        app = make_app()
        async with app.run_test(size=(124, 40)) as pilot:
            await pilot.click("#rail-team")
            roster = app.query_one(TeamRoster)
            roster.reconcile(())
            await pilot.pause()
            row = roster.query_one(".team-empty")
            button = row.query_one(Button)
            self.assertEqual(button.styles.background.hex, "#14524F")
            self.assertEqual(button.styles.color.hex, "#E8FFFB")
            for target in (row.query_one(Static), button):
                await pilot.hover(target)
                await pilot.pause()
                self.assertTrue(row.has_class("-hovered"))
                self.assertEqual(row.styles.background.a, 0)

    async def test_team_rail_and_roster_keep_fixed_geometry_and_stable_identity_colors(self) -> None:
        from agent.teams.registry import TeamRegistry
        from ui.textual.widgets.team import TEAM_PALETTE, TeamRoster

        app = make_app()
        self.assertTrue({"#D6B35A", "#5BB8B1", "#7CE3DC"}.isdisjoint(TEAM_PALETTE))
        registry = TeamRegistry(max_teammates=11)
        members = [registry.reserve(f"LongTeammateNameForTheRoster{i:02}", "Review") for i in range(11)]
        roster_data = tuple(
            {"id": member.id, "name": member.name, "status": "idle", "pending": "none",
             "unread": 12, "recruitment_index": member.recruitment_index}
            for member in members
        )
        async with app.run_test(size=(124, 58)) as pilot:
            roster = app.query_one(TeamRoster)
            team_button = app.query_one("#rail-team", Button)
            files_button = app.query_one("#rail-files", Button)
            self.assertEqual(team_button.label.plain, "👥")
            self.assertEqual((team_button.region.x, team_button.region.size), (files_button.region.x, files_button.region.size))
            self.assertEqual(team_button.region.y, files_button.region.bottom)
            self.assertEqual(team_button.tooltip, "Team")
            # Open the real sidebar surface and populate it with the registry projection.
            app.sidebar_kind = "team"
            app.history_collapsed = False
            app._sync_sidebar_visibility()
            roster.reconcile(roster_data, owner_id="team")
            app._sync_sidebar_heading()
            await pilot.pause()
            first = roster._rows[members[0].id]
            self.assertEqual(renderable_plain(app.query_one("#team-member-count")), "11 members")
            self.assertEqual({row.region.height for row in roster._rows.values()}, {5})
            self.assertEqual({row.content_region.height for row in roster._rows.values()}, {3})
            self.assertEqual(TEAM_PALETTE[:2], ("#B7A4E8", "#7FBE72"))
            self.assertEqual([roster._rows[m.id].label.content.style for m in members],
                             [*TEAM_PALETTE, TEAM_PALETTE[0]])
            self.assertEqual({(style, color.hex) for style, color in first.styles.border}, {("solid", "#B7A4E8")})
            self.assertEqual((renderable_plain(first.execution), renderable_plain(first.health)),
                             ("Idle", "Ready"))

            sidebar = app.query_one("#session-sidebar")
            for width in (36, 44):
                with self.subTest(sidebar_width=width):
                    app.sidebar_width = width
                    app._sync_sidebar_visibility()
                    first.update_member({**roster_data[0], "status": "waiting_for_teammates"})
                    await pilot.pause()
                    self.assertEqual(sidebar.region.width, width)
                    rows = list(roster._rows.values())
                    self.assertTrue(all(a.region.bottom == b.region.y for a, b in zip(rows, rows[1:])))
                    self.assertEqual([line.region.height for line in first.children], [1, 1, 1])
                    field = first.execution.parent.query_one(".team-member-field")
                    self.assertEqual(field.content_region.width, cell_len("Status"))
                    self.assertEqual(first.execution.region.x - field.region.right, 1)
                    self.assertGreaterEqual(first.execution.content_region.width, cell_len("Waiting for teammates"))
                    self.assertEqual(first.execution.region.right, first.content_region.right)
                    painted = app.screen._compositor.render_strips()[field.region.y]
                    self.assertEqual(painted.crop(field.region.x, field.region.right).text, "Status")
                    self.assertTrue(painted.crop(first.execution.region.x, first.execution.region.right).text
                                    .endswith("Waiting for teammates"))

            sidebar.styles.width = 36
            roster.reconcile((*roster_data[1:], {**roster_data[0], "status": "interrupted", "pending": "incomplete"}),
                             owner_id="team")
            await pilot.pause()
            self.assertIs(roster._rows[members[0].id], first)
            self.assertEqual(first.label.content.style, TEAM_PALETTE[0])
            self.assertEqual((first.label.region.y, first.unread.region.y, first.execution.region.y,
                              first.health.region.y), tuple(first.content_region.y + offset for offset in (0, 0, 1, 2)))
            self.assertEqual(first.unread.region.right, first.content_region.right)
            self.assertEqual(first.execution.region.right, first.content_region.right)
            self.assertEqual(first.health.region.right, first.content_region.right)
            self.assertIn("12 unread", renderable_plain(first.unread))
            self.assertEqual((renderable_plain(first.execution), renderable_plain(first.health)),
                             ("Interrupted", "Recovery pending"))
            roster.focus()
            await pilot.press("down")
            self.assertIs(roster.highlighted_child, first)
            for _ in members[1:]:
                await pilot.press("down")
            self.assertIs(roster.highlighted_child, roster._rows[members[-1].id])
            await wait_until(lambda: roster.scroll_y > 0)

    async def test_roster_selection_preserves_focus_feedback_and_opens_lead_inspector(self) -> None:
        from mira.teams import LEAD
        from mira.teams import TeammateInspection
        from ui.textual.widgets.inspector import Inspector
        from ui.textual.widgets.team import TeamRoster

        directory = self.enterContext(tempfile.TemporaryDirectory())
        app = make_app(workspace=Path(directory))
        async with app.run_test(size=(132, 37)) as pilot:
            session = app.core_session
            roster = app.query_one(TeamRoster)
            workspace = app.query_one(Workspace)
            inspector = app.query_one(Inspector)
            roster.reconcile((
                {"id": LEAD, "name": "Lead", "status": "idle", "pending": "none", "unread": 0},
                {"id": "advocate", "name": "Advocate", "status": "idle", "pending": "none", "unread": 0,
                 "recruitment_index": 0},
            ), owner_id=session.id)
            await pilot.click("#rail-team")
            lead, advocate = (roster._rows[member_id] for member_id in (LEAD, "advocate"))

            def cell_background(x, y):
                strip = app.screen._compositor.render_strips()[y].crop(x, x + 1)
                segment, = strip
                return segment.style.bgcolor

            await pilot.pause()
            panel_cell = roster.region.x, roster.region.bottom - 2
            normal_background = cell_background(*panel_cell)
            view = TeammateInspection(
                main_id=session.id, member_id="advocate", session_id="peer-session", name="Advocate",
                status="idle", run_id=None, turn_id=None, stoppable=False, steerable=False, recovery="none",
                pending=None, transcript={}, stream_event_id=0, drafts=(),
            )

            def open_advocate(member_id):
                self.assertEqual(member_id, "advocate")
                self.assertTrue(roster.has_focus)
                self.assertIs(roster.highlighted_child, advocate)
                self.assertEqual(cell_background(*panel_cell), normal_background)
                self.assertNotEqual(cell_background(advocate.content_region.right - 1, advocate.label.region.y),
                                    cell_background(lead.content_region.right - 1, lead.label.region.y))
                return view

            with patch.object(session, "teammate_inspection", side_effect=open_advocate) as inspect:
                await pilot.click(advocate.label)
                await wait_until(lambda: workspace.active["main"] == "inspector" and inspector.focus_target.has_focus)
                inspector_view = workspace.views["inspector"]
                await pilot.click(lead.label)
                await wait_until(lambda: inspector.team_view.lead and inspector.focus_target.has_focus)
                self.assertEqual(workspace.active["main"], "inspector")
                self.assertIs(inspector.transcript, app.team_ui.lead.transcript)
                self.assertIsNone(inspector.teammate)
                inspector.transcript.system_message("Retained private transcript")
                await pilot.pause()
                private_children = tuple(inspector.transcript.children)
                roster.focus()
                await pilot.press("down", "enter")
                await wait_until(lambda: inspector.teammate is not None and inspector.focus_target.has_focus)
                self.assertIs(workspace.views["inspector"], inspector_view)
                roster.focus()
                await pilot.press("up", "enter")
                await wait_until(lambda: inspector.team_view.lead)
                self.assertEqual(tuple(inspector.transcript.children), private_children)
                self.assertEqual(inspect.call_count, 2)

    async def test_team_ux_keeps_only_the_requested_tooltips_on_workspace_controls(self) -> None:
        from ui.textual.widgets.team import TeamNotice
        from ui.textual.widgets.workspace_controls import ActionTab

        app = make_app()
        async with app.run_test(size=(124, 40)) as pilot:
            workspace = app.query_one(Workspace)
            await workspace.open_btw()
            await workspace.move("btw", "right")
            await pilot.pause()
            for selector in ("#history-collapse", "#main-scroll-left", "#main-scroll-right",
                             "#right-scroll-left", "#right-scroll-right", "#side-divider", "#right-divider",
                             "#btw-resize-handle", "#model-trigger-btw"):
                with self.subTest(selector=selector):
                    self.assertIsNone(app.query_one(selector).tooltip)
            for tab in workspace.query(ActionTab):
                self.assertIsNone(tab.tooltip)
            self.assertIsNone(TeamNotice("owner", "member").tooltip)
            chat = app.query_one("#chat-log", ChatLog)
            chat.begin_turn("resumed", historical=True)
            chat.begin_turn("resumed")
            self.assertIsNone(chat._activity_turn.summary.tooltip)
            chat.finish_turn()
            prompt = app.query_one("#prompt", PromptBox)
            prompt.set_running(True)
            self.assertIsNone(prompt.tooltip)
            self.assertEqual(prompt.placeholder, "Enter to steer · Shift+Enter for newline · Alt+Q to stop")
            for selector, tooltip in (
                ("#new-chat", "New Chat"), ("#rail-chat", "Chat History"), ("#rail-files", "File Explorer"),
                ("#rail-team", "Team"), ("#main-overflow", "All tabs"), ("#right-overflow", "All tabs"),
            ):
                self.assertEqual(app.query_one(selector).tooltip, tooltip)
            self.assertTrue(app.query_one("#model-trigger-main").tooltip.startswith("Select model: "))

    async def test_team_coordination_prefixes_do_not_flash_during_streaming(self) -> None:
        app = make_app()
        async with app.run_test() as pilot:
            session = app.core_session
            emitter = FrontendEmitter(app.application.frontend, session_id=session.id, turn_id="team-turn")
            recorder = SessionRecorder(session.record, session.store, "action", team_coordination=True)
            stream = SessionEventEmitter(emitter, recorder)
            chat = app.query_one(ChatLog)
            stream.text_delta("WAI")
            await pilot.pause()
            self.assertFalse(chat.query(".assistant"))
            stream.text_delta("TING")
            stream.model_stream_finished()
            await pilot.pause()
            self.assertFalse(chat.query(".assistant"))
            self.assertEqual(session.record["events"][-1]["text"], "WAITING")
            stream.text_delta("NO_")
            stream.text_delta("UPDATE")
            await pilot.pause()
            self.assertFalse(chat.query(".assistant"))
            stream.text_delta(" means there are no changes.")
            stream.model_stream_finished()
            stream.text_delta("Current status is ")
            stream.text_delta("WAITING")
            stream.model_stream_finished()
            await pilot.pause()
            self.assertEqual([renderable_plain(bubble) for bubble in chat.query(".assistant")],
                             ["NO_UPDATE means there are no changes.", "Current status is WAITING"])

    async def test_withdraw_all_main_steering_during_tool_approval(self) -> None:
        from langchain_core.messages import ToolMessage

        from tests.test_live_steering_integration import steering_test_app
        from tests.test_steering import GatedModel

        requests = []

        async def capture(messages):
            requests.append(list(messages))

        model = GatedModel(on_request=capture, responses=[
            AIMessage(content="", tool_calls=[{
                "name": "write_file", "args": {"file_path": "/approved.txt", "content": "ok"},
                "id": "write-approval",
            }]),
            AIMessage(content="Approval handled."),
        ])
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            app = steering_test_app(workspace, model)
            async with app.run_test(size=(115, 40)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                panel = app.query_one(PromptPanel)
                chat = app.query_one("#chat-log", ChatLog)
                prompt.value = "Start the work and request approval."
                await pilot.press("enter")
                await wait_until(lambda: panel.active, timeout=8)
                session = app.core_session
                self.assertTrue(prompt.disabled)
                ids = [session.steer(text) for text in ("withdraw first", "withdraw second")]
                await pilot.pause()
                receipts = list(chat.query(".steering"))
                self.assertEqual(len(receipts), 2)
                original = [(renderable_plain(b), b.border_subtitle, b.region.height) for b in receipts]
                children = list(chat.children)
                self.assertTrue(all(timestamp for _, timestamp, _ in original))

                for receipt, message_id in zip(receipts, ids, strict=True):
                    button = receipt.query_one(".steering-cancel", Button)
                    chat.scroll_to_widget(receipt, animate=False, immediate=True)
                    await pilot.pause()
                    self.assertEqual(str(button.label), "\u00d7")
                    self.assertIsNone(button.tooltip)
                    self.assertTrue(button.display)
                    self.assertEqual(button.region.y, receipt.content_region.y)
                    self.assertEqual(button.region.right, receipt.content_region.right)
                    self.assertEqual(button.region.height, 1)
                    self.assertTrue(await pilot.click(button, offset=(1, 0)))
                    self.assertEqual(str(receipt.border_title), "steer \u00b7 cancelled")
                    self.assertFalse(button.display)
                    self.assertFalse(session.cancel_steering(message_id))

                self.assertEqual(list(chat.children), children)
                self.assertEqual([(renderable_plain(b), b.border_subtitle, b.region.height) for b in receipts], original)
                self.assertTrue(app.busy)
                self.assertTrue(panel.active)
                self.assertEqual(len(requests), 1)
                target = workspace / "approved.txt"
                self.assertFalse(target.exists())
                allow = next(button for button in panel.query(Button) if str(button.label).startswith("Allow once"))
                await pilot.click(allow)
                await wait_until(lambda: not app.busy, timeout=8)
                self.assertEqual(target.read_text(encoding="utf-8"), "ok")
                self.assertEqual(len(requests), 2)
                self.assertTrue(any(isinstance(message, ToolMessage) for message in requests[1]))
                self.assertFalse(any(message.id in ids for message in requests[1]))

                await app._load_session(session.id)
                await pilot.pause()
                restored = list(chat.query(".steering"))
                self.assertEqual([str(b.border_title) for b in restored], ["steer \u00b7 cancelled"] * 2)
                self.assertEqual([renderable_plain(b) for b in restored], ["withdraw first", "withdraw second"])
                self.assertFalse(chat.query(".steering-cancel"))

    async def test_steering_rejected_at_completion_keeps_the_chat_draft(self) -> None:
        from deepagents import create_deep_agent
        from langchain_core.messages import HumanMessage

        from agent.execution.context import MiraContext
        from agent.middleware.steering import SteeringMiddleware
        from session.checkpoint import make_checkpointer
        from tests.test_steering import GatedModel

        at_boundary, continue_boundary = asyncio.Event(), asyncio.Event()
        closed, finish = asyncio.Event(), asyncio.Event()
        after_agent = SteeringMiddleware.aafter_agent
        requests = []

        async def observe_request(messages):
            requests.append(messages)

        async def hold_after_completion(middleware, state, runtime):
            if len(requests) == 1:
                at_boundary.set()
                await continue_boundary.wait()
            result = await after_agent(middleware, state, runtime)
            if not (result or {}).get("jump_to"):
                closed.set()
                await finish.wait()
            return result

        model = GatedModel(
            responses=[AIMessage("Provisional reply."), AIMessage("Steered reply.")],
            on_request=observe_request,
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(SteeringMiddleware, "aafter_agent", hold_after_completion):
                graph = create_deep_agent(
                    model=model, context_schema=MiraContext,
                    middleware=[SteeringMiddleware()], checkpointer=make_checkpointer(),
                )
            graph.mira_context_factory = lambda: MiraContext({}, {})
            app = make_app(workspace=Path(directory), agent=graph, plan_agent=graph)
            async with app.run_test(size=(110, 38)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                prompt.value = "Begin"
                await pilot.press("enter")
                try:
                    await asyncio.wait_for(at_boundary.wait(), timeout=8)
                    prompt.value = "Late steering"
                    await pilot.press("enter")
                    chat = app.query_one(ChatLog)
                    receipt = chat.query_one(".steering")
                    self.assertIn("pending", str(receipt.border_title))
                    continue_boundary.set()
                    await asyncio.wait_for(closed.wait(), timeout=8)
                    self.assertTrue(app.busy)
                    self.assertFalse(app.core_session.can_steer())
                    prompt.value = "  Keep this exact draft.  "
                    await pilot.press("enter")
                    self.assertEqual(prompt.value, "  Keep this exact draft.  ")
                finally:
                    continue_boundary.set()
                    finish.set()
                await wait_until(lambda: not app.busy, timeout=8)
                self.assertEqual(prompt.value, "  Keep this exact draft.  ")
                self.assertEqual(len(requests), 2)
                self.assertEqual([m.content for m in requests[-1] if isinstance(m, HumanMessage)],
                                 ["Begin", "Late steering"])
                for replaying in (False, True):
                    if replaying:
                        app._activate_core_session(app.core_session)
                        await pilot.pause()
                    before, after = chat.query(ActivityTurn)
                    receipt = chat.query_one(".steering")
                    self.assertIn("incorporated", str(receipt.border_title))
                    self.assertEqual(list(chat.children)[-3:], [before, receipt, after])
                    self.assertEqual(before.turn_id, after.turn_id)

    async def test_running_prompt_steers_and_keeps_native_keyboard_controls(self) -> None:
        from deepagents import create_deep_agent

        from agent.execution.context import MiraContext
        from agent.middleware.steering import SteeringMiddleware
        from session.checkpoint import make_checkpointer
        from tests.test_steering import GatedModel

        dispatched = asyncio.Event()
        release = asyncio.Event()
        requests = []

        async def gate_first_request(messages):
            requests.append(messages)
            if len(requests) == 1:
                dispatched.set()
                await release.wait()

        model = GatedModel(on_request=gate_first_request, responses=[
            AIMessage(content="Provisional reply."),
            AIMessage(content="Steered reply."),
            AIMessage(content="Next turn reply."),
        ])
        from tracing.middleware_spans import middleware_span_policy

        with middleware_span_policy("hidden"):
            graph = create_deep_agent(
                model=model, subagents=[], context_schema=MiraContext,
                middleware=[SteeringMiddleware()], checkpointer=make_checkpointer(),
            )
        graph.mira_context_factory = lambda: MiraContext({}, {})
        with tempfile.TemporaryDirectory() as directory:
            app = make_app(workspace=Path(directory), agent=graph, plan_agent=graph)
            async with app.run_test(size=(110, 38)) as pilot:
                prompt = app.query_one("#prompt", PromptBox)
                self.assertEqual(prompt.placeholder, "Enter to send \u00b7 Shift+Enter for newline")
                prompt.value = "Start"
                await pilot.press("enter")
                await asyncio.wait_for(dispatched.wait(), timeout=8)
                try:
                    self.assertFalse(prompt.disabled)
                    self.assertTrue(prompt.has_focus)
                    self.assertEqual(prompt.placeholder, "Enter to steer \u00b7 Shift+Enter for newline \u00b7 Alt+Q to stop")

                    prompt.value = "/set"
                    await pilot.pause()
                    self.assertTrue(app.query_one(AutocompleteInput).active)
                    await pilot.press("enter")
                    self.assertEqual(prompt.value, "/settings")
                    await pilot.press("enter")
                    self.assertIsNone(app._settings_panel)
                    self.assertEqual(prompt.value, "/settings")

                    prompt.value = "Keep this draft"
                    await pilot.press("ctrl+g")
                    self.assertEqual(prompt.value, "Keep this draft")
                    await pilot.press("up")
                    self.assertEqual(prompt.value, "Start")
                    await pilot.press("down")
                    self.assertEqual(prompt.value, "Keep this draft")
                    prompt.value = "Steer this"
                    await pilot.press("shift+enter", "d", "e", "t", "a", "i", "l", "enter")
                    await pilot.pause()

                    chat = app.query_one(ChatLog)
                    steer = chat.query_one(".steering", Static)
                    self.assertIn("pending", str(steer.border_title))
                    self.assertIn("Steer this\ndetail", renderable_plain(steer))
                    previous = chat.query_one(ActivityTurn)
                    self.assertEqual(previous.state, "running")
                    prompt.value = "Second instruction"
                    await pilot.press("enter")
                    await pilot.pause()
                    bubbles = list(chat.query(".steering"))
                    self.assertIs(bubbles[0], steer)
                    self.assertEqual(len(bubbles), 2)
                    self.assertEqual(len(requests), 1)
                finally:
                    release.set()

                await wait_until(lambda: not app.busy, timeout=8)
                await pilot.pause()
                self.assertEqual(list(chat.query(".steering")), bubbles)
                self.assertTrue(all("incorporated" in str(widget.border_title) for widget in bubbles))
                self.assertEqual(prompt.placeholder, "Enter to send \u00b7 Shift+Enter for newline")
                self.assertEqual([(turn.turn_id, turn.state) for turn in chat.query(ActivityTurn)],
                                 [(previous.turn_id, "completed"), (previous.turn_id, "completed")])
                self.assertLess(list(chat.children).index(previous), list(chat.children).index(steer))
                self.assertEqual(
                    [(event["type"], event["text"]) for event in app.core_session.record["events"]
                     if event["type"] in {"user", "assistant", "steering"}],
                    [("user", "Start"), ("steering", "Steer this\ndetail"),
                     ("steering", "Second instruction"),
                     ("assistant", "Provisional reply."), ("assistant", "Steered reply.")],
                )
                self.assertEqual(len(requests), 2)
                app._activate_core_session(app.core_session)
                await pilot.pause()
                self.assertEqual(len(chat.query(ActivityTurn)), 2)
                self.assertIn("incorporated", str(list(chat.query(".steering"))[0].border_title))

    async def test_steering_receipt_preserves_the_stream_already_in_progress(self) -> None:
        from deepagents import create_deep_agent
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        from agent.execution.context import MiraContext
        from agent.middleware.steering import SteeringMiddleware
        from session.checkpoint import make_checkpointer
        from tests.test_steering import GatedModel
        from tracing.middleware_spans import middleware_span_policy

        release = asyncio.Event()
        requests = []

        class StreamingModel(GatedModel):
            async def _astream(self, messages, *args, **kwargs):
                requests.append(messages)
                if len(requests) == 1:
                    yield ChatGenerationChunk(message=AIMessageChunk(content="First segment"))
                    await release.wait()
                    yield ChatGenerationChunk(message=AIMessageChunk(content=" still streaming"))
                else:
                    yield ChatGenerationChunk(message=AIMessageChunk(content="Second segment"))

        with middleware_span_policy("hidden"):
            graph = create_deep_agent(
                model=StreamingModel(responses=[]), subagents=[], context_schema=MiraContext,
                middleware=[SteeringMiddleware()], checkpointer=make_checkpointer(),
            )
        graph.mira_context_factory = lambda: MiraContext({}, {})
        with tempfile.TemporaryDirectory() as directory:
            app = make_app(workspace=Path(directory), agent=graph, plan_agent=graph)
            async with app.run_test(size=(110, 38)) as pilot:
                chat = app.query_one("#chat-log", ChatLog)
                prompt = app.query_one("#prompt", PromptBox)
                prompt.value = "Start"
                await pilot.press("enter")
                try:
                    await wait_until(lambda: chat._assistant_block is not None, timeout=8)
                    before = chat.query_one(ActivityTurn)
                    old_response = chat._assistant_block
                    self.assertEqual(old_response.text, "First segment")
                    prompt.value = "Steer now"
                    await pilot.press("enter")
                    receipt = chat.query_one(".steering")
                    self.assertIn("pending", str(receipt.border_title))
                    self.assertEqual(before.state, "running")
                    self.assertIs(chat._assistant_block, old_response)
                finally:
                    release.set()

                await wait_until(lambda: not app.busy, timeout=8)
                await pilot.pause()
                segments = list(chat.query(ActivityTurn))
                self.assertEqual(len(segments), 2, "Steering should split even a live token stream")
                prior, after = segments
                self.assertIs(prior, before)
                self.assertEqual(old_response.text, "First segment still streaming")
                self.assertEqual(after.final.text, "Second segment")
                self.assertEqual(before.turn_id, after.turn_id)
                self.assertIs(chat.query_one(".steering"), receipt)
                self.assertIn("incorporated", str(receipt.border_title))
                self.assertEqual(list(chat.children)[-3:], [before, receipt, after])
                self.assertEqual(len(requests), 2)
                self.assertIn("Steer now", [message.content for message in requests[1]])

    async def test_inspector_steers_same_name_workers_and_preserves_structured_results(self) -> None:
        from deepagents import create_deep_agent
        from langchain_core.messages import HumanMessage, ToolMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_core.tools import tool
        from pydantic import BaseModel

        from agent.execution.context import MiraContext
        from agent.execution.steering import STEERING_NOTICE
        from agent.middleware.steering import SteeringMiddleware
        from session.checkpoint import make_checkpointer
        from tests.test_steering import GatedModel

        started, release = asyncio.Event(), asyncio.Event()
        running = set()
        child_requests, main_requests = {}, []

        class WorkerAnswer(BaseModel):
            label: str

        @tool
        async def lookup(label: str) -> str:
            """Wait at a real native tool boundary."""
            running.add(label)
            if len(running) == 2:
                started.set()
            await release.wait()
            return label

        class WorkerModel(GatedModel):
            async def _agenerate(self, messages, *args, **kwargs):
                task = next(message.content for message in messages if isinstance(message, HumanMessage))
                label = "A" if task == "Work on A" else "B"
                if any(isinstance(message, ToolMessage) for message in messages):
                    child_requests[label] = messages
                    name = "WorkerAnswer"
                else:
                    name = "lookup"
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="", tool_calls=[{"name": name, "args": {"label": label}, "id": f"{label}-{name}"}],
                ))])

        async def capture_main(messages):
            main_requests.append(messages)

        from tracing.middleware_spans import middleware_span_policy

        with middleware_span_policy("hidden"):
            graph = create_deep_agent(
                model=GatedModel(on_request=capture_main, responses=[
                    AIMessage(content="", tool_calls=[
                        {"name": "task", "args": {"description": f"Work on {label}", "subagent_type": "worker"}, "id": label}
                        for label in ("A", "B")
                    ]),
                    AIMessage(content="Workers complete."),
                ]),
                subagents=[{
                    "name": "worker", "description": "Lookup worker", "tools": [lookup],
                    "model": WorkerModel(responses=[]), "middleware": [SteeringMiddleware()],
                    "response_format": WorkerAnswer,
                }],
                middleware=[SteeringMiddleware()], context_schema=MiraContext, checkpointer=make_checkpointer(),
            )
        graph.mira_context_factory = lambda: MiraContext({}, {})

        with tempfile.TemporaryDirectory() as directory:
            app = make_app(workspace=Path(directory), agent=graph, plan_agent=graph)
            async with app.run_test(size=(110, 38)) as pilot:
                main = app.query_one("#prompt", PromptBox)
                main.value = "Delegate to both workers"
                await pilot.press("enter")
                try:
                    await asyncio.wait_for(started.wait(), timeout=8)
                    session = app.core_session
                    await wait_until(lambda: sum(
                        session.can_steer(item.id) for item in session._inspections._items.values()
                    ) == 2, timeout=8)
                    targets = {item.events[0].text: item for item in session._inspections._items.values()}
                    self.assertNotEqual(targets["Work on A"].namespace, targets["Work on B"].namespace)
                    inspector = app.query_one(Inspector)
                    self.assertTrue(inspector.open(targets["Work on A"].id))
                    await app.query_one(Workspace).open_inspector()
                    control = inspector.query_one("#inspector-steer", PromptBox)
                    inspector.query_one(ChatLog).focus()
                    await pilot.pause()
                    self.assertFalse(control.has_focus)
                    purple_border = [("heavy", Color.parse("#b7a4e8"))] * 4
                    self.assertEqual(list(control.styles.border), purple_border)
                    self.assertEqual(control.styles.padding, main.styles.padding)
                    self.assertEqual(control.placeholder, "Enter to steer \u00b7 Shift+Enter for newline")
                    control.focus()
                    await pilot.pause()
                    self.assertTrue(control.has_focus)
                    self.assertEqual(list(control.styles.border), purple_border)
                    self.assertEqual(control.region.height, 4)
                    control.value = "  A instruction one  "
                    await pilot.press("enter")
                    control.value = "A instruction two"
                    await pilot.press("enter")
                    log = inspector.query_one(ChatLog)
                    bubbles = list(log.query(".steering"))
                    self.assertEqual(len(bubbles), 2)
                    self.assertTrue(all("pending" in str(widget.border_title) for widget in bubbles))
                    control.value = "Unsent A draft"
                    stale = PromptBox.Submitted(control, "Stale A key event", running=True)
                    self.assertTrue(inspector.open(targets["Work on B"].id))
                    self.assertEqual(control.value, "")
                    inspector.submit_steering(stale)
                    control.focus()
                    control.value = "B instruction"
                    await pilot.press("shift+enter", "x", "enter")
                    await pilot.pause()
                    b_bubble = log.query_one(".steering", Static)
                    self.assertIn("pending", str(b_bubble.border_title))
                    self.assertIsNotNone(session.steer("Direct parent steering."))
                finally:
                    release.set()

                await wait_until(lambda: not app.busy, timeout=12)
                await pilot.pause()
                self.assertFalse(control.display)
                self.assertIs(log.query_one(".steering"), b_bubble)
                self.assertIn("incorporated", str(b_bubble.border_title))
                self.assertEqual(len(main_requests), 2)
                notices = [message for message in main_requests[1] if STEERING_NOTICE in message.additional_kwargs]
                self.assertEqual(len(notices), 2)
                by_scope = {message.additional_kwargs[STEERING_NOTICE]["namespace"]: message for message in notices}
                self.assertEqual(set(by_scope), {item.namespace for item in targets.values()})
                for message in notices:
                    self.assertTrue(message.content.startswith('The user steered subagent "worker" ('))
                    self.assertIn("applies only to that subagent execution.", message.content)
                self.assertIn(
                    "Steering instructions:\n  A instruction one  \n\nA instruction two\n\n",
                    by_scope[targets["Work on A"].namespace].content,
                )
                self.assertIn("Steering instruction:\nB instruction\nx\n\n",
                              by_scope[targets["Work on B"].namespace].content)
                results = [message for message in main_requests[1] if isinstance(message, ToolMessage)]
                self.assertEqual({message.tool_call_id: message.content for message in results},
                                 {"A": '{"label":"A"}', "B": '{"label":"B"}'})
                self.assertTrue(all(message.artifact["checkpoint_ns"] for message in results))
                self.assertLess(max(main_requests[1].index(message) for message in results),
                                min(main_requests[1].index(message) for message in notices))
                self.assertTrue(any(message.content == "Direct parent steering." for message in main_requests[1]))
                for label, messages in child_requests.items():
                    other = "B" if label == "A" else "A"
                    self.assertFalse(any(f"{other} instruction" in str(message.content) for message in messages))
                main_log = app.query_one("#chat-log", ChatLog)
                bubbles = [widget for widget in main_log.children if widget.border_title == "info · subagent steering"]
                self.assertEqual([renderable_plain(widget) for widget in bubbles], [message.content for message in notices])
                before, after = list(main_log.query(ActivityTurn))
                receipt = main_log.query_one(".steering")
                self.assertEqual(list(main_log.children)[-5:], [before, receipt, *bubbles, after])
                self.assertEqual(before.turn_id, after.turn_id)
                child_before, child_after = list(log.query(ActivityTurn))
                self.assertEqual(list(log.children)[-3:], [child_before, b_bubble, child_after])
                boundary, = [event for event in session.record["events"] if event["type"] == "steering_boundary"]
                self.assertEqual(boundary["message_ids"][1:], [message.id for message in notices])
                session._inspections.start("rubric", "Verifier", inspection_type="rubric")
                self.assertTrue(inspector.open("rubric"))
                self.assertFalse(control.display)

    async def test_legacy_steering_and_generic_system_notifications_use_info_styling(self) -> None:
        from agent.execution.steering import STEERING_NOTICE
        from session.context import append_event

        legacy_text = (
            "System notification \u2014 Subagent steering\n\n"
            'The user directly steered subagent "worker" (abc123) during its execution.\n\n'
            "Original user steering instruction(s):\n\n  Keep this exact.  "
        )
        notice_id = "mira-steer-notice-abc123"
        metadata = {STEERING_NOTICE: {"namespace": "tools:child", "name": "worker"}}
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / "sessions")
            record = store.new(session_id="legacy-notice", workspace=workspace)
            for event in (
                {"type": "user", "text": "Delegate."},
                {"type": "reasoning", "text": "Before delegation"},
                {"type": "steering_notice", "text": legacy_text, "message_id": notice_id,
                 "status": "incorporated", "metadata": metadata},
                {"type": "steering_boundary", "message_ids": [notice_id]},
                {"type": "assistant", "text": "After delegation."},
            ):
                append_event(record, {**event, "turn_id": "legacy-turn", "mode": "action"})
            store.save(record)
            restored = store.load(record["id"], resume=False, workspace=workspace)
            app = make_app(workspace=workspace, session=restored, store=store)

            async with app.run_test(size=(110, 38)) as pilot:
                chat = app.query_one("#chat-log", ChatLog)
                before, after = list(chat.query(ActivityTurn))
                notice, = [widget for widget in chat.children
                           if widget.border_title == "info \u00b7 subagent steering"]
                self.assertEqual(list(chat.children)[-3:], [before, notice, after])
                self.assertEqual(renderable_plain(notice), legacy_text)

                session = app.core_session
                emitter = FrontendEmitter(app.application.frontend, session_id=session.id)
                with patch.object(app.application.frontend, "emit", wraps=app.application.frontend.emit) as emit:
                    emitter.system_message("Generic system notice.")
                self.assertEqual(emit.call_args.args[0].kind, "system")
                generic = chat.children[-1]
                self.assertEqual(generic.border_title, "info")
                self.assertEqual(renderable_plain(generic), "Generic system notice.")

                inspections = session._inspections
                inspection_id = "parent-inspection"
                inspections.start(inspection_id, "Parent worker", "Delegate.")
                inspector = app.query_one(Inspector)
                self.assertTrue(inspector.open(inspection_id))
                await app.query_one(Workspace).open_inspector()
                inspections.append(inspection_id, InspectionEvent("reasoning", text="Before delegation"))
                inspections.append(inspection_id, InspectionEvent(
                    "steering_notice", text=legacy_text, message_id=notice_id,
                    steering_status="incorporated", metadata=metadata,
                ))
                inspections.append(inspection_id, InspectionEvent("steering_boundary", message_ids=(notice_id,)))
                inspections.append(inspection_id, InspectionEvent("assistant", text="After delegation."))
                await pilot.pause()

                log = inspector.query_one(ChatLog)
                before, after = list(log.query(ActivityTurn))
                nested_notice, = [widget for widget in log.children
                                  if widget.border_title == "info \u00b7 subagent steering"]
                self.assertEqual(list(log.children)[-3:], [before, nested_notice, after])
                self.assertEqual(renderable_plain(nested_notice), legacy_text)
                for bubble in (notice, generic, nested_notice):
                    self.assertTrue(bubble.has_class("info"))
                    self.assertEqual(bubble.styles.border_top, ("solid", Color.parse("#6cb6ff")))

            persisted_notice, = [event for event in store.load(
                record["id"], resume=False, workspace=workspace,
            )["events"] if event["type"] == "steering_notice"]
            self.assertEqual(persisted_notice["text"], legacy_text)
            self.assertEqual(persisted_notice["message_id"], notice_id)
            self.assertEqual(persisted_notice["metadata"], metadata)

    async def test_activity_collapse_resets_previews_in_chat_and_inspector(self) -> None:
        from mira.api import LiveInspection
        from ui.textual.widgets.transcript_preview import TranscriptPreview

        content = "FIRST\n" + "\n".join(f"Reference line {index}" for index in range(40)) + "\nLAST"
        app = make_app()
        async with app.run_test(size=(110, 44)) as pilot:
            chat = app.query_one(ChatLog)
            chat.begin_turn("preview-reset")
            chat.reasoning_delta(content)
            chat.tool_call("read_file", {}, call_id="read")
            chat.tool_result("read_file", content, call_id="read")
            chat.finish_turn()

            inspection = LiveInspection(id="preview-reset", title="Preview reset", status="DONE", events=[
                InspectionEvent("user", text="Read the reference"),
                InspectionEvent("reasoning", text=content),
                InspectionEvent("tool_call", name="read_file", call_id="read", args={}),
                InspectionEvent("tool_result", name="read_file", call_id="read", text=content),
            ])
            inspector = app.query_one(Inspector)
            inspector._inspection = lambda _: inspection
            self.assertTrue(inspector.open(inspection.id))
            await pilot.pause()

            for viewport in (chat, inspector.query_one(ChatLog)):
                with self.subTest(viewport=viewport.id):
                    if viewport is not chat:
                        await app._open_inspector_tab(inspector)
                    turn = viewport.query_one(ActivityTurn)
                    turn.summary.action_toggle()
                    await pilot.pause()
                    for detail in turn.query(ActivityDetail):
                        with self.subTest(category=detail.category):
                            source = detail.source
                            self.assertFalse(source.is_attached)
                            viewport.scroll_to_widget(detail._title, animate=False, immediate=True)
                            await pilot.pause()
                            self.assertTrue(await pilot.click(detail._title))
                            await pilot.pause()
                            preview = source if isinstance(source, TranscriptPreview) else source.output
                            await wait_until(lambda: isinstance(preview.body.content, Text))
                            bounded = preview.body.content.copy()
                            complete = preview.content.copy()
                            widgets = tuple(detail.walk_children())
                            options = (preview.tail, preview.limit)
                            self.assertLess(len(bounded.plain), len(complete.plain))

                            viewport.scroll_to_widget(preview.more, animate=False, immediate=True)
                            await pilot.pause()
                            self.assertTrue(await pilot.click(preview.more))
                            await pilot.pause()
                            self.assertTrue(preview.expanded)
                            self.assertEqual(str(preview.more.label), "Show less")
                            self.assertEqual(preview.body.content, complete)

                            viewport.scroll_to_widget(detail._title, animate=False, immediate=True)
                            await pilot.pause()
                            projection = preview._projection
                            with (
                                patch.object(preview.body, "update", wraps=preview.body.update) as update,
                                patch.object(detail, "reveal_title") as reveal_title,
                            ):
                                self.assertTrue(await pilot.click(detail._title))
                                await pilot.pause()
                                self.assertTrue(detail.collapsed)
                                self.assertFalse(preview.expanded)
                                self.assertIs(preview._projection, projection)
                                update.assert_not_called()
                                reveal_title.assert_not_called()

                            self.assertTrue(await pilot.click(detail._title))
                            await pilot.pause()
                            self.assertFalse(detail.collapsed)
                            self.assertFalse(preview.expanded)
                            self.assertEqual(str(preview.more.label), f"Show full {preview.label}")
                            self.assertEqual(preview.body.content, bounded)
                            self.assertEqual(preview.content, complete)
                            self.assertEqual(preview.content.plain, content)
                            self.assertEqual((preview.tail, preview.limit), options)
                            self.assertIs(detail.source, source)
                            self.assertTrue(source.is_attached)
                            self.assertEqual(tuple(detail.walk_children()), widgets)

    async def test_live_preview_toggles_follow_selected_activity_in_chat_and_inspector(self) -> None:
        from mira.api import LiveInspection

        app = make_app()
        async with app.run_test(size=(100, 28)) as pilot:
            chat = app.query_one(ChatLog)
            inspection = LiveInspection(id="live-toggle", title="Live preview", status="RUNNING", events=[
                InspectionEvent("user", text="Inspect streaming activity"),
            ])
            inspector = app.query_one(Inspector)
            inspector._inspection = lambda _: inspection
            self.assertTrue(inspector.open(inspection.id))
            await pilot.pause()

            for log in (chat, inspector.query_one(ChatLog)):
                with self.subTest(viewport=log.id):
                    if log is not chat:
                        await app._open_inspector_tab(inspector)
                    log.begin_turn("live-toggle")
                    log.reasoning_delta("Streaming thought\n" * 40)
                    # The selected activity must stay above the conversation tail.
                    await log.mount(Static("Later entries\n" * 80))
                    await pilot.pause()
                    detail = log.query_one(ActivityDetail)
                    detail.collapsed = False
                    preview = detail.source
                    # The button mounts while the body is still a one-line placeholder.
                    await wait_until(lambda: preview.body.size.height == 10 and preview.more.region.height > 0)
                    for expanded in (True, False):
                        with self.subTest(expanded=expanded):
                            log.pause_activity()
                            log.scroll_to_widget(preview.more, animate=False, immediate=True)
                            await pilot.pause()
                            self.assertTrue(await pilot.click(preview.more))
                            await pilot.pause()
                            self.assertEqual(preview.expanded, expanded)
                            self.assertTrue(log.follow_tail)
                            self.assertIs(log._activity_scroll_target, detail)
                            window = log.scrollable_content_region
                            self.assertLessEqual(preview.region.bottom, window.bottom)
                            self.assertGreater(preview.region.bottom, window.y)
                            self.assertLess(log.scroll_y, log.max_scroll_y)

                            before = log.scroll_y
                            marker = f"LATEST_{expanded}"
                            log.reasoning_delta("\nMore streaming\n" * 5 + marker)
                            await wait_until(lambda: preview.region.bottom <= log.scrollable_content_region.bottom
                                             and (not expanded or log.scroll_y > before))
                            await pilot.pause()
                            self.assertTrue(log.follow_tail)
                            self.assertIn(marker, preview.body.content.plain)
                            self.assertLessEqual(preview.region.bottom, log.scrollable_content_region.bottom)
                            self.assertLess(log.scroll_y, log.max_scroll_y)
                            if expanded:
                                self.assertGreater(log.scroll_y, before)

                            log.focus()
                            await pilot.pause()
                            self.assertIs(app.focused, log)
                            await pilot.press("up")
                            self.assertFalse(log.follow_tail)
                            await pilot.pause()
                            paused = log.scroll_y
                            log.reasoning_delta("\nWhile reading earlier content")
                            await pilot.pause()
                            self.assertFalse(log.follow_tail)
                            self.assertIsNone(log._activity_scroll_target)
                            self.assertEqual(log.scroll_y, paused)

                    log.finish_stream_phase()
                    for expanded in (True, False):
                        with self.subTest(completed=True, expanded=expanded):
                            log.scroll_to_widget(preview.more, animate=False, immediate=True)
                            await pilot.pause()
                            self.assertTrue(await pilot.click(preview.more))
                            await pilot.pause()
                            self.assertEqual(preview.expanded, expanded)
                            self.assertFalse(log.follow_tail)
                            self.assertIsNone(log._activity_scroll_target)
                            if not expanded:
                                self.assertTrue(log.scrollable_content_region.contains_region(detail._title.region))

    async def test_expanding_token_stream_at_tail_reveals_latest_wrapped_token(self) -> None:
        from mira.api import LiveInspection

        for inspected in (False, True):
            with self.subTest(inspector=inspected):
                app = make_app()
                async with app.run_test(size=(100, 44)) as pilot:
                    log = app.query_one(ChatLog)
                    if inspected:
                        inspection = LiveInspection(id="tokens", title="Streaming tokens", status="RUNNING", events=[
                            InspectionEvent("user", text="Follow the reasoning"),
                        ])
                        inspector = app.query_one(Inspector)
                        inspector._inspection = lambda _: inspection
                        inspector.open(inspection.id)
                        log = inspector.query_one(ChatLog)
                        await app._open_inspector_tab(inspector)
                    log.begin_turn("tokens")
                    for index in range(12):
                        log.system_message(f"Earlier conversation entry {index}")
                    log.reasoning_delta("Considering ")
                    await pilot.pause()
                    detail = log.query_one(ActivityDetail)
                    detail.collapsed = False
                    await pilot.pause()
                    preview = detail.source
                    for token in ("naturally wrapped incremental thinking tokens " * 90).split(" "):
                        log.reasoning_delta(token + " ")
                        await asyncio.sleep(0.005)
                    await pilot.pause()
                    self.assertFalse(preview.expanded)

                    for toggle, expanded in enumerate((True, False, True)):
                        with self.subTest(expanded=expanded):
                            async def stream_until_toggled():
                                index = 0
                                latest = preview.content.plain.split()[-1]
                                while preview.expanded != expanded:
                                    latest = f"LATEST{toggle}TOKEN{index}"
                                    log.reasoning_delta(latest + " ")
                                    index += 1
                                    await asyncio.sleep(0.005)
                                return latest

                            if expanded:
                                streaming = asyncio.create_task(stream_until_toggled())
                                try:
                                    self.assertTrue(await pilot.click(preview.more))
                                    latest = await streaming
                                finally:
                                    streaming.cancel()
                                    await asyncio.gather(streaming, return_exceptions=True)
                            else:
                                latest = preview.content.plain.split()[-1]
                                self.assertTrue(await pilot.click(preview.more))
                            await pilot.pause()
                            # Token delivery stops at the toggle, before its new layout.
                            window = log.scrollable_content_region
                            visible = "\n".join(strip.crop(window.x, window.right).text
                                                for strip in app.screen._compositor.render_strips()[window.y:window.bottom])
                            self.assertIn(latest, visible,
                                          (log.scroll_y, log.max_scroll_y, log.follow_tail,
                                           log._activity_scroll_target, preview.body.region))
                            self.assertEqual(preview.expanded, expanded)
                            self.assertTrue(log.follow_tail)
                            self.assertIs(log._activity_scroll_target, detail)

                    log.focus()
                    await pilot.pause()
                    await pilot.press("up")
                    self.assertFalse(log.follow_tail)
                    await pilot.pause()
                    paused = log.scroll_y
                    log.reasoning_delta(" more naturally wrapped tokens" * 15)
                    await pilot.pause()
                    self.assertFalse(log.follow_tail)
                    self.assertIsNone(log._activity_scroll_target)
                    self.assertEqual(log.scroll_y, paused)

    async def test_immediately_cancelled_waiting_workers_do_not_leak_coroutines(self) -> None:
        import gc
        import warnings

        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always", RuntimeWarning)
                for _ in range(20):
                    app.waiting_started()
                    app.waiting_finished()
                await pilot.pause()
                gc.collect()
            app.busy = False
            self.assertEqual(sum("_show_waiting_after_delay" in str(item.message) for item in observed), 0)
            self.assertIsNone(app.query_one(ChatLog)._waiting_block)

    async def test_public_activity_keeps_the_original_working_bubble_transient(self) -> None:
        from mira.api import RuntimeEvent, ToolEvent

        app = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            frontend = app.application.frontend
            frontend.emit(RuntimeEvent(kind="session", state="turn_started", session_id=app.core_session.id, turn_id="outer"))
            chat = app.query_one(ChatLog)
            chat.show_waiting()
            await pilot.pause()
            waiting = chat._waiting_block
            self.assertIs(waiting.parent, chat)
            self.assertFalse(list(chat.query(ActivityTurn)))
            self.assertIn("working", waiting.content.plain)
            frontend.emit(ToolEvent(phase="start", name="read_file", arguments={}, tool_call_id="read", turn_id="outer"))
            await pilot.pause()
            turn = chat.query_one(ActivityTurn)
            self.assertIsNone(chat._waiting_block)
            chat.show_waiting()
            await pilot.pause()
            self.assertIs(chat._waiting_block.parent, chat)
            self.assertEqual(len(turn.items), 1)
            original = chat._waiting_block.content.plain
            chat.tick_waiting()
            self.assertNotEqual(chat._waiting_block.content.plain, original)
            app.finish_turn(cancelled=True)
            self.assertIsNone(chat._waiting_block)
            self.assertEqual(turn.state, "cancelled")

    async def test_inspection_query_failures_preserve_the_chat_and_report_unavailability(self) -> None:
        from ui.textual.widgets.subagent_panel import SubagentSelected
        from ui.textual.widgets.rubric_bubble import RubricInspectionSelected
        from ui.textual.widgets.workflow_bubble import WorkflowAgentSelected

        app = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            with patch.object(app.core_session, "inspection", side_effect=OSError("history read failed")):
                app.open_subagent_inspector(SubagentSelected(run_id="saved-run"))
                app.open_rubric_inspector(RubricInspectionSelected("rubric-id"))
                app.open_workflow_agent(WorkflowAgentSelected("workflow-id"))
            await pilot.pause()
            rendered = "\n".join(renderable_plain(widget) for widget in app.query_one(ChatLog).children)
            self.assertIn("subagent history unavailable: history read failed", rendered)
            self.assertIn("Rubric history unavailable: history read failed", rendered)
            self.assertIn("Workflow history unavailable: history read failed", rendered)
            self.assertEqual(app.query_one(Workspace).active["main"], "chat")

    async def test_production_ui_operates_with_only_public_handles(self) -> None:
        """A behavioral guard rejects native/private access beyond import checks."""
        app = make_app()
        application, session = app.application, app.core_session

        def public_handle(target, names):
            class Handle:
                def __getattr__(self, name):
                    if name not in names:
                        raise AssertionError(f"Unsupported frontend access: {name}")
                    return getattr(target, name)
            return Handle()

        app.prebuilt = {
            "application": public_handle(application, {
                "configuration", "runtime", "mcp", "prompt_history", "list_files",
                "list_sessions", "settings", "commands", "shutdown", "record_prompt",
                "prepare_input", "apply_settings", "reload", "report_error", "tracing_preview",
            }),
            "core_session": public_handle(session, {
                "id", "snapshot", "inspection", "inspections", "prompt", "run_workflow", "cancel",
            }),
        }
        async def execute(**kwargs):
            application.frontend.emit(MessageEvent(phase="content", text="public handle response",
                session_id=session.id, turn_id=kwargs["turn_id"]))

        with patch("core.application.session.run_user_turn", AsyncMock(side_effect=execute)):
            async with app.run_test(size=(110, 35)) as pilot:
                for command in ("/help", "/runtime", "/tools", "/skills", "/subagents", "/memories", "/workflows", "/prompts"):
                    await app.submit_prompt(PromptBox.Submitted(app.query_one(PromptBox), command))
                await app._run_turn("hello")
                await app._run_workflow_demo()
                await pilot.pause()
                self.assertIn("public handle response", "\n".join(renderable_plain(child) for child in app.query_one(ChatLog).children))
                await reveal_workflow_details(app, pilot)
                self.assertEqual(len(app.query(WorkflowTreeBubble)), 1)

    async def test_typed_inspection_updates_and_queries_follow_the_selected_session(self) -> None:
        app = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            first = app.core_session
            first._inspections.start("shared-key", "first child", "first task")
            inspector = app.query_one(Inspector)
            self.assertTrue(inspector.open("shared-key"))
            self.assertFalse(hasattr(app, "live_inspections"))
            self.assertFalse(hasattr(inspector, "store"))
            record = deepcopy(first.record)
            record["id"] = "second-inspection-session"
            second = MiraSession(app.application, record)
            # The real Core -> TextualFrontend path must ignore another session
            # even when its local inspection key is identical.
            second._inspections.start("shared-key", "second child", "second task")
            second._inspections.append_delta("shared-key", "assistant", "other session")
            first._inspections.append_delta("shared-key", "assistant", "selected session")
            await pilot.pause()
            rendered = "\n".join(renderable_plain(widget) for widget in inspector.query_one(ChatLog).children)
            self.assertIn("selected session", rendered)
            self.assertNotIn("other session", rendered)
            app._activate_core_session(second)
            self.assertEqual(inspector.inspection_id, "")
            self.assertTrue(inspector.open("shared-key"))
            first._inspections.append_delta("shared-key", "assistant", "late first update")
            await pilot.pause()
            rendered = "\n".join(renderable_plain(widget) for widget in inspector.query_one(ChatLog).children)
            self.assertIn("other session", rendered)
            self.assertNotIn("late first update", rendered)

    """Smoke tests for the Textual app shell."""

    async def test_production_adapter_preserves_identity_errors_and_stopped_timing(self) -> None:
        from mira.api import MessageEvent, RuntimeEvent, ToolEvent

        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            frontend = app.application.frontend
            self.assertIsInstance(frontend, TextualFrontend)
            user = MessageEvent(
                phase="user", text="inspect", session_id=app.core_session.id, turn_id="outer",
                attachments=({"kind": "mcp_resource", "uri": "resource://test"},),
            )
            frontend.emit(user)
            await pilot.pause()
            user_widget = next(child for child in app.query_one(ChatLog).children if child.has_class("user"))
            self.assertIs(user_widget.frontend_event, user)
            emitter = FrontendEmitter(frontend, session_id=app.core_session.id, turn_id="outer")
            app.busy = True
            emitter.session_state("turn_started")
            self.assertEqual(app.status_state, "running")
            bridge = SessionEventEmitter(
                emitter, SessionRecorder(app.core_session.record, app.application.store, "action", turn_id="outer"),
                clock=iter([10.0, 12.5]).__next__,
            )
            bridge.text_delta("hello", message_id="native-message", namespace=("root",), metadata={"provider": "test"})
            chat = app.query_one(ChatLog)
            message = chat._assistant_block.frontend_event
            self.assertIsInstance(message, MessageEvent)
            self.assertEqual(message.message_id, "native-message")
            self.assertEqual(message.namespace, ("root",))
            self.assertGreater(message.event_id, 0)
            bridge.tool_call("read_file", {"file_path": "x"}, call_id="call")
            block = chat._tool_blocks["id:call"]
            self.assertEqual(block["origin_event_id"], app.core_session.record["events"][-1]["id"])
            bridge.stop_active_tools("interrupted")
            self.assertEqual(block["duration_ms"], 2500)
            self.assertEqual(block["terminal_status"], "interrupted")
            frontend.emit(ToolEvent(phase="error", name="read_file", tool_call_id="call", result="failure", duration_ms=3000))
            self.assertTrue(block["is_error"])
            self.assertEqual(block["result"], "failure")
            self.assertIsInstance(block["widget"].frontend_event, ToolEvent)
            frontend.emit(RuntimeEvent(kind="session", state="cancelling", session_id=app.core_session.id))
            self.assertEqual(app.status_state, "cancelling")
            emitter.session_state("ready")
            self.assertEqual(app.status_state, "ready")
            app.busy = False

    async def test_normal_startup_explicitly_selects_textual_frontend(self) -> None:
        fixture = make_app()
        application = fixture.application
        application.open_session = AsyncMock(return_value=fixture.core_session)
        app = MiraApp(workspace=Path("."))
        with patch("ui.textual.app.MiraApplication.start", AsyncMock(return_value=application)) as start:
            async with app.run_test(size=(100, 30)) as pilot:
                await wait_until(lambda: app.ready)
                frontend = start.await_args.kwargs["frontend"]
                self.assertIsInstance(frontend, TextualFrontend)
                self.assertIs(frontend.renderer, app)


    async def test_typed_recovery_reuses_the_original_tool_widget_and_restarts_its_clock(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            emitter = FrontendEmitter(app.application.frontend, session_id=app.core_session.id, turn_id="outer")
            first = SessionEventEmitter(emitter, SessionRecorder(app.core_session.record, app.application.store, "action", turn_id="outer"))
            first.tool_call("read_file", {"file_path": "x"}, call_id="call")
            first.stop_active_tools("interrupted")
            chat = app.query_one(ChatLog)
            widget = chat._tool_blocks["id:call"]["widget"]
            resumed = SessionEventEmitter(emitter, SessionRecorder(app.core_session.record, app.application.store, "action", turn_id="outer", recovering=True))
            resumed.recovered_tool_call("read_file", {"file_path": "x"}, call_id="call")
            block = chat._tool_blocks["id:call"]
            self.assertIs(block["widget"], widget)
            self.assertIsNone(block["duration_ms"])
            self.assertFalse(block["terminal"])
            self.assertEqual(len([e for e in app.core_session.record["events"] if e["type"] == "tool_call"]), 1)
            app.busy = False

    async def test_mcp_skills_inventory_has_native_disclosure_and_no_initial_focus(self) -> None:
        from agent.mcp.models import MCPResource
        from tests.test_mcp import PanelManager

        manager = PanelManager()
        entry = "skill://docs/review/SKILL.md"
        manager.servers["one"].resources = [MCPResource(uri, "one", uri) for uri in (entry, "ui://docs/widget.html")]
        manager.servers["one"].skills = [SimpleNamespace(
            name="mcp-docs-review", description="Review remote files.",
            manifest=SimpleNamespace(uri=entry, resources="dynamic"),
        )]
        app = make_app(mcp_manager=manager)
        async with app.run_test(size=(62, 30)) as pilot:
            await pilot.click("#mcp-status-button")
            await pilot.pause()
            screen = app.screen
            self.assertIsNone(screen.focused)
            self.assertFalse(screen.query_one("#mcp-close", Button).has_focus)
            disclosure = screen.query_one("#mcp-details-one", Collapsible)
            title = disclosure.query_one("CollapsibleTitle")
            self.assertIn("Skills  1", str(title.render()))
            self.assertIn("Resources  1", str(title.render()))
            height = title.region.height
            await pilot.hover("#mcp-details-one > CollapsibleTitle")
            await pilot.pause()
            self.assertEqual(title.region.height, height)
            self.assertIn("▶", str(title.render()))
            await pilot.click("#mcp-details-one > CollapsibleTitle")
            await pilot.pause()
            self.assertFalse(disclosure.collapsed)
            self.assertIn("▼", str(title.render()))
            self.assertEqual(title.region.height, height)
            text = "\n".join(str(section.render()) for section in disclosure.query(".mcp-detail-section"))
            self.assertIn("mcp-docs-review", text)
            self.assertIn("Review remote files.", text)
            self.assertIn("ui://docs/widget.html", text)
            self.assertNotIn(entry, text)

    async def test_mcp_cards_use_native_disclosure_around_inventories_only(self) -> None:
        from tests.test_mcp import PanelManager

        app = make_app(mcp_manager=PanelManager())
        async with app.run_test(size=(76, 28)) as pilot:
            await pilot.click("#mcp-status-button")
            await pilot.pause()
            details = app.screen.query_one("#mcp-details-one", Collapsible)
            controls = app.screen.query_one("#mcp-card-one .mcp-controls")
            scroll = app.screen.query_one("#mcp-scroll", VerticalScroll)

            self.assertTrue(details.collapsed)
            self.assertIsNone(app.screen.focused)
            self.assertEqual(scroll.styles.scrollbar_gutter, "stable")
            self.assertEqual(len(details.query(Button)), 0)
            self.assertTrue(all(button.display for button in controls.query(Button)))

            details.query_one("CollapsibleTitle").focus()
            await pilot.press("enter")
            self.assertFalse(details.collapsed)
            self.assertEqual(details.query_one("CollapsibleTitle").styles.background.a, 0)

    def assert_styled_char(self, text: Text, char: str, expected_style: str) -> None:
        """Assert that one character in a Rich Text object has a style."""
        matches = [
            span
            for span in text.spans
            if text.plain[span.start : span.end] == char and expected_style in str(span.style)
        ]
        self.assertTrue(matches, f"expected {char!r} to have style {expected_style!r}")

    def assert_styled_text(self, widget: Any, value: str, expected_style: str) -> None:
        """Assert that an exact text span has the expected style."""
        text = (
            getattr(widget, "renderable", None)
            or getattr(widget, "_renderable", None)
            or getattr(widget, "content", None)
        )
        self.assertIsInstance(text, Text)
        matches = [
            span
            for span in text.spans
            if text.plain[span.start : span.end] == value
            and expected_style.lower() in str(span.style).lower()
        ]
        self.assertTrue(matches, f"expected {value!r} to have style {expected_style!r}")

    def test_destructive_confirm_choices_match_visible_shortcuts(self) -> None:
        """Clear confirmations should return the same shortcuts shown in their labels."""
        self.assertEqual(DESTRUCTIVE_CONFIRM_CHOICES, [("o", "OK (o)"), ("c", "Cancel (c)")])

    def test_direct_constructor_defaults_to_non_direct_launch_options(self) -> None:
        """Existing MiraApp callers should receive safe default launch options."""
        app = MiraApp(config={})

        self.assertEqual(app.launch_options, LaunchOptions())
        self.assertFalse(app.launch_options.llm_direct)

    async def test_control_tool_calls_promote_and_complete_in_place(self) -> None:
        app = make_app()
        completions = {
            "ask_user": "Use A",
            "prepare_goal": "Success Criteria ready; finalizing Goal.",
            "prepare_plan": "Success Criteria ready; finalizing Plan.",
            "finalize_goal": "Goal presented for user review.",
            "finalize_plan": "Plan presented for user review.",
            "show_goal": "Current Goal rendered.",
            "show_plan": "Current Plan rendered.",
        }

        async with app.run_test() as pilot:
            renderer = SessionEventEmitter(
                app,
                SessionRecorder(app.core_session.record, app.application.store, "planning"),
            )
            for name in CONTROL_TOOLS:
                call_id = f"call-{name}"
                renderer.tool_call_delta(
                    name,
                    {"value": "partial"},
                    call_id=call_id,
                )
                renderer.tool_call(
                    name,
                    {"value": "complete"},
                    call_id=call_id,
                )
                renderer.completed_tool_result(
                    name,
                    completions[name],
                    call_id=call_id,
                )
            await pilot.pause()

            bubbles = list(app.query(".tool-call"))
            self.assertEqual(len(bubbles), len(CONTROL_TOOLS))
            for bubble in bubbles:
                rendered = renderable_plain(bubble)
                self.assertIn("call:", rendered)
                self.assertIn("output:", rendered)
                self.assertNotIn("draft:", rendered)
            self.assertEqual(
                [event["type"] for event in app.core_session.record["events"]],
                ["tool_call", "tool_result"] * len(CONTROL_TOOLS),
            )

    async def test_prompt_box_enter_submits_exactly_once(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "submit me"
            await pilot.press("enter")
            await pilot.pause()

            self.assertEqual(app.submissions, ["submit me"])
            self.assertEqual(prompt.value, "submit me")

    async def test_prompt_box_shift_enter_inserts_one_newline_without_submission(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "line one"
            await pilot.press("shift+enter")
            await pilot.pause()

            self.assertEqual(prompt.value, "line one\n")
            self.assertEqual(app.submissions, [])

    async def test_prompt_box_ctrl_enter_has_no_mira_newline_behavior(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "unchanged"
            await pilot.press("ctrl+enter")
            await pilot.pause()

            self.assertEqual(prompt.value, "unchanged")
            self.assertEqual(app.submissions, [])

    async def test_prompt_box_shift_enter_preserves_multiline_cursor_editing(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "first\nsecond"
            prompt.cursor_location = (1, 3)
            await pilot.press("shift+enter")
            await pilot.pause()

            self.assertEqual(prompt.value, "first\nsec\nond")
            self.assertEqual(prompt.cursor_location, (2, 0))
            self.assertEqual(app.submissions, [])

    async def test_disabled_prompt_blurs_and_blocks_keyboard_and_mouse_refocus(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            await pilot.press("a")
            self.assertEqual(prompt.value, "a")
            self.assertTrue(prompt.has_focus)

            prompt.disabled = True
            await pilot.pause()
            self.assertFalse(prompt.has_focus)
            self.assertIsNot(app.screen.focused, prompt)
            await pilot.press("b", "shift+enter", "enter")
            self.assertEqual(prompt.value, "a")
            self.assertEqual(app.submissions, [])

            await pilot.click(prompt, offset=(3, 1))
            self.assertFalse(prompt.has_focus)
            await pilot.press("c", "enter")
            self.assertEqual(prompt.value, "a")
            self.assertEqual(app.submissions, [])

            prompt.disabled = False
            prompt.focus()
            await pilot.press("d", "enter")
            self.assertTrue(prompt.has_focus)
            self.assertEqual(prompt.value, "ad")
            self.assertEqual(app.submissions, ["ad"])

    async def test_prompt_box_app_paste_inserts_exactly_once(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            for text in ("paste once", "first line\n\n\tsecond line\n"):
                with self.subTest(text=text):
                    prompt.value = ""
                    prompt.focus()
                    await pilot.pause()
                    app.post_message(Paste(text))
                    await pilot.pause()
                    self.assertEqual(prompt.value, text)
                    self.assertEqual(app.submissions, [])

    async def test_main_composer_app_paste_inserts_exactly_once(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            prompt = app.query_one(AutocompleteInput).query_one(PromptBox)
            prompt.focus()
            await pilot.pause()
            text = "first line\n\n\tsecond line\n"
            app.post_message(Paste(text))
            await pilot.pause()
            self.assertEqual(prompt.value, text)

    async def test_compact_composer_app_paste_and_ctrl_v_insert_exactly_once(self) -> None:
        app = AutocompleteTestApp(compact=True)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            text = "first line\n\n\tsecond line\n"
            app.post_message(Paste(text))
            await pilot.pause()
            self.assertEqual(prompt.value, text)
            self.assertEqual(app.submissions, [])

            prompt.value = ""
            app._clipboard = text
            await pilot.press("ctrl+v")
            await pilot.pause()
            self.assertEqual(prompt.value, text)
            self.assertEqual(app.submissions, [])

    async def test_empty_windows_paste_without_files_calls_base_once(self) -> None:
        app = PromptBoxTestApp()
        base_paste = TextArea._on_paste
        calls: list[Paste] = []

        async def record_base(prompt: TextArea, event: Paste) -> None:
            calls.append(event)
            await base_paste(prompt, event)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "unchanged"
            event = Paste("")
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "win32"),
                patch("ui.textual.widgets.prompt_box.get_windows_clipboard_files", return_value=[]) as files,
                patch.object(TextArea, "_on_paste", record_base),
            ):
                app.post_message(event)
                await pilot.pause()
            self.assertEqual(calls, [event])
            files.assert_called_once_with()
            self.assertEqual(prompt.value, "unchanged")
            self.assertEqual(app.local_files, [])

    async def test_read_only_prompt_rejects_text_and_windows_file_paste(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "unchanged"
            prompt.read_only = True
            prompt.focus()
            await pilot.pause()
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "win32"),
                patch("ui.textual.widgets.prompt_box.get_windows_clipboard_files") as files,
            ):
                for text in ("blocked\ntext", ""):
                    app.post_message(Paste(text))
                    await pilot.pause()
                    self.assertTrue(prompt.has_focus)
                    self.assertEqual(prompt.value, "unchanged")
                    await prompt._on_paste(Paste(text))
                    await pilot.pause()
                    self.assertEqual(prompt.value, "unchanged")
            files.assert_not_called()
            self.assertEqual(app.local_files, [])
            self.assertEqual(app.submissions, [])

    async def test_disabled_prompt_blocks_ordinary_text_paste(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "before"
            # Send terminal paste through the app's normal focused-widget routing.
            prompt.disabled = True
            app.post_message(Paste(" blocked\ntext"))
            await pilot.pause()
            self.assertEqual(prompt.value, "before")
            self.assertFalse(prompt.has_focus)
            self.assertEqual(app.submissions, [])

            await pilot.click(prompt, offset=(3, 1))
            app.post_message(Paste(" also blocked"))
            await pilot.pause()
            self.assertEqual(prompt.value, "before")

            prompt.disabled = False
            prompt.focus()
            await pilot.press("a", "enter")
            self.assertEqual(app.submissions, ["beforea"])

            app.post_message(Paste(" pasted once"))
            await pilot.pause()
            self.assertEqual(prompt.value, "beforea pasted once")

    async def test_reload_scopes_block_prompt_input_and_new_chat(self) -> None:
        for full_runtime in (False, True):
            for fails in (False, True):
                with self.subTest(full_runtime=full_runtime, fails=fails):
                    store = FakeStore()
                    app = make_app(store=store)
                    entered, release = asyncio.Event(), asyncio.Event()

                    async def reload() -> None:
                        entered.set()
                        await release.wait()
                        if fails:
                            raise RuntimeError("reload failed")

                    method = "_reload_runtime" if full_runtime else "_reload_agents"
                    with (
                        patch.object(app, method, side_effect=reload),
                        patch.object(app, "_write_error_report", return_value=Path("reload-error.txt")),
                        patch("core.application.session.run_user_turn", AsyncMock()) as run_turn,
                    ):
                        async with app.run_test(size=(100, 30)) as pilot:
                            prompt = app.query_one(PromptBox)
                            new_chat = app.query_one("#new-chat", Button)
                            prompt.value = "draft"
                            prompt.focus()
                            command = app._run_reload_runtime_command if full_runtime else app._run_reload_command
                            task = asyncio.create_task(command())
                            try:
                                await asyncio.wait_for(entered.wait(), 2)
                                await pilot.pause()
                                self.assertTrue(prompt.disabled)
                                self.assertFalse(prompt.has_focus)
                                self.assertIsNot(app.screen.focused, prompt)
                                self.assertEqual(app.query_one(AutocompleteInput).styles.tint.a, 0.5)
                                self.assertTrue(new_chat.disabled)
                                await pilot.click(new_chat)
                                await pilot.press("x", "shift+enter", "enter")
                                app.post_message(Paste(" blocked\ntext"))
                                await pilot.click(prompt, offset=(3, 1))
                                await pilot.pause()
                                self.assertFalse(prompt.has_focus)
                                await pilot.press("y", "enter")
                                app.post_message(Paste(" still blocked"))
                                await pilot.pause()
                                self.assertEqual(prompt.value, "draft")
                                self.assertEqual(store.new_sessions, 0)
                                run_turn.assert_not_awaited()
                            finally:
                                release.set()
                                result = await asyncio.wait_for(task, 3)
                            self.assertEqual(result, not fails)
                            await wait_until(lambda: prompt.has_focus)
                            self.assertFalse(prompt.disabled)
                            self.assertFalse(new_chat.disabled)
                            self.assertEqual(app.query_one(AutocompleteInput).styles.tint.a, 0)
                            await pilot.press("z", "enter")
                            await wait_until(lambda: run_turn.await_count == 1)
                            self.assertEqual(run_turn.await_args.kwargs["text"], "draftz")

    async def test_empty_windows_paste_routes_every_clipboard_file(self) -> None:
        app = PromptBoxTestApp()
        paths = [Path(r"C:\files\one.txt"), Path(r"C:\files\annual report.pdf")]

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "win32"),
                patch(
                    "ui.textual.widgets.prompt_box.get_windows_clipboard_files",
                    return_value=paths,
                ) as clipboard_files,
            ):
                await prompt._on_paste(Paste(""))
                await pilot.pause()

            self.assertEqual(app.local_files, paths)
            clipboard_files.assert_called_once_with()
            self.assertEqual(prompt.value, "")

    async def test_empty_windows_app_paste_routes_clipboard_files_once(self) -> None:
        app = PromptBoxTestApp()
        paths = [Path(r"C:\files\one.txt"), Path(r"C:\files\annual report.pdf")]

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "win32"),
                patch("ui.textual.widgets.prompt_box.get_windows_clipboard_files", return_value=paths) as files,
            ):
                app.post_message(Paste(""))
                await pilot.pause()
                self.assertEqual(app.local_files, paths)
                files.assert_called_once_with()
                self.assertEqual(prompt.value, "")

                prompt.disabled = True
                await pilot.pause()
                app.post_message(Paste(""))
                await pilot.pause()
                self.assertEqual(app.local_files, paths)
                files.assert_called_once_with()
                self.assertEqual(prompt.value, "")

    async def test_nonempty_paste_never_consults_windows_file_clipboard(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "win32"),
                patch("ui.textual.widgets.prompt_box.get_windows_clipboard_files") as clipboard_files,
            ):
                await prompt._on_paste(Paste("hello world"))
                await pilot.pause()

            self.assertEqual(prompt.value, "hello world")
            clipboard_files.assert_not_called()
            self.assertEqual(app.local_files, [])

    async def test_non_windows_empty_paste_keeps_default_behavior(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            with (
                patch("ui.textual.widgets.prompt_box.sys.platform", "linux"),
                patch("ui.textual.widgets.prompt_box.get_windows_clipboard_files") as clipboard_files,
            ):
                await prompt._on_paste(Paste(""))
                await pilot.pause()

            clipboard_files.assert_not_called()
            self.assertEqual(prompt.value, "")
            self.assertEqual(app.local_files, [])

    async def test_file_references_insert_at_cursor_with_clean_boundaries(self) -> None:
        app = PromptBoxTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.value = "Compare now"
            prompt.cursor_location = (0, 7)
            prompt.insert_file_references(["@/first.txt", '@"/annual report.pdf"'])
            await pilot.pause()

            self.assertEqual(
                prompt.value,
                'Compare @/first.txt @"/annual report.pdf" now',
            )
            self.assertEqual(app.submissions, [])

    async def test_add_file_multiselect_uses_common_ingestion_and_restores_focus(self) -> None:
        backend = object()
        app = make_app(project_backend=backend)
        app.local_file_uploads_enabled = True
        selected = [Path(r"C:\files\report.pdf"), Path(r"C:\files\annual report.pdf")]
        references = [
            "@/.mira/_uploads/thread-1/a/report.pdf",
            '@"/.mira/_uploads/thread-1/b/annual report.pdf"',
        ]

        with (
            patch("ui.textual.app.choose_local_files", return_value=selected) as picker,
            patch(
                "core.application.uploads.ingest_local_files",
                AsyncMock(return_value=(references, [])),
            ) as ingest,
        ):
            async with app.run_test(size=(110, 30)) as pilot:
                prompt = app.query_one(PromptBox)
                prompt.value = "Compare"
                await pilot.click("#add-file-button")
                await wait_until(lambda: ingest.await_count == 1)
                await wait_until(lambda: not app._file_ingestion_active)

                picker.assert_called_once_with(app.workspace)
                self.assertEqual(ingest.await_args.args, (selected, backend, "thread-1"))
                self.assertEqual(
                    prompt.value,
                    'Compare @/.mira/_uploads/thread-1/a/report.pdf @"/.mira/_uploads/thread-1/b/annual report.pdf"',
                )
                self.assertTrue(prompt.has_focus)
                self.assertEqual(app.core_session.record.get("events", []), [])
                self.assertEqual(app._last_file_picker_directory, selected[0].parent)

    async def test_add_file_cancel_is_a_focused_no_op(self) -> None:
        app = make_app(project_backend=object())
        app.local_file_uploads_enabled = True

        with (
            patch("ui.textual.app.choose_local_files", return_value=[]) as picker,
            patch("core.application.uploads.ingest_local_files", AsyncMock()) as ingest,
        ):
            async with app.run_test(size=(100, 25)) as pilot:
                prompt = app.query_one(PromptBox)
                prompt.value = "draft"
                await pilot.click("#add-file-button")
                await wait_until(lambda: picker.called)
                await wait_until(lambda: not app._file_ingestion_active)
                await wait_until(lambda: prompt.has_focus)

                ingest.assert_not_awaited()
                self.assertEqual(prompt.value, "draft")
                self.assertTrue(prompt.has_focus)

    async def test_add_file_button_disables_with_runtime_mutations(self) -> None:
        app = make_app(project_backend=object())
        app.local_file_uploads_enabled = True

        async with app.run_test(size=(100, 25)) as pilot:
            button = app.query_one("#add-file-button", Button)
            self.assertFalse(button.disabled)

            app.busy = True
            await pilot.pause()

            self.assertTrue(button.disabled)

    async def test_rebuilt_project_backend_updates_uploads_and_autocomplete_together(self) -> None:
        old_backend = object()
        new_backend = object()
        app = make_app(project_backend=old_backend)

        async with app.run_test(size=(100, 25)) as pilot:
            await pilot.pause()
            app.application.project_backend = new_backend
            app.application._runtime_changed()
            self.assertIs(app.application.project_backend, new_backend)
            self.assertIsNotNone(app.query_one(AutocompleteInput).file_provider)

    async def test_partial_file_upload_inserts_success_and_reports_failures(self) -> None:
        app = make_app(project_backend=object())
        app.local_file_uploads_enabled = True
        reference = "@/.mira/_uploads/thread-1/id/good.txt"

        with patch(
            "core.application.uploads.ingest_local_files",
            AsyncMock(return_value=([reference], ["blocked.txt: permission_denied"])),
        ):
            async with app.run_test(size=(100, 25)) as pilot:
                prompt = app.query_one(PromptBox)
                app._file_ingestion_active = True
                await app._ingest_local_files_and_restore_focus([Path("good.txt"), Path("blocked.txt")])
                await pilot.pause()

                output = "\n".join(
                    renderable_plain(item) for item in app.query_one("#chat-log").children
                )
                self.assertEqual(prompt.value, reference)
                self.assertIn("Could not add blocked.txt: permission_denied", output)
                self.assertTrue(prompt.has_focus)

    async def test_dragging_prompt_border_up_increases_height(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt, handle, x, start_y = await start_prompt_resize(app, pilot)
            start_height = prompt.region.height

            await move_captured_mouse(pilot, x, start_y - 2)

            self.assertEqual(start_height, 3)
            self.assertEqual(handle.region.x, prompt.region.x + 1)
            self.assertEqual(handle.region.width, prompt.region.width - 2)
            self.assertIs(app.mouse_captured, handle)
            self.assertEqual(prompt.region.height, start_height + 2)

    async def test_dragging_prompt_border_down_decreases_height(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.styles.height = 8
            prompt, _handle, x, start_y = await start_prompt_resize(app, pilot)

            await move_captured_mouse(pilot, x, start_y + 2)

            self.assertEqual(prompt.region.height, 6)

    async def test_prompt_resize_cannot_go_below_minimum(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.styles.height = 8
            prompt, _handle, x, start_y = await start_prompt_resize(app, pilot)

            await move_captured_mouse(pilot, x, start_y + 6)

            self.assertEqual(prompt.region.height, 3)

    async def test_dragging_past_prompt_minimum_leaves_height_unchanged(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.styles.height = 8
            prompt, handle, x, start_y = await start_prompt_resize(app, pilot)
            await move_captured_mouse(pilot, x, start_y + 6)

            await move_captured_mouse(pilot, x, start_y + 6)

            self.assertEqual(prompt.region.height, 3)
            self.assertIs(app.mouse_captured, handle)

    async def test_reversing_at_prompt_minimum_grows_during_same_drag(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.styles.height = 8
            prompt, handle, x, start_y = await start_prompt_resize(app, pilot)
            await move_captured_mouse(pilot, x, start_y + 4)

            await move_captured_mouse(pilot, x, start_y + 1)

            self.assertEqual(prompt.region.height, 7)
            self.assertIs(app.mouse_captured, handle)

    async def test_releasing_prompt_resize_ends_drag(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt, _handle, x, start_y = await start_prompt_resize(app, pilot)
            await move_captured_mouse(pilot, x, start_y - 2)
            resized_height = prompt.region.height

            await pilot.mouse_up(offset=(x, start_y - 2))
            await move_captured_mouse(pilot, x, start_y - 4)

            self.assertIsNone(app.mouse_captured)
            self.assertEqual(prompt.region.height, resized_height)

    async def test_prompt_resize_max_keeps_telemetry_visible(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt, _handle, x, _start_y = await start_prompt_resize(app, pilot)

            await move_captured_mouse(pilot, x, 0)

            main_panel = app.query_one("#main-panel")
            status = app.query_one("#status-row")
            telemetry = app.query_one("#telemetry-row")
            self.assertEqual(status.region.height, 1)
            self.assertEqual(status.region.y, 0)
            self.assertEqual(telemetry.region.height, 1)
            self.assertEqual(telemetry.region.bottom, app.size.height)
            self.assertEqual(prompt.region.height, app.query_one(AutocompleteInput).safe_prompt_height)

    async def test_prompt_resize_max_keeps_one_chat_row(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            _prompt, _handle, x, _start_y = await start_prompt_resize(app, pilot)

            await move_captured_mouse(pilot, x, 0)

            self.assertGreaterEqual(app.query_one(ChatLog).content_region.height, 1)

    async def test_visible_autocomplete_reduces_live_prompt_maximum(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            completion = app.query_one(AutocompleteInput)
            prompt, handle, x, _start_y = await start_prompt_resize(app, pilot)
            initial_maximum = completion.safe_prompt_height
            prompt.value = "/"
            await pilot.pause()

            self.assertTrue(completion.active)
            self.assertLess(completion.safe_prompt_height, initial_maximum)

            await move_captured_mouse(pilot, x, 0)
            self.assertEqual(prompt.region.height, completion.safe_prompt_height)
            self.assertIs(app.mouse_captured, handle)

    async def test_visible_subagents_and_prompt_panels_reduce_safe_maximum(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 34)) as pilot:
            completion = app.query_one(AutocompleteInput)
            initial_maximum = completion.safe_prompt_height
            app.start_subagent_live()
            app.subagent_started("general-purpose", "inspect resize layout")
            await pilot.pause()

            subagents_maximum = completion.safe_prompt_height
            self.assertTrue(app.query_one(SubagentsPanel).display)
            self.assertLess(subagents_maximum, initial_maximum)

            panel = app.query_one(PromptPanel)
            prompt_task = asyncio.create_task(panel.ask_text("Question", "Keep every row visible"))
            await wait_until(lambda: panel.active)
            await pilot.pause()

            self.assertTrue(panel.display)
            self.assertLess(completion.safe_prompt_height, subagents_maximum)

            await wait_until(lambda: len(list(panel.query(Button))) == 2)
            app.query_one("#prompt-cancel", Button).press()
            self.assertIsNone(await asyncio.wait_for(prompt_task, timeout=2))

    async def test_opening_panel_auto_shrinks_but_closing_does_not_grow_prompt(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            completion = app.query_one(AutocompleteInput)
            prompt = app.query_one(PromptBox)
            prompt.styles.height = completion.safe_prompt_height
            await pilot.pause()
            expanded_height = prompt.region.height

            prompt.value = "/"
            await pilot.pause()
            await wait_until(lambda: prompt.region.height < expanded_height)
            shrunk_height = prompt.region.height

            self.assertTrue(completion.active)
            self.assertLess(shrunk_height, expanded_height)
            self.assertEqual(shrunk_height, completion.safe_prompt_height)

            prompt.value = ""
            await pilot.pause()

            self.assertFalse(completion.active)
            self.assertEqual(prompt.region.height, shrunk_height)
            self.assertGreater(completion.safe_prompt_height, shrunk_height)

    async def test_terminal_shrink_auto_shrinks_but_growth_does_not_grow_prompt(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.styles.height = 18
            await pilot.pause()
            self.assertEqual(prompt.region.height, 18)

            await pilot.resize_terminal(80, 16)
            await pilot.pause()
            shrunk_height = prompt.region.height

            self.assertLess(shrunk_height, 18)
            self.assertEqual(shrunk_height, app.query_one(AutocompleteInput).safe_prompt_height)

            await pilot.resize_terminal(80, 30)
            await pilot.pause()

            self.assertEqual(prompt.region.height, shrunk_height)

    async def test_prompt_resize_grip_stays_centered_after_width_resize(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            handle = app.query_one("#prompt-resize-handle")
            await pilot.pause()
            initial_border = handle.render()

            self.assertEqual(initial_border.index("[=]"), (len(initial_border) - 3) // 2)

            await pilot.resize_terminal(120, 30)
            await pilot.pause()
            resized_border = handle.render()

            self.assertNotEqual(len(resized_border), len(initial_border))
            self.assertEqual(resized_border.index("[=]"), (len(resized_border) - 3) // 2)
            self.assertEqual(handle.region.width, app.query_one(PromptBox).region.width - 2)

    async def test_prompt_resize_remains_available_while_prompt_is_disabled(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            prompt.disabled = True
            prompt, handle, x, start_y = await start_prompt_resize(app, pilot)

            await move_captured_mouse(pilot, x, start_y - 2)

            self.assertTrue(prompt.disabled)
            self.assertEqual(prompt.region.height, 3 + 2)
            self.assertIs(app.mouse_captured, handle)

    async def test_prompt_resize_hover_color_matches_when_prompt_is_disabled(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 30)) as pilot:
            handle = app.query_one("#prompt-resize-handle")
            prompt = app.query_one(PromptBox)
            await pilot.hover(handle)
            await pilot.pause()
            enabled_hover = handle.styles.color

            await pilot.hover("#status-row")
            prompt.disabled = True
            await pilot.pause()
            self.assertEqual(app.query_one(AutocompleteInput).styles.tint.a, 0.5)
            self.assertEqual(handle.styles.opacity, 1.0)

            await pilot.hover(handle)
            await pilot.pause()
            disabled_hover = handle.styles.color

            self.assertEqual(enabled_hover, Color.parse("#7ce3dc"))
            self.assertEqual(disabled_hover, enabled_hover)
            self.assertEqual(handle.styles.opacity, 1.0)
            self.assertEqual(app.query_one(AutocompleteInput).styles.tint.a, 0.5)

            await pilot.hover("#status-row")
            prompt.disabled = False
            await pilot.pause()
            self.assertEqual(handle.styles.opacity, 1.0)
            self.assertEqual(app.query_one(AutocompleteInput).styles.tint.a, 0)

    async def test_slash_completion_enter_inserts_without_submitting_and_space_dismisses(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "/he"
            await pilot.pause()

            self.assertTrue(completion.active)
            help_index = next(
                index for index, item in enumerate(completion.items) if item.display == "/help"
            )
            options.highlighted = help_index
            await pilot.press("enter")
            await pilot.pause()

            self.assertEqual(prompt.value, "/help")
            self.assertEqual(app.submissions, [])
            self.assertFalse(completion.active)

            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.submissions, ["/help"])

            prompt.value = "/help "
            await pilot.pause()
            self.assertFalse(completion.active)

    async def test_reload_completions_insert_exact_tokens_without_trailing_spaces(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)

            for command in ("/reload", "/reload-runtime"):
                prompt.value = "/rel"
                await pilot.pause()
                self.assertEqual(
                    [item.display for item in completion.items],
                    ["/reload", "/reload-runtime"],
                )
                options.highlighted = next(
                    index for index, item in enumerate(completion.items) if item.display == command
                )
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(prompt.value, command)
                self.assertFalse(prompt.value.endswith(" "))
                self.assertEqual(app.submissions, [])
                prompt.value = ""
                await pilot.pause()

    async def test_single_completion_has_one_visible_content_row(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "/tool"
            await pilot.pause()

            self.assertEqual([item.display for item in completion.items], ["/tools"])
            self.assertEqual(options.region.height, 3)
            self.assertEqual(options.content_region.height, 1)

    async def test_autocomplete_retains_all_matches_with_five_visible(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "/"
            await pilot.pause()

            self.assertGreater(len(completion.items), MAX_VISIBLE_COMPLETIONS)
            self.assertEqual(len(options.options), len(completion.items))
            self.assertEqual(options.region.height, 7)
            self.assertEqual(options.content_region.height, 5)
            for _ in range(5):
                await pilot.press("down")
            self.assertEqual(options.highlighted, 5)

    async def test_autocomplete_height_tracks_one_through_five_matches(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            for count in range(1, MAX_VISIBLE_COMPLETIONS + 1):
                completion._show_items(
                    [CompletionItem("file", f"file-{index}", f"@file-{index}") for index in range(count)]
                )
                await pilot.pause()
                self.assertEqual(options.content_region.height, count)
                self.assertEqual(len(options.options), count)

    def test_file_item_producer_does_not_truncate_matches(self) -> None:
        items = file_items([f"src/file-{index}.py" for index in range(20)], "file")
        self.assertEqual(len(items), 20)

    async def test_long_completion_rows_stay_single_line_across_narrow_resize(self) -> None:
        tools = [
            {"name": "row_alpha", "description": "A deliberately long description " * 8},
            {"name": "row_beta", "description": "Second result"},
        ]
        app = AutocompleteTestApp(tool_provider=lambda: tools)

        async with app.run_test(size=(46, 20)) as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "Use @row"
            await pilot.pause()

            self.assertEqual([item.display for item in completion.items], ["row_alpha", "row_beta"])
            self.assertEqual(options.region.height, 4)
            self.assertEqual(options.content_region.height, 2)
            options._update_lines()
            self.assertEqual(options.virtual_size.height, 2)
            self.assertEqual(options._line_cache.heights, {0: 1, 1: 1})
            self.assertIn("…", options.render_line(0).text)
            for option in options.options:
                self.assertTrue(option.prompt.no_wrap)
                self.assertEqual(option.prompt.overflow, "ellipsis")
                self.assertEqual(
                    len(option.prompt.wrap(Console(width=24), 24)),
                    1,
                )

            await pilot.press("down")
            self.assertEqual(options.highlighted, 1)
            await pilot.resize_terminal(28, 20)
            await pilot.pause()

            self.assertEqual(options.region.height, 4)
            self.assertEqual(options.content_region.height, 2)
            options._update_lines()
            self.assertEqual(options.virtual_size.height, 2)
            self.assertEqual(options._line_cache.heights, {0: 1, 1: 1})
            self.assertIn("…", options.render_line(0).text)
            self.assertEqual(len(options.get_option_at_index(0).prompt.wrap(Console(width=16), 16)), 1)
            await pilot.press("enter")
            await pilot.pause()

            self.assertEqual(prompt.value, "Use row_beta")
            self.assertEqual(app.submissions, [])

    async def test_optional_prompt_command_inserts_without_a_trailing_space(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "/plan"
            await pilot.pause()
            options.highlighted = next(
                index
                for index, item in enumerate(completion.items)
                if item.display == "/plan [prompt]"
            )

            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(prompt.value, "/plan")
            self.assertEqual(app.submissions, [])

            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.submissions, ["/plan"])

    async def test_completion_navigation_keeps_prompt_focus_and_escape_dismisses(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            prompt.value = "/"
            await pilot.pause()

            self.assertTrue(completion.active)
            self.assertTrue(prompt.has_focus)
            self.assertEqual(options.highlighted, 0)
            await pilot.press("down")
            self.assertEqual(options.highlighted, 1)
            self.assertTrue(prompt.has_focus)
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(completion.active)
            self.assertTrue(prompt.has_focus)

    async def test_manually_typed_slash_fragment_keeps_completion_navigation(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)

            await pilot.press("/", "r", "e", "l")
            await pilot.pause()

            self.assertTrue(completion.active)
            self.assertEqual(
                [item.display for item in completion.items],
                ["/reload", "/reload-runtime"],
            )
            self.assertEqual(options.highlighted, 0)
            await pilot.press("down")
            self.assertEqual(options.highlighted, 1)
            await pilot.press("up")
            self.assertEqual(options.highlighted, 0)

    async def test_escape_keeps_normal_app_focus_behavior_without_completion(self) -> None:
        app = make_app()

        async with app.run_test() as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            app.query_one("#new-chat", Button).focus()
            await pilot.pause()
            self.assertFalse(prompt.has_focus)
            await pilot.press("escape")
            await pilot.pause()

            self.assertTrue(prompt.has_focus)
            self.assertFalse(app.query_one(AutocompleteInput).active)

    async def test_escape_dismisses_completion_before_clearing_prompt(self) -> None:
        app = make_app()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "/"
            await pilot.pause()

            self.assertTrue(completion.active)
            await pilot.press("escape")
            await pilot.pause()
            self.assertFalse(completion.active)
            self.assertEqual(prompt.value, "/")

            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(prompt.value, "")
            self.assertTrue(prompt.has_focus)

    async def test_closed_completion_preserves_submit_newline_and_history(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            prompt.set_history(["older", "newer"])
            prompt.value = "draft"
            await pilot.press("up")
            self.assertEqual(prompt.value, "newer")
            await pilot.press("down")
            self.assertEqual(prompt.value, "draft")
            await pilot.press("shift+enter")
            self.assertEqual(prompt.value, "draft\n")
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(app.submissions, ["draft\n"])

    async def test_history_navigation_keeps_slash_entries_passive(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["foo", "/reload", "bar", "/help"])

            expected = ["/help", "bar", "/reload", "foo", "/reload", "bar", "/help"]
            for key, value in zip(["up"] * 4 + ["down"] * 3, expected, strict=True):
                await pilot.press(key)
                await pilot.pause()
                self.assertEqual(prompt.value, value)
                self.assertFalse(completion.active)

    async def test_cursor_movement_does_not_activate_recalled_slash_entry(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["/reload"])

            await pilot.press("up", "left", "left", "right")
            await pilot.pause()

            self.assertEqual(prompt.value, "/reload")
            self.assertTrue(prompt.displaying_untouched_history_entry)
            self.assertFalse(completion.active)

    async def test_editing_recalled_entry_restores_autocomplete(self) -> None:
        app = AutocompleteTestApp()

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["/reload"])

            await pilot.press("up")
            await pilot.pause()
            self.assertFalse(completion.active)

            await pilot.press("backspace")
            await pilot.pause()

            self.assertEqual(prompt.value, "/reloa")
            self.assertFalse(prompt.displaying_untouched_history_entry)
            self.assertTrue(completion.active)

    async def test_restored_history_draft_uses_normal_autocomplete(self) -> None:
        backend = FakeAutocompleteBackend(["src/auth.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["/reload"])
            prompt.value = "Review "

            await pilot.press("up", "down")
            await pilot.pause()

            self.assertEqual(prompt.value, "Review ")
            self.assertFalse(prompt.displaying_untouched_history_entry)
            await pilot.press("@")
            await wait_until(lambda: completion.active)
            self.assertEqual([item.display for item in completion.items], ["src/auth.py"])

    async def test_recalled_file_trigger_stays_passive_until_edited(self) -> None:
        backend = FakeAutocompleteBackend(["src/auth.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["Review @auth"])

            await pilot.press("up")
            await pilot.pause()

            self.assertEqual(prompt.value, "Review @auth")
            self.assertFalse(completion.active)
            self.assertEqual(backend.walks, 0)

            await pilot.press("backspace")
            await wait_until(lambda: completion.active)
            self.assertEqual(prompt.value, "Review @aut")
            self.assertEqual([item.display for item in completion.items], ["src/auth.py"])

    async def test_stale_file_result_cannot_reopen_completion_after_history_recall(self) -> None:
        backend = DelayedAutocompleteBackend(["src/auth.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.set_history(["Review @remembered"])
            prompt.value = "Review @auth"
            await wait_until(lambda: backend.walks == 1)

            await pilot.press("up")
            await pilot.pause()
            backend.release.set()
            await pilot.pause()

            self.assertEqual(prompt.value, "Review @remembered")
            self.assertTrue(prompt.displaying_untouched_history_entry)
            self.assertFalse(completion.active)
            self.assertEqual(completion.items, ())

    async def test_file_interaction_enumerates_once_while_query_changes_and_again_after_dismissal(self) -> None:
        backend = FakeAutocompleteBackend(["agent/resources/items.py", "runtime/recorder.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "Compare @lang"
            await wait_until(lambda: backend.walks == 1 and completion._file_paths is not None)
            prompt.value = "Compare @rec"
            await pilot.pause()

            self.assertEqual(backend.walks, 1)
            self.assertEqual([item.display for item in completion.items], ["runtime/recorder.py"])

            await pilot.press("escape")
            prompt.value = "Compare "
            await pilot.pause()
            prompt.value = "Compare @rec"
            await wait_until(lambda: backend.walks == 2)

    async def test_windows_file_completion_in_chat_and_after_a_team_address(self) -> None:
        app = AutocompleteTestApp(FakeAutocompleteBackend(["src/view.js"]))
        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            for prefix in ("Review ", "@Ada "):
                if prefix.startswith("@"):
                    completion.set_team_members(("Lead", "Ada"))
                prompt.value = prefix + r"@src\vi"
                await wait_until(lambda: any(item.kind == "file" for item in completion.items))
                await pilot.press("enter")
                self.assertEqual(prompt.value, prefix + "@src/view.js")
                self.assertFalse(app.submissions)

    async def test_file_enter_quotes_spaces_and_multiple_mentions_replace_at_cursor(self) -> None:
        backend = FakeAutocompleteBackend(
            ["docs/design notes.md", "src/auth.py", "tests/test_auth.py"]
        )
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "Review @notes"
            await wait_until(lambda: bool(completion.items))
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(prompt.value, 'Review @"docs/design notes.md"')
            self.assertEqual(app.submissions, [])

            prompt.value = "Compare @auth with @test"
            prompt.cursor_location = (0, len("Compare @auth"))
            await wait_until(
                lambda: any(item.display == "src/auth.py" for item in completion.items)
            )
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(prompt.value, "Compare @src/auth.py with @test")

            prompt.value = "Compare @src/auth.py with @tests/test_auth.py"
            await pilot.pause()
            await pilot.press("escape")
            await pilot.press("enter")
            await pilot.pause()
            prompt.value = "Inspect @does/not/exist.py"
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(
                app.submissions,
                [
                    "Compare @src/auth.py with @tests/test_auth.py",
                    "Inspect @does/not/exist.py",
                ],
            )

    async def test_tool_completion_uses_live_act_plan_and_finalization_projection(self) -> None:
        app = make_app()

        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            options = app.query_one(OptionList)
            app.core_session.mode.update(
                {
                    "planning": False,
                    "action_tools": [
                        {
                            "name": "action_writer",
                            "description": "Write in Act mode with a deliberately long description. " * 6,
                        }
                    ],
                    "planning_tools": [
                        {"name": "plan_reader", "description": "Read in Plan mode."},
                        {"name": "prepare_plan", "description": "Prepare the Plan."},
                        {"name": "finalize_plan", "description": "Finalize the Plan."},
                    ],
                }
            )

            prompt.value = "Use @writer"
            await pilot.pause()
            self.assertEqual([item.display for item in completion.items], ["action_writer"])
            options._update_lines()
            self.assertEqual(options.virtual_size.height, 1)
            self.assertEqual(options._line_cache.heights, {0: 1})
            self.assertIn("…", options.render_line(0).text)
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(prompt.value, "Use action_writer")

            app.core_session.mode.update(
                {
                    "planning": True,
                    "planning_stage": PLANNING_STAGE_PLAN_RESEARCH,
                }
            )
            prompt.value = "Use @reader"
            await pilot.pause()
            self.assertEqual([item.display for item in completion.items], ["plan_reader"])

            app.core_session.mode["planning_stage"] = PLANNING_STAGE_PLAN_FINALIZE
            prompt.value = "Use @final"
            await pilot.pause()
            self.assertEqual([item.display for item in completion.items], ["finalize_plan"])

    async def test_mouse_selection_accepts_and_restores_prompt_focus(self) -> None:
        backend = FakeAutocompleteBackend(["src/auth.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "Review @auth"
            await wait_until(lambda: completion.active)
            await pilot.click("#autocomplete-options", offset=(2, 1))
            await pilot.pause()

            self.assertEqual(prompt.value, "Review @src/auth.py")
            self.assertEqual(app.submissions, [])
            self.assertTrue(prompt.has_focus)

    async def test_stale_file_result_cannot_reopen_dismissed_completion(self) -> None:
        backend = DelayedAutocompleteBackend(["src/auth.py"])
        app = AutocompleteTestApp(backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "Review @auth"
            await wait_until(lambda: backend.walks == 1)
            await pilot.press("escape")
            backend.release.set()
            await pilot.pause()

            self.assertFalse(completion.active)
            self.assertEqual(completion.items, ())

    async def test_rebuilt_project_backend_dismisses_and_replaces_completion_state(self) -> None:
        old_backend = FakeAutocompleteBackend(["old.py"])
        new_backend = FakeAutocompleteBackend(["new.py"])
        app = AutocompleteTestApp(old_backend)

        async with app.run_test() as pilot:
            prompt = app.query_one(PromptBox)
            completion = app.query_one(AutocompleteInput)
            prompt.value = "Review @old"
            await wait_until(lambda: completion.active)

            completion.set_file_provider(lambda: discover_project_files(new_backend))
            self.assertFalse(completion.active)
            self.assertIsNotNone(completion.file_provider)
            prompt.value = "Review "
            await pilot.pause()
            prompt.value = "Review @new"
            await wait_until(lambda: completion.active)

            self.assertEqual(old_backend.walks, 1)
            self.assertEqual(new_backend.walks, 1)
            self.assertEqual([item.display for item in completion.items], ["new.py"])

    def test_runtime_report_uses_sanitized_snapshot(self) -> None:
        """Runtime inspection should expose only the allowlisted fields."""
        snapshot = build_runtime_snapshot(
            managed_model_config(
                api_base="https://user:secret@example.test/v1?token=hidden",
                direct=True,
            ),
            LaunchOptions(llm_direct=True),
            model_name="[test] openai:test-model",
        )

        def render(value: Any) -> str:
            output = StringIO()
            Console(file=output, force_terminal=False, width=120).print(value)
            return output.getvalue()

        output = render(runtime_report(snapshot))

        self.assertIn("Runtime", output)
        self.assertIn("Connection", output)
        self.assertIn("Direct", output)
        self.assertIn("Proxy environment", output)
        self.assertIn("TLS verification", output)
        self.assertIn("-d / --direct", output)
        self.assertIn("enabled", output)
        self.assertNotIn("Tools", output)
        self.assertNotIn("Memories", output)
        self.assertNotIn("secret", output)
        self.assertNotIn("token", output)

    def test_splash_text_uses_blocky_wordmark_and_logo_width(self) -> None:
        """The startup splash should preserve the old blocky logo structure."""
        wordmark = blocky_wordmark()
        logo_width = max(len(line.rstrip()) for line in wordmark.splitlines())
        plain = splash_text(
            model_name="[local] lmstudio:test-model",
            session_id="thread-1",
            workspace="D:\\Projects\\mira",
        ).plain

        self.assertEqual(wordmark, Figlet(font="blocky").renderText("MIRA").rstrip())
        self.assertIn("=" * logo_width, plain)
        self.assertIn("-" * logo_width, plain)
        self.assertIn(VERSION, plain)
        self.assertIn("session   thread-1", plain)
        self.assertIn("model     [local] lmstudio:test-model", plain)
        self.assertIn("workspace D:\\Projects\\mira", plain)
        self.assertIn(HINTS, plain)

    def test_splash_version_uses_central_project_version(self) -> None:
        """The splash version should come from the central package version."""
        self.assertEqual(VERSION, display_version())

    def test_session_label_shows_latest_prompt_preview_and_timestamp(self) -> None:
        """Sidebar rows should preview the latest user prompt instead of generated titles."""
        label = session_label(
            {
                "title": "Implementation Strategy Selection Work",
                "updated_at": "2026-06-03T09:15:00",
                "turns": 7,
                "events": [
                    {"type": "user", "text": "first prompt"},
                    {"type": "assistant", "text": "done"},
                    {"type": "user", "text": "tell me a 1000 word story with a quiet ending"},
                ],
            }
        )

        self.assertEqual(label.count("\n"), 3)
        self.assertIn("tell me a 1000 word story", label)
        self.assertIn("03 Jun 2026 09:15", label)
        self.assertNotIn("turn", label.lower())
        self.assertLessEqual(max(len(line) for line in label.splitlines()[:-1]), 34)

    def test_history_creation_timestamp_uses_legacy_fallback_and_local_timezone(self) -> None:
        from datetime import datetime

        created = "2025-06-03T09:15:00-07:00"
        updated = "2026-10-04T18:30:00+00:00"
        expected = datetime.fromisoformat(created).astimezone().strftime("%d %b %Y %H:%M")
        latest = datetime.fromisoformat(updated).astimezone().strftime("%d %b %Y %H:%M")
        lines = session_label({"created_at": created, "updated_at": updated}).splitlines()
        self.assertEqual(lines[-2:], [expected, f"↳ {latest}"])
        for invalid in (None, "", "invalid", 123):
            with self.subTest(created_at=invalid):
                record = {"created_at": invalid, "updated_at": updated}
                self.assertEqual(session_label(record).splitlines()[-2], latest)
        self.assertEqual(session_label({}).splitlines()[-1], "↳ unknown time")

    async def test_history_activity_reorders_rows_without_changing_creation_time_or_rename_time(self) -> None:
        records = [
            {"id": "current", "created_at": "2020-01-02T03:04:00+00:00", "updated_at": "2023-01-01T00:00:00+00:00"},
            {"id": "newer", "created_at": "2024-01-01T00:00:00+00:00", "updated_at": "2024-01-01T00:00:00+00:00"},
            {"id": "pinned", "created_at": "2019-01-01T00:00:00+00:00", "updated_at": "2019-01-01T00:00:00+00:00", "pinned": True},
        ]
        app = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            history = app.query_one(SessionHistory)
            records[0]["team_session"] = True
            history.refresh_sessions(records, current_id="current")
            await pilot.pause()
            self.assertEqual(renderable_plain(history.query_one(".session-team")), "[T]")
            self.assertEqual([row.session_id for row in history.query(SessionItem)], ["pinned", "newer", "current"])
            row = next(row for row in history.query(SessionItem) if row.session_id == "current")
            before = renderable_plain(row.query_one(".session-label", Static)).splitlines()[-2]

            records[0]["updated_at"] = "2026-11-30T12:00:00+00:00"
            records[0]["events"] = [{"type": "user", "text": "latest activity"}]
            expected_records = deepcopy(records)
            history.refresh_sessions(records, current_id="current")
            await pilot.pause()
            self.assertEqual([row.session_id for row in history.query(SessionItem)], ["pinned", "current", "newer"])
            row = next(row for row in history.query(SessionItem) if row.session_id == "current")
            label = renderable_plain(row.query_one(".session-label", Static))
            self.assertIn("latest activity", label)
            self.assertEqual(label.splitlines()[-2], before)
            row.begin_rename()
            await pilot.pause()
            self.assertEqual(renderable_plain(row.query_one(".session-rename-timestamp", Static)).splitlines()[0], before)
            self.assertEqual(records, expected_records)

            legacy = {"id": "legacy", "created_at": "invalid", "updated_at": records[0]["updated_at"]}
            history.refresh_sessions([legacy])
            await pilot.pause()
            row = history.query_one(SessionItem)
            expected = session_label(legacy).splitlines()[-1]
            self.assertEqual(renderable_plain(row.query_one(".session-label", Static)).splitlines()[-1], expected)
            row.begin_rename()
            await pilot.pause()
            self.assertEqual(renderable_plain(row.query_one(".session-rename-timestamp", Static)).splitlines()[-1], expected)

    def test_history_styles_keep_original_sidebar_and_add_only_compact_controls(self) -> None:
        styles = Path("ui/textual/styles/mira.tcss").read_text(encoding="utf-8")

        workspace_styles = Path("ui/textual/styles/workspace.tcss").read_text(encoding="utf-8")
        self.assertIn("#session-sidebar { display: none; width: 42; min-width: 36;", workspace_styles)
        self.assertIn("border: solid #51696c;", workspace_styles)
        self.assertIn(
            "#sessions > .session-row {\n"
            "    height: 4;\n"
            "    padding: 0 1;\n"
            "    margin: 0 0 1 0;\n"
            "    color: #b8c1c7;\n"
            "}",
            styles,
        )
        self.assertIn(
            "#sessions > .session-row.--highlight,\n"
            "#sessions > .session-row.active {\n"
            "    background: #1b3036;\n"
            "    color: #eef7f8;\n"
            "}",
            styles,
        )
        self.assertIn(
            "#sessions > .session-row.active {\n"
            "    border-left: solid #d2a957;\n"
            "}",
            styles,
        )
        self.assertIn("scrollbar-color: #5bb8b1;", styles)
        self.assertNotIn("#history-drawer", styles)
        self.assertNotIn("#main-status-brand", styles)

    def test_history_titles_and_pinned_groups_use_session_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(Path(directory))
            records = []
            for session_id, updated_at, pinned in (
                ("normal-new", "2026-09-08T03:00:00+00:00", False),
                ("pinned-old", "2026-09-08T01:00:00+00:00", True),
                ("normal-old", "2026-09-08T00:00:00+00:00", False),
                ("pinned-new", "2026-09-08T02:00:00+00:00", True),
            ):
                record = store.new(session_id=session_id, workspace=Path("workspace"))
                record["updated_at"] = updated_at
                record["pinned"] = pinned
                record["events"] = [{"type": "user", "text": f"fallback {session_id}"}]
                store.save_metadata(record)
                records.append(record)

            records[1]["custom_title"] = "Pinned custom title"
            store.save_metadata(records[1])
            ordered = session_records(make_app(store=store).application.list_sessions())

        self.assertEqual(
            [record["id"] for record in ordered],
            ["pinned-new", "pinned-old", "normal-new", "normal-old"],
        )
        self.assertEqual(session_display_title(records[1]), "Pinned custom title")
        records[1]["custom_title"] = ""
        self.assertEqual(session_display_title(records[1]), "fallback pinned-old")
        records[1]["events"] = []
        self.assertEqual(session_display_title(records[1]), "Untitled session")

    async def test_bootstrapped_app_renders_stream_and_tool_events_in_chat(self) -> None:
        """Stream events and tool calls should stay in the central transcript."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.text_delta("hello")
            app.tool_call("read_file", {"path": "README.md"})
            await pilot.pause()

            self.assertTrue(app.ready)
            self.assertFalse(app.query_one(PromptBox).disabled)
            self.assertGreaterEqual(len(app.query_one(ChatLog).children), 3)
            self.assertIsNotNone(app.query_one(SessionHistory))
            self.assertEqual(
                renderable_plain(app.query_one("#session-sidebar-title", Static)),
                "HISTORY",
            )
            self.assertEqual(renderable_plain(app.query_one(StatusBar)).count("MIRA"), 1)
            self.assertEqual(len(app.query("#history-drawer-brand")), 0)
            self.assertEqual(len(app.query("#main-status-brand")), 0)
            startup = app.query_one(ChatLog).children[0]
            startup_text = renderable_plain(startup)
            self.assertIn(VERSION, startup_text)
            self.assertIn(blocky_wordmark().splitlines()[-1].rstrip(), startup_text)
            self.assertIn(HINTS, startup_text)

    async def test_new_chat_button_switches_to_fresh_saved_session(self) -> None:
        """New Chat starts a saved session while History stays collapsed."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / "sessions")
            old_session = store.new(session_id="thread-1", workspace=workspace)
            old_session["turns"] = 2
            old_session["events"] = [{"type": "user", "text": "keep me"}]
            store.save(old_session)
            old_path = store.path("thread-1")
            saved_session = store.read(old_path)
            launch_options = LaunchOptions(llm_direct=True)
            app = make_app(
                workspace=workspace,
                session=old_session,
                store=store,
                config={"llm_direct": True},
                launch_options=launch_options,
            )

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                runtime_snapshot = app.runtime_snapshot
                sidebar = app.query_one("#session-sidebar")
                rail = app.query_one("#navigation-rail")
                new_chat = rail.query_one("#new-chat", Button)
                self.assertFalse(sidebar.display)
                self.assertTrue(new_chat.display)
                self.assertIn("keep me", compositor_plain(app))

                self.assertTrue(await pilot.click(new_chat))
                await wait_until(lambda: app.core_session.id != "thread-1")
                await wait_until(lambda: app.query_one(PromptBox).has_focus)

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertEqual(store.read(old_path), saved_session)
                self.assertCountEqual(store.session_paths(), [old_path, store.path(app.core_session.id)])
                self.assertEqual(app.core_session.record["turns"], 0)
                self.assertEqual(app.core_session.record["events"], [])
                self.assertIn("started new chat", rendered)
                self.assertNotIn("keep me", rendered)
                self.assertTrue(app.history_collapsed)
                self.assertFalse(sidebar.display)
                self.assertEqual(app.sidebar_kind, "history")
                self.assertFalse(list(rail.query(".selected")))
                self.assertIs(app.launch_options, launch_options)
                self.assertTrue(app.application.config["llm_direct"])
                self.assertIs(app.runtime_snapshot, runtime_snapshot)
                self.assertTrue(app.runtime_snapshot.direct_effective)

                await pilot.click("#rail-chat")
                await pilot.pause()
                self.assertCountEqual(
                    [row.session_id for row in sidebar.query(SessionItem)],
                    ["thread-1", app.core_session.id],
                )

    async def test_new_chat_keeps_an_open_sidebar_visible_and_selected(self) -> None:
        for rail_id, kind in (("rail-chat", "history"), ("rail-files", "files")):
            with self.subTest(sidebar=kind):
                app = make_app()
                async with app.run_test(size=(100, 30)) as pilot:
                    rail = app.query_one("#navigation-rail")
                    sidebar = app.query_one("#session-sidebar")
                    switcher = sidebar.query_one(ContentSwitcher)
                    tab = rail.query_one(f"#{rail_id}", Button)
                    new_chat = rail.query_one("#new-chat", Button)
                    await pilot.click(tab)
                    self.assertTrue(sidebar.display)
                    self.assertTrue(new_chat.display)
                    self.assertEqual(list(rail.query(".selected")), [tab])

                    self.assertTrue(await pilot.click(new_chat))
                    await wait_until(lambda: app.core_session.id == "new-thread-1")

                    self.assertFalse(app.history_collapsed)
                    self.assertTrue(sidebar.display)
                    self.assertEqual(app.sidebar_kind, kind)
                    self.assertEqual(switcher.current, f"{kind}-panel")
                    self.assertEqual(list(rail.query(".selected")), [tab])

    async def test_new_chat_command_uses_same_session_switch(self) -> None:
        """The slash command should create a blank saved session like the rail action."""
        store = FakeStore()
        app = make_app(store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/new-chat"))
            await wait_until(lambda: app.core_session.record["id"] == "new-thread-1")

            self.assertEqual(app.core_session.record["turns"], 0)
            self.assertEqual(app.core_session.record["events"], [])
            self.assertEqual(store.new_sessions, 1)

    async def test_new_chat_is_blocked_while_busy(self) -> None:
        """Starting a new chat should wait until the active turn finishes."""
        store = FakeStore()
        app = make_app(store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.notify = Mock()  # type: ignore[method-assign]
            before = len(app.query_one(ChatLog).children)
            app.busy = True
            await pilot.pause()

            new_chat = app.query_one("#new-chat", Button)
            self.assertTrue(new_chat.disabled)
            await pilot.click(new_chat)
            app.notify.assert_not_called()
            handled = await app._handle_new_chat()
            await pilot.pause()

            self.assertTrue(handled)
            self.assertEqual(app.core_session.record["id"], "thread-1")
            self.assertEqual(store.new_sessions, 0)
            self.assertEqual(len(app.query_one(ChatLog).children), before)
            self.assertTrue(app.query_one("#model-trigger-main", Button).disabled)
            self.assertTrue(app.query_one(SessionHistory).disabled)
            app.notify.assert_called_once()

    async def test_busy_new_chat_slash_uses_toast_without_transcript_output(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.notify = Mock()  # type: ignore[method-assign]
            prompt = app.query_one(PromptBox)
            before = len(app.query_one(ChatLog).children)
            app.busy = True
            await app.submit_prompt(PromptBox.Submitted(prompt, "/new-chat"))
            await pilot.pause()

            self.assertEqual(len(app.query_one(ChatLog).children), before)
            self.assertEqual(app.notify.call_args.kwargs["title"], "MIRA is busy")

    async def test_disabled_model_button_does_not_dispatch_or_pollute_stream(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app._run_settings_command = AsyncMock()  # type: ignore[method-assign]
            before = len(app.query_one(ChatLog).children)
            app.busy = True
            await pilot.pause()

            await pilot.click("#model-trigger-main")
            await pilot.pause()

            app._run_settings_command.assert_not_awaited()
            self.assertEqual(len(app.query_one(ChatLog).children), before)

    async def test_open_settings_mutations_disable_while_busy(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            app._handle_settings_command()
            await wait_until(
                lambda: len(app.query("#settings-toggle-git-git_protection")) == 1
            )
            panel = app.query_one(SettingsPanel)
            toggle = panel.query_one("#settings-toggle-git-git_protection", Button)
            reload_button = panel.query_one("#settings-reload-runtime", Button)

            app.busy = True
            await pilot.pause()
            self.assertTrue(toggle.disabled)
            self.assertTrue(reload_button.disabled)

            app.busy = False
            await pilot.pause()
            self.assertFalse(toggle.disabled)
            self.assertFalse(reload_button.disabled)

    async def test_settings_policy_scrollers_use_mcp_scrollbar_palette(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 35)):
            app._handle_settings_command("access")
            await wait_until(lambda: len(app.query("#settings-access-detail")) == 1)
            for selector in ("#settings-access-landing", "#settings-access-detail"):
                scroller = app.query_one(selector, VerticalScroll)
                self.assertEqual(scroller.styles.scrollbar_color, Color.parse("#5bb8b1"))
                self.assertEqual(
                    scroller.styles.scrollbar_background,
                    Color.parse("#122023"),
                )
                self.assertEqual(scroller.styles.scrollbar_gutter, "stable")

    async def test_session_switch_reuses_effective_config_and_launch_options(self) -> None:
        """Loading another conversation should retain process-local direct mode."""
        launch_options = LaunchOptions(llm_direct=True)
        effective_config = {"settings": {}, "llm_direct": True}

        app = make_app(
            config=effective_config,
            launch_options=launch_options,
        )

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await app._load_session("thread-2")
            await pilot.pause()

        self.assertEqual(app.core_session.record["id"], "thread-2")
        self.assertEqual(app.core_session.agent, "agent")
        self.assertEqual(app.core_session.plan_agent, "plan-agent")
        self.assertIs(app.launch_options, launch_options)
        self.assertTrue(app.application.config["llm_direct"])
        self.assertTrue(app.runtime_snapshot.direct_effective)
        self.assertTrue(app.runtime_snapshot.direct_requested)

    async def test_history_sidebar_collapses_to_permanent_rail_and_restores(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 24)) as pilot:
            sidebar = app.query_one("#session-sidebar")
            rail = app.query_one("#navigation-rail")
            self.assertTrue(app.history_collapsed)
            self.assertFalse(sidebar.display)
            self.assertTrue(rail.display)
            self.assertEqual(rail.region.width, 9)
            await pilot.click("#rail-chat")
            self.assertFalse(app.history_collapsed)
            self.assertTrue(sidebar.display)
            self.assertEqual(sidebar.region.width, 42)
            header = sidebar.query_one("#session-sidebar-header")
            self.assertEqual([child.id for child in header.children if child.display],
                             ["session-sidebar-title", "history-collapse"])
            self.assertFalse(list(sidebar.query("#new-chat")))
            collapse = header.query_one("#history-collapse", Button)
            count = header.query_one("#team-member-count", Static)
            for width in (36, 44):
                app.sidebar_width = width
                app._sync_sidebar_visibility()
                await pilot.pause()
                header_region = header.region
                padding = header.styles.padding
                for rail_id in ("rail-team", "rail-files", "rail-chat"):
                    with self.subTest(sidebar_width=width, rail=rail_id):
                        await pilot.click(f"#{rail_id}")
                        await pilot.pause()
                        self.assertEqual(sidebar.region.width, width)
                        self.assertEqual(sidebar.region.right - collapse.region.right, 2)
                        self.assertEqual(collapse.region.y - sidebar.region.y, 1)
                        self.assertEqual((collapse.region.width, collapse.region.height), (3, 1))
                        self.assertEqual(header.region, header_region)
                        self.assertEqual(header.styles.padding, padding)
                        self.assertEqual(count.display, rail_id == "rail-team")
                        if count.display:
                            self.assertEqual(count.region.right + 1, collapse.region.x)
                            self.assertEqual(count.region.y, collapse.region.y)
                            self.assertEqual(count.styles.content_align_horizontal, "right")
            collapse.press()
            await pilot.pause()
            self.assertTrue(app.history_collapsed)
            self.assertFalse(sidebar.display)
            self.assertTrue(rail.display)
            self.assertTrue(app.query_one(PromptBox).has_focus)
    async def test_session_row_actions_keep_four_line_geometry_and_do_not_switch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SessionStore(root / "sessions")
            current = store.new(session_id="current", workspace=root)
            current["updated_at"] = "2026-09-08T01:00:00+00:00"
            current["events"] = [
                {
                    "type": "user",
                    "text": "sorry i mean use mcp__github __delete_repository",
                }
            ]
            store.save_metadata(current)
            other = store.new(session_id="other", workspace=root)
            other["updated_at"] = "2026-09-08T02:00:00+00:00"
            other["events"] = [
                {
                    "type": "user",
                    "text": "a deliberately long preview title for the action row",
                }
            ]
            store.save_metadata(other)
            original_updated_at = other["updated_at"]
            app = make_app(workspace=root, session=current, store=store)

            async with app.run_test(size=(120, 24)) as pilot:
                await pilot.click("#rail-chat")
                sidebar = app.query_one("#session-sidebar")
                app.drag_width("sidebar", sidebar.region.x)
                await pilot.pause()
                self.assertEqual(sidebar.region.width, 36)
                app._load_session = AsyncMock()  # type: ignore[method-assign]
                item = next(
                    row for row in app.query(SessionItem) if row.session_id == "other"
                )
                label = item.query_one(".session-label", Static)
                content_switcher = item.query_one(
                    ".session-content-switcher",
                    ContentSwitcher,
                )
                actions = item.query_one(".session-actions")
                pin = item.query_one(".session-pin-action", Button)
                menu = item.query_one(".session-menu-action", Button)

                self.assertEqual(item.region.height, 4)
                sessions = app.query_one("#sessions")
                self.assertEqual(sessions.styles.padding.left, 0)
                self.assertEqual(sessions.styles.padding.right, 0)
                self.assertEqual(item.region.x, sessions.content_region.x)
                self.assertEqual(item.region.right, sessions.scrollable_content_region.right)
                self.assertEqual(content_switcher.region.width, label.region.width)
                self.assertEqual(content_switcher.region.height, 4)
                self.assertEqual(label.region.width, item.content_region.width - 5)
                self.assertEqual(actions.region.width, 3)
                self.assertEqual(actions.region.x - label.region.right, 2)
                self.assertEqual(pin.region.width, 3)
                self.assertEqual(menu.region.width, 3)
                self.assertEqual(pin.region.right, menu.region.right)
                self.assertEqual(menu.region.y, pin.region.y + 1)
                self.assertEqual(pin.styles.line_pad, 0)
                self.assertEqual(menu.styles.line_pad, 0)
                self.assertFalse(pin.can_focus)
                self.assertFalse(menu.can_focus)
                self.assertEqual(pin.render_line(0).text, "[!]")
                self.assertEqual(menu.render_line(0).text, "...")
                active_item = next(
                    row for row in app.query(SessionItem) if row.session_id == "current"
                )
                active_label = active_item.query_one(".session-label", Static)
                active_actions = active_item.query_one(".session-actions")
                active_pin = active_item.query_one(".session-pin-action", Button)
                active_menu = active_item.query_one(".session-menu-action", Button)
                self.assertEqual(active_label.region.width, active_item.content_region.width - 5)
                self.assertEqual(active_actions.region.x - active_label.region.right, 2)
                self.assertEqual(active_pin.region.right, pin.region.right)
                self.assertEqual(active_menu.region.right, menu.region.right)
                self.assertEqual(active_pin.render_line(0).text, "[!]")
                self.assertEqual(active_menu.render_line(0).text, "...")
                active_lines = [
                    active_label.render_line(row).text.rstrip() for row in range(4)
                ]
                self.assertEqual(
                    active_lines,
                    session_label(current, width=active_label.region.width, pad_preview=True).splitlines(),
                )
                lines = renderable_plain(label).splitlines()
                self.assertEqual(len(lines), 4)
                self.assertEqual(lines[2:], session_label(other).splitlines()[-2:])
                self.assertTrue(all(len(line) <= label.region.width for line in lines[:2]))
                self.assertEqual(pin.label.plain, "[!]")
                self.assertEqual(menu.label.plain, "...")
                self.assertEqual(pin.styles.color, Color.parse("#b8c1c7"))

                narrow_width = label.region.width
                app.drag_width("sidebar", sidebar.region.x + 100)
                await pilot.pause()
                self.assertEqual(sidebar.region.width, 66)
                self.assertGreater(label.region.width, narrow_width)
                await wait_until(lambda: renderable_plain(label) == session_label(
                    other, width=label.region.width, pad_preview=True,
                ))
                self.assertEqual(renderable_plain(label), session_label(
                    other, width=label.region.width, pad_preview=True,
                ))
                app.drag_width("sidebar", sidebar.region.x)
                await pilot.pause()
                self.assertEqual(label.region.width, narrow_width)

                await pilot.click(".session-pin-action")
                await pilot.pause()
                app._load_session.assert_not_awaited()
                pinned = next(
                    row for row in app.query(SessionItem) if row.session_id == "other"
                )
                pinned_button = pinned.query_one(".session-pin-action", Button)
                self.assertEqual(pinned_button.label.plain, "[!]")
                self.assertTrue(pinned_button.has_class("pinned"))
                self.assertEqual(pinned_button.styles.color, Color.parse("#d2a957"))
                self.assertEqual(store.read(store.path("other"))["updated_at"], original_updated_at)
                await wait_until(lambda: app.query_one(PromptBox).has_focus)

                menu_anchor_x = pinned.region.right
                menu_anchor_y = pinned.region.y
                pinned.query_one(".session-menu-action", Button).press()
                await wait_until(
                    lambda: isinstance(app.screen, SessionActionMenuScreen)
                    and len(app.screen.query(OptionList)) == 1
                )
                popup = app.screen.query_one("#session-action-popup")
                await wait_until(lambda: popup.region.x == menu_anchor_x)
                self.assertEqual(popup.region.y, menu_anchor_y)
                self.assertEqual(
                    option_list_plain(app.screen.query_one(OptionList)).splitlines(),
                    ["Rename", "Unpin", "Delete", "Cancel"],
                )
                await pilot.press("escape")
                await wait_until(lambda: not isinstance(app.screen, SessionActionMenuScreen))
                await wait_until(lambda: app.query_one(PromptBox).has_focus)

                pinned.query_one(".session-menu-action", Button).press()
                await wait_until(lambda: isinstance(app.screen, SessionActionMenuScreen))
                await pilot.press("end", "enter")
                await wait_until(lambda: not isinstance(app.screen, SessionActionMenuScreen))
                await wait_until(lambda: app.query_one(PromptBox).has_focus)
                self.assertTrue(store.read(store.path("other"))["pinned"])

                pinned_button.press()
                await wait_until(lambda: not store.read(store.path("other"))["pinned"])
                restored = session_records(make_app(store=store).application.list_sessions())
                self.assertFalse(store.read(store.path("other"))["pinned"])
                self.assertEqual(store.read(store.path("other"))["updated_at"], original_updated_at)
                self.assertEqual([record["id"] for record in restored], ["other", "current"])

    async def test_session_menu_renames_inline_and_blank_restores_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SessionStore(root / "sessions")
            current = store.new(session_id="current", workspace=root)
            current["updated_at"] = "2026-09-08T01:00:00+00:00"
            store.save_metadata(current)
            other = store.new(session_id="other", workspace=root)
            other["updated_at"] = "2026-09-08T02:00:00+00:00"
            other["events"] = [{"type": "user", "text": "automatic fallback title"}]
            store.save_metadata(other)
            original_updated_at = other["updated_at"]
            app = make_app(workspace=root, session=current, store=store)

            async with app.run_test(size=(100, 24)) as pilot:
                await pilot.click("#rail-chat")
                sidebar = app.query_one("#session-sidebar")
                app.drag_width("sidebar", sidebar.region.x)
                await pilot.pause()
                app._load_session = AsyncMock()  # type: ignore[method-assign]
                item = next(row for row in app.query(SessionItem) if row.session_id == "other")
                switcher = item.query_one(".session-content-switcher", ContentSwitcher)
                self.assertEqual(switcher.current, "session-preview")
                await pilot.click(".session-menu-action")
                await wait_until(lambda: isinstance(app.screen, SessionActionMenuScreen))
                self.assertEqual(
                    option_list_plain(app.screen.query_one(OptionList)).splitlines(),
                    ["Rename", "Pin", "Delete", "Cancel"],
                )
                await pilot.press("enter")
                await wait_until(
                    lambda: len(app.query(".session-rename-input")) > 0
                    and app.query(".session-rename-input").first(Input).has_focus
                )
                editor = app.query(".session-rename-input").first(Input)
                self.assertEqual(sidebar.region.width, 36)
                self.assertLessEqual(editor.region.right, item.query_one(".session-actions").region.x)
                self.assertEqual(switcher.current, "session-rename")
                self.assertEqual(editor.value, "automatic fallback title")
                editor.value = "  My custom chat  "
                await pilot.press("enter")
                await pilot.pause()

                saved = store.read(store.path("other"))
                self.assertEqual(saved["custom_title"], "My custom chat")
                self.assertEqual(saved["updated_at"], original_updated_at)
                item = next(row for row in app.query(SessionItem) if row.session_id == "other")
                self.assertEqual(
                    item.query_one(".session-content-switcher", ContentSwitcher).current,
                    "session-preview",
                )
                self.assertIn("My custom chat", renderable_plain(item.query_one(".session-label")))
                app._load_session.assert_not_awaited()

                item.query_one(".session-menu-action", Button).press()
                await wait_until(lambda: isinstance(app.screen, SessionActionMenuScreen))
                await pilot.press("enter")
                await wait_until(lambda: app.query(".session-rename-input").first(Input).has_focus)
                editor = app.query(".session-rename-input").first(Input)
                editor.value = "   "
                await pilot.press("enter")
                await pilot.pause()

                saved = store.read(store.path("other"))
                self.assertEqual(saved["custom_title"], "")
                item = next(row for row in app.query(SessionItem) if row.session_id == "other")
                self.assertEqual(
                    item.query_one(".session-content-switcher", ContentSwitcher).current,
                    "session-preview",
                )
                self.assertIn(
                    "automatic fallback title",
                    renderable_plain(item.query_one(".session-label")),
                )

    async def test_inline_rename_escape_cancels_without_persisting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SessionStore(root / "sessions")
            current = store.new(session_id="current", workspace=root)
            current["custom_title"] = "Keep this title"
            store.save_metadata(current)
            app = make_app(workspace=root, session=current, store=store)

            async with app.run_test(size=(100, 24)) as pilot:
                await pilot.pause()
                item = app.query_one(SessionItem)
                switcher = item.query_one(".session-content-switcher", ContentSwitcher)
                self.assertEqual(switcher.current, "session-preview")
                item.begin_rename()
                await wait_until(lambda: item.query_one(Input).has_focus)
                self.assertEqual(switcher.current, "session-rename")
                item.query_one(Input).value = "Discard this title"
                await pilot.press("escape")
                await pilot.pause()

                self.assertEqual(switcher.current, "session-preview")
                self.assertEqual(
                    store.read(store.path("current"))["custom_title"],
                    "Keep this title",
                )

    async def test_delete_history_session_handles_other_and_current_chat(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SessionStore(root / "sessions")
            current = store.new(session_id="current", workspace=root)
            current["updated_at"] = "2026-09-08T02:00:00+00:00"
            store.save_metadata(current)
            other = store.new(session_id="other", workspace=root)
            other["updated_at"] = "2026-09-08T01:00:00+00:00"
            store.save_metadata(other)
            app = make_app(workspace=root, session=current, store=store)

            async with app.run_test(size=(100, 24)) as pilot:
                await pilot.pause()
                app._prompt_choice = AsyncMock(return_value="o")  # type: ignore[method-assign]
                other_item = next(
                    row for row in app.query(SessionItem) if row.session_id == "other"
                )
                await app._delete_history_session(other_item)
                await pilot.pause()
                self.assertFalse(store.path("other").exists())
                self.assertEqual(app.core_session.record["id"], "current")

                current_item = next(
                    row for row in app.query(SessionItem) if row.session_id == "current"
                )
                await app._delete_history_session(current_item)
                await pilot.pause()
                self.assertFalse(store.path("current").exists())
                self.assertNotEqual(app.core_session.record["id"], "current")
                self.assertTrue(store.path(str(app.core_session.record["id"])).exists())
                self.assertEqual(app._prompt_choice.await_count, 2)

    async def test_narrow_window_uses_original_responsive_sidebar_behavior(self) -> None:
        """An uncollapsed sidebar still auto-hides at the original narrow threshold."""
        app = make_app()

        async with app.run_test(size=(50, 20)) as pilot:
            await pilot.pause()

            self.assertFalse(app.query_one("#session-sidebar").display)
            self.assertTrue(app.query_one("#navigation-rail").display)
            self.assertGreater(app.query_one(PromptBox).region.width, 0)
            goal = goal_artifact(
                goal_id="goal-narrow",
                title="Narrow Goal",
                objective="Keep status visible.",
                success_criteria="- Status remains visible.",
                rubric_enabled=False,
                rubric_iterations=3,
            )
            app.core_session.record["current_goal"] = goal
            app.core_session.mode["current_goal"] = goal
            app._refresh_session_view()
            app._sync_artifact_button()
            await pilot.pause()

            self.assertFalse(app.query_one("#artifact-status-button", Button).display)
            status = renderable_plain(app.query_one(StatusBar))
            self.assertIn("MIRA | ACT |", status)
            self.assertIn("Ctx", status)

    async def test_prompt_submission_runs_turn_and_restores_focus(self) -> None:
        """Submitting prompt text should run the turn helper and refocus input."""
        app = make_app()
        calls: list[str] = []

        async def fake_run_user_turn(**kwargs: Any) -> None:
            calls.append(kwargs["text"])
            kwargs["frontend"].renderer.text_delta("done")

        with patch("core.application.session.run_user_turn", fake_run_user_turn):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                prompt.focus()

                await app.submit_prompt(PromptBox.Submitted(prompt, "hello\nsecond line"))
                await pilot.pause()

                self.assertEqual(calls, ["hello\nsecond line"])
                self.assertFalse(prompt.disabled)
                self.assertTrue(prompt.has_focus)

    async def test_chat_log_follows_transcript_updates_at_bottom(self) -> None:
        """New and updated output should keep an active transcript at its exact end."""
        app = make_app()

        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            fill_scrollable_chat(chat)
            await wait_until(lambda: chat.is_vertical_scroll_end)

            self.assertGreater(chat.max_scroll_y, 0)
            self.assertTrue(chat.follow_tail)
            self.assertTrue(chat.is_vertical_scroll_end)

            app.text_delta("streaming line")
            await wait_until(lambda: chat.is_vertical_scroll_end)
            self.assertTrue(chat.is_vertical_scroll_end)

            app.text_delta("\nupdated line")
            await wait_until(lambda: chat.is_vertical_scroll_end)
            self.assertTrue(chat.is_vertical_scroll_end)

    async def test_history_toggle_does_not_steal_interrupt_focus(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(
                app.ask_user(
                    {"type": "ask_user", "question": "Choose", "options": ["One"]}
                )
            )
            await wait_until(lambda: app.query_one(PromptPanel).active)
            await wait_until(lambda: getattr(app.focused, "id", None) == "prompt-choice-0")
            interrupt_focus = app.focused

            app.query_one("#history-collapse", Button).press()
            await pilot.pause()
            await wait_until(
                lambda: getattr(app.focused, "id", None) == interrupt_focus.id
            )
            self.assertEqual(getattr(app.focused, "id", None), interrupt_focus.id)
            self.assertTrue(app.focused.has_focus)

            await pilot.press("1")
            self.assertEqual(await task, "One")

    async def test_fixed_subagent_panel_preserves_chat_tail_scroll(self) -> None:
        """Showing and updating the fixed panel should preserve the transcript tail."""
        app = make_app()

        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            panel = app.query_one(SubagentsPanel)
            fill_scrollable_chat(chat)
            await pilot.pause()
            await wait_until(lambda: chat.max_scroll_y > 0 and chat.follow_tail and chat.is_vertical_scroll_end)
            initial_height = chat.region.height

            heights: list[int] = []
            for index in range(8):
                app.eval_subagent_started(
                    f"general-purpose [task-{index}]",
                    f"task {index}",
                    eval_id="eval-resize",
                    row_id=f"row-{index}",
                )
                await pilot.pause()
                await wait_until(lambda: chat.region.height < initial_height and chat.is_vertical_scroll_end)
                heights.append(chat.region.height)
                self.assertTrue(chat.follow_tail)
                self.assertTrue(chat.is_vertical_scroll_end)
                self.assertEqual(chat.scroll_y, chat.max_scroll_y)

            self.assertTrue(panel.display)
            self.assertLess(heights[-1], initial_height)
            self.assertEqual(len(set(heights)), 1)

    async def test_chat_follows_a_smaller_viewport_without_a_resize_event(self) -> None:
        app = make_app()
        async with app.run_test(size=(80, 24)) as pilot:
            chat = app.query_one(ChatLog)
            fill_scrollable_chat(chat)
            await pilot.pause()
            await wait_until(lambda: chat.max_scroll_y > 0 and chat.is_vertical_scroll_end)
            before = chat.max_scroll_y
            with patch.object(ChatLog, "on_resize", lambda self, event: None):
                app.eval_subagent_started("general-purpose", "review", eval_id="eval", row_id="row")
                await wait_until(lambda: chat.max_scroll_y > before and chat.is_vertical_scroll_end)
                self.assertTrue(chat.follow_tail)
                chat.focus()
                await wait_until(lambda: app.focused is chat)
                await pilot.press("up")
                await wait_until(lambda: not chat.follow_tail and not chat.is_vertical_scroll_end)

    async def test_subagent_panel_resize_preserves_paused_chat_scroll(self) -> None:
        """Panel layout changes should not override an intentional scroll pause."""
        app = make_app()

        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            panel = app.query_one(SubagentsPanel)
            fill_scrollable_chat(chat)
            await pilot.pause()
            await wait_until(lambda: chat.max_scroll_y > 0 and chat.follow_tail and chat.is_vertical_scroll_end)

            for index in range(2):
                app.eval_subagent_started(
                    f"general-purpose [task-{index}]",
                    f"task {index}",
                    eval_id="eval-paused",
                    row_id=f"row-{index}",
                )
            await pilot.pause(0.1)
            await wait_until(lambda: chat.is_vertical_scroll_end)

            chat.focus()
            await wait_until(lambda: app.focused is chat)
            await pilot.press("up")
            await wait_until(lambda: not chat.follow_tail and not chat.is_vertical_scroll_end)
            await pilot.pause(0.2)
            paused_scroll_y = chat.scroll_y
            initial_height = chat.region.height

            for index in range(2, 8):
                app.eval_subagent_started(
                    f"general-purpose [task-{index}]",
                    f"task {index}",
                    eval_id="eval-paused",
                    row_id=f"row-{index}",
                )
                await pilot.pause(0.1)

            self.assertEqual(chat.region.height, initial_height)
            self.assertFalse(chat.follow_tail)
            self.assertEqual(chat.scroll_y, paused_scroll_y)

            panel.set_expanded(False)
            await pilot.pause(0.1)
            collapsed_scroll_y = chat.scroll_y
            self.assertFalse(chat.follow_tail)

            panel.set_expanded(True)
            await pilot.pause(0.1)
            self.assertFalse(chat.follow_tail)
            self.assertEqual(chat.scroll_y, collapsed_scroll_y)

    async def test_chat_log_pauses_active_updates_until_user_returns_to_bottom(self) -> None:
        """Manual scrolling should pause every routine transcript scroll until End."""
        app = make_app()

        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            fill_scrollable_chat(chat)
            await wait_until(lambda: chat.is_vertical_scroll_end)
            chat.focus()

            await pilot.press("up")
            await pilot.pause()
            self.assertFalse(chat.follow_tail)
            self.assertFalse(chat.is_vertical_scroll_end)
            paused_scroll_y = chat.scroll_y

            chat.show_waiting()
            await pilot.pause()
            chat.tick_waiting()
            app.text_delta("streaming")
            app.text_delta(" update")
            app.tool_call("read_file", {"path": "README.md"}, call_id="call-scroll")
            await pilot.pause(0.1)

            self.assertFalse(chat.follow_tail)
            self.assertEqual(chat.scroll_y, paused_scroll_y)

            await pilot.press("end")
            await wait_until(lambda: chat.is_vertical_scroll_end)
            self.assertTrue(chat.follow_tail)
            self.assertTrue(chat.is_vertical_scroll_end)

            app.system_message("new tail output")
            await wait_until(lambda: chat.is_vertical_scroll_end)
            self.assertTrue(chat.is_vertical_scroll_end)

    async def test_prompt_submission_resumes_paused_chat_tail(self) -> None:
        """A normal submitted prompt should intentionally override paused scrolling."""
        app = make_app()
        calls: list[str] = []

        async def fake_run_user_turn(**kwargs: Any) -> None:
            calls.append(kwargs["text"])
            kwargs["renderer"].text_delta("done")

        with patch("core.application.session.run_user_turn", fake_run_user_turn):
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                chat = app.query_one(ChatLog)
                fill_scrollable_chat(chat)
                await wait_until(lambda: chat.is_vertical_scroll_end)
                chat.focus()
                await pilot.press("up")
                await pilot.pause()
                self.assertFalse(chat.follow_tail)

                prompt = app.query_one(PromptBox)
                prompt.value = "hello"
                prompt.focus()
                await pilot.press("enter")
                await wait_until(lambda: calls == ["hello"])
                await wait_until(lambda: chat.is_vertical_scroll_end)

                self.assertTrue(chat.follow_tail)
                self.assertTrue(chat.is_vertical_scroll_end)

    async def test_prompt_submission_refreshes_status_after_live_usage(self) -> None:
        """Live usage updates should redraw the mounted status bar immediately."""
        app = make_app()

        async def fake_run_user_turn(**kwargs: Any) -> None:
            kwargs["session"]["dashboard"]["tokens"]["in"] += 100
            kwargs["session"]["dashboard"]["tokens"]["out"] += 20
            kwargs["renderer"].usage_updated()

        with patch("core.application.session.run_user_turn", fake_run_user_turn):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "hello"))
                await pilot.pause()

                telemetry = renderable_plain(app.query_one("#telemetry-values", Static))
                self.assertIn("In 45.3k Out 13.0k", telemetry)

    async def test_turn_failure_shows_error_report_path(self) -> None:
        """Suppressed TUI turn errors should show the generated report path."""
        app = make_app()

        async def fake_run_user_turn(**kwargs: Any) -> None:
            raise RuntimeError("turn boom")

        with (
            patch("core.application.session.run_user_turn", fake_run_user_turn),
            patch("ui.textual.app.write_error_report", return_value=Path("turn-report.txt")) as report,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                await app.submit_prompt(PromptBox.Submitted(app.query_one(PromptBox), "hello"))
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("error: turn boom", rendered)
                self.assertIn("error report: turn-report.txt", rendered)
                report.assert_called_once()
                self.assertEqual(report.call_args.kwargs["source"], "tui.turn")
                self.assertEqual(report.call_args.kwargs["session_id"], "thread-1")

    async def test_plan_turn_failure_shows_error_report_path(self) -> None:
        """Approved-plan turn errors should show the generated report path."""
        app = make_app()

        async def fake_run_user_turn(**kwargs: Any) -> None:
            raise RuntimeError("plan boom")

        with (
            patch("core.application.session.run_user_turn", fake_run_user_turn),
            patch("ui.textual.app.write_error_report", return_value=Path("plan-report.txt")) as report,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                await app._run_turn_for_plan({"title": "Build It"})
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("error: plan boom", rendered)
                self.assertIn("error report: plan-report.txt", rendered)
                self.assertEqual(report.call_args.kwargs["source"], "tui.plan_turn")

    async def test_plan_revision_failure_shows_error_report_path(self) -> None:
        """Plan-revision errors should show the generated report path."""
        app = make_app()

        async def fake_run_user_turn(**kwargs: Any) -> None:
            raise RuntimeError("revision boom")

        with (
            patch("core.application.session.run_user_turn", fake_run_user_turn),
            patch("ui.textual.app.write_error_report", return_value=Path("revision-report.txt")) as report,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                value = plan_artifact(plan_id="revise", title="Revise It", objective="Revise the work.",
                    context_and_constraints="Preserve behavior.", key_changes=["Revise."], test_plan=["Check."], assumptions=["None."],
                    success_criteria="- Done", rubric_enabled=False, rubric_iterations=1)
                app.core_session.record["current_plan"] = value
                with patch("core.application.session.synchronize_conversation", AsyncMock()):
                    await app._run_turn_for_plan_revision(value, "more tests")
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("error: revision boom", rendered)
                self.assertIn("error report: revision-report.txt", rendered)
                self.assertEqual(report.call_args.kwargs["source"], "tui.plan_revision")

    async def test_startup_failure_shows_error_report_path(self) -> None:
        app = MiraApp(workspace=Path("."), config={})
        with (
            patch("ui.textual.app.MiraApplication.start", AsyncMock(side_effect=RuntimeError("startup boom"))),
            patch("ui.textual.app.write_error_report", return_value=Path("startup-report.txt")) as report,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await wait_until(lambda: app.status_state == "error")
                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("startup error: startup boom", rendered)
                self.assertIn("error report: startup-report.txt", rendered)
                self.assertEqual(report.call_args.kwargs["source"], "tui.startup")
                self.assertIsNone(report.call_args.kwargs["session_id"])
                self.assertFalse(app.ready)


    async def test_startup_error_accepts_full_runtime_retry_but_rejects_model_work(self) -> None:
        fixture = make_app(session={"id": "thread-recovered", "workspace": ".", "turns": 0, "events": []})
        fixture.application.open_session = AsyncMock(return_value=fixture.core_session)
        app = MiraApp(workspace=Path("."), config={})
        with (
            patch("ui.textual.app.MiraApplication.start", AsyncMock(side_effect=[RuntimeError("startup boom"), fixture.application])) as start,
            patch("ui.textual.app.write_error_report", return_value=Path("startup-report.txt")),
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await wait_until(lambda: app.status_state == "error")
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "do model work"))
                self.assertFalse(app.ready)
                self.assertEqual(app.status_state, "error")
                await app.submit_prompt(PromptBox.Submitted(prompt, "/reload-runtime"))
                await wait_until(lambda: app.ready)
                self.assertEqual(start.await_count, 2)
                self.assertEqual(app.core_session.id, "thread-recovered")
                self.assertFalse(prompt.disabled)


    async def test_session_load_failure_shows_error_report_path(self) -> None:
        """Session-switch failures should show the generated report path."""
        app = make_app()

        with patch("ui.textual.app.write_error_report", return_value=Path("load-report.txt")) as report:
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                with patch.object(
                    app.application,
                    "open_session",
                    new=AsyncMock(side_effect=RuntimeError("load boom")),
                ):
                    await app._load_session("thread-2")
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("session load error: load boom", rendered)
                self.assertIn("error report: load-report.txt", rendered)
                self.assertEqual(report.call_args.kwargs["source"], "tui.session_load")
                self.assertEqual(report.call_args.kwargs["session_id"], "thread-1")

    async def test_trace_logging_mirrors_visible_tui_activity(self) -> None:
        """Trace mode should log normal TUI renderer activity."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            logger = get_diagnostics_logger()
            old_handlers = list(logger.handlers)
            logger.handlers = []
            try:
                log_path = setup_diagnostics_logging(workspace)
                app = make_app(workspace=workspace)
                app.trace = TraceStream(logger, output_chars=80)

                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()

                    app.user_message("hello trace")
                    app.text_delta("assistant ")
                    app.text_delta("hello")
                    app.reasoning_delta("hidden thinking")
                    app.tool_call("read_file", {"path": "README.md"})
                    app.tool_result("read_file", "content" * 30)
                    app.system_message("bad thing", kind="error")
                    app.subagent_started("worker", "do a thing")
                    app.subagent_finished("worker", "done")
                    await pilot.pause()

                content = log_path.read_text(encoding="utf-8")
                self.assertIn("user:\nhello trace", content)
                self.assertIn("assistant:\nassistant hello", content)
                self.assertIn("read_file:\nargs:", content)
                self.assertIn("read_file output: content", content)
                self.assertIn("error:\nbad thing", content)
                self.assertIn("subagent - worker:\nrequest: do a thing", content)
                self.assertIn("subagent - worker:\ndone", content)
                self.assertIn("truncated", content)
                self.assertIn("thinking:\nhidden thinking", content)
            finally:
                for handler in logger.handlers:
                    handler.close()
                logger.handlers = old_handlers

    async def test_trace_recovered_tool_result_matches_terminal_callback_order(self) -> None:
        """Recovered tool results should use the same callback order as mira -p."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            logger = get_diagnostics_logger()
            old_handlers = list(logger.handlers)
            logger.handlers = []
            try:
                log_path = setup_diagnostics_logging(workspace)
                app = make_app(workspace=workspace)
                app.trace = TraceStream(logger, output_chars=80)

                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()

                    app.text_delta("final answer")
                    app.model_stream_finished()
                    app.recovered_tool_result("write_todos", "updated todos")
                    app.finish_main()
                    await pilot.pause()

                content = log_path.read_text(encoding="utf-8")
                tool_index = content.index("write_todos output: updated todos")
                assistant_index = content.index("assistant:\nfinal answer")
                self.assertLess(assistant_index, tool_index)
            finally:
                for handler in logger.handlers:
                    handler.close()
                logger.handlers = old_handlers

    async def test_trace_logging_is_silent_without_trace_setup(self) -> None:
        """Normal TUI activity should not create trace logs unless trace mode is configured."""
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            logger = get_diagnostics_logger()
            old_handlers = list(logger.handlers)
            logger.handlers = []
            try:
                app = make_app(workspace=workspace)
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()

                    app.user_message("hello no trace")
                    app.tool_call("read_file", {"path": "README.md"})
                    await pilot.pause()

                self.assertFalse((workspace / ".mira" / "_logs").exists())
            finally:
                for handler in logger.handlers:
                    handler.close()
                logger.handlers = old_handlers

    async def test_waiting_indicator_appears_after_silence_and_hides_on_output(self) -> None:
        """The transient working block should appear only during phase silence."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.busy = True
            app.waiting_started()
            await pilot.pause(0.08)
            first = renderable_plain(app.query_one(ChatLog).children[-1])
            self.assertIn("working...", first)

            app.query_one(ChatLog).tick_waiting()
            await pilot.pause()
            second = renderable_plain(app.query_one(ChatLog).children[-1])
            self.assertIn("working...", second)
            self.assertNotEqual(first, second)

            app.text_delta("hello")
            await pilot.pause()
            blocks = list(app.query_one(ChatLog).children)
            self.assertEqual(renderable_plain(blocks[-1]), "hello")
            self.assertFalse(any("working..." in renderable_plain(block) for block in blocks))

            app.waiting_started()
            await pilot.pause(0.08)
            self.assertFalse(any("working..." in renderable_plain(block) for block in app.query_one(ChatLog).children))

            app.waiting_finished()
            await pilot.pause()
            self.assertFalse(any("working..." in renderable_plain(block) for block in app.query_one(ChatLog).children))
            app.busy = False

    async def test_generic_rearm_preserves_explicit_elapsed_activity(self) -> None:
        """Resuming a formal model stage should not discard its elapsed clock."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            app.waiting_started("Creating plan", immediate=True, elapsed=True)
            chat = app.query_one(ChatLog)
            started_at = chat._waiting_started_at

            app.waiting_started()
            await pilot.pause(0.08)

            activity = renderable_plain(chat.children[-1])
            self.assertIn("Creating plan", activity)
            self.assertIn("elapsed", activity)
            self.assertTrue(chat._waiting_elapsed)
            self.assertEqual(chat._waiting_started_at, started_at)
            app.busy = False

    async def test_delayed_working_uses_elapsed_clock(self) -> None:
        """Ordinary silent model work should expose how long MIRA has waited."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            app.waiting_started()
            await pilot.pause(0.08)

            activity = renderable_plain(app.query_one(ChatLog).children[-1])
            self.assertIn("working...", activity)
            self.assertIn("00:00 elapsed", activity)
            app.busy = False

    async def test_slow_token_generation_does_not_show_working_between_chunks(self) -> None:
        """Once text is streaming, slow token gaps should not re-add working status."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True

            app.waiting_started()
            await pilot.pause(0.08)
            self.assertIn("working...", renderable_plain(app.query_one(ChatLog).children[-1]))

            app.text_delta("h")
            await pilot.pause(0.12)
            app.text_delta("i")
            await pilot.pause()

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("hi", rendered)
            self.assertNotIn("working...", rendered)
            app.busy = False

    async def test_reasoning_stream_silence_does_not_show_working(self) -> None:
        """Slow reasoning token gaps should not re-add the working status."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True

            app.reasoning_delta("I should delegate this.")
            await pilot.pause(0.08)

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("I should delegate this.", rendered)
            self.assertNotIn("working...", rendered)
            app.busy = False

    async def test_whitespace_reasoning_delta_does_not_create_thinking_block(self) -> None:
        """Whitespace-only reasoning should not render an empty thinking block."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            base_count = len(app.query_one(ChatLog).children)
            app.reasoning_delta("   \n")
            await pilot.pause()

            self.assertEqual(len(app.query_one(ChatLog).children), base_count)

    async def test_reasoning_delta_preserves_line_break_chunks_after_text(self) -> None:
        """TUI thinking blocks should preserve newline chunks once text exists."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.reasoning_delta("The user wants:")
            app.reasoning_delta("\n")
            app.reasoning_delta("1. Check envs")
            app.reasoning_delta("\n")
            app.reasoning_delta("2. Tell joke")
            await pilot.pause()

            reasoning_blocks = [block for block in app.query_one(ChatLog).children if "reasoning" in block.classes]
            self.assertEqual(len(reasoning_blocks), 1)
            self.assertEqual(renderable_plain(reasoning_blocks[0]), "The user wants:\n1. Check envs\n2. Tell joke")

    async def test_reasoning_starts_new_block_after_intervening_bubbles(self) -> None:
        """Any visible non-reasoning phase should separate thinking blocks."""
        cases = [
            ("assistant", lambda app: app.text_delta("mira text")),
            ("tool draft", lambda app: app.tool_call_delta("read_file", {"path": "README.md"})),
            ("tool call", lambda app: app.tool_call("read_file", {"path": "README.md"}, call_id="call-read")),
            ("delegation draft", lambda app: app.delegation_delta([{"name": "task", "args": {"description": "judge"}}])),
            ("delegation", lambda app: app.delegation_started([{"name": "task", "args": {"description": "judge"}}])),
            ("subagent", lambda app: app.subagent_started("general-purpose", "judge")),
            ("compaction", lambda app: app.compaction_started()),
            ("system", lambda app: app.system_message("status update", kind="status")),
            ("command", lambda app: app.command_output("command output")),
        ]

        for name, action in cases:
            with self.subTest(name=name):
                app = make_app()
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()

                    app.reasoning_delta("first reasoning")
                    action(app)
                    app.reasoning_delta("second reasoning")
                    await pilot.pause()

                    reasoning_blocks = [
                        block for block in app.query_one(ChatLog).children if "reasoning" in block.classes
                    ]

                    self.assertEqual(
                        [renderable_plain(block) for block in reasoning_blocks],
                        ["first reasoning", "second reasoning"],
                    )
    async def test_goal_and_rubric_result_render_as_dedicated_blocks(self) -> None:
        app = make_app()
        goal = goal_artifact(
            goal_id="goal-1", title="Ranked search", objective="Add ranked search.",
            success_criteria="- Results are ranked.\n- Focused tests pass.",
            rubric_enabled=True, rubric_iterations=3,
        )

        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.present_goal(goal, active=True)
            await pilot.pause()

            goal_blocks = list(chat.query(".goal"))
            self.assertEqual(len(goal_blocks), 1)
            goal_text = renderable_plain(goal_blocks[0].query_one(".goal-body", Static))
            self.assertIn("GOAL", goal_text)
            self.assertIn("Objective", goal_text)
            self.assertIn("Success Criteria", goal_text)
            self.assertNotIn("PLAN", goal_text)
            self.assertEqual(len(goal_blocks[0].query(".goal-action")), 4)

            initial_children = len(chat.children)
            projection = RubricEventRenderer(app, 3, grader_model="lmstudio:bonsai", inspections=app.core_session._inspections)
            identity = {"grading_run_id": "grade-1", "iteration": 0}
            projection.handle({"type": "rubric_evaluation_start", **identity})
            await pilot.pause()
            self.assertEqual(len(chat.children), initial_children)

            projection.handle({"type": "rubric_verification_start", **identity})
            projection.handle({"type": "rubric_verification_end", **identity, "succeeded": True})
            projection.handle({"type": "rubric_grading_start", **identity})
            await pilot.pause()
            self.assertEqual(len(chat.children), initial_children + 2)
            verifier_text = renderable_plain(chat.children[-2])
            self.assertIn("verifier", verifier_text.lower())
            self.assertIn("Model: lmstudio:bonsai", verifier_text)
            self.assertIn("Model: lmstudio:bonsai", renderable_plain(chat.children[-1]))

            projection.handle({"type": "rubric_grading_end", **identity, "succeeded": True})
            projection.handle(
                {
                    "type": "rubric_evaluation_end",
                    "grading_run_id": "grade-1",
                    "iteration": 0,
                    "result": "needs_revision",
                    "explanation": "A test is missing.",
                    "criteria": [
                        {"name": "Ranked", "passed": True, "gap": ""},
                        {"name": "Tested", "passed": False, "gap": "No focused test."},
                    ],
                }
            )
            await pilot.pause()

            self.assertEqual(len(chat.children), initial_children + 2)
            rubric_text = renderable_plain(chat.children[-1])
            self.assertIn("pass 1/3", rubric_text)
            self.assertIn("1 of 2 criteria satisfied", rubric_text)
            self.assertIn("✓ Ranked", rubric_text)
            self.assertIn("✗ Tested", rubric_text)
            self.assertIn("No focused test.", rubric_text)
            inspect_buttons = list(chat.query(".rubric-inspect"))
            self.assertEqual(len(inspect_buttons), 2)
            self.assertTrue(all(button.styles.display == "none" for button in inspect_buttons))

    async def test_completed_rubric_rearms_working_indicator_during_next_model_pause(self) -> None:
        """A silent model continuation after grading should remain visibly active."""
        app = make_app()
        app._waiting_delay_seconds = 0

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            app.rubric_evaluation_started("grade-wait", 1, 3)
            app.rubric_evaluation_finished(
                {
                    "grading_run_id": "grade-wait",
                    "iteration": 0,
                    "result": "needs_revision",
                    "criteria": [],
                },
                3,
            )

            await wait_until(lambda: app.query_one(ChatLog)._waiting_block is not None)
            self.assertIn("working...", renderable_plain(app.query_one(ChatLog)._waiting_block))

            app.busy = False
            app.waiting_finished()

    async def test_initial_artifact_implementation_keeps_review_layout_stable(self) -> None:
        """Accepting a provisional artifact must remain tail-anchored while it resolves."""
        for kind, interrupt in (
            ("goal", final_goal_interrupt()),
            ("plan", final_plan_interrupt()),
        ):
            with self.subTest(kind=kind):
                app = make_app()
                app.busy = True
                async with app.run_test(size=(80, 30)) as pilot:
                    chat = app.query_one(ChatLog)
                    fill_scrollable_chat(chat)
                    await wait_until(lambda: chat.max_scroll_y > 0 and chat.is_vertical_scroll_end)
                    tool_name = f"finalize_{kind}"
                    call_id = f"call-{kind}-transition"
                    app.tool_call(tool_name, interrupt, call_id=call_id)
                    task = start_artifact_review(app, kind, interrupt)
                    await wait_until(lambda: app._pending_artifact_review is not None)
                    await pilot.pause()
                    await pilot.pause()
                    bubble = list(chat.query(f".{kind}"))[-1]
                    before = (chat.region.width, bubble.region.width, bubble.region.height)

                    artifact_id = str(app._pending_artifact_review.artifact["id"])
                    await getattr(app, f"_handle_{kind}_action")("implement", artifact_id)
                    self.assertTrue(chat.is_anchored)
                    decision = await asyncio.wait_for(task, timeout=2)
                    self.assertEqual(decision["action"], "implement")
                    app.completed_tool_result(tool_name, str(decision), call_id=call_id)
                    await pilot.pause()
                    await pilot.pause()

                    self.assertFalse(chat.is_anchored)
                    self.assertTrue(chat.follow_tail)
                    self.assertEqual(chat.scroll_y, chat.max_scroll_y)
                    self.assertEqual(
                        (chat.region.width, bubble.region.width, bubble.region.height),
                        before,
                    )
                app.busy = False

    async def test_initial_artifact_implementation_preserves_manual_scroll(self) -> None:
        """The Implement transition must not anchor a transcript the user scrolled up."""
        app = make_app()
        app.busy = True
        async with app.run_test(size=(80, 30)) as pilot:
            chat = app.query_one(ChatLog)
            fill_scrollable_chat(chat)
            task = start_artifact_review(app, "goal", final_goal_interrupt())
            await wait_until(
                lambda: app._pending_artifact_review is not None
                and chat.max_scroll_y > 0
                and chat.is_vertical_scroll_end
            )
            chat.focus()
            await pilot.press("up")
            await wait_until(lambda: not chat.follow_tail and not chat.is_vertical_scroll_end)
            await pilot.wait_for_animation()
            paused_scroll_y = chat.scroll_y

            artifact_id = str(app._pending_artifact_review.artifact["id"])
            await app._handle_goal_action("implement", artifact_id)
            self.assertFalse(chat.is_anchored)
            self.assertEqual((await asyncio.wait_for(task, timeout=2))["action"], "implement")
            await pilot.pause()
            await pilot.pause()

            self.assertFalse(chat.follow_tail)
            self.assertEqual(chat.scroll_y, paused_scroll_y)
        app.busy = False

    async def test_artifact_presentations_replace_the_same_visible_identity(self) -> None:
        app = make_app()
        goal = goal_artifact(
            goal_id="goal-one",
            title="One Goal",
            objective="Keep one Goal bubble.",
            success_criteria="- One Goal bubble is visible.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        plan = plan_artifact(
            plan_id="plan-one",
            title="One Plan",
            objective="Keep one Plan bubble.",
            context_and_constraints="None.",
            key_changes=["Replace the prior projection."],
            test_plan=["Count visible bubbles."],
            assumptions=["Identity is stable."],
            success_criteria="- One Plan bubble is visible.",
            rubric_enabled=False,
            rubric_iterations=3,
        )

        async with app.run_test(size=(100, 35)) as pilot:
            chat = app.query_one(ChatLog)
            chat.present_goal(goal, active=True)
            chat.present_goal(goal, active=True)
            chat.present_plan(plan, active=True)
            chat.present_plan(plan, active=True)
            await pilot.pause()

            self.assertEqual(len(list(chat.query(".goal"))), 1)
            self.assertEqual(len(list(chat.query(".plan"))), 1)

    async def test_restore_session_hides_closed_and_cleared_artifacts(self) -> None:
        app = make_app()
        goal = goal_artifact(
            goal_id="goal-cleared",
            title="Cleared Goal",
            objective="Hide this Goal.",
            success_criteria="- The Goal is hidden.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        plan = plan_artifact(
            plan_id="plan-closed",
            title="Closed Plan",
            objective="Hide this Plan.",
            context_and_constraints="None.",
            key_changes=["Hide the projection."],
            test_plan=["Replay the session."],
            assumptions=["The event remains durable."],
            success_criteria="- The Plan is hidden.",
            rubric_enabled=False,
            rubric_iterations=3,
        )

        async with app.run_test(size=(100, 35)) as pilot:
            chat = app.query_one(ChatLog)
            chat.restore_session(
                {
                    "events": [
                        {"id": 1, "type": "goal", "goal": goal, "status": "cleared"},
                        {"id": 2, "type": "plan", "plan": plan, "status": "closed"},
                    ],
                    "current_goal": None,
                    "current_plan": None,
                }
            )
            await pilot.pause()

            self.assertEqual(len(list(chat.query(".goal"))), 0)
            self.assertEqual(len(list(chat.query(".plan"))), 0)

    async def test_rubric_progress_uses_elapsed_clock_and_stops_on_cancel(self) -> None:
        """Live grading should update in place without leaving an active timer behind."""
        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            with (
                patch("ui.textual.widgets.chat_log.time.monotonic", return_value=10.0),
                patch("ui.textual.widgets.rubric_bubble.time.monotonic", return_value=10.0),
            ):
                app.rubric_evaluation_started(
                    "grade-clock",
                    1,
                    3,
                    grader_model="lmstudio:bonsai",
                )
                app.rubric_lifecycle_event(
                    {
                        "type": "rubric_verification_start",
                        "grading_run_id": "grade-clock",
                        "iteration": 0,
                        "inspection_id": "rubric:grade-clock:0:verifier",
                    }
                )
            await pilot.pause()

            initial = renderable_plain(chat.children[-1])
            self.assertIn("Verifying ·", initial)
            self.assertIn("elapsed", initial)

            with (
                patch("ui.textual.widgets.chat_log.time.monotonic", return_value=72.0),
                patch("ui.textual.widgets.rubric_bubble.time.monotonic", return_value=72.0),
            ):
                chat.tick_rubrics()
            progress = renderable_plain(chat.children[-1])
            self.assertIn("Verifying · 01:02 elapsed", progress)

            with (
                patch("ui.textual.widgets.chat_log.time.monotonic", return_value=72.0),
                patch("ui.textual.widgets.rubric_bubble.time.monotonic", return_value=72.0),
            ):
                chat.tick_rubrics()
            same_second_progress = renderable_plain(chat.children[-1])
            self.assertNotEqual(same_second_progress, progress)
            self.assertIn("Verifying · 01:02 elapsed", same_second_progress)

            app.rubric_evaluations_cancelled()
            await pilot.pause()
            self.assertIn("Interrupted", renderable_plain(chat.children[-1]))
            self.assertEqual(chat._rubric_activity, {})

    async def test_rubric_verifier_tools_count_and_grader_finish_in_separate_bubbles(self) -> None:
        app = make_app()
        async with app.run_test(size=(110, 38)) as pilot:
            await pilot.pause()
            projection = RubricEventRenderer(app, 3, grader_model="lmstudio:bonsai", inspections=app.core_session._inspections)
            identity = {"grading_run_id": "grade-tools", "iteration": 0}
            projection.handle({"type": "rubric_evaluation_start", **identity})
            projection.handle({"type": "rubric_verification_start", **identity})
            projection.handle(
                {
                    "type": "rubric_tool_call_delta",
                    **identity,
                    "chunk": {
                        "type": "tool_call_chunk",
                        "index": 0,
                        "name": "read_file",
                        "args": '{"file_path": "/fo',
                    },
                }
            )
            await pilot.pause()

            verifier = app.query_one(RubricVerifierBubble)
            self.assertIn("0 tools called", renderable_plain(verifier))

            projection.handle(
                {
                    "type": "rubric_tool_call_delta",
                    **identity,
                    "chunk": {
                        "type": "tool_call_chunk",
                        "index": 0,
                        "id": "read-1",
                        "args": 'o"}',
                    },
                }
            )
            projection.handle(
                {
                    "type": "rubric_tool_start",
                    **identity,
                    "tool_call_id": "read-1",
                    "tool_name": "read_file",
                    "tool_args": {"file_path": "/foo"},
                }
            )
            await pilot.pause()
            self.assertIn("1 tool called", renderable_plain(verifier))

            raw_output = "first line\n" + "result " * 300
            projection.handle(
                {
                    "type": "rubric_tool_end",
                    **identity,
                    "tool_call_id": "read-1",
                    "tool_name": "read_file",
                    "output": raw_output,
                    "is_error": False,
                    "duration_ms": 1_200,
                }
            )
            projection.handle(
                {
                    "type": "rubric_tool_start",
                    **identity,
                    "tool_call_id": "read-2",
                    "tool_name": "read_file",
                    "tool_args": {"file_path": "/missing"},
                }
            )
            projection.handle(
                {
                    "type": "rubric_tool_end",
                    **identity,
                    "tool_call_id": "read-2",
                    "tool_name": "read_file",
                    "output": "File not found",
                    "is_error": True,
                    "duration_ms": 10,
                }
            )
            projection.handle({"type": "rubric_verification_end", **identity, "succeeded": True})
            projection.handle({"type": "rubric_grading_start", **identity})
            await pilot.pause()

            grader = app.query_one(RubricGraderBubble)
            self.assertIn("2 tools called", renderable_plain(verifier))
            self.assertIn("Complete", renderable_plain(verifier))
            self.assertIn("Evaluating evidence", renderable_plain(grader))
            self.assertEqual(len(list(app.query(ToolBubble))), 0)

            projection.handle({"type": "rubric_grading_end", **identity, "succeeded": True})
            projection.handle(
                {
                    "type": "rubric_evaluation_end",
                    **identity,
                    "result": "satisfied",
                    "explanation": "Current state verified.",
                    "criteria": [{"name": "Current", "passed": True, "gap": ""}],
                }
            )
            await pilot.pause()

            completed = renderable_plain(grader)
            self.assertIn("grader · pass 1/3", completed.lower())
            self.assertIn("Complete", completed)
            self.assertIn("1 of 1 criteria satisfied", completed)
            self.assertIn("✓ Current", completed)
            self.assertIn("Satisfied: Current state verified.", completed)
            self.assertEqual(projection.evaluations[0]["verifier_tools"][0]["output"], raw_output)

    async def test_rubric_phase_inspectors_replay_and_never_switch_automatically(self) -> None:
        app = make_app()
        async with app.run_test(size=(110, 38)) as pilot:
            await pilot.pause()
            projection = RubricEventRenderer(app, 2, inspections=app.core_session._inspections)
            identity = {"grading_run_id": "grade-inspect", "iteration": 0}
            verifier_id = "rubric:grade-inspect:0:verifier"
            grader_id = "rubric:grade-inspect:0:grader"
            projection.handle({"type": "rubric_evaluation_start", **identity})
            projection.handle(
                {
                    "type": "rubric_verification_start",
                    **identity,
                    "inspection_id": verifier_id,
                    "inspection_events": [{"kind": "user", "text": "verify exact input"}],
                }
            )
            projection.handle(
                {
                    "type": "rubric_inspection_delta",
                    **identity,
                    "phase": "verifier",
                    "kind": "reasoning",
                    "text": "live verifier thought",
                }
            )
            await pilot.pause()

            verifier = app.query_one(RubricVerifierBubble)
            switcher = app.query_one(Workspace)
            self.assertEqual(switcher.active["main"], "chat")
            self.assertFalse(verifier.inspect.can_focus)

            async def open_inspection(button: Button) -> None:
                button.scroll_visible(animate=False, immediate=True)
                await pilot.pause()
                self.assertTrue(await pilot.click(button))
                await wait_until(lambda: switcher.active["main"] == "inspector")
                await pilot.pause()

            await open_inspection(verifier.inspect)
            inspector = app.query_one(Inspector)
            inspector_log = inspector.query_one("#inspector-log", ChatLog)
            self.assertEqual(inspector.inspection_id, verifier_id)
            await wait_until(lambda: inspector_log.has_focus)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))
            self.assertEqual(
                inspector.title,
                "Inspector · Rubrics · Verifier · Pass 1",
            )
            verifier_rendered = "\n".join(
                renderable_plain(child) for child in inspector_log.children
            )
            self.assertIn("verify exact input", verifier_rendered)
            self.assertIn("live verifier thought", verifier_rendered)

            projection.handle({"type": "rubric_verification_end", **identity, "succeeded": True})
            projection.handle(
                {
                    "type": "rubric_grading_start",
                    **identity,
                    "inspection_id": grader_id,
                    "inspection_events": [{"kind": "user", "text": "grade exact input"}],
                }
            )
            projection.handle(
                {
                    "type": "rubric_inspection_delta",
                    **identity,
                    "phase": "grader",
                    "kind": "assistant",
                    "text": '{"result":"needs_revision"}',
                }
            )
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "inspector")
            self.assertEqual(inspector.inspection_id, verifier_id)
            self.assertNotIn(
                "needs_revision",
                "\n".join(renderable_plain(child) for child in inspector_log.children),
            )

            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "chat")
            grader = app.query_one(RubricGraderBubble)
            self.assertFalse(grader.inspect.can_focus)
            await open_inspection(grader.inspect)
            self.assertEqual(inspector.inspection_id, grader_id)
            grader_rendered = "\n".join(
                renderable_plain(child) for child in inspector_log.children
            )
            self.assertIn("grade exact input", grader_rendered)
            self.assertIn('{"result":"needs_revision"}', grader_rendered)

            await app.query_one(Workspace).close_view("inspector")
            app.action_focus_prompt()
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "chat")
            projection.handle(
                {
                    "type": "rubric_inspection_delta",
                    **identity,
                    "phase": "grader",
                    "kind": "assistant",
                    "text": "\nfinished while closed",
                }
            )
            await pilot.pause()
            await open_inspection(grader.inspect)
            reopened = "\n".join(
                renderable_plain(child) for child in inspector_log.children
            )
            self.assertIn("finished while closed", reopened)

    async def test_restored_rubric_inspections_use_persisted_snapshots(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / ".mira" / "sessions")
            session = store.new("rubric-history", workspace)
            timestamp = "2026-01-01T00:00:00+00:00"
            evaluation = {
                "grading_run_id": "grade-history",
                "iteration": 0,
                "result": "satisfied",
                "explanation": "Historical evidence passed.",
                "criteria": [{"name": "History", "passed": True, "gap": ""}],
                "verifier_status": "complete",
                "grader_status": "complete",
                "verifier_tools": [],
                "grader_model": "lmstudio:bonsai",
            }
            session["events"] = [
                {
                    "id": 1,
                    "type": "rubric",
                    "evaluation": evaluation,
                    "max_iterations": 3,
                    "created_at": timestamp,
                }
            ]
            session["runs"] = [
                {
                    "id": "verifier-run",
                    "inspection_id": "rubric:grade-history:0:verifier",
                    "origin_event_id": None,
                    "inspection_type": "Rubrics",
                    "display_name": "Verifier · Pass 1",
                    "status": "DONE",
                    "started_at": timestamp,
                    "updated_at": timestamp,
                    "finished_at": timestamp,
                    "events": [
                        {"kind": "user", "text": "persisted verifier input"},
                        {"kind": "reasoning", "text": "persisted verifier reasoning"},
                        {"kind": "assistant", "text": "persisted evidence"},
                    ],
                },
                {
                    "id": "grader-run",
                    "inspection_id": "rubric:grade-history:0:grader",
                    "origin_event_id": None,
                    "inspection_type": "Rubrics",
                    "display_name": "Grader · Pass 1",
                    "status": "DONE",
                    "started_at": timestamp,
                    "updated_at": timestamp,
                    "finished_at": timestamp,
                    "events": [
                        {"kind": "user", "text": "persisted grader input"},
                        {"kind": "assistant", "text": '{"result":"satisfied"}'},
                    ],
                },
            ]
            store.save(session)
            reopened = store.load("rubric-history", resume=False, workspace=workspace)
            app = make_app(workspace=workspace, session=reopened, store=store)

            async with app.run_test(size=(120, 44)) as pilot:
                await pilot.pause()
                verifier = app.query_one(RubricVerifierBubble)
                grader = app.query_one(RubricGraderBubble)
                inspector = app.query_one(Inspector)
                switcher = app.query_one(Workspace)
                self.assertEqual(switcher.active["main"], "chat")
                self.assertEqual(verifier.inspection_id, "rubric:grade-history:0:verifier")
                self.assertEqual(grader.inspection_id, "rubric:grade-history:0:grader")
                self.assertEqual(app.query_one(SubagentsPanel)._records, {})
                self.assertEqual(len(list(app.query(ToolBubble))), 0)

                verifier.inspect.scroll_visible(animate=False)
                await pilot.pause()
                await pilot.click(verifier.inspect)
                await pilot.pause()
                await wait_until(lambda: switcher.active["main"] == "inspector")
                self.assertEqual(switcher.active["main"], "inspector")
                inspector_log = inspector.query_one("#inspector-log", ChatLog)
                rendered = "\n".join(
                    renderable_plain(child) for child in inspector_log.children
                )
                self.assertEqual(inspector.inspection_id, "verifier-run")
                self.assertEqual(
                    inspector.title,
                    "Inspector · Rubrics · Verifier · Pass 1",
                )
                self.assertIn("persisted verifier input", rendered)
                self.assertIn("persisted verifier reasoning", rendered)
                await wait_until(lambda: inspector_log.has_focus)
                self.assertTrue(inspector_log.has_focus)
                self.assertFalse(bool(list(inspector.query("#inspector-close"))))

                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(switcher.active["main"], "chat")
                await pilot.click(grader.inspect)
                await pilot.pause()
                await wait_until(lambda: switcher.active["main"] == "inspector")
                self.assertEqual(switcher.active["main"], "inspector")
                rendered = "\n".join(
                    renderable_plain(child) for child in inspector_log.children
                )
                self.assertEqual(inspector.inspection_id, "grader-run")
                self.assertIn("persisted grader input", rendered)
                self.assertIn('{"result":"satisfied"}', rendered)

                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(switcher.active["main"], "chat")
                changed = store.read(store.path("rubric-history"))
                changed["runs"] = []
                store.save_metadata(changed)
                verifier.inspect.scroll_visible()
                await pilot.pause()
                await pilot.click(verifier.inspect)
                await pilot.pause()
                chat = app.query_one("#chat-log", ChatLog)
                self.assertEqual(switcher.active["main"], "chat")
                self.assertIn(
                    "Rubric history unavailable",
                    "\n".join(renderable_plain(child) for child in chat.children),
                )

    async def test_rubric_inspection_prefers_live_store_over_persisted_run(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / ".mira" / "sessions")
            session = store.new("rubric-live-first", workspace)
            timestamp = "2026-01-01T00:00:00+00:00"
            session["events"] = [
                {
                    "id": 1,
                    "type": "rubric",
                    "evaluation": {
                        "grading_run_id": "grade-live-first",
                        "iteration": 0,
                        "result": "satisfied",
                        "explanation": "Done.",
                        "criteria": [],
                        "verifier_status": "complete",
                    },
                    "max_iterations": 1,
                    "created_at": timestamp,
                }
            ]
            inspection_id = "rubric:grade-live-first:0:verifier"
            session["runs"] = [
                {
                    "id": "stale-run",
                    "inspection_id": inspection_id,
                    "inspection_type": "Rubrics",
                    "display_name": "Verifier · Pass 1",
                    "status": "DONE",
                    "started_at": timestamp,
                    "updated_at": timestamp,
                    "events": [{"kind": "user", "text": "stale persisted input"}],
                }
            ]
            store.save(session)
            reopened = store.load("rubric-live-first", resume=False, workspace=workspace)
            app = make_app(workspace=workspace, session=reopened, store=store)

            async with app.run_test(size=(110, 38)) as pilot:
                await pilot.pause()
                app.core_session._inspections.start(
                    inspection_id,
                    "Verifier · Pass 1",
                    "fresh live input",
                    inspection_type="Rubrics",
                )
                app.core_session._inspections.append(
                    inspection_id,
                    InspectionEvent("reasoning", text="fresh live reasoning"),
                )
                verifier = app.query_one(RubricVerifierBubble)
                self.assertEqual(verifier.inspection_id, inspection_id)
                self.assertEqual(verifier.inspect.styles.display, "block")
                verifier.inspect.scroll_visible()
                await pilot.pause()
                await pilot.click(verifier.inspect)
                await pilot.pause()

                inspector = app.query_one(Inspector)
                rendered = "\n".join(
                    renderable_plain(child)
                    for child in inspector.query_one("#inspector-log", ChatLog).children
                )
                self.assertEqual(inspector.inspection_id, inspection_id)
                self.assertIn("fresh live input", rendered)
                self.assertIn("fresh live reasoning", rendered)
                self.assertNotIn("stale persisted input", rendered)

    async def test_old_rubric_session_without_runs_has_no_inspect_buttons(self) -> None:
        session = {
            "id": "old-rubric",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 1,
            "dashboard": {},
            "events": [
                {
                    "id": 1,
                    "type": "rubric",
                    "evaluation": {
                        "grading_run_id": "grade-old",
                        "iteration": 0,
                        "result": "satisfied",
                        "explanation": "Old result.",
                        "criteria": [],
                        "verifier_status": "complete",
                        "grader_status": "complete",
                    },
                    "max_iterations": 1,
                    "created_at": "2026-01-01T00:00:00+00:00",
                }
            ],
        }
        app = make_app(session=session)
        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()
            verifier = app.query_one(RubricVerifierBubble)
            grader = app.query_one(RubricGraderBubble)
            self.assertEqual(verifier.inspection_id, "")
            self.assertEqual(grader.inspection_id, "")
            self.assertEqual(verifier.inspect.styles.display, "none")
            self.assertEqual(grader.inspect.styles.display, "none")
            self.assertEqual(
                app.query_one(Workspace).active["main"],
                "chat",
            )

    async def test_rubric_inspect_footer_matches_copy_geometry_and_follows_content(self) -> None:
        app = make_app()
        async with app.run_test(size=(120, 50)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            projection = RubricEventRenderer(app, 1, grader_model="lmstudio:bonsai", inspections=app.core_session._inspections)
            identity = {"grading_run_id": "grade-footer", "iteration": 0}
            verifier_id = "rubric:grade-footer:0:verifier"
            grader_id = "rubric:grade-footer:0:grader"
            for event in (
                {"type": "rubric_evaluation_start", **identity},
                {
                    "type": "rubric_verification_start",
                    **identity,
                    "inspection_id": verifier_id,
                },
                {"type": "rubric_verification_end", **identity, "succeeded": True},
                {
                    "type": "rubric_grading_start",
                    **identity,
                    "inspection_id": grader_id,
                },
                {"type": "rubric_grading_end", **identity, "succeeded": True},
                {
                    "type": "rubric_evaluation_end",
                    **identity,
                    "result": "satisfied",
                    "explanation": "All current evidence passed.",
                    "criteria": [{"name": "Current", "passed": True, "gap": ""}],
                },
            ):
                projection.handle(event)
            chat.assistant_message("copy reference")
            await pilot.pause()

            verifier = app.query_one(RubricVerifierBubble)
            grader = app.query_one(RubricGraderBubble)
            copy = chat.query_one(".assistant-copy", Button)
            for bubble, preceding in (
                (verifier, verifier.tool_count),
                (grader, grader.result),
            ):
                inspect = bubble.inspect
                footer = bubble.query_one(".rubric-inspect-actions", Horizontal)
                self.assertFalse(inspect.can_focus)
                self.assertEqual(inspect.region.width, 12)
                self.assertGreater(inspect.region.width, copy.region.width)
                self.assertGreaterEqual(
                    inspect.region.width,
                    cell_len(inspect.label.plain) + 4,
                )
                self.assertEqual(inspect.region.height, copy.region.height)
                self.assertEqual(inspect.styles.border, copy.styles.border)
                self.assertEqual(inspect.region.x, bubble.content_region.x)
                self.assertEqual(footer.region.y - preceding.region.bottom, 1)
                self.assertEqual(inspect.styles.background, Color.parse("#24192A"))

            self.assertIn("Model: lmstudio:bonsai", renderable_plain(verifier))
            self.assertIn("Model: lmstudio:bonsai", renderable_plain(grader))
            self.assertLess(
                renderable_plain(grader).index("All current evidence passed."),
                renderable_plain(grader).index("Inspect"),
            )

            await pilot.hover(verifier.inspect)
            await pilot.pause()
            self.assertEqual(verifier.inspect.styles.background, Color.parse("#2A1F30"))
            verifier.inspect.add_class("-active")
            await pilot.pause()
            self.assertEqual(verifier.inspect.styles.background, Color.parse("#3A2842"))

    async def test_rubric_zero_tools_and_verifier_failure_have_distinct_lifecycles(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()
            projection = RubricEventRenderer(app, 2, inspections=app.core_session._inspections)
            zero = {"grading_run_id": "grade-zero", "iteration": 0}
            for event in (
                {"type": "rubric_evaluation_start", **zero},
                {"type": "rubric_verification_start", **zero},
                {"type": "rubric_verification_end", **zero, "succeeded": True},
                {"type": "rubric_grading_start", **zero},
                {"type": "rubric_grading_end", **zero, "succeeded": True},
                {
                    "type": "rubric_evaluation_end",
                    **zero,
                    "result": "satisfied",
                    "explanation": "Transcript evidence was enough.",
                    "criteria": [{"name": "Story", "passed": True, "gap": ""}],
                },
            ):
                projection.handle(event)
            failed = {"grading_run_id": "grade-failed", "iteration": 0}
            for event in (
                {"type": "rubric_evaluation_start", **failed},
                {"type": "rubric_verification_start", **failed},
                {"type": "rubric_verification_end", **failed, "succeeded": False},
                {
                    "type": "rubric_evaluation_end",
                    **failed,
                    "result": "grader_error",
                    "explanation": "Verifier raised RuntimeError.",
                    "criteria": [],
                },
            ):
                projection.handle(event)
            await pilot.pause()

            verifiers = list(app.query(RubricVerifierBubble))
            graders = list(app.query(RubricGraderBubble))
            self.assertEqual(len(verifiers), 2)
            self.assertEqual(len(graders), 1)
            self.assertIn("0 tools called", renderable_plain(verifiers[0]))
            self.assertIn("Complete", renderable_plain(graders[0]))
            self.assertIn("Failed", renderable_plain(verifiers[1]))

            second = {"grading_run_id": "grade-zero", "iteration": 1}
            for event in (
                {"type": "rubric_evaluation_start", **second},
                {"type": "rubric_verification_start", **second},
                {"type": "rubric_verification_end", **second, "succeeded": True},
                {"type": "rubric_grading_start", **second},
            ):
                projection.handle(event)
            await pilot.pause()
            self.assertEqual(len(list(app.query(RubricVerifierBubble))), 3)
            self.assertEqual(len(list(app.query(RubricGraderBubble))), 2)
            self.assertIn(
                "pass 2/2",
                renderable_plain(list(app.query(RubricGraderBubble))[-1]),
            )

    async def test_goal_command_uses_transient_staging_without_switching_mode(self) -> None:
        app = make_app()
        captured: dict[str, Any] = {}

        async def run_goal(**kwargs: Any) -> None:
            captured.update(dict(kwargs["mode"]["goal_staging"]))
            kwargs["mode"]["goal_staging"] = None

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.mode["rubric_enabled"] = True
            with (
                patch("core.application.session.synchronize_conversation", new_callable=AsyncMock),
                patch("core.application.session.run_user_turn", side_effect=run_goal) as run,
            ):
                await app._run_goal_command("Write a professional announcement.")

        self.assertFalse(app.core_session.mode["planning"])
        self.assertIsNone(app.core_session.mode["goal_staging"])
        self.assertEqual(captured["authoritative_objective"], "Write a professional announcement.")
        self.assertEqual(captured["stage"], "goal_research")
        self.assertEqual(run.await_args.kwargs["plan_agent"], app.core_session.plan_agent)
        self.assertEqual(run.await_args.kwargs["display_text"], "/goal Write a professional announcement.")

    async def test_cancelled_goal_generation_restores_ready_header(self) -> None:
        """Goal cancellation should not leave the operational header running."""
        app = make_app()

        async def cancel_goal(**_kwargs: Any) -> None:
            raise asyncio.CancelledError

        with (
            patch("core.application.session.synchronize_conversation", new_callable=AsyncMock),
            patch("core.application.session.run_user_turn", side_effect=cancel_goal),
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.busy = True
                app._set_status(state="cancelling")

                with self.assertRaises(asyncio.CancelledError):
                    await app._run_goal_command("Write a palindrome function.")
                await pilot.pause()

                self.assertFalse(app.busy)
                self.assertEqual(app.status_state, "ready")
                self.assertIn("● READY", renderable_plain(app.query_one(StatusBar)))
                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("Goal generation cancelled", rendered)
    async def test_current_goal_clear_preserves_event(self) -> None:
        app = make_app()
        value = goal_artifact(goal_id="goal-1", title="Report", objective="Write a report.", success_criteria="- The report exists.", rubric_enabled=False, rubric_iterations=3)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.record["current_goal"] = value
            app.core_session.mode["current_goal"] = value
            app.core_session.record.setdefault("events", []).append({"id": 1, "type": "goal", "created_at": "now", "goal": value, "status": "proposed"})
            app.query_one(ChatLog).present_goal(value, active=True)
            app._refresh_session_view()
            app._sync_artifact_button()
            await pilot.pause()
            artifact_button = app.query_one("#artifact-status-button", Button)
            self.assertTrue(artifact_button.display)
            self.assertEqual(artifact_button.label.plain, "Goal Draft")
            await app._handle_goal_action("clear", "goal-1")
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))), 0)

        self.assertIsNone(app.core_session.record["current_goal"])
        self.assertTrue(any(event.get("type") == "goal" for event in app.core_session.record["events"]))
        self.assertFalse(artifact_button.display)

    async def test_goal_close_retains_lifecycle_and_current_goal(self) -> None:
        app = make_app()
        value = goal_artifact(goal_id="goal-1", title="Work", objective="Do work.", success_criteria="- Work is done.", rubric_enabled=False, rubric_iterations=3)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.record["current_goal"] = value
            app.core_session.mode["current_goal"] = value
            app.query_one(ChatLog).present_goal(value, active=True)
            app._refresh_session_view()
            app._sync_artifact_button()
            await pilot.pause()
            await app._handle_goal_action("close", "goal-1")
            await pilot.pause()
            self.assertEqual(app.core_session.record["current_goal"]["id"], "goal-1")
            self.assertEqual(app.core_session.record["current_goal"]["status"], "proposed")
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))), 0)
            artifact_button = app.query_one("#artifact-status-button", Button)
            self.assertTrue(artifact_button.display)
            self.assertEqual(artifact_button.label.plain, "Goal Draft")

            with patch.object(app, "show_goal", wraps=app.show_goal) as show_goal:
                await pilot.click("#artifact-status-button")
                await wait_until(lambda: show_goal.await_count == 1)
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))), 1)
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))[-1].query(".goal-action")), 4)

            await app.show_goal()
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))), 1)

    async def test_artifact_header_and_primary_actions_follow_canonical_status(self) -> None:
        """The retained control and bubble wording should share the durable status."""
        app = make_app()
        goal = goal_artifact(
            goal_id="goal-status",
            title="Status Goal",
            objective="Exercise every status.",
            success_criteria="- Every status is visible.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        plan = plan_artifact(
            plan_id="plan-status",
            title="Status Plan",
            objective="Exercise every status.",
            context_and_constraints="Keep the mapping exact.",
            key_changes=["Render the mapping."],
            test_plan=["Check every label."],
            assumptions=["The artifact is retained."],
            success_criteria="- Every status is visible.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        expected = {
            "proposed": ("Draft", "Implement"),
            "active": ("Active", "Resume"),
            "paused": ("Paused", "Resume"),
            "max_iterations_reached": ("Limit", "Resume"),
            "completed": ("Done", "Run again"),
        }

        async with app.run_test(size=(100, 35)) as pilot:
            await pilot.pause()
            button = app.query_one("#artifact-status-button", Button)
            chat = app.query_one(ChatLog)
            self.assertFalse(button.display)

            for status, (suffix, primary) in expected.items():
                goal["status"] = status
                app.core_session.record["current_goal"] = goal
                app.core_session.record["current_plan"] = None
                app.core_session.mode["current_goal"] = goal
                app.core_session.mode["current_plan"] = None
                app._refresh_session_view()
                app._sync_artifact_button()
                app._set_status(state="ready")
                chat.present_goal(goal, active=True, status=status)
                await pilot.pause()

                self.assertEqual(button.label.plain, f"Goal {suffix}")
                self.assertTrue(button.has_class("goal-artifact"))
                self.assertIn("MIRA | ACT |", renderable_plain(app.query_one(StatusBar)))
                self.assertNotIn("Goal Ready", renderable_plain(app.query_one(StatusBar)))
                bubble = list(chat.query(".goal"))[-1]
                self.assertEqual(
                    bubble.query_one(f"#goal-implement-{goal['id']}", Button).label.plain,
                    primary,
                )

            plan["status"] = "completed"
            app.core_session.record["current_goal"] = None
            app.core_session.record["current_plan"] = plan
            app.core_session.mode["current_goal"] = None
            app.core_session.mode["current_plan"] = plan
            app._refresh_session_view()
            app._sync_artifact_button()
            chat.present_plan(plan, active=True, status="completed")
            await pilot.pause()

            self.assertEqual(button.label.plain, "Plan Done")
            self.assertTrue(button.has_class("plan-artifact"))
            self.assertEqual(
                list(chat.query(".plan"))[-1].query_one(
                    f"#plan-implement-{plan['id']}", Button
                ).label.plain,
                "Run again",
            )

            app.busy = True
            app._refresh_session_view()
            app._sync_artifact_button()
            self.assertTrue(button.disabled)
            app.busy = False
            app._refresh_session_view()
            app._sync_artifact_button()
            self.assertFalse(button.disabled)

    async def test_header_controls_use_stable_muted_button_surfaces(self) -> None:
        """Goal, Plan, and MCP should remain filled without hover or focus shifts."""
        from tests.test_mcp import PanelManager

        app = make_app(mcp_manager=PanelManager())
        goal = goal_artifact(
            goal_id="goal-colour",
            title="Goal colour",
            objective="Check the Goal control.",
            success_criteria="- The Goal control is readable.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        plan = plan_artifact(
            plan_id="plan-colour",
            title="Plan colour",
            objective="Check the Plan control.",
            context_and_constraints="Use the approved palette.",
            key_changes=["Render a filled control."],
            test_plan=["Check computed styles."],
            assumptions=["The header uses MIRA's dark palette."],
            success_criteria="- The Plan control is readable.",
            rubric_enabled=False,
            rubric_iterations=3,
        )

        async with app.run_test(size=(140, 35)) as pilot:
            await pilot.pause()
            artifact = app.query_one("#artifact-status-button", Button)
            mcp = app.query_one("#mcp-status-button", Button)

            app.core_session.record["current_goal"] = goal
            app.core_session.record["current_plan"] = None
            app._refresh_session_view()
            app._sync_artifact_button()
            await pilot.pause()

            goal_surface = Color.parse("#46354D")
            goal_text = Color.parse("#E0B5EA")
            self.assertEqual(artifact.styles.background, goal_surface)
            self.assertEqual(artifact.styles.color, goal_text)
            artifact.focus()
            await pilot.pause()
            self.assertEqual(artifact.styles.background, goal_surface)
            self.assertEqual(artifact.styles.color, goal_text)
            await pilot.hover("#artifact-status-button")
            self.assertEqual(artifact.styles.background, goal_surface)
            self.assertEqual(artifact.styles.color, goal_text)

            app.core_session.record["current_goal"] = None
            app.core_session.record["current_plan"] = plan
            app._refresh_session_view()
            app._sync_artifact_button()
            await pilot.pause()

            plan_surface = Color.parse("#394329")
            plan_text = Color.parse("#D0E19A")
            self.assertEqual(artifact.styles.background, plan_surface)
            self.assertEqual(artifact.styles.color, plan_text)
            artifact.focus()
            await pilot.pause()
            self.assertEqual(artifact.styles.background, plan_surface)
            self.assertEqual(artifact.styles.color, plan_text)

            mcp_surface = Color.parse("#386B69")
            mcp_text = Color.parse("#D2F0ED")
            self.assertTrue(mcp.display)
            self.assertEqual(artifact.region.right, mcp.region.x)
            self.assertEqual(mcp.styles.background, mcp_surface)
            self.assertEqual(mcp.styles.color, mcp_text)
            mcp.focus()
            await pilot.pause()
            self.assertEqual(mcp.styles.background, mcp_surface)
            self.assertEqual(mcp.styles.color, mcp_text)
            await pilot.hover("#mcp-status-button")
            self.assertEqual(mcp.styles.background, mcp_surface)
            self.assertEqual(mcp.styles.color, mcp_text)

    async def test_natural_language_goal_recall_matches_direct_show_for_retained_statuses(self) -> None:
        for status in ("paused", "max_iterations_reached", "completed"):
            with self.subTest(status=status):
                app = make_app()
                value = goal_artifact(
                    goal_id=f"goal-{status}",
                    title="Retained Goal",
                    objective="Complete the retained work.",
                    success_criteria="- The retained work is complete.",
                    rubric_enabled=status == "max_iterations_reached",
                    rubric_iterations=3,
                )
                value["status"] = status

                async def show_retained_goal(**_kwargs: Any) -> None:
                    await app.show_goal()

                with (
                    patch("core.application.session.run_user_turn", side_effect=show_retained_goal),
                ):
                    async with app.run_test(size=(100, 35)) as pilot:
                        await pilot.pause()
                        app.core_session.record["current_goal"] = value
                        app.core_session.mode["current_goal"] = value
                        await app.show_goal()
                        await pilot.pause()
                        direct = list(app.query_one(ChatLog).query(".goal"))[-1]
                        direct_actions = list(direct.query(".goal-action"))
                        direct_actionable = all(
                            not button.disabled and button.display for button in direct_actions
                        )

                        await app._run_turn("Show, reopen, and review the retained Goal.")
                        await pilot.pause()
                        natural = list(app.query_one(ChatLog).query(".goal"))[-1]
                        natural_actions = list(natural.query(".goal-action"))

                        self.assertEqual(len(direct_actions), 4)
                        self.assertEqual(len(natural_actions), 4)
                        self.assertTrue(direct_actionable)
                        self.assertTrue(
                            all(not button.disabled and button.display for button in natural_actions)
                        )
                        self.assertEqual(str(natural.border_title), f"goal - {status}")

    async def test_finished_goal_attempt_resolves_only_its_execution_bubble(self) -> None:
        app = make_app()
        value = goal_artifact(
            goal_id="goal-1",
            title="Retained Goal",
            objective="Complete the retained work.",
            success_criteria="- The retained work is complete.",
            rubric_enabled=True,
            rubric_iterations=3,
        )
        value["status"] = "active"

        async def finish_paused(**_kwargs: Any) -> None:
            paused = dict(app.core_session.record["current_goal"])
            paused["status"] = "paused"
            app.core_session.record["current_goal"] = paused
            app.core_session.mode["current_goal"] = paused
            app.core_session.mode["executing_goal"] = False

        with (
            patch("core.application.session.run_user_turn", side_effect=finish_paused),
        ):
            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause()
                app.core_session.record["current_goal"] = value
                app.core_session.mode["current_goal"] = value
                app.core_session.mode["executing_goal"] = True
                chat = app.query_one(ChatLog)
                chat.present_goal(value, active=True, status="active")
                await pilot.pause()

                await app._run_turn_for_goal(value)
                await pilot.pause()

                execution = list(chat.query(".goal"))[-1]
                actions = list(execution.query(".goal-action"))
                self.assertEqual(str(execution.border_title), "goal - paused")
                self.assertTrue(all(button.disabled and not button.display for button in actions))

    async def test_goal_command_declining_incomplete_plan_replacement_preserves_plan(self) -> None:
        app = make_app()
        plan = plan_artifact(
            plan_id="plan-1",
            title="Existing Plan",
            objective="Keep this work.",
            context_and_constraints="None.",
            key_changes=["Keep it."],
            test_plan=["Verify it."],
            assumptions=["No additional assumptions."],
            success_criteria="- It remains current.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        app._prompt_choice = AsyncMock(return_value="keep")

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.record["current_plan"] = plan
            with patch("core.application.session.run_user_turn", new_callable=AsyncMock) as run:
                await app._run_goal_command("Create a replacement Goal.")

        run.assert_not_awaited()
        self.assertEqual(app.core_session.record["current_plan"]["id"], "plan-1")
        self.assertIsNone(app.core_session.record.get("current_goal"))

    async def test_formal_replacement_dialog_uses_current_artifact_for_all_combinations(self) -> None:
        plan = plan_artifact(
            plan_id="plan-1",
            title="Existing Plan",
            objective="Keep the Plan.",
            context_and_constraints="None.",
            key_changes=["Keep it."],
            test_plan=["Verify it."],
            assumptions=["None."],
            success_criteria="- The Plan remains current.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        goal = goal_artifact(
            goal_id="goal-1",
            title="Existing Goal",
            objective="Keep the Goal.",
            success_criteria="- The Goal remains current.",
            rubric_enabled=False,
            rubric_iterations=3,
        )

        for current_kind, current_value in (("Plan", plan), ("Goal", goal)):
            for new_kind in ("Plan", "Goal"):
                for answer, expected in (("replace", True), ("keep", False)):
                    with self.subTest(current=current_kind, new=new_kind, answer=answer):
                        app = make_app()
                        app.core_session.record["current_plan"] = current_value if current_kind == "Plan" else None
                        app.core_session.record["current_goal"] = current_value if current_kind == "Goal" else None
                        app._prompt_choice = AsyncMock(return_value=answer)

                        accepted = await app._confirm_formal_replacement(new_kind)

                        self.assertIs(accepted, expected)
                        app._prompt_choice.assert_awaited_once_with(
                            f"Replace Current {current_kind}?",
                            (
                                f"A current {current_kind} is still incomplete.\n\n"
                                f"If the new {new_kind} is successfully created, it will replace "
                                f"the current {current_kind}."
                            ),
                            [
                                ("replace", f"Replace Current {current_kind}"),
                                ("keep", f"Keep Current {current_kind}"),
                            ],
                            vertical=True,
                        )
                        self.assertIs(app.core_session.record[f"current_{current_kind.lower()}"], current_value)
                        other_kind = "goal" if current_kind == "Plan" else "plan"
                        self.assertIsNone(app.core_session.record[f"current_{other_kind}"])

    async def test_show_goal_mismatch_directs_to_current_plan(self) -> None:
        app = make_app()
        plan = plan_artifact(
            plan_id="plan-1",
            title="Current Plan",
            objective="Complete the Plan.",
            context_and_constraints="None.",
            key_changes=["Do it."],
            test_plan=["Check it."],
            assumptions=["No additional assumptions."],
            success_criteria="- Complete.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.record["current_plan"] = plan
            result = await app.show_goal()

        self.assertEqual(
            result,
            "There is no current Goal. The current formal work is a Plan.\n"
            "Use /plan-show to display it.",
        )

    async def test_proposal_events_do_not_replay(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.restore_session(
                {
                    "current_goal": None,
                    "events": [
                        {
                            "id": 1,
                            "type": "proposal",
                            "created_at": "now",
                            "proposal": {"id": "old", "objective": "Old work."},
                        }
                    ],
                }
            )
            await pilot.pause()

            self.assertEqual(len(chat.query(".goal")), 0)

    async def test_cancel_turn_detaches_reasoning_and_assistant_blocks(self) -> None:
        """New streamed output after cancellation should start fresh main bubbles."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.reasoning_delta("old thinking")
            app.text_delta("old answer")
            await pilot.pause()

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()

            app.reasoning_delta("new thinking")
            app.text_delta("new answer")
            await pilot.pause()

            reasoning_blocks = [block for block in app.query_one(ChatLog).children if "reasoning" in block.classes]
            assistant_blocks = [block for block in app.query_one(ChatLog).children if "assistant" in block.classes]

            self.assertEqual([renderable_plain(block) for block in reasoning_blocks], ["old thinking", "new thinking"])
            self.assertEqual([renderable_plain(block) for block in assistant_blocks], ["old answer", "new answer"])

    def test_terminal_renderer_skips_whitespace_reasoning_delta(self) -> None:
        """One-shot output should not print blank thinking sections."""
        renderer = Renderer()
        output = StringIO()

        with redirect_stdout(output):
            renderer.reasoning_delta("   \n")
            renderer.finish_main()

        self.assertEqual(output.getvalue(), "")

    def test_terminal_renderer_preserves_reasoning_line_break_chunks(self) -> None:
        """One-shot thinking output should preserve newline chunks between text."""
        renderer = Renderer()
        output = StringIO()

        with redirect_stdout(output):
            renderer.reasoning_delta("The user wants:")
            renderer.reasoning_delta("\n")
            renderer.reasoning_delta("1. Check envs\n")
            renderer.reasoning_delta("2. Tell joke")
            renderer.finish_main()

        rendered = output.getvalue()
        self.assertIn("\033[", rendered)
        self.assertEqual(strip_ansi(rendered), "\nthinking:\nThe user wants:\n1. Check envs\n2. Tell joke\n")

    async def test_terminal_renderer_filters_respond_decision(self) -> None:
        """One-shot approval prompts should not accept Respond from stale interrupts."""
        renderer = Renderer()
        interrupt = {
            "action_requests": [{"name": "execute", "args": {"command": "conda env list"}}],
            "review_configs": [
                {
                    "action_name": "execute",
                    "allowed_decisions": ["reject", "edit", "approve", "respond"],
                }
            ],
        }
        output = StringIO()

        with patch("builtins.input", side_effect=["s", "r"]) as input_mock, redirect_stdout(output):
            decisions = await renderer.ask_approvals([interrupt])

        self.assertEqual(decisions, [{"type": "reject_once"}])
        prompts = "\n".join(str(call.args[0]) for call in input_mock.call_args_list)
        self.assertIn(
            "a=Allow once (a), e=Edit (e), r=Reject (r), l=Always allow (l)",
            prompts,
        )
        self.assertNotIn("Respond", prompts)

    async def test_tool_call_streaming_activity_suppresses_working(self) -> None:
        """Tool-call JSON chunks should put activity in the draft bubble."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True

            app.waiting_started()
            await pilot.pause(0.03)
            app.tool_call_delta("ls", {"path": "/"}, call_id="call-1")
            await pilot.pause(0.08)

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn('draft: {"path": "/"}', rendered)
            self.assertIn("Preparing · 00:00 elapsed", rendered)
            self.assertNotIn("working...", rendered)
            self.assertNotIn("preparing tool call...", rendered.lower())

            app.tool_call("ls", {"path": "/"}, call_id="call-1")
            await pilot.pause()

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("call:", rendered)
            self.assertIn("Running · 00:00 elapsed", rendered)
            app.busy = False

    async def test_completed_eval_rearms_working_during_model_silence(self) -> None:
        """The quiet model phase after eval completion should remain visibly active."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True
            app.tool_call("eval", {"code": "1 + 1"}, call_id="call-eval")
            app.completed_tool_result("eval", "2", call_id="call-eval")

            await pilot.pause(0.08)

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("Completed in", rendered)
            self.assertIn("working...", rendered)
            app.busy = False

    async def test_cancel_turn_removes_waiting_and_tool_draft(self) -> None:
        """Cancellation should clear transient waiting and incomplete draft bubbles."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.query_one(ChatLog).show_waiting()
            await pilot.pause()
            self.assertIn("working...", renderable_plain(app.query_one(ChatLog).children[-1]))

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()
            app.system_message("turn cancelled", kind="warning")

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertNotIn("working...", rendered)
            self.assertEqual(app.status_state, "cancelling")

            app.busy = True
            app.turn_worker = FakeWorker()
            app.tool_call_delta("read_file", {"path": "README.md"}, call_id="call-read")
            await pilot.pause()
            self.assertIn("Preparing", renderable_plain(app.query_one(ChatLog).children[-1]))

            app._cancel_turn()
            await pilot.pause()

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertNotIn("README.md", rendered)

    async def test_unknown_context_usage_renders_pending(self) -> None:
        """A context limit without provider usage should not pretend to be measured."""
        session = {
            "id": "thread-pending",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 0,
            "dashboard": {},
            "events": [],
        }
        app = make_app(
            session=session,
            context_limit_tokens=10000,
            context_limit_source="lmstudio.api.v1.loaded_instance",
        )

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            status = renderable_plain(app.query_one(StatusBar))
            telemetry = renderable_plain(app.query_one("#telemetry-values", Static))
            self.assertIn("pending", status)
            self.assertIn("?/10.0k", status)
            self.assertNotIn("14/10.0k", status)
            self.assertNotIn("Ctx", telemetry)

    async def test_context_report_slash_and_header_share_one_open_action(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.open_context_report = AsyncMock()  # type: ignore[method-assign]
            prompt = app.query_one(PromptBox)
            before = len(app.query_one(ChatLog).children)

            await app.submit_prompt(PromptBox.Submitted(prompt, "/context-report"))
            await pilot.click("#context-status")
            await pilot.pause()

            self.assertEqual(app.open_context_report.await_count, 2)
            self.assertEqual(len(app.query_one(ChatLog).children), before)

    async def test_context_report_slash_opens_modal_without_chat_output(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            before = len(app.query_one(ChatLog).children)

            await app.submit_prompt(PromptBox.Submitted(prompt, "/context-report"))
            await pilot.pause()

            self.assertIsInstance(app.screen, ContextReportScreen)
            self.assertEqual(app.screen.report.current_tokens, 5512)
            self.assertNotEqual(app.screen.report.current_tokens, 45230)
            self.assertEqual(len(app.query_one(ChatLog).children), before)

    async def test_context_group_is_disabled_while_busy(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            context = app.query_one(ContextStatus)
            app.open_context_report = AsyncMock()  # type: ignore[method-assign]
            app.busy = True
            app._set_status(state="running")

            self.assertTrue(context.disabled)
            await pilot.click("#context-status")
            await pilot.pause()
            app.open_context_report.assert_not_awaited()

    async def test_pending_context_group_remains_clickable_while_idle(self) -> None:
        session = {
            "id": "thread-pending-click",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 0,
            "dashboard": {},
            "events": [],
        }
        app = make_app(session=session, context_limit_tokens=10000)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            context = app.query_one(ContextStatus)
            self.assertFalse(context.disabled)

            await pilot.click("#context-status")
            await pilot.pause()

            self.assertIsInstance(app.screen, ContextReportScreen)
            current = app.screen.query_one("#context-report-current")
            self.assertIn(
                "Current context",
                renderable_plain(current.query_one(".context-report-label", Static)),
            )
            self.assertIn(
                "pending",
                renderable_plain(current.query_one(".context-report-value", Static)),
            )

    async def test_header_badge_colours_terminal_states_and_animates_active_states(self) -> None:
        """The fixed operational badge should make every state immediately visible."""
        self.assertEqual(STATUS_STARTING_COLOR, "#9B91B8")
        self.assertEqual(TOOL_RUNNING_COLOR, "#5F9FC7")
        self.assertEqual(TOOL_COMPLETED_COLOR, "#6FA884")
        self.assertEqual(TOOL_CANCELLED_COLOR, "#B89B59")
        self.assertEqual(TOOL_FAILED_COLOR, "#D77D79")
        self.assertEqual(TOOL_DURATION_COLOR, "#98A5AC")
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            status = app.query_one(StatusBar)

            for state, label, colour in (
                ("ready", "● READY", TOOL_COMPLETED_COLOR),
                ("error", "× ERROR", TOOL_FAILED_COLOR),
            ):
                app._set_status(state=state)
                self.assertIn(label, renderable_plain(status))
                self.assert_styled_text(status, label, colour)

            for state, colour in (
                ("starting", STATUS_STARTING_COLOR),
                ("running", TOOL_RUNNING_COLOR),
                ("cancelling", TOOL_CANCELLED_COLOR),
            ):
                app._set_status(state=state)
                first = renderable_plain(status)
                app._tick_animations()
                second = renderable_plain(status)
                self.assertNotEqual(first, second)
                label = second.split(" | ")[2]
                self.assertTrue(label.endswith(state.upper()))
                self.assert_styled_text(status, label, colour)

            app._set_status(state="loading")
            self.assertIn("READY", renderable_plain(status))
            self.assertNotIn("LOADING", renderable_plain(status))

    async def test_blank_leading_assistant_text_does_not_create_empty_block(self) -> None:
        """Leading blank assistant deltas should be ignored until real text arrives."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            base_count = len(app.query_one(ChatLog).children)
            app.text_delta("\n\n")
            await pilot.pause()
            self.assertEqual(len(app.query_one(ChatLog).children), base_count)

            app.text_delta("\n\n## Summary")
            await pilot.pause()
            bubble = app.query_one(ChatLog).children[-1]
            self.assertEqual(str(bubble.border_title), "assistant")
            self.assertEqual(renderable_plain(bubble), "## Summary")

    async def test_restore_session_skips_blank_reasoning_blocks(self) -> None:
        """Blank persisted reasoning should not render as empty thinking boxes."""
        session = {
            "id": "thread-blank-reasoning",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 1,
            "dashboard": {},
            "events": [
                {"id": 1, "type": "user", "mode": "action", "text": "hello"},
                {"id": 2, "type": "reasoning", "mode": "action", "text": ""},
                {"id": 3, "type": "reasoning", "mode": "action", "text": "   \n"},
                {"id": 4, "type": "reasoning", "mode": "action", "text": "real thought"},
            ],
        }
        app = make_app(session=session)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            reasoning_blocks = [block for block in app.query_one(ChatLog).children if "reasoning" in block.classes]
            self.assertEqual(len(reasoning_blocks), 1)
            self.assertEqual(renderable_plain(reasoning_blocks[0]), "real thought")

    async def test_assistant_text_preserves_internal_markdown_newlines(self) -> None:
        """Assistant text should keep markdown paragraph breaks after visible text starts."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.text_delta("## Summary")
            app.text_delta("\n\nThe eval tool passed.")
            await pilot.pause()

            text = renderable_plain(app.query_one(ChatLog).children[-1])
            self.assertEqual(text, "## Summary\n\nThe eval tool passed.")

    async def test_compaction_after_tools_animates_and_handles_interruption(self):
        from tests.test_native_transcript import begin, read

        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            frontend = begin(app)
            for index in range(12):
                read(frontend, index=index)
            emitter = FrontendEmitter(frontend, session_id=app.core_session.id, turn_id="outer")
            emitter.compaction_started()
            await pilot.pause()
            chat = app.query_one("#chat-log", ChatLog)
            block = chat._compaction_block
            await wait_until(lambda: chat.region.overlaps(block.region))
            first = renderable_plain(block)
            self.assertIn("compacting context...", first)
            await wait_until(lambda: renderable_plain(block) != first)
            emitter.compaction_finished(success=False)
            await pilot.pause()
            self.assertEqual(renderable_plain(block), "context compaction interrupted")
            self.assertIsNone(chat._compaction_block)

    async def test_compaction_status_renders_and_completes(self) -> None:
        """Context compaction status should render and then mark completion."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.compaction_started()
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]
            first = renderable_plain(block)

            app.query_one(ChatLog).tick_compaction()
            await pilot.pause()
            animated = renderable_plain(block)

            app.compaction_finished()
            await pilot.pause()
            done = renderable_plain(block)

            self.assertIn("compacting context...", first)
            self.assertIn("compacting context...", animated)
            self.assertNotEqual(first, animated)
            self.assertIn("context compacted", done)

    async def test_cancel_turn_stops_compaction_spinner(self) -> None:
        """Cancelled compaction status should become terminal and non-animated."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.compaction_started()
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]
            self.assertIn("compacting context...", renderable_plain(block))

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()
            cancelled = renderable_plain(block)

            self.assertIn("context compaction cancelled", cancelled)
            self.assertNotIn("compacting context...", cancelled)

            app.query_one(ChatLog).tick_compaction()
            await pilot.pause()
            self.assertEqual(renderable_plain(block), cancelled)

    async def test_discard_reasoning_removes_current_thinking_block(self) -> None:
        """Late compaction detection should retract already-rendered reasoning."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.reasoning_delta("I am reviewing a normal request.")
            await pilot.pause()
            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("I am reviewing a normal request.", rendered)

            app.discard_reasoning()
            await pilot.pause()
            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertNotIn("I am reviewing a normal request.", rendered)

    async def test_info_message_renders_as_dedicated_block(self) -> None:
        """Info messages should use the first-class info box."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.system_message("context notice", kind="info")
            await pilot.pause()

            block = app.query_one(ChatLog).children[-1]
            self.assertEqual(str(getattr(block, "border_title", "")), "info")
            self.assertIn("info", block.classes)
            self.assertIn("context notice", renderable_plain(block))

    async def test_system_messages_do_not_change_lifecycle_or_stop_working(self) -> None:
        """Transcript presentation must not own the operational state machine."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            app.busy = True
            app._set_status(state="running")
            chat.show_waiting("working...", elapsed=True)
            started_at = chat._waiting_started_at

            app.system_message("finish the current turn before changing settings", kind="warning")
            await pilot.pause()

            self.assertEqual(app.status_state, "running")
            self.assertIsNotNone(chat._waiting_block)
            self.assertEqual(chat._waiting_started_at, started_at)

            app.busy = False
            app._set_status(state="error")
            app.system_message("no current Goal", kind="muted")
            await pilot.pause()
            self.assertEqual(app.status_state, "error")

    async def test_settings_close_is_passive_and_prebootstrap_save_requires_retry(self) -> None:
        """Settings should clear Error only after a real installed-runtime rebuild."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            app = make_app(workspace=Path(directory))
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.busy = True
                app._set_status(state="running")
                await app._run_settings_command()
                self.assertEqual(app.status_state, "running")

                app.busy = False
                app._set_status(state="error")
                with patch.object(app, "_handle_settings_command", return_value=True):
                    await app._run_settings_command()
                self.assertEqual(app.status_state, "error")

                unchanged, unchanged_message = await app._apply_settings(
                    deepcopy(app.application.config["settings"])
                )
                self.assertTrue(unchanged)
                self.assertEqual(unchanged_message, "settings unchanged")

                app.ready = False
                application = app.application
                app.application = None
                updated = set_rubric_enabled(
                    deepcopy(application.config["settings"]),
                    not rubric_enabled(application.config),
                )
                saved, message = await app._apply_settings(updated)

                self.assertTrue(saved)
                self.assertEqual(message, "settings saved; MIRA is not ready; Reload Runtime required")
                self.assertEqual(app.status_state, "error")

    async def test_context_overflow_notice_stays_separate_from_compaction_block(self) -> None:
        """Context-overflow copy should render as info, not inside compacting status."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            set_context_overflow_notice("Provider context limit reached. Compacting older context and retrying.")
            FrontendEmitter(app.application.frontend).compaction_started()
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            info = blocks[-2]
            compaction = blocks[-1]
            self.assertEqual(str(getattr(info, "border_title", "")), "info")
            self.assertIn("Provider context limit reached", renderable_plain(info))
            self.assertEqual(str(getattr(compaction, "border_title", "")), "mira")
            self.assertIn("compacting context...", renderable_plain(compaction))
            self.assertNotIn("Provider context limit", renderable_plain(compaction))

    async def test_context_notice_is_not_classified_by_compaction_wording(self) -> None:
        """Context notices should render without phrase-based classification."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            set_context_overflow_notice(
                "The user wants me to extract the most important context from this conversation history. "
                "Key information to extract: Session intent, Summary, Artifacts, Next Steps."
            )
            FrontendEmitter(app.application.frontend).compaction_started()
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            self.assertEqual(str(getattr(blocks[-2], "border_title", "")), "info")
            self.assertIn("Key information to extract", renderable_plain(blocks[-2]))
            self.assertEqual(str(getattr(blocks[-1], "border_title", "")), "mira")
            self.assertIn("compacting context...", renderable_plain(blocks[-1]))

    async def test_escaped_context_overflow_renders_info_and_ready_state(self) -> None:
        """An escaped context overflow should not become a red error block."""
        app = make_app()
        notice = "Context limit pressure detected. Compacting older context and retrying."

        async def fake_run_user_turn(**kwargs: Any) -> None:
            raise context_overflow_error("provider context limit reached", notice)

        with patch("core.application.session.run_user_turn", fake_run_user_turn):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "hello"))
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn(notice, rendered)
                self.assertNotIn("MIRA simulated a context overflow", rendered)
                self.assertFalse(any("error" in block.classes for block in app.query_one(ChatLog).children))
                self.assertEqual(app.status_state, "ready")
                self.assertFalse(prompt.disabled)

    async def test_waiting_indicator_reappears_after_compaction_if_still_busy(self) -> None:
        """After compaction, MIRA should show working again while waiting silently."""
        app = make_app()
        app._waiting_delay_seconds = 0.05

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.busy = True

            app.compaction_started()
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]

            app.compaction_finished()
            await pilot.pause(0.08)

            blocks = list(app.query_one(ChatLog).children)
            self.assertIn("context compacted", renderable_plain(block))
            self.assertIn("working...", renderable_plain(blocks[-1]))
            app.busy = False

    async def test_startup_loading_splash_renders_before_bootstrap_finishes(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()
        fixture = make_app()
        fixture.application.open_session = AsyncMock(return_value=fixture.core_session)
        async def start(**kwargs):
            started.set()
            await release.wait()
            return fixture.application
        app = MiraApp(workspace=Path("."), config={})
        with patch("ui.textual.app.MiraApplication.start", new=start):
            async with app.run_test(size=(100, 30)) as pilot:
                await asyncio.wait_for(started.wait(), timeout=2)
                await pilot.pause()
                self.assertFalse(app.ready)
                loading_text = renderable_plain(app.query_one(ChatLog).children[0])
                self.assertIn(VERSION, loading_text)
                self.assertIn("loading model metadata", loading_text)
                self.assertIn("STARTING", renderable_plain(app.query_one(StatusBar)))
                release.set()
                await wait_until(lambda: app.ready)


    async def test_fast_mcp_batch_never_mounts_activity_cell(self) -> None:
        app = make_app()
        app._mcp_reveal_delay_seconds = 0.05
        async with app.run_test(size=(100, 30)) as pilot:
            start = mcp_activity_snapshot(
                "fast",
                rows=[
                    {
                        "name": "fetch",
                        "stage": "active",
                        "status": "Starting",
                        "error": "",
                        "latest_stderr_line": "",
                        "tool_count": 0,
                    }
                ],
            )
            app.mcp_activity("initializing", start)
            app.mcp_activity(
                "initialized",
                mcp_activity_snapshot(
                    "fast",
                    finished=True,
                    successful=True,
                    rows=[{**start["servers"][0], "stage": "complete", "status": "Available"}],
                ),
            )
            await pilot.pause(0.08)
            self.assertEqual(list(app.query_one(ChatLog).query(".mcp-activity")), [])

    async def test_slow_grouped_mcp_batch_updates_and_collapses_in_place(self) -> None:
        app = make_app()
        app._mcp_reveal_delay_seconds = 0.05
        async with app.run_test(size=(100, 32)) as pilot:
            events_before = deepcopy(app.core_session.record.get("events"))
            rows = [
                {
                    "name": "memory",
                    "stage": "complete",
                    "status": "Available",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 8,
                    "prompt_count": 1,
                    "resource_count": 2,
                },
                {
                    "name": "fetch",
                    "stage": "active",
                    "status": "Starting",
                    "error": "",
                    "latest_stderr_line": "Downloading cryptography",
                    "tool_count": 0,
                },
                {
                    "name": "filesystem",
                    "stage": "waiting",
                    "status": "Disabled",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 0,
                },
                {
                    "name": "github",
                    "stage": "disabled",
                    "status": "Disabled",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 0,
                },
            ]
            app.mcp_activity("initializing", mcp_activity_snapshot("slow", rows=rows))
            await pilot.pause(0.08)
            cells = list(app.query_one(ChatLog).query(".mcp-activity"))
            self.assertEqual(len(cells), 1)
            cell = cells[0]
            rendered = compositor_plain(app)
            self.assertIn("Downloading cryptography", rendered)
            self.assertIn("filesystem    Waiting", rendered)
            self.assertIn("github    Disabled", rendered)
            self.assertGreater(cell.region.height, 2)
            self.assertLessEqual(cell.region.height, 12)
            painted_lines = compositor_widget_lines(app, cell)
            row_indexes = [
                next(index for index, line in enumerate(painted_lines) if name in line)
                for name in ("memory", "fetch", "filesystem", "github")
            ]
            self.assertEqual(row_indexes, list(range(row_indexes[0], row_indexes[0] + 4)))

            progress_rows = [dict(row) for row in rows]
            progress_rows[1]["latest_stderr_line"] = "Downloaded cryptography"
            app.mcp_activity(
                "initializing",
                mcp_activity_snapshot("slow", rows=progress_rows),
            )
            await pilot.pause()
            self.assertIs(list(app.query_one(ChatLog).query(".mcp-activity"))[0], cell)
            self.assertIn("Downloaded cryptography", compositor_plain(app))

            completed_rows = [
                {**row, "stage": "complete", "status": "Available"}
                for row in rows[:3]
            ] + [rows[3]]
            app.mcp_activity(
                "initialized",
                mcp_activity_snapshot(
                    "slow",
                    finished=True,
                    successful=True,
                    rows=completed_rows,
                ),
            )
            await pilot.pause()
            self.assertIs(list(app.query_one(ChatLog).query(".mcp-activity"))[0], cell)
            self.assertIn(
                "MCP 3/4 available · 8 tools · 1 prompt · 2 resources",
                cell.content.plain,
            )
            painted = compositor_plain(app)
            self.assertIn("MCP 3/4 available", painted)
            self.assertIn("resources", painted)
            self.assertLessEqual(cell.region.height, 4)
            self.assertEqual(app.core_session.record.get("events"), events_before)

    async def test_startup_and_reload_match_status_button_counts_and_keep_disabled_rows(self) -> None:
        from tests.test_mcp import PanelManager

        manager = PanelManager()
        template = vars(manager.servers["one"])

        def state(name: str, status: str) -> SimpleNamespace:
            return SimpleNamespace(
                **{
                    **template,
                    "name": name,
                    "status": status,
                    "tools": [],
                    "tool_metadata": [],
                    "prompts": [],
                    "resources": [],
                }
            )

        manager.servers = {
            "learn": state("learn", "Available"),
            "search": state("search", "Partially available"),
            "docs": state("docs", "Disabled"),
            "github": state("github", "Disabled"),
            "example": state("example", "Disabled"),
        }
        app = make_app(mcp_manager=manager)
        app._mcp_reveal_delay_seconds = 0.01
        rows = [
            {
                "name": "learn",
                "stage": "complete",
                "status": "Available",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 0,
            },
            {
                "name": "search",
                "stage": "complete",
                "status": "Partially available",
                "error": "prompt discovery unavailable",
                "latest_stderr_line": "",
                "tool_count": 0,
            },
            {
                "name": "docs",
                "stage": "active",
                "status": "Starting",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 0,
            },
            *[
                {
                    "name": name,
                    "stage": "disabled",
                    "status": "Disabled",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 0,
                }
                for name in ("github", "example")
            ],
        ]

        async with app.run_test(size=(110, 35)) as pilot:
            button = app.query_one("#mcp-status-button", Button)
            self.assertIn("MCP 2/5", button.label.plain)

            app.mcp_activity("initializing", mcp_activity_snapshot("counts-startup", rows=rows))
            await pilot.pause(0.03)
            startup = list(app.query_one(ChatLog).query(".mcp-activity"))[-1]
            self.assertIn("2 / 5 available", startup.content.plain)
            self.assertNotIn("ready", startup.content.plain.splitlines()[0].lower())
            self.assertIn("github    Disabled", startup.content.plain)
            self.assertIn("example    Disabled", startup.content.plain)
            self.assertIn("2 / 5 available", compositor_plain(app))

            app.mcp_activity(
                "initializing",
                mcp_activity_snapshot("counts-reload", kind="reload", rows=rows),
            )
            await pilot.pause(0.03)
            reload_cell = list(app.query_one(ChatLog).query(".mcp-activity"))[-1]
            self.assertIn("MCP RELOAD", reload_cell.content.plain)
            self.assertIn("2 / 5 available", reload_cell.content.plain)
            self.assertIn("github    Disabled", reload_cell.content.plain)
            self.assertIn("example    Disabled", reload_cell.content.plain)

    async def test_global_success_and_restart_success_use_their_own_capability_scope(self) -> None:
        app = make_app()
        app._mcp_reveal_delay_seconds = 0.01
        startup_rows = [
            {
                "name": "fetch",
                "stage": "complete",
                "status": "Available",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 1,
                "prompt_count": 0,
                "resource_count": 0,
            },
            {
                "name": "disabled",
                "stage": "disabled",
                "status": "Disabled",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 0,
                "prompt_count": 0,
                "resource_count": 0,
            },
        ]
        reload_rows = [
            {
                "name": "learn",
                "stage": "complete",
                "status": "Available",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 1,
                "prompt_count": 1,
                "resource_count": 2,
            },
            {
                "name": "search",
                "stage": "complete",
                "status": "Available",
                "error": "",
                "latest_stderr_line": "",
                "tool_count": 5,
                "prompt_count": 2,
                "resource_count": 2,
            },
            *[
                {
                    "name": name,
                    "stage": "disabled",
                    "status": "Disabled",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 0,
                    "prompt_count": 0,
                    "resource_count": 0,
                }
                for name in ("disabled-a", "disabled-b", "disabled-c")
            ],
        ]
        restart_row = {
            "name": "fetch",
            "stage": "complete",
            "status": "Available",
            "error": "",
            "latest_stderr_line": "",
            "tool_count": 2,
            "prompt_count": 0,
            "resource_count": 1,
        }

        async with app.run_test(size=(110, 35)) as pilot:
            for batch_id, kind, rows in (
                ("startup-success", "startup", startup_rows),
                ("reload-success", "reload", reload_rows),
            ):
                active = [{**rows[0], "stage": "active", "status": "Starting"}, *rows[1:]]
                app.mcp_activity(
                    "initializing",
                    mcp_activity_snapshot(batch_id, kind=kind, rows=active),
                )
                await pilot.pause(0.03)
                app.mcp_activity(
                    "initialized",
                    mcp_activity_snapshot(
                        batch_id,
                        kind=kind,
                        finished=True,
                        successful=True,
                        rows=rows,
                    ),
                )
                await pilot.pause()

            cells = list(app.query_one(ChatLog).query(".mcp-activity"))
            self.assertIn(
                "MCP 1/2 available · 1 tool · 0 prompts · 0 resources",
                cells[-2].content.plain,
            )
            self.assertIn(
                "MCP 2/5 available · 6 tools · 3 prompts · 4 resources",
                cells[-1].content.plain,
            )

            active_restart = {**restart_row, "stage": "active", "status": "Restarting"}
            app.mcp_activity(
                "initializing",
                mcp_activity_snapshot("restart-success", kind="restart", rows=[active_restart]),
            )
            await pilot.pause(0.03)
            restart_snapshot = mcp_activity_snapshot(
                "restart-success",
                kind="restart",
                finished=True,
                successful=True,
                rows=[restart_row],
                usable_count=2,
                configured_count=5,
            )
            restart_snapshot["counts"].update({"tools": 99, "prompts": 99, "resources": 99})
            app.mcp_activity("initialized", restart_snapshot)
            await pilot.pause()
            restart_cell = list(app.query_one(ChatLog).query(".mcp-activity"))[-1]
            self.assertIn("✓ fetch · Ready", restart_cell.content.plain)
            self.assertIn("2 tools · 0 prompts · 1 resource", restart_cell.content.plain)
            self.assertNotIn("1 server", restart_cell.content.plain)
            self.assertNotIn("99", restart_cell.content.plain)
            await wait_until(lambda: "✓ fetch · Ready" in compositor_plain(app))
            self.assertIn("✓ fetch · Ready", compositor_plain(app))

    async def test_failed_reload_activity_stays_at_current_chat_position(self) -> None:
        app = make_app()
        app._mcp_reveal_delay_seconds = 0.02
        async with app.run_test(size=(100, 30)) as pilot:
            chat = app.query_one(ChatLog)
            chat.system_message("before reload", kind="info")
            rows = [
                {
                    "name": "fetch",
                    "stage": "active",
                    "status": "Restarting",
                    "error": "",
                    "latest_stderr_line": "",
                    "tool_count": 0,
                }
            ]
            app.mcp_activity(
                "initializing",
                mcp_activity_snapshot("reload", kind="reload", rows=rows),
            )
            await pilot.pause(0.04)
            cell = list(chat.query(".mcp-activity"))[0]
            self.assertIs(chat.children[-1], cell)
            self.assertIn("Restarting…", cell.content.plain)

            failed = [{**rows[0], "stage": "complete", "status": "Failed", "error": "ModuleNotFoundError: foo"}]
            app.mcp_activity(
                "initialized",
                mcp_activity_snapshot("reload", kind="reload", finished=True, rows=failed),
            )
            await pilot.pause()
            rendered = compositor_plain(app)
            self.assertIn("1 problem", rendered)
            self.assertIn("ModuleNotFoundError: foo", rendered)

    async def test_large_mcp_batch_keeps_the_complete_configured_snapshot(self) -> None:
        app = make_app()
        app._mcp_reveal_delay_seconds = 0.01
        rows = [
            {
                "name": f"server-{index}",
                "stage": "active" if index == 0 else "disabled" if index % 2 else "waiting",
                "status": "Starting" if index == 0 else "Disabled",
                "error": "",
                "latest_stderr_line": "" if index == 0 else "unused historical stderr",
                "tool_count": 0,
            }
            for index in range(12)
        ]
        async with app.run_test(size=(100, 35)) as pilot:
            app.mcp_activity("initializing", mcp_activity_snapshot("large", rows=rows))
            await pilot.pause(0.03)
            cell = list(app.query_one(ChatLog).query(".mcp-activity"))[0]
            for index in range(12):
                self.assertIn(f"server-{index}", cell.content.plain)
            self.assertNotIn("\n… ", cell.content.plain)
            self.assertNotIn("unused historical stderr", cell.content.plain)
            chat = app.query_one(ChatLog)
            chat.scroll_to(y=chat.max_scroll_y, animate=False, force=True, immediate=True)
            await pilot.pause()
            self.assertIn("server-11    Disabled", compositor_plain(app))

    async def test_initial_mcp_activity_is_preserved_between_splash_and_history(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 30)) as pilot:
            chat = app.query_one(ChatLog)
            chat.clear_log()
            chat.startup_loading(workspace=".")
            chat.show_mcp_activity(
                mcp_activity_snapshot(
                    "initial",
                    rows=[
                        {
                            "name": "fetch",
                            "stage": "active",
                            "status": "Starting",
                            "error": "",
                            "latest_stderr_line": "Installing packages",
                            "tool_count": 0,
                        }
                    ],
                )
            )
            await pilot.pause()
            chat.clear_log(preserve_startup_activity=True)
            chat.startup(model_name="test", session_id="session", workspace=".")
            chat.restore_session(
                {
                    "events": [
                        {
                            "id": 1,
                            "type": "user",
                            "text": "persisted message",
                            "created_at": "2026-01-01T00:00:00+00:00",
                        }
                    ]
                }
            )
            children = list(chat.children)
            self.assertTrue(children[0].has_class("startup"))
            self.assertTrue(children[1].has_class("mcp-activity"))
            self.assertTrue(children[2].has_class("user"))

    async def test_alt_q_cancels_running_turn(self) -> None:
        """Alt+Q should confirm before cancelling a running turn."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            worker = FakeWorker()
            app.busy = True
            app.turn_worker = worker

            await pilot.press("alt+q")
            await pilot.pause()
            self.assertFalse(worker.cancelled)
            self.assertEqual(renderable_plain(app.query_one("#prompt-panel-title", Static)), "Cancel Turn?")
            self.assertEqual(
                [button.label.plain for button in app.query_one(PromptPanel).query(Button)],
                ["Yes (y)", "No (n)"],
            )

            await pilot.press("n")
            await pilot.pause()
            self.assertFalse(worker.cancelled)

            await pilot.press("alt+q")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause()

            self.assertTrue(worker.cancelled)
            self.assertEqual(app.status_state, "cancelling")

    async def test_alt_q_confirms_idle_exit(self) -> None:
        """Alt+Q should not quit an idle app without confirmation."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "exit") as exit_app:
                await pilot.press("alt+q")
                await pilot.pause()
                self.assertEqual(renderable_plain(app.query_one("#prompt-panel-title", Static)), "Exit MIRA?")
                self.assertEqual(
                    [button.label.plain for button in app.query_one(PromptPanel).query(Button)],
                    ["Yes (y)", "No (n)"],
                )

                await pilot.press("n")
                await pilot.pause()
                exit_app.assert_not_called()

                await pilot.press("alt+q")
                await pilot.pause()
                await pilot.press("y")
                await pilot.pause()
                exit_app.assert_called_once()

    async def test_ctrl_c_copies_prompt_selection_through_priority_binding(self) -> None:
        """Ctrl+C should copy focused prompt text instead of interrupting."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            prompt.value = "copy this"
            prompt.select_all()

            with (
                patch.object(app, "copy_to_clipboard") as copy,
                patch.object(app, "action_interrupt_or_quit") as interrupt,
            ):
                await pilot.press("ctrl+c")
                await pilot.pause()

            copy.assert_called_once_with("copy this")
            interrupt.assert_not_called()

    async def test_ctrl_c_prefers_user_and_assistant_screen_selections_while_prompt_focused(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.user_message("selected user text")
            chat.assistant_message("selected assistant text")
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            prompt.value = "stale prompt selection"
            prompt.select_all()
            prompt.focus()
            user_block = chat.query_one(".message.user", Static)
            assistant_block = chat.query_one(".message.assistant .assistant-body", Static)

            for block, expected in (
                (user_block, "selected user text"),
                (assistant_block, "selected assistant text"),
            ):
                app.screen.selections = {block: SELECT_ALL}
                with patch.object(app, "copy_to_clipboard") as copy:
                    await pilot.press("ctrl+c")
                    await pilot.pause()
                copy.assert_called_once_with(expected)

    async def test_ctrl_c_copies_chat_selection_after_bubble_click(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.assistant_message("clicked assistant text")
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            assistant_block = chat.query_one(".message.assistant .assistant-body", Static)
            await wait_until(lambda: assistant_block.region.bottom <= chat.region.bottom)

            prompt.focus()
            await pilot.click(assistant_block, offset=(1, 1))
            await pilot.pause()
            self.assertFalse(prompt.has_focus)
            app.screen.selections = {assistant_block: SELECT_ALL}

            with patch.object(app, "copy_to_clipboard") as copy:
                await pilot.press("ctrl+c")
                await pilot.pause()

            copy.assert_called_once_with("clicked assistant text")

    async def test_assistant_display_switches_between_text_and_markdown(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.assistant_message("## Render this response")
            await pilot.pause()
            bubble = chat.query_one(".message.assistant")
            switcher = bubble.query_one(".assistant-body-switcher", ContentSwitcher)
            button = bubble.query_one(".assistant-display", Button)

            self.assertEqual(switcher.current, "assistant-text")
            self.assertEqual(button.label.plain, "Markdown")

            button.press()
            await pilot.pause()
            self.assertEqual(switcher.current, "assistant-markdown")
            self.assertEqual(button.label.plain, "Text")

            button.press()
            await pilot.pause()
            self.assertEqual(switcher.current, "assistant-text")
            self.assertEqual(button.label.plain, "Markdown")

    async def test_assistant_copy_button_copies_text_and_restarts_feedback(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.assistant_message("copy the complete assistant response")
            await pilot.pause()
            bubble = chat.query_one(".message.assistant")
            button = bubble.query_one(".assistant-copy", Button)
            bubble.FEEDBACK_SECONDS = 0.05

            with patch.object(app, "copy_to_clipboard") as copy:
                button.press()
                await pilot.pause(0.03)
                button.press()
                await pilot.pause(0.03)

                self.assertEqual(button.label.plain, "Copied")
                self.assertEqual(copy.call_count, 2)
                self.assertEqual(copy.call_args_list[0].args, ("copy the complete assistant response",))
                self.assertEqual(copy.call_args_list[1].args, ("copy the complete assistant response",))

                await wait_until(lambda: button.label.plain == "Copy")

            self.assertEqual(button.label.plain, "Copy")
            self.assertEqual(button.region.width, 10)
            self.assertEqual(button.region.height, 1)
            self.assertEqual(button.styles.background, Color.parse("#151f22"))

            button.focus()
            await pilot.pause()
            self.assertEqual(str(button.styles.text_style), "none")

            model_button = app.query_one("#model-trigger-main", Button)
            model_button.focus()
            await pilot.pause()
            self.assertEqual(str(model_button.styles.text_style), "not reverse")

    async def test_correction_bubble_keeps_rejected_prose_and_shows_retry_prompt(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.text_delta("I'll research that next.\nRESPONSE_STATUS: NEEDS_RESEARCH")
            chat.correction(
                {
                    "check_name": "Response",
                    "workflow": "Plan",
                    "failed_check": (
                        "RESPONSE_STATUS: NEEDS_RESEARCH was declared without a tool call."
                    ),
                    "retry_prompt": "Perform that research now.",
                    "attempt": 1,
                    "max_retries": 2,
                }
            )
            chat.text_delta("Research complete.\nRESPONSE_STATUS: COMPLETE")
            await pilot.pause()

            assistants = list(chat.query(".message.assistant"))
            corrections = list(chat.query(".message.correction"))
            self.assertEqual(
                [renderable_plain(block) for block in assistants],
                [
                    "I'll research that next.\nRESPONSE_STATUS: NEEDS_RESEARCH",
                    "Research complete.\nRESPONSE_STATUS: COMPLETE",
                ],
            )
            self.assertEqual(len(corrections), 1)
            correction = renderable_plain(corrections[0])
            self.assertIn("Workflow: Plan", correction)
            self.assertIn("Check failed: RESPONSE_STATUS: NEEDS_RESEARCH", correction)
            self.assertIn("Retry prompt: Perform that research now.", correction)
            self.assertIn("Retry 1 of 2", correction)
            self.assertEqual(corrections[0].styles.border_top[1], Color.parse("#7D9BD1"))
            self.assertEqual(corrections[0].styles.color, Color.parse("#DCE6FA"))

            chat.system_message("Proceed carefully.", kind="warning")
            await pilot.pause()
            warning = list(chat.query(".message.warning"))[-1]
            self.assertEqual(warning.styles.border_top[1], Color.parse("#E07A3F"))
            self.assertEqual(warning.styles.color, Color.parse("#F5C7A9"))

    async def test_ctrl_c_copies_chat_selection_with_container_or_no_focus(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.user_message("focus independent")
            await pilot.pause()
            user_block = chat.query_one(".message.user", Static)

            for focus in (chat, None):
                if focus is None:
                    app.screen.set_focus(None)
                else:
                    focus.focus()
                app.screen.selections = {user_block: SELECT_ALL}
                with patch.object(app, "copy_to_clipboard") as copy:
                    await pilot.press("ctrl+c")
                    await pilot.pause()
                copy.assert_called_once_with("focus independent")

    async def test_ctrl_c_copies_multi_widget_screen_selection_once(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.user_message("first selected block")
            chat.assistant_message("second selected block")
            await pilot.pause()
            user_block = chat.query_one(".message.user", Static)
            assistant_block = chat.query_one(".message.assistant .assistant-body", Static)
            app.screen.selections = {
                user_block: SELECT_ALL,
                assistant_block: SELECT_ALL,
            }

            with patch.object(app, "copy_to_clipboard") as copy:
                await pilot.press("ctrl+c")
                await pilot.pause()

            copy.assert_called_once_with("first selected block\nsecond selected block")

    async def test_ctrl_c_treats_empty_screen_selection_as_prompt_fallback(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            prompt.value = "prompt fallback"
            prompt.select_all()
            prompt.focus()

            with (
                patch.object(app.screen, "get_selected_text", return_value=""),
                patch.object(app, "copy_to_clipboard") as copy,
            ):
                await pilot.press("ctrl+c")
                await pilot.pause()

            copy.assert_called_once_with("prompt fallback")

    async def test_ctrl_c_with_no_selection_is_a_quiet_no_op(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            prompt.value = "keep prompt"
            prompt.cursor_location = prompt.document.end
            worker = FakeWorker()
            app.busy = True
            app.turn_worker = worker

            with (
                patch.object(app, "copy_to_clipboard") as copy,
                patch.object(app, "exit") as exit_app,
            ):
                await pilot.press("ctrl+c")
                await pilot.pause()

            copy.assert_not_called()
            exit_app.assert_not_called()
            self.assertFalse(worker.cancelled)
            self.assertEqual(prompt.value, "keep prompt")

    async def test_ctrl_x_and_ctrl_v_prompt_behavior_is_unchanged(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            prompt.value = "cut this"
            prompt.select_all()

            with patch.object(app, "copy_to_clipboard") as copy:
                await pilot.press("ctrl+x")
                await pilot.pause()

            copy.assert_called_once_with("cut this")
            self.assertEqual(prompt.value, "")

            app._clipboard = "paste this"
            await pilot.press("ctrl+v")
            await pilot.pause()
            self.assertEqual(prompt.value, "paste this")

    async def test_windows_clipboard_updates_textual_state_and_writes_once(self) -> None:
        app = make_app()

        with patch("ui.textual.app.set_windows_clipboard") as native_copy:
            app.copy_to_clipboard("native copy")

        self.assertEqual(app.clipboard, "native copy")
        native_copy.assert_called_once_with("native copy")

    async def test_windows_clipboard_failure_does_not_escape(self) -> None:
        app = make_app()

        with patch("ui.textual.app.set_windows_clipboard", side_effect=OSError("busy")):
            app.copy_to_clipboard("kept internally")

        self.assertEqual(app.clipboard, "kept internally")

    async def test_non_windows_clipboard_keeps_textual_behavior(self) -> None:
        app = make_app()

        with (
            patch("ui.textual.app.sys.platform", "linux"),
            patch.object(App, "copy_to_clipboard") as textual_copy,
        ):
            app.copy_to_clipboard("portable copy")

        textual_copy.assert_called_once_with("portable copy")

    async def test_alt_q_cancels_running_turn_during_prompt(self) -> None:
        """Alt+Q should still cancel when another in-window prompt is active."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt_task = asyncio.create_task(
                app._prompt_choice("Approval", "Run this tool?", [("y", "y yes"), ("n", "n no")])
            )
            await pilot.pause()

            worker = FakeWorker()
            app.busy = True
            app.turn_worker = worker

            with patch.object(app, "exit") as exit_app:
                await pilot.press("alt+q")
                await pilot.pause()

                self.assertTrue(worker.cancelled)
                self.assertEqual(app.status_state, "cancelling")
                exit_app.assert_not_called()

            await pilot.press("n")
            self.assertEqual(await prompt_task, "n")

    async def test_loading_past_session_replays_ordered_events(self) -> None:
        """Selecting an older session should rebuild its visible transcript."""
        workspace = Path(".")
        past_session = {
            "id": "past-1",
            "workspace": str(workspace),
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 2,
            "events": [
                {
                    "id": 1,
                    "type": "compaction",
                    "cutoff_index": 2,
                    "file_path": "/.mira/conversation_history/past-1.md",
                    "summary": "Older turns compacted for replay testing.",
                    "created_at": "2026-01-01T00:01:00+00:00",
                },
                {
                    "id": 2,
                    "type": "info",
                    "mode": "action",
                    "created_at": "2026-01-01T00:01:30+00:00",
                    "text": "Provider context limit reached.",
                },
                {
                    "id": 3,
                    "type": "user",
                    "mode": "planning",
                    "created_at": "2026-01-01T00:02:00+00:00",
                    "text": "make a plan",
                },
                {
                    "id": 4,
                    "type": "assistant",
                    "mode": "planning",
                    "created_at": "2026-01-01T00:02:01+00:00",
                    "text": "plan saved",
                },
            ],
        }

        app = make_app(workspace=workspace)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            past_core = MiraSession(app.application, past_session)
            with patch.object(
                app.application,
                "open_session",
                new=AsyncMock(return_value=past_core),
            ):
                await app._load_session("past-1")
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            rendered = "\n".join(renderable_plain(block) for block in blocks)
            titles = [str(getattr(block, "border_title", "")) for block in blocks]

            self.assertIn("session compacted", titles)
            self.assertIn("info", titles)
            self.assertIn("you (plan)", titles)
            self.assertIn("assistant", titles)
            self.assertIn("Older turns compacted", rendered)
            self.assertIn("Provider context limit reached.", rendered)
            self.assertIn("/.mira/conversation_history/past-1.md", rendered)
            self.assertIn("make a plan", rendered)
            self.assertIn("plan saved", rendered)

    async def test_restore_session_timestamps_all_persisted_bubble_titles(self) -> None:
        """Persisted session events should replay with JSON-backed timestamp titles."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-06-24T09:00:00+08:00",
            "turns": 1,
            "events": [
                {
                    "id": 1,
                    "type": "user",
                    "mode": "action",
                    "created_at": "2026-06-24T09:01:00+08:00",
                    "text": "hello",
                },
                {
                    "id": 2,
                    "type": "user",
                    "mode": "planning",
                    "created_at": "2026-06-24T09:02:00+08:00",
                    "text": "plan it",
                },
                {
                    "id": 3,
                    "type": "assistant",
                    "mode": "action",
                    "created_at": "2026-06-24T09:03:00+08:00",
                    "text": "hi",
                },
                {
                    "id": 4,
                    "type": "reasoning",
                    "mode": "action",
                    "created_at": "2026-06-24T09:04:00+08:00",
                    "text": "thinking",
                },
                {
                    "id": 5,
                    "type": "info",
                    "mode": "action",
                    "created_at": "2026-06-24T09:05:00+08:00",
                    "text": "info",
                },
                {
                    "id": 6,
                    "type": "system_error",
                    "mode": "action",
                    "created_at": "2026-06-24T09:06:00+08:00",
                    "text": "broken",
                },
                {
                    "id": 7,
                    "type": "interrupted",
                    "mode": "action",
                    "created_at": "2026-06-24T09:07:00+08:00",
                    "text": "stopped",
                },
                {
                    "id": 8,
                    "type": "tool_call",
                    "mode": "action",
                    "created_at": "2026-06-24T09:08:00+08:00",
                    "name": "read_file",
                    "args": {"path": "README.md"},
                    "call_id": "call-1",
                },
                {
                    "id": 9,
                    "type": "tool_result",
                    "mode": "action",
                    "created_at": "2026-06-24T09:09:00+08:00",
                    "name": "read_file",
                    "output": "contents",
                    "call_id": "call-1",
                },
                {
                    "id": 10,
                    "type": "delegation",
                    "mode": "action",
                    "created_at": "2026-06-24T09:10:00+08:00",
                    "calls": [
                        {
                            "name": "task",
                            "args": {"description": "check timestamps", "subagent_type": "general-purpose"},
                        }
                    ],
                },
                {
                    "id": 11,
                    "type": "subagent",
                    "mode": "action",
                    "created_at": "2026-06-24T09:11:00+08:00",
                    "name": "general-purpose [luna]",
                    "status": "DONE",
                    "task_input": "check timestamps",
                    "output": "done",
                },
                {
                    "id": 12,
                    "type": "compaction",
                    "mode": "action",
                    "created_at": "2026-06-24T09:12:00+08:00",
                    "summary": "older context",
                    "file_path": ".mira/conversation_history/thread.md",
                    "cutoff_index": 3,
                },
            ],
        }
        app = make_app(session=session)

        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            titles = [str(getattr(block, "border_title", "")).replace("\\", "") for block in blocks]
            subtitles = [str(getattr(block, "border_subtitle", "")) for block in blocks]

            self.assertIn("you", titles)
            self.assertIn("you (plan)", titles)
            self.assertIn("assistant", titles)
            self.assertIn("thinking", titles)
            self.assertIn("info", titles)
            self.assertIn("error", titles)
            self.assertIn("warning", titles)
            self.assertIn("tool - read_file", titles)
            self.assertNotIn("task", titles)
            self.assertIn("subagent - general-purpose [luna]", titles)
            self.assertIn("session compacted", titles)
            for minute in range(1, 13):
                if minute in {9, 10}:
                    continue
                self.assertIn(f"2026-06-24 09:{minute:02d}", subtitles)

    async def test_unchanged_context_metadata_does_not_rebuild_agents(self) -> None:
        """A matching refreshed context window should avoid rebuilding both agents."""
        app = make_app(config=managed_model_config(provider="lmstudio", model="local-model"))

        async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
            return ModelMetadata(8192, "lmstudio.api.v1.loaded_instance")

        with (
            patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()),
            patch("config.metadata.infer_model_metadata", infer_metadata),
            patch("agent.factory.build_agent") as build_agent,
            patch("agent.factory.build_plan_agent") as build_plan_agent,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await type(app.application)._refresh_model(app.application)

        build_agent.assert_not_called()
        build_plan_agent.assert_not_called()

    async def test_changed_context_metadata_rebuilds_agents_once(self) -> None:
        """A changed context window should rebuild action and planning agents once."""
        store = FakeStore()
        app = make_app(
            store=store,
            config=managed_model_config(provider="lmstudio", model="local-model"),
        )

        async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
            return ModelMetadata(10000, "lmstudio.api.v1.loaded_instance")

        with (
            patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()),
            patch("config.metadata.infer_model_metadata", infer_metadata),
            patch("agent.factory.build_agent", return_value="new-agent") as build_agent,
            patch("agent.factory.build_plan_agent", return_value="new-plan-agent") as build_plan_agent,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await type(app.application)._refresh_model(app.application)

        self.assertEqual(app.core_session.agent, "new-agent")
        self.assertEqual(app.core_session.plan_agent, "new-plan-agent")
        self.assertEqual(app.context_limit_tokens, 10000)
        self.assertEqual(app.context_limit_source, "lmstudio.api.v1.loaded_instance")
        self.assertEqual(build_agent.call_count, 1)
        self.assertEqual(build_plan_agent.call_count, 1)
        self.assertEqual(len(store.saves), 1)

    async def test_help_command_renders_as_one_command_panel(self) -> None:
        """Help should render all four reference sections in one ordered block."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)

            await app.submit_prompt(PromptBox.Submitted(prompt, "/help"))
            await pilot.pause()

            command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
            self.assertEqual(len(command_blocks), 1)
            output = renderable_plain(command_blocks[0])
            key_index = output.index("Key bindings")
            autocomplete_index = output.index("Autocomplete")
            usage_notes_index = output.index("Usage notes")
            commands_index = output.index("Commands")
            self.assertLess(key_index, autocomplete_index)
            self.assertLess(autocomplete_index, usage_notes_index)
            self.assertLess(usage_notes_index, commands_index)

            for key in ("Enter", "Shift+Enter", "Ctrl+C", "Ctrl+L", "Alt+Q"):
                self.assertIn(key, output)
            listed_keys = [str(cell) for cell in repl.key_bindings_table().columns[0]._cells]
            self.assertEqual(listed_keys, ["Enter", "Shift+Enter", "Ctrl+C", "Ctrl+L", "Alt+Q"])
            for omitted_key in ("↑", "↓", "Escape"):
                self.assertNotIn(omitted_key, listed_keys)

            autocomplete_output = output[autocomplete_index:usage_notes_index]
            self.assertIn("CMND", autocomplete_output)
            self.assertIn("PRMT", autocomplete_output)
            self.assertIn("WFLW", autocomplete_output)
            self.assertIn("FILE", autocomplete_output)
            self.assertIn("RSRC", autocomplete_output)
            self.assertIn("TOOL", autocomplete_output)
            self.assertIn("SUBA", autocomplete_output)
            self.assertIn("Files/resources keep @; tools/subagents remove it", autocomplete_output)

            usage_notes_output = " ".join(output[usage_notes_index:commands_index].split())
            self.assertIn("Prompt arguments", usage_notes_output)
            self.assertIn("prompts with any [optional] argument", usage_notes_output)
            self.assertIn("use name=value", usage_notes_output)
            self.assertIn("for every argument", usage_notes_output)

            help_tables = (
                repl.key_bindings_table(),
                repl.autocomplete_table(),
                repl.usage_notes_table(),
                repl.help_table(),
            )
            self.assertTrue(all(table.expand for table in help_tables))

            for section in ("General", "Inspect", "Workflow", "Configuration", "Chat & history"):
                self.assertIn(section, output)
            self.assertIn("/help", output)
            self.assertIn("/mira", output)
            self.assertIn("/compact", output)
            self.assertIn("/runtime", output)
            self.assertIn("/tools", output)
            self.assertIn("/memories", output)
            self.assertIn("/skills", output)
            self.assertIn("/subagents", output)
            self.assertIn("/workflows", output)
            self.assertIn("/session", output)
            commands = [str(cell) for cell in repl.help_table().columns[0]._cells]
            self.assertIn("/models", commands)
            self.assertIn("/reload", commands)
            self.assertIn("/reload-runtime", commands)
            self.assertNotIn("/model", commands)
            help_entries = dict(command_help_entries())
            self.assertEqual(
                help_entries["/reload"],
                "reload configuration/resources and rebuild agents",
            )
            self.assertEqual(
                help_entries["/reload-runtime"],
                "reload the full runtime including MCP",
            )

    async def test_help_includes_public_registered_commands_without_discovery_or_execution(self) -> None:
        from mira.api import CommandInfo

        app = make_app()
        catalog = (
            CommandInfo("/prompt__review", "/prompt__review <file>", "Review source"),
            CommandInfo("/skill__review", "/skill__review [request]", "Pin review instructions", kind="skill"),
            CommandInfo("/workflow__review", "/workflow__review file=<str>", "Run review", kind="workflow"),
        )
        with patch.object(app.application, "commands", return_value=catalog) as commands:
            async with app.run_test(size=(140, 44)) as pilot:
                app._run_turn = AsyncMock()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/help"))
                await pilot.pause()
                blocks = list(app.query_one(ChatLog).query(".command"))
                self.assertEqual(len(blocks), 1)
                output = renderable_plain(blocks[0])
                for entry in catalog:
                    self.assertIn(entry.usage, output)
                    self.assertIn(entry.description, output)
                self.assertIn("/continue", output)
                self.assertIn("/recover", output)
                self.assertIn("/quit", output)
                self.assertNotIn("/workflow-demo", output)
                app._run_turn.assert_not_awaited()
                commands.assert_any_call()

    async def test_incomplete_restoration_names_continue_and_waits_for_explicit_command(self) -> None:
        app = make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            session = app.core_session
            session.recovery = {"incomplete": True}
            with (
                patch.object(session, "resume_pending", new=AsyncMock()) as resume,
                patch.object(session, "continue_incomplete", new=AsyncMock()) as continuation,
            ):
                await app._recover_open_session()
                await pilot.pause()
                output = "\n".join(renderable_plain(child) for child in app.query_one(ChatLog).children)
                self.assertIn("The previous tool operation may have already made changes.", output)
                self.assertIn("/recover — Abandon unfinished execution without replaying tools.", output)
                self.assertIn("/continue — Resume execution. Interrupted operations may be repeated.", output)
                resume.assert_not_awaited()
                continuation.assert_not_awaited()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/continue"))
                await wait_until(lambda: continuation.await_count == 1 and app.turn_worker is None)
                session.recovery = None
                await app.submit_prompt(PromptBox.Submitted(prompt, "/continue"))
                await pilot.pause()
                continuation.assert_awaited_once()
                resume.assert_not_awaited()

    def test_help_does_not_discover_a_private_prompt_registry(self) -> None:
        """Help takes detached public metadata, never a private prompt registry."""
        output = StringIO()
        renderer = SimpleNamespace(
            console=Console(file=output, force_terminal=False, width=120),
            mcp_manager=SimpleNamespace(
                prompt_registry=SimpleNamespace(
                    rows=lambda: [
                        ("/prompt__review <file> [focus]", "Review one file"),
                        ("/mcp__github__issue <owner> <repo>", "Draft an issue"),
                    ]
                )
            ),
        )

        repl.print_help(renderer)
        rendered = output.getvalue()

        self.assertIn("Commands", rendered)
        self.assertIn("/prompts", rendered)
        self.assertNotIn("/prompt__review", rendered)
        self.assertNotIn("/mcp__github__issue", rendered)

    async def test_mira_command_appends_fresh_unpersisted_splash(self) -> None:
        app = make_app(workspace=Path("current-workspace"))

        with patch("core.application.session.run_user_turn", new=AsyncMock()) as run_turn:
            async with app.run_test(size=(80, 20)) as pilot:
                await pilot.pause()
                chat = app.query_one(ChatLog)
                app.system_message("keep this block", kind="info")
                await pilot.pause()
                original_startup = chat._startup_block
                original_children = tuple(chat.children)
                original_events = list(app.core_session.record.get("events", []))
                original_turns = app.core_session.record["turns"]
                original_saves = len(app.application.store.saves)
                original_scroll_y = chat.scroll_y
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/mira"))
                await pilot.pause()

                startup_blocks = [
                    child for child in chat.children if "startup" in child.classes
                ]
                fresh_text = renderable_plain(startup_blocks[-1])

                self.assertEqual(len(startup_blocks), 2)
                self.assertIs(chat._startup_block, original_startup)
                self.assertEqual(tuple(chat.children)[:-1], original_children)
                self.assertIn(blocky_wordmark().splitlines()[-1].rstrip(), fresh_text)
                self.assertIn(VERSION, fresh_text)
                self.assertIn(HINTS, fresh_text)
                self.assertIn("model     test-model", fresh_text)
                self.assertIn("session   thread-1", fresh_text)
                self.assertIn("workspace current-workspace", fresh_text)
                self.assertGreaterEqual(chat.scroll_y, original_scroll_y)

        run_turn.assert_not_awaited()
        self.assertEqual(app.core_session.record.get("events", []), original_events)
        self.assertEqual(app.core_session.record["turns"], original_turns)
        self.assertEqual(len(app.application.store.saves), original_saves)

    async def test_goal_command_runs_with_rubrics_disabled(self) -> None:
        app = make_app()
        app.core_session.mode["rubric_enabled"] = False
        with (
            patch("core.application.session.synchronize_conversation", new_callable=AsyncMock),
            patch("core.application.session.run_user_turn", new=AsyncMock()) as run,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await app._run_goal_command("add search")
        run.assert_awaited_once()
        self.assertFalse(app.core_session.mode["planning"])

    async def test_plan_prompt_suffix_enters_mode_and_uses_normal_turn_path(self) -> None:
        app = make_app()
        captured: dict[str, Any] = {}

        async def fake_run_user_turn(**kwargs: Any) -> None:
            captured.update(kwargs)

        with (
            patch("core.application.session.synchronize_conversation", new_callable=AsyncMock),
            patch("core.application.session.run_user_turn", fake_run_user_turn),
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, '/plan   "keep quoted text"')
                )
                await wait_until(lambda: not app.busy)

        self.assertTrue(app.core_session.mode["planning"])
        self.assertEqual(app.core_session.mode["plan_thread_id"], "thread-1:plan")
        self.assertEqual(captured["text"], '"keep quoted text"')
        self.assertNotIn("display_text", captured)

    async def test_compact_command_updates_action_thread_without_adding_turn(self) -> None:
        agent = compact_test_agent()
        app = make_app(agent=agent)
        compact_result = PostTurnCompactionResult(compacted=True, reason="compacted")

        with (
            patch("core.execution.compaction.commit_forced_compaction", new=AsyncMock(return_value=compact_result)) as compact,
            patch("session.context.sync_deepagents_compaction", new=AsyncMock(return_value=True)) as sync,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy)
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)

        agent.mira_compaction.aplan_forced_compaction_update.assert_awaited_once_with({})
        compact.assert_awaited_once_with(agent, "thread-1", agent.aget_state.return_value, agent.mira_compaction.aplan_forced_compaction_update.return_value)
        sync.assert_awaited_once_with(app.core_session.record, agent, "thread-1")
        self.assertEqual(app.core_session.record["turns"], 0)
        self.assertEqual(len(app.application.store.saves), 1)
        self.assertIn("context compacted", rendered)

    async def test_compact_command_with_real_mira_checkpoint(self) -> None:
        """The TUI uses the full MIRA graph without scheduling another turn."""
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langchain_core.messages import AIMessage, HumanMessage
        from agent.factory import build_agent
        from session.checkpoint import make_checkpointer

        class Model(FakeMessagesListChatModel):
            def bind_tools(self, tools: list[object], **kwargs: object) -> object:
                return self

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            model = Model(responses=[AIMessage(content="main reply")])
            model.profile = {"max_input_tokens": 5000}
            checkpointer = make_checkpointer()
            with patch("agent.factory.get_llm", return_value=model):
                agent = build_agent({}, workspace, checkpointer)
            config = {"configurable": {"thread_id": "thread-1"}}
            for index in range(12):
                await agent.ainvoke({"messages": [HumanMessage(content=f"history {index}")]}, config)
            model.profile = {"max_input_tokens": 100}
            app = make_app(workspace, agent=agent, plan_agent=agent, checkpointer=checkpointer)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy, timeout=10)
                await pilot.pause()
                first = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("context compacted", first)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy, timeout=10)
                await pilot.pause()
                second = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertIn("nothing to compact", second)

                # Reload installs a fresh compiled agent over the same checkpoint.
                model.profile = {"max_input_tokens": 5000}
                with patch("agent.factory.get_llm", return_value=model):
                    reloaded = build_agent({}, workspace, checkpointer)
                for index in range(12, 20):
                    await reloaded.ainvoke({"messages": [HumanMessage(content=f"history {index}")]}, config)
                model.profile = {"max_input_tokens": 100}

                async def reload_agents() -> None:
                    app.core_session.agent = reloaded

                with patch.object(app, "_reload_agents", side_effect=reload_agents):
                    await app.submit_prompt(PromptBox.Submitted(prompt, "/reload"))
                    await wait_until(lambda: app.core_session.agent is reloaded, timeout=10)
                    await wait_until(lambda: not app._reload_in_progress, timeout=10)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy, timeout=10)
                await pilot.pause()
                third = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertEqual(third.count("context compacted"), 2)

            snapshot = await reloaded.aget_state(config)
            self.assertFalse(snapshot.next)
            self.assertIn("_summarization_event", snapshot.values)
            archive_path = snapshot.values["_summarization_event"]["file_path"]
            archive = (await reloaded.mira_backend.adownload_files([archive_path]))[0].content
            self.assertEqual(archive.count(b"## Summarized at"), 2)
            self.assertEqual(app.core_session.record["turns"], 0)

    async def test_compact_command_uses_active_planning_thread(self) -> None:
        plan_agent = compact_test_agent()
        app = make_app(plan_agent=plan_agent)
        compact_result = PostTurnCompactionResult(reason="nothing_to_compact")

        with patch("core.execution.compaction.commit_forced_compaction", new=AsyncMock(return_value=compact_result)) as compact:
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.core_session.mode["planning"] = True
                app.core_session.mode["plan_thread_id"] = "thread-1:plan:7"
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy)
                await pilot.pause()

        compact.assert_awaited_once_with(plan_agent, "thread-1:plan:7", plan_agent.aget_state.return_value, plan_agent.mira_compaction.aplan_forced_compaction_update.return_value)
        self.assertEqual(app.core_session.record["turns"], 0)

    async def test_compact_command_reports_noop_without_syncing_session(self) -> None:
        app = make_app(agent=compact_test_agent())
        compact_result = PostTurnCompactionResult(reason="nothing_to_compact")

        with (
            patch("core.execution.compaction.commit_forced_compaction", new=AsyncMock(return_value=compact_result)),
            patch("session.context.sync_deepagents_compaction", new=AsyncMock()) as sync,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy)
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)

        sync.assert_not_awaited()
        self.assertEqual(app.application.store.saves, [])
        self.assertIn("nothing to compact", rendered)

    async def test_compact_command_reports_archive_failure(self) -> None:
        app = make_app(agent=compact_test_agent())
        compact_result = PostTurnCompactionResult(reason="archive_failed")

        with (
            patch("core.execution.compaction.commit_forced_compaction", new=AsyncMock(return_value=compact_result)),
            patch("session.context.sync_deepagents_compaction", new=AsyncMock(return_value=True)) as sync,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy)
                await pilot.pause()
                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)

        sync.assert_not_awaited()
        self.assertEqual(len(app.application.store.saves), 0)
        self.assertIn("context compaction failed", rendered)

    async def test_compact_command_reports_failure_and_restores_prompt(self) -> None:
        app = make_app(agent=compact_test_agent())

        with (
            patch("core.execution.compaction.commit_forced_compaction", new=AsyncMock(side_effect=RuntimeError("summary failed"))),
            patch.object(app, "_write_error_report", return_value=Path("compaction-error.json")),
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/compact"))
                await wait_until(lambda: not app.busy)
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertFalse(prompt.disabled)

        self.assertIn("context compaction failed", rendered)
        self.assertIn("compaction error: summary failed", rendered)
        self.assertIn("compaction-error.json", rendered)

    async def test_session_command_renders_as_one_status_bubble(self) -> None:
        """The session command should group its details into one chat block."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)

            await app.submit_prompt(PromptBox.Submitted(prompt, "/session"))
            await pilot.pause()

            status = [child for child in app.query_one(ChatLog).children if "info" in child.classes]
            self.assertEqual(len(status), 1)
            output = renderable_plain(status[0])
            self.assertIn("session: thread-1", output)
            self.assertIn("mode: action", output)
            self.assertIn("turns: 0", output)

    async def test_runtime_command_is_read_only_and_shows_direct_mode(self) -> None:
        """Runtime inspection should use stored state without touching agents or config."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 3,
            "events": [{"type": "user", "text": "keep me"}],
        }
        app = make_app(
            session=session,
            config=managed_model_config(
                api_base="https://user:secret@example.test/v1?token=hidden",
                direct=True,
            ),
            model_name="[test] openai:test-model",
            launch_options=LaunchOptions(llm_direct=True),
            agent=type(
                "Agent",
                (),
                {
                    "mira_tool_specs": [
                        {
                            "name": "project_search",
                            "source": "project",
                            "replaces": "grep",
                            "path": "/.mira/tools/project_search.py",
                            "description": "Search project files.",
                        }
                    ],
                    "mira_resources": {
                        "memories": [
                            {
                                "name": "AGENTS.md",
                                "source": "project",
                                "replaces": "default",
                                "path": "/.mira/memories/AGENTS.md",
                            }
                        ],
                        "skills": [],
                        "subagents": [],
                    },
                },
            )(),
            plan_agent=type(
                "PlanAgent",
                (),
                {"mira_tool_specs": [{"name": "read_file", "description": "Read a file."}]},
            )(),
        )

        with (
            patch("config.loader.load_config") as load_config,
            patch("agent.llm.get_llm") as get_llm,
            patch("config.metadata.infer_model_metadata", new_callable=AsyncMock) as infer_metadata,
            patch("agent.factory.build_agent") as build_agent,
            patch("agent.factory.build_plan_agent") as build_plan_agent,
            patch("core.application.session.run_user_turn", new_callable=AsyncMock) as run_turn,
        ):
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(PromptBox.Submitted(prompt, "/runtime"))
                await pilot.pause()

                command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
                self.assertEqual(len(command_blocks), 1)
                output = renderable_plain(command_blocks[0])
                user_blocks = [child for child in app.query_one(ChatLog).children if "user" in child.classes]
                self.assertEqual(len(user_blocks), 1)
                self.assertNotIn("/runtime", renderable_plain(user_blocks[0]))

        self.assertIn("Runtime", output)
        self.assertIn("openai:test-model", output)
        self.assertIn("Direct", output)
        self.assertIn("https://example.test/v1", output)
        self.assertIn("Proxy environment", output)
        self.assertIn("Ignored", output)
        self.assertIn("TLS verification", output)
        self.assertIn("Disabled", output)
        self.assertIn("-d / --direct", output)
        self.assertIn("enabled", output)
        self.assertNotIn("Tools", output)
        self.assertNotIn("Memories", output)
        self.assertNotIn("secret", output)
        self.assertNotIn("token", output)
        self.assertEqual(app.core_session.record["turns"], 3)
        self.assertEqual(app.core_session.record["events"], [{"type": "user", "text": "keep me"}])
        load_config.assert_not_called()
        get_llm.assert_not_called()
        infer_metadata.assert_not_called()
        build_agent.assert_not_called()
        build_plan_agent.assert_not_called()
        run_turn.assert_not_called()

    async def test_runtime_command_shows_standard_mode_and_mismatch_warning(self) -> None:
        """Inspection should not claim direct transport when effective config is standard."""
        app = make_app(
            config=managed_model_config(
                profile_name="local",
                provider="lmstudio",
                model="local-model",
                api_base="http://localhost:1234/v1",
            ),
            model_name="[local] lmstudio:local-model",
            launch_options=LaunchOptions(llm_direct=True),
        )

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/runtime"))
            await pilot.pause()
            command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
            output = renderable_plain(command_blocks[0])

        self.assertIn("Connection", output)
        self.assertIn("Standard", output)
        self.assertIn("-d / --direct", output)
        self.assertIn("enabled", output)
        self.assertIn("Direct mode was requested but is not present", output)
        self.assertNotIn("Proxy environment", output)
        self.assertNotIn("TLS verification", output)

    async def test_tools_command_uses_current_planning_projection(self) -> None:
        """The tools command should show only the active Plan/Act tool set."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.core_session.mode.update(
                {
                    "planning": True,
                    "planning_tools": [
                        {"name": "plan_reader", "description": "Inspect during planning."}
                    ],
                    "action_tools": [
                        {"name": "action_writer", "description": "Modify during action."}
                    ],
                }
            )
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/tools"))
            await pilot.pause()
            command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
            output = renderable_plain(command_blocks[0])

        self.assertIn("Tools (planning)", output)
        self.assertIn("plan_reader", output)
        self.assertNotIn("action_writer", output)

    async def test_prompts_command_uses_rich_table_with_separate_arguments(self) -> None:
        async def resolve(_values: dict[str, str]) -> list[Any]:
            return []

        spec = PromptSpec(
            command="/mcp__github__issue_to_fix_workflow",
            description="Draft an issue workflow.",
            arguments=(PromptArgument("owner"), PromptArgument("repo")),
            source="mcp",
            resolver=resolve,
            server="github",
        )
        manager = SimpleNamespace(
            prompt_registry=SimpleNamespace(specs={spec.command: spec}),
            discover_prompts=AsyncMock(),
            shutdown=AsyncMock(),
            set_change_handler=lambda _handler: None,
            show_status=False,
            servers={},
            usable_count=0,
            configured_count=0,
        )
        app = make_app(mcp_manager=manager)

        async with app.run_test(size=(100, 30)) as pilot:
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/prompts"))
            await wait_until(lambda: manager.discover_prompts.await_count == 1)
            await pilot.pause()
            blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
            output = renderable_plain(blocks[0])

        self.assertIn("Prompt", output)
        self.assertIn("Source", output)
        self.assertIn("Arguments", output)
        self.assertIn("Description", output)
        self.assertIn("/mcp__github__issue_to_fix_workflow", output)
        self.assertIn("mcp:github", output)
        self.assertIn("<owner> <repo>", output)

    async def test_resource_commands_render_one_section_per_command(self) -> None:
        """Resource inspection should stay split across focused command blocks."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            for command in ("/memories", "/skills", "/subagents"):
                await app.submit_prompt(PromptBox.Submitted(prompt, command))
                await pilot.pause()
            command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]

        self.assertEqual(len(command_blocks), 3)
        outputs = [renderable_plain(block) for block in command_blocks]
        for title, output in zip(("Memories", "Skills", "Subagents"), outputs, strict=True):
            self.assertIn(title, output)
            self.assertIn("none loaded", output)

    async def test_runtime_command_shows_normal_launch_option_disabled(self) -> None:
        """A plain launch should report standard transport and a disabled direct flag."""
        app = make_app(
            config=managed_model_config(
                profile_name="local",
                provider="lmstudio",
                model="local-model",
                api_base="http://localhost:1234/v1",
            ),
            model_name="[local] lmstudio:local-model",
        )

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/runtime"))
            await pilot.pause()
            command_blocks = [child for child in app.query_one(ChatLog).children if "command" in child.classes]
            output = renderable_plain(command_blocks[0])

        self.assertIn("Connection", output)
        self.assertIn("Standard", output)
        self.assertIn("-d / --direct", output)
        self.assertIn("disabled", output)
        self.assertNotIn("Warning", output)

    async def test_reload_command_rebuilds_agents(self) -> None:
        """The reload command should rebuild agents and refresh visible metadata."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory, patch.dict(os.environ, {}, clear=True):
            workspace = Path(directory)
            write_managed_model(workspace, profile_name="visual", model="visual-model")
            prompt_registry = PromptRegistry(workspace)
            mcp_manager = SimpleNamespace(
                reload=AsyncMock(),
                shutdown=AsyncMock(),
                set_change_handler=lambda _handler: None,
                issues=[],
                show_status=False,
                servers={},
                usable_count=0,
                configured_count=0,
                prompt_registry=prompt_registry,
            )
            memory_dir = workspace / ".mira" / "memories"
            memory_dir.mkdir(parents=True)
            (memory_dir / "reload.md").write_text("Reload memory.", encoding="utf-8")
            skill_dir = workspace / ".mira" / "skills" / "reload-skill"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\nname: reload-skill\ndescription: Reload test.\n---\n",
                encoding="utf-8",
            )
            subagent_dir = workspace / ".mira" / "subagents"
            subagent_dir.mkdir(parents=True)
            (subagent_dir / "reload.py").write_text(
                'SUBAGENTS = [{"name": "reload-reviewer", "description": "Review reloads.", '
                '"system_prompt": "Review."}]\n',
                encoding="utf-8",
            )
            tool_dir = workspace / ".mira" / "tools"
            tool_dir.mkdir(parents=True)
            (tool_dir / "reload_tool.py").write_text(
                'from langchain_core.tools import tool\n\n@tool\ndef reload_tool(value: str) -> str:\n'
                '    """Echo a reload value."""\n    return value\n',
                encoding="utf-8",
            )
            prompt_dir = workspace / ".mira" / "prompts"
            prompt_dir.mkdir(parents=True)
            (prompt_dir / "reload.md").write_text("Review {{topic}}.", encoding="utf-8")
            launch_options = LaunchOptions(llm_direct=True)
            app = make_app(
                workspace=workspace,
                config=managed_model_config(
                    profile_name="visual",
                    provider="lmstudio",
                    model="visual-model",
                    api_base="http://localhost:1234/v1",
                    direct=True,
                ),
                launch_options=launch_options,
                mcp_manager=mcp_manager,
            )
            subagent_issue = Issue(
                "TOOL",
                "Subagent tool allowlist is unavailable: reload-reviewer",
            )
            action_agent = type(
                "Agent",
                (),
                {
                    "mira_tool_specs": [{"name": "fresh_tool", "description": "Fresh."}],
                    "mira_resource_issues": [subagent_issue],
                },
            )()
            plan_agent = type("PlanAgent", (), {"mira_tool_specs": [{"name": "plan_tool", "description": "Plan."}]})()

            async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
                return ModelMetadata(10000, "reload-test")

            with (
                patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()) as get_llm,
                patch("config.metadata.infer_model_metadata", infer_metadata),
                patch("agent.factory.build_agent", return_value=action_agent) as build_agent,
                patch("agent.factory.build_plan_agent", return_value=plan_agent) as build_plan_agent,
            ):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()
                    prompt = app.query_one(PromptBox)

                    await app.submit_prompt(PromptBox.Submitted(prompt, "/reload"))
                    await wait_until(lambda: app.core_session.agent is action_agent)
                    await pilot.pause(0.3)
                    reload_info_blocks = [
                        child for child in app.query_one(ChatLog).children if "info" in child.classes
                    ]
                    reload_command_blocks = [
                        child for child in app.query_one(ChatLog).children if "command" in child.classes
                    ]
                    await app.submit_prompt(PromptBox.Submitted(prompt, "/runtime"))
                    await pilot.pause()
                    rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                    status = renderable_plain(app.query_one(StatusBar))
                    model_button_label = app.query_one("#actions-main").alias
                    startup_blocks = [child for child in app.query_one(ChatLog).children if "startup" in child.classes]
                    command_blocks = [
                        child for child in app.query_one(ChatLog).children if "command" in child.classes
                    ]

            self.assertIs(app.core_session.plan_agent, plan_agent)
            self.assertIs(app.application.mcp_manager, mcp_manager)
            mcp_manager.reload.assert_not_awaited()
            self.assertIn("/prompt__reload", prompt_registry.local)
            self.assertEqual(app.model_name, "[visual] lmstudio:visual-model")
            self.assertEqual(app.context_limit_tokens, 10000)
            self.assertEqual(app.context_limit_source, "reload-test")
            self.assertEqual(build_agent.call_count, 1)
            self.assertEqual(build_plan_agent.call_count, 1)
            self.assertIs(app.launch_options, launch_options)
            self.assertTrue(app.application.config["llm_direct"])
            self.assertTrue(get_llm.call_args.args[0]["llm_direct"])
            self.assertTrue(build_agent.call_args.kwargs["config"]["llm_direct"])
            self.assertTrue(build_plan_agent.call_args.kwargs["config"]["llm_direct"])
            environment = mira_environment_label()
            self.assertEqual(
                app.core_session.mode["action_tools"],
                [
                    {
                        "name": "fresh_tool",
                        "description": "Fresh.",
                        "source": "built-in",
                        "runtime": "MIRA",
                        "environment": environment,
                    }
                ],
            )
            self.assertEqual(
                app.core_session.mode["planning_tools"],
                [
                    {
                        "name": "plan_tool",
                        "description": "Plan.",
                        "source": "built-in",
                        "runtime": "MIRA",
                        "environment": environment,
                    }
                ],
            )
            self.assertEqual(len(startup_blocks), 1)
            self.assertIn("model     [visual] lmstudio:visual-model", rendered)
            self.assertNotIn("model     loading", rendered)
            self.assertNotIn("- starting", rendered)
            self.assertEqual(model_button_label, "visual")
            self.assertEqual(len(reload_info_blocks), 1)
            self.assertIn(subagent_issue, app.issues)
            self.assertIn("agent reloaded", renderable_plain(reload_info_blocks[0]))
            self.assertEqual(reload_command_blocks, [])
            self.assertEqual(len(command_blocks), 1)
            runtime_output = renderable_plain(command_blocks[0])
            self.assertIn("Runtime", runtime_output)
            self.assertTrue(any(item["name"] == "reload.md" for item in app.core_session.mode["resources"]["memories"]))
            self.assertTrue(any(item["name"] == "reload-skill" for item in app.core_session.mode["resources"]["skills"]))
            self.assertTrue(any(item["name"] == "reload-reviewer" for item in app.core_session.mode["resources"]["subagents"]))
            self.assertTrue(any(item["name"] == "reload_tool" for item in app.core_session.mode["resources"]["tools"]))

    async def test_reload_paths_reread_dotenv_and_only_runtime_reload_restarts_mcp(self) -> None:
        """Both scopes reread config while only the full runtime scope reloads MCP."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory, patch.dict(os.environ, {}, clear=True):
            workspace = Path(directory)
            write_managed_model(
                workspace,
                profile_name="local",
                api_key="${TEST_MODEL_API_KEY}",
            )
            (workspace / ".env").write_text("TEST_MODEL_API_KEY=from-env-file\n", encoding="utf-8")
            workflow_path = workspace / ".mira" / "workflows" / "demo.py"
            workflow_path.parent.mkdir(parents=True)
            workflow_path.write_text(
                (Path("examples") / "workflows" / "demo.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            os.environ["TEST_MODEL_API_KEY"] = "already-loaded"
            launch_options = LaunchOptions(llm_direct=True)
            mcp_reload_values: list[str | None] = []

            async def reload_mcp() -> None:
                mcp_reload_values.append(os.environ.get("TEST_MODEL_API_KEY"))

            mcp_manager = SimpleNamespace(
                reload=reload_mcp,
                shutdown=AsyncMock(),
                set_change_handler=lambda _handler: None,
                issues=[],
                show_status=False,
                servers={},
                usable_count=0,
                configured_count=0,
                prompt_registry=SimpleNamespace(issues=[], reload_local=Mock()),
            )
            app = make_app(
                workspace=workspace,
                config=managed_model_config(
                    profile_name="local",
                    provider="lmstudio",
                    model="local-model",
                    api_base="http://localhost:1234/v1",
                    direct=True,
                ),
                launch_options=launch_options,
                mcp_manager=mcp_manager,
            )

            async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
                return ModelMetadata(8192, "reload-test")

            with (
                patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()),
                patch("config.metadata.infer_model_metadata", infer_metadata),
                patch("core.application.app.build_agent_pair", return_value=(app.core_session.agent, app.core_session.plan_agent)),
            ):
                async with app.run_test(size=(100, 30)) as pilot:
                    await pilot.pause()
                    initial_workflows = app.application.workflow_registry
                    await app._handle_reload_command()
                    agent_reload_workflows = app.application.workflow_registry
                    self.assertEqual(mcp_reload_values, [])
                    await app._handle_reload_command(full_runtime=True)
                    runtime_reload_workflows = app.application.workflow_registry
                    rendered = "\n".join(
                        renderable_plain(block) for block in app.query_one(ChatLog).children
                    )

            profile = app.application.config["model_registry"].profile("local")
            self.assertEqual(profile.values["api_key"], "from-env-file")
            self.assertTrue(app.application.config["llm_direct"])
            self.assertIs(app.launch_options, launch_options)
            self.assertIs(app.application.mcp_manager, mcp_manager)
            self.assertEqual(os.environ["TEST_MODEL_API_KEY"], "from-env-file")
            self.assertEqual(mcp_reload_values, ["from-env-file"])
            self.assertIsNot(agent_reload_workflows, initial_workflows)
            self.assertIsNot(runtime_reload_workflows, agent_reload_workflows)
            self.assertIn("demo", agent_reload_workflows.specs)
            self.assertIn("demo", runtime_reload_workflows.specs)
            mcp_manager.prompt_registry.reload_local.assert_called_once_with()
            self.assertIn("agent reloaded", rendered)
            self.assertIn("runtime reloaded", rendered)

    async def test_reload_commands_route_to_distinct_reload_scopes(self) -> None:
        """Normal and full reload commands should use their explicit shared scopes."""
        app = make_app()
        async with app.run_test():
            app._reload_agents = AsyncMock()  # type: ignore[method-assign]
            app._reload_runtime = AsyncMock()  # type: ignore[method-assign]
            await app._handle_reload_command()
            await app._handle_reload_command(full_runtime=True)

        app._reload_agents.assert_awaited_once_with()
        app._reload_runtime.assert_awaited_once_with()

    async def test_reload_disables_prompt_and_rejects_duplicate_reload(self) -> None:
        """One reload should own the prompt lock until runtime replacement finishes."""
        app = make_app()
        reload_started = asyncio.Event()
        release_reload = asyncio.Event()

        async def reload_runtime() -> None:
            reload_started.set()
            await release_reload.wait()

        app._reload_runtime = AsyncMock(side_effect=reload_runtime)  # type: ignore[method-assign]
        app.notify = Mock()  # type: ignore[method-assign]

        async with app.run_test(size=(100, 30)):
            first_reload = asyncio.create_task(app._run_reload_runtime_command())
            await wait_until(reload_started.is_set)
            prompt = app.query_one(PromptBox)
            self.assertTrue(prompt.disabled)

            duplicate_reloaded = await app._run_reload_runtime_command()
            app._reload_runtime.assert_awaited_once_with()
            self.assertTrue(prompt.disabled)
            self.assertFalse(duplicate_reloaded)

            release_reload.set()
            self.assertTrue(await first_reload)
            self.assertFalse(prompt.disabled)
            rendered = "\n".join(
                renderable_plain(block) for block in app.query_one(ChatLog).children
            )

        self.assertNotIn("reload already in progress", rendered)
        self.assertTrue(
            any("Reload already in progress" in call.args[0] for call in app.notify.call_args_list)
        )

    async def test_reload_command_tokens_route_to_distinct_workers(self) -> None:
        """Each independent slash token should invoke only its matching worker."""
        app = make_app()
        app._run_reload_command = AsyncMock()  # type: ignore[method-assign]
        app._run_reload_runtime_command = AsyncMock()  # type: ignore[method-assign]

        async with app.run_test():
            prompt = app.query_one(PromptBox)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/reload"))
            await wait_until(lambda: app._run_reload_command.await_count == 1)
            app._run_reload_runtime_command.assert_not_awaited()

            await app.submit_prompt(PromptBox.Submitted(prompt, "/reload-runtime"))
            await wait_until(lambda: app._run_reload_runtime_command.await_count == 1)

        app._run_reload_command.assert_awaited_once_with()
        app._run_reload_runtime_command.assert_awaited_once_with()

    async def test_reload_keeps_consolidated_issues_notification(self) -> None:
        """Explicit reload should continue to report all Issues in one notification."""
        with tempfile.TemporaryDirectory() as directory:
            app = make_app(workspace=Path(directory), issues=[object(), object()])
            app.notify = Mock()  # type: ignore[method-assign]
            app._reload_agents = AsyncMock()  # type: ignore[method-assign]

            async with app.run_test():
                app.notify.reset_mock()
                await app._handle_reload_command()

        app.notify.assert_called_once_with(
            "2 current issues.\nOpen Issues or run /issues.",
            title="Reload completed",
            severity="warning",
        )

    async def test_reload_without_direct_mode_remains_non_direct(self) -> None:
        """Reload should explicitly preserve the normal launch default."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory, patch.dict(os.environ, {}, clear=True):
            workspace = Path(directory)
            app = make_app(workspace=workspace)

            async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
                return ModelMetadata(8192, "reload-test")

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                with (
                    patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()),
                    patch("config.metadata.infer_model_metadata", infer_metadata),
                    patch("core.application.app.build_agent_pair", return_value=(app.core_session.agent, app.core_session.plan_agent)),
                ):
                    await app._reload_runtime()

            self.assertFalse(app.application.config["llm_direct"])
            self.assertFalse(app.launch_options.llm_direct)

    async def test_reload_agent_failure_preserves_previous_runtime(self) -> None:
        """A partially built replacement pair should never replace the active runtime."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory, patch.dict(os.environ, {}, clear=True):
            workspace = Path(directory)
            write_managed_model(workspace, profile_name="old", model="old-model")
            app = make_app(
                workspace=workspace,
                config=managed_model_config(
                    profile_name="old",
                    provider="lmstudio",
                    model="old-model",
                    api_base="http://localhost:1234/v1",
                    direct=True,
                ),
                model_name="[old] lmstudio:old-model",
                launch_options=LaunchOptions(llm_direct=True),
            )

            async def infer_metadata(config: dict[str, Any], model: Any | None = None) -> ModelMetadata:
                return ModelMetadata(16384, "reload-test")

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.notify = Mock()  # type: ignore[method-assign]
                old_config = app.application.config
                old_agent = app.core_session.agent
                old_plan_agent = app.core_session.plan_agent
                old_model_name = app.model_name
                old_context_limit = app.context_limit_tokens
                old_snapshot = app.runtime_snapshot
                with (
                    patch("agent.llm.get_llm", return_value=type("Model", (), {"profile": {}})()),
                    patch("config.metadata.infer_model_metadata", infer_metadata),
                    patch("agent.factory.build_agent", return_value="candidate-agent") as build_agent,
                    patch("agent.factory.build_plan_agent", side_effect=RuntimeError("plan build failed")) as build_plan,
                ):
                    await app._run_reload_command()
                    await pilot.pause()
                    rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)

            build_agent.assert_called_once()
            build_plan.assert_called_once()
            self.assertIs(app.application.config, old_config)
            self.assertIs(app.core_session.agent, old_agent)
            self.assertIs(app.core_session.plan_agent, old_plan_agent)
            self.assertEqual(app.model_name, old_model_name)
            self.assertEqual(app.context_limit_tokens, old_context_limit)
            self.assertIs(app.runtime_snapshot, old_snapshot)
            self.assertIn("reload error: plan build failed", rendered)
            self.assertNotIn("Runtime reloaded", rendered)
            self.assertFalse(
                any(call.kwargs.get("title") == "Reload completed" for call in app.notify.call_args_list)
            )

    async def test_reload_command_is_refused_while_busy(self) -> None:
        """Neither reload scope should run during an active turn."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.notify = Mock()  # type: ignore[method-assign]
            app._reload_agents = AsyncMock()  # type: ignore[method-assign]
            app._reload_runtime = AsyncMock()  # type: ignore[method-assign]
            app.busy = True
            app._set_status(state="running")

            handled_agent = await app._handle_reload_command()
            handled_runtime = await app._handle_reload_command(full_runtime=True)
            await app._run_reload_command()

        self.assertTrue(handled_agent)
        self.assertTrue(handled_runtime)
        app._reload_agents.assert_not_awaited()
        app._reload_runtime.assert_not_awaited()
        self.assertEqual(app.status_state, "running")
        self.assertGreaterEqual(app.notify.call_count, 3)

    async def test_settings_is_suspended_for_every_interactive_interrupt(self) -> None:
        """Core questions, approvals, MCP interactions, and reviews share ownership."""
        app = make_app(workspace=Path(self.enterContext(tempfile.TemporaryDirectory())))
        approval = {
            "action_requests": [
                {"name": "write_file", "args": {"file_path": "x", "content": "y"}}
            ]
        }
        elicitation = {
            "type": "mcp_elicitation",
            "requests": [
                {"key": "decision", "mode": "url", "message": "Open sign-in", "url": "https://example.test"}
            ],
        }

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app._handle_settings_command()
            await wait_until(
                lambda: len(app.query("#settings-toggle-system-dynamic_subagents")) == 1
            )
            settings = app.query_one(SettingsPanel)
            focused = settings.query_one("#settings-toggle-system-dynamic_subagents", Button)
            await pilot.pause()

            async def resolve(task: asyncio.Task[Any], key: str) -> Any:
                await wait_until(lambda: app.query_one(PromptPanel).active)
                self.assertFalse(settings.display)
                # active is set before choice buttons and shortcuts finish mounting.
                await pilot.pause()
                await pilot.press(key)
                result = await asyncio.wait_for(task, timeout=2)
                await wait_until(lambda: settings.display)
                self.assertTrue(focused.has_focus)
                return result

            focused.focus()
            answer = await resolve(
                asyncio.create_task(
                    app.ask_user({"type": "ask_user", "question": "Choose", "options": ["One"]})
                ),
                "1",
            )
            self.assertEqual(answer, "One")

            focused.focus()
            decisions = await resolve(asyncio.create_task(app.ask_approvals([approval])), "a")
            self.assertEqual(decisions, [{"type": "allow_once"}])

            focused.focus()
            mcp = await resolve(
                asyncio.create_task(app.approve_mcp_server(SimpleNamespace(name="docs"), "Connect docs")),
                "a",
            )
            self.assertEqual(mcp, "allow")

            focused.focus()
            response = await resolve(
                asyncio.create_task(app.answer_mcp_elicitation(elicitation)),
                "d",
            )
            self.assertEqual(response, {"responses": {"decision": {"action": "decline"}}})

            artifact = plan_artifact(
                plan_id="foreground-plan",
                title="Foreground Plan",
                objective="Keep review visible.",
                context_and_constraints="None.",
                key_changes=["Review."],
                test_plan=["Verify."],
                assumptions=["None."],
                success_criteria="- Reviewed.",
                rubric_enabled=False,
                rubric_iterations=3,
            )
            focused.focus()
            review = asyncio.create_task(app.review_artifact("plan", {}, artifact))
            await wait_until(lambda: app._pending_artifact_review is not None)
            self.assertFalse(settings.display)
            app.query_one("#plan-close-foreground-plan", Button).press()
            self.assertEqual((await review)["action"], "close")
            await wait_until(lambda: settings.display)
            self.assertTrue(focused.has_focus)

    async def test_foreground_interrupt_restores_settings_after_cancel_and_error(self) -> None:
        app = make_app(workspace=Path(self.enterContext(tempfile.TemporaryDirectory())))

        async with app.run_test(size=(100, 30)) as pilot:
            app._handle_settings_command()
            await wait_until(
                lambda: len(app.query("#settings-toggle-system-dynamic_subagents")) == 1
            )
            settings = app.query_one(SettingsPanel)
            focused = settings.query_one("#settings-toggle-system-dynamic_subagents", Button)
            focused.focus()
            release = asyncio.Event()

            task = asyncio.create_task(app.foreground_interrupt(release.wait))
            await wait_until(lambda: not settings.display)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(settings.display)
            self.assertTrue(focused.has_focus)

            async def fail() -> None:
                self.assertFalse(settings.display)
                raise RuntimeError("foreground failed")

            with self.assertRaisesRegex(RuntimeError, "foreground failed"):
                await app.foreground_interrupt(fail)
            self.assertTrue(settings.display)
            self.assertTrue(focused.has_focus)

    async def test_foreground_interrupts_serialize_without_nesting(self) -> None:
        app = make_app()
        entered: list[str] = []
        first_release = asyncio.Event()
        second_release = asyncio.Event()

        async def wait_as(label: str, release: asyncio.Event) -> str:
            entered.append(label)
            await release.wait()
            return label

        async with app.run_test(size=(100, 30)) as pilot:
            first = asyncio.create_task(
                app.foreground_interrupt(lambda: wait_as("first", first_release))
            )
            await wait_until(lambda: entered == ["first"])
            second = asyncio.create_task(
                app.foreground_interrupt(lambda: wait_as("second", second_release))
            )
            await pilot.pause()
            self.assertEqual(entered, ["first"])
            first_release.set()
            self.assertEqual(await first, "first")
            await wait_until(lambda: entered == ["first", "second"])
            second_release.set()
            self.assertEqual(await second, "second")

    async def test_approval_prompt_uses_in_window_panel_with_arrow_keys(self) -> None:
        """Approval prompts should stay in the app layout and accept arrow keys."""
        app = make_app()
        interrupt = {
            "action_requests": [
                {
                    "name": "write_file",
                    "args": {"file_path": "test.txt", "content": "hello world"},
                }
            ]
        }

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            with patch.object(app, "push_screen_wait", side_effect=AssertionError("modal prompt used")):
                prompt = app.query_one("#prompt", PromptBox)
                prompt.value = "Unsent draft"
                task = asyncio.create_task(app.ask_approvals([interrupt]))
                await pilot.pause()

                panel = app.query_one(PromptPanel)
                await wait_until(lambda: len(list(panel.query(Button))) == 4)
                await wait_until(lambda: panel.has_focus)
                await pilot.press("x", "enter")
                self.assertTrue(panel.active)
                self.assertEqual(prompt.value, "Unsent draft")
                await pilot.press("right")
                await wait_until(lambda: list(panel.query(Button))[0].has_focus)
                await wait_until(lambda: not panel._reflow_running and len(panel._button_positions) == 4)
                buttons = list(panel.query(Button))
                self.assertTrue(panel.display)
                self.assertEqual(len(buttons), 4)
                self.assertTrue(buttons[0].has_focus)
                self.assertTrue(app.query_one("#prompt", PromptBox).disabled)
                self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
                self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
                self.assertEqual(buttons[0].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
                self.assertEqual(buttons[0].styles.color, PROMPT_BUTTON_FOCUS_COLOR)
                self.assertNotEqual(buttons[1].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
                self.assertNotEqual(buttons[2].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)

                for _ in range(3):
                    await pilot.press("right")
                    await pilot.pause()
                    if list(panel.query(Button))[1].has_focus:
                        break
                await wait_until(lambda: list(panel.query(Button))[1].has_focus)
                buttons = list(panel.query(Button))
                self.assertTrue(buttons[1].has_focus)
                self.assertEqual(buttons[1].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
                self.assertNotEqual(buttons[0].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
                self.assertNotEqual(buttons[2].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
                self.assertFalse(app.query_one(PromptBox).has_focus)

                for _ in range(3):
                    await pilot.press("right")
                    await pilot.pause()
                    if list(panel.query(Button))[2].has_focus:
                        break
                await wait_until(lambda: list(panel.query(Button))[2].has_focus)
                buttons = list(panel.query(Button))
                self.assertTrue(buttons[2].has_focus)

                await pilot.press("enter")
                decisions = await asyncio.wait_for(task, timeout=2)
                await pilot.pause()

                self.assertEqual(decisions, [{"type": "reject_once"}])
                self.assertFalse(panel.display)
                self.assertFalse(prompt.disabled)
                self.assertEqual(prompt.value, "Unsent draft")

    async def test_approval_prompt_filters_respond_decision(self) -> None:
        """Respond should not be surfaced even if an interrupt advertises it."""
        app = make_app()
        interrupt = {
            "action_requests": [
                {
                    "name": "edit_file",
                    "args": {"file_path": "loop.txt", "old_string": "a", "new_string": "b"},
                }
            ],
            "review_configs": [
                {
                    "action_name": "edit_file",
                    "allowed_decisions": ["approve", "edit", "reject", "respond"],
                }
            ],
        }

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.ask_approvals([interrupt]))
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: panel.active and not panel._reflow_running and len(panel.query(Button)) == 4)

            buttons = list(panel.query(Button))
            self.assertEqual(
                [button.label.plain for button in buttons],
                ["Allow once (a)", "Edit (e)", "Reject (r)", "Always allow (l)"],
            )
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            self.assertTrue(all(button.variant == "default" for button in buttons))

            await pilot.press("r")

            self.assertEqual(
                await asyncio.wait_for(task, timeout=2),
                [{"type": "reject_once"}],
            )

    def test_action_choices_filters_respond_decision(self) -> None:
        """Interrupt helpers should hide stale/upstream respond choices."""
        interrupt = {
            "action_requests": [{"name": "execute", "args": {"command": "conda env list"}}],
            "review_configs": [
                {
                    "action_name": "execute",
                    "allowed_decisions": ["approve", "edit", "reject", "respond"],
                }
            ],
        }

        choices = action_choices(interrupt, interrupt["action_requests"][0], 0)

        self.assertEqual(
            choices,
            [
                ("a", "Allow once (a)"),
                ("e", "Edit (e)"),
                ("r", "Reject (r)"),
                ("l", "Always allow (l)"),
            ],
        )

    async def test_mcp_server_trust_uses_uniform_mira_labels_and_shortcuts(self) -> None:
        app = make_app()
        app._prompt_choice = AsyncMock(return_value="r")

        answer = await app._approve_mcp_server(SimpleNamespace(name="docs"), "Connect docs")

        self.assertEqual(answer, "deny")
        self.assertEqual(
            app._prompt_choice.await_args.args[2],
            [
                ("a", "Allow once (a)"),
                ("r", "Reject (r)"),
                ("l", "Always allow (l)"),
            ],
        )

    async def test_terminal_mcp_server_trust_uses_uniform_mira_labels_and_shortcuts(self) -> None:
        renderer = Renderer()
        renderer._choice = AsyncMock(return_value="r")

        answer = await renderer.approve_mcp_server(SimpleNamespace(name="docs"), "Connect docs")

        self.assertEqual(answer, "deny")
        self.assertEqual(
            renderer._choice.await_args.args[1],
            [
                ("a", "Allow once (a)"),
                ("r", "Reject (r)"),
                ("l", "Always allow (l)"),
            ],
        )

    async def test_prompt_box_uses_up_down_history_from_workspace_file(self) -> None:
        """The main prompt should navigate workspace history with Up and Down."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            history_path = workspace / ".mira" / "history.txt"
            history_path.parent.mkdir()
            history_path.write_text(
                "\n# earlier\n+first prompt\n\n# later\n+second prompt\n",
                encoding="utf-8",
            )
            app = make_app(workspace=workspace)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                prompt.focus()
                prompt.value = "draft"

                await pilot.press("up")
                self.assertEqual(prompt.value, "second prompt")
                await pilot.press("up")
                self.assertEqual(prompt.value, "first prompt")
                await pilot.press("down")
                self.assertEqual(prompt.value, "second prompt")
                await pilot.press("down")
                self.assertEqual(prompt.value, "draft")

    def test_prompt_history_helpers_read_and_append_history_file(self) -> None:
        """History helpers should preserve the workspace history file format."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            history_path = Path(directory) / ".mira" / "history.txt"
            append_prompt_history(history_path, "first prompt")
            append_prompt_history(history_path, "second prompt\nwith paste")

            self.assertEqual(read_prompt_history(history_path), ["first prompt", "second prompt\nwith paste"])

    async def test_clear_chat_command_cancel_keeps_session(self) -> None:
        """Cancelling /clear-chat should leave the active saved transcript untouched."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 2,
            "events": [{"type": "user", "text": "keep me"}],
        }
        store = FakeStore()
        app = make_app(session=session, store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "_prompt_choice", return_value="c"):
                handled = await app._handle_history_command("/clear-chat")
            await pilot.pause()

            self.assertTrue(handled)
            self.assertEqual(app.core_session.record["turns"], 2)
            self.assertEqual(app.core_session.record["events"], [{"type": "user", "text": "keep me"}])
            self.assertEqual(store.saves, [])

    async def test_clear_chat_command_confirm_resets_current_session(self) -> None:
        """Confirming /clear-chat should clear the current transcript and save it."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 2,
            "dashboard": {"tokens": {"in": 10, "out": 5}},
            "events": [{"type": "user", "text": "clear me"}],
            "runs": [{"id": "orphaned-run"}],
        }
        store = FakeStore()
        app = make_app(session=session, store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "_prompt_choice", return_value="o"):
                handled = await app._handle_history_command("/clear-chat")
            await pilot.pause()

            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertTrue(handled)
            self.assertEqual(app.core_session.record["turns"], 0)
            self.assertEqual(app.core_session.record["events"], [])
            self.assertEqual(app.core_session.inspections(), [])
            self.assertEqual(app.core_session.record["dashboard"]["tokens"], {"in": 0, "out": 0})
            self.assertEqual(len(store.saves), 1)
            self.assertIn("current chat history cleared", rendered)
            self.assertNotIn("clear me", rendered)

    async def test_clear_chat_confirmation_accepts_ok_shortcut(self) -> None:
        """The current-chat clear should visibly support O to confirm."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 1,
            "events": [{"type": "user", "text": "clear me"}],
        }
        store = FakeStore()
        app = make_app(session=session, store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            task = asyncio.create_task(app.submit_prompt(PromptBox.Submitted(prompt, "/clear-chat")))
            await pilot.pause()
            await asyncio.wait_for(task, timeout=2)

            await wait_until(lambda: len(list(app.query_one(PromptPanel).query(Button))) == 2)
            buttons = list(app.query_one(PromptPanel).query(Button))
            message = renderable_plain(app.query_one("#prompt-panel-message", Static))
            self.assertEqual([button.label.plain for button in buttons], ["OK (o)", "Cancel (c)"])
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            self.assertIn("Press O to confirm, C or Esc to cancel.", message)

            await pilot.press("o")
            await wait_until(lambda: app.core_session.record["events"] == [])

            self.assertEqual(app.core_session.record["events"], [])
            self.assertEqual(len(store.saves), 1)

    async def test_clear_chat_keeps_session_directory_and_usable_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / "sessions")
            record = store.load("current", resume=False, workspace=workspace)
            record["events"] = [{"type": "user", "text": "clear me"}]
            store.save(record)
            connection = await aiosqlite.connect(str(store.database_path("current")))
            saver = AsyncSqliteSaver(connection)
            app = make_app(workspace=workspace, session=record, store=store)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.core_session.checkpointer = saver
                await saver.setup()
                await app._clear_current_chat()

                self.assertTrue(store.session_directory("current").is_dir())
                self.assertTrue(store.path("current").is_file())
                self.assertTrue(store.database_path("current").is_file())
                self.assertEqual(store.read(store.path("current"))["events"], [])
                checkpoint = {
                    "v": 4, "ts": "2026-01-01T00:00:00+00:00", "id": "after-clear",
                    "channel_values": {}, "channel_versions": {},
                    "versions_seen": {}, "pending_sends": [],
                }
                config = {"configurable": {"thread_id": "current", "checkpoint_ns": ""}}
                saved = await saver.aput(config, checkpoint, {}, {})
                self.assertEqual((await saver.aget_tuple(saved)).checkpoint["id"], "after-clear")

    async def test_clear_all_chats_requires_confirmation_and_keeps_active_clean_session(self) -> None:
        """The all-chat clear should require confirmation before deleting sessions."""
        session = {
            "id": "thread-1",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 1,
            "events": [{"type": "user", "text": "clear all"}],
        }
        store = FakeStore()
        app = make_app(session=session, store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "_prompt_choice", return_value="c"):
                await app._handle_history_command("/clear-all-chats")
            self.assertEqual(store.clear_all_calls, 0)
            self.assertEqual(store.clear_compactions_calls, 0)
            self.assertEqual(app.core_session.record["events"], [{"type": "user", "text": "clear all"}])

            with patch.object(app, "_prompt_choice", return_value="o"):
                await app._handle_history_command("/clear-all-chats")
            await pilot.pause()

            self.assertEqual(store.clear_all_calls, 1)
            self.assertEqual(store.clear_compactions_calls, 1)
            self.assertEqual(app.core_session.record["turns"], 0)
            self.assertEqual(app.core_session.record["events"], [])
            self.assertGreaterEqual(len(store.saves), 1)
            rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
            self.assertIn("cleared 3 saved chat sessions and 2 compaction files", rendered)

    async def test_clear_uploads_commands_confirm_current_then_all_backend_paths(self) -> None:
        backend = SimpleNamespace(
            adelete=AsyncMock(return_value=SimpleNamespace(path="deleted", error=None))
        )
        app = make_app(project_backend=backend)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "_prompt_choice", return_value="o"):
                self.assertTrue(await app._handle_history_command("/clear-uploads"))
                self.assertTrue(await app._handle_history_command("/clear-all-uploads"))
            await pilot.pause()

            self.assertEqual(
                [call.args for call in backend.adelete.await_args_list],
                [("/.mira/_uploads/thread-1",), ("/.mira/_uploads",)],
            )
            rendered = "\n".join(
                renderable_plain(block) for block in app.query_one(ChatLog).children
            )
            self.assertIn("current chat uploads cleared", rendered)
            self.assertIn("all uploads cleared", rendered)

    async def test_clear_uploads_cancel_keeps_backend_untouched(self) -> None:
        backend = SimpleNamespace(adelete=AsyncMock())
        app = make_app(project_backend=backend)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch.object(app, "_prompt_choice", return_value="c"):
                self.assertTrue(await app._handle_history_command("/clear-uploads"))
                self.assertTrue(await app._handle_history_command("/clear-all-uploads"))
            await pilot.pause()

            backend.adelete.assert_not_awaited()
            rendered = "\n".join(
                renderable_plain(block) for block in app.query_one(ChatLog).children
            )
            self.assertIn("clear uploads cancelled", rendered)
            self.assertIn("clear all uploads cancelled", rendered)

    async def test_clear_all_chats_confirmation_accepts_ok_shortcut(self) -> None:
        """The all-chat confirmation should work from the ok/cancel choice box."""
        store = FakeStore()
        app = make_app(store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            task = asyncio.create_task(app.submit_prompt(PromptBox.Submitted(prompt, "/clear-all-chats")))
            await pilot.pause()
            await asyncio.wait_for(task, timeout=2)

            await wait_until(lambda: len(list(app.query_one(PromptPanel).query(Button))) == 2)
            buttons = list(app.query_one(PromptPanel).query(Button))
            message = renderable_plain(app.query_one("#prompt-panel-message", Static))
            self.assertEqual([button.label.plain for button in buttons], ["OK (o)", "Cancel (c)"])
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            self.assertIn("Press O to confirm, C or Esc to cancel.", message)

            await pilot.press("o")
            await wait_until(lambda: store.clear_all_calls == 1)

            self.assertEqual(store.clear_all_calls, 1)
            self.assertEqual(store.clear_compactions_calls, 1)

    async def test_clear_all_chats_confirmation_accepts_cancel_shortcut(self) -> None:
        """The all-chat confirmation should visibly support C to cancel."""
        store = FakeStore()
        app = make_app(store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            task = asyncio.create_task(app.submit_prompt(PromptBox.Submitted(prompt, "/clear-all-chats")))
            await pilot.pause()
            await asyncio.wait_for(task, timeout=2)

            await wait_until(lambda: len(list(app.query_one(PromptPanel).query(Button))) == 2)
            buttons = list(app.query_one(PromptPanel).query(Button))
            self.assertEqual([button.label.plain for button in buttons], ["OK (o)", "Cancel (c)"])
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))

            await pilot.press("c")
            await wait_until(lambda: not app.query_one(PromptPanel).display)

            self.assertEqual(store.clear_all_calls, 0)
            self.assertEqual(store.clear_compactions_calls, 0)

    async def test_clear_errors_command_confirm_deletes_error_reports(self) -> None:
        """The error-report clear should delete only .mira/_errors files."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            errors = workspace / ".mira" / "_errors"
            session_errors = errors / "thread-1"
            session_errors.mkdir(parents=True)
            (session_errors / "report.txt").write_text("boom", encoding="utf-8")
            (errors / "latest_error.txt").write_text("latest", encoding="utf-8")
            settings = workspace / ".mira" / "settings.yml"
            settings.write_text("keep: true\n", encoding="utf-8")
            app = make_app(workspace=workspace)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                with patch.object(app, "_prompt_choice", return_value="o"):
                    handled = await app._handle_history_command("/clear-errors")
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertTrue(handled)
                self.assertFalse(errors.exists())
                self.assertEqual(settings.read_text(encoding="utf-8"), "keep: true\n")
                self.assertIn("cleared 2 error report files", rendered)

    async def test_clear_errors_command_cancel_keeps_error_reports(self) -> None:
        """Cancelling the error-report clear should leave reports untouched."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            report = workspace / ".mira" / "_errors" / "thread-1" / "report.txt"
            report.parent.mkdir(parents=True)
            report.write_text("boom", encoding="utf-8")
            app = make_app(workspace=workspace)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                with patch.object(app, "_prompt_choice", return_value="c"):
                    handled = await app._handle_history_command("/clear-errors")
                await pilot.pause()

                rendered = "\n".join(renderable_plain(block) for block in app.query_one(ChatLog).children)
                self.assertTrue(handled)
                self.assertTrue(report.exists())
                self.assertIn("clear error reports cancelled", rendered)

    async def test_clear_chat_commands_keep_error_reports(self) -> None:
        """Chat-history clears should not delete diagnostic error reports."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            report = workspace / ".mira" / "_errors" / "thread-1" / "report.txt"
            report.parent.mkdir(parents=True)
            report.write_text("boom", encoding="utf-8")
            session = {
                "id": "thread-1",
                "workspace": str(workspace),
                "created_at": "2026-01-01T00:00:00+00:00",
                "turns": 1,
                "events": [{"type": "user", "text": "clear me"}],
            }
            app = make_app(workspace=workspace, session=session, store=FakeStore())

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                with patch.object(app, "_prompt_choice", return_value="o"):
                    await app._handle_history_command("/clear-chat")
                self.assertTrue(report.exists())

                with patch.object(app, "_prompt_choice", return_value="o"):
                    await app._handle_history_command("/clear-all-chats")
                self.assertTrue(report.exists())

    async def test_clear_prompts_confirmation_accepts_escape_cancel(self) -> None:
        """The prompt-history clear should visibly support Esc to cancel."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            history_path = workspace / ".mira" / "history.txt"
            history_path.parent.mkdir()
            history_path.write_text("\n# earlier\n+first prompt\n\n", encoding="utf-8")
            app = make_app(workspace=workspace)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                task = asyncio.create_task(app.submit_prompt(PromptBox.Submitted(prompt, "/clear-prompts")))
                await pilot.pause()
                await asyncio.wait_for(task, timeout=2)

                await wait_until(lambda: len(list(app.query_one(PromptPanel).query(Button))) == 2)
                buttons = list(app.query_one(PromptPanel).query(Button))
                message = renderable_plain(app.query_one("#prompt-panel-message", Static))
                self.assertEqual([button.label.plain for button in buttons], ["OK (o)", "Cancel (c)"])
                self.assertIn("Press O to confirm, C or Esc to cancel.", message)

                await pilot.press("escape")
                await wait_until(lambda: not app.query_one(PromptPanel).display)

                self.assertEqual(read_prompt_history(history_path), ["first prompt"])

    async def test_clear_prompts_command_clears_disk_and_prompt_history(self) -> None:
        """Confirming /clear-prompts should clear history.txt and in-memory prompt history."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            history_path = workspace / ".mira" / "history.txt"
            history_path.parent.mkdir()
            history_path.write_text("\n# earlier\n+first prompt\n\n", encoding="utf-8")
            app = make_app(workspace=workspace)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                self.assertEqual(read_prompt_history(history_path), ["first prompt"])

                with patch.object(app, "_prompt_choice", return_value="o"):
                    await app._handle_history_command("/clear-prompts")
                await pilot.pause()

                prompt.value = "draft"
                prompt.focus()
                await pilot.press("up")
                self.assertEqual(history_path.read_text(encoding="utf-8"), "")
                self.assertEqual(prompt.value, "draft")

    async def test_destructive_history_command_is_refused_while_busy(self) -> None:
        """Destructive history commands should not run during an active turn."""
        store = FakeStore()
        app = make_app(store=store)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.notify = Mock()  # type: ignore[method-assign]
            app.busy = True
            prompt = app.query_one(PromptBox)
            before = len(app.query_one(ChatLog).children)
            await app.submit_prompt(PromptBox.Submitted(prompt, "/clear-chat"))
            await pilot.pause()

            self.assertEqual(len(app.query_one(ChatLog).children), before)
            app.notify.assert_called_once()
            self.assertEqual(store.saves, [])

    async def test_settings_command_toggles_tool_and_rebuilds_agents(self) -> None:
        """Keyboard changes should save settings and rebuild agents."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            calls: list[dict[str, Any]] = []

            async def rebuild(**kwargs: Any) -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                with patch("core.application.runtime.reconstruct", new=mock_reconstruct_callback(rebuild)):
                    await app.submit_prompt(PromptBox.Submitted(prompt, "/settings"))
                    await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                    await wait_until(lambda: len(app.query("#settings-toggle-always_allow-edit_file")) == 1)
                    await pilot.pause()
                    self.assertFalse(app.query_one(PromptPanel).display)
                    app.query_one("#settings-toggle-always_allow-edit_file", Button).focus()
                    await pilot.press("y")
                    await pilot.pause()

            loaded = load_settings(workspace)
            self.assertTrue(tool_always_allow(loaded, "edit_file"))
            self.assertEqual(len(calls), 1)
            self.assertTrue(tool_always_allow(calls[0], "edit_file"))

    async def test_settings_command_supports_click_toggling(self) -> None:
        """Clicking a toggle button should toggle it in place."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                async def rebuild(**kwargs: Any) -> None:
                    return None

                with patch("core.application.runtime.reconstruct", new=mock_reconstruct_callback(rebuild)):
                    app._handle_settings_command()
                    await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                    panel = app.query_one(SettingsPanel)
                    await wait_until(
                        lambda: "settings-toggle-always_allow-edit_file"
                        in {candidate.id for candidate in panel.query(Button)}
                    )
                    panel.query_one("#settings-toggle-always_allow-edit_file", Button).press()
                    await pilot.pause()

            self.assertTrue(tool_always_allow(load_settings(workspace), "edit_file"))

    async def test_tracing_profiles_preview_persist_width_and_reload_discovery(self) -> None:
        """Tracing profiles should fill the preview width and refresh through runtime reload."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async def reload_runtime() -> bool:
                app.application.config["tracing_registry"] = load_tracing_registry(workspace)
                app.query_one(SettingsPanel).refresh_tracing_profiles(tuple(app.application.config["tracing_registry"].profiles))
                return True

            app._run_reload_runtime_command = AsyncMock(side_effect=reload_runtime)  # type: ignore[method-assign]

            async with app.run_test(size=(110, 36)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                await wait_until(
                    lambda: "settings-tracing-config"
                    in {candidate.id for candidate in app.query_one(SettingsPanel).query(Button)}
                )
                config_button = app.query_one("#settings-tracing-config", Button)
                tracing_toggle = app.query_one("#settings-toggle-tracing-tracing", Button)
                self.assertTrue(config_button.disabled)
                self.assertEqual(config_button.region.width, tracing_toggle.region.width)
                self.assertEqual(config_button.styles.background, Color.parse("#14524f"))
                self.assertEqual(config_button.styles.color, Color.parse("#e8fffb"))

                tracing_toggle.press()
                await wait_until(lambda: not config_button.disabled)
                await wait_until(
                    lambda: renderable_plain(app.query_one("#settings-status", Static))
                    == "tracing settings saved; Reload Runtime required"
                )
                app.query_one("#settings-tab-models", Button).press()
                app.query_one("#settings-tab-general", Button).press()
                self.assertEqual(
                    renderable_plain(app.query_one("#settings-status", Static)),
                    "tracing settings saved; Reload Runtime required",
                )
                config_button.press()
                await wait_until(lambda: len(app.query("#settings-tracing-back")) == 1)
                await pilot.pause()

                back_button = app.query_one("#settings-tracing-back", Button)
                tracing_detail = app.query_one("#settings-tracing-detail", VerticalScroll)
                self.assertEqual(str(back_button.label), "< Back")
                self.assertEqual(tracing_detail.styles.padding.top, 0)
                self.assertEqual(back_button.styles.margin.top, 1)
                self.assertEqual(back_button.styles.background, Color.parse("#1b3036"))
                self.assertEqual(back_button.styles.color, Color.parse("#eef7f8"))
                self.assertEqual(len(app.query("#settings-tracing-reload")), 0)
                self.assertEqual(len(app.query("#settings-tracing-close")), 0)

                profile = app.query_one("#settings-tracing-profile", Select)
                middleware_spans = app.query_one("#settings-middleware-spans", Select)
                preview_widget = app.query_one("#settings-tracing-preview", Static)
                self.assertEqual(profile.region.width, preview_widget.region.width)
                self.assertEqual(
                    [value for _label, value in profile._options],
                    ["phoenix", "mlflow", "langsmith"],
                )
                preview = renderable_plain(app.query_one("#settings-tracing-preview", Static))
                self.assertIn("tracing:", preview)
                self.assertIn("profile: phoenix", preview)
                self.assertIn("middleware_spans: hidden", preview)
                self.assertIn("headers: {}", preview)
                self.assertIn("span_attributes: {}", preview)
                self.assertEqual(
                    [value for _label, value in middleware_spans._options],
                    ["hidden", "full"],
                )

                rebuild = AsyncMock()
                with patch("core.application.runtime.reconstruct", new=mock_reconstruct_callback(rebuild)):
                    middleware_spans.value = "full"
                    await wait_until(
                        lambda: load_settings(workspace)["tracing"]["middleware_spans"] == "full"
                    )
                    await wait_until(lambda: rebuild.await_count == 1)
                preview = renderable_plain(preview_widget)
                self.assertIn("middleware_spans: full", preview)
                self.assertEqual(
                    renderable_plain(app.query_one("#settings-status", Static)),
                    "middleware span setting saved; agents rebuilt; no reload required",
                )

                tracing_path(workspace).write_text(
                    TRACING_REGISTRY_TEMPLATE
                    + "\n  corporate:\n"
                    + "    endpoint: https://otel.company.example/v1/traces\n"
                    + "    headers:\n"
                    + '      Authorization: "Bearer ${CORP_OTEL_TOKEN}"\n',
                    encoding="utf-8",
                )

                app.query_one("#settings-reload-runtime", Button).press()
                await wait_until(lambda: app._run_reload_runtime_command.await_count == 1)
                await wait_until(
                    lambda: "corporate"
                    in [value for _label, value in app.query_one("#settings-tracing-profile", Select)._options]
                )
                profile.value = "corporate"
                await wait_until(lambda: load_settings(workspace)["tracing"]["profile"] == "corporate")
                preview = renderable_plain(preview_widget)
                self.assertIn("profile: corporate", preview)
                self.assertIn("https://otel.company.example/v1/traces", preview)
                self.assertIn("${CORP_OTEL_TOKEN}", preview)
                self.assertNotIn("resolved-secret", preview)

                back_button.press()
                await wait_until(lambda: len(app.query("#settings-tracing-detail")) == 0)
                await wait_until(
                    lambda: renderable_plain(app.query_one("#settings-status", Static))
                    == "tracing settings saved; Reload Runtime required"
                )
                app._run_reload_runtime_command.assert_awaited_once()

                app._run_reload_runtime_command.return_value = False
                app._run_reload_runtime_command.side_effect = None
                app.query_one("#settings-reload-runtime", Button).press()
                await wait_until(lambda: app._run_reload_runtime_command.await_count == 2)
                await wait_until(
                    lambda: renderable_plain(app.query_one("#settings-status", Static))
                    == "runtime reload failed"
                )

            loaded = load_settings(workspace)["tracing"]
            self.assertEqual(
                loaded,
                {"enabled": True, "profile": "corporate", "middleware_spans": "full"},
            )

    async def test_settings_command_can_always_allow_delete(self) -> None:
        """Delete should use the same configurable approval toggle as other tools."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()

                async def rebuild(**kwargs: Any) -> None:
                    return None

                with patch("core.application.runtime.reconstruct", new=mock_reconstruct_callback(rebuild)):
                    app._handle_settings_command()
                    await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                    await wait_until(
                        lambda: "settings-toggle-always_allow-delete"
                        in {candidate.id for candidate in app.query_one(SettingsPanel).query(Button)}
                    )
                    button = app.query_one("#settings-toggle-always_allow-delete", Button)
                    self.assertFalse(button.disabled)
                    button.press()
                    await wait_until(lambda: tool_always_allow(load_settings(workspace), "delete"))

                self.assertEqual(str(button.label), "yes")

    async def test_settings_command_disables_git_without_deleting_git_directory(self) -> None:
        """Turning off Git protection should save settings and leave .git untouched."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            git_dir = workspace / ".git"
            git_dir.mkdir()
            save_settings(workspace, set_git_protection(load_settings(workspace), True))
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(
                    lambda: "settings-toggle-git-git_protection"
                    in {candidate.id for candidate in panel.query(Button)}
                )
                panel.query_one("#settings-toggle-git-git_protection", Button).focus()
                await pilot.press("n")
                await wait_until(
                    lambda: renderable_plain(panel.query_one("#settings-status", Static))
                    == "Git protection declined; no reload required"
                )

            self.assertTrue(git_dir.exists())
            self.assertFalse(load_settings(workspace)["hitl"]["git_protection"]["enabled"])

    async def test_settings_reset_footer_matches_reload_and_is_disabled_while_busy(self) -> None:
        app = make_app()
        async with app.run_test(size=(110, 35)) as pilot:
            await pilot.pause()
            app._handle_settings_command()
            await pilot.pause()
            panel = app.query_one(SettingsPanel)
            reset = panel.query_one("#settings-reset-default", Button)
            reload = panel.query_one("#settings-reload-runtime", Button)
            self.assertEqual(str(reset.label), "Reset to default")
            self.assertIsNone(app.screen.focused)
            for tab in ("general", "models", "custom", "mcp", "access"):
                panel.query_one(f"#settings-tab-{tab}", Button).press()
                await pilot.pause()
                self.assertEqual(reset.region.right + 1, reload.region.x)
                self.assertEqual(reset.region.y, reload.region.y)
                self.assertEqual(reset.region.height, reload.region.height)
                for attribute in ("background", "color", "border", "padding", "margin", "width"):
                    self.assertEqual(getattr(reset.styles, attribute), getattr(reload.styles, attribute))
                self.assertTrue(reset.visible and reload.visible)
            reload.focus()
            await pilot.press("shift+tab")
            self.assertTrue(reset.has_focus)
            app.busy = True
            await pilot.pause()
            self.assertTrue(reset.disabled)
            panel.reset_change = AsyncMock()
            reset.press()
            await pilot.pause()
            panel.reset_change.assert_not_awaited()
            app.busy = False
            await pilot.pause()
            self.assertFalse(reset.disabled)

    async def test_settings_reset_general_confirmation_cancellation_refresh_and_noop(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_enabled(load_settings(workspace), "read_file", False)
            configured = set_tool_plan_access(configured, "read_file", False)
            configured = set_tool_rubric_access(configured, "read_file", False)
            configured["hitl"]["execute_env"].update(mode="conda_name", name="before")
            configured["tracing"]["enabled"] = True
            configured["system"]["planning_response_status"]["max_retries"] = 6
            configured["system"]["rubric"].update(enabled=True, max_iterations=8)
            save_settings(workspace, configured)
            app = make_app(workspace=workspace, config={"settings": configured})
            async with app.run_test(size=(110, 35)) as pilot:
                await pilot.pause()
                app._prompt_choice = AsyncMock(return_value="c")
                runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock())
                app._handle_settings_command()
                await pilot.pause()
                panel = app.query_one(SettingsPanel)
                reset = panel.query_one("#settings-reset-default", Button)
                body = panel.query_one("#settings-body", VerticalScroll)
                body.scroll_end(animate=False)
                await pilot.pause()
                scroll = body.scroll_y
                with patch("config.settings.save_settings", wraps=save_settings) as save:
                    reset.press()
                    await pilot.pause()
                save.assert_not_called()
                runtime_rebuild.assert_not_awaited()
                self.assertEqual(panel.settings, configured)
                app._prompt_choice.assert_awaited_once_with(
                    "Reset General?", "Restore the default settings for General? Other tabs will not be changed.",
                    [("r", "Reset"), ("c", "Cancel")],
                )
                app._prompt_choice.return_value = "r"
                with patch("config.settings.save_settings", wraps=save_settings) as save:
                    reset.press()
                    await pilot.pause()
                self.assertEqual(save.call_count, 1)
                runtime_rebuild.assert_awaited_once()
                self.assertEqual(panel.query_one("#settings-switcher", ContentSwitcher).current, "settings-body")
                self.assertEqual(body.scroll_y, min(scroll, body.max_scroll_y))
                self.assertTrue(tool_enabled(panel.settings, "read_file"))
                self.assertFalse(tool_plan_access(panel.settings, "read_file"))
                self.assertFalse(tool_rubric_access(panel.settings, "read_file"))
                self.assertEqual(str(panel.query_one("#settings-toggle-enabled-read_file", Button).label), "yes")
                self.assertEqual(panel.query_one("#settings-execute-env-mode", Select).value, "system")
                self.assertEqual(panel.query_one("#settings-execute-env-name", Input).value, "")
                self.assertEqual(panel.query_one("#settings-planning-response-status-max-retries", Input).value, "2")
                self.assertEqual(panel.query_one("#settings-rubric-max-iterations", Input).value, "3")
                self.assertFalse(rubric_enabled(panel.settings))
                self.assertIn("tracing requires Reload Runtime", renderable_plain(panel.query_one("#settings-status", Static)))
                self.assertEqual(load_settings(workspace), panel.settings)
                runtime_rebuild.reset_mock()
                with patch("config.settings.save_settings", wraps=save_settings) as save:
                    reset.press()
                    await pilot.pause()
                save.assert_not_called()
                runtime_rebuild.assert_not_awaited()

    async def test_settings_reset_custom_and_access_keep_other_policies(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_enabled(load_settings(workspace), "custom", False)
            configured = set_tool_plan_access(configured, "custom", True)
            configured = set_tool_ptc(configured, "custom", True)
            configured["hitl"]["tools"]["custom"]["always_allow"] = True
            configured = set_tool_plan_access(configured, "read_file", False)
            save_settings(workspace, configured)
            app = make_app(workspace=workspace, config={"settings": configured})
            async with app.run_test(size=(110, 35)) as pilot:
                await pilot.pause()
                app._prompt_choice = AsyncMock(return_value="r")
                runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock())
                app.core_session.mode.setdefault("resources", {})["tools"] = [{"name": "custom", "source": "project"}]
                app._handle_settings_command("custom")
                await pilot.pause()
                panel = app.query_one(SettingsPanel)
                reset = panel.query_one("#settings-reset-default", Button)
                reset.press()
                await pilot.pause()
                self.assertTrue(tool_enabled(panel.settings, "custom"))
                self.assertFalse(tool_always_allow(panel.settings, "custom"))
                self.assertTrue(tool_plan_access(panel.settings, "custom"))
                self.assertTrue(tool_ptc(panel.settings, "custom"))
                self.assertFalse(tool_plan_access(panel.settings, "read_file"))
                self.assertEqual(str(panel.query_one("#settings-toggle-enabled-custom", Button).label), "yes")
                panel.query_one("#settings-tab-access", Button).press()
                await pilot.pause()
                panel.query_one("#settings-access-policy-plan", Button).press()
                await pilot.pause()
                before = {name: (tool_enabled(panel.settings, name), tool_always_allow(panel.settings, name)) for name in panel.settings["hitl"]["tools"]}
                reset.press()
                await pilot.pause()
                self.assertEqual(before, {name: (tool_enabled(panel.settings, name), tool_always_allow(panel.settings, name)) for name in before})
                self.assertFalse(tool_plan_access(panel.settings, "custom"))
                self.assertTrue(tool_plan_access(panel.settings, "read_file"))
                self.assertEqual(str(panel.query_one("#settings-toggle-plan_access-custom", Button).label), "no")
                self.assertEqual(str(panel.query_one("#settings-toggle-plan_access-read_file", Button).label), "yes")
                self.assertEqual(panel.query_one("#settings-access-switcher", ContentSwitcher).current, "settings-access-detail")
                self.assertEqual(str(panel.query_one("#settings-access-policy-plan", Button).label), panel._access_policy_label("plan"))
                self.assertEqual([call.args[0] for call in app._prompt_choice.await_args_list], ["Reset Custom Tools?", "Reset Access?"])

    async def test_settings_reset_models_installs_unset_defaults_and_refreshes_selects(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            config = managed_model_config()
            config["settings"]["models"]["rubric"] = "test"
            config["settings"]["models"]["subagents"] = {"worker": {"enabled": True, "model": "test"}}
            save_settings(workspace, config["settings"])
            profiles = workspace / ".mira/models.yml"
            profiles.write_text("model definitions stay here", encoding="utf-8")
            app = make_app(workspace=workspace, config=config)
            async with app.run_test(size=(110, 35)) as pilot:
                await pilot.pause()
                app._prompt_choice = AsyncMock(return_value="r")
                app.core_session.mode.setdefault("resources", {})["subagents"] = [{"name": "worker", "kind": "raw"}]
                app._handle_settings_command("models")
                await pilot.pause()
                panel = app.query_one(SettingsPanel)
                with patch("agent.llm.get_llm", side_effect=AssertionError("unset defaults must not select a model")):
                    panel.query_one("#settings-reset-default", Button).press()
                    await pilot.pause()
                self.assertEqual(panel.settings["models"], DEFAULT_SETTINGS["models"])
                self.assertEqual(load_settings(workspace)["models"], DEFAULT_SETTINGS["models"])
                self.assertIsNone(app.core_session.agent)
                self.assertIsNone(app.core_session.plan_agent)
                self.assertEqual(app.model_name, "unset")
                for role in ("main", "rubric", "summarization"):
                    self.assertEqual(panel.query_one(f"#settings-model-{role}", Select).value, "__mira_default__")
                self.assertEqual(panel.query_one("#settings-subagent-model-worker", Select).value, "__mira_default__")
                self.assertEqual(str(panel.query_one("#settings-toggle-subagent_enabled-worker", Button).label), "no")
                self.assertEqual(panel.query_one("#settings-model-context-limit", Input).value, str(DEFAULT_SETTINGS["models"]["context_limit_tokens"]))
                self.assertEqual(profiles.read_text(encoding="utf-8"), "model definitions stay here")
                self.assertIn("Main is unset", renderable_plain(panel.query_one("#settings-status", Static)))

    async def test_settings_reset_save_and_rebuild_failures_restore_settings_and_controls(self) -> None:
        for tab, failure in (("general", "save"), ("general", "rebuild"), ("models", "rebuild")):
            with self.subTest(tab=tab, failure=failure), tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                workspace = Path(directory)
                original = set_tool_enabled(load_settings(workspace), "read_file", False)
                if tab == "models":
                    original = set_model_assignment(original, "main", "test")
                save_settings(workspace, original)
                original = load_settings(workspace)
                before = (workspace / ".mira/settings.yml").read_bytes()
                app = make_app(workspace=workspace, config={"settings": original})
                async with app.run_test(size=(110, 35)) as pilot:
                    await pilot.pause()
                    app._prompt_choice = AsyncMock(return_value="r")
                    runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock(side_effect=RuntimeError("rebuild failed") if failure == "rebuild" else None))
                    app._rebuild_model_agents = AsyncMock(side_effect=RuntimeError("rebuild failed"))
                    app._write_error_report = Mock(return_value="error.txt")
                    app._handle_settings_command(tab)
                    await pilot.pause()
                    panel = app.query_one(SettingsPanel)
                    with patch("config.settings.save_settings", wraps=save_settings) as save:
                        if failure == "save":
                            save.return_value = False
                            save.side_effect = lambda *args: False
                        panel.query_one("#settings-reset-default", Button).press()
                        await pilot.pause()
                    self.assertEqual(save.call_count, 1 if failure == "save" else 2)
                    self.assertEqual(panel.settings, original)
                    self.assertEqual(app.application.config["settings"], original)
                    self.assertEqual((workspace / ".mira/settings.yml").read_bytes(), before)
                    self.assertEqual(str(panel.query_one("#settings-toggle-enabled-read_file", Button).label), "no")
                    if tab == "models":
                        self.assertEqual(panel.query_one("#settings-model-main", Select).value, "test")
                    self.assertFalse(panel.query_one("#settings-reset-default", Button).disabled)

    async def test_settings_reset_mcp_reconciles_once_and_rolls_back_runtime_on_failure(self) -> None:
        from tests.test_mcp import MCPManagerTests, FakeSession

        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                workspace = Path(directory)
                helper = MCPManagerTests()
                manager = await helper.make_manager(workspace, {"docs": {"command": "fake"}}, {"docs": FakeSession(["search"])})
                configured = load_settings(workspace)
                configured["mcp"] = {"servers": {"docs": {"enabled": True, "always_allow": True, "approved_fingerprint": manager.servers["docs"].fingerprint, "tools": {"search": {"enabled": False, "always_allow": True, "ptc": True}}}}}
                if fail:
                    configured["mcp"]["servers"]["docs"]["tools"]["search"]["enabled"] = True
                save_settings(workspace, configured)
                definitions = (workspace / ".mira/mcp/mcp.json").read_bytes()
                app = make_app(workspace=workspace, config={"settings": configured})
                async with app.run_test(size=(110, 35)) as pilot:
                    await pilot.pause()
                    install_mcp_fixture(app, manager)
                    app._prompt_choice = AsyncMock(return_value="r")
                    registrations = []

                    async def rebuild() -> None:
                        registrations.append(manager.tools_for_mode(app.application.config["settings"], planning=False)[1])
                        if fail and len(registrations) == 1:
                            raise RuntimeError("rebuild failed")

                    runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock(side_effect=rebuild))
                    app._write_error_report = Mock(return_value="error.txt")
                    app._handle_settings_command("mcp")
                    await pilot.pause()
                    panel = app.query_one(SettingsPanel)
                    with patch("config.settings.save_settings", wraps=save_settings) as save:
                        panel.query_one("#settings-reset-default", Button).press()
                        await pilot.pause()
                        await wait_until(lambda: not panel._runtime_busy and bool(renderable_plain(panel.query_one("#settings-status", Static))))
                    self.assertEqual(save.call_count, 2 if fail else 1, (
                        registrations, runtime_rebuild.await_count,
                        renderable_plain(panel.query_one("#settings-status", Static)),
                    ))
                    self.assertEqual(runtime_rebuild.await_count, 2 if fail else 1)
                    self.assertEqual((workspace / ".mira/mcp/mcp.json").read_bytes(), definitions)
                    if fail:
                        self.assertEqual(load_settings(workspace), configured)
                        self.assertEqual(panel.settings, configured)
                        self.assertTrue(manager.servers["docs"].usable)
                        self.assertEqual(registrations[-1][0]["name"], "mcp__docs__search")
                    else:
                        self.assertEqual(manager.servers["docs"].status, "Approval required")
                        self.assertFalse(manager._session_approvals)
                        self.assertEqual(manager.tools_for_mode(panel.settings, planning=False)[1], [])
                        self.assertTrue(mcp_tool_policy(panel.settings, "docs", "search").ptc)
                        self.assertEqual(str(panel.query_one("#settings-toggle-mcp_server_enabled-docs-docs", Button).label), "yes")
                        self.assertEqual(str(panel.query_one("#settings-toggle-mcp_tool_allow-docs-search", Button).label), "no")
                        self.assertTrue(panel.query_one("#settings-toggle-mcp_tool_allow-docs-search", Button).disabled)
                    install_mcp_fixture(app, None)
                await manager.shutdown()

    async def test_settings_panel_renders_default_rows_and_closes(self) -> None:
        """The settings panel should include default rows and close with q."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(
                    lambda: "settings-access-policy-plan"
                    in {candidate.id for candidate in panel.query(Button)}
                )
                await pilot.pause()
                rendered = "\n".join(renderable_plain(child) for child in panel.query(Static))
                static_labels = {renderable_plain(child).strip() for child in panel.query(Static)}
                buttons = {button.id: button for button in panel.query(Button)}

                self.assertIn("Tracing", rendered)
                self.assertIn("settings-tracing-config", buttons)
                self.assertIn("Settings", rendered)
                self.assertIn("enable", rendered)
                self.assertIn("always allow", rendered)
                self.assertIn("System Settings", rendered)
                self.assertNotIn("Inbuilt Tools", rendered)
                self.assertIn("Core Tools (Read-only)", rendered)
                self.assertIn("Core Tools (Actions)", rendered)
                self.assertIn("Additional Tools", rendered)
                self.assertIsNone(app.screen.focused)
                self.assertFalse(panel.query_one("#settings-close", Button).has_focus)
                self.assertIn("Execute Environment", rendered)
                self.assertIn("Run commands in", rendered)
                self.assertIn("Additional env var names", rendered)
                self.assertIn("Custom Tools", rendered)
                self.assertNotIn("Tool", static_labels)
                self.assertIn("Git Protection", rendered)
                self.assertIn("Dynamic eval subagents", rendered)
                self.assertIn("Response schemas", rendered)
                self.assertIn("Planning todos", rendered)
                self.assertIn("Response-status retries", rendered)
                self.assertIn("Rubric Middleware", rendered)
                self.assertIn("Maximum iterations", rendered)
                self.assertIn("write_file", rendered)
                self.assertIn("edit_file", rendered)
                self.assertIn("eval", rendered)
                self.assertIn("task", rendered)
                self.assertIn("execute", rendered)
                self.assertIn("delete", rendered)
                self.assertEqual(
                    [
                        renderable_plain(row.query_one(".settings-label", Static))
                        for row in panel.query(".settings-inbuilt-tool-row")
                    ],
                    [
                        "ls",
                        "read_file",
                        "glob",
                        "grep",
                        "write_file",
                        "edit_file",
                        "delete",
                        "execute",
                        "eval",
                        "task",
                        "validate_skill",
                    ],
                )
                self.assertEqual(
                    [renderable_plain(widget) for widget in panel.query(".settings-section.inbuilt")],
                    ["Core Tools (Read-only)", "Core Tools (Actions)", "Additional Tools"],
                )
                self.assertIn("settings-toggle-git-git_protection", buttons)
                self.assertIn("settings-toggle-system-dynamic_subagents", buttons)
                self.assertIn("settings-toggle-response_schema-response_schema", buttons)
                self.assertIn("settings-toggle-todos-planning_todos", buttons)
                self.assertIn("settings-toggle-rubric-rubric", buttons)
                self.assertIn("settings-toggle-enabled-edit_file", buttons)
                self.assertIn("settings-toggle-always_allow-edit_file", buttons)
                self.assertIn("settings-toggle-enabled-write_file", buttons)
                for read_tool in READ_ONLY_BUILTIN_TOOLS:
                    enable = buttons[f"settings-toggle-enabled-{read_tool}"]
                    always_allow = buttons[f"settings-toggle-always_allow-{read_tool}"]
                    self.assertEqual(str(enable.label), "yes")
                    self.assertFalse(enable.disabled)
                    self.assertEqual(str(always_allow.label), "-")
                    self.assertTrue(always_allow.disabled)
                self.assertIn("settings-toggle-enabled-execute", buttons)
                self.assertIn("settings-toggle-always_allow-execute", buttons)
                self.assertIn("settings-tab-access", buttons)
                self.assertIn("settings-close", buttons)
                self.assertIn("settings-reload-runtime", buttons)
                self.assertEqual(str(buttons["settings-reload-runtime"].label), "Reload runtime")
                execute_env_select = panel.query_one("#settings-execute-env-mode", Select)
                await wait_until(lambda: execute_env_select.value == "system")
                execute_env_select_current = execute_env_select.query_one("SelectCurrent")
                execute_env_allow = panel.query_one("#settings-execute-env-allow", Input)
                self.assertEqual(execute_env_select.value, "system")
                self.assertEqual(execute_env_select.styles.width, execute_env_allow.styles.width)
                self.assertEqual(execute_env_select.styles.height, execute_env_allow.styles.height)
                self.assertEqual(execute_env_select_current.styles.background, execute_env_allow.styles.background)
                self.assertEqual(execute_env_select_current.styles.border, execute_env_allow.styles.border)
                self.assertEqual(execute_env_select_current.styles.color, Color.parse("#e8fffb"))
                self.assertEqual(
                    execute_env_select_current.query_one("#label", Static).styles.color,
                    Color.parse("#e8fffb"),
                )
                execute_env_select.scroll_visible(animate=False, immediate=True)
                await pilot.pause()
                execute_env_select.focus(scroll_visible=False)
                await wait_until(lambda: execute_env_select.has_focus)
                self.assertEqual(
                    execute_env_select_current.styles.border_top,
                    ("solid", Color.parse("#5bb8b1")),
                )
                execute_env_select.action_show_overlay()
                await wait_until(lambda: execute_env_select.expanded)
                execute_env_select_overlay = execute_env_select.query_one("SelectOverlay")
                self.assertEqual(execute_env_select_overlay.styles.background, Color.parse("#151a1d"))
                self.assertEqual(
                    execute_env_select_overlay.styles.border_top,
                    ("solid", Color.parse("#5bb8b1")),
                )
                highlighted_option = execute_env_select_overlay.get_component_styles(
                    "option-list--option-highlighted"
                )
                self.assertEqual(highlighted_option.background, Color.parse("#14524f"))
                self.assertEqual(highlighted_option.color, Color.parse("#e8fffb"))
                self.assertEqual(execute_env_allow.value, "")
                self.assertEqual(
                    execute_env_allow.placeholder,
                    "<CUDA_HOME, HF_HOME, REQUESTS_CA_BUNDLE>",
                )
                self.assertTrue(execute_env_allow.display)
                self.assertEqual(str(buttons["settings-toggle-git-git_protection"].label), "Configure")
                self.assertEqual(str(buttons["settings-toggle-system-dynamic_subagents"].label), "no")
                self.assertEqual(str(buttons["settings-toggle-response_schema-response_schema"].label), "yes")
                self.assertTrue(buttons["settings-toggle-response_schema-response_schema"].disabled)
                self.assertEqual(str(buttons["settings-toggle-todos-planning_todos"].label), "no")
                self.assertEqual(str(buttons["settings-toggle-rubric-rubric"].label), "no")
                rubric_input = panel.query_one("#settings-rubric-max-iterations", Input)
                response_status_input = panel.query_one(
                    "#settings-planning-response-status-max-retries", Input
                )
                rubric_toggle = buttons["settings-toggle-rubric-rubric"]
                self.assertEqual(rubric_input.value, "3")
                self.assertTrue(rubric_input.disabled)
                self.assertEqual(rubric_input.styles.width, rubric_toggle.styles.width)
                self.assertEqual(rubric_input.styles.min_width, rubric_toggle.styles.min_width)
                self.assertEqual(rubric_input.styles.height, rubric_toggle.styles.height)
                self.assertEqual(rubric_input.styles.border_top[0], "")
                self.assertEqual(rubric_input.styles.background, Color.parse("#151a1d"))
                self.assertEqual(response_status_input.value, "2")
                self.assertFalse(response_status_input.disabled)
                self.assertEqual(response_status_input.styles.width, rubric_input.styles.width)
                self.assertEqual(response_status_input.styles.min_width, rubric_input.styles.min_width)
                self.assertEqual(response_status_input.styles.height, rubric_input.styles.height)
                self.assertEqual(response_status_input.styles.border_top[0], "")
                self.assertEqual(response_status_input.region.x, rubric_toggle.region.x)
                self.assertEqual(rubric_input.region.x, rubric_toggle.region.x)
                self.assertEqual(str(buttons["settings-toggle-enabled-edit_file"].label), "yes")
                self.assertFalse(buttons["settings-toggle-enabled-edit_file"].disabled)
                self.assertEqual(str(buttons["settings-toggle-enabled-execute"].label), "no")
                self.assertFalse(buttons["settings-toggle-enabled-execute"].disabled)
                self.assertEqual(str(buttons["settings-toggle-always_allow-execute"].label), "no")
                self.assertTrue(buttons["settings-toggle-always_allow-execute"].disabled)
                self.assertEqual(str(buttons["settings-toggle-always_allow-edit_file"].label), "no")
                self.assertEqual(str(buttons["settings-toggle-always_allow-write_file"].label), "no")
                self.assertEqual(str(buttons["settings-toggle-always_allow-delete"].label), "no")
                self.assertFalse(buttons["settings-toggle-always_allow-delete"].disabled)
                self.assertTrue(
                    str(buttons["settings-access-policy-plan"].label).endswith("5 allowed      >")
                )
                self.assertTrue(
                    str(buttons["settings-access-policy-ptc"].label).endswith("5 allowed      >")
                )
                self.assertTrue(
                    str(buttons["settings-access-policy-rubric"].label).endswith("5 allowed      >")
                )
                self.assertNotIn("Adds write_todos", rendered)
                self.assertNotIn("Enter a whole number", rendered)
                self.assertNotIn("Press Enter/click", rendered)
                self.assertNotIn("Examples only", rendered)

                panel.query_one("#settings-tab-mcp", Button).press()
                await pilot.pause()
                mcp_guidance = panel.query_one("#settings-mcp-guidance", Static)
                mcp_empty = panel.query_one(".settings-mcp-empty", Static)
                self.assertEqual(mcp_empty.region.y, mcp_guidance.region.bottom + 2)

                panel.query_one("#settings-close", Button).press()
                await wait_until(lambda: len(app.query(SettingsPanel)) == 0)
                await wait_until(lambda: app.query_one(PromptBox).has_focus)

    async def test_settings_repeated_tool_guard_persistence_rebuild_failure_and_reset(self) -> None:
        from config.settings import repeated_tool_call_guard_settings

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            rebuilt = []

            async def rebuild() -> None:
                rebuilt.append(repeated_tool_call_guard_settings(app.application.config))

            async with app.run_test(size=(110, 40)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-guard-max-repeats")) == 1)
                toggle = panel.query_one("#settings-toggle-repeated_tool_call_guard-repeated_tool_call_guard", Button)
                repeats = panel.query_one("#settings-guard-max-repeats", Input)
                recovery = panel.query_one("#settings-guard-max-blocked-attempts", Input)
                self.assertTrue(repeats.disabled and recovery.disabled)
                self.assertEqual((repeats.value, recovery.value), ("3", "2"))
                toggle.press()
                await pilot.pause()
                self.assertFalse(repeats.disabled or recovery.disabled)
                self.assertEqual(repeats.styles.width, panel.query_one("#settings-rubric-max-iterations", Input).styles.width)
                for control, value in ((repeats, "6"), (recovery, "4")):
                    control.value = value
                    await panel.submit_execute_env_input(Input.Submitted(control, value))
                self.assertEqual(rebuilt[-1], {"enabled": True, "max_repeats": 6, "max_blocked_attempts": 4})
                for invalid in ("0", "-1", "101", "true", "bad", "3.5", ""):
                    for control, saved in ((repeats, "6"), (recovery, "4")):
                        control.value = invalid
                        await panel.submit_execute_env_input(Input.Submitted(control, invalid))
                        self.assertEqual(control.value, saved)
                self.assertEqual(len(rebuilt), 3)
                toggle.press()
                await pilot.pause()
                self.assertTrue(repeats.disabled and recovery.disabled)
                self.assertEqual(repeated_tool_call_guard_settings(load_settings(workspace)),
                                 {"enabled": False, "max_repeats": 6, "max_blocked_attempts": 4})
                toggle.press()
                await pilot.pause()
                self.assertFalse(repeats.disabled or recovery.disabled)
                self.assertEqual((repeats.value, recovery.value), ("6", "4"))

                # Runtime rebuild failure rolls YAML and visible values back.
                runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock(side_effect=RuntimeError("rebuild failed")))
                repeats.value = "8"
                await panel.submit_execute_env_input(Input.Submitted(repeats, "8"))
                self.assertEqual(repeats.value, "6")
                self.assertEqual(repeated_tool_call_guard_settings(load_settings(workspace))["max_repeats"], 6)
                self.assertIn("agent rebuild failed", renderable_plain(panel.query_one("#settings-status", Static)))
                toggle.press()
                await pilot.pause()
                self.assertEqual(str(toggle.label), "yes")
                self.assertFalse(repeats.disabled or recovery.disabled)

                mock_runtime_reconstruction(self, app.application, rebuild)
                app._prompt_choice = AsyncMock(return_value="r")
                panel.query_one("#settings-reset-default", Button).press()
                await pilot.pause()
                self.assertEqual((repeats.value, recovery.value), ("3", "2"))
                self.assertTrue(repeats.disabled and recovery.disabled)
                self.assertEqual(str(toggle.label), "no")
                self.assertEqual(load_settings(workspace), panel.settings)

    async def test_settings_panel_validates_and_persists_rubric_iterations(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            rebuilds = []

            async def rebuild() -> None:
                rebuilds.append(True)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query(Button)) >= 10)
                toggle = panel.query_one("#settings-toggle-rubric-rubric", Button)
                control = panel.query_one("#settings-rubric-max-iterations", Input)

                self.assertTrue(control.disabled)
                toggle.press()
                await pilot.pause()
                self.assertFalse(control.disabled)
                self.assertTrue(rubric_enabled(load_settings(workspace)))

                control.value = "21"
                await panel.submit_execute_env_input(Input.Submitted(control, "21"))
                self.assertEqual(control.value, "3")
                self.assertEqual(rubric_max_iterations(load_settings(workspace)), 3)

                control.value = "5"
                await panel.submit_execute_env_input(Input.Submitted(control, "5"))
                self.assertEqual(control.value, "5")
                self.assertEqual(rubric_max_iterations(load_settings(workspace)), 5)
                self.assertEqual(len(rebuilds), 2)

    async def test_settings_panel_validates_and_persists_response_status_retries(self) -> None:
        """The always-on recovery cap should restore invalid values and rebuild agents."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            rebuilds = []

            async def rebuild() -> None:
                rebuilds.append(True)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(
                    lambda: len(panel.query("#settings-planning-response-status-max-retries")) == 1
                )
                control = panel.query_one(
                    "#settings-planning-response-status-max-retries", Input
                )

                self.assertFalse(control.disabled)
                control.value = "0"
                await panel.submit_execute_env_input(Input.Submitted(control, "0"))
                self.assertEqual(control.value, "2")
                self.assertEqual(planning_response_status_max_retries(load_settings(workspace)), 2)
                self.assertIn("1 to 20", str(panel.query_one("#settings-status", Static).render()))

                control.value = "5"
                await panel.submit_execute_env_input(Input.Submitted(control, "5"))
                self.assertEqual(control.value, "5")
                self.assertEqual(planning_response_status_max_retries(load_settings(workspace)), 5)
                self.assertEqual(len(rebuilds), 1)

    async def test_rubric_setting_change_keeps_goal_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                runtime_rebuild = mock_runtime_reconstruction(self, app.application, AsyncMock())
                goal = goal_artifact(goal_id="goal-1", title="Search", objective="Add search.", success_criteria="- Search works.", rubric_enabled=False, rubric_iterations=3)
                app.core_session.record["current_goal"] = goal
                app.core_session.mode["current_goal"] = goal
                await pilot.pause()

                updated = set_rubric_enabled(app.application.config["settings"], True)
                ok, _ = await app._apply_settings(updated)

                self.assertTrue(ok)
                self.assertEqual(app.core_session.record["current_goal"]["id"], "goal-1")
                self.assertFalse(app.core_session.record["current_goal"]["rubric_enabled"])
                runtime_rebuild.assert_awaited_once()

    async def test_tool_section_headers_match_system_spacing(self) -> None:
        """Tool tables should use the compact System Settings row progression."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 55)) as pilot:
                await pilot.pause()
                app.core_session.mode.setdefault("resources", {})["tools"] = [
                    {
                        "name": "project_status",
                        "path": "/.mira/tools/status.py",
                        "source": "project",
                        "replaces": "",
                    }
                ]
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query(SettingsHeaderRow)) == 6)
                await pilot.pause()

                labels = {
                    renderable_plain(widget).strip(): widget
                    for widget in panel.query(Static)
                    if renderable_plain(widget).strip()
                }
                tabs = panel.query_one("#settings-tabs", Horizontal)
                headers = list(panel.query(SettingsHeaderRow))
                system_header, custom_header = headers[0], headers[5]
                self.assertEqual(
                    labels["System Settings"].region.y,
                    tabs.region.y + tabs.region.height + 2,
                )

                for section_name, header, first_row in (
                    ("System Settings", system_header, labels["Git Protection"]),
                ):
                    section = labels[section_name]
                    self.assertEqual(header.region.y, section.region.y + section.region.height)
                    self.assertEqual(first_row.region.y, header.region.y + header.region.height)

                panel.query_one("#settings-tab-custom", Button).press()
                await pilot.pause()
                custom_section = labels["Custom Tools"]
                custom_first_row = labels["project_status"]
                self.assertEqual(
                    custom_section.region.y,
                    tabs.region.y + tabs.region.height + 2,
                )
                self.assertEqual(custom_header.region.y, custom_section.region.y + custom_section.region.height)
                self.assertEqual(custom_first_row.region.y, custom_header.region.y + custom_header.region.height)

                self.assertEqual(len(custom_header.query(".settings-column-label.plan")), 0)
                panel.query_one("#settings-tab-mcp", Button).press()
                await pilot.pause()
                self.assertEqual(len(panel.query(".settings-section.mcp")), 0)
                self.assertIn("No MCP servers configured", labels)

                panel.query_one("#settings-tab-general", Button).press()
                await pilot.pause()
                execute_section = labels["Execute Environment"]
                inbuilt_section = labels["Core Tools (Read-only)"]
                last_system_row = labels["Maximum iterations"]
                last_inbuilt_row = labels["validate_skill"]
                run_commands = labels["Run commands in"]
                last_execute_row = labels["Additional env var names"]
                git_protection = labels["Git Protection"]
                git_toggle = panel.query_one("#settings-toggle-git-git_protection", Button)
                self.assertGreater(inbuilt_section.region.y, last_system_row.region.y)
                self.assertEqual(
                    execute_section.region.y,
                    last_inbuilt_row.region.y + last_inbuilt_row.region.height + 1,
                )
                self.assertEqual(run_commands.region.y, execute_section.region.y + execute_section.region.height)
                self.assertEqual(git_protection.region.width, 44)
                self.assertEqual(git_toggle.region.x, git_protection.region.right)
                self.assertEqual(run_commands.region.width, 30)
                self.assertFalse(panel.query_one("#settings-custom-body").display)
                self.assertTrue(panel.query_one("#settings-body").display)
                settings_window = panel.query_one("#settings-window")
                settings_body = panel.query_one("#settings-body")
                settings_status = panel.query_one("#settings-status", Static)
                settings_reload = panel.query_one("#settings-reload-runtime", Button)
                self.assertEqual(settings_status.region.y, settings_body.region.bottom + 1)
                self.assertEqual(settings_status.region.bottom, settings_window.content_region.bottom)
                self.assertEqual(settings_reload.region.right, settings_window.content_region.right)
                self.assertEqual(settings_reload.region.bottom, settings_window.content_region.bottom)
                self.assertEqual(settings_reload.region.width, 20)
                self.assertEqual(settings_reload.styles.background, Color.parse("#1b3036"))
                self.assertEqual(settings_reload.styles.color, Color.parse("#eef7f8"))

    async def test_settings_panel_uses_native_content_switcher_for_tabs(self) -> None:
        """Settings tabs should delegate page visibility to ContentSwitcher."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 40)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: panel._model_controls_ready)
                switcher = panel.query_one("#settings-switcher", ContentSwitcher)
                pages = {
                    "general": "settings-body",
                    "models": "settings-models-body",
                    "custom": "settings-custom-body",
                    "mcp": "settings-mcp-body",
                    "access": "settings-access-body",
                }

                self.assertEqual(switcher.current, pages["general"])
                for tab, page_id in pages.items():
                    panel.query_one(f"#settings-tab-{tab}", Button).press()
                    await pilot.pause()
                    self.assertEqual(switcher.current, page_id)
                    self.assertIs(switcher.visible_content, panel.query_one(f"#{page_id}"))
                    self.assertTrue(panel.query_one(f"#settings-tab-{tab}", Button).has_class("active"))
                    if tab == "access":
                        self.assertIsNone(app.screen.focused)
                    for candidate_id in pages.values():
                        self.assertEqual(
                            panel.query_one(f"#{candidate_id}").display,
                            candidate_id == page_id,
                        )

    async def test_settings_access_recycles_one_body_and_counts_only_effective_tools(self) -> None:
        """Access should omit disabled tools, count explicit grants, and persist toggles."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_plan_access(load_settings(workspace), "custom_search", True)
            configured = set_tool_rubric_access(configured, "custom_search", False)
            configured["hitl"]["tools"]["disabled_custom"] = {
                "enabled": False,
                "ptc": True,
                "rubric": True,
            }
            configured = set_mcp_tool_policy_value(configured, "docs", "search", "rubric", True)
            configured.setdefault("mcp", {}).setdefault("servers", {}).setdefault("off", {})["enabled"] = False
            configured = set_mcp_tool_policy_value(configured, "off", "hidden", "rubric", True)
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})
            docs = SimpleNamespace(
                name="docs",
                transport="http",
                transient=False,
                usable=True,
                tools=[object()],
                tool_metadata=[{"original_name": "search"}],
            )
            off = SimpleNamespace(
                name="off",
                transport="http",
                transient=False,
                usable=True,
                tools=[object()],
                tool_metadata=[{"original_name": "hidden"}],
            )

            async with app.run_test(size=(110, 35)) as pilot:
                await pilot.pause()
                async def rebuild() -> None:
                    return None

                mock_runtime_reconstruction(self, app.application, rebuild)
                install_mcp_fixture(app, SimpleNamespace(
                    servers={"docs": docs, "off": off},
                    show_status=False,
                    shutdown=AsyncMock(),
                ))
                app.core_session.mode.setdefault("resources", {})["tools"] = [
                    {"name": "custom_search", "source": "project"},
                    {"name": "disabled_custom", "source": "project"},
                ]
                app._handle_settings_command("access")
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-access-policy-rubric")) == 1)
                await pilot.pause()
                self.assertEqual(
                    renderable_plain(panel.query_one(".settings-access-landing-heading", Static)),
                    "Tool Access",
                )
                access_heading = panel.query_one(".settings-access-landing-heading", Static)
                self.assertEqual(access_heading.styles.color, Color.parse("#D8DEE9"))
                self.assertEqual(access_heading.styles.margin.top, 2)
                self.assertIsNone(app.screen.focused)
                self.assertEqual(
                    renderable_plain(panel.query_one(".settings-access-description", Static)),
                    "Review and configure tool access for each policy.",
                )
                labels = {button.id: str(button.label) for button in panel.query(".settings-access-policy")}
                self.assertTrue(labels["settings-access-policy-plan"].startswith("Plan"))
                self.assertTrue(labels["settings-access-policy-plan"].endswith("6 allowed      >"))
                self.assertTrue(labels["settings-access-policy-ptc"].startswith("PTC"))
                self.assertTrue(labels["settings-access-policy-ptc"].endswith("5 allowed      >"))
                self.assertTrue(labels["settings-access-policy-rubric"].startswith("Rubric"))
                self.assertTrue(labels["settings-access-policy-rubric"].endswith("6 allowed      >"))
                plan_button = panel.query_one("#settings-access-policy-plan", Button)
                execute_select = panel.query_one("#settings-execute-env-mode", Select)
                self.assertEqual(plan_button.region.width, 56)
                self.assertEqual(plan_button.styles.width, execute_select.styles.width)
                self.assertEqual(plan_button.styles.height, execute_select.styles.height)
                ptc_button = panel.query_one("#settings-access-policy-ptc", Button)
                self.assertEqual(ptc_button.region.height, 3)
                self.assertEqual(ptc_button.styles.margin.bottom, 0)
                self.assertEqual(ptc_button.styles.border_top, ("solid", Color.parse("#56616a")))
                ptc_button.focus()
                await pilot.pause()
                self.assertEqual(ptc_button.styles.border_top, ("solid", Color.parse("#5bb8b1")))
                self.assertEqual(ptc_button.styles.background, Color.parse("#151a1d"))
                self.assertNotIn("reverse", str(ptc_button.styles.text_style))

                panel.query_one("#settings-access-policy-rubric", Button).press()
                await wait_until(lambda: len(panel.query("#settings-toggle-rubric_access-custom_search")) == 1)
                await pilot.pause()
                switcher = panel.query_one("#settings-access-switcher", ContentSwitcher)
                self.assertEqual(switcher.current, "settings-access-detail")
                detail = panel.query_one("#settings-access-detail")
                back = panel.query_one("#settings-access-back", Button)
                self.assertTrue(back.compact)
                self.assertEqual(str(back.label), "< Back")
                self.assertEqual(back.region.height, 1)
                self.assertTrue(all(edge[0] == "" for edge in back.styles.border))
                back.focus()
                await pilot.pause()
                self.assertEqual(back.styles.background, Color.parse("#1b3036"))
                self.assertEqual(back.styles.color, Color.parse("#eef7f8"))
                self.assertNotIn("reverse", str(back.styles.text_style))
                self.assertEqual(
                    renderable_plain(detail.query_one(".settings-access-heading", Static)),
                    "Rubric Access",
                )
                detail_heading = detail.query_one(".settings-access-detail-heading", Static)
                self.assertEqual(detail_heading.styles.color, Color.parse("#D8DEE9"))
                self.assertEqual(detail_heading.styles.margin.top, 1)
                self.assertEqual(back.styles.margin.top, 1)
                guidance = panel.query_one(".settings-access-guidance", Static)
                self.assertEqual(
                    renderable_plain(guidance),
                    "Only enabled tools are shown. Choose which tools the Rubric verifier can use; "
                    "some tools are blocked by policy.",
                )
                self.assertEqual(guidance.styles.background, Color.parse("#122023"))
                self.assertEqual(guidance.styles.border_left, ("solid", Color.parse("#5bb8b1")))
                self.assertEqual(guidance.styles.margin.bottom, 2)
                headers = list(detail.query(".settings-access-header"))
                self.assertEqual(len(headers), 5)
                for header in headers:
                    self.assertEqual(
                        [renderable_plain(item).strip() for item in header.query(Static)],
                        ["", "Access"],
                    )
                    self.assertEqual(header.styles.margin.bottom, 0)
                sections = list(detail.query(".settings-access-section"))
                self.assertEqual(
                    [renderable_plain(item).strip() for item in sections],
                    ["Core Tools (Read-only)", "Core Tools (Actions)", "Additional Tools", "Custom Tools", "MCP · docs [HTTP]"],
                )
                self.assertEqual(sections[0].styles.margin.top, 0)
                self.assertEqual(sections[3].styles.margin.top, 1)
                self.assertEqual(
                    [
                        renderable_plain(item)
                        for item in panel.query(".settings-access-tool-row > .settings-label")
                    ],
                    [
                        "ls",
                        "read_file",
                        "glob",
                        "grep",
                        "write_file",
                        "edit_file",
                        "delete",
                        "eval",
                        "task",
                        "validate_skill",
                        "custom_search",
                        "search",
                    ],
                )
                for read_tool in READ_ONLY_BUILTIN_TOOLS:
                    editable = panel.query_one(f"#settings-toggle-rubric_access-{read_tool}", Button)
                    self.assertEqual(str(editable.label), "yes")
                    self.assertFalse(editable.disabled)
                for blocked_tool in ("write_file", "edit_file", "delete", "eval", "task"):
                    fixed = panel.query_one(
                        f"#settings-access-fixed-rubric-{blocked_tool}", Static
                    )
                    self.assertEqual(renderable_plain(fixed), "blocked")
                    self.assertEqual(fixed.styles.color, Color.parse("#7A858C"))
                    self.assertEqual(fixed.styles.background.a, 0)
                    self.assertEqual(len(panel.query(f"#settings-toggle-rubric_access-{blocked_tool}")), 0)
                self.assertEqual(len(panel.query("#settings-toggle-rubric_access-disabled_custom")), 0)
                self.assertEqual(len(panel.query("#settings-toggle-rubric_access-execute")), 0)
                self.assertEqual(len(panel.query("#settings-toggle-mcp_tool_rubric-off-hidden")), 0)
                self.assertEqual(
                    str(panel.query_one("#settings-toggle-mcp_tool_rubric-docs-search", Button).label),
                    "yes",
                )
                panel.query_one("#settings-toggle-rubric_access-custom_search", Button).press()
                await wait_until(lambda: tool_rubric_access(load_settings(workspace), "custom_search"))
                await pilot.pause()
                self.assertEqual(
                    str(panel.query_one("#settings-access-policy-rubric", Button).label),
                    panel._access_policy_label("rubric"),
                )
                self.assertTrue(
                    str(panel.query_one("#settings-access-policy-rubric", Button).label).endswith(
                        "7 allowed      >"
                    )
                )

                panel.query_one("#settings-access-back", Button).press()
                await wait_until(lambda: switcher.current == "settings-access-landing")
                await pilot.pause()
                self.assertIsNone(app.screen.focused)

                panel.query_one("#settings-access-policy-rubric", Button).press()
                await wait_until(lambda: switcher.current == "settings-access-detail")
                await pilot.pause()
                self.assertIsNone(app.screen.focused)
                self.assertFalse(panel.query_one("#settings-access-back", Button).has_focus)
                await pilot.press("escape")
                await wait_until(lambda: switcher.current == "settings-access-landing")
                await pilot.pause()
                self.assertEqual(len(app.query(SettingsPanel)), 1)
                self.assertIsNone(app.screen.focused)

    async def test_settings_access_plan_shows_editable_reads_and_static_blocked_actions(self) -> None:
        """Plan Access should keep one aligned list of editable reads and blocked actions."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_enabled(load_settings(workspace), "execute", True)
            configured = set_tool_plan_access(configured, "read_file", False)
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})

            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause()
                app._handle_settings_command("access")
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-access-policy-plan")) == 1)
                panel.query_one("#settings-access-policy-plan", Button).press()
                await wait_until(lambda: len(panel.query("#settings-access-back")) == 1)
                await pilot.pause()
                detail = panel.query_one("#settings-access-detail")

                self.assertEqual(
                    renderable_plain(detail.query_one(".settings-access-heading", Static)),
                    "Plan Access",
                )
                self.assertEqual(len(detail.query(".settings-access-guidance")), 1)
                self.assertEqual(
                    renderable_plain(detail.query_one(".settings-access-guidance", Static)),
                    "Only enabled tools are shown. Read-only access can be changed; action tools "
                    "are blocked in Plan mode.",
                )
                self.assertEqual(len(detail.query(".settings-access-header")), 3)
                self.assertEqual(len(detail.query(".settings-empty")), 0)
                rows = list(detail.query(".settings-access-tool-row"))
                detail_labels = [
                    renderable_plain(item)
                    for item in detail.query(".settings-label")
                ]
                self.assertEqual(
                    detail_labels,
                    [
                        "ls",
                        "read_file",
                        "glob",
                        "grep",
                        "write_file",
                        "edit_file",
                        "delete",
                        "execute",
                        "eval",
                        "task",
                        "validate_skill",
                    ],
                )
                self.assertTrue(all(right.region.y >= left.region.bottom for left, right in zip(rows, rows[1:])))
                self.assertTrue(all(row.query_one(".settings-label").region.width == 44 for row in rows))
                for read_tool in READ_ONLY_BUILTIN_TOOLS:
                    editable = detail.query_one(f"#settings-toggle-plan_access-{read_tool}", Button)
                    self.assertEqual(str(editable.label), "no" if read_tool == "read_file" else "yes")
                    self.assertFalse(editable.disabled)
                first_editable = detail.query_one("#settings-toggle-plan_access-ls", Button)
                for blocked_tool in ("write_file", "edit_file", "delete", "execute", "eval", "task"):
                    fixed = detail.query_one(f"#settings-access-fixed-plan-{blocked_tool}", Static)
                    self.assertEqual(renderable_plain(fixed), "blocked")
                    self.assertEqual(fixed.region.x, first_editable.region.x)
                    self.assertEqual(len(detail.query(f"#settings-toggle-plan_access-{blocked_tool}")), 0)

                detail.query_one("#settings-toggle-plan_access-read_file", Button).press()
                await wait_until(lambda: tool_plan_access(load_settings(workspace), "read_file"))

    async def test_settings_access_hides_globally_disabled_read_tool(self) -> None:
        """A disabled safe read should disappear from every policy detail page."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = load_settings(workspace)
            configured["hitl"]["tools"]["grep"]["enabled"] = False
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})

            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause()
                app._handle_settings_command("access")
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-access-policy-plan")) == 1)

                for policy in ("plan", "ptc", "rubric"):
                    panel.query_one(f"#settings-access-policy-{policy}", Button).press()
                    await wait_until(
                        lambda: panel.query_one("#settings-access-switcher", ContentSwitcher).current
                        == "settings-access-detail"
                    )
                    kind = {"plan": "plan_access", "ptc": "ptc", "rubric": "rubric_access"}[policy]
                    self.assertEqual(len(panel.query(f"#settings-toggle-{kind}-grep")), 0)
                    labels = [
                        renderable_plain(item)
                        for item in panel.query(".settings-access-tool-row > .settings-label")
                    ]
                    self.assertNotIn("grep", labels)
                    panel.query_one("#settings-access-back", Button).press()
                    await wait_until(
                        lambda: panel.query_one("#settings-access-switcher", ContentSwitcher).current
                        == "settings-access-landing"
                    )

    async def test_settings_access_rubric_keeps_reads_and_execute_editable(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_rubric_access(load_settings(workspace), "read_file", False)
            configured = set_tool_enabled(configured, "execute", True)
            configured = set_tool_rubric_access(configured, "execute", True)
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})

            async with app.run_test(size=(100, 35)) as pilot:
                await pilot.pause()
                app._handle_settings_command("access")
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-access-policy-rubric")) == 1)
                panel.query_one("#settings-access-policy-rubric", Button).press()
                await wait_until(
                    lambda: panel.query_one("#settings-access-switcher", ContentSwitcher).current
                    == "settings-access-detail"
                )
                await pilot.pause()

                read_file = panel.query_one("#settings-toggle-rubric_access-read_file", Button)
                execute = panel.query_one("#settings-toggle-rubric_access-execute", Button)
                self.assertEqual(str(read_file.label), "no")
                self.assertFalse(read_file.disabled)
                self.assertEqual(str(execute.label), "yes")
                self.assertFalse(execute.disabled)
                for blocked_tool in ("write_file", "edit_file", "delete", "eval", "task"):
                    self.assertEqual(
                        renderable_plain(
                            panel.query_one(f"#settings-access-fixed-rubric-{blocked_tool}", Static)
                        ),
                        "blocked",
                    )

                read_file.press()
                await wait_until(lambda: tool_rubric_access(load_settings(workspace), "read_file"))

    async def test_settings_panel_groups_mcp_server_and_tool_policies(self) -> None:
        """MCP settings should render one transparent policy group per server."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            state = SimpleNamespace(
                name="microsoft-learn-tools",
                transport="http",
                transient=False,
                usable=True,
                tools=[object(), object(), object()],
                tool_metadata=[
                    {"original_name": "microsoft_code_sample_search"},
                    {"original_name": "query_docs_filesystem_docs_by_langchain_with_extra_context"},
                    {"original_name": "microsoft_docs_fetch"},
                ],
            )
            second_state = SimpleNamespace(
                name="langchain-resources",
                transport="http",
                transient=False,
                usable=True,
                tools=[object()],
                tool_metadata=[{"original_name": "search_docs_by_langchain"}],
            )
            manager = SimpleNamespace(
                servers={state.name: state, second_state.name: second_state},
                show_status=False,
                shutdown=AsyncMock(),
            )

            async with app.run_test(size=(130, 45)) as pilot:
                await pilot.pause()
                install_mcp_fixture(app, manager)
                app.core_session.mode.setdefault("resources", {})["tools"] = [
                    {
                        "name": "custom_tool_name_that_is_far_too_long_for_the_settings_column",
                        "path": "/.mira/tools/long_name.py",
                        "source": "project",
                        "replaces": "",
                    }
                ]
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query(".settings-mcp-server-group")) == 2)

                panel.query_one("#settings-tab-custom", Button).press()
                await pilot.pause()
                custom_tool_label = panel.query_one(
                    ".settings-custom-tool-row > .settings-label",
                    Static,
                )
                custom_tool_header = panel.query_one(
                    ".settings-custom-tool-header",
                    SettingsHeaderRow,
                )
                custom_tool_row = panel.query_one(".settings-custom-tool-row", Horizontal)
                self.assertEqual(custom_tool_label.styles.text_wrap, "nowrap")
                self.assertEqual(custom_tool_label.styles.text_overflow, "ellipsis")
                self.assertEqual(custom_tool_label.region.width, 42)
                self.assertIn("…", custom_tool_label.render_line(0).text)
                self.assertEqual(custom_tool_label.region.right + 2, custom_tool_row.query_one(Button).region.x)
                self.assertEqual(
                    custom_tool_row.query_one(Button).region.x,
                    custom_tool_header.query_one(".settings-column-label.enabled", Static).region.x,
                )

                panel.query_one("#settings-tab-mcp", Button).press()
                await pilot.pause()

                groups = list(panel.query(".settings-mcp-server-group"))
                group = groups[0]
                second_title = groups[1].query_one(".settings-mcp-server-title", Static)
                title = group.query_one(".settings-mcp-server-title", Static)
                guidance = panel.query_one("#settings-mcp-guidance", Static)
                tabs = panel.query_one("#settings-tabs", Horizontal)
                server_header = group.query_one(".settings-mcp-server-header", SettingsHeaderRow)
                server_row = group.query_one(".settings-mcp-server-policy-row", Horizontal)
                tool_header = group.query_one(".settings-mcp-tool-header", SettingsHeaderRow)
                tool_rows = list(group.query(".settings-mcp-tool-row"))

                self.assertEqual(renderable_plain(title).strip(), "microsoft-learn-tools [HTTP]")
                self.assertEqual(
                    renderable_plain(guidance),
                    "MCP access changes apply immediately; config or environment edits require Reload Runtime.",
                )
                self.assertEqual(guidance.styles.background, Color.parse("#122023"))
                self.assertEqual(guidance.styles.border_left, ("solid", Color.parse("#5bb8b1")))
                self.assertEqual(guidance.styles.color, Color.parse("#b8c1c7"))
                self.assertEqual(guidance.region.y, tabs.region.bottom + 1)
                self.assertEqual(title.region.y, guidance.region.bottom + 2)
                rendered_title = title.render()
                self.assertEqual(
                    getattr(rendered_title, "plain", str(rendered_title)).strip(),
                    "microsoft-learn-tools [HTTP]",
                )
                self.assertEqual(title.styles.color, Color.parse("#6CB6FF"))
                self.assertIn("bold", str(title.styles.text_style))
                self.assertEqual(group.styles.background.a, 0)
                self.assertEqual(len(panel.query(".settings-section.mcp")), 0)
                self.assertEqual(len(group.query(".settings-mcp-divider")), 0)
                self.assertEqual(
                    [renderable_plain(label).strip() for label in server_header.query(Static)],
                    ["", "enable", "always allow"],
                )
                self.assertEqual(
                    [renderable_plain(label).strip() for label in tool_header.query(Static)],
                    ["Tool", "enable", "always allow"],
                )
                self.assertEqual(renderable_plain(server_row.query_one(".settings-label", Static)), "Server")
                self.assertEqual(
                    [renderable_plain(row.query_one(".settings-label", Static)) for row in tool_rows],
                    [
                        "microsoft_code_sample_search",
                        "query_docs_filesystem_docs_by_langchain_with_extra_context",
                        "microsoft_docs_fetch",
                    ],
                )
                exact_width_mcp_tool_label = tool_rows[0].query_one(".settings-label", Static)
                self.assertIn(
                    "microsoft_code_sample_search",
                    exact_width_mcp_tool_label.render_line(0).text,
                )
                self.assertNotIn("…", exact_width_mcp_tool_label.render_line(0).text)
                long_mcp_tool_label = tool_rows[1].query_one(".settings-label", Static)
                self.assertEqual(long_mcp_tool_label.styles.text_wrap, "nowrap")
                self.assertEqual(long_mcp_tool_label.styles.text_overflow, "ellipsis")
                self.assertEqual(long_mcp_tool_label.region.width, 42)
                self.assertIn("…", long_mcp_tool_label.render_line(0).text)

                server_buttons = list(server_row.query(Button))
                tool_buttons = list(tool_rows[0].query(Button))
                self.assertEqual(
                    [button.region.x for button in server_buttons],
                    [
                        server_header.query_one(".settings-column-label.enabled", Static).region.x,
                        server_header.query_one(".settings-column-label.always", Static).region.x,
                    ],
                )
                self.assertEqual(
                    [button.region.x for button in tool_buttons],
                    [
                        tool_header.query_one(".settings-column-label.enabled", Static).region.x,
                        tool_header.query_one(".settings-column-label.always", Static).region.x,
                    ],
                )
                self.assertEqual(
                    server_row.query_one(".settings-label", Static).region.right + 2,
                    server_buttons[0].region.x,
                )
                self.assertEqual(
                    long_mcp_tool_label.region.right + 2,
                    list(tool_rows[1].query(Button))[0].region.x,
                )
                self.assertEqual(server_header.region.y, title.region.bottom)
                self.assertEqual(server_row.region.y, server_header.region.bottom)
                self.assertEqual(second_title.region.y, tool_rows[-1].region.bottom + 1)
                self.assertEqual(panel.query_one("#settings-window").region.width, 110)

    async def test_settings_mcp_changes_report_that_reload_is_not_required(self) -> None:
        """Settings should distinguish live MCP controls from config-file reloads."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            state = SimpleNamespace(
                name="docs",
                transport="http",
                transient=False,
                usable=True,
                tools=[],
                tool_metadata=[],
            )

            async def set_enabled(server: str, enabled: bool) -> bool:
                updated = set_mcp_server_enabled(load_settings(workspace), server, enabled)
                return save_settings(workspace, updated)

            async def set_always_allow(server: str, enabled: bool) -> bool:
                updated = set_mcp_server_always_allow(load_settings(workspace), server, enabled)
                return save_settings(workspace, updated)

            manager = SimpleNamespace(
                workspace=workspace,
                servers={state.name: state},
                set_server_enabled=AsyncMock(side_effect=set_enabled),
                set_server_always_allow=AsyncMock(side_effect=set_always_allow),
                shutdown=AsyncMock(),
            )
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(110, 36)) as pilot:
                await pilot.pause()
                app._run_reload_runtime_command = AsyncMock(return_value=True)  # type: ignore[method-assign]
                install_mcp_fixture(app, manager)
                app._handle_settings_command(initial_tab="mcp")
                await wait_until(lambda: len(app.query(SettingsPanel)) == 1)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query(".settings-mcp-server-policy-row")) == 1)
                server_row = panel.query_one(".settings-mcp-server-policy-row", Horizontal)
                enabled_button, approval_button = list(server_row.query(Button))

                approval_button.press()
                await wait_until(
                    lambda: renderable_plain(panel.query_one("#settings-status", Static))
                    == "MCP approval updated; no reload required"
                )
                enabled_button.press()
                await wait_until(
                    lambda: renderable_plain(panel.query_one("#settings-status", Static))
                    == "MCP server updated; agents rebuilt; no reload required"
                )

            manager.set_server_always_allow.assert_awaited_once_with("docs", True)
            manager.set_server_enabled.assert_awaited_once_with("docs", False)
            app._run_reload_runtime_command.assert_not_awaited()

    async def test_settings_panel_dims_saved_mcp_policies_when_tool_is_unavailable(self) -> None:
        """Unavailable MCP tools should show saved values instead of N/A placeholders."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = load_settings(workspace)
            configured["mcp"] = {
                "servers": {
                    "docs": {
                        "enabled": True,
                        "tools": {
                            "search": {
                                "enabled": True,
                                "always_allow": True,
                                "plan_access": True,
                                "ptc": True,
                            }
                        },
                    }
                }
            }
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})
            state = SimpleNamespace(
                name="docs",
                transport="http",
                transient=False,
                usable=False,
                tools=[object()],
                tool_metadata=[{"original_name": "search"}],
            )
            manager = SimpleNamespace(servers={"docs": state}, shutdown=AsyncMock())

            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                install_mcp_fixture(app, manager)
                app._handle_settings_command("mcp")
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-tab-access")) == 1)
                panel.query_one("#settings-tab-access", Button).press()
                await pilot.pause()
                panel.query_one("#settings-access-policy-ptc", Button).press()
                await wait_until(lambda: len(panel.query("#settings-toggle-mcp_tool_ptc-docs-search")) == 1)
                buttons = {button.id: button for button in panel.query(Button)}

                for kind in ("mcp_tool_ptc",):
                    button = buttons[f"settings-toggle-{kind}-docs-search"]
                    self.assertEqual(str(button.label), "yes")
                    self.assertTrue(button.disabled)

    async def test_settings_panel_can_disable_inbuilt_tools(self) -> None:
        """Disabled inbuilt policies should retain their saved values while dimmed."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_tool_ptc(load_settings(workspace), "edit_file", True)
            configured["hitl"]["tools"]["edit_file"]["always_allow"] = True
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})
            calls = []

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: "settings-toggle-enabled-edit_file" in {button.id for button in panel.query(Button)})

                panel.query_one("#settings-toggle-enabled-edit_file", Button).press()
                await pilot.pause()

                loaded = load_settings(workspace)
                buttons = {button.id: button for button in panel.query(Button)}
                self.assertFalse(tool_enabled(loaded, "edit_file"))
                self.assertEqual(str(buttons["settings-toggle-enabled-edit_file"].label), "no")
                self.assertEqual(str(buttons["settings-toggle-always_allow-edit_file"].label), "yes")
                self.assertTrue(buttons["settings-toggle-always_allow-edit_file"].disabled)
                self.assertTrue(tool_ptc(loaded, "edit_file"))
                panel.query_one("#settings-tab-access", Button).press()
                panel.query_one("#settings-access-policy-ptc", Button).press()
                await pilot.pause()
                self.assertEqual(len(panel.query("#settings-toggle-ptc-edit_file")), 0)
                self.assertEqual(len(calls), 1)

    async def test_settings_panel_ptc_is_independent_and_eval_gates_controls(self) -> None:
        """Eval availability should gate PTC without changing saved PTC preferences."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = set_dynamic_subagents(load_settings(workspace), True)
            configured = set_tool_ptc(configured, "grep", False)
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})

            async def rebuild() -> None:
                return None

            async with app.run_test(size=(110, 35)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-tab-access")) == 1)
                panel.query_one("#settings-tab-access", Button).press()
                await pilot.pause()
                panel.query_one("#settings-access-policy-ptc", Button).press()
                await wait_until(lambda: len(panel.query("#settings-toggle-ptc-write_file")) == 1)

                for read_tool in READ_ONLY_BUILTIN_TOOLS:
                    editable = panel.query_one(f"#settings-toggle-ptc-{read_tool}", Button)
                    self.assertEqual(str(editable.label), "no" if read_tool == "grep" else "yes")
                    self.assertFalse(editable.disabled)
                for gateway in ("eval", "task"):
                    inapplicable = panel.query_one(f"#settings-access-fixed-ptc-{gateway}", Static)
                    self.assertEqual(renderable_plain(inapplicable), "-")
                    self.assertEqual(len(panel.query(f"#settings-toggle-ptc-{gateway}")), 0)
                self.assertEqual(
                    renderable_plain(panel.query_one(".settings-access-guidance", Static)),
                    "Only enabled tools are shown. Choose which tools can be called "
                    "programmatically through eval.",
                )

                panel.query_one("#settings-toggle-ptc-write_file", Button).press()
                await wait_until(lambda: tool_ptc(load_settings(workspace), "write_file"))
                self.assertFalse(tool_always_allow(load_settings(workspace), "write_file"))

                panel.query_one("#settings-toggle-enabled-eval", Button).press()
                await wait_until(lambda: not tool_enabled(load_settings(workspace), "eval"))
                buttons = {button.id: button for button in panel.query(Button)}
                loaded = load_settings(workspace)
                self.assertTrue(tool_ptc(loaded, "write_file"))
                self.assertFalse(dynamic_subagents_enabled(loaded))
                self.assertEqual(str(buttons["settings-toggle-ptc-write_file"].label), "yes")
                self.assertTrue(buttons["settings-toggle-ptc-write_file"].disabled)
                self.assertTrue(buttons["settings-toggle-system-dynamic_subagents"].disabled)
                self.assertTrue(buttons["settings-toggle-response_schema-response_schema"].disabled)

                panel.query_one("#settings-toggle-enabled-eval", Button).press()
                await wait_until(lambda: tool_enabled(load_settings(workspace), "eval"))
                buttons = {button.id: button for button in panel.query(Button)}
                self.assertFalse(dynamic_subagents_enabled(load_settings(workspace)))
                self.assertFalse(buttons["settings-toggle-ptc-write_file"].disabled)
                self.assertFalse(buttons["settings-toggle-system-dynamic_subagents"].disabled)
                self.assertTrue(buttons["settings-toggle-response_schema-response_schema"].disabled)

    async def test_settings_panel_toggles_dynamic_subagents(self) -> None:
        """Dynamic subagents should save as a system setting and rebuild agents."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            calls = []

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: "settings-toggle-system-dynamic_subagents" in {button.id for button in panel.query(Button)})

                panel.query_one("#settings-toggle-system-dynamic_subagents", Button).press()
                await wait_until(lambda: dynamic_subagents_enabled(load_settings(workspace)))

                buttons = {button.id: button for button in panel.query(Button)}
                self.assertEqual(str(buttons["settings-toggle-system-dynamic_subagents"].label), "yes")
                self.assertFalse(buttons["settings-toggle-response_schema-response_schema"].disabled)
                self.assertEqual(len(calls), 1)

    async def test_settings_panel_toggles_planning_todos(self) -> None:
        """Planning todos should save and rebuild both agents through normal settings flow."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            calls = []

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                button_id = "settings-toggle-todos-planning_todos"
                await wait_until(lambda: button_id in {button.id for button in panel.query(Button)})

                panel.query_one(f"#{button_id}", Button).press()
                await wait_until(lambda: planning_todos_enabled(load_settings(workspace)))

                self.assertEqual(str(panel.query_one(f"#{button_id}", Button).label), "yes")
                panel.query_one(f"#{button_id}", Button).press()
                await wait_until(lambda: not planning_todos_enabled(load_settings(workspace)))

                self.assertEqual(str(panel.query_one(f"#{button_id}", Button).label), "no")
                self.assertEqual(len(calls), 2)

    async def test_settings_panel_toggles_dynamic_response_schemas(self) -> None:
        """Dynamic response schemas should save independently and rebuild agents."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            settings = set_dynamic_subagents(load_settings(workspace), True)
            save_settings(workspace, settings)
            app = make_app(workspace=workspace, config={"settings": settings})
            calls = []

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                button_id = "settings-toggle-response_schema-response_schema"
                await wait_until(lambda: button_id in {button.id for button in panel.query(Button)})

                panel.query_one(f"#{button_id}", Button).press()
                await wait_until(lambda: not dynamic_subagent_response_schema_enabled(load_settings(workspace)))

                buttons = {button.id: button for button in panel.query(Button)}
                self.assertEqual(str(buttons[button_id].label), "no")
                self.assertEqual(len(calls), 1)

    async def test_settings_panel_execute_env_selection_reveals_fields_and_preserves_scroll(self) -> None:
        """Changing execute env mode should reveal its rows without resetting scroll or focus."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 18)) as pilot:
                await pilot.pause()
                app.core_session.mode.setdefault("resources", {})["tools"] = [
                    {
                        "name": "project_status",
                        "path": "/.mira/tools/status.py",
                        "source": "project",
                        "replaces": "",
                    }
                ]
                async def rebuild() -> None:
                    return None

                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-execute-env-mode")) > 0)
                body = panel.query_one("#settings-body", VerticalScroll)
                original_panel = panel
                original_body = body
                body.set_scroll(None, 5)
                await pilot.pause()
                before = body.scroll_y

                execute_env_select = panel.query_one("#settings-execute-env-mode", Select)
                execute_env_select.focus(scroll_visible=False)
                switcher = panel.query_one("#settings-execute-env-switcher", ContentSwitcher)
                allow_row = panel.query_one("#settings-execute-env-allow-row", Horizontal)
                self.assertEqual(
                    renderable_plain(allow_row.query_one(".settings-label", Static)),
                    "Additional env var names",
                )
                execute_env_select.action_show_overlay()
                await wait_until(lambda: execute_env_select.expanded)
                overlay = execute_env_select.query_one("SelectOverlay")
                overlay.highlighted = 1
                overlay.action_select()
                for index, mode in enumerate(
                    ("conda_name", "conda_prefix", "venv", "system", "conda_name")
                ):
                    if index:
                        execute_env_select.value = mode
                    await wait_until(
                        lambda mode=mode: execute_env_settings(load_settings(workspace))["mode"] == mode
                    )
                    await wait_until(
                        lambda mode=mode: switcher.current == f"settings-execute-env-page-{mode}"
                    )
                    for candidate in EXECUTE_ENV_MODES:
                        page = panel.query_one(f"#settings-execute-env-page-{candidate}")
                        self.assertEqual(page.display, candidate == mode)
                    await wait_until(
                        lambda: allow_row.virtual_region.y >= body.scroll_y
                        and allow_row.virtual_region.bottom
                        <= body.scroll_y + body.container_size.height
                    )
                    self.assertGreater(body.scroll_y, 0)
                await pilot.pause()

                panel = app.query_one(SettingsPanel)
                body = panel.query_one("#settings-body", VerticalScroll)
                self.assertIs(panel, original_panel)
                self.assertIs(body, original_body)
                self.assertGreater(before, 0)
                self.assertGreater(body.scroll_y, 0)
                self.assertTrue(panel.query_one("#settings-execute-env-name-row").display)
                self.assertEqual(switcher.current, "settings-execute-env-page-conda_name")
                self.assertEqual(panel.query_one("#settings-execute-env-mode", Select).value, "conda_name")
                self.assertTrue(panel.query_one("#settings-execute-env-mode", Select).has_focus)

    async def test_settings_panel_saves_execute_env_fields_without_placeholders(self) -> None:
        """Execute env fields should save explicit values and leave examples inert."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            calls = []

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-execute-env-mode")) > 0)
                await wait_until(lambda: panel._model_controls_ready)

                panel.query_one("#settings-execute-env-mode", Select).value = "conda_name"
                await wait_until(
                    lambda: execute_env_settings(load_settings(workspace))["mode"] == "conda_name"
                )
                name_input = panel.query_one("#settings-execute-env-name", Input)
                self.assertEqual(name_input.value, "")
                self.assertEqual(name_input.placeholder, "<my_project_env>")
                name_input.value = "orbit_wars"
                await panel.submit_execute_env_input(Input.Submitted(name_input, "orbit_wars"))
                await wait_until(lambda: execute_env_settings(load_settings(workspace))["name"] == "orbit_wars")

                panel.query_one("#settings-execute-env-mode", Select).value = "conda_prefix"
                await wait_until(
                    lambda: execute_env_settings(load_settings(workspace))["mode"] == "conda_prefix"
                )
                prefix_input = panel.query_one("#settings-execute-env-prefix", Input)
                self.assertEqual(prefix_input.value, "")
                self.assertEqual(prefix_input.placeholder, r"<C:\Users\me\.conda\envs\my_project_env>")
                prefix_input.value = r"  C:\envs\project  "
                await panel.submit_execute_env_input(
                    Input.Submitted(prefix_input, r"  C:\envs\project  ")
                )
                await wait_until(
                    lambda: execute_env_settings(load_settings(workspace))["prefix"] == r"C:\envs\project"
                )
                self.assertEqual(prefix_input.value, r"C:\envs\project")

                panel.query_one("#settings-execute-env-mode", Select).value = "venv"
                await wait_until(lambda: execute_env_settings(load_settings(workspace))["mode"] == "venv")
                path_input = panel.query_one("#settings-execute-env-path", Input)
                self.assertEqual(path_input.value, "")
                self.assertEqual(path_input.placeholder, r"<.venv or .venv\Scripts\python.exe>")
                path_input.value = "  .venv  "
                await panel.submit_execute_env_input(Input.Submitted(path_input, "  .venv  "))
                await wait_until(lambda: execute_env_settings(load_settings(workspace))["path"] == ".venv")
                self.assertEqual(path_input.value, ".venv")

                panel = app.query_one(SettingsPanel)
                allow_input = panel.query_one("#settings-execute-env-allow", Input)
                allow_input.value = "CUDA_HOME, HF_HOME, TOKEN=value"
                await panel.submit_execute_env_input(Input.Submitted(allow_input, "CUDA_HOME, HF_HOME, TOKEN=value"))
                await wait_until(lambda: execute_env_settings(load_settings(workspace))["allow"] == ["CUDA_HOME", "HF_HOME"])
                self.assertEqual(allow_input.value, "CUDA_HOME, HF_HOME")

            saved = execute_env_settings(load_settings(workspace))
            self.assertEqual(saved["mode"], "venv")
            self.assertEqual(saved["name"], "orbit_wars")
            self.assertEqual(saved["prefix"], r"C:\envs\project")
            self.assertEqual(saved["path"], ".venv")
            self.assertEqual(saved["allow"], ["CUDA_HOME", "HF_HOME"])
            self.assertNotIn("my_project_env", str(saved))
            self.assertGreaterEqual(len(calls), 6)

    async def test_settings_panel_restores_rejected_execute_env_mode(self) -> None:
        """A rejected mode save should restore the Select and active native page."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: len(panel.query("#settings-execute-env-mode")) > 0)
                await wait_until(lambda: panel._model_controls_ready)

                async def reject_change(settings: dict[str, Any]) -> tuple[bool, str]:
                    return False, "settings not saved"

                panel.apply_change = reject_change
                select = panel.query_one("#settings-execute-env-mode", Select)
                switcher = panel.query_one("#settings-execute-env-switcher", ContentSwitcher)
                select.value = "conda_name"
                await wait_until(
                    lambda: renderable_plain(panel.query_one("#settings-status", Static))
                    == "settings not saved"
                )

                self.assertEqual(select.value, "system")
                self.assertEqual(switcher.current, "settings-execute-env-page-system")
                self.assertEqual(execute_env_settings(panel.settings)["mode"], "system")
                self.assertEqual(execute_env_settings(load_settings(workspace))["mode"], "system")

    async def test_settings_panel_confirm_cancel_keeps_execute_disabled(self) -> None:
        """Cancelling the execute warning should leave settings unchanged."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            prompts: list[str] = []

            async def reject_execute(title: str, message: str, choices: list[tuple[str, str]]) -> str:
                prompts.append(message)
                return "n"

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._prompt_choice = reject_execute
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: "settings-toggle-enabled-execute" in {button.id for button in panel.query(Button)})

                panel.query_one("#settings-toggle-enabled-execute", Button).press()
                await pilot.pause()

                self.assertTrue(prompts)
                self.assertIn("LocalShellBackend", prompts[0])
                self.assertIn("small OS shell environment allowlist", prompts[0])
                self.assertIn("not your full environment or API keys", prompts[0])
                self.assertFalse(tool_enabled(load_settings(workspace), "execute"))
                self.assertEqual(str(panel.query_one("#settings-toggle-enabled-execute", Button).label), "no")
                self.assertEqual(
                    renderable_plain(panel.query_one("#settings-status", Static)),
                    "execute remains disabled",
                )

    async def test_settings_panel_confirm_enable_execute_rebuilds_agents(self) -> None:
        """Accepting the execute warning should save settings and rebuild agents."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            app = make_app(workspace=workspace, config={"settings": load_settings(workspace)})
            calls = []

            async def accept_execute(title: str, message: str, choices: list[tuple[str, str]]) -> str:
                return "y"

            async def rebuild() -> None:
                calls.append(dict(app.application.config or {}))

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._prompt_choice = accept_execute
                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: "settings-toggle-enabled-execute" in {button.id for button in panel.query(Button)})

                panel.query_one("#settings-toggle-enabled-execute", Button).press()
                await pilot.pause()

                buttons = {button.id: button for button in panel.query(Button)}
                self.assertTrue(tool_enabled(load_settings(workspace), "execute"))
                self.assertEqual(str(buttons["settings-toggle-enabled-execute"].label), "yes")
                self.assertFalse(buttons["settings-toggle-always_allow-execute"].disabled)
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    renderable_plain(panel.query_one("#settings-status", Static)),
                    "settings saved; agents rebuilt; no reload required",
                )

    async def test_settings_panel_can_disable_custom_tools(self) -> None:
        """Disabled custom tools should retain all saved policy values while dimmed."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            configured = load_settings(workspace)
            configured["hitl"]["tools"]["project_status"] = {
                "enabled": True,
                "always_allow": True,
                "plan_access": True,
                "ptc": True,
            }
            self.assertTrue(save_settings(workspace, configured))
            app = make_app(workspace=workspace, config={"settings": configured})

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app.core_session.mode.setdefault("resources", {})["tools"] = [
                    {
                        "name": "project_status",
                        "path": "/.mira/tools/status.py",
                        "source": "project",
                        "replaces": "",
                    }
                ]
                calls = []

                async def rebuild() -> None:
                    calls.append(dict(app.application.config or {}))

                mock_runtime_reconstruction(self, app.application, rebuild)
                app._handle_settings_command()
                await wait_until(lambda: len(app.query(SettingsPanel)) > 0)
                panel = app.query_one(SettingsPanel)
                await wait_until(lambda: "settings-toggle-enabled-project_status" in {button.id for button in panel.query(Button)})

                panel.query_one("#settings-toggle-enabled-project_status", Button).press()
                await pilot.pause()

                loaded = load_settings(workspace)
                buttons = {button.id: button for button in panel.query(Button)}
                self.assertFalse(tool_enabled(loaded, "project_status"))
                self.assertEqual(str(buttons["settings-toggle-always_allow-project_status"].label), "yes")
                self.assertTrue(buttons["settings-toggle-always_allow-project_status"].disabled)
                self.assertTrue(tool_plan_access(loaded, "project_status"))
                self.assertTrue(tool_ptc(loaded, "project_status"))
                panel.query_one("#settings-tab-access", Button).press()
                await pilot.pause()
                panel.query_one("#settings-access-policy-plan", Button).press()
                await pilot.pause()
                self.assertEqual(len(panel.query("#settings-toggle-plan_access-project_status")), 0)
                self.assertEqual(len(calls), 1)

    def test_action_preview_shows_key_value_rows(self) -> None:
        """Approval previews should show scan-friendly rows with truncated values."""
        text = action_preview(
            {
                "name": "edit_file",
                "args": {
                    "file_path": "/.mira/memories/AGENTS.md",
                    "old_string": "old " * 100,
                    "new_string": "new " * 100,
                    "replace_all": False,
                },
            }
        )

        self.assertIn("target", text)
        self.assertIn("/.mira/memories/AGENTS.md", text)
        self.assertIn("old_string", text)
        self.assertIn("new_string", text)
        self.assertIn("replace_all", text)
        self.assertIn("truncated", text)
        self.assertIn("Press e to inspect or edit full args", text)
        self.assertLess(len(text), 700)

    async def test_long_approval_text_keeps_buttons_above_prompt_box(self) -> None:
        """Large approval bodies should not push the action buttons offscreen."""
        app = make_app()
        interrupt = {
            "action_requests": [
                {
                    "name": "edit_file",
                    "args": {
                        "file_path": "ui/dialogs.py",
                        "old_string": "x" * 1200,
                        "new_string": "y" * 1200,
                    },
                }
            ]
        }

        async with app.run_test(size=(80, 22)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(app.ask_approvals([interrupt]))
            await pilot.pause()

            panel = app.query_one(PromptPanel)
            body = app.query_one("#prompt-panel-body")
            message = renderable_plain(app.query_one("#prompt-panel-message", Static))
            prompt_y = app.query_one(PromptBox).region.y
            panel_bottom = panel.region.y + panel.region.height
            self.assertEqual(body.styles.overflow_y, "auto")
            self.assertIn("target", message)
            self.assertIn("ui/dialogs.py", message)
            self.assertIn("truncated", message)
            self.assertIn("Press e to inspect or edit full args", message)
            self.assertLess(len(message), 700)
            for button in panel.query(Button):
                self.assertLess(button.region.y, prompt_y)
                self.assertLessEqual(button.region.y + button.region.height, panel_bottom)

            await pilot.press("r")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), [{"type": "reject_once"}])

    async def test_json_edit_flow_returns_edits_and_rejects_invalid_json(self) -> None:
        """Edited approval args should save valid JSON and reject invalid JSON."""
        app = make_app()
        action = {"name": "write_file", "args": {"file_path": "test.txt", "content": "hello"}}

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.edit_decision(action))
            await pilot.pause()
            editor = app.query_one("#prompt-panel-editor", TextArea)
            await wait_until(lambda: editor.has_focus)
            self.assertTrue(editor.has_focus)
            editor.text = '{"file_path": "test.txt", "content": "bye"}'
            await wait_until(lambda: len(list(app.query_one(PromptPanel).query("#prompt-save"))) > 0)
            buttons = list(app.query_one(PromptPanel).query(Button))
            self.assertEqual(
                [button.label.plain for button in buttons],
                ["Save", "Cancel"],
            )
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            app.query_one("#prompt-save", Button).press()
            decision = await asyncio.wait_for(task, timeout=2)

            self.assertEqual(
                decision,
                {
                    "type": "edit",
                    "edited_action": {
                        "name": "write_file",
                        "args": {"file_path": "test.txt", "content": "bye"},
                    },
                },
            )

            invalid_task = asyncio.create_task(app.edit_decision(action))
            await pilot.pause()
            app.query_one("#prompt-panel-editor", TextArea).text = "{bad json"
            await wait_until(lambda: len(list(app.query_one(PromptPanel).query("#prompt-save"))) > 0)
            buttons = list(app.query_one(PromptPanel).query(Button))
            self.assertEqual(
                [button.label.plain for button in buttons],
                ["Save", "Cancel"],
            )
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            app.query_one("#prompt-save", Button).press()
            self.assertEqual(await asyncio.wait_for(invalid_task, timeout=2), {"type": "reject_once"})

    async def test_json_edit_flow_preserves_text_area_arrow_navigation(self) -> None:
        """Arrow keys should move the cursor while editing approval args."""
        app = make_app()
        action = {"name": "write_file", "args": {"file_path": "test.txt", "content": "hello"}}

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.edit_decision(action))
            editor = app.query_one("#prompt-panel-editor", TextArea)
            await wait_until(lambda: editor.has_focus)
            editor.text = "abc\ndefgh\nijk"
            editor.cursor_location = (1, 3)

            await pilot.press("left")
            self.assertEqual(editor.cursor_location, (1, 2))
            await pilot.press("right")
            self.assertEqual(editor.cursor_location, (1, 3))
            await pilot.press("up")
            self.assertEqual(editor.cursor_location, (0, 3))
            await pilot.press("down")
            self.assertEqual(editor.cursor_location, (1, 3))

            app.query_one("#prompt-cancel", Button).press()
            self.assertIsNone(await asyncio.wait_for(task, timeout=2))

    async def test_tool_arguments_start_collapsed_and_expand_to_pretty_selectable_json(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call(
                "mcp_Duckduckgo_Search",
                {"query": "latest Nvidia stock price"},
                call_id="call-search",
            )
            await pilot.pause()

            bubble = app.query_one(ToolBubble)
            collapsible = bubble.query_one(Collapsible)
            editor = bubble.query_one(ToolArgumentTextArea)
            self.assertTrue(collapsible.collapsed)
            self.assertIn('call: {"query": "latest Nvidia stock price"}', renderable_plain(bubble))
            self.assert_styled_text(bubble, "call: ", "cyan")
            self.assertTrue(editor.read_only)
            self.assertTrue(editor.soft_wrap)
            self.assertFalse(editor.show_line_numbers)
            self.assertFalse(editor.highlight_cursor_line)

            collapsible.collapsed = False
            await pilot.pause()

            self.assertEqual(
                editor.text,
                '{\n  "query": "latest Nvidia stock price"\n}',
            )
            self.assertEqual(editor.size.height, 3)
            self.assertFalse(editor.show_horizontal_scrollbar)

    async def test_long_tool_arguments_cap_height_scroll_copy_and_refit_on_resize(self) -> None:
        app = make_app()
        code = "\n".join(f"const candidate_{index} = {index};" for index in range(40))

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call(
                "eval",
                {
                    "code": code,
                    "options": {"timeout": 30, "mode": "isolated"},
                    "candidates": [
                        {"name": f"candidate-{index}", "score": index}
                        for index in range(20)
                    ],
                },
                call_id="call-eval",
            )
            await pilot.pause()

            bubble = app.query_one(ToolBubble)
            bubble.args_collapsible.collapsed = False
            await pilot.pause()
            editor = bubble.args_editor

            self.assertIn("…", renderable_plain(bubble))
            self.assertNotIn("candidate_39", renderable_plain(bubble))
            self.assertEqual(editor.size.height, TOOL_ARGS_MAX_ROWS)
            self.assertTrue(editor.show_vertical_scrollbar)
            self.assertFalse(editor.show_horizontal_scrollbar)
            self.assertIn("candidate_39", editor.text)

            click = SimpleNamespace(stop=Mock())
            editor.on_click(click)
            await pilot.pause()
            self.assertIs(app.focused, editor)
            click.stop.assert_called_once_with()
            editor.select_all()
            with patch.object(app, "copy_to_clipboard") as copy:
                await pilot.press("ctrl+c")
                await pilot.pause()
            copy.assert_called_once_with(editor.text)

            await pilot.resize_terminal(62, 24)
            await pilot.pause()
            self.assertEqual(editor.size.height, TOOL_ARGS_MAX_ROWS)
            self.assertFalse(editor.show_horizontal_scrollbar)

    async def test_streamed_and_edited_tool_args_update_one_expanded_bubble(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call_delta("eval", '{"code": "const x =', call_id="call-eval")
            await pilot.pause()
            bubble = app.query_one(ToolBubble)
            bubble.args_collapsible.collapsed = False
            await pilot.pause()

            self.assertEqual(bubble.args_editor.text, '{"code": "const x =')
            self.assertIn('draft: {"code": "const x =', renderable_plain(bubble))

            app.tool_call("eval", {"code": "const x = 1;"}, call_id="call-eval")
            app.tool_call_updated("eval", {"code": "const x = 2;"}, call_id="call-eval")
            await pilot.pause()

            self.assertIs(app.query_one(ToolBubble), bubble)
            self.assertFalse(bubble.args_collapsible.collapsed)
            self.assertIn('"code": "const x = 2;"', bubble.args_editor.text)
            self.assertIn("call:", renderable_plain(bubble))
            self.assertNotIn("draft:", renderable_plain(bubble))

    async def test_plan_and_goal_control_calls_use_expandable_tool_bubbles(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            calls = (
                ("prepare_plan", {"objective": "Ship the approved UI"}),
                ("finalize_plan", {"summary": "Implement expandable arguments"}),
                ("prepare_goal", {"objective": "Keep tool calls inspectable"}),
                ("finalize_goal", {"success_criteria": ["Arguments can be copied"]}),
            )
            for index, (name, args) in enumerate(calls):
                app.tool_call(name, args, call_id=f"control-{index}")
            await pilot.pause()

            bubbles = list(app.query(ToolBubble))
            self.assertEqual(len(bubbles), len(calls))
            self.assertTrue(all(bubble.args_collapsible.collapsed for bubble in bubbles))
            for bubble, (name, _args) in zip(bubbles, calls, strict=True):
                self.assertEqual(str(bubble.border_title).replace("\\", ""), f"tool - {name}")

    async def test_tool_result_attaches_to_existing_tool_call(self) -> None:
        """Tool results should update the existing tool block instead of adding a new panel."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.tool_call("eval", {"code": "1 + 1"}, call_id="call-1")
            app.tool_result("eval", "<result>2</result>", call_id="call-1")
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            self.assertEqual(len(blocks), 2)
            text = renderable_plain(blocks[-1])
            self.assertIn("call:", text)
            self.assertIn("output:", text)

    async def test_completed_tool_result_updates_in_place_without_splitting_assistant(self) -> None:
        """An asynchronous completion should not close or move active assistant output."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call("read_file", {"path": "README.md"}, call_id="call-read")
            app.text_delta("The answer")
            await pilot.pause()
            chat = app.query_one(ChatLog)
            assistant = [block for block in chat.children if "assistant" in block.classes][-1]
            # Isolate the tool update from the intentional busy-indicator rearm.
            app.busy = False

            with patch.object(chat, "_scroll_to_end") as scroll:
                app.completed_tool_result("read_file", "contents", call_id="call-read")
                self.assertFalse(scroll.called)
            await pilot.pause()

            self.assertIs([block for block in chat.children if "assistant" in block.classes][-1], assistant)
            self.assertEqual(len([block for block in chat.children if "assistant" in block.classes]), 1)
            tool = [block for block in chat.children if "tool-call" in block.classes][-1]
            self.assertIn("contents", renderable_plain(tool))

            app.text_delta(" continues.")
            await pilot.pause()
            self.assertEqual(len([block for block in chat.children if "assistant" in block.classes]), 1)
            self.assertIn("The answer continues.", renderable_plain(assistant))

    async def test_completed_tool_result_does_not_split_reasoning(self) -> None:
        """An asynchronous completion should leave the active reasoning block open."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call("read_file", {"path": "README.md"}, call_id="call-read")
            app.reasoning_delta("First thought")
            await pilot.pause()
            chat = app.query_one(ChatLog)
            reasoning = [block for block in chat.children if "reasoning" in block.classes][-1]

            app.completed_tool_result("read_file", "contents", call_id="call-read")
            app.reasoning_delta(" and second thought")
            await pilot.pause()

            reasoning_blocks = [block for block in chat.children if "reasoning" in block.classes]
            self.assertEqual(reasoning_blocks, [reasoning])
            self.assertIn("First thought and second thought", renderable_plain(reasoning))

    async def test_tool_call_delta_updates_in_place_when_final_call_arrives(self) -> None:
        """Draft tool-call args should finalize in the same transcript block."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.tool_call_delta("read_file", {"path": "REA"}, call_id="call-read")
            await pilot.pause()
            draft_blocks = list(app.query_one(ChatLog).children)
            draft = renderable_plain(draft_blocks[-1])
            self.assertIn("draft:", draft)
            self.assertIn("REA", draft)

            app.tool_call("read_file", {"path": "README.md"}, call_id="call-read")
            await pilot.pause()
            final_blocks = list(app.query_one(ChatLog).children)
            final = renderable_plain(final_blocks[-1])

            self.assertEqual(len(final_blocks), len(draft_blocks))
            self.assertIn("call:", final)
            self.assertNotIn("draft:", final)
            self.assertIn("README.md", final)

    async def test_tool_timer_spans_draft_running_and_completion(self) -> None:
        """Preparation and execution should share one clock and one bubble."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            started_at = time.monotonic()
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=started_at):
                app.tool_call_delta("eval", {"code": "1"}, call_id="call-eval")
                app.tool_call_delta("eval", {"code": "1 + 1"}, call_id="call-eval")
            await pilot.pause()

            tools = [block for block in chat.children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 1)
            self.assertIn("Preparing · 00:00 elapsed", renderable_plain(tools[0]))
            self.assert_styled_text(tools[0], "Preparing", TOOL_PREPARING_COLOR)
            self.assert_styled_text(tools[0], " · 00:00 elapsed", TOOL_DURATION_COLOR)

            with patch(
                "ui.textual.widgets.chat_log.time.monotonic",
                return_value=started_at + 0.5,
            ):
                chat.tick_tools()
                first_frame = renderable_plain(tools[0])
                chat.tick_tools()
                second_frame = renderable_plain(tools[0])
            self.assertNotEqual(second_frame, first_frame)
            self.assertIn("Preparing · 00:00 elapsed", second_frame)

            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=started_at + 19):
                app.tool_call("eval", {"code": "1 + 1"}, call_id="call-eval")
                chat.tick_tools()
            running = renderable_plain(tools[0])
            self.assertIn("Running · 00:19 elapsed", running)
            self.assert_styled_text(tools[0], "Running", TOOL_RUNNING_COLOR)

            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=started_at + 31):
                app.completed_tool_result("eval", "2", call_id="call-eval")
            completed = renderable_plain(tools[0])
            self.assertIn("output:\n2", completed)
            self.assertIn("output:\n2\nCompleted in 00:31", completed)
            self.assert_styled_text(tools[0], "Completed in", TOOL_COMPLETED_COLOR)
            self.assert_styled_text(tools[0], " 00:31", TOOL_DURATION_COLOR)

    async def test_cancel_turn_freezes_all_running_tool_clocks(self) -> None:
        """Eval and ordinary tools should become terminal at the cancellation instant."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=10.0):
                app.tool_call("eval", {"code": "while (true) {}"}, call_id="call-eval")
                app.tool_call("read_file", {"path": "README.md"}, call_id="call-read")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=17.0):
                app.finish_turn(cancelled=True)
            await pilot.pause()

            tools = [block for block in chat.children if "tool-call" in block.classes]
            frozen = [renderable_plain(block) for block in tools]
            self.assertEqual(len(tools), 2)
            self.assertTrue(all("Cancelled after 00:07" in value for value in frozen))
            for tool in tools:
                self.assert_styled_text(tool, "Cancelled after", TOOL_CANCELLED_COLOR)
            self.assertFalse(chat.has_live_tools())
            self.assertTrue(all(not queue for queue in chat._tool_name_queues.values()))

            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=70.0):
                chat.tick_tools()
            self.assertEqual([renderable_plain(block) for block in tools], frozen)

            app.completed_tool_result("eval", "late result", call_id="call-eval", duration_ms=9_000)
            updated = renderable_plain(tools[0])
            self.assertIn("late result", updated)
            self.assertIn("Completed in 00:09", updated)
            self.assertNotIn("Cancelled after", updated)

    async def test_failed_turn_interrupts_running_tool_clock(self) -> None:
        """Non-cancellation turn endings should use an interrupted terminal state."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=20.0):
                app.tool_call("execute", {"command": "slow"}, call_id="call-execute")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=32.0):
                app.finish_turn(cancelled=True, tool_status="interrupted")
            await pilot.pause()

            tool = [
                block for block in app.query_one(ChatLog).children if "tool-call" in block.classes
            ][-1]
            self.assertIn("Interrupted after 00:12", renderable_plain(tool))

    async def test_stopped_tool_timing_replays_from_session(self) -> None:
        """Persisted cancellation metadata should restore without restarting a clock."""
        app = make_app()
        session = {
            "events": [
                {
                    "id": 1,
                    "type": "tool_call",
                    "name": "eval",
                    "args": {"code": "slow()"},
                    "call_id": "call-eval",
                    "status": "cancelled",
                    "duration_ms": 14_000,
                }
            ]
        }

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            chat.clear_log()
            chat.restore_session(session)
            await pilot.pause()

            tool = [block for block in chat.children if "tool-call" in block.classes][-1]
            before = renderable_plain(tool)
            self.assertIn("Cancelled after 00:14", before)
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=1000.0):
                chat.tick_tools()
            self.assertEqual(renderable_plain(tool), before)

    async def test_tool_without_draft_starts_running_and_failed_duration(self) -> None:
        """Providers without draft chunks should begin cleanly at execution."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=50.0):
                app.tool_call("read_file", {"path": "missing"}, call_id="call-read")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=62.0):
                app.completed_tool_error("read_file", "not found", call_id="call-read")
            await pilot.pause()

            tool = [
                block
                for block in app.query_one(ChatLog).children
                if "tool-call" in block.classes
            ][-1]
            rendered = renderable_plain(tool)
            self.assertNotIn("Preparing", rendered)
            self.assertIn("error:\nnot found", rendered)
            self.assertIn("error:\nnot found\nFailed after 00:12", rendered)
            self.assert_styled_text(tool, "Failed after", TOOL_FAILED_COLOR)
            self.assert_styled_text(tool, " 00:12", TOOL_DURATION_COLOR)

    async def test_concurrent_tool_timers_finish_the_matching_bubbles(self) -> None:
        """Independent call ids should never cross-update duration or output."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=10.0):
                app.tool_call("eval", {"code": "slow"}, call_id="call-slow")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=20.0):
                app.tool_call("eval", {"code": "fast"}, call_id="call-fast")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=25.0):
                app.completed_tool_result("eval", "fast result", call_id="call-fast")
            with patch("ui.textual.widgets.chat_log.time.monotonic", return_value=40.0):
                app.completed_tool_result("eval", "slow result", call_id="call-slow")
            await pilot.pause()

            tools = [
                renderable_plain(block)
                for block in app.query_one(ChatLog).children
                if "tool-call" in block.classes
            ]
            self.assertIn("slow result", tools[0])
            self.assertIn("Completed in 00:30", tools[0])
            self.assertIn("fast result", tools[1])
            self.assertIn("Completed in 00:05", tools[1])

    async def test_edited_tool_call_updates_existing_block_in_place(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            app.tool_call(
                "write_file",
                {"file_path": "/story.txt", "content": "draft"},
                call_id="call-write",
            )
            app.tool_call_updated(
                "write_file",
                {"file_path": "/story.txt", "content": "final"},
                call_id="call-write",
            )
            await pilot.pause()

            tools = [block for block in chat.children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 1)
            rendered = renderable_plain(tools[0])
            self.assertIn("final", rendered)
            self.assertNotIn("draft", rendered)

    async def test_idless_edit_updates_ordered_call_after_unchanged_approval(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            app.tool_call("write_file", {"file_path": "/one", "content": "one"})
            app.tool_call("write_file", {"file_path": "/two", "content": "two"})
            app.tool_call_approval_resolved("write_file")
            app.tool_call_updated(
                "write_file",
                {"file_path": "/two", "content": "changed"},
            )
            await pilot.pause()

            tools = [block for block in chat.children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 2)
            self.assertIn("one", renderable_plain(tools[0]))
            self.assertIn("changed", renderable_plain(tools[1]))

    async def test_provisional_draft_promotes_to_stable_failed_call(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)

            app.tool_call_delta("read_file", {"path": "miss"}, call_id="index:0")
            await pilot.pause()
            draft = [block for block in chat.children if "tool-call" in block.classes][-1]

            app.tool_call("read_file", {"path": "missing.txt"}, call_id="call-read")
            app.completed_tool_error("read_file", "file not found", call_id="call-read")
            await pilot.pause()

            tools = [block for block in chat.children if "tool-call" in block.classes]
            self.assertEqual(tools, [draft])
            rendered = renderable_plain(draft)
            self.assertIn("call:", rendered)
            self.assertNotIn("draft:", rendered)
            self.assertIn("error:", rendered)
            self.assertIn("file not found", rendered)
            self.assertNotIn("output:", rendered)

    async def test_failed_retries_and_success_each_keep_one_tool_block(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.tool_call("read_file", {"path": "missing.txt"}, call_id="call-1")
            app.completed_tool_error("read_file", "first failure", call_id="call-1")
            app.tool_call("read_file", {"path": "missing.txt"}, call_id="call-2")
            app.completed_tool_error("read_file", "second failure", call_id="call-2")
            app.tool_call("read_file", {"path": "missing.txt"}, call_id="call-3")
            app.completed_tool_result("read_file", "contents", call_id="call-3")
            await pilot.pause()

            tools = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 3)
            rendered = [renderable_plain(block) for block in tools]
            self.assertIn("error:\nfirst failure", rendered[0])
            self.assertIn("error:\nsecond failure", rendered[1])
            self.assertIn("output:\ncontents", rendered[2])

    async def test_cancel_turn_discards_tool_call_drafts(self) -> None:
        """Tool-call drafts from a cancelled turn should not be reused."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.tool_call_delta("read_file", {"path": "old"})
            await pilot.pause()
            old_draft = app.query_one(ChatLog).children[-1]
            self.assertIn("old", renderable_plain(old_draft))

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()

            self.assertNotIn(old_draft, list(app.query_one(ChatLog).children))

            app.tool_call_delta("read_file", {"path": "new"})
            await pilot.pause()
            tool_blocks = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes]

            self.assertEqual(len(tool_blocks), 1)
            self.assertIn("new", renderable_plain(tool_blocks[0]))
            self.assertNotIn("old", renderable_plain(tool_blocks[0]))

    async def test_delegation_updates_stay_out_of_textual_transcript(self) -> None:
        """Draft and final task requests should not create transcript bubbles."""
        app = make_app()
        draft_call = [{"name": "task", "args": {"description": "summarize"}}]
        final_call = [{"name": "task", "args": {"description": "summarize README"}}]

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            initial_blocks = list(app.query_one(ChatLog).children)

            app.delegation_delta(draft_call)
            app.delegation_started(final_call)
            await pilot.pause()
            final_blocks = list(app.query_one(ChatLog).children)

            self.assertEqual(final_blocks, initial_blocks)
            self.assertFalse(any("delegation" in block.classes for block in final_blocks))

            app.tool_call("task", {"description": "summarize README"}, call_id="task-call")
            await pilot.pause()
            self.assertTrue(
                any(str(getattr(block, "border_title", "")) == "tool - task" for block in app.query_one(ChatLog).children)
            )

    async def test_cancel_turn_discards_delegation_drafts(self) -> None:
        """Delegation drafts from a cancelled turn should not promote later."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.delegation_delta([{"id": "task-old", "name": "task", "args": {"description": "old task"}}])
            await pilot.pause()
            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()

            app.delegation_started([{"id": "task-new", "name": "task", "args": {"description": "new task"}}])
            await pilot.pause()
            delegation_blocks = [block for block in app.query_one(ChatLog).children if "delegation" in block.classes]

            self.assertEqual(delegation_blocks, [])

    async def test_empty_delegation_delta_stays_out_of_textual_transcript(self) -> None:
        """Incomplete task drafts should remain invisible in the transcript."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.delegation_delta([{"id": "task-1", "name": "task", "args": {}}])
            await pilot.pause()
            blocks = list(app.query_one(ChatLog).children)
            self.assertFalse(any("delegation" in block.classes for block in blocks))
            self.assertNotIn("preparing subagent tasks...", "\n".join(renderable_plain(block) for block in blocks))

    async def test_completed_delegation_delta_stays_out_of_textual_transcript(self) -> None:
        """Completing a streamed task request should remain invisible."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.delegation_delta([{"id": "task-1", "name": "task", "args": {}}])
            await pilot.pause()
            initial_blocks = list(app.query_one(ChatLog).children)

            app.delegation_delta(
                [
                    {"id": "task-1", "name": "task", "args": {"description": "scary story"}},
                    {"id": "task-2", "name": "task", "args": {}},
                ]
            )
            await pilot.pause()
            task_blocks = list(app.query_one(ChatLog).children)

            self.assertEqual(task_blocks, initial_blocks)
            self.assertFalse(any("delegation" in block.classes for block in task_blocks))

    async def test_delegation_started_calls_stay_out_of_textual_transcript(self) -> None:
        """One-by-one task calls should not create visible task summaries."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.delegation_started([{"id": "task-1", "name": "task", "args": {"description": "scary story"}}])
            await pilot.pause()
            app.delegation_started([{"id": "task-2", "name": "task", "args": {"description": "funny story"}}])
            await pilot.pause()
            second_blocks = list(app.query_one(ChatLog).children)

            self.assertFalse(any("delegation" in block.classes for block in second_blocks))

    async def test_live_subagent_panel_replaces_hidden_delegation_activity(self) -> None:
        """Opening the panel should remain the only visible delegation projection."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.delegation_delta([{"id": "task-1", "name": "task", "args": {"description": "judge haiku"}}])
            await pilot.pause()
            self.assertFalse(any("delegation" in block.classes for block in app.query_one(ChatLog).children))

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "judge haiku")
            await pilot.pause()

            delegation_blocks = [block for block in app.query_one(ChatLog).children if "delegation" in block.classes]
            panel_text = data_table_plain(app.query_one(SubagentsPanel).query_one("#subagents-tasks", DataTable))

            self.assertEqual(delegation_blocks, [])
            self.assertIn("general-purpose [one]", panel_text)

    async def test_live_subagent_panel_suppresses_sequential_delegation_bubbles(self) -> None:
        """Sequential task starts should update the panel instead of stacking task bubbles."""
        app = make_app()

        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            for index in range(1, 4):
                calls = [
                    {
                        "id": f"task-{task_index}",
                        "name": "task",
                        "args": {"description": f"judge haiku pair {task_index}"},
                    }
                    for task_index in range(1, index + 1)
                ]
                app.subagent_started(f"general-purpose [{index}]", f"judge haiku pair {index}")
                app.delegation_started(calls)
                await pilot.pause()

            delegation_blocks = [block for block in app.query_one(ChatLog).children if "delegation" in block.classes]
            panel_text = data_table_plain(app.query_one(SubagentsPanel).query_one("#subagents-tasks", DataTable))

            self.assertEqual(delegation_blocks, [])
            self.assertEqual(panel_text.count("RUNNING"), 3)
            self.assertIn("general-purpose [1]", panel_text)
            self.assertIn("general-purpose [2]", panel_text)
            self.assertIn("general-purpose [3]", panel_text)
            self.assertIn("judge haiku pair 3", panel_text)

    async def test_subagent_request_update_fills_running_block(self) -> None:
        """A subagent block that started blank should accept late request text."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose [one]", "")
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]
            self.assertNotIn("request:", renderable_plain(block))

            app.subagent_request_updated("general-purpose [one]", "write scary story")
            await pilot.pause()

            text = renderable_plain(block)
            self.assertIn("request:", text)
            self.assertIn("write scary story", text)

    async def test_dynamic_subagent_origin_is_quiet(self) -> None:
        """Origin metadata should not be shown as user-visible classification."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose [one]", "", origin="dynamic_tool_subagent")
            await pilot.pause()

            block = app.query_one(ChatLog).children[-1]
            title = str(getattr(block, "border_title", "")).replace("\\", "")
            text = renderable_plain(block)

            self.assertEqual(title, "subagent - general-purpose [one]")
            self.assertNotIn("source:", text)
            self.assertNotIn("eval/tool-created subagent", text)
            self.assertNotEqual(title, "task")

    async def test_late_subagent_request_clears_dynamic_origin(self) -> None:
        """A late top-level task request should restore ordinary subagent display."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose [one]", "", origin="dynamic_tool_subagent")
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]

            app.subagent_request_updated("general-purpose [one]", "write scary story")
            await pilot.pause()

            title = str(getattr(block, "border_title", "")).replace("\\", "")
            text = renderable_plain(block)

            self.assertEqual(title, "subagent - general-purpose [one]")
            self.assertNotIn("eval/tool-created subagent", text)
            self.assertIn("write scary story", text)

    async def test_tool_result_waits_for_call_and_then_attaches(self) -> None:
        """Out-of-order tool results should attach once the tool call is rendered."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.tool_result("eval", "<result>5</result>\nsecond line", call_id="call-2")
            await pilot.pause()
            self.assertEqual(len(app.query_one(ChatLog).children), 1)

            app.tool_call("eval", {"code": "2 + 3"}, call_id="call-2")
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            self.assertEqual(len(blocks), 2)
            text = renderable_plain(blocks[-1])
            self.assertIn("call:", text)
            self.assertIn("output:", text)
            self.assertIn("second line", text)

    async def test_completed_tool_result_waits_for_call_and_then_attaches(self) -> None:
        """A live completion arriving first should retain the existing pending association."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.completed_tool_result("eval", "<result>5</result>", call_id="call-live")
            app.tool_call("eval", {"code": "2 + 3"}, call_id="call-live")
            await pilot.pause()

            tool = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes][-1]
            self.assertIn("<result>5</result>", renderable_plain(tool))

    async def test_completed_tool_error_waits_for_provisional_call_and_stable_id(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.completed_tool_error("read_file", "file not found", call_id="call-read")
            app.tool_call_delta("read_file", {"path": "miss"}, call_id="index:0")
            app.tool_call("read_file", {"path": "missing.txt"}, call_id="call-read")
            await pilot.pause()

            tools = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 1)
            rendered = renderable_plain(tools[0])
            self.assertIn("call:", rendered)
            self.assertIn("error:\nfile not found", rendered)

    async def test_replayed_tool_result_attaches_to_original_call_block(self) -> None:
        """Saved call/result events should replay as one grouped tool block."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.query_one(ChatLog).restore_session(
                {
                    "events": [
                        {
                            "type": "tool_call",
                            "mode": "action",
                            "name": "read_file",
                            "args": {"path": "README.md"},
                            "call_id": "call-read",
                        },
                        {
                            "type": "tool_result",
                            "mode": "action",
                            "name": "read_file",
                            "output": "contents",
                            "call_id": "call-read",
                            "duration_ms": 31_000,
                        },
                    ]
                }
            )
            await pilot.pause()

            tools = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes]
            self.assertEqual(len(tools), 1)
            self.assertTrue(tools[0].args_collapsible.collapsed)
            self.assertIn('"path": "README.md"', tools[0].args_editor.text)
            self.assertIn("contents", renderable_plain(tools[0]))
            self.assertIn("Completed in 00:31", renderable_plain(tools[0]))

    async def test_replayed_ask_user_keeps_question_choices_answer_and_result(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.query_one(ChatLog).restore_session(
                {
                    "events": [
                        {
                            "type": "tool_call",
                            "mode": "action",
                            "name": "ask_user",
                            "args": {
                                "question": "Which path?",
                                "options": ["Use A", "Use B"],
                            },
                            "call_id": "call-ask",
                        },
                        {
                            "type": "tool_result",
                            "mode": "action",
                            "name": "ask_user",
                            "output": "Use B",
                            "call_id": "call-ask",
                        },
                    ]
                }
            )
            await pilot.pause()

            tools = [
                block
                for block in app.query_one(ChatLog).children
                if "tool-call" in block.classes
            ]
            self.assertEqual(len(tools), 1)
            rendered = renderable_plain(tools[0])
            self.assertIn("Which path?", rendered)
            self.assertIn("Use A", rendered)
            self.assertIn("Use B", rendered)
            self.assertIn("output:", rendered)

    async def test_replayed_failed_tool_result_keeps_error_label(self) -> None:
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.query_one(ChatLog).restore_session(
                {
                    "events": [
                        {
                            "type": "tool_call",
                            "mode": "action",
                            "name": "read_file",
                            "args": {"path": "missing.txt"},
                            "call_id": "call-read",
                        },
                        {
                            "type": "tool_result",
                            "mode": "action",
                            "name": "read_file",
                            "output": "file not found",
                            "status": "error",
                            "call_id": "call-read",
                        },
                    ]
                }
            )
            await pilot.pause()

            tool = [block for block in app.query_one(ChatLog).children if "tool-call" in block.classes][-1]
            rendered = renderable_plain(tool)
            self.assertIn("error:\nfile not found", rendered)
            self.assertNotIn("output:", rendered)
            self.assertNotIn("Failed after", rendered)

    async def test_tool_results_without_ids_attach_by_name_order(self) -> None:
        """Tool results without ids should attach to the oldest unresolved matching call."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.tool_call("eval", {}, call_id="call-empty")
            app.tool_call("eval", {"code": "2 + 2"}, call_id="call-code")
            app.tool_result("eval", "missing code")
            app.tool_result("eval", "<result>4</result>")
            await pilot.pause()

            blocks = list(app.query_one(ChatLog).children)
            first = renderable_plain(blocks[-2])
            second = renderable_plain(blocks[-1])
            self.assertIn("call: {}", first)
            self.assertIn("output:", first)
            self.assertIn("missing code", first)
            self.assertIn("call:", second)
            self.assertIn("2 + 2", second)
            self.assertIn("<result>4</result>", second)

    async def test_subagent_labels_keep_cute_suffix_and_running_animation(self) -> None:
        """Subagent display should keep readable nicknames and animate running status."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose", "look for README")
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]
            title = str(getattr(block, "border_title", "")).replace("\\", "")
            first = renderable_plain(block)

            self.assertIn("general-purpose [", title)
            self.assertIn("RUNNING", first)

            app.query_one(ChatLog).tick_subagents()
            await pilot.pause()
            second = renderable_plain(block)

            self.assertNotEqual(first, second)
            app.subagent_finished("general-purpose", "README.md\nDone.")
            await pilot.pause()
            done = renderable_plain(block)
            self.assertIn("DONE", done)
            self.assertIn("output:", done)
            self.assertIn("README.md", done)

    async def test_repeated_unsuffixed_subagents_get_separate_blocks(self) -> None:
        """Live subagents should render in the bottom panel while they run."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "inspect README")
            app.subagent_started("general-purpose [two]", "inspect pyproject")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            rendered = data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            chat_blocks = [block for block in app.query_one(ChatLog).children if "subagent" in block.classes]

            self.assertTrue(panel.display)
            self.assertEqual(chat_blocks, [])
            self.assertEqual(rendered.count("RUNNING"), 2)
            self.assertGreaterEqual(rendered.count("["), 2)
            self.assertIn("inspect README", rendered)
            self.assertIn("inspect pyp", rendered)
            self.assertNotIn("MODEL", rendered)
            self.assertFalse(panel.query_one("#subagents-groups-column").display)

    async def test_workflow_demo_builds_one_completed_tree_bubble(self) -> None:
        """The hidden demo should build one incremental native execution tree."""
        app = make_app()

        with patch(
            "core.execution.workflow_demo.build_workflow_demo",
            return_value=build_workflow_demo(delay_scale=0),
        ):
            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)

                await app.submit_prompt(PromptBox.Submitted(prompt, "/workflow-demo"))
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                panel = app.query_one(SubagentsPanel)
                await reveal_workflow_details(app, pilot)
                bubbles = list(app.query(WorkflowTreeBubble))
                self.assertEqual(len(bubbles), 1)
                bubble = bubbles[0]
                self.assertEqual(bubble.workflow_name, "workflow-demo")
                self.assertEqual(len(bubble.task_views), 6)
                self.assertEqual(set(bubble.step_nodes), {1, 2, 3, 4})
                self.assertEqual(
                    [view.name for view in bubble.task_views.values()].count("worker"),
                    3,
                )
                self.assertEqual(
                    [view.name for view in bubble.task_views.values()].count("review"),
                    2,
                )
                self.assertTrue(
                    all(view.status == "DONE" for view in bubble.task_views.values())
                )
                self.assertTrue(
                    all(
                        view.tree_node is not None and not view.tree_node.allow_expand
                        for view in bubble.task_views.values()
                    )
                )
                self.assertTrue(bubble.final_button.display)
                self.assertFalse(panel._records)
                self.assertFalse(
                    [
                        event
                        for event in app.core_session.record.get("events", [])
                        if event.get("type") == "workflow"
                    ]
                )

                await app.submit_prompt(PromptBox.Submitted(prompt, "/workflow-demo"))
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                await reveal_workflow_details(app, pilot)
                self.assertEqual(len(list(app.query(WorkflowTreeBubble))), 2)
                self.assertFalse(panel._records)

    async def test_workflow_phase2_demo_uses_tree_agent_inspector_and_hitl(self) -> None:
        """Agent leaves and resumed tasks stay attached to one Workflow tree."""
        app = make_app()

        async def respond(_state: MessagesState) -> dict[str, Any]:
            return {"messages": [AIMessage(content="Workflow demo agent complete.")]}

        agent_builder = StateGraph(MessagesState)
        agent_builder.add_node("respond", respond)
        agent_builder.add_edge(START, "respond")
        agent_builder.add_edge("respond", END)
        fake_agent = agent_builder.compile(name="workflow-demo-agent")

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptBox)
            chat = app.query_one(ChatLog)
            initial_chat_children = len(chat.children)

            with patch(
                "agent.workflows.api.MiraWorkflowAPI.agent",
                return_value=fake_agent,
            ) as build_agent:
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, "/workflow-demo-phase2")
                )
                await wait_until(lambda: app.query_one(PromptPanel).active)
                await pilot.pause()

                panel = app.query_one(SubagentsPanel)
                await reveal_workflow_details(app, pilot)
                bubble = app.query_one(WorkflowTreeBubble)
                agent_task = next(
                    view for view in bubble.task_views.values() if view.name == "agent"
                )
                approval_task = next(
                    view for view in bubble.task_views.values() if view.name == "approval"
                )
                self.assertFalse(panel._records)
                self.assertEqual(agent_task.status, "DONE")
                self.assertEqual(len(agent_task.agents), 1)
                self.assertEqual(approval_task.status, "WAITING")
                approval_node = approval_task.tree_node

                await pilot.press("1")
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

            build_agent.assert_called_once_with(
                name="workflow-demo-agent",
                tools=[],
                system_prompt=(
                    "Reply in one short sentence confirming that the Workflow demo agent ran."
                ),
            )
            self.assertIs(approval_task.tree_node, approval_node)
            self.assertEqual(approval_task.status, "DONE")
            self.assertEqual(len(bubble.task_views), 2)
            self.assertFalse(panel._records)
            self.assertGreater(len(chat.children), initial_chat_children)

            bubble.post_message(
                WorkflowAgentSelected(agent_task.agents[0].inspection_id)
            )
            await pilot.pause()
            inspector = app.query_one(Inspector)
            self.assertEqual(
                inspector.inspection_id,
                agent_task.agents[0].inspection_id,
            )
            self.assertEqual(
                inspector.title,
                "Inspector · subagent · workflow-demo-agent",
            )
            inspector.post_message(Inspector.Closed())
            await pilot.pause()
            self.assertEqual(
                app.query_one(Workspace).active["main"],
                "chat",
            )

    async def test_discovered_workflow_lists_runs_once_and_opens_final_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / ".mira" / "workflows" / "demo.py"
            target.parent.mkdir(parents=True)
            target.write_text(
                (Path("examples") / "workflows" / "demo.py").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            agent = SimpleNamespace(mira_context_factory=lambda: object())
            app = make_app(workspace, agent=agent, plan_agent=agent)

            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                spec = app.application.workflow_registry.specs["demo"]
                self.assertEqual(spec.factory.__globals__["__name__"].startswith("mira_resource_workflow_"), True)
                self.assertEqual(spec.usage, "/workflow__demo topic=<str> [repeat=<int>]")
                factory = Mock(wraps=spec.factory)
                spec = replace(spec, factory=factory)
                app.application.workflow_registry = replace(
                    app.application.workflow_registry,
                    specs={"demo": spec},
                )

                await app.submit_prompt(PromptBox.Submitted(prompt, "/workflows"))
                await pilot.pause()
                listing = renderable_plain(app.query_one(ChatLog).children[-1])
                self.assertIn(spec.command, listing)
                self.assertIn("topic=<str>", listing)

                await app.submit_prompt(
                    PromptBox.Submitted(
                        prompt,
                        '/workflow__demo topic="hello world" repeat=3',
                    )
                )
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                await reveal_workflow_details(app, pilot)
                bubbles = list(app.query(WorkflowTreeBubble))
                self.assertTrue(
                    bubbles,
                    [
                        renderable_plain(child)
                        for child in app.query_one(ChatLog).children
                        if "workflow" in renderable_plain(child).lower()
                    ],
                )
                bubble = bubbles[0]
                self.assertEqual(bubble.workflow_name, "demo")
                self.assertEqual(bubble.final_state["repeat"], 3)
                self.assertEqual(len(bubble.final_state["lines"]), 3)
                self.assertEqual(str(bubble.final_button.label), "Final state")
                factory.assert_called_once_with(app.application.workflows)

                user_messages = [
                    child
                    for child in app.query_one(ChatLog).children
                    if "user" in child.classes
                ]
                self.assertEqual(len(user_messages), 1)
                self.assertEqual(
                    renderable_plain(user_messages[0]),
                    '/workflow__demo topic="hello world" repeat=3',
                )
                self.assertNotIn("{'topic':", renderable_plain(user_messages[0]))
                workflow_events = [
                    event
                    for event in app.core_session.record.get("events", [])
                    if event.get("type") == "workflow"
                ]
                self.assertEqual(len(workflow_events), 1)
                self.assertEqual(
                    workflow_events[0]["command"],
                    '/workflow__demo topic="hello world" repeat=3',
                )
                self.assertEqual(workflow_events[0]["status"], "DONE")
                self.assertEqual(app.core_session.record["turns"], 0)

                bubble.final_button.press()
                await wait_until(
                    lambda: app.query_one(Workspace).active["main"]
                    == "inspector"
                )
                await pilot.pause()
                inspector = app.query_one(Inspector)
                switcher = app.query_one(Workspace)
                self.assertEqual(switcher.active["main"], "inspector")
                await wait_until(lambda: app.focused is inspector)
                self.assertIs(app.focused, inspector)
                self.assertFalse(bool(list(inspector.query("#inspector-close"))))
                self.assertFalse(inspector.query_one("#inspector-log", ChatLog).has_focus)
                self.assertEqual(
                    inspector.title,
                    "Inspector · workflow · demo · Final state",
                )

                app.copy_to_clipboard = Mock()  # type: ignore[method-assign]
                value_bubbles = list(inspector.query(WorkflowValueBubble))
                self.assertEqual(len(value_bubbles), 1)
                value_bubble = value_bubbles[0]
                self.assertEqual(value_bubble.border_title, "Final state")
                self.assertIn(
                    "hello world",
                    renderable_plain(
                        value_bubble.query_one(".workflow-value-body", Static)
                    ),
                )
                self.assertEqual(
                    len(list(value_bubble.query(".workflow-value-copy"))),
                    1,
                )
                self.assertFalse(list(value_bubble.query(".assistant-display")))
                self.assertFalse(list(inspector.query("#inspector-final-state-actions")))
                self.assertFalse(list(inspector.query("#inspector-final-state-copy")))
                body = value_bubble.query_one(".workflow-value-body", Static)
                actions = value_bubble.query_one(".workflow-value-actions", Horizontal)
                copy_button = value_bubble.query_one(".workflow-value-copy", Button)
                self.assertFalse(copy_button.has_focus)
                self.assertEqual(copy_button.region.x, body.region.x)
                self.assertEqual(actions.region.y - body.region.bottom, 1)

                await pilot.press("escape")
                await wait_until(lambda: switcher.active["main"] == "chat")
                self.assertEqual(switcher.active["main"], "chat")

                bubble.final_button.press()
                await wait_until(lambda: switcher.active["main"] == "inspector")
                await wait_until(lambda: app.focused is inspector)
                value_bubble = inspector.query_one(WorkflowValueBubble)
                copy_button = value_bubble.query_one(".workflow-value-copy", Button)
                value_bubble.FEEDBACK_SECONDS = 0.3
                copy_button.press()
                await pilot.pause()
                app.copy_to_clipboard.assert_called_once()
                self.assertIn("hello world", app.copy_to_clipboard.call_args.args[0])
                self.assertEqual(str(copy_button.label), "Copied")
                await asyncio.sleep(0.32)
                await pilot.pause()
                self.assertEqual(str(copy_button.label), "Copy")

                inspector.post_message(Inspector.Closed())
                await wait_until(lambda: switcher.active["main"] == "chat")
                await pilot.pause()
                self.assertEqual(switcher.active["main"], "chat")
                bubble.final_button.press()
                await wait_until(lambda: switcher.active["main"] == "inspector")
                await pilot.pause()
                self.assertEqual(switcher.active["main"], "inspector")

                inspector.post_message(Inspector.Closed())
                await pilot.pause()
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, "/workflow__demo topic=again repeat=1")
                )
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()
                await reveal_workflow_details(app, pilot)
                completed = list(app.query(WorkflowTreeBubble))
                self.assertEqual(len(completed), 2)
                self.assertIsNot(completed[0].final_state, completed[1].final_state)
                factory.assert_called_with(app.application.workflows)
                self.assertEqual(factory.call_count, 2)
                workflow_events = [
                    event
                    for event in app.core_session.record.get("events", [])
                    if event.get("type") == "workflow"
                ]
                self.assertEqual(len(workflow_events), 2)
                self.assertEqual(
                    len({event["workflow_id"] for event in workflow_events}),
                    2,
                )

    async def test_historical_workflow_restores_frozen_values_and_timing(self) -> None:
        command = "/workflow__demo topic=history repeat=1"
        event = {
            "id": 1,
            "type": "workflow",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:03+00:00",
            "finished_at": "2026-01-01T00:00:03+00:00",
            "workflow_id": "wf-history",
            "workflow_name": "demo",
            "command": command,
            "status": "DONE",
            "error": "",
            "duration_ms": 3000,
            "tasks": [
                {
                    "task_id": "task-history",
                    "name": "analyse",
                    "step": 1,
                    "status": "DONE",
                    "error": "",
                    "duration_ms": 2000,
                    "input_state": freeze_workflow_value(
                        {"path": Path("input.txt"), "values": (1, 2)}
                    ),
                    "result_available": True,
                    "result": freeze_workflow_value(None),
                    "agents": [],
                }
            ],
            "final_state_available": True,
            "final_state": freeze_workflow_value(
                SimpleNamespace(path=Path("final.txt"), tags={"a", "b"})
            ),
        }
        session = {
            "id": "thread-history",
            "title": "History",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:03+00:00",
            "turns": 0,
            "dashboard": {},
            "current_plan": None,
            "current_goal": None,
            "events": [event],
            "runs": [],
        }
        app = make_app(session=session)

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            chat = app.query_one(ChatLog)
            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            user_messages = [child for child in chat.children if "user" in child.classes]
            self.assertEqual(len(user_messages), 1)
            self.assertEqual(renderable_plain(user_messages[0]), command)
            self.assertEqual(bubble.duration_ms, 3000)
            self.assertEqual(bubble.task_views["task-history"].duration_ms, 2000)
            frame = bubble.workflow_tree._spinner_frame
            app._tick_animations()
            self.assertEqual(bubble.workflow_tree._spinner_frame, frame)
            self.assertFalse(
                [button for button in bubble.query(Button) if "Resume" in str(button.label)]
            )

            bubble.post_message(
                WorkflowNodeSelected(bubble.task_views["task-history"])
            )
            await wait_until(
                lambda: app.query_one(Workspace).active["main"]
                == "inspector"
            )
            inspector = app.query_one(Inspector)
            values = list(inspector.query(WorkflowValueBubble))
            self.assertEqual([value.border_title for value in values], ["Input state", "Result"])
            await wait_until(
                lambda: all(
                    list(value.query(".workflow-value-body"))
                    and list(value.query(".workflow-value-copy"))
                    for value in values
                )
            )
            self.assertIn(
                "input.txt",
                renderable_plain(values[0].query_one(".workflow-value-body", Static)),
            )
            self.assertEqual(
                renderable_plain(values[1].query_one(".workflow-value-body", Static)),
                "None",
            )
            app.copy_to_clipboard = Mock()  # type: ignore[method-assign]
            values[0].query_one(".workflow-value-copy", Button).press()
            await pilot.pause()
            self.assertIn("input.txt", app.copy_to_clipboard.call_args.args[0])

            inspector.post_message(Inspector.Closed())
            await wait_until(
                lambda: app.query_one(Workspace).active["main"]
                == "chat"
            )
            bubble.final_button.press()
            await wait_until(
                lambda: app.query_one(Workspace).active["main"]
                == "inspector"
            )
            await wait_until(
                lambda: [
                    value.border_title
                    for value in app.query_one(Inspector).query(WorkflowValueBubble)
                ]
                == ["Final state"]
            )
            final_value = app.query_one(Inspector).query_one(WorkflowValueBubble)
            self.assertIn(
                "final.txt",
                renderable_plain(final_value.query_one(".workflow-value-body", Static)),
            )

            chat.clear_log()
            await pilot.pause()
            self.assertEqual(chat._workflow_bubbles, {})

    async def test_historical_workflow_agent_uses_saved_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / ".mira" / "sessions")
            session = store.new("thread-agent-history", workspace)
            session["events"] = [
                {
                    "type": "workflow",
                    "workflow_id": "wf-agent-history",
                    "workflow_name": "demo",
                    "command": "/workflow__demo topic=agent",
                    "status": "DONE",
                    "duration_ms": 1000,
                    "tasks": [
                        {
                            "task_id": "task-agent-history",
                            "name": "research",
                            "step": 1,
                            "status": "DONE",
                            "duration_ms": 900,
                            "input_state": freeze_workflow_value({"topic": "agent"}),
                            "result_available": False,
                            "result": None,
                            "agents": [
                                {
                                    "inspection_id": "inspection-history",
                                    "name": "researcher",
                                    "task_input": "research agent history",
                                    "status": "DONE",
                                    "result": "saved response",
                                    "error": "",
                                    "duration_ms": 800,
                                }
                            ],
                        }
                    ],
                    "final_state_available": False,
                    "final_state": None,
                }
            ]
            session["runs"] = [
                {
                    "id": "run-history",
                    "inspection_id": "inspection-history",
                    "origin_event_id": None,
                    "inspection_type": "subagent",
                    "display_name": "researcher",
                    "task": "research agent history",
                    "status": "DONE",
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:01+00:00",
                    "finished_at": "2026-01-01T00:00:01+00:00",
                    "duration_ms": 800,
                    "output": "saved response",
                    "events": [
                        {"kind": "user", "text": "research agent history"},
                        {"kind": "assistant", "text": "saved response"},
                    ],
                }
            ]
            store.save(session)
            self.assertNotIn("events", session["events"][0]["tasks"][0]["agents"][0])
            app = make_app(workspace, session=session, store=store)

            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                await reveal_workflow_details(app, pilot)
                bubble = app.query_one(WorkflowTreeBubble)
                bubble.post_message(WorkflowAgentSelected("inspection-history"))
                await wait_until(
                    lambda: app.query_one(Workspace).active["main"]
                    == "inspector"
                )
                inspector = app.query_one(Inspector)
                self.assertEqual(inspector.inspection_id, "run-history")
                rendered = "\n".join(
                    renderable_plain(child)
                    for child in inspector.query_one("#inspector-log", ChatLog).children
                )
                self.assertIn("research agent history", rendered)
                self.assertIn("saved response", rendered)
                self.assertFalse(app.query_one(SubagentsPanel)._records)

    async def test_historical_interrupted_workflow_is_terminal_and_frozen(self) -> None:
        session = {
            "id": "thread-interrupted-workflow",
            "title": "Interrupted Workflow",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:05+00:00",
            "turns": 0,
            "dashboard": {},
            "current_plan": None,
            "current_goal": None,
            "events": [
                {
                    "type": "workflow",
                    "workflow_id": "wf-interrupted",
                    "workflow_name": "approval",
                    "command": "/workflow__approval value=1",
                    "status": "INTERRUPTED",
                    "duration_ms": 5000,
                    "tasks": [
                        {
                            "task_id": "done",
                            "name": "load",
                            "step": 1,
                            "status": "DONE",
                            "duration_ms": 1000,
                            "input_state": freeze_workflow_value({}),
                            "result_available": True,
                            "result": freeze_workflow_value({"loaded": True}),
                            "agents": [],
                        },
                        {
                            "task_id": "waiting",
                            "name": "approval",
                            "step": 2,
                            "status": "INTERRUPTED",
                            "duration_ms": 4000,
                            "input_state": freeze_workflow_value({"value": 1}),
                            "result_available": False,
                            "result": None,
                            "agents": [],
                        },
                    ],
                    "final_state_available": False,
                    "final_state": None,
                }
            ],
            "runs": [],
        }
        app = make_app(session=session)

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            self.assertEqual(bubble.status, "INTERRUPTED")
            self.assertEqual(
                [view.status for view in bubble.task_views.values()],
                ["DONE", "INTERRUPTED"],
            )
            self.assertIn("Interrupted after", renderable_plain(bubble.overall_status))
            interrupted = bubble.task_views["waiting"]
            self.assertIsNotNone(interrupted.tree_node)
            self.assertFalse(interrupted.tree_node.allow_expand)
            frame = bubble.workflow_tree._spinner_frame
            app._tick_animations()
            self.assertEqual(bubble.workflow_tree._spinner_frame, frame)
            self.assertFalse(bubble.final_button.display)

    async def test_completed_workflow_stays_done_after_switching_chats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / ".mira" / "sessions")
            workflow_session = store.new("workflow-chat", workspace)
            workflow_session["events"] = [
                {
                    "type": "workflow",
                    "workflow_id": "wf-switch",
                    "workflow_name": "agents",
                    "command": "/workflow__agents topic=history",
                    "status": "DONE",
                    "duration_ms": 9000,
                    "tasks": [
                        {
                            "task_id": "task-prepare",
                            "name": "prepare",
                            "step": 1,
                            "status": "DONE",
                            "duration_ms": 1000,
                            "input_state": freeze_workflow_value({"topic": "history"}),
                            "result_available": True,
                            "result": freeze_workflow_value({"prepared": True}),
                            "agents": [],
                        },
                        {
                            "task_id": "task-agent",
                            "name": "research",
                            "step": 2,
                            "status": "DONE",
                            "duration_ms": 5000,
                            "input_state": freeze_workflow_value({"prepared": True}),
                            "result_available": True,
                            "result": freeze_workflow_value({"research": "complete"}),
                            "agents": [
                                {
                                    "inspection_id": "inspection-switch",
                                    "name": "researcher",
                                    "task_input": "research history",
                                    "status": "DONE",
                                    "result": "agent result",
                                    "error": "",
                                    "duration_ms": 3000,
                                }
                            ],
                        },
                    ],
                    "final_state_available": True,
                    "final_state": freeze_workflow_value({"done": True}),
                }
            ]
            store.save(workflow_session)
            other_session = store.new("other-chat", workspace)
            store.save(other_session)
            workflow_session = store.load(
                "workflow-chat", resume=True, workspace=workspace
            )
            app = make_app(
                workspace,
                session=workflow_session,
                store=store,
            )

            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                await app._load_session("other-chat")
                await pilot.pause()
                self.assertFalse(list(app.query(WorkflowTreeBubble)))

                await app._load_session("workflow-chat")
                await pilot.pause()
                await reveal_workflow_details(app, pilot)
                bubble = app.query_one(WorkflowTreeBubble)
                self.assertEqual(bubble.status, "DONE")
                self.assertEqual(
                    [task.status for task in bubble.task_views.values()],
                    ["DONE", "DONE"],
                )
                self.assertEqual(
                    [agent.status for agent in bubble.agent_views.values()],
                    ["DONE"],
                )
                self.assertIn("Completed in", renderable_plain(bubble.overall_status))
                self.assertEqual(bubble.duration_ms, 9000)
                self.assertEqual(
                    [task.duration_ms for task in bubble.task_views.values()],
                    [1000, 5000],
                )
                self.assertIsNotNone(
                    bubble.task_views["task-agent"].result_snapshot
                )
                self.assertIsNotNone(bubble.final_state_snapshot)
                frame = bubble.workflow_tree._spinner_frame
                app._tick_animations()
                self.assertEqual(bubble.workflow_tree._spinner_frame, frame)

    async def test_invalid_discovered_workflow_does_not_persist_or_echo(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / ".mira" / "workflows" / "demo.py"
            target.parent.mkdir(parents=True)
            target.write_text(
                (Path("examples") / "workflows" / "demo.py").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            agent = SimpleNamespace(mira_context_factory=lambda: object())
            app = make_app(workspace, agent=agent, plan_agent=agent)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, "/workflow__demo repeat=1")
                )
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                self.assertFalse(list(app.query(WorkflowTreeBubble)))
                self.assertFalse(
                    [
                        event
                        for event in app.core_session.record.get("events", [])
                        if event.get("type") == "workflow"
                    ]
                )
                self.assertFalse(
                    [
                        child
                        for child in app.query_one(ChatLog).children
                        if "user" in child.classes
                    ]
                )

    async def test_workflow_tree_retains_non_json_final_state_without_session_event(self) -> None:
        app = make_app()
        final_state = {
            "nested": [SimpleNamespace(path=Path("result.txt")), (1, {2, 3})]
        }
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            session_before = deepcopy(app.core_session.record)
            chat = app.query_one(ChatLog)
            bubble = chat.workflow_started("native-id", "native")
            chat.workflow_finished("native-id", final_state, available=True)
            await pilot.pause()

            self.assertIs(bubble, app.query_one(WorkflowTreeBubble))
            self.assertIs(bubble.final_state, final_state)
            self.assertEqual(app.core_session.record, session_before)
            bubble.final_button.press()
            await wait_until(
                lambda: bool(
                    list(app.query_one(Inspector).query(".workflow-value-copy"))
                )
            )
            await pilot.pause()

            inspector = app.query_one(Inspector)
            await wait_until(lambda: app.focused is inspector)
            self.assertIs(app.focused, inspector)
            app.copy_to_clipboard = Mock()  # type: ignore[method-assign]
            value_bubbles = list(inspector.query(WorkflowValueBubble))
            self.assertEqual(len(value_bubbles), 1)
            value_bubble = value_bubbles[0]
            value_bubble.FEEDBACK_SECONDS = 0.3
            copy_button = value_bubble.query_one(".workflow-value-copy", Button)
            self.assertFalse(list(inspector.query("#inspector-final-state-actions")))
            self.assertFalse(list(inspector.query("#inspector-final-state-copy")))
            copy_button.press()
            await pilot.pause()
            await asyncio.sleep(0.15)
            copy_button.press()
            await pilot.pause()
            copied = app.copy_to_clipboard.call_args.args[0]
            self.assertIn("result.txt", copied)
            self.assertIn("namespace", copied)
            self.assertIn("3", copied)

            await asyncio.sleep(0.18)
            await pilot.pause()
            self.assertEqual(str(copy_button.label), "Copied")
            await asyncio.sleep(0.15)
            await pilot.pause()
            self.assertEqual(str(copy_button.label), "Copy")
            self.assertEqual(app.copy_to_clipboard.call_count, 2)

    async def test_failed_discovered_workflow_freezes_tree_without_final_state(self) -> None:
        source = '''
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
class InputState(TypedDict):
    value: int
class State(InputState):
    result: int
def workflow(mira):
    graph = StateGraph(State, input_schema=InputState)
    def fail(state):
        raise RuntimeError("workflow failed")
    graph.add_node("fail", fail)
    graph.add_edge(START, "fail")
    graph.add_edge("fail", END)
    return graph.compile()
'''
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / ".mira" / "workflows" / "failure.py"
            target.parent.mkdir(parents=True)
            target.write_text(source, encoding="utf-8")
            agent = SimpleNamespace(mira_context_factory=lambda: object())
            app = make_app(workspace, agent=agent, plan_agent=agent)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, "/workflow__failure value=1")
                )
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                await reveal_workflow_details(app, pilot)
                bubbles = list(app.query(WorkflowTreeBubble))
                self.assertEqual(len(bubbles), 1)
                bubble = bubbles[0]
                self.assertEqual(bubble.status, "ERROR")
                self.assertFalse(bubble.final_button.display)
                self.assertTrue(bubble.task_views)
                self.assertTrue(
                    all(view.status == "ERROR" for view in bubble.task_views.values())
                )
                self.assertFalse(app.query_one(SubagentsPanel)._records)
                self.assertTrue(
                    any(
                        "workflow failure error" in renderable_plain(child)
                        for child in app.query_one(ChatLog).children
                    )
                )

    async def test_cancelled_discovered_workflow_freezes_tree_and_restores_prompt(self) -> None:
        source = '''
import asyncio
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
class InputState(TypedDict):
    value: int
class State(InputState):
    result: int
def workflow(mira):
    graph = StateGraph(State, input_schema=InputState)
    async def wait_forever(state):
        await asyncio.Event().wait()
        return {"result": state["value"]}
    graph.add_node("wait_forever", wait_forever)
    graph.add_edge(START, "wait_forever")
    graph.add_edge("wait_forever", END)
    return graph.compile()
'''
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / ".mira" / "workflows" / "waiting.py"
            target.parent.mkdir(parents=True)
            target.write_text(source, encoding="utf-8")
            agent = SimpleNamespace(mira_context_factory=lambda: object())
            app = make_app(workspace, agent=agent, plan_agent=agent)

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptBox)
                await app.submit_prompt(
                    PromptBox.Submitted(prompt, "/workflow__waiting value=1")
                )
                await wait_until(
                    lambda: any(bubble.task_views for bubble in app.query_one(ChatLog)._workflow_bubbles.values())
                )

                app._cancel_turn()
                await wait_until(lambda: app.turn_worker is None)
                await pilot.pause()

                await reveal_workflow_details(app, pilot)
                bubble = app.query_one(WorkflowTreeBubble)
                self.assertEqual(bubble.status, "CANCELLED")
                self.assertFalse(bubble.final_button.display)
                self.assertTrue(
                    all(
                        view.status == "CANCELLED"
                        for view in bubble.task_views.values()
                    )
                )
                self.assertFalse(app.query_one(SubagentsPanel)._records)
                self.assertFalse(app.busy)
                self.assertFalse(prompt.disabled)

    async def test_workflow_tree_opens_node_and_agent_inspectors(self) -> None:
        """Task text opens a summary; agent text opens the ordinary Inspector."""
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.workflow_started("demo-id", "demo")
            app.workflow_task_started(
                "task-1",
                "prepare",
                1,
                {
                    "topic": "isopods",
                    "details": SimpleNamespace(
                        path=Path("input.txt"),
                        values=[1, 2, 3],
                    ),
                },
                workflow_id="demo-id",
            )
            inspection_id = app.core_session._inspections.allocate_id("task-1")
            app.core_session._inspections.start(
                inspection_id,
                "workflow-demo-agent",
                "Run the demo.",
                inspection_type="subagent",
            )
            app.workflow_agent_started(
                "task-1",
                "workflow-demo-agent",
                inspection_id,
                task_input="Run the demo.",
                workflow_id="demo-id",
            )
            app.workflow_agent_finished(
                "task-1",
                "workflow-demo-agent",
                inspection_id,
                result="Agent summary",
                workflow_id="demo-id",
            )
            app.workflow_task_finished(
                "task-1",
                "prepare",
                1,
                result={
                    "brief": "ready",
                    "details": (Path("result.txt"), {4, 5}),
                },
                result_available=True,
                workflow_id="demo-id",
            )
            app.workflow_finished(
                "demo-id",
                final_state={"brief": "ready"},
                final_state_available=True,
            )
            await pilot.pause()

            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            view = bubble.task_views["task-1"]
            switcher = app.query_one(Workspace)
            bubble.post_message(WorkflowNodeSelected(view))
            await wait_until(lambda: app.focused is app.query_one(Inspector))
            self.assertEqual(switcher.active["main"], "inspector")
            inspector = app.query_one(Inspector)
            self.assertIs(app.focused, inspector)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))
            self.assertFalse(inspector.query_one("#inspector-log", ChatLog).has_focus)
            self.assertEqual(
                app.query_one(Inspector).title,
                "Inspector · workflow · prepare",
            )
            node_log = inspector.query_one("#inspector-log", ChatLog)
            value_bubbles = list(node_log.query(WorkflowValueBubble))
            self.assertEqual(len(value_bubbles), 2)
            self.assertEqual(
                [bubble.border_title for bubble in value_bubbles],
                ["Input state", "Result"],
            )
            value_text = [
                renderable_plain(bubble.query_one(".workflow-value-body", Static))
                for bubble in value_bubbles
            ]
            self.assertIn("isopods", value_text[0])
            self.assertIn("ready", value_text[1])
            agent_summaries = list(node_log.query(".message.subagent"))
            self.assertEqual(len(agent_summaries), 1)
            self.assertIn("Agent summary", renderable_plain(agent_summaries[0]))
            self.assertEqual(len(list(node_log.query(".workflow-value-copy"))), 2)
            self.assertFalse(list(agent_summaries[0].query(".workflow-value-copy")))
            self.assertTrue(
                all(
                    not button.has_focus
                    for button in node_log.query(".workflow-value-copy")
                )
            )

            await pilot.press("escape")
            await wait_until(lambda: switcher.active["main"] == "chat")
            self.assertEqual(switcher.active["main"], "chat")

            bubble.post_message(WorkflowNodeSelected(view))
            await wait_until(lambda: app.focused is inspector and inspector.workflow_task_id == view.task_id and switcher.active["main"] == "inspector")
            node_log = inspector.query_one("#inspector-log", ChatLog)
            value_bubbles = list(node_log.query(WorkflowValueBubble))

            app.copy_to_clipboard = Mock()  # type: ignore[method-assign]
            input_copy = value_bubbles[0].query_one(".workflow-value-copy", Button)
            result_copy = value_bubbles[1].query_one(".workflow-value-copy", Button)
            input_copy.press()
            await pilot.pause()
            input_text = app.copy_to_clipboard.call_args.args[0]
            self.assertIn("input.txt", input_text)
            self.assertIn("namespace", input_text)
            self.assertIn("3", input_text)
            self.assertEqual(str(input_copy.label), "Copied")
            self.assertEqual(str(result_copy.label), "Copy")

            result_copy.press()
            await pilot.pause()
            result_text = app.copy_to_clipboard.call_args.args[0]
            self.assertIn("result.txt", result_text)
            self.assertIn("5", result_text)
            self.assertEqual(app.copy_to_clipboard.call_count, 2)
            inspector.post_message(Inspector.Closed())
            await wait_until(lambda: switcher.active["main"] == "chat")
            self.assertEqual(switcher.active["main"], "chat")

            bubble.post_message(WorkflowAgentSelected(inspection_id))
            await wait_until(lambda: app.focused is inspector and inspector.inspection_id == inspection_id and switcher.active["main"] == "inspector")
            self.assertEqual(inspector.inspection_id, inspection_id)
            self.assertIs(app.focused, inspector)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))
            self.assertFalse(inspector.query_one("#inspector-log", ChatLog).has_focus)
            await pilot.press("escape")
            await wait_until(lambda: switcher.active["main"] == "chat")
            self.assertEqual(switcher.active["main"], "chat")

            panel = app.query_one(SubagentsPanel)
            app.subagent_started("general-purpose [new]", "inspect README", row_id="subagent-1")
            await pilot.pause()

            self.assertEqual(list(panel._records), ["subagent-1"])
            self.assertIn("subagents", subagent_title_plain(panel))
            self.assertNotIn("workflow", subagent_title_plain(panel))
            self.assertEqual(
                str(panel.query_one("#subagents-groups-label", Static).render()),
                "GROUPS",
            )
            self.assertEqual(
                str(panel.query_one("#subagents-task-heading", Static).render()),
                "TASK",
            )

    async def test_workflow_timers_advance_without_workflow_events(self) -> None:
        app = make_app()
        elapsed = 0

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            with patch(
                "ui.textual.widgets.workflow_bubble.elapsed_ms",
                side_effect=lambda *_args, **_kwargs: elapsed,
            ), patch(
                "ui.textual.widgets.tool_bubble.elapsed_ms",
                side_effect=lambda *_args, **_kwargs: elapsed,
            ):
                app.workflow_started("timer-id", "timer")
                app.workflow_task_started(
                    "timer-task",
                    "timer-task",
                    1,
                    {},
                    workflow_id="timer-id",
                )
                app.workflow_agent_started(
                    "timer-task",
                    "timer-agent",
                    "timer-agent-inspection",
                    workflow_id="timer-id",
                )
                await pilot.pause()
                await reveal_workflow_details(app, pilot)
                bubble = app.query_one(WorkflowTreeBubble)
                task = bubble.task_views["timer-task"]
                agent = bubble.agent_views["timer-agent-inspection"]
                task.last_elapsed_second = 0
                agent.last_elapsed_second = 0

                for second in (1, 2, 3):
                    elapsed = second * 1000
                    app._tick_animations()
                    await pilot.pause()
                    self.assertEqual(task.last_elapsed_second, second)
                    self.assertEqual(agent.last_elapsed_second, second)
                    rows = [
                        line
                        for line in compositor_widget_lines(
                            app,
                            bubble.workflow_tree,
                        )
                        if "timer-task" in line or "timer-agent" in line
                    ]
                    self.assertEqual(len(rows), 2, rows)
                    self.assertTrue(
                        all(f"00:0{second}" in row for row in rows),
                        rows,
                    )

                previous_rows = rows
                elapsed = 3500
                app._tick_animations()
                await pilot.pause()
                same_second_rows = [
                    line
                    for line in compositor_widget_lines(
                        app,
                        bubble.workflow_tree,
                    )
                    if "timer-task" in line or "timer-agent" in line
                ]
                self.assertNotEqual(same_second_rows, previous_rows)
                self.assertTrue(
                    all("00:03" in row for row in same_second_rows),
                    same_second_rows,
                )

    async def test_workflow_waiting_resumes_and_finishes_same_tree_node(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.workflow_started("hitl-id", "hitl")
            app.workflow_task_started(
                "approval-1", "approval", 2, None, workflow_id="hitl-id"
            )
            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            view = bubble.task_views["approval-1"]
            tree_node = view.tree_node
            view.started_at = 10.0

            with patch(
                "ui.textual.widgets.workflow_bubble.time.monotonic",
                return_value=15.0,
            ):
                app.workflow_task_waiting(
                    "approval-1", "approval", 2, workflow_id="hitl-id"
                )
            await pilot.pause()

            self.assertIs(view.tree_node, tree_node)
            self.assertEqual(view.status, "WAITING")
            self.assertTrue(tree_node.allow_expand)

            app.workflow_task_resumed(
                "approval-1", "approval", 2, workflow_id="hitl-id"
            )
            self.assertIs(view.tree_node, tree_node)
            self.assertEqual(view.status, "RUNNING")
            self.assertEqual(view.started_at, 10.0)

            with patch(
                "ui.textual.widgets.workflow_bubble.time.monotonic",
                return_value=25.0,
            ):
                app.workflow_task_finished(
                    "approval-1",
                    "approval",
                    2,
                    result=None,
                    result_available=True,
                    workflow_id="hitl-id",
                )
            await pilot.pause()

            self.assertIs(view.tree_node, tree_node)
            self.assertEqual(view.status, "DONE")
            self.assertEqual(view.duration_ms, 15_000)
            self.assertFalse(tree_node.allow_expand)
            self.assertFalse(app.query_one(SubagentsPanel)._records)

    async def test_parallel_tasks_keep_multiple_agent_leaves_and_inspections(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.workflow_started("parallel-id", "parallel")
            inspection_ids: list[str] = []
            for task_index in range(2):
                task_id = f"task-{task_index}"
                app.workflow_task_started(
                    task_id,
                    "analyse" if task_index == 0 else "verify",
                    1,
                    {"task": task_index},
                    workflow_id="parallel-id",
                )
                for agent_index in range(2):
                    inspection_id = app.core_session._inspections.allocate_id(
                        f"{task_id}-agent-{agent_index}"
                    )
                    inspection_ids.append(inspection_id)
                    app.core_session._inspections.start(
                        inspection_id,
                        f"agent-{agent_index}",
                        f"request {task_index}:{agent_index}",
                        inspection_type="subagent",
                    )
                    app.workflow_agent_started(
                        task_id,
                        f"agent-{agent_index}",
                        inspection_id,
                        task_input=f"request {task_index}:{agent_index}",
                        workflow_id="parallel-id",
                    )
                    app.workflow_agent_finished(
                        task_id,
                        f"agent-{agent_index}",
                        inspection_id,
                        result=f"response {task_index}:{agent_index}",
                        workflow_id="parallel-id",
                    )
            await pilot.pause()

            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            self.assertEqual(len(bubble.step_nodes), 1)
            self.assertEqual(len(bubble.task_views), 2)
            self.assertEqual(
                [len(view.agents) for view in bubble.task_views.values()],
                [2, 2],
            )
            self.assertTrue(
                all(view.status == "RUNNING" for view in bubble.task_views.values())
            )
            self.assertFalse(app.query_one(SubagentsPanel)._records)

            bubble.post_message(WorkflowAgentSelected(inspection_ids[2]))
            await pilot.pause()
            inspector = app.query_one(Inspector)
            self.assertEqual(inspector.inspection_id, inspection_ids[2])
            self.assertNotEqual(inspector.inspection_id, inspection_ids[0])

    async def test_workflow_tree_selection_and_space_keep_native_semantics(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.workflow_started("interaction-id", "interaction")
            app.workflow_task_started(
                "task-1", "analyse", 1, {"value": 1}, workflow_id="interaction-id"
            )
            app.workflow_agent_started(
                "task-1",
                "researcher",
                "inspection-1",
                task_input="research",
                workflow_id="interaction-id",
            )
            await pilot.pause()

            await reveal_workflow_details(app, pilot)
            bubble = app.query_one(WorkflowTreeBubble)
            tree = bubble.workflow_tree
            step_node = bubble.step_nodes[1]
            task_node = bubble.task_views["task-1"].tree_node
            assert task_node is not None
            self.assertFalse(tree.auto_expand)

            tree.select_node(step_node)
            tree.focus()
            await pilot.press("enter")
            await pilot.pause()
            self.assertTrue(step_node.is_expanded)
            self.assertEqual(
                app.query_one(Workspace).active["main"],
                "chat",
            )

            await pilot.press("space")
            await pilot.pause()
            self.assertFalse(step_node.is_expanded)
            await pilot.press("space")
            await pilot.pause()
            self.assertTrue(step_node.is_expanded)

            tree.select_node(task_node)
            was_expanded = task_node.is_expanded
            await pilot.press("enter")
            await pilot.pause()
            self.assertEqual(task_node.is_expanded, was_expanded)
            self.assertEqual(
                app.query_one(Workspace).active["main"],
                "inspector",
            )

    async def test_workflow_status_column_stays_aligned_after_resize(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.workflow_started("align-id", "alignment")
            app.workflow_task_started(
                "task-1",
                "a very long analysis node label",
                1,
                {},
                workflow_id="align-id",
            )
            app.workflow_agent_started(
                "task-1",
                "researcher",
                "align-agent",
                workflow_id="align-id",
            )
            app.workflow_agent_finished(
                "task-1",
                "researcher",
                "align-agent",
                result="done",
                workflow_id="align-id",
            )
            app.workflow_task_finished(
                "task-1",
                "analyse",
                1,
                result={},
                result_available=True,
                workflow_id="align-id",
            )
            await pilot.pause()

            for width in (160, 120):
                await pilot.resize_terminal(width, 30)
                await pilot.pause()
                lines = [
                    line
                    for line in compositor_plain(app).splitlines()
                    if "Completed in" in line
                ]
                self.assertGreaterEqual(len(lines), 2)
                self.assertEqual(
                    len({line.index("Completed in") for line in lines}),
                    1,
                    lines,
                )
    def test_workflow_demo_command_stays_hidden(self) -> None:
        """The internal demo command must not become a discoverable public command."""
        self.assertNotIn("/workflow-demo", dict(command_help_entries()))
        self.assertEqual(native_command_items("workflow-demo"), [])
        self.assertNotIn("/workflow-demo-phase2", dict(command_help_entries()))
        self.assertEqual(native_command_items("workflow-demo-phase2"), [])

    async def test_subagent_panel_uses_native_collapsible_without_ctrl_g(self) -> None:
        """The panel should use Textual's native collapsible interaction."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "inspect README")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            collapsible = panel.query_one("#subagents-collapsible", Collapsible)
            close = panel.query_one("#subagents-panel-close", Button)
            self.assertIsNone(close.tooltip)
            self.assertIn("▼", renderable_plain(collapsible._title))
            self.assertEqual(str(close.label), "x")
            self.assertFalse(close.display)
            self.assertFalse(any(binding.key == "ctrl+g" for binding in app.BINDINGS))

            await pilot.click("#subagents-collapsible > CollapsibleTitle")
            await pilot.pause()
            self.assertTrue(collapsible.collapsed)
            self.assertIn("▶", renderable_plain(collapsible._title))
            self.assertEqual(panel.region.bottom, app.query_one("#autocomplete-input").region.y)
            first_header = subagent_title_plain(panel)
            panel.tick()
            await pilot.pause()
            second_header = subagent_title_plain(panel)
            self.assertNotEqual(first_header[0], second_header[0])
            self.assertIn("subagents", second_header)

            app.subagent_started("general-purpose [two]", "inspect pyproject")
            await pilot.pause()
            self.assertTrue(collapsible.collapsed)

            await pilot.click("#subagents-collapsible > CollapsibleTitle")
            await pilot.pause()
            self.assertFalse(collapsible.collapsed)

            app.subagent_finished("general-purpose [one]", "README summary")
            app.subagent_finished("general-purpose [two]", "pyproject summary")
            await pilot.pause()
            self.assertTrue(close.display)
            close_cell = panel.query_one("#subagents-close-cell")
            self.assertEqual(collapsible._title.region.y, close_cell.region.y)
            self.assertEqual(collapsible._title.region.bottom, close_cell.region.bottom)
            self.assertEqual(collapsible._title.region.x, panel.content_region.x)
            self.assertEqual(collapsible._title.region.right, close_cell.region.x)
            self.assertEqual(close_cell.region.right, panel.content_region.right)

    async def test_subagent_panel_keeps_fixed_columns_across_terminal_widths(self) -> None:
        """Task truncation should preserve one-line status and time columns."""
        identity = "general-purpose [persimmon-sparrow]"
        long_hint = "Inspect README and explain " + "every relevant architecture detail " * 8
        app = make_app()

        async with app.run_test(size=(160, 24)) as pilot:
            await pilot.pause()

            app.eval_subagent_started(identity, long_hint, eval_id="eval-a", row_id="row-a")
            app.eval_subagent_started(
                "general-purpose [second-runner]",
                long_hint,
                eval_id="eval-a",
                row_id="row-b",
            )
            await pilot.pause()

            for width in (160, 100, 50):
                with self.subTest(width=width):
                    if width != 160:
                        await pilot.resize_terminal(width, 24)
                    await pilot.pause()

                    panel = app.query_one(SubagentsPanel)
                    table = panel.query_one("#subagents-tasks", DataTable)
                    self.assertIn("Group 1", option_list_plain(panel.query_one("#subagents-groups", OptionList)))
                    self.assertEqual(table.cell_padding, 1)
                    self.assertEqual(table.ordered_columns[1].width, STATUS_COL - 2 * table.cell_padding)
                    self.assertEqual(table.ordered_columns[2].width, TIME_COL - 2 * table.cell_padding)

                    for row_key in table.rows:
                        task_cell, status_cell, time_cell = table.get_row(row_key)
                        self.assertEqual(status_cell.plain, "RUNNING")
                        self.assertTrue(time_cell.plain.endswith("s"))
                        self.assertEqual(time_cell.justify, "center")
                        marker = "..." if table.ordered_columns[0].width >= 6 else "."
                        self.assertTrue(task_cell.plain.rstrip().endswith(marker))
                        self.assertLessEqual(cell_len(task_cell.plain), table.ordered_columns[0].width)

    async def test_subagent_task_text_expands_when_terminal_widens(self) -> None:
        """A wider task column should reveal text hidden at a narrow width."""
        task = "Inspect the implementation carefully and include the unique responsive tail marker"
        app = make_app()

        async with app.run_test(size=(70, 24)) as pilot:
            await pilot.pause()
            app.subagent_started("general-purpose [responsive]", task)
            await pilot.pause()

            table = app.query_one(SubagentsPanel).query_one("#subagents-tasks", DataTable)
            narrow = visual_plain(table.get_row_at(0)[0])
            self.assertNotIn("responsive tail marker", narrow)

            await pilot.resize_terminal(180, 24)
            await pilot.pause()
            wide = visual_plain(table.get_row_at(0)[0])

            self.assertGreater(table.ordered_columns[0].width, 100)
            self.assertIn("responsive tail marker", wide)

    async def test_subagent_panel_caps_height_with_internal_scrolling(self) -> None:
        """The expanded body should show five task rows and scroll overflow."""
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            for index in range(14):
                app.eval_subagent_started(
                    f"general-purpose [task-{index}]",
                    f"inspect item {index}",
                    eval_id="eval-large",
                    row_id=f"row-{index}",
                )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            body = panel.query_one("#subagents-panel-body")
            table = panel.query_one("#subagents-tasks", DataTable)
            task_header = panel.query_one("#subagents-tasks-header")

            self.assertEqual(body.styles.height.value, PANEL_BODY_ROWS)
            self.assertEqual(table.region.height, 5)
            self.assertGreater(table.max_scroll_y, 0)
            self.assertEqual(len(table.rows), 14)
            self.assertFalse(table.show_header)
            self.assertEqual(table.region.y, task_header.region.bottom)
            self.assertEqual(table.vertical_scrollbar.region.y, table.region.y)

            for index in range(1, 10):
                app.eval_subagent_started(
                    f"general-purpose [group-{index}]",
                    f"inspect group {index}",
                    eval_id=f"eval-{index}",
                    row_id=f"group-row-{index}",
                )
            await pilot.pause()

            groups = panel.query_one("#subagents-groups", OptionList)
            groups_label = panel.query_one("#subagents-groups-label")
            self.assertGreater(groups.max_scroll_y, 0)
            self.assertEqual(groups.region.y, groups_label.region.bottom)
            self.assertEqual(groups.vertical_scrollbar.region.y, groups.region.y)

    async def test_subagent_panel_starts_at_fixed_five_task_row_height(self) -> None:
        """Small workloads should still reserve five task rows plus the header."""
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.subagent_started("general-purpose [one]", "inspect README")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            body = panel.query_one("#subagents-panel-body")
            title = panel.query_one("#subagents-collapsible", Collapsible)._title
            close_cell = panel.query_one("#subagents-close-cell")

            self.assertEqual(body.styles.height.value, PANEL_BODY_ROWS)
            self.assertEqual(panel.query_one("#subagents-tasks", DataTable).region.height, 5)
            self.assertEqual(title.styles.border_bottom, title.styles.border_top)
            self.assertEqual(title.styles.border_left, title.styles.border_top)
            self.assertEqual(close_cell.styles.border_top, title.styles.border_top)
            self.assertEqual(close_cell.styles.border_bottom, title.styles.border_top)
            self.assertEqual(close_cell.styles.border_right, title.styles.border_top)
            self.assertEqual(panel.styles.border_left[0], "")
            self.assertEqual(panel.styles.border_right[0], "")
            await pilot.hover("#subagents-collapsible > CollapsibleTitle")
            await pilot.pause()
            self.assertEqual(title.styles.background.a, 0)

    async def test_subagent_panel_styles_identity_with_purple_type_colour(self) -> None:
        """The subagent type and coolname should use MIRA's purple identity colour."""
        identity = "general-purpose [persimmon-sparrow]"
        text = Text()
        append_task_cell(text, SubagentRecord(key="one", name=identity, hint="inspect README"), 80)
        start = text.plain.index(identity)
        end = start + len(identity)
        matching = [
            span for span in text.spans if span.start <= start and span.end >= end and "#B7A4E8" in str(span.style).upper()
        ]

        self.assertTrue(matching)

    def test_subagent_task_status_colour_does_not_tint_task_text(self) -> None:
        """Status colour should stay on the icon and word; task prose inherits MIRA white."""
        panel = SubagentsPanel()
        for value, colour in (
            ("RUNNING", "yellow"),
            ("WAITING", "cyan"),
            ("DONE", "green"),
            ("ERROR", "red"),
            ("CANCELLED", "yellow"),
        ):
            with self.subTest(status=value):
                record = SubagentRecord(
                    key="one",
                    name="general-purpose [one]",
                    hint="inspect README",
                    status=value,
                )
                task, status, _ = panel._row_cells(record, 80)

                self.assertIn(colour, str(task.spans[0].style))
                self.assertIn(colour, str(status.style))
                hint_start = task.plain.index("inspect README")
                self.assertFalse(
                    [
                        span
                        for span in task.spans
                        if span.start <= hint_start < span.end
                        and any(
                            status_colour in str(span.style)
                            for status_colour in ("yellow", "cyan", "green", "red")
                        )
                    ]
                )

    def test_subagent_task_truncation_uses_terminal_cell_width(self) -> None:
        """Wide task characters should retain exact table width and ellipsis."""
        value = truncate_cells("任务说明 with extra detail", 12)

        self.assertEqual(cell_len(value), 12)
        self.assertTrue(value.endswith("..."))

    def test_dynamic_subagent_truncated_fallback_label_keeps_full_task(self) -> None:
        """A capped event label should not discard task text needed at wide widths."""
        panel = SubagentsPanel()
        task = "Write a high-quality haiku about pancakes. A haiku is a 3-line poem."

        panel.start_subagent(
            "general-purpose [haiku]",
            task,
            eval_id="eval-haiku",
            row_id="row-haiku",
            label=task[:60],
        )

        self.assertEqual(panel._records["row-haiku"].hint, task)

    def test_normal_subagent_keeps_task_for_width_aware_truncation(self) -> None:
        """An ordinary task row should retain text until the table renders it."""
        panel = SubagentsPanel()
        task = "Write a high-quality haiku about pancakes. A haiku is a 3-line poem."

        panel.start_subagent("general-purpose [haiku]", task)

        record = panel._record_for_name("general-purpose [haiku]")
        self.assertIsNotNone(record)
        self.assertEqual(record.hint, task)

    def test_subagent_group_status_icons_have_status_colours(self) -> None:
        """Group status icons should mirror task-row status colours."""
        self.assertEqual(group_status_icon(done=1, total=1, failed=0, cancelled=0), ("v", "bold green"))
        self.assertEqual(group_status_icon(done=1, total=1, failed=1, cancelled=0), ("x", "bold red"))
        self.assertEqual(group_status_icon(done=1, total=1, failed=0, cancelled=1), ("-", "bold yellow"))
        self.assertEqual(group_status_icon(done=0, total=1, failed=0, cancelled=0), ("*", "bold yellow"))

    def test_subagent_group_time_spans_staggered_rows_and_freezes_on_completion(self) -> None:
        """Group time should span the whole batch instead of using the longest row."""
        panel = SubagentsPanel()

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            panel.start_subagent("general-purpose [one]", "first", eval_id="eval-a", row_id="row-a")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=25.0):
            panel.finish_subagent(
                "general-purpose [one]",
                eval_id="eval-a",
                row_id="row-a",
                duration_ms=15_000,
            )
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=26.0):
            panel.start_subagent("general-purpose [two]", "second", eval_id="eval-a", row_id="row-b")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=30.0):
            self.assertIn("Group 1 1/2  20.0s", subagent_groups_plain(panel))

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=40.0):
            panel.finish_subagent(
                "general-purpose [two]",
                eval_id="eval-a",
                row_id="row-b",
                duration_ms=14_000,
            )
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=100.0):
            self.assertIn("Group 1 2/2  30.0s", subagent_groups_plain(panel))

        self.assertEqual(panel._records["row-a"].elapsed_seconds(), 15.0)
        self.assertEqual(panel._records["row-b"].elapsed_seconds(), 14.0)

    def test_subagent_group_time_does_not_sum_concurrent_row_durations(self) -> None:
        """Concurrent row runtimes should collapse to their shared wall-clock span."""
        panel = SubagentsPanel()

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            panel.start_subagent("general-purpose [one]", "first", eval_id="eval-a", row_id="row-a")
            panel.start_subagent("general-purpose [two]", "second", eval_id="eval-a", row_id="row-b")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=20.0):
            panel.finish_subagent("general-purpose [one]", eval_id="eval-a", row_id="row-a", duration_ms=10_000)
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=22.0):
            panel.finish_subagent("general-purpose [two]", eval_id="eval-a", row_id="row-b", duration_ms=12_000)

        self.assertIn("Group 1 2/2  12.0s", subagent_groups_plain(panel))

    def test_subagent_group_time_freezes_for_error_and_cancel_and_resets_for_retry(self) -> None:
        """Terminal groups should stop ticking, and a reused retry group should start fresh."""
        error_panel = SubagentsPanel()
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            error_panel.start_subagent("general-purpose [error]", "fail", eval_id="eval-error", row_id="row-error")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=15.0):
            error_panel.finish_subagent(
                "general-purpose [error]",
                "failed",
                eval_id="eval-error",
                row_id="row-error",
                status="ERROR",
            )
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=100.0):
            self.assertIn("Group 1 1/1  5.0s", subagent_groups_plain(error_panel))

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=100.0):
            error_panel.start_subagent("general-purpose [retry]", "retry", eval_id="eval-retry", row_id="row-retry")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=105.0):
            retry_groups = subagent_groups_plain(error_panel)
        self.assertIn("Group 1 0/1  5.0s", retry_groups)
        self.assertNotIn("Group 2", retry_groups)

        cancelled_panel = SubagentsPanel()
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=30.0):
            cancelled_panel.start_subagent(
                "general-purpose [cancelled]",
                "cancel",
                eval_id="eval-cancelled",
                row_id="row-cancelled",
            )
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=37.0):
            cancelled_panel.cancel_running()
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=80.0):
            self.assertIn("Group 1 1/1  7.0s", subagent_groups_plain(cancelled_panel))

    def test_eval_group_completion_reconciles_only_matching_orphans(self) -> None:
        """A parent eval completion should freeze only its own unfinished rows."""
        panel = SubagentsPanel()
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            panel.start_subagent("general-purpose [a-one]", "one", eval_id="eval-a", row_id="a-one")
            panel.start_subagent("general-purpose [a-two]", "two", eval_id="eval-a", row_id="a-two")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=11.0):
            panel.start_subagent("general-purpose [b-one]", "other", eval_id="eval-b", row_id="b-one")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=12.0):
            panel.finish_subagent("general-purpose [a-one]", eval_id="eval-a", row_id="a-one")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=15.0):
            panel.finish_eval_group("eval-a")

        self.assertEqual(panel._records["a-one"].status, "DONE")
        self.assertEqual(panel._records["a-two"].status, "CANCELLED")
        self.assertEqual(panel._records["b-one"].status, "RUNNING")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=100.0):
            groups = subagent_groups_plain(panel)
        self.assertIn("Group 1 2/2  5.0s", groups)
        self.assertIn("Group 2 0/1  1m29s", groups)

    def test_terminal_eval_handles_late_events_and_retired_retry_events(self) -> None:
        """Late lifecycle events should refine fallbacks without corrupting a retry."""
        panel = SubagentsPanel()
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=5.0):
            panel.finish_eval_group("eval-old", failed=True)
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            panel.start_subagent("general-purpose [old]", "late start", eval_id="eval-old", row_id="old")

        self.assertEqual(panel._records["old"].status, "CANCELLED")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=20.0):
            panel.finish_subagent(
                "general-purpose [old]",
                eval_id="eval-old",
                row_id="old",
                duration_ms=2_500,
            )
        self.assertEqual(panel._records["old"].status, "DONE")
        self.assertEqual(panel._records["old"].finished_at, 12.5)

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=30.0):
            panel.start_subagent("general-purpose [retry]", "retry", eval_id="eval-retry", row_id="retry")
        panel.finish_subagent(
            "general-purpose [old]",
            "late failure",
            eval_id="eval-old",
            row_id="old-error",
            status="ERROR",
        )

        self.assertEqual(list(panel._records), ["retry"])
        self.assertEqual(panel._records["retry"].status, "RUNNING")

    def test_mixed_panel_tasks_group_uses_batch_wall_time(self) -> None:
        """The regular Tasks aggregate should use the same first-start-to-last-finish clock."""
        panel = SubagentsPanel()

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
            panel.start_subagent("general-purpose [regular]", "regular")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=20.0):
            panel.start_subagent("general-purpose [eval]", "eval", eval_id="eval-a", row_id="row-eval")
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=30.0):
            groups = subagent_groups_plain(panel)
        self.assertIn("Tasks 0/1  20.0s", groups)
        self.assertIn("Group 1 0/1  10.0s", groups)

        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=40.0):
            panel.finish_subagent("general-purpose [regular]", duration_ms=30_000)
        with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=80.0):
            self.assertIn("Tasks 1/1  30.0s", subagent_groups_plain(panel))

    def test_subagent_group_status_spans_colour_only_the_icon(self) -> None:
        """The left group list should colour v/x/- without tinting labels."""
        panel = SubagentsPanel()
        panel.start_subagent("general-purpose [done]", "done", eval_id="eval-done", row_id="done")
        panel.start_subagent("general-purpose [error]", "error", eval_id="eval-error", row_id="error")
        panel.start_subagent("general-purpose [cancelled]", "cancelled", eval_id="eval-cancelled", row_id="cancelled")
        panel.finish_subagent("general-purpose [done]", eval_id="eval-done", row_id="done")
        panel.finish_subagent(
            "general-purpose [error]",
            "failed",
            eval_id="eval-error",
            row_id="error",
            status="ERROR",
        )
        panel.finish_subagent(
            "general-purpose [cancelled]",
            "cancelled",
            eval_id="eval-cancelled",
            row_id="cancelled",
            status="CANCELLED",
        )

        prompts = [panel._group_prompt(group_key) for group_key in panel._display_group_keys()]
        text = Text("\n").join(prompts)

        self.assert_styled_char(prompts[0], "v", "bold green")
        self.assert_styled_char(prompts[1], "x", "bold red")
        self.assert_styled_char(prompts[2], "-", "bold yellow")
        self.assertFalse(
            [
                span
                for span in text.spans
                if "Group" in text.plain[span.start : span.end] and any(color in str(span.style) for color in ("green", "red", "yellow"))
            ]
        )

    async def test_repeated_unsuffixed_subagent_errors_update_matching_blocks(self) -> None:
        """Error-like subagent output should finish only the matching active bubble."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose", "inspect README")
            app.subagent_started("general-purpose", "inspect pyproject")
            await pilot.pause()
            blocks = [block for block in app.query_one(ChatLog).children if "subagent" in block.classes]

            app.subagent_finished("general-purpose", "error: subagent_type: Field required")
            await pilot.pause()
            first = renderable_plain(blocks[0])
            second = renderable_plain(blocks[1])

            self.assertIn("DONE", first)
            self.assertIn("error: subagent_type: Field required", first)
            self.assertIn("RUNNING", second)
            self.assertNotIn("subagent_type: Field required", second)

            app.subagent_finished("general-purpose", "pyproject summary")
            await pilot.pause()
            second_done = renderable_plain(blocks[1])

            self.assertIn("DONE", second_done)
            self.assertIn("pyproject summary", second_done)

    async def test_subagent_panel_collapses_closes_and_reopens_for_new_activity(self) -> None:
        """Completed panel state should collapse on the next prompt and reset on new work."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "inspect README")
            app.subagent_finished("general-purpose [one]", "README summary")
            app.stop_subagent_live()
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            self.assertTrue(panel.display)
            collapsible = panel.query_one("#subagents-collapsible", Collapsible)
            self.assertFalse(collapsible.collapsed)

            panel.prepare_turn()
            await pilot.pause()
            self.assertTrue(panel.display)
            self.assertTrue(collapsible.collapsed)

            panel.close()
            await pilot.pause()
            self.assertFalse(panel.display)

            app.start_subagent_live()
            app.subagent_started("general-purpose [two]", "py")
            await pilot.pause()

            rendered = data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            self.assertTrue(panel.display)
            self.assertFalse(collapsible.collapsed)
            self.assertIn("py", rendered)
            self.assertNotIn("inspect README", rendered)

    async def test_closed_eval_panel_reopens_without_closing_textual_widget(self) -> None:
        """Dismissing completed eval rows must not trip Textual's internal closed state."""
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.eval_subagent_started(
                "general-purpose [first]",
                "first eval task",
                eval_id="eval-first",
                row_id="row-first",
            )
            app.eval_subagent_finished(
                "general-purpose [first]",
                eval_id="eval-first",
                row_id="row-first",
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            first_rows = list(panel._records)
            await pilot.click("#subagents-panel-close")
            await pilot.pause()
            self.assertFalse(panel.display)
            self.assertFalse(panel._closed)
            self.assertIs(app.query_one(SubagentsPanel), panel)
            self.assertIsInstance(app.query_one(ChatLog), ChatLog)

            app.eval_subagent_started(
                "general-purpose [second]",
                "second eval task",
                eval_id="eval-second",
                row_id="row-second",
            )
            await pilot.pause()

            self.assertTrue(panel.display)
            self.assertFalse(panel.query_one("#subagents-collapsible", Collapsible).collapsed)
            self.assertEqual(list(panel._records), [*first_rows, "row-second"])
            groups = option_list_plain(panel.query_one("#subagents-groups", OptionList))
            self.assertIn("Group 1", groups)
            self.assertIn("Group 2", groups)
            self.assertEqual(
                [key.value for key in panel.query_one("#subagents-tasks", DataTable).rows],
                ["row-second"],
            )

    async def test_eval_subagents_are_grouped_without_showing_eval_ids(self) -> None:
        """Eval-created subagents should use user-facing group labels."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()

            app.eval_subagent_started(
                "general-purpose [haiku 1]",
                "Generate haiku 1",
                eval_id="eval-round-a",
                row_id="task-a",
                model="claude-haiku",
            )
            app.eval_subagent_finished(
                "general-purpose [haiku 1]",
                eval_id="eval-round-a",
                row_id="task-a",
                duration_ms=1500,
            )
            app.eval_subagent_started(
                "general-purpose [final]",
                "judge",
                eval_id="eval-round-b",
                row_id="task-b",
                model="claude-haiku",
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            await wait_until(
                lambda: "judge"
                in data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            )
            header = subagent_title_plain(panel)
            groups = option_list_plain(panel.query_one("#subagents-groups", OptionList))
            tasks = data_table_plain(panel.query_one("#subagents-tasks", DataTable))

            self.assertIn("dynamic subagents", header)
            self.assertIn("2 groups", header)
            self.assertIn("Group 1", groups)
            self.assertIn("Group 2", groups)
            self.assertIn("RUNNING", tasks)
            self.assertIn("general-purpose [", tasks)
            self.assertIn("judge", tasks)
            self.assertNotIn("MODEL", tasks)
            self.assertNotIn("claude-haiku", tasks)
            self.assertNotIn("final]", tasks)
            self.assertNotIn("eval-round", groups)
            self.assertNotIn("eval-round", tasks)

    async def test_eval_subagent_failure_retry_reuses_group(self) -> None:
        """A failed eval batch retry should reuse the same user-facing group."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()

            app.eval_subagent_started(
                "general-purpose [draft]",
                "write long story description that should not become identity",
                eval_id="eval-failed",
                row_id="row-a",
                label="draft",
            )
            app.eval_subagent_cancelled(
                "general-purpose [draft]",
                "tool failed",
                eval_id="eval-failed",
                row_id="row-a",
            )
            app.eval_subagent_started(
                "general-purpose [retry]",
                "write long story description that should not become identity",
                eval_id="eval-retry",
                row_id="row-b",
                label="retry",
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            await wait_until(
                lambda: "retry"
                in data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            )
            groups = option_list_plain(panel.query_one("#subagents-groups", OptionList))
            tasks = data_table_plain(panel.query_one("#subagents-tasks", DataTable))

            self.assertIn("Group 1", groups)
            self.assertNotIn("Group 2", groups)
            self.assertIn("retry", tasks)
            self.assertNotIn("draft]", tasks)
            self.assertNotIn("eval-", groups)
            self.assertNotIn("eval-", tasks)

    async def test_failed_eval_reconciles_orphans_and_enables_close(self) -> None:
        """A failed parent eval should cancel orphan rows and unlock the panel."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()
            app.tool_call("eval", {"code": "Promise.all(...)"}, call_id="eval-failed")
            with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=10.0):
                for index in range(8):
                    app.eval_subagent_started(
                        f"general-purpose [task-{index}]",
                        f"task {index}",
                        eval_id="eval-failed",
                        row_id=f"row-{index}",
                    )
            with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=15.0):
                app.eval_subagent_cancelled(
                    "general-purpose [task-0]",
                    "context size exceeded",
                    eval_id="eval-failed",
                    row_id="row-0",
                )
            with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=20.0):
                app.completed_tool_error("eval", "context size exceeded", call_id="eval-failed")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            statuses = [record.status for record in panel._records.values()]
            header = subagent_title_plain(panel)
            tasks = data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            close = panel.query_one("#subagents-panel-close", Button)

            self.assertEqual(statuses.count("ERROR"), 1)
            self.assertEqual(statuses.count("CANCELLED"), 7)
            self.assertNotIn("RUNNING", tasks)
            self.assertIn("8/8 done", header)
            self.assertIn("1 failed", header)
            self.assertIn("7 cancelled", header)
            self.assertTrue(close.display)
            with patch("ui.textual.widgets.subagent_panel.time.monotonic", return_value=100.0):
                self.assertIn("Group 1 8/8  10.0s", subagent_groups_plain(panel))

            panel.close()
            await pilot.pause()
            self.assertFalse(panel.display)

    async def test_only_eval_tool_completion_reconciles_panel_group(self) -> None:
        """Unrelated tools should not finish eval rows; recovered eval results should."""
        app = make_app()

        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.eval_subagent_started(
                "general-purpose [worker]",
                "work",
                eval_id="eval-worker",
                row_id="worker",
            )
            app.completed_tool_result("read_file", "done", call_id="eval-worker")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            self.assertEqual(panel._records["worker"].status, "RUNNING")

            app.recovered_tool_result("eval", "done", call_id="eval-worker")
            await pilot.pause()
            self.assertEqual(panel._records["worker"].status, "CANCELLED")
            self.assertTrue(panel.query_one("#subagents-panel-close", Button).display)

    async def test_mixed_regular_and_eval_subagents_share_panel_sections(self) -> None:
        """Mixed workflows should show regular tasks plus eval groups in one panel."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "inspect README")
            app.eval_subagent_started(
                "general-purpose [judge]",
                "judge README summary",
                eval_id="eval-judge",
                row_id="judge-a",
                label="judge",
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            header = subagent_title_plain(panel)
            groups = option_list_plain(panel.query_one("#subagents-groups", OptionList))

            self.assertIn("subagents", header)
            self.assertNotIn("dynamic subagents", header)
            self.assertIn("Tasks", groups)
            self.assertIn("Group 1", groups)

    async def test_subagent_group_list_click_selects_visible_group_rows(self) -> None:
        """Clicking the left group list should switch the visible task table."""
        app = make_app()

        async with app.run_test(size=(160, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [regular]", "inspect README")
            app.eval_subagent_started(
                "general-purpose [judge]",
                "judge README summary",
                eval_id="eval-judge",
                row_id="judge-a",
                label="judge",
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            groups_widget = panel.query_one("#subagents-groups", OptionList)
            tasks_widget = panel.query_one("#subagents-tasks", DataTable)
            self.assertEqual([key.value for key in tasks_widget.rows], ["judge-a"])
            self.assertTrue(visual_plain(groups_widget.get_option_at_index(1).prompt).startswith("> "))
            self.assertEqual(panel.query_one("#subagents-groups-label").styles.text_align, "left")

            with patch.object(panel, "_refresh", wraps=panel._refresh) as full_refresh:
                await pilot.click("#subagents-groups", offset=(1, 0))
                await pilot.pause()
                full_refresh.assert_not_called()
            self.assertEqual([key.value for key in tasks_widget.rows], ["general-purpose [regular]"])
            self.assertTrue(visual_plain(groups_widget.get_option_at_index(0).prompt).startswith("> "))
            self.assertTrue(visual_plain(groups_widget.get_option_at_index(1).prompt).startswith("  "))

            await pilot.click("#subagents-groups", offset=(1, 1))
            await pilot.pause()
            self.assertEqual([key.value for key in tasks_widget.rows], ["judge-a"])

    async def test_live_subagent_panel_marks_running_rows_cancelled(self) -> None:
        """Cancelling a live turn should stop panel spinners and mark rows terminal."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.start_subagent_live()
            app.subagent_started("general-purpose [one]", "look for dead code")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            running = data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            self.assertIn("RUNNING", running)

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()

            cancelled = data_table_plain(panel.query_one("#subagents-tasks", DataTable))
            self.assertIn("CANCELLED", cancelled)
            self.assertNotIn("RUNNING", cancelled)
            self.assertFalse(panel.has_running_subagents())

            panel.tick()
            await pilot.pause()
            self.assertEqual(data_table_plain(panel.query_one("#subagents-tasks", DataTable)), cancelled)

    async def test_cancelled_subagent_blocks_stop_animating(self) -> None:
        """Cancelling a turn should leave active subagents in a terminal state."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            app.subagent_started("general-purpose", "look for dead code")
            await pilot.pause()
            block = app.query_one(ChatLog).children[-1]
            running = renderable_plain(block)
            self.assertIn("RUNNING", running)

            app.busy = True
            app.turn_worker = FakeWorker()
            app._cancel_turn()
            await pilot.pause()

            cancelled = renderable_plain(block)
            self.assertIn("CANCELLED", cancelled)
            self.assertNotIn("RUNNING", cancelled)
            self.assertFalse(app.query_one(ChatLog).has_running_subagents())

            app.query_one(ChatLog).tick_subagents()
            await pilot.pause()
            self.assertEqual(renderable_plain(block), cancelled)
            self.assertEqual(app.status_state, "cancelling")

    async def test_restore_session_with_subagent_output_keeps_single_subagent_block(self) -> None:
        """Persisted subagent output should restore inside the existing compact block."""
        session = {
            "id": "thread-subagent-output",
            "workspace": ".",
            "created_at": "2026-01-01T00:00:00+00:00",
            "turns": 1,
            "dashboard": {},
            "events": [
                {
                    "id": 1,
                    "type": "subagent",
                    "mode": "action",
                    "name": "general-purpose [one]",
                    "status": "DONE",
                    "task_input": "find dead code",
                    "output": "No dead code found.",
                }
            ],
        }
        app = make_app(session=session)

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            subagent_blocks = [block for block in app.query_one(ChatLog).children if "subagent" in block.classes]
            self.assertFalse(app.query_one(SubagentsPanel).display)
            self.assertEqual(len(subagent_blocks), 1)
            rendered = renderable_plain(subagent_blocks[0])
            self.assertIn("DONE", rendered)
            self.assertIn("No dead code found.", rendered)
            duplicate_blocks = [
                block
                for block in app.query_one(ChatLog).children
                if ("assistant" in block.classes or "tool-result" in block.classes)
                and "No dead code found." in renderable_plain(block)
            ]
            self.assertEqual(duplicate_blocks, [])

    async def test_ask_user_choice_and_open_text_flow(self) -> None:
        """ask_user should support both concrete choices and open-ended text."""
        app = make_app()
        choice_interrupt = {
            "type": "ask_user",
            "question": "Which path?",
            "options": ["Use A", "Use B", ASK_USER_OPEN_OPTION],
        }
        open_interrupt = {
            "type": "ask_user",
            "question": "What next?",
            "options": ["Use A", ASK_USER_OPEN_OPTION],
        }

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            choice_task = asyncio.create_task(app.ask_user(choice_interrupt))
            await pilot.pause()
            await pilot.press("2")
            self.assertEqual(await asyncio.wait_for(choice_task, timeout=2), "Use B")

            open_task = asyncio.create_task(app.ask_user(open_interrupt))
            await pilot.pause()
            await wait_until(lambda: len(list(app.query_one(PromptPanel).query(Button))) >= 2)
            buttons = list(app.query_one(PromptPanel).query(Button))
            self.assertTrue(str(buttons[-1].label).startswith("2 Provide alternative instructions"))
            await pilot.press("2")
            await pilot.pause()
            answer = app.query_one("#prompt-panel-input", Input)
            await wait_until(lambda: answer.has_focus)
            self.assertTrue(answer.has_focus)
            answer.value = "Try the safer patch"
            await pilot.press("enter")
            self.assertEqual(await asyncio.wait_for(open_task, timeout=2), "Try the safer patch")

    async def test_text_prompt_action_buttons_use_action_labels(self) -> None:
        """Freeform PromptPanel actions should use readable action labels."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app._prompt_text("Question", "Provide alternative instructions"))
            await pilot.pause()
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: len(list(panel.query(Button))) == 2)

            buttons = list(panel.query(Button))
            self.assertEqual([button.label.plain for button in buttons], ["Submit", "Cancel"])
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))

            app.query_one("#prompt-cancel", Button).press()
            self.assertIsNone(await asyncio.wait_for(task, timeout=2))

    async def test_ask_user_uses_vertical_buttons_and_preserves_question(self) -> None:
        """ask_user choices should be vertical buttons separate from the question text."""
        app = make_app()
        interrupt = {
            "type": "ask_user",
            "question": "Which path?\nPick one.",
            "options": ["Minimal change (Recommended)", "Focused refactor", "Planning only"],
        }

        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.ask_user(interrupt))
            await pilot.pause()
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: len(list(panel.query(Button))) == 4)
            await wait_until(lambda: all(row.region.height == 1 for row in panel.query(".prompt-panel-button-row")))

            message = renderable_plain(app.query_one("#prompt-panel-message", Static))
            buttons = list(panel.query(Button))
            rows = list(panel.query(".prompt-panel-button-row"))
            row_heights = {row.region.height for row in rows}

            self.assertEqual(message, "Which path?\nPick one.")
            self.assertNotIn("Minimal change", message)
            self.assertEqual(len(rows), 4)
            self.assertEqual(row_heights, {1})
            self.assertTrue(all(button.compact for button in buttons))
            self.assertTrue(all(not button.flat for button in buttons))
            self.assertTrue(all(str(button.label) for button in buttons))
            self.assertTrue(all(button.styles.content_align_horizontal == "left" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            self.assertTrue(buttons[0].has_focus)
            self.assertEqual(buttons[0].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
            self.assertEqual(buttons[0].styles.color, PROMPT_BUTTON_FOCUS_COLOR)
            self.assertTrue(all(button.region.width >= row.region.width - 2 for button, row in zip(buttons, rows)))
            self.assertTrue(str(buttons[-1].label).startswith("4 Provide alternative instructions"))

            await pilot.press("1")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "Minimal change (Recommended)")

    async def test_ask_user_large_choice_set_scrolls_and_remains_selectable(self) -> None:
        """ask_user should keep larger choice sets accessible in a vertical scroll area."""
        app = make_app()
        interrupt = {
            "type": "ask_user",
            "question": "Choose a target.",
            "options": [f"Target {index}" for index in range(1, 11)],
        }

        async with app.run_test(size=(100, 32)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.ask_user(interrupt))
            await pilot.pause()
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: not panel._reflow_running and len(panel.query(Button)) == 11)

            button_area = app.query_one("#prompt-panel-buttons", Vertical)
            rows = list(panel.query(".prompt-panel-button-row"))
            self.assertEqual(len(rows), 11)
            self.assertLessEqual(button_area.region.height, 4)

            await wait_until(lambda: not panel._reflow_running and len(panel.query(Button)) == 11 and list(panel.query(Button))[0].has_focus)
            for _ in range(9):
                await pilot.press("down")
                await pilot.pause()
            await pilot.press("enter")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "Target 10")

    async def test_ask_user_vertical_buttons_fit_narrow_and_truncate_long_labels(self) -> None:
        """ask_user should not overflow narrow prompts with long labels."""
        app = make_app()
        interrupt = {
            "type": "ask_user",
            "question": "What should be tested?",
            "options": [
                "Test database initialization and schema creation",
                "Test email ingestion without segmentation",
                "Test processing extraction and reporting",
            ],
        }

        async with app.run_test(size=(48, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app.ask_user(interrupt))
            await pilot.pause()
            panel = app.query_one(PromptPanel)
            # The initial rows can use the parent width before the panel is measured.
            await wait_until(
                lambda: not panel._reflow_running
                and panel._available_button_width() == (panel._last_button_width, True)
                and len(panel.query(Button)) == 4
            )
            await pilot.pause()
            buttons = list(panel.query(Button))
            rows = list(panel.query(".prompt-panel-button-row"))
            panel_right = panel.region.x + panel.region.width

            self.assertEqual(len(buttons), 4)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(button.region.x + button.region.width <= panel_right for button in buttons))
            self.assertTrue(all(row.region.height == 1 for row in rows))
            self.assertTrue(all(button.compact for button in buttons))
            self.assertTrue(all(not button.flat for button in buttons))
            self.assertTrue(all(str(button.label) for button in buttons))
            self.assertTrue(any(str(button.label).endswith("...") for button in buttons[:-1]))
            self.assertTrue(str(buttons[-1].label).startswith("4 Provide alternative"))

            await pilot.press("4")
            await pilot.pause()
            answer = app.query_one("#prompt-panel-input", Input)
            await wait_until(lambda: answer.has_focus)
            answer.value = "Run a shorter smoke test"
            await pilot.press("enter")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "Run a shorter smoke test")

    async def test_choice_prompt_buttons_wrap_in_narrow_viewports(self) -> None:
        """Shared choice dialogs should wrap options instead of hiding later buttons."""
        app = make_app()
        choices = [(str(index), f"{index} Option {index}") for index in range(1, 9)]

        async with app.run_test(size=(80, 40)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app._prompt_choice("Choices", "Pick one.", choices))
            await pilot.pause()

            panel = app.query_one(PromptPanel)
            await wait_until(lambda: len(list(panel.query(Button))) == len(choices))
            await wait_until(
                lambda: len({row.region.y for row in panel.query(".prompt-panel-button-row")}) > 1
            )
            await wait_until(lambda: all(row.region.height == 1 for row in panel.query(".prompt-panel-button-row")))
            await wait_until(
                lambda: list(panel.query(Button))[0].styles.background
                == PROMPT_BUTTON_FOCUS_BACKGROUND
            )
            await wait_until(lambda: all(button.region.right <= panel.region.right for button in panel.query(Button)))
            await wait_until(lambda: not panel._reflow_running and len(panel.query(Button)) == len(choices))
            rows = list(panel.query(".prompt-panel-button-row"))
            buttons = list(panel.query(Button))
            row_positions = {row.region.y for row in rows}
            panel_right = panel.region.x + panel.region.width
            self.assertGreater(len(rows), 1)
            self.assertGreater(len(row_positions), 1, [row.region for row in rows])
            self.assertEqual(str(buttons[-1].label), "8 Option 8")
            self.assertTrue(all(row.region.height == 1 for row in rows))
            self.assertTrue(all(button.compact for button in buttons))
            self.assertTrue(all(not button.flat for button in buttons))
            self.assertTrue(all(str(button.label) for button in buttons))
            self.assertTrue(all(button.styles.content_align_horizontal == "center" for button in buttons))
            self.assertTrue(all(button.styles.content_align_vertical == "middle" for button in buttons))
            self.assertEqual(buttons[0].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
            self.assertNotEqual(buttons[1].styles.background, PROMPT_BUTTON_FOCUS_BACKGROUND)
            self.assertTrue(
                all(button.region.x + button.region.width <= panel_right for button in buttons),
                {
                    "panel": panel.region,
                    "rows": [row.region for row in rows],
                    "buttons": [(button.region, str(button.label)) for button in buttons],
                },
            )

            await pilot.press("8")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "8")

    async def test_choice_prompt_reflows_to_use_wide_viewports(self) -> None:
        """Choice rows should be based on measured width, not a static row guess."""
        choices = [(str(index), f"{index} Option {index}") for index in range(1, 9)]

        async def row_count(width: int) -> int:
            app = make_app()
            async with app.run_test(size=(width, 40)) as pilot:
                await pilot.pause()
                task = asyncio.create_task(app._prompt_choice("Choices", "Pick one.", choices))
                await pilot.pause()
                panel = app.query_one(PromptPanel)
                await wait_until(lambda: len(list(panel.query(Button))) == len(choices))
                count = len(list(panel.query(".prompt-panel-button-row")))
                await pilot.press("8")
                self.assertEqual(await asyncio.wait_for(task, timeout=2), "8")
                return count

        narrow_rows = await row_count(80)
        wide_rows = await row_count(140)
        self.assertLess(wide_rows, narrow_rows)

    async def test_choice_prompt_ignores_unhandled_printable_keys(self) -> None:
        """Printable keys without choice shortcuts should not crash focused buttons."""
        app = make_app()

        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(
                app._prompt_choice(
                    "Cancel Turn?",
                    "MIRA is still working. Cancel this turn?",
                    [("y", "Yes (y)"), ("n", "No (n)")],
                )
            )
            await pilot.pause()
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: any(button.has_focus for button in panel.query(Button)))

            await pilot.press("right_square_bracket", "slash")
            await pilot.pause()

            self.assertTrue(panel.active)
            self.assertFalse(task.done())
            await pilot.press("n")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "n")

    async def test_wrapped_choice_prompt_down_arrow_moves_between_rows(self) -> None:
        """Arrow navigation should understand wrapped prompt button rows."""
        app = make_app()
        choices = [(letter, f"{letter} Choice") for letter in ("a", "b", "c", "d", "e", "f")]

        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()

            task = asyncio.create_task(app._prompt_choice("Choices", "Pick one.", choices))
            await pilot.pause()

            panel = app.query_one(PromptPanel)
            await wait_until(lambda: len(list(panel.query(Button))) == len(choices))
            await wait_until(lambda: any(button.has_focus for button in panel.query(Button)))
            await wait_until(lambda: not panel._reflow_running and len(panel._button_rows) >= 2)
            await pilot.pause(0.1)
            rows = list(panel.query(Horizontal))
            self.assertGreaterEqual(len(rows), 2)
            first_row_buttons = list(rows[0].query(Button))
            second_row_buttons = list(rows[1].query(Button))
            self.assertTrue(first_row_buttons[0].has_focus)

            target_id = second_row_buttons[0].id
            expected = str(second_row_buttons[0].label).split()[0]
            await pilot.pause(0.1)
            await pilot.press("down")
            await pilot.pause()
            await wait_until(lambda: panel.query_one("#" + target_id, Button).has_focus)
            rows = list(panel.query(Horizontal))
            second_row_buttons = list(rows[1].query(Button))
            self.assertTrue(second_row_buttons[0].has_focus)

            await pilot.press("enter")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), expected)
    async def test_pending_plan_close_commits_only_after_explicit_review(self) -> None:
        app = make_app()
        app.busy = True
        async with app.run_test(size=(100, 30)) as pilot:
            task = start_artifact_review(app, "plan", final_plan_interrupt())
            await wait_until(lambda: app._pending_artifact_review is not None)
            provisional = app._pending_artifact_review.artifact
            self.assertIsNone(current_plan(app.core_session.record))
            self.assertEqual(provisional["success_criteria"], "- The exact requested outcome is verified.")

            await app._handle_plan_action("close", str(provisional["id"]))
            decision = await asyncio.wait_for(task, timeout=2)
            self.assertEqual(decision["action"], "close")
            self.assertEqual(current_plan(app.core_session.record), provisional)
            self.assertIsNone(app._pending_artifact_review)
            app.busy = False
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".plan"))), 0)

    async def test_pending_plan_clear_preserves_previous_retained_plan(self) -> None:
        app = make_app()
        previous = plan_artifact(
            plan_id="plan-a",
            title="Plan A",
            objective="Keep A.",
            context_and_constraints="None.",
            key_changes=["Keep A."],
            test_plan=["Verify A."],
            assumptions=["None."],
            success_criteria="- A remains current.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            app.core_session.record["current_plan"] = previous
            app.core_session.record.setdefault("events", []).append(
                {"type": "plan", "plan": previous, "status": "proposed"}
            )
            app.busy = True
            task = start_artifact_review(app, "plan", final_plan_interrupt("Plan B"))
            await wait_until(lambda: app._pending_artifact_review is not None)
            provisional_id = str(app._pending_artifact_review.artifact["id"])
            await app._handle_plan_action("clear", provisional_id)
            self.assertEqual((await asyncio.wait_for(task, timeout=2))["action"], "clear")
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".plan"))), 0)

        self.assertEqual(current_plan(app.core_session.record)["id"], "plan-a")
        previous_event = next(event for event in app.core_session.record["events"] if event.get("plan", {}).get("id") == "plan-a")
        self.assertEqual(previous_event["status"], "proposed")

    async def test_pending_goal_clear_preserves_previous_retained_goal(self) -> None:
        app = make_app()
        previous = goal_artifact(
            goal_id="goal-a",
            title="Goal A",
            objective="Keep A.",
            success_criteria="- A remains current.",
            rubric_enabled=False,
            rubric_iterations=3,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            app.core_session.record["current_goal"] = previous
            app.core_session.record.setdefault("events", []).append(
                {"type": "goal", "goal": previous, "status": "proposed"}
            )
            app.busy = True
            task = start_artifact_review(app, "goal", final_goal_interrupt("Goal B"))
            await wait_until(lambda: app._pending_artifact_review is not None)
            provisional_id = str(app._pending_artifact_review.artifact["id"])
            await app._handle_goal_action("clear", provisional_id)
            self.assertEqual((await asyncio.wait_for(task, timeout=2))["action"], "clear")
            await pilot.pause()
            self.assertEqual(len(list(app.query_one(ChatLog).query(".goal"))), 0)

        self.assertEqual(current_goal(app.core_session.record)["id"], "goal-a")

    async def test_pending_revision_feedback_escape_keeps_same_review_unresolved(self) -> None:
        app = make_app()
        app.busy = True
        async with app.run_test(size=(100, 30)) as pilot:
            task = start_artifact_review(app, "plan", final_plan_interrupt())
            await wait_until(lambda: app._pending_artifact_review is not None)
            plan_id = str(app._pending_artifact_review.artifact["id"])
            revise = asyncio.create_task(app._handle_plan_action("revise", plan_id))
            await wait_until(lambda: app.query_one(PromptPanel).active)
            await wait_until(lambda: getattr(app.focused, "id", None) == "prompt-panel-input")
            await pilot.press("escape")
            await asyncio.wait_for(revise, timeout=2)
            self.assertFalse(task.done())
            self.assertTrue(app._pending_artifact_review.matches("plan", plan_id))

            with patch.object(app, "_prompt_text", return_value="Change the deliverable."):
                await app._handle_plan_action("revise", plan_id)
            decision = await asyncio.wait_for(task, timeout=2)
            self.assertEqual(decision["action"], "revise")
            self.assertEqual(decision["feedback"], "Change the deliverable.")
            self.assertIsNone(current_plan(app.core_session.record))

    async def test_tool_approval_escape_keeps_interrupt_pending(self) -> None:
        app = make_app()
        interrupt = {
            "action_requests": [{"name": "write_file", "args": {"file_path": "a.txt"}}],
            "review_configs": [
                {"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]}
            ],
        }
        async with app.run_test(size=(100, 30)) as pilot:
            task = asyncio.create_task(app.ask_approvals([interrupt]))
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: panel.active and panel.has_focus)
            await pilot.press("escape")
            await wait_until(lambda: panel.active)
            self.assertFalse(task.done())
            await wait_until(lambda: panel.has_focus)
            await pilot.press("a")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), [{"type": "allow_once"}])

    async def test_approval_edit_escape_returns_to_same_approval(self) -> None:
        app = make_app()
        interrupt = {
            "action_requests": [{"name": "write_file", "args": {"file_path": "a.txt"}}],
            "review_configs": [
                {"action_name": "write_file", "allowed_decisions": ["approve", "edit", "reject"]}
            ],
        }
        async with app.run_test(size=(100, 30)) as pilot:
            task = asyncio.create_task(app.ask_approvals([interrupt]))
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: panel.active and panel.has_focus)
            await pilot.press("e")
            await wait_until(lambda: getattr(app.focused, "id", None) == "prompt-panel-editor")
            await pilot.press("escape")
            await wait_until(lambda: panel.active and panel.has_focus)
            self.assertFalse(task.done())
            await pilot.press("r")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), [{"type": "reject_once"}])

    async def test_ask_user_escape_and_freeform_escape_keep_question_pending(self) -> None:
        app = make_app()
        interrupt = {"type": "ask_user", "question": "Choose.", "options": ["Use A"]}
        async with app.run_test(size=(100, 30)) as pilot:
            panel = app.query_one(PromptPanel)
            task = asyncio.create_task(app.ask_user(interrupt))
            await wait_until(lambda: panel.active and str(getattr(app.focused, "id", "")).startswith("prompt-choice"))
            await pilot.press("escape")
            await wait_until(lambda: panel.active and str(getattr(app.focused, "id", "")).startswith("prompt-choice"))
            self.assertFalse(task.done())

            await pilot.press("2")
            await wait_until(lambda: getattr(app.focused, "id", None) == "prompt-panel-input")
            await pilot.press("escape")
            await wait_until(lambda: panel.active and str(getattr(app.focused, "id", "")).startswith("prompt-choice"))
            self.assertFalse(task.done())
            await pilot.press("1")
            self.assertEqual(await asyncio.wait_for(task, timeout=2), "Use A")

    async def test_mcp_form_renders_supported_fields_and_returns_typed_values(self) -> None:
        app = make_app()
        interrupt = {
            "type": "mcp_elicitation",
            "tool_name": "dynamic_tool",
            "requests": [
                {
                    "key": "request-1",
                    "message": "Complete the requested fields.",
                    "mode": "form",
                    "requested_schema": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "title": "Display name",
                                "description": "The name shown to other users.",
                            },
                            "count": {"type": "integer", "title": "Count"},
                            "ratio": {"type": "number", "title": "Ratio"},
                            "enabled": {"type": "boolean", "title": "Enabled"},
                            "color": {
                                "type": "string",
                                "title": "Color",
                                "enum": ["red", "green"],
                            },
                            "scopes": {
                                "type": "array",
                                "title": "Scopes",
                                "items": {"type": "string", "enum": ["read", "write"]},
                            },
                        },
                        "required": ["name", "count", "ratio", "enabled", "color", "scopes"],
                    },
                }
            ],
        }

        async with app.run_test(size=(100, 40)):
            task = asyncio.create_task(app.answer_mcp_elicitation(interrupt))
            panel = app.query_one(PromptPanel)
            await wait_until(
                lambda: panel.active
                and len(panel.query(MCPElicitationForm)) == 1
                and len(panel.query(Button)) == 3
            )
            form = panel.query_one(MCPElicitationForm)
            await wait_until(lambda: getattr(app.focused, "id", None) == "mcp-form-field-0")

            labels = [renderable_plain(label) for label in form.query(".mcp-form-label")]
            self.assertEqual(labels[0], "Display name *")
            self.assertIn(
                "The name shown to other users.",
                renderable_plain(form.query_one(".mcp-form-description", Static)),
            )
            message = renderable_plain(panel.query_one("#prompt-panel-message", Static))
            self.assertEqual(message, "Complete the requested fields.")
            self.assertNotIn("properties", message)

            form.query_one("#mcp-form-field-0", Input).value = "Ada"
            form.query_one("#mcp-form-field-1", Input).value = "7"
            form.query_one("#mcp-form-field-2", Input).value = "2.5"
            form.query_one("#mcp-form-field-3", Checkbox).value = True
            form.query_one("#mcp-form-field-4", Select).value = "green"
            scopes = form.query_one("#mcp-form-field-5", SelectionList)
            scopes.select("read")
            scopes.select("write")
            panel.query_one("#prompt-mcp-accept", Button).press()

            self.assertEqual(
                await asyncio.wait_for(task, timeout=2),
                {
                    "responses": {
                        "request-1": {
                            "action": "accept",
                            "content": {
                                "name": "Ada",
                                "count": 7,
                                "ratio": 2.5,
                                "enabled": True,
                                "color": "green",
                                "scopes": ["read", "write"],
                            },
                        }
                    }
                },
            )

    async def test_mcp_form_validates_required_fields_before_accepting(self) -> None:
        app = make_app()
        interrupt = {
            "type": "mcp_elicitation",
            "requests": [
                {
                    "key": "required-input",
                    "message": "Enter a display name.",
                    "mode": "form",
                    "requested_schema": {
                        "type": "object",
                        "properties": {
                            "display_name": {
                                "type": "string",
                                "title": "Display name",
                            }
                        },
                        "required": ["display_name"],
                    },
                }
            ],
        }

        async with app.run_test(size=(100, 30)):
            task = asyncio.create_task(app.answer_mcp_elicitation(interrupt))
            panel = app.query_one(PromptPanel)
            await wait_until(lambda: panel.active and len(panel.query(Button)) == 3)
            panel.query_one("#prompt-mcp-accept", Button).press()
            await wait_until(
                lambda: "Display name is required."
                in renderable_plain(panel.query_one("#mcp-form-error", Static))
            )
            self.assertFalse(task.done())
            self.assertEqual(getattr(app.focused, "id", None), "mcp-form-field-0")

            panel.query_one("#mcp-form-field-0", Input).value = "mira"
            panel.query_one("#prompt-mcp-accept", Button).press()
            self.assertEqual(
                await asyncio.wait_for(task, timeout=2),
                {
                    "responses": {
                        "required-input": {
                            "action": "accept",
                            "content": {"display_name": "mira"},
                        }
                    }
                },
            )

    async def test_mcp_form_decline_and_cancel_preserve_native_actions(self) -> None:
        app = make_app()
        interrupt = {
            "type": "mcp_elicitation",
            "requests": [
                {
                    "key": "decision",
                    "message": "Choose an action.",
                    "mode": "form",
                    "requested_schema": {"type": "object", "properties": {}},
                }
            ],
        }

        async with app.run_test(size=(100, 30)):
            panel = app.query_one(PromptPanel)
            decline = asyncio.create_task(app.answer_mcp_elicitation(interrupt))
            await wait_until(lambda: panel.active and len(panel.query(Button)) == 3)
            panel.query_one("#prompt-mcp-decline", Button).press()
            self.assertEqual(
                await asyncio.wait_for(decline, timeout=2),
                {"responses": {"decision": {"action": "decline"}}},
            )

            cancel = asyncio.create_task(app.answer_mcp_elicitation(interrupt))
            await wait_until(lambda: panel.active and len(panel.query(Button)) == 3)
            panel.query_one("#prompt-mcp-cancel", Button).press()
            self.assertEqual(
                await asyncio.wait_for(cancel, timeout=2),
                {"responses": {"decision": {"action": "cancel"}}},
            )

    async def test_whole_turn_cancellation_discards_pending_review(self) -> None:
        app = make_app()
        async with app.run_test(size=(100, 30)):
            task = start_artifact_review(app, "plan", final_plan_interrupt())
            worker = FakeWorker()
            app.busy = True
            app.turn_worker = worker
            await wait_until(lambda: app._pending_artifact_review is not None)
            app._cancel_turn()
            with self.assertRaises(asyncio.CancelledError):
                await task
            app.busy = False
            app.turn_worker = None

        self.assertIsNone(current_plan(app.core_session.record))
        self.assertIsNone(app._pending_artifact_review)
        self.assertTrue(worker.cancelled)

    def test_normalize_plan_fills_all_structured_sections(self) -> None:
        """Partial plan payloads should not drop sections in logs or replay."""
        plan = normalize_plan({"title": "Partial"})

        self.assertNotIn("summary", plan)
        self.assertEqual(plan["key_changes"], ["List the key implementation changes."])
        self.assertEqual(plan["test_plan"], ["Describe the tests or checks to create."])
        self.assertEqual(plan["assumptions"], ["No additional assumptions."])
    async def test_git_configure_yes_initializes_persists_and_clears_issue(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            issue = Issue("STARTUP", "Git protection is not configured")
            app = make_app(
                workspace=workspace,
                config={"settings": load_settings(workspace), "issues": [issue]},
                issues=[issue],
            )

            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                app._handle_settings_command()
                await wait_until(
                    lambda: len(app.query("#settings-toggle-git-git_protection")) == 1
                )
                settings_panel = app.query_one(SettingsPanel)
                git_button = settings_panel.query_one("#settings-toggle-git-git_protection", Button)
                focused = settings_panel.query_one("#settings-toggle-system-dynamic_subagents", Button)
                await pilot.pause()
                focused.focus()
                await wait_until(lambda: focused.has_focus)
                with (
                    patch("core.workspace.is_git_worktree", return_value=False),
                    patch("core.workspace.init_git_repository", return_value=True) as init_git,
                ):
                    git_button.press()
                    await wait_until(lambda: app.query_one(PromptPanel).active)
                    self.assertFalse(settings_panel.display)
                    await pilot.press("y")
                    await wait_until(lambda: settings_panel.display)

                await wait_until(lambda: focused.has_focus)
                self.assertTrue(git_protection_preference(load_settings(workspace)))
                self.assertFalse(app.issues)
                init_git.assert_called_once_with(workspace.resolve())

    async def test_git_configure_failure_stays_undecided_and_keeps_issue(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            issue = Issue("STARTUP", "Git protection is not configured")
            app = make_app(workspace=workspace, issues=[issue])

            async with app.run_test(size=(100, 30)) as pilot:
                with (
                    patch("core.workspace.is_git_worktree", return_value=False),
                    patch("core.workspace.init_git_repository", return_value=False),
                    patch("core.workspace.is_git_worktree", return_value=False),
                ):
                    task = asyncio.create_task(app._configure_git(None))
                    await wait_until(lambda: app.query_one(PromptPanel).active)
                    await pilot.press("y")
                    ok, _message, _settings = await task

            self.assertFalse(ok)
            self.assertIsNone(git_protection_preference(load_settings(workspace)))
            self.assertEqual([item.summary for item in app.issues], ["Git protection is not configured"])

    async def test_git_configure_no_persists_false_and_clears_issue(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            issue = Issue("STARTUP", "Git protection is not configured")
            app = make_app(workspace=workspace, issues=[issue])

            async with app.run_test(size=(100, 30)) as pilot:
                task = asyncio.create_task(app._configure_git(None))
                await wait_until(lambda: app.query_one(PromptPanel).active)
                await pilot.press("n")
                ok, _message, _settings = await task

            self.assertTrue(ok)
            self.assertFalse(git_protection_preference(load_settings(workspace)))
            self.assertFalse(app.issues)

    async def test_standalone_task_stream_opens_and_completes_live_panel_row(self) -> None:
        task_input = "Tell a story exactly 20 words long."
        parent_result = "Small lanterns guided travelers home while patient stars watched over quiet hills, silver rivers, and one sleeping village below."
        output_started = asyncio.Event()
        release_output = asyncio.Event()

        class DirectSubagent:
            name = "general-purpose"
            trigger_call_id = "direct-task-call"
            path = ("tools:direct-task-call", "general-purpose:child")

            def __init__(self) -> None:
                self.task_input = ""

            async def output(self) -> str:
                output_started.set()
                await release_output.wait()
                return parent_result

        async def discovered_subagents() -> Any:
            yield DirectSubagent()

        app = make_app()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            panel = app.query_one(SubagentsPanel)
            request_renderer = SubagentRequestRenderer(app)
            live_start_calls = 0
            start_subagent_live = app.start_subagent_live
            parent_results: list[str] = []
            subagent_finished = app.subagent_finished

            def tracked_start_subagent_live() -> None:
                nonlocal live_start_calls
                live_start_calls += 1
                start_subagent_live()

            def tracked_subagent_finished(
                subagent: str,
                result: str = "",
                *,
                eval_id: str = "",
                row_id: str = "",
                duration_ms: int | None = None,
                created_at: str = "",
            ) -> None:
                parent_results.append(result)
                subagent_finished(
                    subagent,
                    result,
                    eval_id=eval_id,
                    row_id=row_id,
                    duration_ms=duration_ms,
                    created_at=created_at,
                )

            app.start_subagent_live = tracked_start_subagent_live  # type: ignore[method-assign]
            app.subagent_finished = tracked_subagent_finished  # type: ignore[method-assign]
            with patch.object(panel, "start_subagent", wraps=panel.start_subagent) as panel_start:
                consumer = asyncio.create_task(
                    consume_subagents(
                        discovered_subagents(),
                        request_renderer,
                        inspection=SubagentInspectionCoordinator(app.core_session._inspections),
                    )
                )
                await asyncio.wait_for(output_started.wait(), timeout=1)
                await pilot.pause()

                self.assertEqual(live_start_calls, 1)
                panel_start.assert_not_called()
                self.assertFalse(panel.display)

                request_renderer.delegation_started(
                    [
                        {
                            "id": "direct-task-call",
                            "name": "task",
                            "args": {"description": task_input},
                        }
                    ]
                )
                await pilot.pause()

                self.assertEqual(live_start_calls, 1)
                panel_start.assert_called_once()
                self.assertTrue(panel.display)
                self.assertTrue(app._subagent_live_active)
                self.assertFalse(
                    any("delegation" in block.classes for block in app.query_one(ChatLog).children)
                )
                self.assertEqual(len(panel._records), 1)
                record = next(iter(panel._records.values()))
                self.assertEqual(record.status, "RUNNING")
                self.assertTrue(record.inspection_id)

                running_elapsed = record.elapsed_seconds()
                await asyncio.sleep(0.02)
                panel.tick()
                self.assertGreater(record.elapsed_seconds(), running_elapsed)

                release_output.set()
                await consumer
                await pilot.pause()

                self.assertFalse(app._subagent_live_active)
                self.assertEqual(record.status, "DONE")
                self.assertEqual(parent_results, [parent_result])
                self.assertTrue(parent_result.startswith(record.output.removesuffix("...")))
                self.assertIsNotNone(record.duration_ms)
                stopped_elapsed = record.elapsed_seconds()
                await asyncio.sleep(0.02)
                panel.tick()
                self.assertEqual(record.elapsed_seconds(), stopped_elapsed)
                inspection = app.core_session._inspections.get(record.inspection_id)
                assert inspection is not None
                self.assertEqual(inspection.status, "DONE")
                self.assertEqual(inspection.events[-1].text, parent_result)

    async def test_eval_custom_lifecycle_owns_one_grouped_inspectable_row(self) -> None:
        task_input = "Evaluate this child task."
        child_result = "Eval child completed."

        app = make_app()
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            coordinator = SubagentInspectionCoordinator(app.core_session._inspections)
            event = {
                "id": "eval-row",
                "eval_id": "eval-call",
                "description": task_input,
                "subagent_type": "general-purpose",
            }
            inspection_id = coordinator.eval_started(event)
            coordinator.register_eval_namespace(
                ("general-purpose:eval-child",), "eval-row"
            )
            app.eval_subagent_started(
                "general-purpose [eval-child]",
                task_input,
                eval_id="eval-call",
                row_id="eval-row",
                inspection_id=inspection_id,
            )
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            self.assertTrue(panel.display)
            self.assertEqual(len(panel._records), 1)
            record = panel._records["eval-row"]
            coordinator.update_title("eval-row", record.name)
            self.assertEqual(record.status, "RUNNING")
            self.assertRegex(record.name, r"^general-purpose \[[^]]+\]$")
            self.assertEqual(panel._regular_order, [])
            self.assertEqual(len(panel._group_order), 1)

            coordinator.handle_protocol_event(
                {
                    "method": "values",
                    "params": {
                        "namespace": ["general-purpose:eval-child"],
                        "data": {
                            "messages": [
                                {"type": "human", "content": task_input},
                                {"type": "ai", "content": child_result},
                            ]
                        },
                    },
                }
            )
            coordinator.eval_finished({"id": "eval-row", "phase": "complete"})
            app.eval_subagent_finished(
                "general-purpose [eval-child]",
                eval_id="eval-call",
                row_id="eval-row",
            )
            await pilot.pause()

            self.assertEqual(len(panel._records), 1)
            self.assertEqual(panel._regular_order, [])
            self.assertEqual(panel._records["eval-row"].status, "DONE")
            self.assertFalse(app._subagent_live_active)
            inspection = app.core_session._inspections.get(inspection_id)
            assert inspection is not None
            self.assertEqual(inspection.status, "DONE")
            self.assertEqual(inspection.events[-1].text, child_result)

            await pilot.click("#subagents-tasks", offset=(2, 0))
            await pilot.pause()
            self.assertEqual(
                app.query_one(Inspector).title,
                f"Inspector · subagent · {record.name}",
            )

    async def test_live_subagent_row_opens_updates_closes_and_reopens_inspector(self) -> None:
        app = make_app()

        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            inspection_id = app.core_session._inspections.allocate_id("task-call")
            full_task = "Inspect every relevant file and preserve this complete request."
            app.core_session._inspections.start(inspection_id, "researcher [fox]", full_task)
            app.start_subagent_live()
            app.subagent_started(
                "researcher [fox]",
                full_task,
                inspection_id=inspection_id,
            )
            app.core_session._inspections.append_delta(inspection_id, "reasoning", "Checking the repository.")
            await pilot.pause()

            panel = app.query_one(SubagentsPanel)
            table = panel.query_one("#subagents-tasks", DataTable)
            switcher = app.query_one(Workspace)
            record = next(iter(panel._records.values()))
            hover = table.get_component_styles("datatable--hover")
            cursor = table.get_component_styles("datatable--cursor")
            self.assertNotEqual(hover.background, Color.parse("transparent"))
            self.assertEqual(cursor.background, Color.parse("transparent"))
            self.assertFalse(table.can_focus)
            self.assertFalse(table.show_cursor)
            self.assertEqual(switcher.active["main"], "chat")

            await pilot.hover("#subagents-tasks", offset=(2, 0))
            await pilot.pause()
            self.assertTrue(table.show_cursor)
            self.assertTrue(table._show_hover_cursor)
            await pilot.hover("#status-row")
            await pilot.pause()
            self.assertFalse(table.show_cursor)

            await pilot.click("#subagents-tasks", offset=(2, 0))
            await pilot.pause()

            inspector = app.query_one(Inspector)
            self.assertFalse(list(inspector.query("#inspector-header")))
            inspector_log = inspector.query_one("#inspector-log", ChatLog)
            self.assertEqual(switcher.active["main"], "inspector")
            self.assertTrue(panel.display)
            await wait_until(lambda: inspector_log.has_focus)
            self.assertTrue(inspector_log.has_focus)
            self.assertFalse(app.query_one(PromptBox).has_focus)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))
            self.assertFalse(table.has_focus)
            self.assertEqual(
                inspector.title,
                f"Inspector · subagent · {record.name}",
            )
            self.assertEqual(renderable_plain(inspector_log.children[0]), full_task)
            self.assertIn("Checking the repository.", renderable_plain(inspector_log.children[1]))
            self.assertGreater(inspector_log.region.height, 0)

            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "chat")
            self.assertTrue(app.query_one(PromptBox).has_focus)

            await pilot.click("#subagents-tasks", offset=(2, 0))
            await pilot.pause()
            await wait_until(
                lambda: switcher.active["main"] == "inspector" and inspector_log.has_focus
            )
            self.assertEqual(switcher.active["main"], "inspector")
            await wait_until(lambda: inspector_log.has_focus)
            self.assertTrue(inspector_log.has_focus)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))

            app.core_session._inspections.append_delta(inspection_id, "reasoning", " Still live.")
            app.core_session._inspections.append(
                inspection_id,
                InspectionEvent(
                    "tool_call",
                    name="read_file",
                    args={"path": "README.md"},
                    call_id="read-one",
                ),
            )
            app.core_session._inspections.upsert_tool_completion(
                inspection_id,
                InspectionEvent(
                    "tool_result",
                    text="README output",
                    name="read_file",
                    call_id="read-one",
                ),
            )
            await pilot.pause()
            rendered = "\n".join(renderable_plain(child) for child in inspector_log.children)
            self.assertIn("Still live", rendered)
            self.assertIn("README output", rendered)

            await app.query_one(Workspace).close_view("inspector")
            app.action_focus_prompt()
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "chat")
            self.assertFalse(table.show_cursor)
            self.assertTrue(app.query_one(PromptBox).has_focus)

            app.core_session._inspections.append_delta(inspection_id, "assistant", "Finished while closed.")
            await pilot.click("#subagents-tasks", offset=(2, 0))
            await pilot.pause()
            reopened = "\n".join(renderable_plain(child) for child in inspector_log.children)
            self.assertEqual(switcher.active["main"], "inspector")
            await wait_until(lambda: inspector_log.has_focus)
            self.assertTrue(inspector_log.has_focus)
            self.assertFalse(bool(list(inspector.query("#inspector-close"))))
            self.assertIn(full_task, reopened)
            self.assertIn("Finished while closed.", reopened)

            await switcher.move("inspector", "right")
            switcher.right_width = 36
            switcher.sync_layout()
            await pilot.pause()
            self.assertGreater(inspector_log.region.height, 0)
            restored = "\n".join(renderable_plain(child) for child in inspector_log.children)
            self.assertIn(full_task, restored)
            self.assertIn("README output", restored)
            await switcher.move("inspector", "main")
            switcher.activate("chat")
            await pilot.pause()

            prompt = app.query_one(PromptBox)
            prompt.value = "clear this draft"
            await pilot.click(prompt)
            await pilot.pause()
            self.assertTrue(prompt.has_focus)
            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(prompt.value, "")
            self.assertEqual(switcher.active["main"], "chat")

            prompt.value = "preserve this draft"
            switcher.activate("inspector")
            await pilot.pause()
            await pilot.click(inspector.query_one("#inspector-log"), offset=(1, 1))
            await wait_until(lambda: inspector.has_focus_within)
            self.assertTrue(inspector.has_focus_within)
            self.assertFalse(prompt.has_focus)

            await pilot.press("escape")
            await pilot.pause()
            self.assertEqual(switcher.active["main"], "chat")
            self.assertEqual(prompt.value, "preserve this draft")
            self.assertTrue(prompt.has_focus)

    async def test_reopened_tool_anchors_replay_only_persisted_historical_runs(self) -> None:
        """A fresh app should drill from terminal owners into disk-backed history."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            workspace = Path(directory)
            store = SessionStore(workspace / ".mira" / "sessions")
            session = store.new("historical-thread", workspace)
            timestamp = "2026-01-01T00:00:00+00:00"
            session["events"] = [
                {
                    "id": 1,
                    "type": "tool_call",
                    "name": "task",
                    "args": {"description": "standalone request"},
                    "call_id": "task-one",
                    "created_at": timestamp,
                },
                {
                    "id": 2,
                    "type": "tool_result",
                    "name": "task",
                    "output": "standalone complete",
                    "call_id": "task-one",
                    "duration_ms": 1250,
                    "created_at": timestamp,
                },
                {
                    "id": 3,
                    "type": "tool_call",
                    "name": "eval",
                    "args": {"description": "evaluate"},
                    "call_id": "eval-one",
                    "created_at": timestamp,
                },
                {
                    "id": 4,
                    "type": "tool_result",
                    "name": "eval",
                    "output": "evaluation complete",
                    "call_id": "eval-one",
                    "duration_ms": 2500,
                    "created_at": timestamp,
                },
                {
                    "id": 5,
                    "type": "tool_call",
                    "name": "task",
                    "args": {"description": "still running"},
                    "call_id": "task-live",
                    "created_at": timestamp,
                },
                {
                    "id": 6,
                    "type": "tool_call",
                    "name": "read_file",
                    "args": {"path": "README.md"},
                    "call_id": "unrelated",
                    "created_at": timestamp,
                },
                {
                    "id": 7,
                    "type": "tool_result",
                    "name": "read_file",
                    "output": "ordinary output",
                    "call_id": "unrelated",
                    "duration_ms": 10,
                    "created_at": timestamp,
                },
            ]

            def historical_run(
                run_id: str,
                origin_event_id: int,
                row_id: str,
                display_name: str,
                task: str,
                *,
                eval_id: str = "",
                status: str = "DONE",
                duration_ms: int = 100,
            ) -> dict[str, Any]:
                return {
                    "id": run_id,
                    "inspection_id": f"old-{run_id}",
                    "origin_event_id": origin_event_id,
                    "origin_tool": "eval" if eval_id else "task",
                    "origin_call_id": eval_id or row_id,
                    "row_id": row_id,
                    "eval_id": eval_id,
                    "inspection_type": "subagent",
                    "display_name": display_name,
                    "task": task,
                    "status": status,
                    "started_at": timestamp,
                    "updated_at": "2026-01-01T00:00:01+00:00",
                    "finished_at": "2026-01-01T00:00:01+00:00",
                    "duration_ms": duration_ms,
                    "output": f"output for {run_id}",
                    "events": [
                        {"kind": "user", "text": task},
                        {"kind": "reasoning", "text": f"reasoning for {run_id}"},
                        {
                            "kind": "tool_call",
                            "name": "read_file",
                            "args": {"path": f"{run_id}.txt"},
                            "call_id": f"nested-{run_id}",
                        },
                        {
                            "kind": "tool_result",
                            "name": "read_file",
                            "text": f"tool result for {run_id}",
                            "call_id": f"nested-{run_id}",
                        },
                        {
                            "kind": "tool_call",
                            "name": "write_file",
                            "args": {"path": "denied.txt"},
                            "call_id": f"failed-{run_id}",
                        },
                        {
                            "kind": "tool_error",
                            "name": "write_file",
                            "text": "contained failure",
                            "call_id": f"failed-{run_id}",
                        },
                        {"kind": "error", "text": "diagnostic detail"},
                        {"kind": "assistant", "text": f"final response for {run_id}"},
                    ],
                }

            session["runs"] = [
                historical_run(
                    "task-run",
                    1,
                    "task-one",
                    "researcher [violet-fox]",
                    "the complete standalone request",
                    duration_ms=1250,
                ),
                historical_run(
                    "eval-run-one",
                    3,
                    "eval-row-one",
                    "critic [amber-owl]",
                    "first evaluation task",
                    eval_id="eval-one",
                    duration_ms=2100,
                ),
                historical_run(
                    "eval-run-two",
                    3,
                    "eval-row-two",
                    "tester [silver-lynx]",
                    "second evaluation task",
                    eval_id="eval-one",
                    status="ERROR",
                    duration_ms=2300,
                ),
            ]
            store.save(session)
            reopened = store.load("historical-thread", resume=False, workspace=workspace)
            app = make_app(workspace=workspace, session=reopened, store=store)

            async with app.run_test(size=(130, 48)) as pilot:
                await pilot.pause()
                self.assertEqual(app.core_session._inspections._items, {})
                bubbles = list(app.query(ToolBubble))
                self.assertEqual(len(bubbles), 4)
                self.assertIsInstance(bubbles[0].subagents_anchor, Button)
                self.assertEqual(bubbles[0].subagents_anchor.label.plain, "Subagents · 1")
                self.assertEqual(bubbles[1].subagents_anchor.label.plain, "Subagents · 2")
                self.assertEqual(bubbles[2].subagents_anchor.label.plain, "")
                self.assertEqual(bubbles[3].subagents_anchor.label.plain, "")
                self.assertFalse(bubbles[0].subagents_anchor.can_focus)
                self.assertEqual(bubbles[0].subagents_anchor.styles.margin.top, 1)

                bubbles[0].subagents_anchor.scroll_visible()
                await pilot.pause()
                await pilot.click(bubbles[0].subagents_anchor)
                await pilot.pause()
                self.assertFalse(bubbles[0].subagents_anchor.has_focus)
                panel = app.query_one(SubagentsPanel)
                self.assertEqual(list(panel._records), ["task-one"])

                standalone = panel._records["task-one"]
                self.assertEqual(standalone.name, "researcher [violet-fox]")
                self.assertEqual(standalone.hint, "the complete standalone request")
                self.assertEqual(standalone.status, "DONE")
                self.assertEqual(standalone.duration_ms, 1250)
                self.assertFalse(panel.has_running_subagents())

                bubbles[1].subagents_anchor.scroll_visible()
                await pilot.pause()
                await pilot.click(bubbles[1].subagents_anchor)
                await pilot.pause()
                self.assertEqual(set(panel._records), {"eval-row-one", "eval-row-two"})
                self.assertEqual(len(panel._group_order), 1)
                group = panel._groups[panel._group_order[0]]
                self.assertEqual(group.index, 1)
                self.assertEqual(
                    {record.name for record in panel._records.values()},
                    {"critic [amber-owl]", "tester [silver-lynx]"},
                )

                changed = store.read(store.path("historical-thread"))
                changed_run = next(run for run in changed["runs"] if run["id"] == "eval-run-one")
                changed_run["events"][-1]["text"] = "final response changed on disk"
                store.save_metadata(changed)
                await pilot.click("#subagents-tasks", offset=(2, 0))
                await pilot.pause()

                inspector = app.query_one(Inspector)
                inspector_log = inspector.query_one("#inspector-log", ChatLog)
                rendered = "\n".join(renderable_plain(child) for child in inspector_log.children)
                self.assertEqual(
                    app.query_one(Workspace).active["main"],
                    "inspector",
                )
                self.assertIn("first evaluation task", rendered)
                self.assertIn("reasoning for eval-run-one", rendered)
                self.assertIn("tool result for eval-run-one", rendered)
                self.assertIn("contained failure", rendered)
                self.assertIn("diagnostic detail", rendered)
                self.assertIn("final response changed on disk", rendered)
                self.assertFalse(hasattr(inspector, "store"))

                await pilot.press("escape")
                await pilot.pause()
                bubbles[0].subagents_anchor.scroll_visible()
                await pilot.pause()
                await pilot.click(bubbles[0].subagents_anchor)
                await pilot.pause()
                self.assertEqual(list(panel._records), ["task-one"])

    async def test_task_result_then_assistant_deltas_render_incrementally(self) -> None:
        """Native task completion should precede an unbuffered assistant stream."""
        app = make_app()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            chat = app.query_one("#chat-log", ChatLog)
            app.tool_call("task", {"description": "inspect timing"}, call_id="task-timing")
            task = chat._tool_blocks["id:task-timing"]

            app.subagent_finished("researcher [violet-fox]", "child output", row_id="task-timing")
            await pilot.pause()
            self.assertFalse(task["terminal"])

            app.completed_tool_result("task", "authoritative output", call_id="task-timing")
            await pilot.pause()
            self.assertTrue(task["terminal"])
            self.assertIn("authoritative output", renderable_plain(task["widget"]))
            self.assertIsNone(chat._assistant_block)

            app.text_delta("First")
            await pilot.pause()
            assistant = chat._assistant_block
            self.assertIsNotNone(assistant)
            self.assertEqual(chat._assistant_text, "First")

            app.text_delta(" second")
            await pilot.pause()
            self.assertIs(chat._assistant_block, assistant)
            self.assertEqual(chat._assistant_text, "First second")


if __name__ == "__main__":
    unittest.main()
