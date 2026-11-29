"""Configured-model CLI and real Textual live/restored smoke tests.

Run: python -m tests.manual.smoke_transcript --workspace <disposable-directory>
Copies model preferences, never .env or project sessions. Model credentials are
not printed. All generated sessions, logs and frames stay in the given directory.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from dotenv import load_dotenv

from mira import settings as preferences
from mira.api import MessageEvent, ToolEvent
from ui.textual.app import MiraApp
from ui.textual.widgets.activity import ActivityDetail, ActivityTurn
from ui.textual.widgets.chat_log import ChatLog
from ui.textual.widgets.prompt_box import PromptBox
from ui.textual.widgets.prompt_panel import PromptPanel
from ui.shared.terminal.colors import strip_ansi


async def ready(app, pilot):
    deadline = time.monotonic() + 45
    while not app.ready:
        if time.monotonic() > deadline or app.status_state == "error":
            raise RuntimeError("Configured Textual startup did not become ready; see disposable workspace diagnostics")
        await pilot.pause(0.1)
    if app.agent_unavailable_message:
        raise RuntimeError(app.agent_unavailable_message)


async def prompt(app, pilot, text: str, destination: Path):
    observed = []
    frontend = app.application.frontend
    original_emit = frontend.emit

    def emit(event):
        if isinstance(event, (MessageEvent, ToolEvent)):
            entry = {"type": type(event).__name__, "phase": event.phase,
                     "turn_id": event.turn_id, "call_id": getattr(event, "tool_call_id", "")}
            if not observed or observed[-1] != entry:
                observed.append(entry)
        original_emit(event)

    frontend.emit = emit
    waiting_seen = False
    try:
        await app.submit_prompt(PromptBox.Submitted(app.query_one(PromptBox), text))
        deadline = time.monotonic() + 180
        while app.turn_worker is not None:
            if time.monotonic() > deadline:
                await app.core_session.cancel()
                raise TimeoutError("Configured Textual turn exceeded 180 seconds")
            if app.query_one(PromptPanel).active:
                await app.core_session.cancel()
                raise RuntimeError("Configured read-only smoke requested interactive input")
            chat = app.query_one(ChatLog)
            if chat._waiting_block is not None:
                assert chat._waiting_block.parent is chat
                if not waiting_seen:
                    (destination / "waiting.svg").write_text(app.export_screenshot(), encoding="utf-8")
                waiting_seen = True
            await pilot.pause(0.1)
        await pilot.pause()
    finally:
        frontend.emit = original_emit
    if app.status_state == "error":
        raise RuntimeError("Configured Textual turn failed; see disposable workspace diagnostics")
    (destination / "events.json").write_text(json.dumps(observed, indent=2), encoding="utf-8")
    return observed, waiting_seen


async def main(workspace: Path):
    root = Path(__file__).resolve().parents[2]
    workspace = workspace.resolve()
    if workspace.exists():
        raise ValueError("Choose a new disposable workspace")
    workspace.mkdir(parents=True)
    (workspace / ".mira").mkdir()
    load_dotenv(root / ".env")
    os.environ["MIRA_SESSION_DIR"] = str(workspace / ".mira/_sessions")
    for name in ("models.yml", "settings.yml"):
        source = root / ".mira" / name
        if source.is_file():
            shutil.copy2(source, workspace / ".mira" / name)
    settings = preferences.read_configuration(workspace)["settings"]
    settings = preferences.set_tracing_enabled(preferences.set_rubric_enabled(settings, False), False)
    assert preferences.configure_workspace(workspace, settings)[0]
    assert preferences.configure_git(workspace, False)[0]
    (workspace / "smoke.txt").write_text("FIRST_LINE\n" + "Complete fixture source line.\n" * 100 + "LAST_LINE\n", encoding="utf-8")
    cli = subprocess.run([sys.executable, "-B", "-m", "cli.main", "--workspace", str(workspace),
                          "-p", "Reply exactly PHASE3_CLI_OK. Do not use tools."],
                         cwd=root, capture_output=True, timeout=120)
    (workspace / "cli.log").write_bytes(cli.stdout + cli.stderr)
    assert cli.returncode == 0 and strip_ansi(cli.stdout.decode(errors="replace")).strip().endswith("PHASE3_CLI_OK"), "Configured CLI smoke failed; see cli.log"
    result = {"cli": "passed"}
    first = workspace / "live"
    first.mkdir()
    app = MiraApp(workspace=workspace)
    async with app.run_test(size=(110, 44)) as pilot:
        await ready(app, pilot)
        events, waiting = await prompt(app, pilot,
            "Use read_file with file_path='smoke.txt', offset=0 and limit=200 to read all 102 lines. "
            "Return PHASE3_NATIVE_OK plus its first and last nonblank line. "
            "Do not call write, edit, delete, execute, task or eval tools.", first)
        chat = app.query_one(ChatLog)
        session_id = app.core_session.id
        assert any(event["type"] == "ToolEvent" and event["phase"] == "start" for event in events), "No live tool call observed"
        assert any("LAST_LINE" in block["result"] for block in chat._tool_blocks.values())
        assert any("PHASE3_NATIVE_OK" in event.get("text", "") for event in app.core_session.snapshot().transcript if event["type"] == "assistant")
        assert chat._waiting_block is None
        turn = list(chat._turns.values())[-1]
        assert not turn.expanded and turn.final is not None
        turn.summary.action_toggle()
        await pilot.pause()
        for detail in turn.query(ActivityDetail):
            if detail.category == "Tools":
                detail.collapsed = False
                break
        await pilot.pause()
        (first / "completed.svg").write_text(app.export_screenshot(), encoding="utf-8")
        result["live"] = {"events": len(events), "waiting_seen": waiting, "tools": len(chat._tool_blocks)}
    restored_dir = workspace / "restored"
    restored_dir.mkdir()
    restored = MiraApp(workspace=workspace, session_id=session_id, resume=True)
    async with restored.run_test(size=(110, 44)) as pilot:
        await ready(restored, pilot)
        chat = restored.query_one(ChatLog)
        assert any("LAST_LINE" in block["result"] for block in chat._tool_blocks.values())
        assert all(not turn.expanded for turn in chat.query(ActivityTurn))
        events, waiting = await prompt(restored, pilot,
            "Reply exactly RESTORED_NATIVE_OK. Do not use tools.", restored_dir)
        assert any("RESTORED_NATIVE_OK" in event.get("text", "") for event in restored.core_session.snapshot().transcript if event["type"] == "assistant")
        assert chat._waiting_block is None
        (restored_dir / "completed.svg").write_text(restored.export_screenshot(), encoding="utf-8")
        result["restored"] = {"events": len(events), "waiting_seen": waiting, "turns": len(chat._turns)}
    (workspace / "smoke-results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(main(args.workspace))
