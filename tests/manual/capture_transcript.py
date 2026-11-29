"""Export the actual production Textual app with deterministic public events.

Run: python -m tests.manual.capture_transcript --out <temporary-directory>
This is validation evidence, not an alternative UI implementation or UX probe.
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from mira.api import InspectionEvent, LiveInspection, MessageEvent, RuntimeEvent
from tests.test_native_transcript import begin, read
from tests.test_textual_app import make_app
from ui.textual.widgets.activity import ActivityDetail, ActivityTurn
from ui.textual.widgets.chat_log import ChatLog
from ui.textual.widgets.inspector import Inspector


async def capture(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    app = make_app()
    async with app.run_test(size=(110, 44)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatLog)
        chat.tool_output_chars = 240
        chat.clear_log()
        frontend = begin(app)
        chat.show_waiting()
        await pilot.pause()
        (destination / "initial-working.svg").write_text(app.export_screenshot(), encoding="utf-8")
        frontend.emit(MessageEvent(phase="reasoning", text="I will inspect the relevant files.\n" * 400, turn_id="outer"))
        for index in range(5):
            read(frontend, index=index, result="Complete source content with its original line breaks.\n" * 350)
            if index == 2:
                frontend.emit(MessageEvent(phase="content", text="The existing widgets already provide the required controls.", turn_id="outer"))
        frontend.emit(MessageEvent(phase="content", text="The inspection is complete. Every result remains available inline.", turn_id="outer"))
        app.finish_turn()
        frontend.emit(RuntimeEvent(kind="session", state="ready", session_id=app.core_session.id, turn_id="outer"))
        await pilot.pause()
        (destination / "completed.svg").write_text(app.export_screenshot(), encoding="utf-8")
        turn = chat.query_one(ActivityTurn)
        turn.summary.action_toggle()
        await pilot.pause()
        chat.scroll_to_widget(turn.summary, animate=False, immediate=True)
        await pilot.pause()
        (destination / "expanded.svg").write_text(app.export_screenshot(), encoding="utf-8")
        detail = list(turn.query(ActivityDetail))[1]
        chat.scroll_to_widget(detail._title, animate=False, immediate=True)
        await pilot.click(detail._title)
        await pilot.pause()
        (destination / "inline-output.svg").write_text(app.export_screenshot(), encoding="utf-8")
        for width in (60, 150):
            await pilot.resize_terminal(width, 44)
            await pilot.pause()
            chat.scroll_to_widget(turn.summary, animate=False, immediate=True)
            await pilot.pause()
            (destination / f"width-{width}.svg").write_text(app.export_screenshot(), encoding="utf-8")
        await pilot.resize_terminal(110, 44)
        inspection = LiveInspection(id="capture", title="Shared child transcript", status="DONE", events=[
            InspectionEvent("user", text="Inspect the child execution"),
            InspectionEvent("reasoning", text="Reading the relevant source."),
            InspectionEvent("tool_call", name="read_file", call_id="child", args={"file_path": "src/example.py"}),
            InspectionEvent("tool_result", name="read_file", call_id="child", text="The complete child source output."),
            InspectionEvent("assistant", text="The child inspection is complete."),
        ])
        inspector = app.query_one(Inspector)
        inspector._inspection = lambda _: inspection
        inspector.open("capture")
        await app._open_inspector_tab(inspector.query_one(ChatLog))
        await pilot.pause()
        child = inspector.query_one(ChatLog)
        child.query_one(ActivityTurn).summary.action_toggle()
        await pilot.pause()
        (destination / "inspector.svg").write_text(app.export_screenshot(), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(capture(args.out))
