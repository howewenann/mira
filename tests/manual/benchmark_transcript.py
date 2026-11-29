"""Compare transcript cost across checkouts; exports belong outside the repository.

Run: python -m tests.manual.benchmark_transcript --out <results.json>
The same persisted events and native headless viewport are used on both revisions.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

from textual.app import App

from ui.textual.widgets.chat_log import ChatLog


def history(turns: int, tools: int) -> dict:
    events = []
    for turn in range(turns):
        identity = {"turn_id": f"turn-{turn}"}
        events.append(dict(identity, type="user", text=f"Inspect batch {turn}"))
        events.append(dict(identity, type="reasoning", text="Reasoning about the files.\n" * 400))
        for tool in range(tools):
            call_id = f"{turn}-{tool}"
            events.append(dict(identity, type="tool_call", name="read_file", call_id=call_id,
                               args={"file_path": f"src/file-{tool}.py"}, duration_ms=100))
            events.append(dict(identity, type="tool_result", name="read_file", call_id=call_id,
                               output="Complete retained output.\n" * 350, duration_ms=100))
        events.append(dict(identity, type="assistant", text="The batch has been inspected."))
    return {"events": events}


class TranscriptBenchmark(App):
    CSS_PATH = Path(__file__).resolve().parents[2] / "ui/textual/styles/mira.tcss"

    def __init__(self):
        super().__init__()
        self.registrations = self.removals = 0

    def compose(self):
        yield ChatLog(id="chat-log")

    def _register(self, parent, *widgets, **kwargs):
        self.registrations += len(widgets)
        return super()._register(parent, *widgets, **kwargs)

    def _prune(self, *nodes, **kwargs):
        self.removals += len({child for node in nodes for child in node.walk_children(with_self=True)})
        return super()._prune(*nodes, **kwargs)


async def sample(turns: int, tools: int) -> dict:
    app = TranscriptBenchmark()
    async with app.run_test(size=(110, 44)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatLog)
        app.registrations = app.removals = 0
        started = time.perf_counter()
        chat.restore_session(history(turns, tools))
        await pilot.pause()
        restore_ms = (time.perf_counter() - started) * 1000
        result = dict(restore_ms=restore_ms, mounted_widgets=len(list(chat.query("*"))),
                      registrations=app.registrations, removals=app.removals)
        # The baseline has only argument disclosures. The new layout also has
        # outer summaries and inline detail disclosures, measured separately.
        summaries = list(chat.query(".activity-summary"))
        for label, controls in [("summary", summaries), ("detail", list(chat.query(".activity-detail")))]:
            if not controls:
                continue
            control = controls[-1]
            if label == "detail" and summaries:
                summaries[-1].action_toggle()
                await pilot.pause()
            before = (app.registrations, app.removals)
            started = time.perf_counter()
            if label == "summary":
                control.action_toggle()
            else:
                control.collapsed = False
            await pilot.pause()
            result[label + "_expand_ms"] = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            if label == "summary":
                control.action_toggle()
            else:
                control.collapsed = True
            await pilot.pause()
            result[label + "_collapse_ms"] = (time.perf_counter() - started) * 1000
            result[label + "_registrations"] = app.registrations - before[0]
            result[label + "_removals"] = app.removals - before[1]
            if label == "detail":
                # Compare actual removal/remount cost with native hiding after
                # first use. This experiment is confined to the benchmark app.
                before = (app.registrations, app.removals)
                started = time.perf_counter()
                await control.source.remove()
                await pilot.pause()
                result["detail_detach_ms"] = (time.perf_counter() - started) * 1000
                started = time.perf_counter()
                await control.query_one(control.Contents).mount(control.source)
                await pilot.pause()
                result["detail_remount_ms"] = (time.perf_counter() - started) * 1000
                result["detail_remount_registrations"] = app.registrations - before[0]
                result["detail_detach_removals"] = app.removals - before[1]
        before_stream = app.registrations
        if hasattr(chat, "begin_turn"):
            chat.begin_turn("benchmark-stream")
        chat.user_message("Stream a final response")
        latencies = []
        for _ in range(25):
            started = time.perf_counter()
            chat.text_delta("A streamed response chunk. ")
            await pilot.pause()
            latencies.append((time.perf_counter() - started) * 1000)
        result["stream_median_ms"] = statistics.median(latencies)
        result["stream_max_ms"] = max(latencies)
        result["stream_registrations"] = app.registrations - before_stream
        return result


async def main(destination: Path, samples: int, eager: bool, workload: str):
    if eager:
        from ui.textual.widgets.activity import ActivityDetail

        def compose_eager(detail):
            yield detail._title
            with detail.Contents():
                yield detail.source

        ActivityDetail.compose = compose_eager
    result = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "terminal": [110, 44], "samples": samples, "eager_details": eager, "workloads": {}}
    source_root = Path(__file__).resolve().parents[2]
    fingerprint = hashlib.sha256()
    for path in sorted((source_root / "ui").rglob("*")):
        if path.suffix in {".py", ".tcss"}:
            fingerprint.update(path.relative_to(source_root).as_posix().encode())
            fingerprint.update(path.read_bytes())
    result["ui_fingerprint"] = fingerprint.hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        for name, turns, tools in [("100-tools", 10, 10), ("500-tools", 20, 25)]:
            if workload != "both" and workload != name:
                continue
            try:
                values = [await sample(turns, tools) for _ in range(samples)]
            except Exception as error:
                result["workloads"][name] = {"error": type(error).__name__ + ": " + str(error)}
                raise
            result["workloads"][name] = {"raw": values, "median": {
                key: statistics.median(row[key] for row in values) for key in values[0]}}
            print(name, json.dumps(result["workloads"][name]["median"]), flush=True)
    finally:
        destination.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--eager-details", action="store_true", help="Compare mounting all hidden details with composing on first use")
    parser.add_argument("--workload", choices=["both", "100-tools", "500-tools"], default="both")
    args = parser.parse_args()
    asyncio.run(main(args.out, args.samples, args.eager_details, args.workload))
