"""Opt-in Basalt team acceptance in disposable workspaces. Run as a module."""

import argparse
import asyncio
import json
import sqlite3
import time
from collections import Counter
from contextlib import closing

import yaml
from langchain_core.messages import AIMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from core.interface.protocol import NullFrontend
from core.interface.requests import ApprovalRequest, ArtifactDisplayRequest, AskUserRequest
from mira import MiraApplication
from tests.manual.live_team_review import BASALT, PEER_SCENARIOS, workspace

CV = (
    "Use Team mode to build and review a tiny single-file CV website for Alex, a Python engineer. "
    "Create a build task, then a review task blocked_by the returned build ID. "
    "Recruit Builder with the build task_id to claim the task, "
    "write /index.html with write_file "
    "and mark complete only if successful. Recruit Reviewer with the review task_id "
    "to review the finished file read-only. No general-purpose task, other files or shell. Respect rejection. "
    "Keep HTML under 80 words and replies brief."
)
NATURAL_CV = (
    "Build a tiny single-file CV page for Alex, a Python engineer. Recruit Builder to write /index.html, "
    "then have Reviewer independently read and review that file only once Builder has finished. "
    "Use a shared build task so Reviewer waits until it is complete. No other files or shell. "
    "Keep HTML under 80 words and replies brief."
)
PROMPTS = dict(hold=CV, approve=CV, reject=CV, debate=PEER_SCENARIOS["debate"],
               independent="Recruit Ada to read pricing.py and Lin to read orders.py independently. "
                           "Each should report one bug. Summarise briefly. No edits.")


def decisions(request, allow=False):
    if isinstance(request, ArtifactDisplayRequest):
        return f"No current {request.artifact_type.title()}."
    if isinstance(request, AskUserRequest):
        return "Stop here. Do not retry or reassign the write."
    if not isinstance(request, ApprovalRequest):
        raise RuntimeError(type(request).__name__)
    return [{"type": "allow_once" if allow and action["name"] == "write_file"
             and action["args"].get("file_path") in {"/index.html", "index.html", "./index.html"} else "reject_once"}
            for interrupt in request.interrupts
            for action in getattr(interrupt, "value", interrupt)["action_requests"]]


class LeadFrontend(NullFrontend):
    teammate_interactions = True

    async def request(self, request):
        return decisions(request)


async def trial(model, case, attempt, *, team_only=False, natural=False):
    root = workspace("cv" if PROMPTS[case] == CV else "independent", model)
    if team_only:
        settings = root / ".mira" / "settings.yml"
        config = yaml.safe_load(settings.read_text(encoding="utf-8"))
        config["hitl"] = {"tools": {"task": {"enabled": False}}}
        settings.write_text(yaml.safe_dump(config), encoding="utf-8")
    app = await MiraApplication.start(workspace=root, frontend=LeadFrontend())
    lead = await app._open_team_session()
    started = time.monotonic()
    held = None
    approvals = 0
    quiet = 0
    seen = set()
    prompt = asyncio.create_task(lead.prompt(NATURAL_CV if natural else PROMPTS[case]))
    try:
        while quiet < 9 and (held is None or time.monotonic() - held < 180):
            await asyncio.sleep(1)
            if prompt.done():
                prompt.result()
            members = lead.team_snapshot()["members"]
            busy = not prompt.done() or lead.runtime_state != "ready"
            for member in members:
                view = lead.teammate_inspection(member["id"], include_transcript=False)
                busy |= view.status in {"starting", "running", "recruiting"} or bool(view.pending)
                if not view.pending:
                    continue
                if view.pending.id not in seen:
                    seen.add(view.pending.id)
                    if isinstance(view.pending.request, ApprovalRequest):
                        approvals += 1
                    print(case, member["name"], type(view.pending.request).__name__,
                          round(time.monotonic() - started), flush=True)
                if case == "hold" and member["name"] == "Builder" and isinstance(view.pending.request, ApprovalRequest):
                    held = held or time.monotonic()
                    continue
                lead.respond_to_teammate(view.pending, decisions(
                    view.pending.request, case == "approve" and member["name"] == "Builder"))
            quiet = 0 if busy else quiet + 1
    finally:
        prompt.cancel()
        await asyncio.gather(prompt, return_exceptions=True)
        await app.shutdown()
        print(case, attempt, root.name, "seconds", round(time.monotonic()-started),
              "approvals", approvals, "created", (root / "index.html").exists(), flush=True)
        records = report(root)
    check_trial(root, case, records, held, approvals)


def report(root):
    serde = JsonPlusSerializer()
    records = {}
    for path in (root / ".mira" / "_sessions").rglob("session.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        events = record["events"]
        db = path.with_name("checkpoints.db")
        with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as connection:
            rows = connection.execute("SELECT type, value FROM writes WHERE channel = 'messages' AND thread_id = ? "
                                      "ORDER BY checkpoint_id, idx",
                                      (record["id"],))
            calls = 0
            first = None
            for row in rows:
                for msg in serde.loads_typed(row):
                    if isinstance(msg, AIMessage):
                        calls += bool(msg.usage_metadata)
                        if first is None and msg.tool_calls:
                            first = msg.tool_calls[0]["name"]
        print(record["title"][:25], record["turns"], "turns",
              "first tool", first,
              Counter(e["name"] for e in events if e["type"] == "tool_call"),
              "model calls", calls, "errors", sum(e["type"] == "system_error" for e in events), flush=True)
        records[record["id"]] = (events, calls)
    return records


def check_trial(root, case, records, held, requests):
    """A quiet run can also mean a model skipped the assignment entirely."""
    team_file, = (root / ".mira" / "_sessions").glob("*/team.json")
    snapshot = json.loads(team_file.read_text(encoding="utf-8"))
    members = {entry["member"]["name"]: entry["member"] for entry in snapshot["members"]}
    assert len(members) == 2, "Expected two recruited teammates"
    assert not any(e["type"] == "system_error" for events, _ in records.values() for e in events)
    board = snapshot["mail"]["board"]
    if case == "debate":
        peers = {m["sender"] for m in board if m["sender"] in members and m["recipient"] in members}
        assert peers == members.keys(), "Missing direct peer exchange"
    elif case == "independent":
        for member in members.values():
            events, _ = records[member["session_id"]]
            assert any(e.get("name") == "read_file" and e["type"] == "tool_result" for e in events)
    else:
        assert members.keys() == {"Builder", "Reviewer"}, "Expected Builder and Reviewer"
        events, calls = records[members["Reviewer"]["session_id"]]
        assert requests == 1, "Expected a single Builder approval"
        assert (root / "index.html").is_file() == (case == "approve")
        if case == "approve":
            reads = {e["call_id"] for e in events if e["type"] == "tool_call" and e["name"] == "read_file"
                     and e["args"].get("file_path") in {"/index.html", "index.html", "./index.html"}}
            assert any(e["type"] == "tool_result" and e.get("call_id") in reads and e.get("status") != "error"
                       for e in events), "Reviewer did not read index.html"
            items = snapshot["work"]["items"]
            assert len(items) == 2, "Expected only build and review tasks"
            assert any(row["owner"] == members["Reviewer"]["id"] and
                       any(items[key]["owner"] == members["Builder"]["id"] for key in row["blocked_by"])
                       for row in items.values()), "Reviewer did not depend on Builder"
            assert all(item["status"] == "completed" for item in items.values())
        else:
            assert members["Reviewer"]["deferred_task"] and not calls, "Premature reviewer activation"
            if case == "hold":
                assert held and time.monotonic() - held >= 180, "Did not hold approval for three minutes"


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=BASALT)
    parser.add_argument("cases", nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--team-only", action="store_true", help="Disable the general-purpose task tool in the fixture")
    mode.add_argument("--compare-task", action="store_true", help="Pair default and task-disabled natural CV trials")
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    if set(args.cases) - PROMPTS.keys():
        parser.error(f"Choose cases from {', '.join(PROMPTS)}")
    if args.compare_task and args.cases:
        parser.error("--compare-task runs its own CV scenario")
    failed = False
    for attempt in range(args.attempts):
        if args.compare_task:
            first = bool(attempt % 2)
            cases = [("approve", first), ("approve", not first)]
        else:
            cases = [(case, args.team_only) for case in args.cases or PROMPTS]
        for case, off in cases:
            print(args.model, case, attempt, "team-only" if off else "default tools", flush=True)
            try:
                await asyncio.wait_for(trial(args.model, case, attempt, team_only=off, natural=args.compare_task),
                                       timeout=120 if args.compare_task else 420)
            except Exception as exc:
                failed = True
                print("FAILED", case, attempt, type(exc).__name__, str(exc)[:180], flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
