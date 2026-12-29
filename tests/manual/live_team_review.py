"""Opt-in local model acceptance. Run with python -m tests.manual.live_team_review."""

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from config.llm import load_model_registry
from mira import MiraApplication
from ui.textual.adapter import TextualFrontend
from ui.textual.app import MiraApp
from ui.textual.widgets import ChatLog, PromptBox

MODELS = {
    "gemma": ("google/gemma-4-12b", "http://localhost:1234/v1"),
    "qwen": ("qwen4", "http://127.0.0.1:8080/v1"),
}
BASALT = ("basalt-qwen4-35b-a3b", "basalt-gemma-4-12b")
PEER_SCENARIOS = {
    "debate": "Recruit two teammates to debate whether cats or dogs would make better CEOs. "
              "Have them challenge each other's arguments, then decide who wins. "
              "Keep the discussion and final verdict short and funny.",
    "peer_verify": "Recruit two teammates. Ask one to check the discount boundary in pricing.py "
                   "and send the finding directly to the other for verification against README.md. "
                   "Have the verifier reply directly to the first teammate. Give me a brief verdict. "
                   "Do not edit files.",
}

REVIEW = (
    "Recruit two teammates to review this repository. Have one look for architectural issues "
    "and the other look for potential bugs. Discuss their findings and give me a consolidated summary."
)
INDEPENDENT = (
    "Recruit two teammates for independent reviews of this repository. Have one look at the architecture "
    "and the other look for bugs. Give me a consolidated summary."
)
BACKLOG = (
    "Create a shared backlog for reviewing the documentation, examples and tests. Divide the work "
    "between two teammates as they become available and give me the most important improvements."
)


def source_snapshot(root):
    """Compare the user workspace while excluding MIRA's runtime files."""
    files = {}
    for entry in root.iterdir():
        if entry.name == ".mira":
            continue
        for path in entry.rglob("*") if entry.is_dir() else [entry]:
            if path.is_file():
                files[path.relative_to(root)] = hashlib.sha256(path.read_bytes()).digest()
    return files


class DeliveryError(AssertionError):
    """A runtime failure cannot be waived by the model's pass rate."""


def check_delivery(snapshot, mail):
    members = snapshot["members"]
    peers = {m["id"] for m in members}
    recipients = peers | {"Lead"}
    for participant in [snapshot["lead"], *members]:
        if participant["status"] != "idle" or participant["unread"]:
            raise DeliveryError("Team did not settle with empty inboxes")
    for message in mail:
        if message["recipient_key"] in recipients and message["state"] != "presented":
            raise DeliveryError(f"Message #{message['sequence']} was not presented")
        if any(d["state"] != "presented" for d in message.get("deliveries", {}).values()):
            raise DeliveryError(f"Human message #{message['sequence']} was not presented")
        if message["sender_key"] in peers and message["state"] == "board-only":
            raise DeliveryError("Teammate announcement bypassed delivery")


def check_review(mail, reviewers, synthesis, *, independent=False, peer_only=False):
    """Check the exchange structurally. Grade its substance from the retained evidence."""
    delivered = [m for m in mail if m["state"] == "presented" and m["kind"] != "work"]
    reports = [m for m in delivered if m["sender_key"] in reviewers and m["recipient_key"] == "Lead"]
    assert {m["sender_key"] for m in reports} == reviewers, "Missing specialist result"
    assert synthesis > max(m["sequence"] for m in reports), "No synthesis after both reports"
    for request in delivered:
        reviewer = request["recipient_key"]
        sender = request["sender_key"]
        if reviewer not in reviewers:
            continue
        if sender == "Lead":
            if peer_only:
                continue
            if not any(m["sender_key"] != reviewer and m["sequence"] < request["sequence"] for m in reports):
                continue  # Initial delegation.
        elif sender not in reviewers:
            continue
        assert not independent, "Unrequested cross-check during independent reviews"
        targets = {sender} if peer_only else {"Lead", sender}
        for reply in delivered:
            if (reply["sender_key"] == reviewer and reply["recipient_key"] in targets
                    and request["invocation"] and reply["origin"] == request["invocation"]
                    and (not peer_only or reply.get("reply_to") == request["id"]
                         or (reply.get("answers_peer") and not reply.get("reply_to")))
                    and request["sequence"] < reply["sequence"] < synthesis):
                print("Inspect exchange", request["sequence"], reply["sequence"], flush=True)
                return
    assert independent, "No answered cross-check before synthesis"


def print_usage(directory, expected_model):
    """Measure completed model calls, including those removed by compaction."""
    serde = JsonPlusSerializer()
    total_compactions = 0
    for transcript in sorted(directory.rglob("session.json")):
        record = json.loads(transcript.read_text(encoding="utf-8"))
        path = transcript.with_name("checkpoints.db")
        tokens = []
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            writes = db.execute("SELECT type, value FROM writes WHERE channel = 'messages' AND thread_id = ?",
                                (record["id"],))
            for row in writes:
                for message in serde.loads_typed(row):
                    if isinstance(message, AIMessage) and message.usage_metadata:
                        tokens.append(message.usage_metadata["input_tokens"])
        events = record["events"]
        calls = [e["name"] for e in events if e["type"] == "tool_call"]
        assert not {"write_file", "edit_file", "delete"}.intersection(calls), "Review attempted a file change"
        tools = len(calls)
        read_chars = sum(len(e["output"]) for e in events if e.get("name") == "read_file" and "output" in e)
        compactions = sum(e["type"] == "compaction" for e in events)
        total_compactions += compactions
        model = record["dashboard"]["model"]
        rejected = sum(e["type"] == "tool_result" and e.get("status") == "error" for e in events)
        print(record["id"], model, len(tokens), "model calls", tools, "tool calls", rejected, "rejected", sum(tokens), "input tokens",
              read_chars, "read characters", compactions, "compactions", flush=True)
        assert expected_model in model and tokens, "Missing live model usage"
    return total_compactions


def workspace(scenario, model):
    root = Path(tempfile.mkdtemp(prefix="mira-live-"))
    print("Evidence", root, flush=True)
    if scenario == "repository":
        files = subprocess.check_output(["git", "ls-files", "-z", "*.py", "*.md"])
        for name in files.decode().split("\0"):
            if not name or name.startswith(".") or not Path(name).is_file() or Path(name).is_symlink():
                continue
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, root / name)
    elif scenario != "cv":
        (root / "orders.py").write_text('''import sqlite3
from pricing import total


class Orders:
    def __init__(self, items=[]):
        self.items = items

    def add(self, price):
        self.items.append(price)

    def checkout(self):
        with sqlite3.connect("sales.db") as db:
            db.execute("INSERT INTO sales(amount) VALUES (?)", (total(self.items),))
''')
        (root / "pricing.py").write_text('''def total(prices):
    """Apply 10% off orders of $100 or more."""
    subtotal = sum(prices)
    return subtotal * 0.9 if subtotal > 100 else subtotal
''')
        (root / "README.md").write_text(
            "Each order starts with a separate cart. Orders of $100 or more receive a 10% discount. "
            "SQLite is provisioned externally."
        )
        if scenario == "backlog":
            (root / "examples").mkdir()
            (root / "examples/cart.py").write_text(
                "from orders import Orders\n\ncart = Orders()\ncart.add_item(100)\ncart.checkout()\n"
            )
            (root / "tests").mkdir()
            (root / "tests/test_pricing.py").write_text(
                "from pricing import total\n\ndef test_small_cart():\n    assert total([20]) == 20\n"
            )
    settings = root / ".mira"
    settings.mkdir(exist_ok=True)
    if model in BASALT:
        profile = load_model_registry(Path.cwd()).profile(model)
        if not profile:
            raise RuntimeError(f"Missing configured profile {model}")
        alias, values = model, profile.values.copy()
        if values.get("api_key"):
            os.environ["MIRA_LIVE_REVIEW_KEY"] = values["api_key"]
            values["api_key"] = "${MIRA_LIVE_REVIEW_KEY}"
    else:
        name, endpoint = MODELS[model]
        alias = "live-review"
        values = dict(provider="openai", model=name, api_base=endpoint, api_key="lm-studio")
    (settings / "models.yml").write_text(yaml.safe_dump({"models": {alias: values}}), encoding="utf-8")
    (settings / "settings.yml").write_text(yaml.safe_dump({
        "models": {"main": alias, "context_limit_tokens": 64000}
    }), encoding="utf-8")
    return root


async def submit(app, pilot, text):
    prompt = app.query_one("#prompt", PromptBox)
    while not app.ready or app.team_ui.toggling or prompt.disabled:
        await asyncio.sleep(0.1)
    app.action_focus_prompt()
    prompt.value = text
    await pilot.press("enter")


async def review(scenario, model):
    root = workspace(scenario, model)
    original = source_snapshot(root)
    os.environ["MIRA_SESSION_DIR"] = str(root / ".mira" / "_sessions")
    application = await MiraApplication.start(workspace=root)
    try:
        lead = await application.open_session()
        app = MiraApp(workspace=root, prebuilt={"application": application, "core_session": lead})
        application.frontend = TextualFrontend(app)
        async with app.run_test(size=(150, 46)) as pilot:
            await submit(app, pilot, "/team ")
            while not lead.team_enabled:
                await asyncio.sleep(0.1)
            prompt = {"backlog": BACKLOG, "independent": INDEPENDENT, **PEER_SCENARIOS}.get(scenario, REVIEW)
            await submit(app, pilot, prompt)
            quiet = 0
            question_after = None
            follow_up = False
            finish = "Please finish the review and give me whatever findings you can verify."
            stopped = None
            while quiet < 8:
                await asyncio.sleep(1)
                snapshot = lead.team_snapshot()
                members = snapshot["members"]
                active = [m for m in members if m["status"] in {"starting", "recruiting", "running"}]
                if snapshot["lead"]["status"] in ("error", "interrupted"):
                    raise RuntimeError("Lead failed. Inspect the saved session before retrying.")
                if any(m["status"] in {"error", "interrupted"} for m in members):
                    raise RuntimeError("Teammate failed. Inspect the saved session before retrying.")
                if snapshot["pending_requests"]:
                    raise RuntimeError("Unexpected interaction. Inspect retained evidence.")
                if question_after is None and len(members) == 2 and active and lead.runtime_state == "ready":
                    if scenario == "progress":
                        await submit(app, pilot, "How's the review going?")
                        question_after = len(snapshot["board"])
                    elif scenario == "interrupt":
                        if await lead.stop_teammate(active[0]["id"]):
                            stopped = active[0]["name"]
                            # Let the lifecycle wake finish before asking a separate question.
                            await pilot.pause()
                            await asyncio.sleep(1)
                            while lead.runtime_state != "ready" or app.busy:
                                await asyncio.sleep(0.2)
                            question_after = len(lead.team_snapshot()["board"])
                            await submit(app, pilot, "What's happening with the review?")
                if scenario == "interrupt" and question_after is not None and not follow_up:
                    replies = snapshot["board"][question_after:]
                    if lead.runtime_state == "ready" and any(m["sender"] == "Lead" and m["recipient"] in ("You", "everyone")
                                                             for m in replies):
                        await submit(app, pilot, finish)
                        follow_up = True
                busy = active or lead.runtime_state != "ready" or snapshot["lead"]["unread"]
                quiet = 0 if busy else quiet + 1
            board = snapshot["board"]
            visible = {getattr(w, "team_message_id", None) for w in app.query_one("#chat-log", ChatLog).query(".message")}
            for message in board:
                print(message["sender"], message["recipient"], message["content"][:240], flush=True)
            directory = root / ".mira" / "_sessions" / lead.id
            expected = load_model_registry(root).profile(model).identity if model in BASALT else MODELS[model][0]
            compactions = print_usage(directory, expected)
            team = json.loads((directory / "team.json").read_text(encoding="utf-8"))
            reports = {m["sender_key"] for m in team["mail"]["board"]
                       if m["recipient_key"] == "Lead" and m["kind"] != "work" and m["state"] == "presented"}
            answers = [m for m in board if m["sender"] == "Lead" and m["recipient"] in ("everyone", "You")]
            if scenario in PEER_SCENARIOS:
                peers = {m["id"] for m in members}
                mail = team["mail"]["board"]
                exchanges = [m for m in mail if m["sender_key"] in peers and m["recipient_key"] in peers]
                finals = [m for m in answers if not m.get("progress")]
                print("Peer messages", len(exchanges), "Lead publications", len(answers), "finals", len(finals),
                      "Lead status", snapshot["lead"]["status"], flush=True)
                check_delivery(snapshot, mail)
                assert len(finals) == 1 and answers[-1] == finals[0], "Expected one concluding synthesis"
                last_report = max((m["sequence"] for m in mail if m["sender_key"] in peers
                                   and m["recipient_key"] == "Lead"), default=0)
                if last_report and sum(m["sequence"] > last_report for m in answers) > 1:
                    raise DeliveryError("Multiple Lead publications after the last report")
                check_review(mail, peers, answers[-1]["sequence"], peer_only=True)
                if scenario == "peer_verify":
                    assert "100" in answers[-1]["content"], "Missing discount boundary"
            assert len(members) == 2 and answers and all(m["id"] in visible for m in answers)
            assert not any("[Shared task registry notification]" in m["content"] for m in board)
            if scenario in ("progress", "interrupt"):
                assert question_after is not None, "No opportunity for a mid-review question"
                replies = [m for m in board[question_after:] if m in answers]
                assert len(replies) >= (2 if scenario == "interrupt" else 1), "Missing reply after question"
                question = "What's happening with the review?" if stopped else "How's the review going?"
                assert any(e["type"] == "user" and e["text"] == question for e in lead.record["events"])
                if stopped:
                    assert any(e["type"] == "user" and e["text"] == finish for e in lead.record["events"])
                    status = replies[0]["content"].casefold()
                    assert stopped.casefold() in status and any(word in status for word in
                        ("stop", "interrupt", "cancel", "recover", "unavailable")), "Check interrupted status"
            if scenario != "interrupt":
                assert all(m["id"] in reports for m in members), "Missing specialist result"
                assert all(m["status"] == "idle" for m in members)
            if scenario in ("review", "repository", "independent"):
                assert not team.get("work", {}).get("items"), "Ordinary review created redundant shared tasks"
                check_review(team["mail"]["board"], {m["id"] for m in members}, answers[-1]["sequence"],
                             independent=scenario == "independent")
                if scenario != "repository":
                    assert not compactions, "Small review required compaction"
                    summary = answers[-1]["content"].casefold()
                    assert "sqlite" in summary and ("mutable" in summary or "100" in summary), "Check seeded findings"
            if scenario == "backlog":
                items = team.get("work", {}).get("items")
                assert items and len(items) >= 3, "Missing documentation, example or test backlog item"
                assert all(row["status"] == "completed" for row in items.values()), "Backlog incomplete"
                assert {row["owner"] for row in items.values()} == {m["id"] for m in members}
                assert not compactions, "Small backlog required compaction"
                returned = [m for m in team["mail"]["board"] if m["kind"] == "result"]
                for key, row in items.items():
                    prefix = f"Completed #{key} {row['subject']}\n"
                    result, = [m for m in returned if m["content"].startswith(prefix)]
                    assert result["sender_key"] == row["owner"] and result["recipient_key"] == "Lead"
                    assert result["state"] == "presented" and result["content"][len(prefix):].strip()
                    assert result["id"] not in visible
                assert answers[-1]["sequence"] > max(m["sequence"] for m in returned)
            print("Delivery checks passed. Review accuracy and discussion in the retained session.", flush=True)
    finally:
        await application.shutdown()
        if source_snapshot(root) != original:
            raise DeliveryError("Review changed the workspace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["review", "independent", "progress", "interrupt", "backlog", "repository", *PEER_SCENARIOS])
    parser.add_argument("--model", choices=[*MODELS, *BASALT], default="gemma")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    # Provider clients can reuse connections across otherwise independent apps.
    failures = 0
    delivery_failed = False
    with asyncio.Runner() as runner:
        for attempt in range(args.repeat):
            started = time.monotonic()
            try:
                runner.run(asyncio.wait_for(review(args.scenario, args.model), timeout=1200))
            except (AssertionError, TimeoutError, RuntimeError) as exc:
                failures += 1
                delivery_failed |= isinstance(exc, DeliveryError)
                print("Failed", repr(exc), flush=True)
                if args.repeat == 1:
                    raise
            finally:
                print(f"Attempt {attempt + 1} took {time.monotonic() - started:.1f}s", flush=True)
    print(f"{args.repeat - failures}/{args.repeat} passed")
    allowed = args.repeat // 5 if args.scenario in PEER_SCENARIOS else 0
    raise SystemExit(int(delivery_failed or failures > allowed))
