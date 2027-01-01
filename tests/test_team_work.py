"""Shared work through production mail, independent graphs and SQLite checkpoints."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import ToolMessage

from agent.execution import executable_tool_registry
from agent.teams import views
from agent.teams.construction import TeamConstruction
from agent.teams.delivery import TeamDelivery
from agent.teams.lifecycle import TeamBinding
from agent.teams.middleware import TeamCommunicationMiddleware
from agent.teams.registry import TeamRegistry
from agent.teams.work import Mutation, Shutdown
from agent.teams.work_store import check_checkpoint, read_work
from agent.teams.work_tools import LEAD_TOOLS, MEMBER_TOOLS, TOOLS
from core.execution.recovery import RecoveryError
from mira import MiraApplication
from tests.support.scripted import Frontend, answer, inputs, results, start_scripted, state
from tests.test_agent_teams import recruit
from tests.test_team_communication import ManualTimer, bounded, send


def tool(name, cid, **args):
    return {"name": name, "id": cid, "args": args}


def create(subject, *deps):
    return tool("team_work_create", "create-" + subject, subject=subject, description=subject, blocked_by=list(deps))


class RecordingTransport:
    """Accept batches without an SDK, a session, a checkpointer or native middleware."""

    def __init__(self):
        self.registry = TeamRegistry()
        self.accepting = True
        self.batches = []
        self.available = True

    def recruited_members(self):
        return self.registry.members

    def snapshot(self):
        # Opaque identifiers satisfy the existing on-disk association format.
        return [{"member": {"id": m.id, "thread_id": m.id, "session_id": m.id}, "task": {"task_id": m.id}}
                for m in self.recruited_members()]

    def wake(self, member, messages):
        if not self.available:
            return False
        self.batches.append((member.id, messages))
        return True

    def failed_run(self, member):
        return member.status == "error"

    def recovery_status(self, member):
        return None

    def recovery_ready(self, member):
        return False

    def stoppable(self, member):
        return False

    def archive(self):
        return [record["member"] for record in self.snapshot()]

    async def restore(self, saved, work):
        raise RecoveryError("This transport has no recovery support.")

    def begin_close(self):
        self.accepting = False

    async def close(self, *, persist):
        self.begin_close()


class RegistryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.transport = RecordingTransport()
        self.delivery = TeamDelivery(root / "team.json", self.transport)
        self.addAsyncCleanup(self.delivery.close, persist=False)
        self.a = self.transport.registry.reserve("Ada", "Work")
        self.b = self.transport.registry.reserve("Bo", "Work")
        self.delivery.main = SimpleNamespace(id="Lead", record={}, store=Mock(), frontend=Mock(), runtime_state="running")
        self.transport.available = False
        self.work = self.delivery.work
        self.mail = self.delivery.mail

    def call(self, actor, spec):
        return json.loads(self.work.call(actor, "original-turn", spec, checkpoint_id="source"))

    def reject(self, actor, spec):
        before = self.delivery._snapshot()
        with self.assertRaises(ValueError):
            self.call(actor, spec)
        self.assertEqual(self.delivery._snapshot(), before)

    def present(self, key):
        messages = []
        for mail in self.mail.pending(key):
            messages.append(mail.input())
            self.mail.accept(mail, messages[-1].id)
        self.mail.model_input(key, messages)

    async def test_transfer_failed_assignment_preserves_dependency_and_owner(self):
        self.call(None, create("backend"))
        self.call(None, create("frontend", "1"))
        self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Ada"))
        self.call(self.a, tool("team_work_claim", "start", task_id="1"))
        self.a.status, self.b.status = "error", "idle"
        transfer = tool("team_work_assign", "retry", task_id="1", owner="Bo")
        self.reject(None, transfer)
        self.transport.recovery_ready = lambda member: True
        self.transport.recovery_status = lambda member: "none"
        self.call(None, transfer)
        self.assertEqual(self.work.state.items["1"].owner, self.b.id)
        self.assertEqual(self.work.state.items["1"].status, "pending")
        self.assertEqual(self.work.state.blockers(self.work.state.items["2"]), ["1"])
        self.reject(self.a, tool("team_work_complete", "old", task_id="1", result="stale"))
        self.call(self.b, tool("team_work_claim", "claim", task_id="1"))
        self.call(self.b, tool("team_work_complete", "finish", task_id="1", result="done"))
        self.assertTrue(self.work.state.eligible("2"))

    async def test_transport_without_local_sessions_delivers_and_retries_notices(self):
        self.transport.available = True
        self.mail.commit(self.a, "report", "Lead", "Read first")
        self.assertFalse(self.call(None, create("one"))["notifications"])
        self.assertFalse(self.call(None, create("two"))["notifications"])
        first = tool("team_work_assign", "first", task_id="1", owner="Ada")
        second = tool("team_work_assign", "second", task_id="2", owner="Bo")
        deferred, = self.call(None, first)["notifications"]
        result = self.call(None, second)
        published, = result["notifications"]
        self.assertEqual([deferred["status"], published["status"]], ["deferred", "published"])
        recipient, batch = self.transport.batches[0]
        self.assertEqual(recipient, self.b.id)
        self.assertIn("assigned: #2", batch[0].content)
        self.assertNotIn(published["notice_id"], batch[0].content)
        self.assertEqual(self.call(None, second), result)
        self.assertEqual(len(self.transport.batches), 1)
        self.assertEqual(self.mail.unread_count(recipient), 1)
        self.delivery.model_input(self.b, batch)
        self.assertEqual(self.mail.unread_count(recipient), 0)

        self.transport.available = False
        self.present("Lead")
        self.delivery.model_input(None, [])
        notice = self.mail.board[-1]
        self.assertIn("assigned: #1", notice.content)
        self.assertIsNone(self.mail.public_entry(notice.sequence))
        self.assertEqual(notice.state, "pending")
        self.assertEqual(len(self.transport.batches), 1)
        self.transport.available = True
        self.delivery._dispatch(self.a.id, explicit=True)
        self.delivery.model_input(None, [])
        self.assertEqual(len(self.transport.batches), 2)
        self.assertEqual(self.transport.batches[-1][0], self.a.id)
        self.assertEqual(notice.state, "accepted")
        self.assertEqual(len(self.mail.board), 3)

    async def test_pending_mail_reports_stopped_owner_without_starting_work(self):
        self.a.status = "stopped"
        confirmation = self.delivery.send(None, "follow-up", "Ada", "What did you find?")
        self.assertIn("Ada is stopped", confirmation)
        self.assertIn("queued", confirmation)
        self.assertEqual(self.mail.unread_count(self.a.id), 1)
        self.assertFalse(self.transport.batches)

    async def test_unsupported_local_controls_fail_closed(self):
        binding = TeamBinding(self.delivery)
        owner = SimpleNamespace(_team=binding, team_enabled=True)
        self.assertIsNone(views.teammate_inspection(owner, self.a.id))
        self.assertFalse(await views.recover_teammate(owner, self.a.id))
        self.assertFalse(await views.abandon_teammate(owner, self.a.id))
        self.assertFalse(await views.stop_teammate(owner, self.a.id))
        with self.assertRaisesRegex(ValueError, "local task transport"):
            TeamConstruction(binding, planning=False)
        self.assertFalse(self.transport.batches)

    async def test_unsupported_restore_keeps_durable_work_intact(self):
        self.call(None, create("one"))
        path = self.delivery.path
        before = path.read_bytes()
        restored = TeamDelivery(path, RecordingTransport())
        self.addAsyncCleanup(restored.close, persist=False)
        restored.main = SimpleNamespace(id=path.parent.name)
        restored.restoring = True
        with self.assertRaisesRegex(RecoveryError, "no recovery support"):
            await restored.restore(TeamDelivery.read(path))
        self.assertFalse(restored.accepting)
        self.assertEqual(path.read_bytes(), before)

    async def test_completion_commits_one_directed_report_per_item_with_rollback(self):
        for key in ("1", "2"):
            self.call(None, create("Review " + key))
            self.call(self.a, tool("team_work_claim", "claim-" + key, task_id=key))
        self.reject(self.a, tool("team_work_complete", "missing", task_id="1"))
        for invalid in ("", "  ", None, 3):
            self.reject(self.a, tool("team_work_complete", "bad", task_id="1", result=invalid))
        finish = tool("team_work_complete", "done", task_id="1", result="Shared cart")
        before = self.delivery.path.read_bytes()
        with patch("agent.teams.delivery.write_json_atomically", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.call(self.a, finish)
        self.assertEqual(before, self.delivery.path.read_bytes())
        self.assertFalse(self.mail.board)
        self.assertFalse(self.mail.pending("Lead"))
        self.assertEqual(self.work.state.items["1"].status, "in_progress")

        saved = self.call(self.a, finish)
        self.assertEqual(self.work.state.items["2"].status, "in_progress")
        self.assertEqual(self.call(self.a, finish), saved)
        self.call(self.a, tool("team_work_complete", "repeat", task_id="1", result="Replacement"))
        self.call(self.a, tool("team_work_complete", "second", task_id="2", result="Shared cart"))
        reports = self.mail.pending("Lead")
        self.assertEqual([m.content for m in reports],
                         ["Completed #1 Review 1\nShared cart", "Completed #2 Review 2\nShared cart"])
        self.assertTrue(all(m.kind == "result" for m in reports))
        self.assertEqual([self.mail.public_entry(m.sequence)["content"] for m in reports],
                         [m.content for m in reports])
        self.assertTrue(self.mail.has_reply(self.a, "original-turn"))
        stored = TeamDelivery.read(self.delivery.path)
        self.assertEqual(read_work(stored, self.delivery.path.parent.name), self.work.state)
        self.assertEqual(len(stored["mail"]["board"]), 2)

    async def test_legacy_completion_replays_without_creating_a_report(self):
        self.call(None, create("Review"))
        self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Ada"))
        self.call(self.a, tool("team_work_start", "start", task_id="1"))
        # Reconstruct the former committed mutation with no findings or result mail.
        legacy = tool("team_work_complete", "old", task_id="1")
        self.work.state.items["1"].status = "completed"
        self.work.state.calls[self.a.id]["old"] = Mutation(
            name="TaskComplete", args=legacy["args"], checkpoint_id="source",
            content=json.dumps({"result": {"status": "completed"}, "notifications": []}),
        )
        self.work.state = read_work(self.delivery._snapshot(), self.delivery.path.parent.name)
        self.assertEqual(self.call(self.a, legacy)["result"]["status"], "completed")
        self.assertFalse(self.mail.pending("Lead"))

    async def test_old_mutation_and_checkpoint_match_after_rename(self):
        spec = create("Build")
        expected = self.call(None, spec)
        record = self.work.state.calls["Lead"][spec["id"]]
        record.name = "TaskCreate"
        result = ToolMessage(record.content, name=record.name, tool_call_id=spec["id"],
                             additional_kwargs={"mira_work": self.work.state.team_id})
        session = SimpleNamespace(id="x", agent=AsyncMock(), checkpointer=AsyncMock())
        session.agent.aget_state.return_value = SimpleNamespace(values={"messages": [result]})
        self.work.state = read_work(self.delivery._snapshot(), self.delivery.path.parent.name)
        await check_checkpoint(session, "Lead", self.work.state)
        self.assertEqual(self.call(None, spec), expected)
        self.assertEqual(len(self.work.state.items), 1)
        self.assertNotIn("TaskCreate", TOOLS)
        self.reject(None, {**spec, "id": "new", "name": "TaskCreate"})

    async def test_recruitment_respects_existing_ownership_and_rolls_back_failed_launch(self):
        self.call(None, create("Build"))
        self.call(None, create("Review", "1"))
        before = self.delivery._snapshot()
        with self.assertRaises(OSError):
            with self.work.recruitment_assignment(self.a, "2"):
                self.assertEqual(self.a.deferred_task, "2")
                raise OSError("save failed")
        self.assertEqual(self.delivery._snapshot(), before)
        self.assertIsNone(self.a.deferred_task)
        self.work.recruitable_task("1")
        self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Bo"))
        with self.assertRaises(ValueError):
            with self.work.recruitment_assignment(self.a, "1"):
                self.fail("Ownership changed during launch")
        self.call(self.b, tool("team_work_claim", "claim", task_id="1"))
        self.call(self.b, tool("team_work_complete", "finish", task_id="1", result="Built"))
        with self.assertRaises(ValueError):
            self.work.recruitable_task("1")

    async def test_deferred_owner_cannot_take_any_other_assignment(self):
        self.call(None, create("Build"))
        self.call(None, create("Deploy", "1"))
        self.call(None, create("Unrelated"))
        self.call(None, create("Review", "2"))
        with self.work.recruitment_assignment(self.a, "4"):
            pass
        for key in ("2", "1", "3"):
            with self.subTest(task=key):
                before = self.delivery._snapshot()
                with self.assertRaisesRegex(ValueError, "Ada.*#2.*another teammate"):
                    self.call(None, tool("team_work_assign", "assign", task_id=key, owner="aDA"))
                self.assertEqual(self.delivery._snapshot(), before)
        self.reject(None, tool("team_work_assign", "move", task_id="4", owner="Bo"))
        self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Bo"))
        self.assertEqual(self.work.state.items["1"].owner, self.b.id)

    async def test_transitions_roles_replay_and_cycles(self):
        a, b = self.a, self.b
        self.reject(a, create("one"))
        self.reject(None, create("missing", "2"))
        self.call(None, create("one"))
        self.call(None, create("two", "1"))
        self.call(None, create("three", "2", "1"))
        duplicate = self.call(None, {**create("three", "1", "2", "1"), "id": "duplicate"})
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual((duplicate["result"]["id"], duplicate["notifications"]), ("3", []))
        self.reject(None, tool("team_work_set_dependencies", "cycle", task_id="1", blocked_by=["3"]))
        self.reject(None, tool("team_work_assign", "bad", task_id="1", owner="Lead"))
        self.reject(None, tool("team_work_claim", "bad", task_id="1"))
        self.reject(a, tool("team_work_claim", "blocked", task_id="2"))
        self.reject(a, tool("team_work_claim", "steal", task_id="1", owner="Ada"))
        self.reject(b, tool("team_work_complete", "bad", task_id=1, result="Reviewed"))
        self.call(None, tool("team_work_assign", "assign", task_id="2", owner="ada"))
        self.reject(None, tool("team_work_set_dependencies", "late", task_id="2", blocked_by=[]))
        self.reject(a, tool("team_work_start", "blocked", task_id="2"))
        self.reject(a, tool("team_work_claim", "mine-blocked", task_id="2"))
        self.reject(b, tool("team_work_claim", "steal", task_id="2"))
        claim = tool("team_work_claim", "claim", task_id="1")
        won = self.call(b, claim)
        self.assertEqual(won["result"]["status"], "in_progress")
        self.reject(None, tool("team_work_assign", "late", task_id="1", owner="Ada"))
        self.reject(a, tool("team_work_complete", "steal", task_id="1", result="Reviewed"))
        done = self.call(b, tool("team_work_complete", "done", task_id="1", result="Reviewed"))
        self.assertEqual([n["kind"] for n in done["notifications"]], ["dependency_ready"])
        self.assertFalse(self.call(b, tool("team_work_complete", "again", task_id="1", result="Reviewed"))["notifications"])
        self.assertEqual(self.call(b, claim), won)
        self.reject(b, tool("team_work_complete", "claim", task_id="1", result="Reviewed"))
        self.reject(a, tool("team_work_complete", "early", task_id="2", result="Reviewed"))
        self.reject(b, tool("team_work_claim", "mine-completed", task_id="1"))
        started = self.call(a, tool("team_work_claim", "mine", task_id="2"))
        self.assertEqual(started["result"]["status"], "in_progress")
        self.assertEqual(started["notifications"], [])
        self.assertEqual(self.call(a, tool("team_work_start", "start", task_id="2")), started)
        a.status = "idle"
        row = self.call(None, tool("team_work_get", "read-owner", task_id="2"))["result"]
        self.assertEqual((row["owner_execution"], row["status"]), ("idle", "in_progress"))
        self.assertEqual(self.call(None, tool("team_work_get", "get", task_id="3"))["result"]["unresolvedBlockers"], ["2"])

    async def test_deferred_edges_survive_restore_and_supersede(self):
        self.mail.commit(self.a, "report", "Lead", "Read first")
        self.call(None, create("one"))
        self.call(None, create("two", "1"))
        result = self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Ada"))
        self.assertEqual(result["notifications"][0]["status"], "deferred")
        saved = self.delivery.read(self.delivery.path)
        self.work.state = read_work(saved, self.delivery.path.parent.name)
        self.work.flush(None)
        self.assertEqual(len(self.mail.board), 1)
        self.present("Lead")
        self.work.flush(None)
        self.work.flush(None)
        mail = self.mail.board[-1]
        self.assertEqual((mail.sender, mail.recipient, mail.origin), ("Lead", "Ada", "original-turn"))
        self.assertEqual(len(self.mail.board), 2)
        self.present(self.a.id)
        self.mail.commit(self.a, "report2", "Lead", "Hold")
        self.call(None, tool("team_work_assign", "blocked", task_id="2", owner="Ada"))
        self.assertEqual([n.task_id for n in self.work.state.pending], ["2"])
        self.call(None, tool("team_work_assign", "replace", task_id="2", owner="Bo"))
        self.assertFalse(self.work.state.pending)
        self.present("Lead")
        self.work.flush(None)
        self.assertFalse(any(m.recipient == "Ada" and "two" in m.content for m in self.mail.board))

    async def test_atomic_failure_and_incompatible_snapshots(self):
        self.call(None, create("one"))
        before = self.delivery.path.read_bytes()
        with patch("session.store._replace_with_retry", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                self.call(None, create("failed"))
        self.assertEqual(self.delivery.path.read_bytes(), before)
        self.assertFalse(self.mail.board)
        self.assertEqual(self.work.state.next_id, 2)
        self.assertNotIn("create-failed", self.work.state.calls["Lead"])
        image = json.loads(before)
        image["work"]["items"]["1"]["subject"] = "corrupt"
        with self.assertRaisesRegex(RecoveryError, "checksum"):
            read_work(image, self.delivery.path.parent.name)
        with self.assertRaisesRegex(RecoveryError, "Wrong Lead"):
            read_work(json.loads(before), "wrong-team")
        result = ToolMessage("unknown", name="team_work_create", tool_call_id="missing",
                             additional_kwargs={"mira_work": self.work.state.team_id})
        session = SimpleNamespace(id="x", agent=AsyncMock(), checkpointer=AsyncMock())
        session.agent.aget_state.return_value = SimpleNamespace(values={"messages": [result]})
        with self.assertRaisesRegex(RecoveryError, "conflicts"):
            await check_checkpoint(session, "Lead", self.work.state)
        session.checkpointer.aget_tuple.return_value = None
        with self.assertRaisesRegex(RecoveryError, "Missing shared work checkpoint"):
            await check_checkpoint(session, "Lead", self.work.state)

    async def test_wrong_invocation_identity_and_tool_rejected(self):
        middleware = TeamCommunicationMiddleware(self.delivery, None)
        request = SimpleNamespace(tool_call=create("x"), runtime=SimpleNamespace(execution_info=None, context=None),
                                  tool=TOOLS["team_work_create"])
        handler = AsyncMock()
        self.assertEqual((await middleware.awrap_tool_call(request, handler)).status, "error")
        with patch.object(self.delivery, "execution", return_value=Mock()):
            request.tool = TOOLS["team_work_get"]
            self.assertEqual((await middleware.awrap_tool_call(request, handler)).status, "error")
        handler.assert_not_awaited()
        self.assertFalse(self.work.state.items)

    async def test_recovery_stops_at_second_missing_input(self):
        mail, _ = self.mail.commit(None, "turn", "Ada", "Hold execution")
        self.delivery._recovery_mail[self.a.id] = [mail]
        self.delivery.model_input(self.a, [])
        self.assertTrue(self.delivery.awaiting_recovery_mail(self.a))
        with self.assertRaisesRegex(RecoveryError, "Recovery mail"):
            self.delivery.model_input(self.a, [])
        self.assertEqual(self.mail.pending(self.a.id), [mail])

    async def test_inspection_cannot_authorize_a_later_epoch(self):
        self.call(None, create("one"))
        self.call(None, create("two"))
        middleware = TeamCommunicationMiddleware(self.delivery, self.a)
        runtime = SimpleNamespace(state={"messages": []}, execution_info=SimpleNamespace(checkpoint_id="test"))
        handler = AsyncMock()
        with patch.object(self.delivery, "execution", return_value="turn"):
            read = SimpleNamespace(tool_call=tool("team_work_get", "read", task_id="2"), runtime=runtime,
                                   tool=TOOLS["team_work_get"])
            result = await middleware.awrap_tool_call(read, handler)
            self.assertEqual(result.status, "success")
            claim = SimpleNamespace(tool_call=tool("team_work_claim", "take", task_id="2"), runtime=runtime,
                                    tool=TOOLS["team_work_claim"])
            for name in ("TaskGet", "TaskList", result.name):
                runtime.state["messages"] = [result.model_copy(update={"name": name})]
                middleware._require_inspection(claim)
            self.call(None, tool("team_work_set_dependencies", "block", task_id="2", blocked_by=["1"]))
            self.call(None, tool("team_work_set_dependencies", "release", task_id="2", blocked_by=[]))
            rejected = await middleware.awrap_tool_call(claim, handler)
            self.assertEqual(rejected.status, "error")
            self.assertIn("Inspect", rejected.content)
            self.assertTrue(self.work.state.eligible("2"))

    async def test_waiting_member_cannot_be_shut_down_by_a_stale_tool_call(self):
        self.a.status = "waiting"
        self.reject(None, tool("team_shutdown_request", "blocked", owner="Ada"))
        self.assertFalse(self.mail.pending(self.a.id))
        self.assertFalse(self.work.state.shutdown)
        self.call(None, tool("team_shutdown_request", "other", owner="Bo"))
        self.a.status = "idle"
        self.call(None, tool("team_shutdown_request", "resumed", owner="Ada"))

    async def test_refusal_and_unpresented_or_stale_acknowledgements(self):
        self.call(None, create("one"))
        request = self.call(None, tool("team_shutdown_request", "early", owner="Ada"))["result"]
        self.call(None, tool("team_work_assign", "assign", task_id="1", owner="Ada"))
        reply = tool("team_shutdown_respond", "reply", request_id=request["request_id"], accept=True)
        self.assertIsNone(self.work.pending_shutdown(self.a.id))
        self.reject(self.a, reply)
        self.present(self.a.id)
        self.assertEqual(self.work.pending_shutdown(self.a.id).request_id, request["request_id"])
        self.assertIsNone(self.work.pending_shutdown(self.b.id))
        self.reject(self.b, reply)
        self.assertEqual(self.call(self.a, reply)["result"]["status"], "shutdown_refused")
        self.assertIsNone(self.work.pending_shutdown(self.a.id))
        self.assertFalse(self.work.acknowledged(self.a.id))
        self.reject(self.a, {**reply, "id": "again"})
        self.assertIn("shutdown_refused", self.mail.board[-1].content)

    async def test_new_claim_invalidates_presented_shutdown_consent(self):
        self.call(None, create("ready"))
        request = self.call(None, tool("team_shutdown_request", "stop", owner="Ada"))["result"]
        self.present(self.a.id)
        self.call(self.a, tool("team_shutdown_respond", "yes", request_id=request["request_id"], accept=True))
        self.assertFalse(self.work.acknowledged(self.a.id))
        self.present("Lead")
        self.assertTrue(self.work.acknowledged(self.a.id))
        self.call(self.a, tool("team_work_claim", "claim", task_id="1"))
        self.call(self.a, tool("team_work_complete", "complete", task_id="1", result="Reviewed"))
        self.assertFalse(self.work.acknowledged(self.a.id))


class NativeWorkTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def test_settled_disband_only_requires_ack_for_requested_shutdown(self):
        async def script(messages):
            if not inputs(messages)[0].startswith("Your name is") and "hire" not in results(messages):
                return answer("", recruit("Ada", "hire"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app.open_session()
        await main.enable_team()
        await bounded(main.prompt("Recruit Ada"))
        local = main._team.local
        ada = local.registry.resolve("Ada")
        await bounded(local._threads[ada.thread_id].job)
        self.assertFalse(main.team_disband_needs_confirmation())
        shutdown = main._team.delivery.work.state.shutdown
        for accepted in (None, False, True):
            # Even a yes needs its delivery receipts before the exchange is settled.
            shutdown[ada.id] = Shutdown(request_id="check", accepted=accepted)
            self.assertTrue(main.team_disband_needs_confirmation())
            with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                await main.disband_team(confirmed=False)
        shutdown.clear()
        await main.disband_team(confirmed=False)
        self.assertFalse(main.team_enabled)

    async def test_lead_reconciles_duplicate_qa_assignment_through_owner(self):
        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if prompts[0].startswith("Your name is QA"):
                key = "2" if "close the duplicate" in repr(prompts) else "1"
                if "inspect" not in done:
                    return answer("", tool("team_work_list", "inspect"))
                if "claim" + key not in done:
                    return answer("", tool("team_work_claim", "claim" + key, task_id=key))
                if "finish" + key not in done:
                    return answer("", tool("team_work_complete", "finish" + key, task_id=key, result="Verified"))
                return answer("Verified")
            for step in (create("Verify API"), create("Assignment for QA"), recruit("QA", "hire")):
                if step["id"] not in done:
                    return answer("", step)
            if prompts[-1].startswith("Reconcile the shared task board") and "ask" not in done:
                self.assertIn("ask its owner to claim and complete", prompts[-1])
                self.assertIn("Verify the board", prompts[-1])
                return answer("", send("QA", "Please close the duplicate", "ask"))
            return answer("Checked")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Verify API"))
        local = main._team.local
        thread = local._threads[local.registry.resolve("QA").thread_id]
        await bounded(thread.job)
        for delay in (5, 0, 5):
            clock.fire(delay)
            await bounded(delivery._main_job)
            await bounded(thread.job)
        self.assertEqual(len(clock.calls), 3)
        notice, = [e for e in main.record["events"] if "team_board" in e.get("metadata", {})]
        self.assertIn("2 of 2 complete", notice["text"])
        self.assertEqual([row["owner"] for row in notice["metadata"]["team_board"]], ["QA", "QA"])
        self.assertFalse(delivery.work.state.shutdown)
        self.assertFalse(main.team_disband_needs_confirmation())
        await main.disband_team(confirmed=False)
        self.assertFalse(main.team_enabled)

    async def test_unfinished_notice_waits_for_last_idle_teammate(self):
        release = asyncio.Event()

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Ada"):
                await release.wait()
                return answer("NO_UPDATE")
            if "create-backend" not in results(messages):
                return answer("", create("backend"))
            if "hire" not in results(messages):
                return answer("", recruit("Ada", "hire"))
            if inputs(messages)[-1].startswith("Reconcile the shared task board"):
                return answer("Backend needs credentials.")
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        await bounded(main.prompt("Setup"))
        local = main._team.local
        member = local.registry.resolve("Ada")
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        self.assertFalse(any("team_board" in event.get("metadata", {}) for event in main.record["events"]))
        release.set()
        await bounded(local._threads[member.thread_id].job)
        self.assertEqual(member.status, "idle")
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(delivery.mail.board[-1].content, "Backend needs credentials.")
        await bounded(main.prompt("Show me the task board"))
        self.assertEqual(len(clock.calls), 1)
        notice, = [e for e in main.record["events"] if "team_board" in e.get("metadata", {})]
        self.assertIn("0 of 1 complete", notice["text"])
        self.assertEqual(notice["metadata"]["team_board"][0]["subject"], "backend")
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        reopened = await fresh.open_session(main.id)
        self.assertIsNone(reopened._team.delivery._main_timer)
        await bounded(reopened.prompt("Show me the task board"))
        self.assertIsNone(reopened._team.delivery._main_timer)
        self.assertEqual([e for e in reopened.record["events"] if "team_board" in e.get("metadata", {})], [notice])

    async def test_unfinished_notice_waits_for_lead_to_consume_report(self):
        release = asyncio.Event()

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Ada"):
                await release.wait()
                return answer("Reviewed the contract.")
            if "create-backend" not in results(messages):
                return answer("", create("backend"))
            if "hire" not in results(messages):
                return answer("", recruit("Ada", "hire"))
            return answer("Review status")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Setup"))
        local = main._team.local
        member = local.registry.resolve("Ada")
        release.set()
        await bounded(local._threads[member.thread_id].job)
        self.assertFalse(any("team_board" in event.get("metadata", {}) for event in main.record["events"]))
        clock.fire(5)
        await bounded(delivery._main_job)
        self.assertFalse(any("team_board" in event.get("metadata", {}) for event in main.record["events"]))
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(sum("team_board" in e.get("metadata", {}) for e in main.record["events"]), 1)
        self.assertEqual(len(clock.calls), 2)

    async def test_deferred_publish_failure_restarts_with_original_notice(self):
        deciding, reported = asyncio.Event(), asyncio.Event()

        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if prompts[0].startswith("Your name is Ada"):
                if "report" not in done:
                    await deciding.wait()
                    return answer("", send("Lead", "Read me first", "report"))
                reported.set()
                return answer("Idle")
            if "hire" not in done:
                return answer("", recruit("Ada", "hire"))
            if "create-next" not in done:
                return answer("", create("next"))
            if "assign" not in done:
                deciding.set()
                await reported.wait()
                return answer("", tool("team_work_assign", "assign", task_id="1", owner="Ada"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        from session.store import write_json_atomically

        def fail_notice_save(path, data):
            if len(data["mail"]["board"]) == 2:
                raise PermissionError("sharing violation")
            write_json_atomically(path, data)

        with patch("agent.teams.delivery.write_json_atomically", side_effect=fail_notice_save):
            with self.assertRaisesRegex(PermissionError, "sharing violation"):
                await bounded(main.prompt("Setup"))
        pending, = delivery.work.state.pending
        self.assertEqual(len(delivery.mail.board), 1)
        self.assertEqual(delivery.mail.board[0].state, "presented")
        self.assertEqual(pending.origin, main.mode["turn_id"])
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        lead = await fresh.open_session(main.id)
        delivery = lead._team.delivery
        self.assertEqual(delivery.work.state.pending, [pending])
        self.assertEqual(len(delivery.mail.board), 1)
        await bounded(lead.continue_incomplete())
        ada, = lead._team.local.recruited_members()
        await bounded(lead._team.local._threads[ada.thread_id].job)
        notice, = [m for m in delivery.mail.board if m.kind == "work"]
        self.assertEqual((notice.sender, notice.recipient, notice.origin, notice.state),
                         ("Lead", "Ada", pending.origin, "presented"))
        self.assertIn("assigned: #1", notice.content)
        self.assertFalse(delivery.work.state.pending)
        self.assertEqual(delivery.work.state.next_id, 2)
        self.assertEqual(len(delivery.work.state.calls["Lead"]), 2)

    async def test_failed_owner_abandon_then_transfer_to_replacement(self):
        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if prompts[0].startswith("Your name is "):
                if "assigned:" not in repr(prompts):
                    return answer("NO_UPDATE")
                if "claim" not in done:
                    return answer("", tool("team_work_claim", "claim", task_id="1"))
                if prompts[0].startswith("Your name is Ada"):
                    raise RuntimeError("simulated provider failure")
                if "finish" not in done:
                    return answer("", tool("team_work_complete", "finish", task_id="1", result="Verified"))
                return answer("Finished")
            for step in (create("backend"), create("frontend", "1"), recruit("Ada", "a"), recruit("Bo", "b"),
                         tool("team_work_assign", "initial", task_id="1", owner="Ada")):
                if step["id"] not in done:
                    return answer("", step)
            if "Transfer" in prompts and "transfer" not in done:
                return answer("", tool("team_work_assign", "transfer", task_id="1", owner="Bo"))
            return answer("Ready")

        app = await self.start(script)
        main = await app._open_team_session()
        await bounded(main.prompt("Setup"))
        local, work = main._team.local, main._team.delivery.work
        a, b = local.registry.resolve("Ada"), local.registry.resolve("Bo")
        async with asyncio.timeout(20):
            while a.status != "error" or not local.recovery_ready(a) or not local.recovery_ready(b):
                await asyncio.sleep(0.02)
        notices = [e["text"] for e in main.record["events"] if e["type"] == "info"]
        self.assertEqual(sum("Ada's execution failed" in text for text in notices), 1)
        self.assertFalse(any("Task board" in text for text in notices))
        self.assertTrue(await main.abandon_teammate(a.id, run_id=a.run_id))
        self.assertTrue(local.failed_run(a))
        async with asyncio.timeout(20):
            while main.runtime_state != "ready":
                await asyncio.sleep(0.02)
        await bounded(main.prompt("Transfer"))
        async with asyncio.timeout(20):
            while work.state.items["1"].status != "completed":
                await asyncio.sleep(0.02)
        self.assertEqual(work.state.items["1"].owner, b.id)
        self.assertTrue(work.state.eligible("2"))
        self.assertEqual(read_work(main._team.delivery._snapshot(), main.id).items["1"].owner, b.id)

    async def test_competing_claims_after_active_assignment_and_idle_wake(self):
        active, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
        barrier = asyncio.Barrier(2)
        attempts = {}

        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if not prompts[0].startswith("Your name is "):
                for step in (create("first"), create("race", "1"), recruit("Ada", "a"), recruit("Bo", "b")):
                    if step["id"] not in done:
                        return answer("", step)
                if "assign" not in done:
                    await active.wait()
                    return answer("", tool("team_work_assign", "assign", task_id="1", owner="Ada"))
                return answer("Ready")
            ada = prompts[0].startswith("Your name is Ada")
            if ada and "start" not in done:
                if "assigned:" not in repr(prompts):
                    active.set()
                    await release.wait()
                    return answer("Waiting")
                return answer("", tool("team_work_claim", "start", task_id="1"))
            if ada and "finish" not in done:
                started.set()
                await finish.wait()
                return answer("", tool("team_work_complete", "finish", task_id="1", result="Reviewed"))
            if not ada and "Check the backlog" not in repr(prompts):
                return answer("WAITING")
            if not ada and "too-soon" not in done:
                return answer("", tool("team_work_claim", "too-soon", task_id="2"))
            if "read" not in done:
                return answer("", tool("team_work_list", "read"))
            if "claim" not in done:
                await barrier.wait()
                return answer("", tool("team_work_claim", "claim", task_id="2"))
            attempts[ada] = done["claim"]
            if done["claim"].status == "success" and "done" not in done:
                return answer("", tool("team_work_complete", "done", task_id="2", result="Reviewed"))
            return answer("Finished")

        finish = asyncio.Event()
        app = await self.start(script)
        main = await app._open_team_session()
        other = await app._open_team_session()
        self.assertFalse(set(TOOLS) & executable_tool_registry(main.plan_agent).keys())
        await bounded(main.prompt("Recruit"))
        transport, delivery = main._team.local, main._team.delivery
        a, b = (transport.registry.resolve(name) for name in ("Ada", "Bo"))
        ta, tb = (transport._threads[m.thread_id] for m in (a, b))
        await bounded(tb.job)
        self.assertEqual(b.status, "idle")
        old_run = b.run_id
        release.set()
        await bounded(started.wait())
        self.assertEqual(len(ta.runs), 1)
        finish.set()
        async with asyncio.timeout(20):
            while delivery.work.state.items["1"].status != "completed":
                await asyncio.sleep(0.01)
        main.route_team_prompt("@Bo Check the backlog")
        await bounded(ta.job)
        await bounded(tb.job)
        self.assertNotEqual(b.run_id, old_run)
        self.assertEqual(results((await state(tb.session))["messages"])["too-soon"].status, "error")
        self.assertEqual({True, False}, set(attempts))
        self.assertEqual(sorted(m.status for m in attempts.values()), ["error", "success"])
        winner = a if attempts[True].status == "success" else b
        self.assertEqual(delivery.work.state.items["2"].owner, winner.id)
        self.assertEqual(delivery.work.state.items["2"].status, "completed")
        self.assertEqual([m.content for m in delivery.mail.board if m.kind == "work"],
                         ["assigned: #1 first \u2014 first"])
        self.assertFalse(json.loads(results((await state(ta.session))["messages"])["finish"].content)["notifications"])
        self.assertEqual(self.model.tool_names[main.id] & TOOLS.keys(), {t.name for t in LEAD_TOOLS} - {"team_shutdown_request"})
        self.assertEqual(self.model.tool_names[a.session_id] & TOOLS.keys(),
                         {t.name for t in MEMBER_TOOLS} - {"team_work_start", "team_shutdown_respond"})
        self.assertEqual(set(TOOLS["team_work_complete"].args_schema.model_json_schema()["required"]), {"task_id", "result"})
        self.assertFalse(other._team.delivery.work.state.items)
        self.assertFalse(other._team.delivery.mail.board)

    async def test_checkpoint_recovery_blocks_action_until_instructions_and_shutdown(self):
        paused = asyncio.Event()
        recovering = False
        recovered_inputs = []
        request_id = None
        respond = asyncio.Event()

        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if not prompts[0].startswith("Your name is Ada"):
                for step in (create("held"), recruit("Ada", "hire"),
                             tool("team_work_assign", "assign", task_id="1", owner="Ada")):
                    if step["id"] not in done:
                        return answer("", step)
                if "Shutdown" in prompts and "shutdown" not in done:
                    self.assertIn("team_shutdown_request", self.model.tool_names[reopened.id])
                    return answer("", tool("team_shutdown_request", "shutdown", owner="Ada"))
                return answer("Ready")
            if "shutdown_request:" in repr(prompts):
                if "ack" not in done:
                    self.assertIn("team_shutdown_respond", self.model.tool_names[ada.session_id])
                    await respond.wait()
                    return answer("", tool("team_shutdown_respond", "ack", request_id=request_id, accept=True))
                return answer("Acknowledged")
            if "assigned:" not in repr(prompts):
                return answer("Waiting")
            if "start" not in done:
                return answer("", tool("team_work_claim", "start", task_id="1"))
            if not recovering:
                paused.set()
                await asyncio.Future()
            recovered_inputs.append(prompts)
            if "REVIEW NOW" not in repr(prompts):
                return answer("", tool("team_work_complete", "premature", task_id="1", result="Reviewed"),
                              send("Lead", "premature report", "unsafe"),
                              tool("write_file", "write", file_path="/bad.txt", content="unsafe"))
            if "finish" not in done:
                return answer("", tool("team_work_complete", "finish", task_id="1", result="Reviewed"))
            return answer("Complete")

        app = await self.start(script)
        from config.settings import set_tool_always_allow

        app.config["settings"] = set_tool_always_allow(app.config["settings"], "write_file", True)
        main = await app._open_team_session()
        await bounded(main.prompt("Setup"))
        await bounded(paused.wait())
        a, = main._team.local.recruited_members()
        identity = a.id, a.thread_id, a.session_id
        old_run = a.run_id
        self.assertTrue(await main.stop_teammate(a.id, run_id=old_run))
        self.assertEqual(main._team.local.session(a).pending_recovery, "incomplete")
        main.route_team_prompt("@Ada REVIEW NOW")
        saved = main._team.delivery.work.state
        self.assertEqual(saved.items["1"].owner, a.id)
        self.assertEqual(saved.items["1"].status, "in_progress")
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        reopened = await fresh.open_session(main.id)
        delivery = reopened._team.delivery
        delivery._call_later = ManualTimer().call_later
        self.assertEqual(saved, delivery.work.state)
        ada, = reopened._team.local.recruited_members()
        self.assertEqual((ada.id, ada.thread_id, ada.session_id), identity)
        self.assertEqual(ada.run_id, old_run)
        self.assertEqual(delivery.mail.unread_count(ada.id), 1)
        with self.assertRaisesRegex(RuntimeError, "Graceful"):
            await reopened.disband_team(confirmed=False)
        with self.assertRaisesRegex(RuntimeError, "Graceful"):
            await reopened.disband_team()
        with self.assertRaisesRegex(RuntimeError, "Disband"):
            await reopened.clear()
        recovering = True
        self.assertTrue(await bounded(reopened.recover_teammate(ada.id, run_id=old_run)))
        self.assertNotEqual(ada.run_id, old_run)
        child = reopened._team.local.session(ada)
        done = results((await state(child))["messages"])
        self.assertNotIn("REVIEW NOW", repr(recovered_inputs[0]))
        self.assertIn("REVIEW NOW", repr(recovered_inputs[1]))
        self.assertEqual([done[cid].status for cid in ("premature", "unsafe", "write")], ["error"] * 3)
        self.assertEqual(done["start"].content, saved.calls[ada.id]["start"].content)
        self.assertEqual(done["finish"].status, "success")
        self.assertFalse((app.workspace / "bad.txt").exists())
        human, = [m for m in delivery.mail.board if m.deliveries]
        self.assertEqual(human.deliveries[ada.id].state, "presented")
        self.assertEqual([m.content for m in delivery.mail.board if m.kind == "result"],
                         ["Completed #1 held\nReviewed"])
        self.assertEqual(delivery.work.state.items["1"].status, "completed")
        replay = delivery.work.call(ada, "retry", tool("team_work_claim", "start", task_id="1"), checkpoint_id="retry")
        self.assertEqual(replay, done["start"].content)
        self.assertEqual(delivery.work.state.items["1"].status, "completed")
        self.assertTrue(reopened.team_disband_needs_confirmation())
        await bounded(reopened.prompt("Shutdown"))
        request_id = delivery.work.state.shutdown[ada.id].request_id
        respond.set()
        await bounded(reopened._team.local._threads[ada.thread_id].job)
        self.assertNotIn("team_shutdown_respond", self.model.tool_names[ada.session_id])
        self.assertTrue(reopened.team_disband_needs_confirmation())
        await bounded(reopened.prompt("Check reports"))
        self.assertTrue(delivery.work.acknowledged(ada.id))
        self.assertNotIn("team_shutdown_request", self.model.tool_names[reopened.id])
        self.assertFalse(reopened.team_disband_needs_confirmation())
        await reopened.disband_team(confirmed=False)
        self.assertFalse(reopened.team_enabled)
        await reopened.enable_team()
        self.assertFalse(reopened._team.delivery.work.state.items)
