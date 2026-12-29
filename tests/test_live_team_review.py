"""Regression checks for the evidence graded by the live team harness."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.interface.requests import ApprovalRequest
from tests.manual import live_team_wait
from tests.manual.live_team_review import DeliveryError, check_delivery, check_review, source_snapshot
from tests.manual.live_team_wait import decisions


class DelegationComparisonTests(unittest.IsolatedAsyncioTestCase):
    async def test_comparison_pairs_the_same_case_in_alternating_order(self):
        model = live_team_wait.BASALT[0]
        with patch("sys.argv", ["probe", model, "--compare-task"]), patch.object(live_team_wait, "trial") as trial:
            await live_team_wait.main()
        self.assertEqual([c.args for c in trial.await_args_list],
                         [(model, "approve", i) for i in range(3) for _ in range(2)])
        self.assertEqual([c.kwargs for c in trial.await_args_list],
                         [dict(team_only=off, natural=True) for off in (False, True, True, False, False, True)])


class TeamApprovalFixtureTests(unittest.TestCase):
    def test_cv_requires_a_dependent_review_of_the_written_file(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        session = root / ".mira" / "_sessions" / "lead"
        session.mkdir(parents=True)
        (root / "index.html").write_text("Alex", encoding="utf-8")
        items = {"1": dict(owner="Builder", status="completed", blocked_by=[]),
                 "2": dict(owner="Reviewer", status="completed", blocked_by=["1"])}
        members = [dict(member=dict(name=name, id=name, session_id=name)) for name in ("Builder", "Reviewer")]
        call = dict(type="tool_call", name="read_file", call_id="read", args={"file_path": "/index.html"})
        result = dict(type="tool_result", name="read_file", call_id="read")

        def check():
            snapshot = dict(members=members, work=dict(items=items), mail=dict(board=[]))
            (session / "team.json").write_text(json.dumps(snapshot), encoding="utf-8")
            live_team_wait.check_trial(root, "approve", {"Reviewer": ([call, result], 1)}, None, 1)

        check()
        items["2"]["blocked_by"] = []
        with self.assertRaisesRegex(AssertionError, "depend on Builder"):
            check()
        call["args"]["file_path"] = "/other.html"
        with self.assertRaisesRegex(AssertionError, "read index.html"):
            check()

    def test_only_the_single_cv_target_is_eligible_for_approval(self):
        actions = [{"name": "write_file", "args": {"file_path": path}}
                   for path in ("/index.html", "./index.html", "index.html", "../index.html", "other.html")]
        actions.append({"name": "edit_file", "args": {"file_path": "/index.html"}})
        request = ApprovalRequest(({"action_requests": actions},))
        self.assertEqual([d["type"] for d in decisions(request, True)],
                         ["allow_once"] * 3 + ["reject_once"] * 3)
        self.assertTrue(all(d["type"] == "reject_once" for d in decisions(request)))


def message(sequence, sender, recipient, origin, invocation):
    return dict(sequence=sequence, sender_key=sender, recipient_key=recipient,
                origin=origin, invocation=invocation, state="presented", kind="message")


class ReviewEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.reviewers = {"Ada", "Bo"}
        self.reports = [message(1, "Ada", "Lead", "a", "lead"),
                        message(2, "Bo", "Lead", "b", "lead")]
        self.request = message(3, "Lead", "Bo", "lead", "verify")
        self.reply = message(4, "Bo", "Lead", "verify", "synthesis")

    def test_independent_reports_are_not_discussion(self):
        initial = message(0, "Lead", "Ada", "recruit", "a")
        mail = [initial, *self.reports]
        check_review(mail, self.reviewers, 3, independent=True)
        with self.assertRaisesRegex(AssertionError, "No answered"):
            check_review(mail, self.reviewers, 3)

    def test_request_needs_a_delivered_reply_from_the_receiving_turn(self):
        mail = [*self.reports, self.request]
        for reply in ([], [dict(self.reply, state="pending")], [dict(self.reply, origin="unrelated")],
                      [dict(self.reply, sender_key="Ada")]):
            with self.subTest(reply=reply), self.assertRaisesRegex(AssertionError, "No answered"):
                check_review(mail + reply, self.reviewers, 5)
        check_review(mail + [self.reply], self.reviewers, 5)
        with self.assertRaisesRegex(AssertionError, "Unrequested"):
            check_review(mail + [self.reply], self.reviewers, 5, independent=True)
        with self.assertRaisesRegex(AssertionError, "No synthesis"):
            check_review(mail + [self.reply], self.reviewers, 3)

    def test_peer_discussion_must_precede_synthesis(self):
        mail = [*self.reports, dict(self.request, sender_key="Ada"), dict(self.reply, recipient_key="Ada")]
        check_review(mail, self.reviewers, 5)
        with self.assertRaisesRegex(AssertionError, "No answered"):
            check_review(mail, self.reviewers, 3)

    def test_peer_scenario_rejects_relay_and_unrelated_replies(self):
        direct = dict(self.request, id="claim", sender_key="Ada")
        reply = dict(self.reply, recipient_key="Ada", reply_to="claim")
        for pair in [(self.request, self.reply), (direct, self.reply),
                     (direct, dict(reply, reply_to="other")),
                     (direct, dict(reply, origin="different")), (direct, dict(reply, state="pending"))]:
            with self.assertRaisesRegex(AssertionError, "No answered"):
                check_review([*self.reports, *pair], self.reviewers, 5, peer_only=True)
        check_review([*self.reports, direct, reply], self.reviewers, 5, peer_only=True)
        second = dict(direct, id="another")
        check_review([*self.reports, direct, second, dict(reply, reply_to=None, answers_peer=True)],
                     self.reviewers, 5, peer_only=True)

    def test_delivery_errors_are_distinct_from_missing_model_exchanges(self):
        idle = dict(status="idle", unread=0)
        snapshot = dict(lead=idle, members=[dict(id=name, **idle) for name in self.reviewers])
        check_delivery(snapshot, self.reports)
        for message in [dict(self.request, state="accepted"), dict(self.reply, state="pending"),
                        dict(self.request, recipient_key="", deliveries={"Lead": {"state": "pending"}}),
                        dict(self.reply, recipient_key="everyone", state="board-only")]:
            with self.subTest(message=message), self.assertRaises(DeliveryError):
                check_delivery(snapshot, [message])
        for state in [dict(idle, status="waiting_for_teammates"), dict(idle, unread=1)]:
            with self.assertRaises(DeliveryError):
                check_delivery(dict(snapshot, lead=state), self.reports)

    def test_workspace_changes_exclude_runtime_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / ".mira").mkdir()
            (root / "src").mkdir()
            source = root / "src" / "example.py"
            source.write_text("original")
            before = source_snapshot(root)
            (root / ".mira" / "session.json").write_text("{}")
            self.assertEqual(source_snapshot(root), before)
            source.write_text("modified")
            self.assertNotEqual(source_snapshot(root), before)
            source.unlink()
            self.assertNotEqual(source_snapshot(root), before)
