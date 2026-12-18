"""Regression checks for the evidence graded by the live team harness."""

import tempfile
import unittest
from pathlib import Path

from tests.manual.live_team_review import check_review, source_snapshot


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
