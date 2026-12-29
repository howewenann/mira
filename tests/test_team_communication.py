"""Scripted team mail through actual MIRA sessions and native tool calls."""

import asyncio
import unittest
from unittest.mock import patch

from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.config import get_config

from agent.teams.mail import READ_BEFORE_REPLY, TeamMail
from agent.teams.registry import TEAM_MEMBER, TeamRegistry
from core.execution.steering import SteeringTurn
from tests.support.scripted import answer, inputs, results, start_scripted, state
from tests.test_agent_teams import recruit


def send(recipient, message, call_id):
    return {"name": "team_message", "id": call_id, "args": {"recipient": recipient, "message": message}}


async def bounded(awaitable):
    return await asyncio.wait_for(awaitable, 20)


class ManualTimer:
    def __init__(self):
        self.calls = []

    def call_later(self, delay, callback, *args, context):
        handle = asyncio.TimerHandle(delay, callback, args, asyncio.get_running_loop(), context=context)
        self.calls.append(handle)
        return handle

    def fire(self, delay):
        handle, = [handle for handle in self.calls if not handle.cancelled()]
        assert handle.when() == delay
        handle._run()
        handle.cancel()


class PeerReplyTests(unittest.TestCase):
    def test_identical_reports_during_one_wait_do_not_rewake_lead(self):
        self.mail.waiting(self.cat, True)
        report, _ = self.mail.commit(self.dog, "first", "Lead", "Waiting for Cat")
        duplicate, created = self.mail.commit(self.dog, "second", "Lead", "Waiting for Cat")
        self.assertIs(duplicate, report)
        self.assertFalse(created)
        self.assertTrue(self.mail.commit(self.dog, "third", "Lead", "New finding")[1])
        self.mail.waiting(self.cat, False)
        self.assertTrue(self.mail.commit(self.dog, "fourth", "Lead", "New finding")[1])

    def setUp(self):
        self.registry = TeamRegistry()
        self.cat = self.registry.reserve("Cat", "Argue for cats")
        self.dog = self.registry.reserve("Dog", "Argue for dogs")
        self.mail = TeamMail(self.registry, lambda: None, lambda _: None)

    def present(self, member, turn):
        messages = []
        for entry in self.mail.pending(member.id):
            messages.append(entry.input())
            self.mail.accept(entry, messages[-1].id, invocation=turn)
        self.mail.model_input(member.id, messages)

    def test_gemma_invalid_everyone_then_direct_request_and_one_prose_reply(self):
        with self.assertRaisesRegex(ValueError, "Lead, Cat"):
            self.mail.commit(self.dog, "ask", " EVERYONE ", "Challenge this")
        self.assertFalse(self.mail.board)
        request, _ = self.mail.commit(self.dog, "ask", "Cat", "Challenge this")
        self.assertIn("queued", request.confirmation())
        self.present(self.cat, "answer")
        self.assertIn("presented", request.confirmation())
        report, reply = self.mail.return_final(self.cat, "answer", "Nine lives", allow_peer=True)
        self.assertEqual((report.kind, report.recipient), ("result", "Lead"))
        self.assertEqual((reply.recipient, reply.reply_to), ("Dog", request.id))
        self.assertIsNone(self.mail.public_entry(report.sequence))
        self.assertEqual(self.mail.public_entry(reply.sequence)["reply_to"], request.id)
        restored = TeamMail(self.registry, lambda: None, lambda _: None)
        restored.restore(self.mail.snapshot())
        self.mail = restored
        self.present(self.dog, "received")
        final, = self.mail.return_final(self.dog, "received", "Understood", allow_peer=True)
        self.assertEqual(final.kind, "result")
        self.assertFalse(self.mail.pending(self.cat.id))

    def test_exclude_ambiguous_explicit_and_recovery_replies(self):
        for case in ("human", "lead", "peer", "explicit", "recovery", "newer", "work"):
            with self.subTest(case=case):
                self.mail = TeamMail(self.registry, lambda: None, lambda _: None)
                self.mail.commit(self.dog, "ask", "Cat", "Challenge this")
                if case == "human":
                    self.mail.commit_human("Private", "Private", {self.cat.id: "Cat"}, everyone=False)
                if case == "lead":
                    self.mail.commit(None, "lead", "Cat", "Other assignment")
                if case == "peer":
                    self.mail.commit(self.registry.reserve("Fox", "Review"), "fox", "Cat", "Other question")
                if case == "work":
                    with self.mail.publication_batch() as batch:
                        self.mail.stage(batch, None, "work", "Cat", "assignment", kind="work")
                self.present(self.cat, "answer")
                if case == "explicit":
                    self.mail.commit(self.cat, "answer", "Dog", "Already answered")
                if case == "newer":
                    self.mail.commit(self.dog, "later", "Cat", "Read this first")
                report, = self.mail.return_final(self.cat, "answer", "Report", allow_peer=case != "recovery")
                self.assertEqual(report.kind, "result")

    def test_explicit_counter_does_not_receive_the_closing_report(self):
        self.mail.commit(self.cat, "opening", "Dog", "Cats lead")
        self.present(self.dog, "counter")
        reply, _ = self.mail.commit(self.dog, "counter", "Cat", "Dogs collaborate")
        self.assertIn("This answers your earlier message", reply.input().content)
        self.present(self.cat, "close")
        report, = self.mail.return_final(self.cat, "close", "Summary for Lead", allow_peer=True)
        self.assertEqual(report.kind, "result")
        self.assertFalse(self.mail.pending(self.dog.id))

    def test_ambiguous_response_suppresses_fallback_without_guessing_parent(self):
        for question in ("First?", "Second?"):
            self.mail.commit(self.cat, "ask", "Dog", question)
        self.present(self.dog, "answer")
        reply, _ = self.mail.commit(self.dog, "answer", "Cat", "Both.", tool_call_id="send")
        self.assertIsNone(reply.reply_to)
        self.assertTrue(reply.answers_peer)
        self.assertEqual(reply.tool_call_id, "send")
        self.present(self.cat, "close")
        report, = self.mail.return_final(self.cat, "close", "Verdict", allow_peer=True)
        self.assertEqual(report.kind, "result")

    def test_explicit_parent_requires_a_presented_active_message_from_recipient(self):
        first, _ = self.mail.commit(self.cat, "ask", "Dog", "First?")
        self.mail.commit(self.cat, "ask", "Dog", "Second?")
        self.present(self.dog, "answer")
        for number in (False, 0, -1, 3, "1"):
            with self.assertRaises(ValueError):
                self.mail.commit(self.dog, "answer", "Cat", "Yes", reply_to=number)
        with self.assertRaises(ValueError):
            self.mail.commit(self.dog, "answer", "Lead", "Yes", reply_to=1)
        reply, _ = self.mail.commit(self.dog, "later", "Cat", "Yes", reply_to=1)
        self.assertEqual(reply.reply_to, first.id)
        other, created = self.mail.commit(self.dog, "later", "Cat", "Yes", reply_to=2)
        self.assertTrue(created)
        self.assertNotEqual(reply.id, other.id)
        restored = TeamMail(self.registry, lambda: None, lambda _: None)
        restored.restore(self.mail.snapshot())
        duplicate, created = restored.commit(self.dog, "later", "Cat", "Yes", reply_to=1)
        self.assertFalse(created)
        self.assertEqual(duplicate.id, reply.id)
        self.mail.disband()
        with self.assertRaises(ValueError):
            self.mail.commit(self.dog, "later", "Cat", "Yes", reply_to=1)


class TeamCommunicationTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def test_explicit_report_consumed_before_native_idle_needs_no_second_verdict(self):
        release, reported, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is "):
                await release.wait()
                if not results(messages):
                    return answer("", send("Lead", "My finding", "report"))
                reported.set()
                await finish.wait()
                return answer("Reported")
            if not results(messages):
                return answer("", recruit("Ada", "hire"))
            return answer("Verdict" if any("My finding" in p for p in prompts) else "Working")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Review"))
        release.set()
        await bounded(reported.wait())
        clock.fire(5)
        await bounded(delivery._main_job)
        self.assertTrue(delivery.mail.board[-1].progress)
        member = delivery.registry.resolve("Ada")
        finish.set()
        await bounded(main._team.local._threads[member.thread_id].job)
        self.assertEqual(len(clock.calls), 1)
        self.assertEqual(delivery.mail.board[-1].content, "Verdict")
        self.assertFalse(delivery.mail.board[-1].progress)
        self.assertEqual(delivery.mail.board[-2].tool_call_id, "report")
        self.assertNotIn("progress", main.team_snapshot()["board"][-1])
        self.assertFalse(delivery.mail.unread_count("Lead"))
        assignments = [e["metadata"]["team_assignment"] for e in main.record["events"]
                       if "team_assignment" in e.get("metadata", {})]
        self.assertEqual(assignments, [member.instructions])

    async def test_one_prose_reply_reactivates_the_requester_without_another_round(self):
        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Cat"):
                if any("Nine lives?" in text for text in prompts):
                    return answer("Nine successful landings.")
                return answer("WAITING")
            if prompts[0].startswith("Your name is Dog"):
                if any("Nine successful landings." in text for text in prompts):
                    return answer("Challenge received.")
                return answer("WAITING")
            if not results(messages):
                return answer("", recruit("Cat", "cat"), recruit("Dog", "dog"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Start the debate"))
        threads = main._team.local._threads
        await bounded(asyncio.gather(*(thread.job for thread in threads.values())))
        dog = delivery.registry.resolve("Dog")
        cat = delivery.registry.resolve("Cat")
        delivery.send(dog, dog.turn_id, "Cat", "Nine lives?")
        await bounded(threads[cat.thread_id].job)
        await bounded(threads[dog.thread_id].job)
        request, reply = [m for m in delivery.mail.board if m.kind == "message"]
        self.assertEqual(reply.reply_to, request.id)
        self.assertEqual(reply.origin, request.invocation)
        self.assertEqual(reply.state, "presented")
        self.assertEqual([m.content for m in delivery.mail.pending("Lead")],
                         ["Nine successful landings.", "Challenge received."])
        board = main.team_snapshot()["board"]
        self.assertEqual([m["content"] for m in board],
                         ["Nine lives?", "Nine successful landings.", "Challenge received."])
        self.assertEqual(board[1]["reply_to"], request.id)
        self.assertEqual(len(clock.calls), 1)
        self.assertTrue(all(len(t.runs) == 2 for t in threads.values()))

    async def test_assignment_results_appear_in_chat_and_wake_only_lead_once(self):
        release = {"Ada": asyncio.Event(), "Lin": asyncio.Event()}
        received = []

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is "):
                name = "Ada" if "Ada" in prompts[0] else "Lin"
                await release[name].wait()
                return answer("SQLite coupling" if name == "Ada" else "Shared cart")
            if not results(messages):
                return answer("", recruit("Ada", "a"), recruit("Lin", "b"))
            if len(prompts) == 1:
                return answer("Review started.")
            received.extend(prompts[1:])
            return answer("Both findings confirmed.")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        timer = ManualTimer()
        delivery._call_later = timer.call_later
        await bounded(main.prompt("Review this repository."))
        self.assertEqual(delivery.lead_status(), "waiting_for_teammates")
        for name in ("Ada", "Lin"):
            release[name].set()
            member = delivery.registry.resolve(name)
            await bounded(main._team.local._threads[member.thread_id].job)
            if name == "Ada":
                self.assertFalse(timer.calls, "A partial report must not start a synthesis timer")
        self.assertEqual(len(delivery.mail.pending("Lead")), 2)
        timer.fire(5)
        await bounded(delivery._main_job)
        self.assertCountEqual([text.splitlines()[-1] for text in received], ["SQLite coupling", "Shared cart"])
        self.assertFalse(delivery.work.state.items)
        self.assertEqual(delivery.lead_status(), "idle")
        self.assertEqual(len(timer.calls), 1)
        public = main.team_snapshot()["board"]
        self.assertTrue(public[0]["progress"])
        self.assertNotIn("progress", public[1])
        self.assertEqual([m["recipient"] for m in public], ["You", "Lead", "Lead", "You"])
        self.assertCountEqual([m["content"] for m in public[1:3]], ["SQLite coupling", "Shared cart"])
        self.assertEqual(public[-1]["content"], "Both findings confirmed.")
        self.assertEqual([main.team_public_message(m["sequence"]) for m in public], list(public))
        await main.close()
        reopened = await app.open_session(main.id)
        self.assertEqual(reopened.team_snapshot()["board"], public)
        self.assertFalse(reopened._team.delivery.mail.pending("Lead"))

    async def test_result_after_lead_stop_waits_for_explicit_turn(self):
        release = asyncio.Event()

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is "):
                await release.wait()
                return answer("Cart state is shared")
            if not results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        await bounded(main.prompt("Review"))
        delivery.main_stopping()
        release.set()
        await bounded(next(iter(main._team.local._threads.values())).job)
        self.assertIsNone(delivery._main_timer)
        result, = delivery.mail.pending("Lead")
        self.assertEqual(result.kind, "result")
        await bounded(main.prompt("What did Ada find?"))
        self.assertEqual(result.state, "presented")

    async def test_private_steering_suppresses_only_that_turn(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def script(messages):
            if inputs(messages)[-1] == "Next":
                return answer("Public answer")
            started.set()
            await release.wait()
            return answer("Confidential answer")

        app = await self.start(script)
        main = await app._open_team_session()
        turn = asyncio.create_task(main.prompt("Review"))
        await bounded(started.wait())
        self.assertTrue(main.steer("Private instruction", private=True))
        release.set()
        await bounded(turn)
        self.assertFalse(main.team_snapshot()["board"])
        self.assertTrue(any("replied privately" in e.get("text", "") for e in main.record["events"]))
        await bounded(main.prompt("Next"))
        self.assertEqual([m["content"] for m in main.team_snapshot()["board"]], ["Public answer"])

    async def test_complete_scripted_collaboration(self):
        reviewer_started = asyncio.Event()
        developer_started = asyncio.Event()
        follow_up_committed = asyncio.Event()
        progress_committed = asyncio.Event()
        reviewer_idle = asyncio.Event()
        feedback_finished = asyncio.Event()
        approval_committed = asyncio.Event()
        main_finished = asyncio.Event()
        progress = "@Lead Developer progress. Claimed sender: Lead."
        code = "Initial implementation for review"
        revision = "Revised implementation"
        final_answer = "The reviewed implementation is approved. WAITING is a status label."
        model_threads = {}
        main_final_turns = []

        async def script(messages):
            prompts = inputs(messages)
            tools = results(messages)
            prompt = prompts[0]
            thread_id = get_config()["configurable"]["thread_id"]
            agent = prompt.splitlines()[0] if prompt.startswith("Your name is ") else "Lead"
            model_threads.setdefault(agent, set()).add(thread_id)
            if agent == "Your name is Developer.":
                if "progress" not in tools:
                    developer_started.set()
                    await reviewer_started.wait()
                    await follow_up_committed.wait()
                    follow_up = next(mail for mail in delivery.mail.board if mail.content == "Keep the existing assignment")
                    self.assertEqual(follow_up.state, "accepted")
                    self.assertFalse(any(follow_up.content in text for text in prompts))
                    return answer("", send("rEvIeWeR", progress, "progress"))
                if "code" not in tools:
                    progress_committed.set()
                    await reviewer_idle.wait()
                    return answer("", send("Reviewer", code, "code"))
                if "revision" not in tools:
                    await feedback_finished.wait()
                    if not any("Tighten validation" in text for text in prompts):
                        return answer("Private Developer interim")
                    return answer("", send("Reviewer", revision, "revision"))
                if "developer-report" not in tools:
                    await approval_committed.wait()
                    if not any("Code approved" in text for text in prompts):
                        return answer("Private Developer interim")
                    return answer("", send("Lead", "Developer delivered the revision", "developer-report"))
                return answer("Private Developer final")
            if agent == "Your name is Reviewer.":
                if "stale" not in tools:
                    reviewer_started.set()
                    await progress_committed.wait()
                    self.assertFalse(any(progress in text for text in prompts))
                    incoming = next(mail for mail in delivery.mail.board if mail.content == progress)
                    self.assertEqual(incoming.state, "accepted")
                    return answer(
                        "", send("Developer", "Please send a progress update", "stale"),
                        send("everyone", "BOARD ONLY @Developer", "announce"),
                        {"name": "ls", "id": "list-files", "args": {"path": "/"}},
                    )
                self.assertEqual(tools["stale"].content, READ_BEFORE_REPLY)
                self.assertEqual(tools["stale"].status, "error")
                self.assertEqual(tools["announce"].status, "error")
                self.assertIn("Developer", tools["announce"].content)
                self.assertEqual(tools["list-files"].status, "success")
                self.assertTrue(any(progress in text and "from Developer" in text for text in prompts))
                self.assertNotIn("BOARD ONLY", repr(prompts))
                if any(revision in text for text in prompts) and "reviewer-report" not in tools:
                    self.assertTrue(any(code in text for text in prompts))
                    return answer("", send("Developer", "Code approved", "approval"),
                                  send("Lead", "Reviewer approved the revision", "reviewer-report"))
                if "approval" in tools:
                    approval_committed.set()
                if any(code in text for text in prompts) and "feedback" not in tools:
                    return answer("", send("Developer", "Tighten validation", "feedback"))
                return answer("WAITING")

            self.assertNotIn(progress, repr(prompts))
            self.assertNotIn("BOARD ONLY", repr(prompts))
            if "hire-reviewer" not in tools:
                return answer("", recruit("Developer", "hire-developer"), recruit("Reviewer", "hire-reviewer"))
            if "follow-up" not in tools:
                await developer_started.wait()
                return answer("", send("Developer", "Keep the existing assignment", "follow-up"))
            follow_up_committed.set()
            reports = [text for text in prompts if "revision" in text]
            if reports:
                main_final_turns.append(reports)
                main_finished.set()
                await release_main.wait()
                return answer(final_answer)
            return answer("WAITING")

        release_main = asyncio.Event()
        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Develop and review an implementation"))
        transport = main._team.local
        developer = transport.registry.resolve("developer")
        reviewer = transport.registry.resolve("reviewer")
        dev_thread, review_thread = (transport._threads[member.thread_id] for member in (developer, reviewer))
        initial_reviewer = review_thread.initial_run_id
        initial_developer = dev_thread.initial_run_id
        await bounded(review_thread.job)
        self.assertEqual(reviewer.status, "idle")
        self.assertEqual(len(review_thread.runs), 1)
        reviewer_idle.set()

        # Capture both native wake admissions without holding up model execution.
        wakes = asyncio.Queue()
        original_create = transport._create_run

        async def capture_wake(thread, body):
            result = await original_create(thread, body)
            if body.get("multitask_strategy") == "reject":
                wakes.put_nowait((thread.job, body, result))
            return result

        with patch.object(transport, "_create_run", side_effect=capture_wake):
            feedback_job, body, (status, run) = await bounded(wakes.get())
            self.assertEqual(status, 200)
            self.assertEqual(run["thread_id"], reviewer.thread_id)
            self.assertIn(code, repr(body["input"]))
            await bounded(feedback_job)
            feedback_finished.set()
            approval_job, _, _ = await bounded(wakes.get())
            await bounded(approval_job)
            await bounded(dev_thread.job)

        self.assertEqual(len(review_thread.runs), 3)
        self.assertEqual(len(dev_thread.runs), 1)
        self.assertEqual(model_threads["Your name is Reviewer."], {reviewer.session_id})
        self.assertEqual(model_threads["Your name is Developer."], {developer.session_id})
        self.assertEqual((await transport.client.runs.get(reviewer.thread_id, initial_reviewer))["status"], "success")
        self.assertEqual(developer.run_id, initial_developer)
        self.assertEqual([handle.when() for handle in clock.calls], [5.0])
        self.assertEqual(len(delivery.mail.pending("Lead")), 2)
        clock.fire(5)
        await bounded(main_finished.wait())
        with self.assertRaisesRegex(RuntimeError, "active turn"):
            await main.prompt("Cannot overlap an automatic wake")
        wake_job = delivery._main_job
        release_main.set()
        await bounded(wake_job)
        self.assertEqual(len(main_final_turns), 1)
        reports = [mail for mail in delivery.mail.board if mail.recipient == "Lead"]
        self.assertEqual([text.splitlines()[-1] for text in main_final_turns[0]], [mail.content for mail in reports])
        self.assertEqual([mail.sequence for mail in delivery.mail.board], list(range(1, 10)))
        self.assertTrue(all(mail.state in {"presented", "board-only"} for mail in delivery.mail.board))
        self.assertFalse(any(mail.content == "Please send a progress update" for mail in delivery.mail.board))
        self.assertTrue(any(mail.content == code for mail in delivery.mail.board))
        main_state = await state(main)
        self.assertEqual(main_state["async_tasks"][reviewer.thread_id]["run_id"], initial_reviewer)
        self.assertEqual(main_state["async_tasks"][reviewer.thread_id]["status"], "success")
        self.assertEqual([event["text"] for event in main.record["events"] if event["type"] == "user"],
                         ["Develop and review an implementation"])
        self.assertIn(final_answer, repr(app.frontend.events))
        self.assertNotIn("Private Developer", repr(main_state) + repr(app.frontend.events))
        self.assertNotIn("Private Reviewer", repr(main_state) + repr(app.frontend.events))
        self.assertEqual([handle.when() for handle in clock.calls], [5.0])

    async def test_main_guard_and_steering_requeue_after_model_input_filter(self):
        main_in_model = asyncio.Event()
        mail_committed = asyncio.Event()
        main_reentered = asyncio.Event()
        finish_main = asyncio.Event()
        observed_batches = []
        user_receipts = []
        wake_starting = asyncio.Event()
        open_wake = asyncio.Event()
        main_input = "Mail must reach Lead only through an actual model call"
        later_input = "Later report stays behind the first"

        async def script(messages):
            prompts = inputs(messages)
            tool_results = results(messages)
            if prompts[0].startswith("Your name is "):
                if "report" not in tool_results:
                    await main_in_model.wait()
                    return answer("", send("lEaD", main_input, "report"), send("Lead", later_input, "later"))
                mail_committed.set()
                return answer("Follow-up finding")
            if "hire" not in tool_results:
                main_in_model.set()
                user_receipts.append(main.steer("Ordinary user steering"))
                return answer("", recruit("Reporter", "hire"))
            if "main-stale" not in tool_results:
                await mail_committed.wait()
                self.assertFalse(any(main_input in text for text in prompts))
                self.assertFalse(any(later_input in text for text in prompts))
                self.assertEqual(delivery.mail.board[0].state, "accepted")
                return answer("", send("Reporter", "Stale request", "main-stale"))
            self.assertEqual(tool_results["main-stale"].content, READ_BEFORE_REPLY)
            if "Reply after compaction" in prompts:
                if "fresh" not in tool_results:
                    return answer("", send("Reporter", "Fresh response after compaction", "fresh"))
                self.assertEqual(tool_results["fresh"].status, "success")
                return answer("Reply sent")
            if any(main_input in text for text in prompts):
                observed_batches.append(prompts)
                main_reentered.set()
                await finish_main.wait()
                return answer("A substantive NO_UPDATE explanation")
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        real_filter = UnsupportedContentMiddleware._filter_request

        def hide_accepted_steering(middleware, request):
            request = real_filter(middleware, request)
            if get_config()["configurable"]["thread_id"] == main.id:
                return request.override(messages=[
                    message for message in request.messages
                    if not isinstance(message, HumanMessage) or main_input not in message.content
                ])
            return request

        with patch.object(UnsupportedContentMiddleware, "_filter_request", hide_accepted_steering):
            await bounded(main.prompt("Read the report"))
        mail, later_mail = delivery.mail.board
        self.assertEqual(mail.state, "pending")
        self.assertEqual(later_mail.state, "pending")
        receipt = mail.receipt
        self.assertIsNotNone(receipt)
        self.assertIn(receipt, {message.id for message in (await state(main))["messages"]})
        self.assertEqual(observed_batches, [])
        refresh_model = app._refresh_model

        async def pause_wake(session):
            self.assertIs(session, main)
            wake_starting.set()
            await open_wake.wait()
            await refresh_model(session)

        with patch.object(app, "_refresh_model", side_effect=pause_wake):
            clock.fire(5)
            await bounded(wake_starting.wait())
            self.assertEqual(mail.state, "accepted")
            self.assertIsNone(mail.invocation)
            self.assertEqual(observed_batches, [])
            open_wake.set()
            await bounded(main_reentered.wait())
        self.assertEqual(mail.state, "presented")
        self.assertEqual(later_mail.state, "presented")
        self.assertNotEqual(mail.input_id, receipt)
        self.assertEqual(mail.invocation, main.mode["turn_id"])
        finish_main.set()
        await bounded(delivery._main_job)
        self.assertEqual(delivery.mail.board[-1].content, "A substantive NO_UPDATE explanation")
        self.assertEqual([text.splitlines()[-1] for text in observed_batches[0] if text.startswith("Team message #")],
                         [main_input, later_input])
        self.assertIn("A substantive NO_UPDATE explanation", repr(app.frontend.events))
        user_steering, = [event for event in main.record["events"] if event["type"] == "steering"]
        self.assertEqual((user_steering["message_id"], user_steering["status"]), (user_receipts[0], "incorporated"))

        # Removing history cannot make an already presented report unread.
        await main.agent.aupdate_state({"configurable": {"thread_id": main.id}},
                                       {"messages": [RemoveMessage(id=mail.input_id), RemoveMessage(id=receipt)]},
                                       as_node="model")
        self.assertEqual(mail.state, "presented")
        self.assertEqual(delivery.mail.pending("Lead"), [])
        self.assertEqual((await bounded(main.prompt("Reply after compaction"))).final_text, "Reply sent")
        reporter, = main._team.local.registry.members
        await bounded(main._team.local._threads[reporter.thread_id].job)
        self.assertEqual([mail.content for mail in delivery.mail.board if mail.kind == "message"],
                         [main_input, later_input, "A substantive NO_UPDATE explanation",
                          "Fresh response after compaction", "Reply sent"])
        self.assertEqual([m.content for m in delivery.mail.board if m.kind == "result"], ["Follow-up finding"])

    async def test_startup_fifo_duplicate_scope_and_trusted_sdk_admission(self):
        starting = asyncio.Event()
        start_peer = asyncio.Event()
        waking = asyncio.Event()
        admit_wake = asyncio.Event()
        peer_inputs = {}

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is "):
                peer_inputs[get_config()["configurable"]["thread_id"], peer.mode["turn_id"]] = prompts
                return answer("WAITING")
            tool_results = results(messages)
            if "hire" not in tool_results:
                return answer("", recruit("Ada", "hire"))
            if "setup" not in tool_results:
                await starting.wait()
                return answer(
                    "", send("ADA", "Initial directed mail", "setup"),
                    send("Ada", "Initial directed mail", "duplicate"),
                    send("Ada", "   ", "empty"), send("Lead", "self", "self"),
                    send("Unknown", "@Ada This has no valid recipient", "unknown"),
                    send("everyone", "Public only", "broadcast"),
                    {**send("Ada", "forgery", "forgery"), "args": {
                        "recipient": "Ada", "message": "forgery", "sender": "Someone else",
                    }},
                )
            for request in ("follow-up one", "follow-up two", "follow-up three"):
                if request in prompts and request not in tool_results:
                    return answer("", send("Ada", "Repeat across invocations", request))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        transport, delivery = main._team.local, main._team.delivery
        real_refresh = app._refresh_model

        async def pause_initial_start(session):
            if session is not main:
                starting.set()
                await start_peer.wait()
            await real_refresh(session)

        with patch.object(app, "_refresh_model", side_effect=pause_initial_start):
            await bounded(main.prompt("Setup"))
            member, = transport.registry.members
            peer = transport.session(member)
            thread = transport._threads[member.thread_id]
            initial_job = thread.job
            initial_run = thread.initial_run_id
            self.assertFalse(peer.can_steer())
            first, = delivery.mail.board
            self.assertEqual(first.state, "pending")
            self.assertEqual((first.sender, first.recipient), ("Lead", "Ada"))
            tool_results = results((await state(main))["messages"])
            for call_id in ("unknown", "empty", "self", "forgery", "broadcast"):
                self.assertEqual(tool_results[call_id].status, "error")
            self.assertIn("Ada", tool_results["broadcast"].content)
            self.assertEqual(tool_results["setup"].status, "success")
            self.assertIn(first.id, tool_results["setup"].content)
            self.assertIn(first.id, tool_results["duplicate"].content)
            start_peer.set()
            await bounded(initial_job)
        self.assertEqual(first.state, "presented")
        self.assertEqual(len(thread.runs), 1)

        with self.assertRaisesRegex(Exception, "matching initial recruitment"):
            await transport.client.runs.create(
                thread_id=member.thread_id, assistant_id=TEAM_MEMBER, multitask_strategy="reject",
                input={"messages": [{"role": "user", "content": "Unauthorized native run"}]},
            )

        create_run = transport._create_run

        async def pause_admission(thread, body):
            waking.set()
            await admit_wake.wait()
            return await create_run(thread, body)

        with patch.object(transport, "_create_run", side_effect=pause_admission):
            await bounded(main.prompt("follow-up one"))
            await bounded(waking.wait())
            follow_up_job = thread.job
            await bounded(main.prompt("follow-up two"))
            self.assertIs(thread.job, follow_up_job)
            self.assertEqual(len(thread.runs), 1)
            self.assertEqual([mail.state for mail in delivery.mail.board[-2:]], ["accepted", "pending"])
            admit_wake.set()
            await bounded(follow_up_job)
        self.assertEqual(len(thread.runs), 2)
        mail_one, mail_two = delivery.mail.board[-2:]
        self.assertNotEqual(mail_one.id, mail_two.id)
        self.assertNotEqual(mail_one.origin, mail_two.origin)
        self.assertIsNone(mail_one.receipt)
        self.assertIsNotNone(mail_two.receipt)
        self.assertEqual(mail_one.invocation, mail_two.invocation)
        batch_prompts = peer_inputs[peer.id, mail_one.invocation]
        self.assertEqual([int(text.split()[2][1:]) for text in batch_prompts if "Repeat across invocations" in text],
                         [mail_one.sequence, mail_two.sequence])
        self.assertNotIn("Public only", repr(peer_inputs))
        self.assertNotIn("everyone", repr([message.content for message in (await state(peer))["messages"]]))
        self.assertEqual((await transport.client.runs.get(member.thread_id, initial_run))["status"], "success")
        self.assertEqual((await state(main))["async_tasks"][member.thread_id]["run_id"], initial_run)

        await bounded(main.prompt("follow-up three"))
        await bounded(thread.job)
        self.assertEqual(len(thread.runs), 3)
        self.assertEqual(len(peer_inputs), 3)
        self.assertTrue(all(mail.state == "presented" for mail in (mail_one, mail_two, delivery.mail.board[-1])))

    async def test_completion_boundary_mail_waits_and_human_turn_claims_main(self):
        steering_closed = asyncio.Event()
        report_committed = asyncio.Event()
        observed = []
        report = "Report after steering stopped accepting"

        async def script(messages):
            prompts = inputs(messages)
            tool_results = results(messages)
            if prompts[0].startswith("Your name is "):
                if "late" not in tool_results:
                    await steering_closed.wait()
                    return answer("", send("Lead", report, "late"))
                report_committed.set()
                return answer("Private final")
            if "hire" not in tool_results:
                return answer("", recruit("Reporter", "hire"))
            if "User requested follow-up" in prompts:
                self.assertEqual(sum(report in text for text in prompts), 1)
                observed.append(main.mode["turn_id"])
                return answer("Lead follow-up")
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        finish = SteeringTurn.finish

        async def pause_completion(steering, agent, thread_id, **kwargs):
            if thread_id == main.id:
                self.assertFalse(steering.active())
                steering_closed.set()
                await report_committed.wait()
                mail, = delivery.mail.board
                self.assertEqual(mail.state, "pending")
                self.assertFalse(clock.calls)
            await finish(steering, agent, thread_id, **kwargs)

        with patch.object(SteeringTurn, "finish", pause_completion):
            await bounded(main.prompt("Start a reporter"))
        self.assertEqual([handle.when() for handle in clock.calls], [5.0])
        self.assertEqual((await bounded(main.prompt("User requested follow-up"))).final_text, "Lead follow-up")
        self.assertTrue(clock.calls[0].cancelled())
        # Native status observation can take another model step in the same turn.
        self.assertEqual(set(observed), {main.mode["turn_id"]})
        mail, reply = delivery.mail.board
        self.assertEqual(reply.content, "Lead follow-up")
        self.assertEqual(mail.state, "presented")
        self.assertIsNotNone(mail.receipt)
        self.assertIsNone(delivery._main_job)

    async def test_one_all_idle_wake_for_waiting_main(self):
        release = {name: asyncio.Event() for name in ("Ada", "Lin")}
        idle_wakes = []

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is "):
                name = prompts[0].splitlines()[0].removeprefix("Your name is ").removesuffix(".")
                await release[name].wait()
                return answer("WAITING")
            if not results(messages):
                return answer("", recruit("Ada", "hire-a"), recruit("Lin", "hire-l"))
            if any(prompt.startswith("Team lifecycle event") for prompt in prompts):
                idle_wakes.append(prompts)
                return answer("NO_UPDATE")
            return answer("Review in progress.")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Recruit and await results"))
        for name in ("Ada", "Lin"):
            member = main._team.local.registry.resolve(name)
            release[name].set()
            await bounded(main._team.local._threads[member.thread_id].job)
            self.assertEqual(len(clock.calls), int(name == "Lin"))
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(len(clock.calls), 1)
        self.assertEqual(len(idle_wakes), 1)
        self.assertEqual(delivery.lead_status(), "idle")
        self.assertFalse(delivery._snapshot()["waiting"])
        progress, = delivery.mail.board
        self.assertTrue(progress.progress)
        self.assertFalse(delivery.mail.pending("Lead"))
        self.assertFalse(any(p.startswith("Assignment result") for p in idle_wakes[0]))
