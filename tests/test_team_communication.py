"""Scripted team mail through actual MIRA sessions and native tool calls."""

import asyncio
import unittest
from unittest.mock import patch

from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain_core.messages import HumanMessage, RemoveMessage, ToolMessage
from langgraph.config import get_config

from agent.teams.mail import READ_BEFORE_REPLY
from agent.teams.registry import TEAM_MEMBER
from core.execution.steering import SteeringTurn
from tests import test_agent_teams as teams
from tests.test_agent_teams import answer, recruit, state


def send(recipient, message, call_id):
    return {"name": "send_message", "id": call_id, "args": {"recipient": recipient, "message": message}}


def inputs(messages):
    return [message.text for message in messages if isinstance(message, HumanMessage)]


def results(messages):
    return {message.tool_call_id: message for message in messages if isinstance(message, ToolMessage)}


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


class TeamCommunicationTests(unittest.IsolatedAsyncioTestCase):
    start = teams.TeamTests.start

    async def test_complete_scripted_collaboration(self):
        reviewer_started = asyncio.Event()
        developer_started = asyncio.Event()
        follow_up_committed = asyncio.Event()
        progress_committed = asyncio.Event()
        reviewer_idle = asyncio.Event()
        feedback_finished = asyncio.Event()
        approval_committed = asyncio.Event()
        main_finished = asyncio.Event()
        progress = "@Main Developer progress. Claimed sender: Main."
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
            agent = prompt.splitlines()[0] if prompt.startswith("Your name is ") else "Main"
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
                    return answer("", send("Main", "Developer delivered the revision", "developer-report"))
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
                self.assertEqual(tools["announce"].status, "success")
                self.assertEqual(tools["list-files"].status, "success")
                self.assertTrue(any(progress in text and "from Developer" in text for text in prompts))
                self.assertNotIn("BOARD ONLY", repr(prompts))
                if any(revision in text for text in prompts) and "reviewer-report" not in tools:
                    self.assertTrue(any(code in text for text in prompts))
                    return answer("", send("Developer", "Code approved", "approval"),
                                  send("Main", "Reviewer approved the revision", "reviewer-report"))
                if "approval" in tools:
                    approval_committed.set()
                if any(code in text for text in prompts) and "feedback" not in tools:
                    return answer("", send("Developer", "Tighten validation", "feedback"))
                return answer("Private Reviewer final")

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
        delivery = main._team_delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Develop and review an implementation"))
        transport = main._team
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
        self.assertEqual(len(delivery.mail.pending("Main")), 2)
        clock.fire(5)
        await bounded(main_finished.wait())
        with self.assertRaisesRegex(RuntimeError, "active turn"):
            await main.prompt("Cannot overlap an automatic wake")
        wake_job = delivery._main_job
        release_main.set()
        await bounded(wake_job)
        self.assertEqual(len(main_final_turns), 1)
        reports = [mail for mail in delivery.mail.board if mail.recipient == "Main"]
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
        main_input = "Mail must reach Main only through an actual model call"
        later_input = "Later report stays behind the first"

        async def script(messages):
            prompts = inputs(messages)
            tool_results = results(messages)
            if prompts[0].startswith("Your name is "):
                if "report" not in tool_results:
                    await main_in_model.wait()
                    return answer("", send("mAiN", main_input, "report"), send("Main", later_input, "later"))
                mail_committed.set()
                return answer("Private output")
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
        delivery = main._team_delivery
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
        self.assertEqual(len(delivery.mail.board), 2)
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
        self.assertEqual(delivery.mail.pending("Main"), [])
        self.assertEqual((await bounded(main.prompt("Reply after compaction"))).final_text, "Reply sent")
        reporter, = main._team.registry.members
        await bounded(main._team._threads[reporter.thread_id].job)
        self.assertEqual([mail.content for mail in delivery.mail.board],
                         [main_input, later_input, "Fresh response after compaction"])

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
                return answer("Private")
            tool_results = results(messages)
            if "hire" not in tool_results:
                return answer("", recruit("Ada", "hire"))
            if "setup" not in tool_results:
                await starting.wait()
                return answer(
                    "", send("ADA", "Initial directed mail", "setup"),
                    send("Ada", "Initial directed mail", "duplicate"),
                    send("Ada", "   ", "empty"), send("Main", "self", "self"),
                    send("Unknown", "@Ada This has no valid recipient", "unknown"),
                    send("everyone", "Public only", "broadcast"),
                    {**send("Ada", "forgery", "forgery"), "args": {
                        "recipient": "Ada", "message": "forgery", "sender": "Someone else",
                    }},
                )
            for request in ("follow-up one", "follow-up two", "follow-up three"):
                if request in prompts and request not in tool_results:
                    return answer("", send("Ada", "Repeat across invocations", request))
            return answer("Main finished")

        app = await self.start(script)
        main = await app._open_team_session()
        transport, delivery = main._team, main._team_delivery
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
            first, broadcast = delivery.mail.board
            self.assertEqual(first.state, "pending")
            self.assertEqual(broadcast.state, "board-only")
            self.assertEqual((first.sender, first.recipient), ("Main", "Ada"))
            tool_results = results((await state(main))["messages"])
            for call_id in ("unknown", "empty", "self", "forgery"):
                self.assertEqual(tool_results[call_id].status, "error")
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
                    return answer("", send("Main", report, "late"))
                report_committed.set()
                return answer("Private final")
            if "hire" not in tool_results:
                return answer("", recruit("Reporter", "hire"))
            if "User requested follow-up" in prompts:
                self.assertEqual(sum(report in text for text in prompts), 1)
                observed.append(main.mode["turn_id"])
                return answer("Main follow-up")
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team_delivery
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
        self.assertEqual((await bounded(main.prompt("User requested follow-up"))).final_text, "Main follow-up")
        self.assertTrue(clock.calls[0].cancelled())
        # Native status observation can take another model step in the same turn.
        self.assertEqual(set(observed), {main.mode["turn_id"]})
        mail, = delivery.mail.board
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
                return answer(f"Private {name}")
            if not results(messages):
                return answer("", recruit("Ada", "hire-a"), recruit("Lin", "hire-l"))
            if any(prompt.startswith("Team lifecycle event") for prompt in prompts):
                idle_wakes.append(prompts)
                return answer("NO_UPDATE")
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team_delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Recruit and await results"))
        for name in ("Ada", "Lin"):
            member = main._team.registry.resolve(name)
            release[name].set()
            await bounded(main._team._threads[member.thread_id].job)
            self.assertEqual(len(clock.calls), int(name == "Lin"))
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(len(clock.calls), 1)
        self.assertEqual(len(idle_wakes), 1)
        self.assertEqual(len(delivery.mail.board), 0)
        self.assertNotIn("Private Ada", repr(app.frontend.events) + repr(await state(main)))
        self.assertNotIn("Private Lin", repr(app.frontend.events) + repr(await state(main)))
