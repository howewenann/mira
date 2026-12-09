"""Durable team lifecycle through scripted MIRA sessions and real SQLite."""

import asyncio
import unittest
from dataclasses import replace
from unittest.mock import patch

from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_config

from agent.execution import executable_tool_registry
from core.application.teams import _TeammateFrontend
from core.interface.requests import AskUserRequest
from mira import MiraApplication
from tests import test_agent_teams as teams
from tests.test_agent_teams import answer, recruit, state
from tests.test_team_communication import ManualTimer, bounded, inputs, results, send


class TeamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    start = teams.TeamTests.start

    async def restart(self, app):
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=teams.Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        return fresh

    async def test_restart_restores_history_board_and_native_associations(self):
        seen = []

        async def script(messages):
            prompts = inputs(messages)
            seen.append((get_config()["configurable"]["thread_id"], prompts))
            if prompts[0].startswith("Your name is Ada"):
                return answer("Ada's private transcript")
            if prompts[-1] == "Hire" and "a" not in results(messages):
                return answer("", recruit("Ada", "a", "Initial private assignment"))
            if prompts[-1] == "Deliver" and "work" not in results(messages):
                return answer("", send("Ada", "Already seen", "work"), send("everyone", "Announcement", "announce"))
            if prompts[-1] == "Send later work" and "later" not in results(messages):
                return answer("", send("Ada", "Work after reopening", "later"))
            return answer("Main finished")

        app = await self.start(script)
        main = await app._open_team_session()
        await bounded(main.prompt("Hire"))
        transport, delivery = main._team, main._team_delivery
        ada, = transport.registry.members
        await bounded(transport._threads[ada.thread_id].job)
        await bounded(main.prompt("Deliver"))
        await bounded(transport._threads[ada.thread_id].job)
        private = transport.session(ada)
        delivery._call_later = ManualTimer().call_later
        delivery.send(ada, ada.turn_id, "Main", "Unconfirmed report")
        report = delivery.mail.board[-1]
        receipt = report.input().id
        delivery.mail.accept(report, receipt, invocation="interrupted-main-turn")
        delivery.send(ada, ada.turn_id, "Main", "Next pending report")
        board = [(entry.id, entry.sequence) for entry in delivery.mail.board]
        call_count = len(seen)
        app = await self.restart(app)
        self.assertTrue(transport._http.is_closed)
        self.assertEqual(private.runtime_state, "closed")
        with self.assertRaisesRegex(ValueError, "no active connection"):
            await private.checkpointer.conn.execute("SELECT 1")

        self.assertEqual([item["id"] for item in app.list_sessions()], [main.id])
        self.assertFalse(app.session_exists(ada.session_id))
        with self.assertRaises(FileNotFoundError):
            await app.open_session(ada.session_id.upper())
        with self.assertRaises(FileNotFoundError):
            app.update_session(ada.session_id, title="Expose", pinned=True)
        self.assertFalse(await app.delete_session(ada.session_id))

        reopened = await app.open_session(main.id)
        transport, delivery = reopened._team, reopened._team_delivery
        restored, = transport.registry.members
        self.assertEqual((restored.id, restored.session_id, restored.thread_id, restored.run_id),
                         (ada.id, ada.session_id, ada.thread_id, ada.run_id))
        self.assertEqual([(entry.id, entry.sequence) for entry in delivery.mail.board], board)
        self.assertEqual([mail.state for mail in delivery.mail.board],
                         ["presented", "board-only", "pending", "pending"])
        self.assertEqual(delivery.mail.board[2].receipt, receipt)
        self.assertEqual(delivery.mail.board[2].invocation, "interrupted-main-turn")
        self.assertEqual(len(seen), call_count)
        self.assertIsNone(delivery._main_timer)
        self.assertIsNone(transport._threads[restored.thread_id].job)
        self.assertIn("Ada's private transcript", repr(reopened.teammate_history(restored.session_id)))
        self.assertNotIn("Ada's private transcript", repr(await state(reopened)))
        run = await transport.client.runs.get(restored.thread_id, restored.run_id)
        self.assertEqual(run["status"], "success")
        await bounded(reopened.prompt("Open the pending reports"))
        self.assertEqual([mail.state for mail in delivery.mail.board],
                         ["presented", "board-only", "presented", "presented"])
        self.assertEqual(sum("Unconfirmed report" in prompt for _, prompts in seen[call_count:] for prompt in prompts), 1)
        self.assertIn("Identical message already recorded",
                      delivery.send(None, delivery.mail.board[0].origin, "Ada", "Already seen"))
        self.assertEqual(len(delivery.mail.board), len(board))
        await bounded(reopened.prompt("Send later work"))
        await bounded(transport._threads[restored.thread_id].job)
        child_inputs = [prompts for thread, prompts in seen[call_count:] if thread == restored.session_id]
        follow_up, = child_inputs
        self.assertTrue(any("Already seen" in prompt for prompt in follow_up))
        self.assertTrue(any("Work after reopening" in prompt for prompt in follow_up))
        self.assertEqual((await state(reopened))["async_tasks"][restored.thread_id]["run_id"],
                         transport._threads[restored.thread_id].initial_run_id)
        child = transport.session(restored)
        self.assertTrue(await app.delete_session(reopened.id))
        self.assertTrue(transport._http.is_closed)
        self.assertEqual(child.runtime_state, "closed")
        self.assertFalse(child.store.path(child.id).exists())

    async def test_interrupted_execution_requires_explicit_checkpoint_recovery(self):
        checkpointed = asyncio.Event()
        executions = []
        block = True

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                if "effect" not in results(messages):
                    executions.append("write requested")
                    return answer("", {"name": "write_file", "id": "effect",
                                       "args": {"file_path": "/effect.txt", "content": "written once"}})
                checkpointed.set()
                if block:
                    await asyncio.Future()
                return answer("Recovered privately")
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("Main finished")

        app = await self.start(script)
        from config.settings import set_tool_always_allow

        app.config["settings"] = set_tool_always_allow(app.config["settings"], "write_file", True)
        main = await app._open_team_session()
        await bounded(main.prompt("Start"))
        await bounded(checkpointed.wait())
        ada, = main._team.registry.members
        effect = app.workspace / "effect.txt"
        self.assertEqual(effect.read_text(), "written once")
        main._team_delivery.send(None, "main-turn", "Ada", "Read after recovery")
        durable_path = main._team_delivery.path
        running_snapshot = durable_path.read_bytes()
        app = await self.restart(app)
        # Restore the last committed running-team image, as after a crash.
        # SQLite has the original incomplete turn and its already committed tool result.
        durable_path.write_bytes(running_snapshot)
        block = False
        effect.write_text("edited after interruption")
        reopened = await app.open_session(main.id)
        restored, = reopened._team.registry.members
        projection, = reopened.team_snapshot()["members"]
        self.assertEqual((projection["status"], projection["pending"], projection["unread"]),
                         ("interrupted", "incomplete", 1))
        self.assertEqual((await reopened._team.client.runs.get(ada.thread_id, ada.run_id))["status"], "interrupted")
        peer = reopened._team.session(restored)
        with self.assertRaisesRegex(RuntimeError, "previous operation was interrupted"):
            await peer.prompt("Do not bypass the checkpoint")
        self.assertEqual(executions, ["write requested"])
        self.assertEqual(effect.read_text(), "edited after interruption")
        self.assertTrue(await bounded(reopened.recover_teammate(restored.id)))
        self.assertIsNone(peer.recovery)
        self.assertEqual(reopened.team_snapshot()["members"][0]["unread"], 0)
        self.assertEqual(executions, ["write requested"])
        self.assertEqual(effect.read_text(), "edited after interruption")

    async def test_interactive_checkpoint_remains_waiting_until_explicit_answer(self):
        calls = []

        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Ada"):
                calls.append(messages)
                if "ask" not in results(messages):
                    return answer("", {"name": "ask_user", "id": "ask",
                                       "args": {"question": "Which option?", "options": ["One", "Two"]}})
                return answer("Answered privately")
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        main._team_delivery._call_later = ManualTimer().call_later
        await bounded(main.prompt("Start"))
        ada, = main._team.registry.members
        await bounded(main._team._threads[ada.thread_id].job)
        self.assertEqual(main.team_snapshot()["members"][0]["status"], "waiting")
        app = await self.restart(app)
        reopened = await app.open_session(main.id)
        self.assertEqual(reopened.team_snapshot()["members"][0]["pending"], "interaction")
        self.assertEqual(len(calls), 1)

        async def answer_request(frontend, request):
            self.assertIsInstance(request, AskUserRequest)
            return "Two"

        with patch.object(_TeammateFrontend, "request", answer_request):
            self.assertTrue(await bounded(reopened.recover_teammate(ada.id)))
        self.assertEqual(reopened.team_snapshot()["members"][0]["status"], "idle")
        self.assertIn("Two", repr(results(calls[-1])["ask"].content))

    async def test_main_stop_and_teammate_stop_leave_other_invocations_alone(self):
        started = {name: asyncio.Event() for name in ("Ada", "Lin")}
        release_lin = asyncio.Event()
        main_blocked = asyncio.Event()
        main_woken = asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is "):
                name = prompts[0].splitlines()[0].removeprefix("Your name is ").removesuffix(".")
                started[name].set()
                if name == "Ada":
                    await asyncio.Future()
                await release_lin.wait()
                return answer("Private Lin")
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"), recruit("Lin", "l"))
            if any("Wake from new mail" in prompt for prompt in prompts):
                main_woken.set()
                await asyncio.Future()
            return answer("WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team_delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Recruit"))
        await bounded(asyncio.gather(*(event.wait() for event in started.values())))
        ada, lin = (main._team.registry.resolve(name) for name in ("Ada", "Lin"))
        jobs = [main._team._threads[member.thread_id].job for member in (ada, lin)]
        refresh_model = app._refresh_model

        async def pause_before_main_graph(session):
            if session is main:
                main_blocked.set()
                await asyncio.Future()
            await refresh_model(session)

        with patch.object(app, "_refresh_model", pause_before_main_graph):
            prompt = asyncio.create_task(main.prompt("Stop early"))
            await bounded(main_blocked.wait())
            await main.cancel()
            self.assertIsInstance((await bounded(asyncio.gather(prompt, return_exceptions=True)))[0], asyncio.CancelledError)
        self.assertEqual([member.status for member in (ada, lin)], ["running", "running"])
        self.assertFalse(any(job.done() for job in jobs))
        self.assertEqual(clock.calls, [])
        self.assertIsNone(main.recovery)

        delivery.send(lin, lin.turn_id, "Main", "Wake from new mail")
        clock.fire(5)
        await bounded(main_woken.wait())
        self.assertTrue(await bounded(main.stop_teammate(ada.id)))
        self.assertEqual(main.runtime_state, "running")
        self.assertEqual(lin.status, "running")
        self.assertEqual(ada.status, "stopped")
        self.assertTrue(jobs[0].cancelled())
        self.assertFalse(await main.stop_teammate(ada.id))
        stop_events = [event for event in app.frontend.events if getattr(event, "kind", "") == "team" and event.state == "stopped"]
        self.assertEqual([event.detail["member_id"] for event in stop_events], [ada.id])
        self.assertTrue(stop_events[0].detail["historical"])
        await main.cancel()
        if delivery._main_job is not None:
            await bounded(asyncio.gather(delivery._main_job, return_exceptions=True))
        release_lin.set()
        await bounded(jobs[1])
        self.assertIsNone(delivery._main_timer)
        self.assertEqual(main.team_snapshot()["members"][0]["pending"], "incomplete")

    async def test_disband_closes_workers_and_timers_and_stays_disabled(self):
        working = asyncio.Event()
        calls = []

        async def script(messages):
            prompts = inputs(messages)
            calls.append(prompts)
            if prompts[0].startswith("Your name is Ada"):
                if prompts[0].endswith("old assignment"):
                    working.set()
                    await asyncio.Future()
                return answer("New private result")
            if prompts[-1] == "Recruit old" and "old" not in results(messages):
                return answer("", recruit("Ada", "old", "old assignment"))
            if prompts[-1] == "Recruit new" and "new" not in results(messages):
                return answer("", recruit("Ada", "new", "new assignment"))
            return answer("Finished")

        app = await self.start(script)
        remote = {"name": "project-worker", "description": "A configured project worker", "graph_id": "project-worker"}
        app.action_resources = replace(app.action_resources, subagents=[*app.action_resources.subagents, remote])
        main = await app.open_session()
        await bounded(main.prompt("Original conversation"))
        await main.enable_team()
        self.assertIn("start_async_task", executable_tool_registry(main.agent))
        self.assertEqual(len(calls), 1)
        self.assertIn("Original conversation", inputs((await state(main))["messages"]))
        await bounded(main.prompt("Recruit old"))
        await bounded(working.wait())
        transport, delivery = main._team, main._team_delivery
        old, = transport.registry.members
        child = transport.session(old)
        job = transport._threads[old.thread_id].job
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        delivery.send(old, old.turn_id, "Main", "Discard this pending report")
        unread = delivery.mail.board[-1]
        input_message = unread.input()
        delivery.mail.accept(unread, input_message.id, invocation="closing-turn")
        await main.agent.aupdate_state({"configurable": {"thread_id": main.id}}, {"messages": [input_message]}, as_node="model")
        delivery.send(old, old.turn_id, "everyone", "Historical public entry")
        close_worker = child.close
        closing, finish_close = asyncio.Event(), asyncio.Event()

        async def pause_close(**kwargs):
            closing.set()
            await finish_close.wait()
            await close_worker(**kwargs)

        with patch("core.application.team_delivery.write_json_atomically", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                await main.disband_team()
        self.assertTrue(main.team_snapshot()["enabled"])
        self.assertEqual(unread.state, "accepted")
        self.assertFalse(job.done())
        with patch.object(child, "close", side_effect=pause_close):
            disband = asyncio.create_task(main.disband_team())
            await bounded(closing.wait())
            with self.assertRaisesRegex(ValueError, "Team is closed"):
                delivery.send(old, old.turn_id, "Main", "Late report")
            self.assertTrue(clock.calls[0].cancelled())
            self.assertTrue(job.cancelled())
            finish_close.set()
            await bounded(disband)
        self.assertTrue(transport._http.is_closed)
        self.assertEqual(child.runtime_state, "closed")
        self.assertEqual(main.team_snapshot()["members"], ())
        self.assertEqual([entry["state"] for entry in main.team_snapshot()["board"]], ["discarded", "board-only"])
        self.assertIn("old assignment", repr(main.teammate_history(old.session_id)))
        self.assertTrue({"ls", "read_file", "task", "eval"} <= set(executable_tool_registry(main.agent)))
        self.assertIn("start_async_task", executable_tool_registry(main.agent))
        self.assertNotIn("send_message", executable_tool_registry(main.agent))
        await bounded(main.prompt("Ordinary Main after disband"))
        self.assertNotIn(unread.content, repr(calls[-1]))
        call_count = len(calls)
        app = await self.restart(app)
        main = await app.open_session(main.id)
        self.assertFalse(main.team_snapshot()["enabled"])
        self.assertFalse(app.session_exists(old.session_id))
        await main.enable_team()
        self.assertEqual(main.team_snapshot()["members"], ())
        self.assertEqual(len(calls), call_count)
        await bounded(main.prompt("Recruit new"))
        current, = main._team.registry.members
        await bounded(main._team._threads[current.thread_id].job)
        self.assertNotEqual(old.id, current.id)
        self.assertNotEqual(old.session_id, current.session_id)
        self.assertEqual((await state(main))["async_tasks"][old.thread_id]["status"], "cancelled")
        self.assertTrue(all(entry["historical"] for entry in main.team_snapshot()["board"]))
        main._team_delivery.send(None, "new-team-turn", "everyone", "New team's public entry")
        newest = main.team_snapshot()["board"][-1]
        self.assertEqual((newest["historical"], newest["sequence"]), (False, 3))
        current_transport = main._team
        self.assertEqual(await app.clear_sessions(), 1)
        self.assertTrue(current_transport._http.is_closed)
        self.assertEqual(app.list_sessions(), [])

    async def test_failures_notify_once_and_explicit_turn_retries_filtered_mail(self):
        main_models = []
        fail_ada = asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                await fail_ada.wait()
                raise RuntimeError("Private provider error detail")
            main_models.append(prompts)
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("NO_UPDATE" if any(p.startswith("Team lifecycle event") for p in prompts) else "WAITING")

        app = await self.start(script)
        main = await app._open_team_session()
        delivery = main._team_delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Wait for Ada"))
        ada, = main._team.registry.members
        fail_ada.set()
        await bounded(main._team._threads[ada.thread_id].job)
        self.assertEqual(ada.status, "error")
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(main.team_snapshot()["members"][0]["pending"], "incomplete")
        self.assertIn("Team lifecycle event", repr(main_models[-1]))
        self.assertNotIn("Private provider error detail", repr(await state(main)) + repr(app.frontend.events))

        delivery.send(ada, "trusted-delivery", "Main", "Report filtered before reaching model")
        report, = delivery.mail.board
        real_filter = UnsupportedContentMiddleware._filter_request

        def filter_report(middleware, request):
            request = real_filter(middleware, request)
            return request.override(messages=[message for message in request.messages
                                             if not isinstance(message, HumanMessage) or report.content not in message.text])

        with patch.object(UnsupportedContentMiddleware, "_filter_request", filter_report):
            clock.fire(5)
            await bounded(delivery._main_job)
            self.assertEqual(report.state, "pending")
            self.assertIsNone(delivery._main_timer)
            await bounded(main.prompt("Explicit retry, still filtered"))
            self.assertIsNone(delivery._main_timer)
        await bounded(main.prompt("Explicit retry with delivery restored"))
        self.assertEqual(report.state, "presented")
        self.assertEqual(delivery.mail.board, (report,))
        lifecycle = [event for event in app.frontend.events if getattr(event, "kind", "") == "team"]
        self.assertEqual([event.state for event in lifecycle], ["error", "delivery_pending"])

    async def test_peer_startup_failure_parks_mail_and_idle_history_stays_historical(self):
        finish_initial = asyncio.Event()
        wake_starting = asyncio.Event()
        fail_wake = asyncio.Event()
        guidance, delivered = [], []

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                await finish_initial.wait()
                delivered.extend(prompt for prompt in prompts if "New assignment" in prompt)
                return answer("Private response")
            guidance.extend(message.text for message in messages if isinstance(message, SystemMessage))
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("Main finished")

        app = await self.start(script)
        main = await app._open_team_session()
        transport, delivery = main._team, main._team_delivery
        delivery._call_later = ManualTimer().call_later
        await bounded(main.prompt("Set up"))
        ada, = transport.registry.members
        thread = transport._threads[ada.thread_id]
        finish_initial.set()
        await bounded(thread.job)
        refresh_model = app._refresh_model

        async def fail_peer_start(session):
            if session.id == ada.session_id:
                wake_starting.set()
                await fail_wake.wait()
                raise RuntimeError("Private startup error")
            await refresh_model(session)

        with patch.object(app, "_refresh_model", fail_peer_start):
            delivery.send(None, "new-work", "Ada", "New assignment")
            await bounded(wake_starting.wait())
            await bounded(main.prompt("Inspect current roster"))
            self.assertIn("Ada (running, 1 unread)", guidance[-1])
            self.assertIn("Earlier team lifecycle events: Ada (idle)", guidance[-1])
            fail_wake.set()
            await bounded(thread.job)
        original, = delivery.mail.board
        self.assertEqual((original.state, original.delivery_failed), ("pending", True))
        self.assertEqual(main.team_snapshot()["members"][0]["unread"], 1)
        self.assertFalse(delivered)
        await bounded(main.prompt("Explicit recovery of Ada's unread work"))
        await bounded(thread.job)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(delivery.mail.board, (original,))
        self.assertEqual(original.state, "presented")
        events = [event for event in app.frontend.events if getattr(event, "kind", "") == "team"]
        self.assertEqual([event.state for event in events].count("delivery_pending"), 1)
        self.assertNotIn("Private startup error", repr(events))
