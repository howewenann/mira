"""Durable team lifecycle through scripted MIRA sessions and real SQLite."""

import asyncio
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from deepagents.middleware import async_subagents
from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.config import get_config
from langgraph_sdk.errors import BadRequestError

from agent.execution import executable_tool_registry
from agent.factory import create_deep_agent
from agent.teams.middleware import TeamMiddleware
from agent.teams.registry import TEAM_MEMBER
from agent.teams.work_tools import TOOLS as WORK_TOOLS
from agent.teams.sessions import _TeammateFrontend
from config.settings import set_tool_enabled
from core.execution.runner import TurnResult
from core.interface.events import RuntimeEvent
from core.interface.requests import AskUserRequest
from mira import MiraApplication
from tests.support.scripted import Frontend, ScriptedModel, answer, inputs, results, start_scripted, state
from tests.test_agent_teams import NATIVE_TOOLS, recruit
from tests.test_current_plan import artifact
from tests.test_team_communication import ManualTimer, bounded, send


def observation_query(thread_id):
    return dict(ids=[thread_id], limit=1, select=["thread_id", "status", "interrupts"],
                extract={"last_message": "values.messages[-1]"})


class TeamLifecycleTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def test_sdk_observation_is_scoped_to_one_local_assignment(self):
        async def script(messages):
            if inputs(messages)[0].startswith("Your name is Ada"):
                return answer("Private teammate answer")
            return answer("Scheduled") if "hire" in results(messages) else answer("", recruit("Ada", "hire"))

        app = await self.start(script)
        main = await app._open_team_session()
        other = await app._open_team_session()
        await bounded(main.prompt("Recruit"))
        local = main._team.local
        ada, = local.recruited_members()
        await bounded(local._threads[ada.thread_id].job)
        query = observation_query(ada.thread_id)
        with local.observing_initial():
            row, = await local.client.threads.search(**query)
        self.assertEqual(row, {
            "thread_id": ada.thread_id, "status": "idle", "interrupts": {},
            "extracted": {"last_message": {"role": "assistant",
                                           "content": "Ada completed the initial assignment turn."}},
        })
        self.assertEqual(await other._team.local.client.threads.search(**query), [])
        for change in ({"ids": []}, {"ids": [ada.thread_id, "other"]}, {"limit": 2}, {"offset": 1},
                       {"select": ["values"]}, {"extract": {"last_message": "values.messages"}}):
            with self.subTest(change=change), self.assertRaises(BadRequestError):
                await local.client.threads.search(**(query | change))
        await bounded(main.prompt("Check status"))
        task = (await state(main))["async_tasks"][ada.thread_id]
        self.assertEqual((task["status"], task["run_id"]), ("success", ada.run_id))

    async def test_legacy_owner_and_teammate_named_lead_restore_as_distinct_identities(self):
        async def script(messages):
            if inputs(messages)[-1] == "Hire" and "recruit" not in results(messages):
                return answer("", recruit("Developer", "recruit"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        owner = await app._open_team_session()
        delivery = owner._team.delivery
        delivery._call_later = ManualTimer().call_later
        await bounded(owner.prompt("Hire"))
        member, = delivery.transport.recruited_members()
        await bounded(delivery.transport._threads[member.thread_id].job)
        delivery.send(member, "report", "Lead", "Pending report")
        report, = delivery.mail.board
        receipt = report.input().id
        delivery.mail.accept(report, receipt, invocation="previous-turn")
        delivery.mail.commit_human("@Lead @Developer Follow up", "Follow up",
                                   {"Lead": "Lead", member.id: member.name}, everyone=False)
        await owner.close()

        saved = json.loads(delivery.path.read_text(encoding="utf-8"))
        saved["waiting"] = True  # Legacy NO_UPDATE left this set with an entirely idle roster.
        legacy_member = saved["members"][0]["member"]
        legacy_member["name"] = "Lead"
        legacy_member.pop("recruitment_index")
        legacy_report, legacy_human = saved["mail"]["board"]
        legacy_report.update(sender="Lead", recipient="Main", recipient_key="Main")
        receipts = legacy_human["deliveries"]
        receipts["Main"] = receipts.pop("Lead")
        receipts["Main"]["recipient"] = "Main"
        receipts[member.id]["recipient"] = "Lead"
        legacy_human["recipient"] = "Main, Lead"
        delivery.path.write_text(json.dumps(saved), encoding="utf-8")

        reopened = await app.open_session(owner.id)
        snapshot = reopened.team_snapshot()
        self.assertEqual(snapshot["lead"]["status"], "idle")
        restored, = snapshot["members"]
        self.assertEqual((snapshot["lead"]["id"], snapshot["lead"]["name"]), ("Lead", "Lead"))
        self.assertEqual((restored["id"], restored["name"], restored["session_id"], restored["recruitment_index"]),
                         (member.id, "Lead-1", member.session_id, 0))
        self.assertEqual(reopened.route_team_prompt("@Main Follow up"), (False, None))
        self.assertEqual(reopened.team_recipient_names(), ("Lead", "Lead-1"))
        actual_report, actual_human = reopened._team.delivery.mail.board
        self.assertEqual((actual_report.id, actual_report.sender, actual_report.recipient_key, actual_report.receipt),
                         (report.id, "Lead-1", "Lead", receipt))
        self.assertEqual({key: value.recipient for key, value in actual_human.deliveries.items()},
                         {"Lead": "Lead", member.id: "Lead-1"})
        self.assertEqual([entry.id for entry in reopened._team.delivery.mail.pending("Lead")],
                         [report.id, actual_human.id])
        self.assertEqual(reopened._team.delivery.mail.pending("Main"), [])
        self.assertIn("Done", repr(await state(reopened._team.local.session(reopened._team.local.registry.resolve("Lead-1")))))
        canonical = json.loads(delivery.path.read_text(encoding="utf-8"))
        self.assertEqual(canonical["members"][0]["member"]["name"], "Lead-1")
        self.assertEqual(set(canonical["mail"]["board"][1]["deliveries"]), {"Lead", member.id})

    async def restart(self, app):
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        return fresh

    async def test_native_async_construction_and_fork_tool_scope(self):
        async def fork_script(messages):
            return answer("Fork completed")

        async def script(messages):
            prompts = inputs(messages)
            call_id = prompts[-1]
            if call_id == "Recruit" and call_id not in results(messages):
                return answer("", recruit("Ada", call_id))
            if call_id.startswith("fork-") and call_id not in results(messages):
                return answer("", {"name": "task", "id": call_id, "args": {
                    "subagent_type": "fork", "description": "Read the tool list",
                }})
            return answer("Done")

        app = await self.start(script)
        project = {"name": "project-worker", "description": "Project worker", "graph_id": "project-graph"}
        fork = ScriptedModel(responses=[], script=fork_script)
        app.action_resources = replace(app.action_resources, subagents=[project, {
            "name": "fork", "description": "Synchronous fork", "mode": "fork", "model": fork,
        }])
        with patch("agent.factory.create_deep_agent", wraps=create_deep_agent) as build:
            main = await app.open_session()
        action, _ = build.call_args_list
        self.assertIn(project, action.kwargs["subagents"])
        self.assertFalse(any(isinstance(m, TeamMiddleware) for m in action.kwargs["middleware"]))
        self.assertTrue(any(node.startswith("AsyncSubAgentMiddleware.") for node in main.agent.nodes))

        for phase in ("ordinary", "enabled", "disbanded"):
            with self.subTest(phase=phase):
                if phase == "enabled":
                    await main.enable_team()
                elif phase == "disbanded":
                    await bounded(main.prompt("Recruit"))
                    await main.disband_team()
                self.assertTrue(NATIVE_TOOLS <= set(executable_tool_registry(main.agent)))
                self.assertEqual("team_recruit" in executable_tool_registry(main.agent), phase == "enabled")
                self.assertEqual("team_work_create" in executable_tool_registry(main.agent), phase == "enabled")
                self.assertFalse(WORK_TOOLS.keys() & executable_tool_registry(main.plan_agent).keys())
                fork.tool_names.clear()
                label = f"fork-{phase}"
                await bounded(main.prompt(label))
                self.assertIn("Fork completed", results((await state(main))["messages"])[label].content)
                tools, = fork.tool_names.values()
                self.assertTrue({"task", "read_file"} <= tools)
                self.assertFalse((NATIVE_TOOLS | {"team_recruit", "team_message"}) & tools)
                self.assertFalse(WORK_TOOLS.keys() & tools)

    async def test_lead_can_mix_one_off_project_delegation_and_named_recruitment(self):
        lead_prompts = {}

        async def script(messages):
            prompt = inputs(messages)[0]
            if prompt == "Check conventions":
                return answer("Project verdict")
            if prompt.startswith("Your name is Ada"):
                return answer("Team verdict")
            lead_prompts[prompt] = messages[0].text
            done = results(messages)
            if prompt == "Mixed" and "project" not in done:
                return answer("", {"name": "task", "id": "project", "args": {
                    "subagent_type": "guide", "description": "Check conventions",
                }})
            if "hire" not in done:
                return answer("", recruit("Ada", "hire"))
            return answer("Scheduled")

        app = await self.start(script)
        app.action_resources = replace(app.action_resources, subagents=[{
            "name": "guide", "description": "Project guide", "system_prompt": "Check project conventions.",
        }])
        for enabled in (True, False):
            with self.subTest(task=enabled):
                app.config["settings"] = set_tool_enabled(app.config["settings"], "task", enabled)
                main = await app._open_team_session()
                prompt = "Mixed" if enabled else "Team only"
                await bounded(main.prompt(prompt))
                local = main._team.local
                ada, = local.recruited_members()
                await bounded(local._threads[ada.thread_id].job)
                tools = self.model.tool_names[main.id]
                self.assertEqual("task" in tools, enabled)
                self.assertEqual("one-off delegation" in lead_prompts[prompt], enabled)
                self.assertTrue({"eval", "team_recruit"} <= tools)
                self.assertEqual(ada.name, "Ada")
                if enabled:
                    done = results((await state(main))["messages"])
                    self.assertIn("Project verdict", done["project"].content)

    async def test_project_async_tasks_survive_disband_and_reenable(self):
        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                await asyncio.Future()
            calls = results(messages)
            if prompts[-1] == "Launch project" and "project" not in calls:
                return answer("", {"name": "start_async_task", "id": "project", "args": {
                    "subagent_type": TEAM_MEMBER, "description": "Run a project job",
                }})
            if prompts[-1] == "Recruit local" and "local" not in calls:
                return answer("", recruit("Ada", "local"))
            if prompts[-1].startswith("list-") and prompts[-1] not in calls:
                return answer("", {"name": "list_async_tasks", "id": prompts[-1], "args": {}})
            return answer("Done")

        app = await self.start(script)
        # Project names are independent of the loopback assistant name.
        project = {"name": TEAM_MEMBER, "description": "Project worker", "graph_id": "project-graph",
                   "url": "https://project.invalid"}
        app.action_resources = replace(app.action_resources, subagents=[project])
        project_client = SimpleNamespace(
            threads=SimpleNamespace(create=AsyncMock(return_value={"thread_id": "project-thread"})),
            runs=SimpleNamespace(create=AsyncMock(return_value={"run_id": "project-run"}),
                                 get=AsyncMock(return_value={"run_id": "project-run", "status": "running"})),
        )

        async def assert_project_list(main, label):
            await bounded(main.prompt(label))
            reply = results((await state(main))["messages"])[label].content
            self.assertIn("1 tracked task(s)", reply)
            self.assertIn("project-thread", reply)

        with patch.object(async_subagents, "get_client", return_value=project_client) as get_client:
            main = await app.open_session()
            await bounded(main.prompt("Launch project"))
            project_task = (await state(main))["async_tasks"]["project-thread"]
            await main.enable_team()
            self.assertEqual((await state(main))["async_tasks"]["project-thread"], project_task)
            await bounded(main.prompt("Recruit local"))
            local, = main._team.local.registry.members
            await assert_project_list(main, "list-enabled")
            project_task = (await state(main))["async_tasks"]["project-thread"]
            await main.disband_team()
            self.assertEqual((await state(main))["async_tasks"]["project-thread"], project_task)
            main = await app.open_session(main.id)
            await assert_project_list(main, "list-disabled")
            await main.enable_team()
            await assert_project_list(main, "list-reenabled")
            self.assertEqual(main.team_snapshot()["members"], ())
            tasks = (await state(main))["async_tasks"]
            self.assertEqual(tasks[local.thread_id]["status"], "cancelled")
            self.assertEqual((tasks["project-thread"]["run_id"], tasks["project-thread"]["status"]),
                             ("project-run", "running"))
            self.assertTrue(all(call.kwargs["url"] == project["url"] for call in get_client.call_args_list))
            self.assertTrue(all(call.kwargs["thread_id"] == "project-thread"
                                for call in project_client.runs.get.await_args_list))
            project_client.threads.create.assert_awaited_once()

    async def test_disband_requires_idle_main_during_recruitment_and_automatic_wake(self):
        provisioning = asyncio.Event()
        finish_provisioning = asyncio.Event()
        waking = asyncio.Event()
        finish_wake = asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                return answer("WAITING")
            if "hire" not in results(messages):
                return answer("", recruit("Ada", "hire"))
            if any("Wake Lead" in prompt for prompt in prompts):
                waking.set()
                await finish_wake.wait()
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        transport, delivery = main._team.local, main._team.delivery
        graph = main.agent
        open_member = transport._open_teammate

        async def pause_provisioning(member):
            provisioning.set()
            await finish_provisioning.wait()
            return await open_member(member)

        async def assert_disband_rejected():
            saved = delivery.path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "Lead must be idle"):
                await main.disband_team()
            self.assertIs(main.agent, graph)
            self.assertIs(main._team.local, transport)
            self.assertEqual(delivery.path.read_bytes(), saved)

        clock = ManualTimer()
        delivery._call_later = clock.call_later
        with patch.object(transport, "_open_teammate", pause_provisioning):
            turn = asyncio.create_task(main.prompt("Recruit"))
            try:
                await bounded(provisioning.wait())
                await assert_disband_rejected()
                self.assertFalse(turn.cancelling())
            finally:
                finish_provisioning.set()
            self.assertEqual((await bounded(turn)).final_text, "NO_UPDATE")

        local, = transport.registry.members
        await bounded(transport._threads[local.thread_id].job)
        delivery.send(local, local.turn_id, "Lead", "Wake Lead")
        clock.fire(5)
        job = delivery._main_job
        try:
            await bounded(waking.wait())
            await assert_disband_rejected()
            self.assertFalse(job.cancelling())
        finally:
            finish_wake.set()
        await bounded(job)
        await main.disband_team()
        self.assertFalse(main.team_snapshot()["enabled"])

    async def test_disband_preserves_main_checkpoint_until_recovery_finishes(self):
        awaiting_answer = asyncio.Event()
        answer_ready = asyncio.Event()

        async def script(messages):
            if "question" not in results(messages):
                return answer("", {"name": "ask_user", "id": "question", "args": {
                    "question": "Choose a value", "options": ["One", "Two"],
                }})
            return answer("Recovered Lead")

        async def answer_request(request):
            self.assertIsInstance(request, AskUserRequest)
            awaiting_answer.set()
            await answer_ready.wait()
            return "Two"

        app = await self.start(script)
        main = await app._open_team_session()
        graph = main.agent
        with self.assertRaisesRegex(AssertionError, "Unexpected frontend request"):
            await bounded(main.prompt("Ask"))
        with self.assertRaisesRegex(RuntimeError, "pending checkpoint"):
            await main.disband_team()
        self.assertIs(main.recovery["agent"], graph)
        self.assertFalse(main.recovery["incomplete"])

        with patch.object(app.frontend, "request", answer_request):
            recovery = asyncio.create_task(main.resume_pending())
            try:
                await bounded(awaiting_answer.wait())
                with self.assertRaisesRegex(RuntimeError, "Lead must be idle"):
                    await main.disband_team()
                self.assertIs(main.agent, graph)
            finally:
                answer_ready.set()
            self.assertEqual((await bounded(recovery)).final_text, "Recovered Lead")
        await main.disband_team()
        self.assertFalse(main.team_snapshot()["enabled"])

    async def test_first_inline_implementation_after_restart_delivers_to_restored_member(self):
        received = asyncio.Event()

        async def script(messages):
            prompts = inputs(messages)
            if prompts[0].startswith("Your name is Ada"):
                if "Check the new Plan" in prompts[-1]:
                    received.set()
                return answer("WAITING")
            return answer("Scheduled") if "hire" in results(messages) else answer("", recruit("Ada", "hire"))

        app = await self.start(script)
        main = await app._open_team_session()
        await bounded(main.prompt("Hire"))
        ada, = main._team.local.recruited_members()
        await bounded(main._team.local._threads[ada.thread_id].job)
        app = await self.restart(app)
        main = await app.open_session(main.id)
        delivery = main._team.delivery
        await main.set_mode("plan")

        async def run_phase(**kwargs):
            if kwargs["planning_stage"]:
                self.assertFalse(delivery._armed)
                return TurnResult(formal_review={"action": "implement", "artifact": artifact()})
            delivery.send(None, main.mode["turn_id"], "Ada", "Check the new Plan")
            return TurnResult()

        await bounded(main.prompt("Plan then implement", turn_runner=run_phase))
        await bounded(received.wait())

    async def test_restart_restores_history_board_and_native_associations(self):
        seen = []

        async def script(messages):
            prompts = inputs(messages)
            seen.append((get_config()["configurable"]["thread_id"], prompts))
            if prompts[0].startswith("Your name is Ada"):
                return AIMessage(content=[{"type": "reasoning", "reasoning": "Private review notes"},
                                          {"type": "text", "text": "WAITING"}])
            if prompts[-1] == "Hire" and "a" not in results(messages):
                return answer("", recruit("Ada", "a", "Initial private assignment"))
            if prompts[-1] == "Deliver" and "work" not in results(messages):
                return answer("", send("Ada", "Already seen", "work"))
            if prompts[-1] == "Deliver":
                return answer("Announcement")
            if prompts[-1] == "Send later work" and "later" not in results(messages):
                return answer("", send("Ada", "Work after reopening", "later"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        await bounded(main.prompt("Hire"))
        transport, delivery = main._team.local, main._team.delivery
        ada, = transport.registry.members
        await bounded(transport._threads[ada.thread_id].job)
        await bounded(main.prompt("Deliver"))
        await bounded(transport._threads[ada.thread_id].job)
        private = transport.session(ada)
        delivery._call_later = ManualTimer().call_later
        delivery.send(ada, ada.turn_id, "Lead", "Unconfirmed report")
        report = delivery.mail.board[-1]
        receipt = report.input().id
        delivery.mail.accept(report, receipt, invocation="interrupted-main-turn")
        delivery.send(ada, ada.turn_id, "Lead", "Next pending report")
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
        transport, delivery = reopened._team.local, reopened._team.delivery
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
        self.assertIn("Private review notes", repr(reopened.teammate_history(restored.session_id)))
        self.assertNotIn("Private review notes", repr(await state(reopened)))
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
            return answer("Lead finished")

        app = await self.start(script)
        from config.settings import set_tool_always_allow

        app.config["settings"] = set_tool_always_allow(app.config["settings"], "write_file", True)
        main = await app._open_team_session()
        await bounded(main.prompt("Start"))
        await bounded(checkpointed.wait())
        ada, = main._team.local.registry.members
        effect = app.workspace / "effect.txt"
        self.assertEqual(effect.read_text(), "written once")
        main._team.delivery.send(None, "main-turn", "Ada", "Read after recovery")
        durable_path = main._team.delivery.path
        running_snapshot = durable_path.read_bytes()
        app = await self.restart(app)
        # Restore the last committed running-team image, as after a crash.
        # SQLite has the original incomplete turn and its already committed tool result.
        durable_path.write_bytes(running_snapshot)
        block = False
        effect.write_text("edited after interruption")
        reopened = await app.open_session(main.id)
        restored, = reopened._team.local.registry.members
        projection, = reopened.team_snapshot()["members"]
        self.assertEqual((projection["status"], projection["pending"], projection["unread"]),
                         ("interrupted", "incomplete", 1))
        self.assertEqual((await reopened._team.local.client.runs.get(ada.thread_id, ada.run_id))["status"], "interrupted")
        peer = reopened._team.local.session(restored)
        with self.assertRaisesRegex(RuntimeError, "Interrupted tool execution"):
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
        main._team.delivery._call_later = ManualTimer().call_later
        await bounded(main.prompt("Start"))
        ada, = main._team.local.registry.members
        await bounded(main._team.local._threads[ada.thread_id].job)
        self.assertEqual(main.team_snapshot()["members"][0]["status"], "waiting")
        app = await self.restart(app)
        reopened = await app.open_session(main.id)
        self.assertEqual(reopened.team_snapshot()["members"][0]["pending"], "interaction")
        row, = await reopened._team.local.client.threads.search(**observation_query(ada.thread_id))
        self.assertEqual((row["status"], row["extracted"]), ("interrupted", {"last_message": None}))
        self.assertEqual(len(calls), 1)

        async def answer_request(frontend, request):
            self.assertIsInstance(request, AskUserRequest)
            return "Two"

        with patch.object(_TeammateFrontend, "request", answer_request):
            self.assertTrue(await bounded(reopened.recover_teammate(ada.id)))
        self.assertEqual(reopened.team_snapshot()["members"][0]["status"], "idle")
        self.assertIn("Two", repr(results(calls[-1])["ask"].content))

    async def test_request_settlement_is_durable_and_isolated(self):
        notices = asyncio.Queue()

        class InteractionFrontend(Frontend):
            teammate_interactions = True

            def emit(self, event):
                super().emit(event)
                if (isinstance(event, RuntimeEvent) and event.kind == "team_view"
                        and event.state == "notice" and event.detail["metadata"].get("request_id")):
                    notices.put_nowait(event.detail)

        async def script(messages):
            tools = results(messages)
            if inputs(messages)[0].startswith("Your name is "):
                if "question" not in tools:
                    return answer("", {"name": "ask_user", "id": "question",
                                       "args": {"question": "Choose", "options": ["One", "Two"]}})
                return answer("Private answer received")
            if "hire-ada" not in tools:
                return answer("", recruit("Ada", "hire-ada"), recruit("Lin", "hire-lin"))
            return answer("Lead ready")

        app = await self.start(script)
        app.frontend = InteractionFrontend()
        main = await app._open_team_session()
        main._team.delivery._call_later = ManualTimer().call_later
        await bounded(main.prompt("Recruit"))
        for _ in range(2):
            await bounded(notices.get())
        ada, lin = (main._team.local.registry.resolve(name) for name in ("Ada", "Lin"))
        ada_request, lin_request = (main._team.local.session(member).frontend.pending for member in (ada, lin))
        path = main.store.path(main.id)

        def persisted_notices():
            return {event["metadata"]["request_id"]: event for event in json.loads(
                path.read_text(encoding="utf-8"))["events"] if event.get("metadata", {}).get("request_id")}

        original = persisted_notices()
        self.assertTrue(main.respond_to_teammate(ada_request, "Two"))
        await bounded(main._team.local._threads[ada.thread_id].job)
        answered = await bounded(notices.get())
        self.assertEqual(answered["text"], "Ada's request was answered.")
        self.assertEqual(persisted_notices()[ada_request.id]["text"], answered["text"])
        self.assertEqual(persisted_notices()[lin_request.id], original[lin_request.id])
        self.assertFalse(main.respond_to_teammate(ada_request, "One"))
        main._team.delivery.settle_request(answered["id"], ada_request.id, ada, False)
        main._team.delivery.settle_request(original[lin_request.id]["id"], ada_request.id, ada, False)
        self.assertTrue(notices.empty())
        self.assertEqual(persisted_notices()[ada_request.id]["text"], answered["text"])
        self.assertEqual(persisted_notices()[lin_request.id], original[lin_request.id])

        fresh = await self.restart(app)
        closed = await bounded(notices.get())
        self.assertEqual(closed["text"], "Lin's request was closed.")
        self.assertEqual(persisted_notices()[lin_request.id]["text"], closed["text"])
        reopened = await fresh.open_session(main.id)
        self.assertEqual(reopened.team_pending_requests(), ())
        self.assertEqual({event["metadata"]["request_id"]: event["text"] for event in reopened.record["events"]
                          if event.get("metadata", {}).get("request_id")},
                         {ada_request.id: answered["text"], lin_request.id: closed["text"]})
        self.assertEqual({key: event["id"] for key, event in persisted_notices().items()},
                         {key: event["id"] for key, event in original.items()})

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
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Recruit"))
        await bounded(asyncio.gather(*(event.wait() for event in started.values())))
        ada, lin = (main._team.local.registry.resolve(name) for name in ("Ada", "Lin"))
        jobs = [main._team.local._threads[member.thread_id].job for member in (ada, lin)]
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

        delivery.send(lin, lin.turn_id, "Lead", "Wake from new mail")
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
                return answer("WAITING")
            if prompts[-1] == "Recruit old" and "old" not in results(messages):
                return answer("", recruit("Ada", "old", "old assignment"))
            if prompts[-1] == "Recruit new" and "new" not in results(messages):
                return answer("", recruit("Ada", "new", "new assignment"))
            return answer("NO_UPDATE")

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
        transport, delivery = main._team.local, main._team.delivery
        old, = transport.registry.members
        child = transport.session(old)
        job = transport._threads[old.thread_id].job
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        delivery.send(old, old.turn_id, "Lead", "Discard this pending report")
        unread = delivery.mail.board[-1]
        input_message = unread.input()
        delivery.mail.accept(unread, input_message.id, invocation="closing-turn")
        await main.agent.aupdate_state({"configurable": {"thread_id": main.id}}, {"messages": [input_message]}, as_node="model")
        delivery.mail.return_final(None, "history", "Historical public entry")
        close_worker = child.close
        closing, finish_close = asyncio.Event(), asyncio.Event()

        async def pause_close(**kwargs):
            closing.set()
            await finish_close.wait()
            await close_worker(**kwargs)

        with patch("agent.teams.delivery.write_json_atomically", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                await main.disband_team()
        self.assertTrue(main.team_snapshot()["enabled"])
        self.assertEqual(unread.state, "accepted")
        self.assertFalse(job.done())
        with patch.object(child, "close", side_effect=pause_close):
            disband = asyncio.create_task(main.disband_team())
            await bounded(closing.wait())
            with self.assertRaisesRegex(ValueError, "Team is closed"):
                delivery.send(old, old.turn_id, "Lead", "Late report")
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
        self.assertNotIn("team_message", executable_tool_registry(main.agent))
        await bounded(main.prompt("Ordinary Lead after disband"))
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
        current, = main._team.local.registry.members
        await bounded(main._team.local._threads[current.thread_id].job)
        self.assertNotEqual(old.id, current.id)
        self.assertNotEqual(old.session_id, current.session_id)
        self.assertEqual((await state(main))["async_tasks"][old.thread_id]["status"], "cancelled")
        self.assertTrue(all(entry["historical"] for entry in main.team_snapshot()["board"]))
        main._team.delivery.mail.return_final(None, "new-team-turn", "New team's public entry")
        newest = main.team_snapshot()["board"][-1]
        self.assertEqual((newest["historical"], newest["sequence"]), (False, 3))
        current_transport = main._team.local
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
        delivery = main._team.delivery
        clock = ManualTimer()
        delivery._call_later = clock.call_later
        await bounded(main.prompt("Wait for Ada"))
        ada, = main._team.local.registry.members
        fail_ada.set()
        await bounded(main._team.local._threads[ada.thread_id].job)
        self.assertEqual(ada.status, "error")
        row, = await main._team.local.client.threads.search(**observation_query(ada.thread_id))
        self.assertEqual((row["status"], row["extracted"]), ("error", {"last_message": None}))
        clock.fire(0)
        await bounded(delivery._main_job)
        self.assertEqual(main.team_snapshot()["members"][0]["pending"], "incomplete")
        self.assertIn("Team lifecycle event", repr(main_models[-1]))
        self.assertIn("Ada (error)", main_models[-1][-1])
        self.assertNotIn("Private provider error detail", repr(await state(main)) + repr(app.frontend.events))

        delivery.send(ada, "trusted-delivery", "Lead", "Report filtered before reaching model")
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
                return answer("WAITING")
            guidance.extend(message.text for message in messages if isinstance(message, SystemMessage))
            if "a" not in results(messages):
                return answer("", recruit("Ada", "a"))
            return answer("NO_UPDATE")

        app = await self.start(script)
        main = await app._open_team_session()
        transport, delivery = main._team.local, main._team.delivery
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
