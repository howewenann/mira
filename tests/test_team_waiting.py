"""Team coordination against real MIRA sessions and scripted model calls."""

import asyncio
import json
import unittest

from langchain_core.messages import HumanMessage, ToolMessage

from agent.teams.approvals import PendingWrites, unresolved_write
from agent.teams.polling import stalled
from core.execution.runner import resolve_approval_decisions
from mira import MiraApplication
from tests.support.scripted import Frontend, answer, inputs, results, start_scripted, state
from tests.test_agent_teams import recruit
from tests.test_team_communication import ManualTimer, bounded, send
from tests.test_team_work import create, tool


def review(task_id="2"):
    call = recruit("Reviewer", "review", "Review the site")
    call["args"]["task_id"] = task_id
    return call


class WaitingTests(unittest.IsolatedAsyncioTestCase):
    start = start_scripted

    async def test_alternating_reads_end_only_reviewer_turn(self):
        # First four queries from the CV incident, followed by the original nag.
        queries = [("ls", {}), ("glob", {"pattern": "**/*"}), ("ls", {}), ("ls", {})]
        calls = []

        async def script(messages):
            if inputs(messages)[0] == "Start":
                return answer("Scheduled") if results(messages) else answer("", recruit("Reviewer", "review"))
            i = len(calls)
            calls.append(i)
            if i < len(queries):
                name, extra = queries[i]
                return answer("", tool(name, str(i), path="/", **extra))
            return answer("", send("Lead", "Still waiting", "nag")) if i == 4 else answer("Done")

        app = await self.start(script)
        app.config["settings"]["system"]["repeated_tool_call_guard"]["enabled"] = True
        lead = await app._open_team_session()
        await bounded(lead.prompt("Start"))
        local = lead._team.local
        member, = local.recruited_members()
        await bounded(local._threads[member.thread_id].job)
        self.assertIn("RepeatedToolCallMiddleware.before_model", local.session(member).agent.nodes)
        self.assertEqual(len(calls), 4)
        self.assertEqual(member.status, "idle")
        board = [m for m in lead._team.delivery.mail.board if m.sender_key == member.id]
        self.assertEqual(len(board), 1)
        self.assertIn("unchanged filesystem", board[0].content)

    async def test_invalid_task_does_not_reserve_name_or_launch(self):
        async def script(messages):
            done = results(messages)
            if "review" not in done:
                return answer("", review())
            self.assertEqual(done["review"].status, "error")
            return answer("No task")

        app = await self.start(script)
        lead = await app._open_team_session()
        await bounded(lead.prompt("Setup"))
        self.assertFalse(lead._team.local.registry.members)
        self.assertFalse(lead._team.local.native_tasks())

    async def test_recruitment_waits_for_both_dependencies_without_creating_tasks(self):
        reviews = []

        async def script(messages):
            prompt, done = inputs(messages)[0], results(messages)
            if "Your name is Reviewer" in prompt:
                reviews.append(inputs(messages))
                return answer("Reviewed")
            if "Your name is Builder" in prompt:
                for key in ("1", "2"):
                    for call in (tool("team_work_list", "list" + key),
                                 tool("team_work_claim", "claim" + key, task_id=key),
                                 tool("team_work_complete", "done" + key, task_id=key, result="Built")):
                        if call["id"] not in done:
                            self.assertEqual(local.registry.resolve("Reviewer").deferred_task, "3")
                            return answer("", call)
                return answer("Built")
            builder = recruit("Builder", "builder")
            builder["args"]["task_id"] = "1"
            for step in (create("API"), create("UI"), create("Review", "1", "2"), review("3"), builder):
                if step["id"] not in done:
                    return answer("", step)
            return answer("Scheduled")

        app = await self.start(script)
        lead = await app._open_team_session()
        local = lead._team.local
        await bounded(lead.prompt("Setup"))
        for name in ("Builder", "Reviewer"):
            await bounded(local._threads[local.registry.resolve(name).thread_id].job)
        self.assertEqual(len(lead._team.delivery.work.board()), 3)
        self.assertEqual(len(reviews), 1)
        self.assertIn("Claim and complete task #3", reviews[0][0])
        self.assertEqual(reviews[0][1], "Shared work from Builder:\ndependency_ready: #3 Review")

    def test_progress_and_parallel_observations(self):
        def batch(value, *ids):
            return [answer("", *(tool("ls", key, path="/") for key in ids)),
                    *(ToolMessage(value, tool_call_id=key) for key in ids)]

        first = batch("a", "1", "2", "3")
        self.assertFalse(stalled(first))
        self.assertFalse(stalled(first + batch("a", "4") + batch("b", "5")))
        self.assertTrue(stalled(first + batch("a", "4") + batch("a", "5")))
        self.assertFalse(stalled(first + batch("a", "4") + [HumanMessage("New input")] + batch("a", "5")))

    def test_new_directories_are_progress_until_the_checks_repeat(self):
        history = []
        for i, path in enumerate(("/", "/a", "/", "/b", "/", "/b", "/")):
            history.extend([answer("", tool("ls", str(i), path=path)),
                            ToolMessage("same", tool_call_id=str(i))])
            self.assertEqual(stalled(history), i == 6, path)

    async def test_unchanged_board_ends_polling_but_new_input_can_resume(self):
        polls = []

        async def script(messages):
            if inputs(messages)[-1] == "Continue":
                return answer("Resumed")
            if not results(messages):
                return answer("", create("Build"))
            polls.append(len(polls))
            if len(polls) > 3:
                return answer("Should have paused")
            return answer("", tool("team_work_list", str(len(polls))))

        app = await self.start(script)
        lead = await app._open_team_session()
        await bounded(lead.prompt("Check work"))
        self.assertEqual(len(polls), 3)
        self.assertIn("unchanged shared work", (await state(lead))["messages"][-1].text)
        self.assertIsNone(lead._team.delivery._main_timer)
        self.assertEqual((await bounded(lead.prompt("Continue"))).final_text, "Resumed")

    def test_changed_owner_status_breaks_shared_work_polling(self):
        messages = []
        for key, status in enumerate(("running", "running", "waiting", "waiting", "waiting")):
            messages.extend([answer("", tool("team_work_get", str(key), task_id="1")),
                             ToolMessage(status, name="team_work_get", tool_call_id=str(key))])
            self.assertEqual(stalled(messages), key == 4)

    async def test_stranded_prerequisite_can_be_reassigned_after_restart(self):
        async def script(messages):
            prompts, done = inputs(messages), results(messages)
            if "Your name is Reviewer" in prompts[0]:
                return answer("Reviewed")
            if "Your name is Builder" in prompts[0]:
                if "assigned:" not in repr(prompts):
                    return answer("Ready")
                if "start" not in done:
                    return answer("", tool("team_work_start", "start", task_id="1"))
                if "finish" not in done:
                    return answer("", tool("team_work_complete", "finish", task_id="1", result="Built"))
                return answer("Done")
            for step in (create("Build"), create("Review", "1"), review(), recruit("Builder", "builder"),
                         tool("team_work_assign", "bad", task_id="1", owner="Reviewer")):
                if step["id"] not in done:
                    return answer("", step)
            self.assertEqual(done["bad"].status, "error")
            self.assertIn("Reviewer is waiting for #1", done["bad"].content)
            if "Recover" in prompts and "fix" not in done:
                return answer("", tool("team_work_assign", "fix", task_id="1", owner="Builder"))
            return answer("Ready")

        app = await self.start(script)
        lead = await app._open_team_session()
        await bounded(lead.prompt("Setup"))
        local = lead._team.local
        await bounded(local._threads[local.registry.resolve("Builder").thread_id].job)
        delivery = lead._team.delivery
        self.assertIsNone(delivery.work.state.items["1"].owner)
        # Reproduce the ownership saved by older versions before reopening.
        delivery.work.state.items["1"].owner = local.registry.resolve("Reviewer").id
        delivery.save()
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        lead = await fresh.open_session(lead.id)
        local, work = lead._team.local, lead._team.delivery.work
        reviewer = local.registry.resolve("Reviewer")
        self.assertEqual(reviewer.deferred_task, "2")
        build, review_task = json.loads(work.summary())["tasks"]
        self.assertIn("Reviewer is waiting for #1", build["assignment_warning"])
        self.assertNotIn("assignment_warning", review_task)
        await bounded(lead.prompt("Recover"))
        await bounded(local._threads[local.registry.resolve("Builder").thread_id].job)
        await bounded(local._threads[reviewer.thread_id].job)
        self.assertEqual(work.state.items["1"].status, "completed")
        self.assertIsNone(reviewer.deferred_task)
        self.assertEqual(len(local._threads[reviewer.thread_id].runs), 1)
        self.assertNotIn("assignment_warning", work.summary())

    async def test_deferred_assignment_survives_restart_and_runs_once(self):
        reviews = []

        async def script(messages):
            prompt = inputs(messages)[0]
            done = results(messages)
            if "Your name is Reviewer" in prompt:
                reviews.append(prompt)
                return answer("Reviewed")
            if "Your name is Builder" in prompt:
                if "read" not in done:
                    return answer("", tool("team_work_list", "read"))
                if "claim" not in done:
                    return answer("", tool("team_work_claim", "claim", task_id="1"))
                if "finish" not in done:
                    return answer("", tool("team_work_complete", "finish", task_id="1", result="Ready"))
                return answer("Built")
            if "create-Site" not in done:
                return answer("", create("Site"))
            if "create-Review" not in done:
                return answer("", create("Review", "1"))
            if "review" not in done:
                return answer("", review())
            if "Build" in inputs(messages) and "builder" not in done:
                return answer("", recruit("Builder", "builder"))
            return answer("Scheduled")

        app = await self.start(script)
        lead = await app._open_team_session()
        await bounded(lead.prompt("Setup"))
        reviewer, = lead._team.local.recruited_members()
        self.assertEqual(reviewer.deferred_task, "2")
        self.assertNotIn("team_shutdown_request", self.model.tool_names[lead.id])
        with self.assertRaisesRegex(ValueError, "cannot acknowledge shutdown"):
            lead._team.delivery.work.call(None, lead.mode["turn_id"], tool("team_shutdown_request", "stop", owner="Reviewer"),
                                          checkpoint_id="stop")
        self.assertFalse(lead._team.delivery.work.state.shutdown)
        lead._team.delivery.send(None, lead.mode["turn_id"], "Reviewer", "Please check the title too")
        self.assertIsNone(lead._team.local._threads[reviewer.thread_id].job)
        self.assertFalse(reviews)
        await app.shutdown()
        fresh = await MiraApplication.start(workspace=app.workspace, config=app.config, frontend=Frontend())
        self.addAsyncCleanup(fresh.shutdown)
        lead = await fresh.open_session(lead.id)
        local = lead._team.local
        reviewer, = local.recruited_members()
        self.assertEqual(reviewer.deferred_task, "2")
        self.assertFalse(reviews)
        await bounded(lead.prompt("Build"))
        builder = local.registry.resolve("Builder")
        await bounded(local._threads[builder.thread_id].job)
        self.assertIsNone(reviewer.deferred_task)
        await bounded(local._threads[reviewer.thread_id].job)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(len(local._threads[reviewer.thread_id].runs), 1)
        self.assertFalse(lead._team.delivery.mail.pending(reviewer.id))
        self.assertEqual(lead._team.delivery.work.state.items["1"].status, "completed")

    async def test_failed_build_does_not_activate_reviewer(self):
        async def script(messages):
            prompt = inputs(messages)[0]
            done = results(messages)
            if "Your name is Builder" in prompt:
                for call in (tool("team_work_list", "list"), tool("team_work_claim", "claim", task_id="1"),
                             tool("write_file", "write", file_path="/index.html", content="site"),
                             tool("team_work_complete", "finish", task_id="1", result="Done")):
                    if call["id"] not in done:
                        return answer("", call)
                return answer("Stopped")
            if "create-Site" not in done:
                return answer("", create("Site"))
            if "create-Review" not in done:
                return answer("", create("Review", "1"))
            if "review" not in done:
                return answer("", review(), recruit("Builder", "builder"))
            return answer("Scheduled")

        app = await self.start(script)
        app.frontend.teammate_interactions = True
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                lead = await app._open_team_session()
                await bounded(lead.prompt("Setup"))
                local = lead._team.local
                builder = local.registry.resolve("Builder")
                reviewer = local.registry.resolve("Reviewer")
                async with asyncio.timeout(15):
                    while not lead.team_pending_requests():
                        await asyncio.sleep(0.02)
                self.assertIsNone(local._threads[reviewer.thread_id].job)
                if cancel:
                    self.assertTrue(await lead.stop_teammate(builder.id))
                else:
                    pending = lead.teammate_inspection(builder.id).pending
                    self.assertTrue(lead.respond_to_teammate(pending, [{"type": "reject_once"}]))
                    await bounded(local._threads[builder.thread_id].job)
                    messages = (await state(local.session(builder)))["messages"]
                    self.assertNotIn("finish", results(messages))
                    self.assertIn("File change declined", messages[-1].text)
                self.assertFalse(lead._team.delivery.writes.owners)
                self.assertEqual(lead._team.delivery.work.state.items["1"].status, "in_progress")
                self.assertIsNone(local._threads[reviewer.thread_id].job)

    async def test_team_steering_does_not_clear_failed_write_before_completion(self):
        write = tool("write_file", "write", file_path="/index.html", content="site")

        async def script(messages):
            done = results(messages)
            if inputs(messages)[0] == "Build":
                for step in (create("Site"), create("Review", "1"), review(), recruit("Builder", "builder")):
                    if step["id"] not in done:
                        return answer("", step)
                return answer("Scheduled")
            if "Your name is Reviewer" in inputs(messages)[0]:
                return answer("Reviewed")
            for step in (tool("team_work_list", "list"), tool("team_work_claim", "claim", task_id="1")):
                if step["id"] not in done:
                    return answer("", step)
            if "write" not in done:
                delivery.writes.check("Lead", write, reserve=True)
                return answer("", write)
            if "check" not in done:
                delivery.writes.release("Lead")
                delivery.send(None, lead.mode["turn_id"], "Builder", "Check status")
                return answer("", tool("ls", "check", path="/"))
            if "finish" not in done:
                return answer("", tool("team_work_complete", "finish", task_id="1", result="Done"))
            return answer("Stopped")

        app = await self.start(script)
        app.config["settings"]["hitl"]["tools"]["write_file"]["always_allow"] = True
        lead = await app._open_team_session()
        delivery, local = lead._team.delivery, lead._team.local
        await bounded(lead.prompt("Build"))
        builder = local.registry.resolve("Builder")
        await bounded(local._threads[builder.thread_id].job)
        messages = (await state(local.session(builder)))["messages"]
        done = results(messages)
        self.assertEqual(done["write"].status, "error")
        mail = next(m for m in messages if isinstance(m, HumanMessage) and "Check status" in m.text)
        self.assertLess(messages.index(done["write"]), messages.index(mail))
        self.assertLess(messages.index(mail), messages.index(done["finish"]))
        self.assertIn("write_file on '/index.html' failed", done["finish"].content)
        self.assertIn("Report the evidence to Lead", done["finish"].content)
        self.assertEqual(delivery.work.state.items["1"].status, "in_progress")
        self.assertEqual(local.registry.resolve("Reviewer").deferred_task, "2")
        self.assertTrue(unresolved_write(messages, delivery.mail.steering_ids(builder, builder.turn_id)))
        lead.route_team_prompt("@Builder Report status only")
        await bounded(local._threads[builder.thread_id].job)
        resumed = (await state(local.session(builder)))["messages"]
        self.assertIn("Report status only", inputs(resumed)[-1])
        self.assertFalse(unresolved_write(resumed, delivery.mail.steering_ids(builder, builder.turn_id)))

    async def test_pending_write_blocks_lead_until_rejection(self):
        path = "/index.html"
        retries = []

        async def script(messages):
            done = results(messages)
            if inputs(messages)[0] != "Build":
                if "write" not in done:
                    return answer("", tool("write_file", "write", file_path=path, content="builder"))
                return answer("", tool("write_file", "retry", file_path="./index.html", content="builder"))
            if "builder" not in done:
                return answer("", recruit("Builder", "builder"))
            if inputs(messages)[-1] == "Try":
                if "takeover" not in done:
                    return answer("", tool("write_file", "takeover", file_path=path, content="lead"))
                retries.append("takeover")
            if inputs(messages)[-1] == "Contact":
                if "contact" not in done:
                    return answer("", send("Builder", "Please check the title.", "contact"))
                retries.append("nag")
            if inputs(messages)[-1] == "Mixed":
                if "files" not in done:
                    return answer("", tool("write_file", "blocked", file_path=path, content="lead"),
                                  tool("ls", "files", path="/"))
                return answer("Inspected files")
            return answer("Scheduled")

        app = await self.start(script)
        app.frontend.teammate_interactions = True
        lead = await app._open_team_session()
        await bounded(lead.prompt("Build"))
        async with asyncio.timeout(15):
            while not lead.team_pending_requests():
                for member in lead._team.local.recruited_members():
                    if member.status in {"idle", "error"}:
                        self.fail(str(lead._team.local.session(member).record["events"]))
                await asyncio.sleep(0.02)
        member, = lead._team.local.recruited_members()
        pending = lead.teammate_inspection(member.id).pending
        self.assertTrue(lead._team.delivery.writes.owners)
        before = len(lead._team.delivery.mail.board)
        await bounded(lead.prompt("Try"))
        self.assertIn("pending operation", results((await state(lead))["messages"])["takeover"].text)
        self.assertEqual(len(lead._team.delivery.mail.board), before)
        await bounded(lead.prompt("Contact"))
        self.assertEqual(retries, [])
        self.assertEqual(len(lead._team.delivery.mail.pending(member.id)), 1)
        self.assertEqual(len(lead._team.delivery.mail.board), before + 1)
        self.assertNotIn("team_shutdown_request", self.model.tool_names[lead.id])
        self.assertEqual((await bounded(lead.prompt("Mixed"))).final_text, "Inspected files")
        self.assertEqual(results((await state(lead))["messages"])["files"].status, "success")
        self.assertEqual(lead.teammate_inspection(member.id).pending.id, pending.id)
        self.assertTrue(lead.respond_to_teammate(pending, [{"type": "reject_once"}]))
        await asyncio.wait_for(lead._team.local._threads[member.thread_id].job, 5)
        self.assertFalse(lead.team_pending_requests())
        self.assertEqual([e["name"] for e in lead._team.local.session(member).record["events"]
                          if e["type"] == "tool_call"], ["write_file"])
        self.assertFalse(lead._team.delivery.writes.owners)
        self.assertFalse((app.workspace / "index.html").exists())

    async def test_waiting_peer_does_not_echo_its_assignment_as_a_result(self):
        async def script(messages):
            prompt = inputs(messages)[0]
            if prompt.startswith("Your name is Builder"):
                return answer("", tool("write_file", "write", file_path="/index.html", content="site"))
            if prompt.startswith("Your name is Reviewer"):
                if "contact" in results(messages):
                    return answer("Unexpected continuation")
                return answer("", send("Builder", "Check the title", "contact"))
            if "builder" not in results(messages):
                return answer("", recruit("Builder", "builder"))
            if "Review" in inputs(messages) and "review" not in results(messages):
                return answer("", recruit("Reviewer", "review", "Private review instructions"))
            return answer("Scheduled")

        app = await self.start(script)
        app.frontend.teammate_interactions = True
        lead = await app._open_team_session()
        await bounded(lead.prompt("Build"))
        async with asyncio.timeout(15):
            while not lead.team_pending_requests():
                await asyncio.sleep(0.02)
        local = lead._team.local
        builder, = local.recruited_members()
        pending = lead.teammate_inspection(builder.id).pending
        await bounded(lead.prompt("Review"))
        reviewer = local.registry.resolve("Reviewer")
        await bounded(local._threads[reviewer.thread_id].job)
        sent = [m for m in lead._team.delivery.mail.board if m.sender_key == reviewer.id]
        self.assertEqual([(m.recipient_key, m.content) for m in sent], [(builder.id, "Check the title")])
        self.assertTrue(lead.respond_to_teammate(pending, [{"type": "reject_once"}]))
        await bounded(local._threads[builder.thread_id].job)

    async def test_partial_conflicts_preserve_native_action_order(self):
        writes = PendingWrites()
        first = tool("write_file", "first", file_path="/current-workspace/a")
        second = tool("edit_file", "second", file_path="/current-workspace/./a")
        other = tool("write_file", "other", file_path="/current-workspace/b")
        writes.restore("Builder", {"interrupts": [{"action_requests": [first]}]})
        decisions = await resolve_approval_decisions(
            Frontend(), [{"action_requests": [second, other]}], None, {"edit_file", "write_file"}, None,
            lambda action: writes.check("Lead", action, reserve=True))
        self.assertEqual([d["type"] for d in decisions], ["reject", "approve"])
        writes.release("Builder")
        self.assertIsNone(writes.check("Lead", second))

    def test_completion_requires_write_result(self):
        write = tool("write_file", "write", file_path="/index.html")
        complete = tool("team_work_complete", "complete", task_id="1", result="Done")
        self.assertIn("write_file on '/index.html' is pending", unresolved_write([answer("", write, complete)]))
        history = [answer("", write), ToolMessage("Rejected", tool_call_id="write", status="error")]
        self.assertIn("Do not repeat a declined edit", unresolved_write(history))
        history.extend([answer("", dict(write, id="retry")), ToolMessage("OK", tool_call_id="retry")])
        self.assertFalse(unresolved_write(history))

    async def test_owner_can_verify_an_already_correct_file_on_lead_followup(self):
        writer = recruit("Writer", "hire", "Set the heading to Quick start")
        writer["args"]["task_id"] = "1"

        async def script(messages):
            done = results(messages)
            if inputs(messages)[0] == "Setup":
                for call in (create("Heading"), writer):
                    if call["id"] not in done:
                        return answer("", call)
                if len(inputs(messages)) > 1 and "ask" not in done:
                    return answer("", send("Writer", "Verify again and close if correct", "ask"))
                return answer("NO_UPDATE")
            followup = "Verify again" in inputs(messages)[-1]
            for call in (tool("team_work_claim", "claim", task_id="1"),
                         tool("edit_file", "edit", file_path="/guide.md",
                              old_string="# Introduction", new_string="# Quick start")):
                if call["id"] not in done:
                    return answer("", call)
            check, finish = ("recheck", "close") if followup else ("read", "blocked")
            if check not in done:
                return answer("", tool("read_file", check, file_path="/guide.md"))
            self.assertIn("# Quick start", done[check].text)
            if finish not in done:
                return answer("", tool("team_work_complete", finish, task_id="1", result="Heading verified"))
            return answer("Heading already correct")

        app = await self.start(script)
        app.config["settings"]["hitl"]["tools"]["edit_file"]["always_allow"] = True
        (app.workspace / "guide.md").write_text("# Quick start")
        lead = await app._open_team_session()
        delivery, local = lead._team.delivery, lead._team.local
        timer = ManualTimer()
        delivery._call_later = timer.call_later
        await bounded(lead.prompt("Setup"))
        owner = local.registry.resolve("Writer")
        await bounded(local._threads[owner.thread_id].job)
        done = results((await state(local.session(owner)))["messages"])
        self.assertIn("edit_file on '/guide.md' failed", done["blocked"].text)
        self.assertEqual(delivery.work.state.items["1"].status, "in_progress")
        timer.fire(5)
        await bounded(delivery._main_job)
        await bounded(local._threads[owner.thread_id].job)
        self.assertEqual(delivery.work.state.items["1"].status, "completed")
        self.assertEqual([m["content"] for m in lead.team_snapshot()["board"] if m["sender"] == "Writer"],
                         ["Heading already correct", "Completed #1 Heading\nHeading verified"])
